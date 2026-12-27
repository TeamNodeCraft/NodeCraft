//! First-pass sketch editor GUI. The sketch plane is world XY at Z = 0; the
//! upstream SolidCraft sketch crate owns points, curves, constraints and solving.
//! This module owns only the viewport interaction and projection.

use std::collections::HashSet;

use crate::hover::HoverMap;
use crate::ui_shape;
use egui::{Pos2, Rect, Stroke, Vec2 as EVec2};
use nodecraft_dock::{DockItem, DockMetrics, paint_background};
use nodecraft_engine::sketch::{
    AutoConstraint, ChamferSpec, ConstraintKind, CurveKind, DEFAULT_G2_SMOOTHNESS, GuideKind,
    Nurbs, OffsetOptions, Sketch, SnapConfig, SnapEngine, SnapGuide, SnapHighlight, SnapKind,
    SnapResult, SnapToolMode, SolveReport, Vec2, adaptive_grid_step, add_arc_slot,
    add_midpoint_line, add_polygon_circumscribed, add_polygon_edge, add_rounded_rectangle,
    add_straight_slot, break_curve, catmull_rom_to_nurbs, chamfer_corner, circular_pattern,
    detect_g2_fillet, divide_curve, extend_curve, extend_preview_points, g2_fillet_corner,
    mirror_entities, offset_curves, offset_preview_points, rectangular_pattern, solve, trim_curve,
    trim_preview_points, update_g2_fillet,
};
use solidcore_record::Vec3;
use solidcraft_viewport::Camera;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LineMode {
    TwoPoint,
    Midpoint,
}

impl LineMode {
    const ALL: [Self; 2] = [Self::TwoPoint, Self::Midpoint];
    fn label(self) -> &'static str {
        match self {
            Self::TwoPoint => "2-Point",
            Self::Midpoint => "Midpoint",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PolylineMode {
    Polyline,
    FitSpline,
    ControlSpline,
}

impl PolylineMode {
    const ALL: [Self; 3] = [Self::Polyline, Self::FitSpline, Self::ControlSpline];
    fn label(self) -> &'static str {
        match self {
            Self::Polyline => "Polyline",
            Self::FitSpline => "Fit Spline",
            Self::ControlSpline => "Control Spline",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RectMode {
    Corner,
    Center,
    ThreePoint,
    Rounded,
}

impl RectMode {
    const ALL: [Self; 4] = [Self::Corner, Self::Center, Self::ThreePoint, Self::Rounded];
    fn label(self) -> &'static str {
        match self {
            Self::Corner => "Corner",
            Self::Center => "Center",
            Self::ThreePoint => "3-Point",
            Self::Rounded => "Rounded",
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
enum SlotMode {
    CenterToCenter,
    Overall,
    ArcSlot,
}

impl SlotMode {
    const ALL: [Self; 3] = [Self::CenterToCenter, Self::Overall, Self::ArcSlot];
    fn label(self) -> &'static str {
        match self {
            Self::CenterToCenter => "Center to Center",
            Self::Overall => "Overall",
            Self::ArcSlot => "Arc Slot",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PolygonMode {
    Inscribed,
    Circumscribed,
    Edge,
}

impl PolygonMode {
    const ALL: [Self; 3] = [Self::Inscribed, Self::Circumscribed, Self::Edge];
    fn label(self) -> &'static str {
        match self {
            Self::Inscribed => "Inscribed",
            Self::Circumscribed => "Circumscribed",
            Self::Edge => "Edge",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PointMode {
    Point,
    DivideCurve,
}

impl PointMode {
    const ALL: [Self; 2] = [Self::Point, Self::DivideCurve];
    fn label(self) -> &'static str {
        match self {
            Self::Point => "Point",
            Self::DivideCurve => "Divide Curve",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FilletMode {
    Fillet,
    FilletG2,
    ChamferEqual,
    ChamferTwoDist,
    ChamferDistAngle,
}

impl FilletMode {
    const ALL: [Self; 5] = [
        Self::Fillet,
        Self::FilletG2,
        Self::ChamferEqual,
        Self::ChamferTwoDist,
        Self::ChamferDistAngle,
    ];
    fn label(self) -> &'static str {
        match self {
            Self::Fillet => "Fillet (Arc)",
            Self::FilletG2 => "Fillet (G2)",
            Self::ChamferEqual => "Chamfer Equal",
            Self::ChamferTwoDist => "Chamfer 2-Dist",
            Self::ChamferDistAngle => "Chamfer Dist-Angle",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrimMode {
    Trim,
    Extend,
    Break,
}

impl TrimMode {
    const ALL: [Self; 3] = [Self::Trim, Self::Extend, Self::Break];
    fn label(self) -> &'static str {
        match self {
            Self::Trim => "Trim",
            Self::Extend => "Extend",
            Self::Break => "Break",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PatternMode {
    Mirror,
    Rectangular,
    Circular,
}

impl PatternMode {
    const ALL: [Self; 3] = [Self::Mirror, Self::Rectangular, Self::Circular];
    fn label(self) -> &'static str {
        match self {
            Self::Mirror => "Mirror",
            Self::Rectangular => "Rectangular",
            Self::Circular => "Circular",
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
    Slot,
    Polygon,
    Point,
    Fillet,
    Trim,
    Offset,
    Pattern,
}

impl Tool {
    const TOOLS: [Self; 14] = [
        Self::Select,
        Self::Line,
        Self::Rectangle,
        Self::Circle,
        Self::Arc,
        Self::Polyline,
        Self::Ellipse,
        Self::Slot,
        Self::Polygon,
        Self::Point,
        Self::Fillet,
        Self::Trim,
        Self::Offset,
        Self::Pattern,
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
            Self::Slot => (
                "slot",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><rect x="3" y="7.5" width="18" height="9" rx="4.5" fill="#212121" opacity=".16"/><rect x="3" y="7.5" width="18" height="9" rx="4.5" fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5"/><circle cx="7.5" cy="12" r="1.4" fill="#212121"/><circle cx="16.5" cy="12" r="1.4" fill="#212121"/><path fill="none" stroke="#212121" stroke-dasharray="2 2.5" stroke-linecap="round" stroke-width="1.2" d="M7.5 12h9"/></svg>"##,
            ),
            Self::Polygon => {
                ("polygon", include_bytes!("../../../../vendor/iconify-design/sketch/polygon.svg"))
            }
            Self::Point => (
                "point",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><circle cx="12" cy="12" r="2.6" fill="#212121"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-width="1.5" d="M12 4.5v3.2M12 16.3v3.2M4.5 12h3.2M16.3 12h3.2"/></svg>"##,
            ),
            Self::Fillet => {
                ("fillet", include_bytes!("../../../../vendor/iconify-design/sketch/fillet.svg"))
            }
            Self::Trim => {
                ("trim", include_bytes!("../../../../vendor/iconify-design/sketch/trim.svg"))
            }
            Self::Offset => (
                "offset",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M4.5 19.5V8.5a4 4 0 0 1 4-4h11"/><path fill="none" stroke="#212121" stroke-dasharray="2.2 2.2" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M9.5 19.5V11a1.5 1.5 0 0 1 1.5-1.5h8.5"/></svg>"##,
            ),
            Self::Pattern => (
                "pattern",
                br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><rect x="4" y="4" width="6.5" height="6.5" rx="1.4" fill="#212121" opacity=".2" stroke="#212121" stroke-width="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.4" fill="none" stroke="#212121" stroke-width="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.4" fill="none" stroke="#212121" stroke-width="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.4" fill="none" stroke="#212121" stroke-width="1.5"/></svg>"##,
            ),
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
            Self::Slot => "Slot",
            Self::Polygon => "Polygon",
            Self::Point => "Point",
            Self::Fillet => "Fillet / Chamfer",
            Self::Trim => "Trim / Extend / Break",
            Self::Offset => "Offset",
            Self::Pattern => "Mirror / Pattern",
        }
    }

    fn has_options(self) -> bool {
        matches!(
            self,
            Self::Line
                | Self::Polyline
                | Self::Rectangle
                | Self::Circle
                | Self::Arc
                | Self::Slot
                | Self::Polygon
                | Self::Point
                | Self::Fillet
                | Self::Trim
                | Self::Offset
                | Self::Pattern
        )
    }

    fn uses_drag(self, rect_mode: RectMode, circle_mode: CircleMode) -> bool {
        match self {
            Self::Line | Self::Polygon => true,
            Self::Rectangle => {
                matches!(rect_mode, RectMode::Corner | RectMode::Center | RectMode::Rounded)
            }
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

const CONSTRAINTS: [Constraint; 15] = [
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
    Constraint {
        label: "Midpoint",
        icon_name: "midpoint",
        icon: br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" d="M4 18L20 6"/><circle cx="12" cy="12" r="2.8" fill="#212121"/></svg>"##,
    },
    Constraint {
        label: "Symmetry",
        icon_name: "symmetry",
        icon: br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.6" stroke-dasharray="3 2.5" d="M12 3.5v17"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.6" d="M4.5 16.5L8.5 7.5v9zM19.5 16.5L15.5 7.5v9z"/></svg>"##,
    },
    Constraint {
        label: "Angle",
        icon_name: "angle",
        icon: br##"<svg xmlns="http://www.w3.org/2000/svg" width="1em" height="1em" viewBox="0 0 24 24"><path fill="none" stroke="#212121" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" d="M20 18.5H4.5L16.5 5.5"/><path fill="none" stroke="#212121" stroke-linecap="round" stroke-width="1.5" d="M11.5 18.5a7 7 0 0 0-2.1-5.0"/></svg>"##,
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
    start_snap: Option<SnapResult>,
    end: Option<Vec2>,
    end_snap: Option<SnapResult>,
    current: Vec2,
}

#[derive(Clone, Debug)]
struct MultiClickDraft {
    points: Vec<Vec2>,
    snaps: Vec<Option<SnapResult>>,
    current: Vec2,
}

pub struct SketchGui {
    tool: Tool,
    line_mode: LineMode,
    polyline_mode: PolylineMode,
    rect_mode: RectMode,
    rect_corner_radius: f64,
    circle_mode: CircleMode,
    arc_mode: ArcMode,
    slot_mode: SlotMode,
    polygon_mode: PolygonMode,
    polygon_sides: usize,
    point_mode: PointMode,
    divide_segments: usize,
    fillet_mode: FilletMode,
    chamfer_dist1: f64,
    chamfer_dist2: f64,
    chamfer_angle_deg: f64,
    trim_mode: TrimMode,
    trim_drag_active: bool,
    trim_drag_last_pos: Option<Vec2>,
    extend_preview: Option<Vec<Vec2>>,
    break_preview: Option<Vec2>,
    divide_preview: Vec<Vec2>,
    offset_distance: f64,
    offset_chain: bool,
    offset_symmetric: bool,
    offset_flip: bool,
    offset_preview: Vec<Vec<Vec2>>,
    pattern_mode: PatternMode,
    pattern_count_x: usize,
    pattern_spacing_x: f64,
    pattern_count_y: usize,
    pattern_spacing_y: f64,
    pattern_circular_count: usize,
    pattern_circular_angle: f64,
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
    selected_points: HashSet<usize>,
    selected_curves: HashSet<usize>,
    /// Active constraint tool index from `CONSTRAINTS` when waiting for viewport picks.
    active_constraint: Option<usize>,
    /// First picked entity for two-entity interactive constraint tools.
    pending_constraint_point: Option<usize>,
    /// Second picked point for three-entity interactive constraint tools (Symmetry).
    pending_constraint_point_2: Option<usize>,
    pending_constraint_curve: Option<usize>,
    /// Selected constraint index (for highlight and Delete/Backspace removal).
    selected_constraint: Option<usize>,
    /// Inline dimension editor `(constraint_idx, text_buffer, needs_focus)`.
    editing_dimension: Option<(usize, String, bool)>,
    trim_preview: Option<Vec<Vec2>>,
    drag: Option<SketchDrag>,
    /// Moving point index associated with the latest drag snap (for release auto-constraints).
    drag_snap_moving_point: Option<usize>,
    /// Dragged curve index associated with the latest drag snap (for tangent on release).
    drag_snap_curve: Option<usize>,
    /// Active screen-space marquee selection box `(start, current)`.
    select_box: Option<(Pos2, Pos2)>,
    /// Whether the active tool's options popover is expanded.
    options_open: bool,
    /// Line type for new curves: 0 normal, 1 construction, 2 centerline, 3 infinite.
    draw_type: u8,
    clear_sketch_armed: bool,
    solve_report: Option<SolveReport>,
    fillet_radius: f64,
    fillet_g2_smoothness: f64,
    dirty: bool,
    dock_measured_height: f32,
    options_measured_height: f32,
    plane: nodecraft_exact::DatumPlane,
    snap_engine: SnapEngine,
    active_snap: Option<SnapResult>,
    passive_guides: Vec<SnapGuide>,
    draft_start_snap: Option<SnapResult>,
    hover_sketch_pos: Option<Vec2>,
}

impl Default for SketchGui {
    fn default() -> Self {
        Self {
            tool: Tool::Select,
            line_mode: LineMode::TwoPoint,
            polyline_mode: PolylineMode::Polyline,
            rect_mode: RectMode::Corner,
            rect_corner_radius: 3.0,
            circle_mode: CircleMode::Center,
            arc_mode: ArcMode::ThreePoint,
            slot_mode: SlotMode::CenterToCenter,
            polygon_mode: PolygonMode::Inscribed,
            polygon_sides: 6,
            point_mode: PointMode::Point,
            divide_segments: 4,
            fillet_mode: FilletMode::Fillet,
            chamfer_dist1: 5.0,
            chamfer_dist2: 5.0,
            chamfer_angle_deg: 45.0,
            trim_mode: TrimMode::Trim,
            trim_drag_active: false,
            trim_drag_last_pos: None,
            extend_preview: None,
            break_preview: None,
            divide_preview: Vec::new(),
            offset_distance: 5.0,
            offset_chain: true,
            offset_symmetric: false,
            offset_flip: false,
            offset_preview: Vec::new(),
            pattern_mode: PatternMode::Mirror,
            pattern_count_x: 3,
            pattern_spacing_x: 20.0,
            pattern_count_y: 1,
            pattern_spacing_y: 20.0,
            pattern_circular_count: 6,
            pattern_circular_angle: 360.0,
            active_node: None,
            sketch: Sketch::new(),
            synced_sketch: Sketch::new(),
            draft: None,
            arc_draft: None,
            multi_draft: None,
            selected_point: None,
            selected_points: HashSet::new(),
            selected_curves: HashSet::new(),
            active_constraint: None,
            pending_constraint_point: None,
            pending_constraint_point_2: None,
            pending_constraint_curve: None,
            selected_constraint: None,
            editing_dimension: None,
            trim_preview: None,
            drag: None,
            drag_snap_moving_point: None,
            drag_snap_curve: None,
            select_box: None,
            options_open: false,
            draw_type: 0,
            clear_sketch_armed: false,
            solve_report: None,
            fillet_radius: 5.0,
            fillet_g2_smoothness: DEFAULT_G2_SMOOTHNESS,
            dirty: false,
            dock_measured_height: 0.0,
            options_measured_height: 0.0,
            plane: nodecraft_exact::DatumPlane::world("xy", 0.0).expect("world xy"),
            snap_engine: SnapEngine::new(),
            active_snap: None,
            passive_guides: Vec::new(),
            draft_start_snap: None,
            hover_sketch_pos: None,
        }
    }
}

impl SketchGui {
    /// Set the 3D construction plane this sketch overlay projects onto and
    /// unprojects pointer rays against. `None` resets to the world XY plane.
    pub fn set_plane(&mut self, plane: Option<nodecraft_exact::DatumPlane>) {
        let next =
            plane.unwrap_or_else(|| nodecraft_exact::DatumPlane::world("xy", 0.0).expect("xy"));
        if self.plane != next {
            self.plane = next;
            self.clear_snap_state();
        }
    }

    fn clear_snap_state(&mut self) {
        self.snap_engine.clear();
        self.active_snap = None;
        self.passive_guides.clear();
        self.draft_start_snap = None;
        self.hover_sketch_pos = None;
        self.drag_snap_moving_point = None;
        self.drag_snap_curve = None;
    }

    fn compute_mm_per_px(&self, viewport: Rect, camera: &Camera, lens_shift: [f32; 2]) -> f64 {
        let Some(p0) = self.project(viewport, camera, lens_shift, Vec2::ZERO) else {
            return 0.25;
        };
        let Some(p1) = self.project(viewport, camera, lens_shift, Vec2::new(1.0, 0.0)) else {
            return 0.25;
        };
        (1.0 / f64::from(p0.distance(p1).max(1.0e-3))).clamp(1.0e-4, 100.0)
    }

    fn build_snap_config(&self, mm_per_px: f64, modifiers: egui::Modifiers) -> SnapConfig {
        let suppress = modifiers.alt || modifiers.command || modifiers.ctrl;
        let (grid_minor, grid_fine) = adaptive_grid_step(mm_per_px);
        SnapConfig {
            enabled: !self.sketch.view.no_snap && !suppress,
            midpoint_only: modifiers.shift,
            mm_per_px,
            grid_minor,
            grid_fine,
            ..SnapConfig::default()
        }
    }

    fn resolve_snap(
        &mut self,
        raw_pt: Vec2,
        mode: SnapToolMode<'_>,
        config: &SnapConfig,
    ) -> SnapResult {
        let res = self.snap_engine.snap_draw(&self.sketch, raw_pt, mode, config);
        self.active_snap = Some(res.clone());
        res
    }

    /// Toggle construction state on selected curves, or toggle construction
    /// draw mode (`draw_type` 0 ↔ 1) when nothing is selected.
    fn toggle_construction(&mut self) {
        if self.selected_curves.is_empty() {
            self.draw_type = if self.draw_type == 1 { 0 } else { 1 };
            return;
        }
        let all_construction = self
            .selected_curves
            .iter()
            .filter_map(|&idx| self.sketch.curves.get(idx))
            .all(|c| c.construction);
        let next = !all_construction;
        let indices: Vec<usize> = self.selected_curves.iter().copied().collect();
        for idx in indices {
            if let Some(curve) = self.sketch.curves.get_mut(idx) {
                curve.construction = next;
                curve.centerline = false;
            }
        }
        self.resolve();
        self.dirty = true;
    }

    fn add_or_reuse_point(&mut self, pos: Vec2, snap: Option<&SnapResult>) -> Option<usize> {
        if let Some(pid) = snap.and_then(|s| s.snapped_point)
            && pid < self.sketch.points.len()
        {
            return Some(pid);
        }
        self.sketch.add_point(pos, None).ok()
    }

    fn apply_point_auto_constraints(&mut self, pt_id: usize, snap: &SnapResult) {
        for &ac in &snap.auto_constraints {
            match ac {
                AutoConstraint::MidpointOfLine(l) => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::Midpoint { p: pt_id, l });
                }
                AutoConstraint::PointOnLine(l) => {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::PointOnLine { p: pt_id, l });
                }
                AutoConstraint::PointOnCircle(c) => {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::PointOnCircle { p: pt_id, c });
                }
                AutoConstraint::AlignHorizontal(target) if pt_id != target => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::HorizontalPoints {
                        a: pt_id,
                        b: target,
                    });
                }
                AutoConstraint::AlignVertical(target) if pt_id != target => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::VerticalPoints {
                        a: pt_id,
                        b: target,
                    });
                }
                _ => {}
            }
        }
    }

    fn apply_line_auto_constraints(&mut self, line_idx: usize, snap: &SnapResult) {
        for &ac in &snap.auto_constraints {
            match ac {
                AutoConstraint::HorizontalNewLine => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::Horizontal { l: line_idx });
                }
                AutoConstraint::VerticalNewLine => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::Vertical { l: line_idx });
                }
                AutoConstraint::ParallelToLine(ci) if ci != line_idx => {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::Parallel { a: line_idx, b: ci });
                }
                AutoConstraint::PerpendicularToLine(ci) if ci != line_idx => {
                    self.sketch.try_add_auto_constraint(ConstraintKind::Perpendicular {
                        a: line_idx,
                        b: ci,
                    });
                }
                AutoConstraint::TangentToCurve(ci) if ci != line_idx => {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::Tangent { a: line_idx, b: ci });
                }
                AutoConstraint::CollinearExtension(ci) if ci != line_idx => {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::Collinear { a: line_idx, b: ci });
                }
                AutoConstraint::CenterOnNewLine(ci) => {
                    let center_pid = self.sketch.curves.get(ci).and_then(|c| match c.kind {
                        CurveKind::Circle { c, .. }
                        | CurveKind::Arc { c, .. }
                        | CurveKind::Ellipse { c, .. } => Some(c),
                        _ => None,
                    });
                    if let Some(p) = center_pid {
                        self.sketch.try_add_auto_constraint(ConstraintKind::PointOnLine {
                            p,
                            l: line_idx,
                        });
                    }
                }
                _ => {}
            }
        }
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

    #[allow(clippy::too_many_arguments)]
    fn draw_styled_polyline(
        &self,
        painter: &egui::Painter,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        points: &[Vec2],
        stroke: Stroke,
        construction: bool,
        centerline: bool,
    ) {
        draw_styled_polyline_on_plane(
            painter,
            viewport,
            camera,
            lens_shift,
            self.plane,
            points,
            stroke,
            construction,
            centerline,
        );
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
        self.clear_selection();
        self.cancel_active_constraint();
        self.editing_dimension = None;
        self.clear_tool_previews();
        self.drag = None;
        self.select_box = None;
        self.options_open = false;
        self.clear_sketch_armed = false;
        self.solve_report = None;
        self.dirty = false;
        self.clear_snap_state();
    }

    fn clear_tool_previews(&mut self) {
        self.trim_preview = None;
        self.trim_drag_active = false;
        self.trim_drag_last_pos = None;
        self.extend_preview = None;
        self.break_preview = None;
        self.divide_preview.clear();
        self.offset_preview.clear();
    }

    fn clear_selection(&mut self) {
        self.selected_point = None;
        self.selected_points.clear();
        self.selected_curves.clear();
        self.selected_constraint = None;
    }

    fn cancel_active_constraint(&mut self) {
        self.active_constraint = None;
        self.pending_constraint_point = None;
        self.pending_constraint_point_2 = None;
        self.pending_constraint_curve = None;
    }

    fn is_point_selected(&self, index: usize) -> bool {
        self.selected_point == Some(index) || self.selected_points.contains(&index)
    }

    fn select_tool(&mut self, tool: Tool, toggle_options: bool) {
        if self.tool == tool {
            if tool == Tool::Select && self.active_constraint.is_some() {
                self.cancel_active_constraint();
                return;
            }
            if tool.has_options() {
                self.options_open = !self.options_open;
            }
            return;
        }
        self.tool = tool;
        self.cancel_active_constraint();
        self.editing_dimension = None;
        self.draft = None;
        self.arc_draft = None;
        self.multi_draft = None;
        self.drag = None;
        self.select_box = None;
        self.clear_tool_previews();
        self.clear_snap_state();
        self.options_open = toggle_options && tool.has_options();
    }

    fn add_three_point_arc(&mut self, start: Vec2, end: Vec2, through: Vec2) {
        self.add_three_point_arc_with_snaps(start, end, through, None, None, None);
    }

    fn add_three_point_arc_with_snaps(
        &mut self,
        start: Vec2,
        end: Vec2,
        through: Vec2,
        start_snap: Option<&SnapResult>,
        end_snap: Option<&SnapResult>,
        through_snap: Option<&SnapResult>,
    ) {
        let Some(arc) = arc_through_three_points(start, end, through) else { return };
        let swapped = arc.start.dist(start) > arc.start.dist(end);
        let (a_snap, b_snap) =
            if swapped { (end_snap, start_snap) } else { (start_snap, end_snap) };
        let reuse = [
            None,
            a_snap.and_then(|s| s.snapped_point).filter(|&i| i < self.sketch.points.len()),
            b_snap.and_then(|s| s.snapped_point).filter(|&i| i < self.sketch.points.len()),
        ];
        let first_new = self.sketch.curves.len();
        let Ok(arc_idx) = self.sketch.add_arc(arc.center, arc.start, arc.end, reuse, None) else {
            return;
        };
        self.style_curve(first_new);
        if let Some(CurveKind::Arc { a, b, .. }) = self.sketch.curves.get(arc_idx).map(|c| &c.kind)
        {
            let (a, b) = (*a, *b);
            if let Some(s) = a_snap {
                self.apply_point_auto_constraints(a, s);
            }
            if let Some(s) = b_snap {
                self.apply_point_auto_constraints(b, s);
            }
        }
        if let Some(ts) = through_snap {
            for &ac in &ts.auto_constraints {
                if let AutoConstraint::TangentToCurve(ci) = ac
                    && ci != arc_idx
                {
                    self.sketch
                        .try_add_auto_constraint(ConstraintKind::Tangent { a: arc_idx, b: ci });
                }
            }
        }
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
        match self.polyline_mode {
            PolylineMode::Polyline => {
                let mut ids = Vec::with_capacity(draft.points.len());
                for (i, pt) in draft.points.iter().enumerate() {
                    let snap = draft.snaps.get(i).and_then(|s| s.as_ref());
                    let id = if let Some(pid) =
                        snap.and_then(|s| s.snapped_point).filter(|&p| p < self.sketch.points.len())
                    {
                        pid
                    } else {
                        let Ok(id) = self.sketch.add_or_snap_point(*pt, 1.0e-4) else { return };
                        id
                    };
                    ids.push(id);
                }
                let mut line_indices = Vec::new();
                for (seg_idx, pair) in ids.windows(2).enumerate() {
                    if pair[0] != pair[1]
                        && let Ok(li) = self.sketch.add_line_pts(pair[0], pair[1], None)
                    {
                        line_indices.push((li, seg_idx + 1));
                    }
                }
                if close && ids.len() >= 3 && ids[0] != *ids.last().unwrap() {
                    let _ = self.sketch.add_line_pts(*ids.last().unwrap(), ids[0], None);
                }
                for idx in first_new..self.sketch.curves.len() {
                    self.style_curve(idx);
                }
                for (i, &pt_id) in ids.iter().enumerate() {
                    if let Some(snap) = draft.snaps.get(i).and_then(|s| s.as_ref()) {
                        self.apply_point_auto_constraints(pt_id, snap);
                    }
                }
                for (line_idx, end_i) in line_indices {
                    if let Some(end_snap) = draft.snaps.get(end_i).and_then(|s| s.as_ref()) {
                        self.apply_line_auto_constraints(line_idx, end_snap);
                    }
                }
            }
            PolylineMode::FitSpline => {
                if let Some(idx) = self.sketch.add_fit_spline(&draft.points, close) {
                    self.style_curve(idx);
                } else {
                    return;
                }
            }
            PolylineMode::ControlSpline => {
                if let Some(idx) = self.sketch.add_control_spline(&draft.points, 3) {
                    self.style_curve(idx);
                } else {
                    return;
                }
            }
        }
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn add_straight_slot_from_pts(&mut self, p0: Vec2, p1: Vec2, width_pt: Vec2, overall: bool) {
        let len = p0.dist(p1);
        let Some(u) = (p1 - p0).normalized() else { return };
        let perp = Vec2::new(-u.y, u.x);
        let raw_hw = (width_pt - p0).dot(perp).abs();
        let hw = if raw_hw > 1.0e-3 { raw_hw } else { p1.dist(width_pt) };
        let hw = if overall { hw.clamp(0.1, (len * 0.49).max(0.1)) } else { hw.max(0.1) };
        let first_new = self.sketch.curves.len();
        if add_straight_slot(&mut self.sketch, p0, p1, hw, overall).is_err() {
            return;
        }
        for idx in first_new..self.sketch.curves.len() {
            self.style_curve(idx);
        }
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn add_arc_slot_from_pts(&mut self, center: Vec2, a: Vec2, b: Vec2, width_pt: Vec2) {
        let r = center.dist(a);
        if r <= 0.2 {
            return;
        }
        let hw = (center.dist(width_pt) - r).abs().clamp(0.1, r * 0.95);
        let first_new = self.sketch.curves.len();
        if add_arc_slot(&mut self.sketch, center, a, b, hw).is_err() {
            return;
        }
        for idx in first_new..self.sketch.curves.len() {
            self.style_curve(idx);
        }
        self.resolve();
        self.selected_curves.clear();
        self.selected_point = None;
        self.dirty = true;
    }

    fn add_standalone_point(&mut self, pos: Vec2, snap: Option<&SnapResult>) {
        if let Ok(pid) = self.sketch.add_point(pos, None) {
            if let Some(s) = snap {
                self.apply_point_auto_constraints(pid, s);
            }
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = Some(pid);
            self.selected_points = HashSet::from([pid]);
            self.dirty = true;
        }
    }

    fn apply_divide_curve(&mut self, curve_idx: usize) {
        self.divide_preview.clear();
        if divide_curve(&mut self.sketch, curve_idx, self.divide_segments).is_ok() {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    fn apply_trim_at(&mut self, curve_idx: usize, click: Vec2) {
        self.trim_preview = None;
        if let Ok(true) = trim_curve(&mut self.sketch, curve_idx, click) {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    fn apply_drag_trim(&mut self, from: Vec2, to: Vec2) {
        if from.dist(to) <= 1.0e-6 {
            return;
        }
        // Find the first visible curve crossed by the pointer drag segment.
        let mut hit: Option<(usize, Vec2)> = None;
        for idx in 0..self.sketch.curves.len() {
            if !self.curve_visible(idx) {
                continue;
            }
            let poly = self.sketch.polyline(idx);
            for w in poly.windows(2) {
                if let Some(pt) = segment_intersection_2d(from, to, w[0], w[1]) {
                    hit = Some((idx, pt));
                    break;
                }
            }
            if hit.is_some() {
                break;
            }
        }
        if let Some((ci, pt)) = hit {
            self.apply_trim_at(ci, pt);
        }
    }

    fn apply_extend_at(&mut self, curve_idx: usize, click: Vec2) {
        self.extend_preview = None;
        if let Ok(true) = extend_curve(&mut self.sketch, curve_idx, click) {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    fn apply_break_at(&mut self, curve_idx: usize, click: Vec2) {
        self.break_preview = None;
        if let Ok(true) = break_curve(&mut self.sketch, curve_idx, click) {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    fn offset_options(&self) -> OffsetOptions {
        OffsetOptions {
            distance: self.offset_distance,
            chain: self.offset_chain,
            symmetric: self.offset_symmetric,
        }
    }

    fn offset_side_point(&self, curve_idx: usize, cursor: Vec2) -> Vec2 {
        if !self.offset_flip {
            return cursor;
        }
        let closest = closest_point_on_polyline(&self.sketch.polyline(curve_idx), cursor)
            .unwrap_or(Vec2::ZERO);
        closest * 2.0 - cursor
    }

    fn apply_offset_at(&mut self, curve_idx: usize, cursor: Vec2) {
        self.offset_preview.clear();
        let side_pt = self.offset_side_point(curve_idx, cursor);
        let opts = self.offset_options();
        let first_new = self.sketch.curves.len();
        if offset_curves(&mut self.sketch, &[curve_idx], side_pt, opts).is_ok() {
            for idx in first_new..self.sketch.curves.len() {
                self.style_curve(idx);
            }
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
        }
    }

    fn pattern_target_curves(&self) -> Vec<usize> {
        if !self.selected_curves.is_empty() {
            let mut v: Vec<usize> = self.selected_curves.iter().copied().collect();
            v.sort_unstable();
            return v;
        }
        self.sketch
            .curves
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.construction && !c.centerline)
            .map(|(i, _)| i)
            .collect()
    }

    fn apply_mirror(&mut self, axis_line: usize) -> bool {
        if self.selected_curves.is_empty() {
            return false;
        }
        let mut curves: Vec<usize> =
            self.selected_curves.iter().copied().filter(|&ci| ci != axis_line).collect();
        curves.sort_unstable();
        if curves.is_empty() {
            return false;
        }
        if mirror_entities(&mut self.sketch, &curves, axis_line, true).is_ok() {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn apply_rectangular_pattern(&mut self) -> bool {
        let curves = self.pattern_target_curves();
        if curves.is_empty() {
            return false;
        }
        if rectangular_pattern(
            &mut self.sketch,
            &curves,
            Vec2::new(1.0, 0.0),
            self.pattern_count_x,
            self.pattern_spacing_x,
            Vec2::new(0.0, 1.0),
            self.pattern_count_y,
            self.pattern_spacing_y,
        )
        .is_ok()
        {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn apply_circular_pattern(&mut self, center: Vec2) -> bool {
        let curves = self.pattern_target_curves();
        if curves.is_empty() {
            return false;
        }
        if circular_pattern(
            &mut self.sketch,
            &curves,
            center,
            self.pattern_circular_count,
            self.pattern_circular_angle,
        )
        .is_ok()
        {
            self.resolve();
            self.selected_curves.clear();
            self.selected_point = None;
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn apply_fillet_or_chamfer(&mut self) {
        if self.selected_curves.len() != 2 {
            return;
        }
        if self.fillet_mode == FilletMode::Fillet {
            self.apply_fillet();
            return;
        }
        let mut indices: Vec<usize> = self.selected_curves.iter().copied().collect();
        indices.sort_unstable();
        let (first, second) = (indices[0], indices[1]);
        if self.fillet_mode == FilletMode::FilletG2 {
            if let Ok(new_idx) = g2_fillet_corner(
                &mut self.sketch,
                first,
                second,
                self.fillet_radius,
                self.fillet_g2_smoothness,
            ) {
                self.style_curve(new_idx);
                self.resolve();
                self.selected_curves.clear();
                self.selected_point = None;
                self.dirty = true;
            }
            return;
        }
        let spec = match self.fillet_mode {
            FilletMode::Fillet | FilletMode::FilletG2 => unreachable!(),
            FilletMode::ChamferEqual => ChamferSpec::Equal(self.chamfer_dist1),
            FilletMode::ChamferTwoDist => {
                ChamferSpec::TwoDistance(self.chamfer_dist1, self.chamfer_dist2)
            }
            FilletMode::ChamferDistAngle => ChamferSpec::DistanceAngle {
                distance: self.chamfer_dist1,
                angle_deg: self.chamfer_angle_deg,
            },
        };
        if let Ok(new_idx) = chamfer_corner(&mut self.sketch, first, second, spec) {
            self.style_curve(new_idx);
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
        let mut active_tool_rect: Option<Rect> = None;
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
                    if active {
                        active_tool_rect = Some(response.rect);
                    }
                    let chevron_clicked = if tool.has_options() {
                        let button_rect = response.rect;
                        let chevron_zone = Rect::from_min_max(
                            Pos2::new(button_rect.right() - 11.0, button_rect.top()),
                            button_rect.max,
                        );
                        let tint = if active {
                            style.active_icon.gamma_multiply(0.9)
                        } else if response.hovered() {
                            style.icon_hover.gamma_multiply(0.85)
                        } else {
                            style.icon.gamma_multiply(0.55)
                        };
                        let c = Pos2::new(button_rect.right() - 7.5, button_rect.center().y);
                        let stroke = Stroke::new(1.2, tint);
                        ui.painter().line_segment(
                            [Pos2::new(c.x - 1.2, c.y - 2.6), Pos2::new(c.x + 1.4, c.y)],
                            stroke,
                        );
                        ui.painter().line_segment(
                            [Pos2::new(c.x + 1.4, c.y), Pos2::new(c.x - 1.2, c.y + 2.6)],
                            stroke,
                        );
                        response.clicked()
                            && response
                                .interact_pointer_pos()
                                .is_some_and(|p| chevron_zone.contains(p))
                    } else {
                        false
                    };
                    if response.clicked() {
                        self.select_tool(*tool, chevron_clicked);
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

        if self.tool.has_options() && self.options_open {
            let inner_w: f32 = match self.tool {
                Tool::Line | Tool::Circle | Tool::Trim => 118.0,
                Tool::Rectangle | Tool::Polyline | Tool::Point => 136.0,
                Tool::Arc | Tool::Slot | Tool::Offset => 152.0,
                Tool::Polygon | Tool::Fillet | Tool::Pattern => 156.0,
                _ => 128.0,
            };
            let options_height = if self.options_measured_height > 0.0 {
                self.options_measured_height
            } else {
                110.0
            };
            let options_pos = options_popover_pos(
                dock,
                active_tool_rect,
                interaction,
                EVec2::new(inner_w + 16.0, options_height),
            );
            let mut apply_rect_pattern = false;
            let mut apply_circ_pattern = false;
            let options_response =
                egui::Area::new(egui::Id::new(("sketch-tool-options", self.tool as u8)))
                    .order(egui::Order::Tooltip)
                    .fixed_pos(options_pos)
                    .show(ctx, |ui| {
                        egui::Frame::new()
                            .fill(theme.color(theme.popup))
                            .stroke(Stroke::new(1.0, theme.color(theme.border_strong)))
                            .corner_radius(egui::CornerRadius::same(10))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_width(inner_w);
                                ui.set_max_width(inner_w);
                                ui.spacing_mut().item_spacing = EVec2::new(4.0, 2.0);
                                let mode_row = |ui: &mut egui::Ui, label: &str, active: bool| {
                                    let (rect, response) = ui.allocate_exact_size(
                                        EVec2::new(inner_w, 26.0),
                                        egui::Sense::click(),
                                    );
                                    if active || response.hovered() {
                                        let fill = if active {
                                            theme.color(theme.accent)
                                        } else {
                                            theme.with_alpha(theme.control, 190)
                                        };
                                        ui.painter().rect_filled(
                                            rect,
                                            egui::CornerRadius::same(6),
                                            fill,
                                        );
                                    }
                                    if response.hovered() {
                                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }
                                    ui.painter().text(
                                        Pos2::new(rect.left() + 8.0, rect.center().y),
                                        egui::Align2::LEFT_CENTER,
                                        label,
                                        egui::FontId::proportional(12.0),
                                        if active {
                                            egui::Color32::WHITE
                                        } else {
                                            theme.color(theme.text)
                                        },
                                    );
                                    response
                                };
                                let title = |ui: &mut egui::Ui, text: &str| {
                                    ui.label(
                                        egui::RichText::new(text)
                                            .size(9.5)
                                            .strong()
                                            .color(theme.with_alpha(theme.muted, 200)),
                                    );
                                    ui.add_space(4.0);
                                };
                                let drag_row =
                                    |ui: &mut egui::Ui,
                                     label: &str,
                                     id_salt: &str,
                                     val: &mut f64,
                                     kind: nodecraft_node_contract::NumberKind,
                                     speed: f64,
                                     decimals: usize,
                                     min: f64,
                                     max: f64| {
                                        ui.horizontal(|ui| {
                                            ui.label(
                                                egui::RichText::new(label)
                                                    .size(10.5)
                                                    .color(theme.color(theme.muted)),
                                            );
                                            let id = egui::Id::new(id_salt);
                                            let mut resp = ui.add(
                                                crate::expression_input::number_drag(
                                                    ui, val, kind, speed, decimals, id, None,
                                                )
                                                .range(min..=max),
                                            );
                                            crate::widgets::locked_number_drag(
                                                ui,
                                                &mut resp,
                                                val,
                                                speed,
                                                decimals,
                                                Some(min),
                                                Some(max),
                                            );
                                            crate::expression_input::remember_rect(id, resp.rect);
                                        });
                                    };
                                match self.tool {
                                    Tool::Line => {
                                        title(ui, "LINE");
                                        for mode in LineMode::ALL {
                                            if mode_row(ui, mode.label(), self.line_mode == mode)
                                                .clicked()
                                            {
                                                self.line_mode = mode;
                                                self.draft = None;
                                                self.options_open = false;
                                            }
                                        }
                                    }
                                    Tool::Polyline => {
                                        title(ui, "POLYLINE / SPLINE");
                                        for mode in PolylineMode::ALL {
                                            if mode_row(
                                                ui,
                                                mode.label(),
                                                self.polyline_mode == mode,
                                            )
                                            .clicked()
                                            {
                                                self.polyline_mode = mode;
                                                self.multi_draft = None;
                                                self.options_open = false;
                                            }
                                        }
                                    }
                                    Tool::Rectangle => {
                                        title(ui, "RECTANGLE");
                                        for mode in RectMode::ALL {
                                            if mode_row(ui, mode.label(), self.rect_mode == mode)
                                                .clicked()
                                            {
                                                self.rect_mode = mode;
                                                self.draft = None;
                                                self.multi_draft = None;
                                                if mode != RectMode::Rounded {
                                                    self.options_open = false;
                                                }
                                            }
                                        }
                                        if self.rect_mode == RectMode::Rounded {
                                            ui.add_space(4.0);
                                            drag_row(
                                                ui,
                                                "Radius",
                                                "sketch-rect-corner-radius",
                                                &mut self.rect_corner_radius,
                                                nodecraft_node_contract::NumberKind::Length,
                                                0.1,
                                                2,
                                                0.0,
                                                10_000.0,
                                            );
                                        }
                                    }
                                    Tool::Circle => {
                                        title(ui, "CIRCLE");
                                        for mode in CircleMode::ALL {
                                            if mode_row(ui, mode.label(), self.circle_mode == mode)
                                                .clicked()
                                            {
                                                self.circle_mode = mode;
                                                self.draft = None;
                                                self.multi_draft = None;
                                                self.options_open = false;
                                            }
                                        }
                                    }
                                    Tool::Arc => {
                                        title(ui, "ARC");
                                        for mode in ArcMode::ALL {
                                            if mode_row(ui, mode.label(), self.arc_mode == mode)
                                                .clicked()
                                            {
                                                self.arc_mode = mode;
                                                self.arc_draft = None;
                                                self.multi_draft = None;
                                                self.options_open = false;
                                            }
                                        }
                                        ui.add_space(3.0);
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
                                    Tool::Slot => {
                                        title(ui, "SLOT");
                                        for mode in SlotMode::ALL {
                                            if mode_row(ui, mode.label(), self.slot_mode == mode)
                                                .clicked()
                                            {
                                                self.slot_mode = mode;
                                                self.multi_draft = None;
                                                self.options_open = false;
                                            }
                                        }
                                        ui.add_space(3.0);
                                        let hint = match self.slot_mode {
                                            SlotMode::CenterToCenter => {
                                                "Click center 1, center 2, then width"
                                            }
                                            SlotMode::Overall => "Click end 1, end 2, then width",
                                            SlotMode::ArcSlot => {
                                                "Click center, start, end, then width"
                                            }
                                        };
                                        ui.label(
                                            egui::RichText::new(hint)
                                                .size(10.0)
                                                .color(theme.color(theme.muted)),
                                        );
                                    }
                                    Tool::Polygon => {
                                        title(ui, "POLYGON");
                                        for mode in PolygonMode::ALL {
                                            if mode_row(ui, mode.label(), self.polygon_mode == mode)
                                                .clicked()
                                            {
                                                self.polygon_mode = mode;
                                                self.draft = None;
                                            }
                                        }
                                        ui.add_space(6.0);
                                        title(ui, "SIDES");
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 4.0;
                                            for sides in [3usize, 4, 5, 6, 8] {
                                                let active = self.polygon_sides == sides;
                                                let (rect, response) = ui.allocate_exact_size(
                                                    EVec2::new(26.0, 24.0),
                                                    egui::Sense::click(),
                                                );
                                                let fill = if active {
                                                    theme.color(theme.accent)
                                                } else if response.hovered() {
                                                    theme.with_alpha(theme.control, 210)
                                                } else {
                                                    theme.with_alpha(theme.control, 140)
                                                };
                                                ui.painter().rect_filled(
                                                    rect,
                                                    egui::CornerRadius::same(6),
                                                    fill,
                                                );
                                                if response.hovered() {
                                                    ui.ctx().set_cursor_icon(
                                                        egui::CursorIcon::PointingHand,
                                                    );
                                                }
                                                ui.painter().text(
                                                    rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    sides.to_string(),
                                                    egui::FontId::proportional(11.5),
                                                    if active {
                                                        egui::Color32::WHITE
                                                    } else {
                                                        theme.color(theme.text)
                                                    },
                                                );
                                                if response.clicked() {
                                                    self.polygon_sides = sides;
                                                }
                                            }
                                        });
                                        ui.add_space(4.0);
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
                                        self.polygon_sides =
                                            (sides_f.round() as usize).clamp(3, 64);
                                    }
                                    Tool::Point => {
                                        title(ui, "POINT");
                                        for mode in PointMode::ALL {
                                            if mode_row(ui, mode.label(), self.point_mode == mode)
                                                .clicked()
                                            {
                                                self.point_mode = mode;
                                                self.divide_preview.clear();
                                                if mode == PointMode::Point {
                                                    self.options_open = false;
                                                }
                                            }
                                        }
                                        if self.point_mode == PointMode::DivideCurve {
                                            ui.add_space(4.0);
                                            let mut seg_f = self.divide_segments as f64;
                                            drag_row(
                                                ui,
                                                "Segments",
                                                "sketch-divide-segments",
                                                &mut seg_f,
                                                nodecraft_node_contract::NumberKind::Unitless,
                                                1.0,
                                                0,
                                                2.0,
                                                64.0,
                                            );
                                            self.divide_segments =
                                                (seg_f.round() as usize).clamp(2, 64);
                                        }
                                    }
                                    Tool::Fillet => {
                                        title(ui, "FILLET / CHAMFER");
                                        for mode in FilletMode::ALL {
                                            if mode_row(ui, mode.label(), self.fillet_mode == mode)
                                                .clicked()
                                            {
                                                self.fillet_mode = mode;
                                            }
                                        }
                                        ui.add_space(4.0);
                                        match self.fillet_mode {
                                            FilletMode::Fillet => {
                                                drag_row(
                                                    ui,
                                                    "Radius",
                                                    "sketch-fillet-radius",
                                                    &mut self.fillet_radius,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                            }
                                            FilletMode::FilletG2 => {
                                                drag_row(
                                                    ui,
                                                    "Radius",
                                                    "sketch-fillet-radius",
                                                    &mut self.fillet_radius,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                                drag_row(
                                                    ui,
                                                    "Smooth",
                                                    "sketch-fillet-g2-smooth",
                                                    &mut self.fillet_g2_smoothness,
                                                    nodecraft_node_contract::NumberKind::Unitless,
                                                    0.01,
                                                    2,
                                                    0.25,
                                                    1.0,
                                                );
                                            }
                                            FilletMode::ChamferEqual => {
                                                drag_row(
                                                    ui,
                                                    "Dist",
                                                    "sketch-chamfer-d1",
                                                    &mut self.chamfer_dist1,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                            }
                                            FilletMode::ChamferTwoDist => {
                                                drag_row(
                                                    ui,
                                                    "Dist 1",
                                                    "sketch-chamfer-d1",
                                                    &mut self.chamfer_dist1,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                                drag_row(
                                                    ui,
                                                    "Dist 2",
                                                    "sketch-chamfer-d2",
                                                    &mut self.chamfer_dist2,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                            }
                                            FilletMode::ChamferDistAngle => {
                                                drag_row(
                                                    ui,
                                                    "Dist",
                                                    "sketch-chamfer-d1",
                                                    &mut self.chamfer_dist1,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.1,
                                                    2,
                                                    0.01,
                                                    10_000.0,
                                                );
                                                drag_row(
                                                    ui,
                                                    "Angle",
                                                    "sketch-chamfer-angle",
                                                    &mut self.chamfer_angle_deg,
                                                    nodecraft_node_contract::NumberKind::Angle,
                                                    1.0,
                                                    1,
                                                    1.0,
                                                    179.0,
                                                );
                                            }
                                        }
                                        ui.add_space(4.0);
                                        let ready = self.selected_curves.len() == 2;
                                        let action_label = if !ready {
                                            "Click 2 lines"
                                        } else if self.fillet_mode == FilletMode::Fillet {
                                            "Apply Fillet"
                                        } else if self.fillet_mode == FilletMode::FilletG2 {
                                            "Apply G2 Fillet"
                                        } else {
                                            "Apply Chamfer"
                                        };
                                        if mode_row(ui, action_label, ready).clicked() && ready {
                                            self.apply_fillet_or_chamfer();
                                        }
                                    }
                                    Tool::Trim => {
                                        title(ui, "TRIM / EXTEND / BREAK");
                                        for mode in TrimMode::ALL {
                                            if mode_row(ui, mode.label(), self.trim_mode == mode)
                                                .clicked()
                                            {
                                                self.trim_mode = mode;
                                                self.clear_tool_previews();
                                                self.options_open = false;
                                            }
                                        }
                                    }
                                    Tool::Offset => {
                                        title(ui, "OFFSET");
                                        drag_row(
                                            ui,
                                            "Dist",
                                            "sketch-offset-distance",
                                            &mut self.offset_distance,
                                            nodecraft_node_contract::NumberKind::Length,
                                            0.1,
                                            2,
                                            0.01,
                                            10_000.0,
                                        );
                                        ui.add_space(4.0);
                                        if mode_row(ui, "Chain Selection", self.offset_chain)
                                            .clicked()
                                        {
                                            self.offset_chain = !self.offset_chain;
                                        }
                                        if mode_row(ui, "Symmetric", self.offset_symmetric)
                                            .clicked()
                                        {
                                            self.offset_symmetric = !self.offset_symmetric;
                                        }
                                        if mode_row(ui, "Flip Side", self.offset_flip).clicked() {
                                            self.offset_flip = !self.offset_flip;
                                        }
                                    }
                                    Tool::Pattern => {
                                        title(ui, "MIRROR / PATTERN");
                                        for mode in PatternMode::ALL {
                                            if mode_row(ui, mode.label(), self.pattern_mode == mode)
                                                .clicked()
                                            {
                                                self.pattern_mode = mode;
                                            }
                                        }
                                        ui.add_space(4.0);
                                        match self.pattern_mode {
                                            PatternMode::Mirror => {
                                                let hint = if self.selected_curves.is_empty() {
                                                    "Select curves first, then click axis line"
                                                } else {
                                                    "Click a line to mirror selected curves"
                                                };
                                                ui.label(
                                                    egui::RichText::new(hint)
                                                        .size(10.0)
                                                        .color(theme.color(theme.muted)),
                                                );
                                            }
                                            PatternMode::Rectangular => {
                                                let mut cx = self.pattern_count_x as f64;
                                                drag_row(
                                                    ui,
                                                    "Count X",
                                                    "sketch-pat-cx",
                                                    &mut cx,
                                                    nodecraft_node_contract::NumberKind::Unitless,
                                                    1.0,
                                                    0,
                                                    1.0,
                                                    50.0,
                                                );
                                                self.pattern_count_x =
                                                    (cx.round() as usize).clamp(1, 50);
                                                drag_row(
                                                    ui,
                                                    "Step X",
                                                    "sketch-pat-sx",
                                                    &mut self.pattern_spacing_x,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.5,
                                                    2,
                                                    -10_000.0,
                                                    10_000.0,
                                                );
                                                let mut cy = self.pattern_count_y as f64;
                                                drag_row(
                                                    ui,
                                                    "Count Y",
                                                    "sketch-pat-cy",
                                                    &mut cy,
                                                    nodecraft_node_contract::NumberKind::Unitless,
                                                    1.0,
                                                    0,
                                                    1.0,
                                                    50.0,
                                                );
                                                self.pattern_count_y =
                                                    (cy.round() as usize).clamp(1, 50);
                                                drag_row(
                                                    ui,
                                                    "Step Y",
                                                    "sketch-pat-sy",
                                                    &mut self.pattern_spacing_y,
                                                    nodecraft_node_contract::NumberKind::Length,
                                                    0.5,
                                                    2,
                                                    -10_000.0,
                                                    10_000.0,
                                                );
                                                ui.add_space(4.0);
                                                let ready =
                                                    !self.pattern_target_curves().is_empty();
                                                if mode_row(ui, "Apply Pattern", ready).clicked()
                                                    && ready
                                                {
                                                    apply_rect_pattern = true;
                                                }
                                            }
                                            PatternMode::Circular => {
                                                let mut count_f =
                                                    self.pattern_circular_count as f64;
                                                drag_row(
                                                    ui,
                                                    "Count",
                                                    "sketch-pat-circ-n",
                                                    &mut count_f,
                                                    nodecraft_node_contract::NumberKind::Unitless,
                                                    1.0,
                                                    0,
                                                    2.0,
                                                    64.0,
                                                );
                                                self.pattern_circular_count =
                                                    (count_f.round() as usize).clamp(2, 64);
                                                drag_row(
                                                    ui,
                                                    "Angle",
                                                    "sketch-pat-circ-ang",
                                                    &mut self.pattern_circular_angle,
                                                    nodecraft_node_contract::NumberKind::Angle,
                                                    5.0,
                                                    1,
                                                    -360.0,
                                                    360.0,
                                                );
                                                ui.add_space(4.0);
                                                let ready =
                                                    !self.pattern_target_curves().is_empty();
                                                if mode_row(ui, "Apply (Origin)", ready).clicked()
                                                    && ready
                                                {
                                                    apply_circ_pattern = true;
                                                }
                                                ui.label(
                                                    egui::RichText::new(
                                                        "Or click center in canvas",
                                                    )
                                                    .size(10.0)
                                                    .color(theme.color(theme.muted)),
                                                );
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            });
                    });
            if apply_rect_pattern {
                self.apply_rectangular_pattern();
            }
            if apply_circ_pattern {
                self.apply_circular_pattern(Vec2::ZERO);
            }
            let measured_h = options_response.response.rect.height();
            if (self.options_measured_height - measured_h).abs() > 0.5 {
                self.options_measured_height = measured_h;
                ctx.request_repaint();
            }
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
                            DockItem::new(constraint.label, constraint.icon_name, constraint.icon)
                                .active(self.active_constraint == Some(index)),
                        );
                        if response.clicked() {
                            self.tool = Tool::Select;
                            self.options_open = false;
                            self.draft = None;
                            self.arc_draft = None;
                            self.multi_draft = None;
                            self.select_box = None;
                            self.editing_dimension = None;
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

        if let Some(c_tool) = self.active_constraint {
            let hint = self.active_constraint_hint(c_tool);
            let hint_area = egui::Area::new(egui::Id::new("sketch-constraint-hint"))
                .order(egui::Order::Tooltip)
                .fixed_pos(Pos2::new(constraint_dock.center().x, constraint_dock.bottom() + 6.0))
                .pivot(egui::Align2::CENTER_TOP)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(theme.with_alpha(theme.popup, 235))
                        .stroke(Stroke::new(1.0, theme.color(theme.accent)))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(hint).size(10.5).color(theme.color(theme.text)),
                            );
                        });
                });
            palette_rects.push(hint_area.response.rect);
        }

        let dimension_layouts = if !self.sketch.view.hide_dimensions {
            self.compute_dimension_layouts(viewport, interaction, camera, lens_shift)
        } else {
            Vec::new()
        };
        let badge_layouts = if !self.sketch.view.hide_constraints {
            self.compute_constraint_badges(viewport, interaction, camera, lens_shift)
        } else {
            Vec::new()
        };

        if let Some(editor_rect) =
            self.show_dimension_editor(ctx, interaction, &dimension_layouts, &theme)
        {
            palette_rects.push(editor_rect);
        }

        self.handle_input(
            ctx,
            viewport,
            interaction,
            camera,
            lens_shift,
            &palette_rects,
            &dimension_layouts,
            &badge_layouts,
        );

        let mut painter = ctx
            .layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::new("sketch-canvas")));
        painter.set_clip_rect(interaction);
        let line_colour = theme.color(theme.accent);
        let point_colour = theme.color(theme.text);
        let selected_constraint_curves: HashSet<usize> = self
            .selected_constraint
            .and_then(|idx| self.sketch.constraints.get(idx))
            .map(|c| constraint_curve_refs(&c.kind))
            .unwrap_or_default();
        let selected_constraint_points: HashSet<usize> = self
            .selected_constraint
            .and_then(|idx| self.sketch.constraints.get(idx))
            .map(|c| constraint_point_refs(&c.kind))
            .unwrap_or_default();
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let (construction, centerline) = self
                .sketch
                .curves
                .get(index)
                .map(|c| (c.construction, c.centerline))
                .unwrap_or((false, false));
            let points = self.sketch.polyline(index);
            let selected = self.selected_curves.contains(&index)
                || self.pending_constraint_curve == Some(index)
                || selected_constraint_curves.contains(&index);
            let stroke_color = if selected {
                theme.color(theme.highlight)
            } else if construction || centerline {
                theme.with_alpha(theme.accent, 170)
            } else {
                line_colour
            };
            self.draw_styled_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(
                    if selected {
                        3.2
                    } else if construction || centerline {
                        1.6
                    } else {
                        2.0
                    },
                    stroke_color,
                ),
                construction,
                centerline,
            );
        }
        for (index, point) in self.sketch.points.iter().enumerate() {
            let show_origin_for_constraint =
                point.id == "origin" && self.active_constraint.is_some();
            if (point.id == "origin" && !show_origin_for_constraint) || self.sketch.view.hide_points
            {
                continue;
            }
            if let Some(screen) = self.project(viewport, camera, lens_shift, point.pos) {
                let selected = self.is_point_selected(index)
                    || self.pending_constraint_point == Some(index)
                    || self.pending_constraint_point_2 == Some(index)
                    || selected_constraint_points.contains(&index);
                let fill = if selected {
                    theme.color(theme.highlight)
                } else if point.fixed {
                    egui::Color32::from_rgb(235, 168, 72)
                } else {
                    point_colour
                };
                painter.circle_filled(screen, if selected { 5.0 } else { 3.0 }, fill);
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
        let draft_construction = self.draw_type >= 1;
        let draft_centerline = self.draw_type == 2;
        if let Some(draft) = &self.draft {
            for points in draft_paths(
                draft,
                self.line_mode,
                self.rect_mode,
                self.rect_corner_radius,
                self.circle_mode,
                self.polygon_mode,
                self.polygon_sides,
            ) {
                self.draw_styled_polyline(
                    &painter,
                    viewport,
                    camera,
                    lens_shift,
                    &points,
                    Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
                    draft_construction,
                    draft_centerline,
                );
            }
        }
        if let Some(multi) = &self.multi_draft {
            for points in multi_draft_paths(
                self.tool,
                self.polyline_mode,
                self.rect_mode,
                self.circle_mode,
                self.arc_mode,
                self.slot_mode,
                multi,
            ) {
                self.draw_styled_polyline(
                    &painter,
                    viewport,
                    camera,
                    lens_shift,
                    &points,
                    Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
                    draft_construction,
                    draft_centerline,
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
            self.draw_styled_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(1.5, theme.with_alpha(theme.accent, 180)),
                draft_construction,
                draft_centerline,
            );
        }
        if let Some(preview) = &self.trim_preview
            && self.tool == Tool::Trim
            && self.trim_mode == TrimMode::Trim
        {
            self.draw_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                preview,
                Stroke::new(3.0, egui::Color32::from_rgb(245, 92, 92)),
            );
        }
        if let Some(preview) = &self.extend_preview
            && self.tool == Tool::Trim
            && self.trim_mode == TrimMode::Extend
        {
            self.draw_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                preview,
                Stroke::new(2.8, egui::Color32::from_rgb(72, 214, 134)),
            );
        }
        if let Some(pt) = self.break_preview
            && self.tool == Tool::Trim
            && self.trim_mode == TrimMode::Break
            && let Some(screen) = self.project(viewport, camera, lens_shift, pt)
        {
            let stroke = Stroke::new(2.0, egui::Color32::from_rgb(245, 176, 65));
            let r = 5.5_f32;
            painter.line_segment(
                [Pos2::new(screen.x - r, screen.y - r), Pos2::new(screen.x + r, screen.y + r)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(screen.x + r, screen.y - r), Pos2::new(screen.x - r, screen.y + r)],
                stroke,
            );
            painter.circle_stroke(screen, 7.0, Stroke::new(1.2, stroke.color));
        }
        if self.tool == Tool::Point && self.point_mode == PointMode::DivideCurve {
            for &pt in &self.divide_preview {
                if let Some(screen) = self.project(viewport, camera, lens_shift, pt) {
                    painter.circle_filled(screen, 4.0, theme.color(theme.highlight));
                    painter.circle_stroke(screen, 4.0, Stroke::new(1.2, theme.color(theme.text)));
                }
            }
        }
        if self.tool == Tool::Offset {
            for poly in &self.offset_preview {
                self.draw_polyline(
                    &painter,
                    viewport,
                    camera,
                    lens_shift,
                    poly,
                    Stroke::new(2.0, egui::Color32::from_rgb(72, 209, 204)),
                );
            }
        }
        if let Some((start, end)) = self.select_box
            && start.distance(end) > 4.0
        {
            paint_marquee_box(&painter, start, end);
        }
        self.paint_snap_overlays(
            &painter,
            viewport,
            interaction,
            camera,
            lens_shift,
            ctx.pointer_latest_pos(),
            &theme,
        );
        // Recompute overlay positions after input/drag/solve so badges & pills
        // track the latest geometry on the same frame with zero lag.
        if !self.sketch.view.hide_dimensions {
            let dims = self.compute_dimension_layouts(viewport, interaction, camera, lens_shift);
            let editing_idx = self.editing_dimension.as_ref().map(|(i, _, _)| *i);
            paint_dimensions(&painter, &dims, editing_idx, &theme);
        }
        if !self.sketch.view.hide_constraints {
            let badges = self.compute_constraint_badges(viewport, interaction, camera, lens_shift);
            paint_constraint_badges(&painter, &badges, &theme);
        }

        self.take_value()
    }

    /// SolidCraft-style Escape / right-click step-down:
    /// 1. If a shape/chain/drag/marquee is in progress, finish Polyline (keeping
    ///    segments) or cancel the active interaction while staying in the tool.
    /// 2. If idle in any drawing/editing tool, return to `Tool::Select` and close
    ///    the options popover.
    /// 3. If in `Tool::Select` with the options popover open, close it.
    /// 4. Otherwise clear the current sketch selection.
    fn handle_escape(&mut self) {
        self.clear_snap_state();
        if self.editing_dimension.is_some() {
            self.editing_dimension = None;
            return;
        }
        if self.active_constraint.is_some() {
            self.cancel_active_constraint();
            return;
        }
        if self.tool == Tool::Polyline && self.multi_draft.is_some() {
            self.finish_polyline(false);
            return;
        }
        if self.draft.is_some()
            || self.arc_draft.is_some()
            || self.multi_draft.is_some()
            || self.drag.is_some()
            || self.select_box.is_some()
        {
            self.draft = None;
            self.arc_draft = None;
            self.multi_draft = None;
            self.select_box = None;
            self.cancel_drag();
            return;
        }
        if self.tool != Tool::Select {
            self.tool = Tool::Select;
            self.options_open = false;
            self.clear_tool_previews();
            self.clear_selection();
            return;
        }
        if self.options_open {
            self.options_open = false;
            return;
        }
        self.clear_selection();
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_input(
        &mut self,
        ctx: &egui::Context,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        palettes: &[Rect],
        dimension_layouts: &[DimensionLayout],
        badge_layouts: &[ConstraintBadgeLayout],
    ) {
        let pointer_position = ctx.pointer_latest_pos();
        let hover = HoverMap::new(interaction, palettes, pointer_position);
        let typing = ctx.egui_wants_keyboard_input();
        let modifiers = ctx.input(|input| input.modifiers);
        let mm_per_px = self.compute_mm_per_px(viewport, camera, lens_shift);
        let snap_config = self.build_snap_config(mm_per_px, modifiers);

        if !typing
            && ctx.input(|input| {
                input.key_pressed(egui::Key::Delete) || input.key_pressed(egui::Key::Backspace)
            })
        {
            self.delete_selection();
        }
        if !typing
            && !modifiers.command
            && !modifiers.ctrl
            && !modifiers.alt
            && ctx.input(|input| input.key_pressed(egui::Key::X))
        {
            self.toggle_construction();
        }
        if !typing && ctx.input(|input| input.key_pressed(egui::Key::Escape)) {
            self.handle_escape();
            return;
        }
        if self.options_open
            && hover.over_viewport()
            && ctx.input(|input| input.pointer.primary_pressed())
        {
            self.options_open = false;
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
            && (self.active_constraint.is_some()
                || self.draft.is_some()
                || self.arc_draft.is_some()
                || self.multi_draft.is_some()
                || self.tool != Tool::Select)
        {
            self.handle_escape();
            return;
        }
        let Some(pointer) = pointer_position else {
            self.hover_sketch_pos = None;
            self.passive_guides.clear();
            if self.drag.is_none() {
                self.active_snap = None;
            }
            return;
        };
        let is_drawing_tool = !matches!(
            self.tool,
            Tool::Select | Tool::Fillet | Tool::Trim | Tool::Offset | Tool::Pattern
        );
        let raw_pt = if hover.over_viewport() {
            self.unproject(viewport, camera, lens_shift, pointer)
        } else {
            None
        };
        if let Some(raw) = raw_pt {
            if self.drag.is_none() && self.select_box.is_none() {
                self.hover_sketch_pos = Some(raw);
                self.passive_guides = self.snap_engine.update_tracking(
                    &self.sketch,
                    raw,
                    is_drawing_tool,
                    &snap_config,
                );
            } else {
                self.hover_sketch_pos = Some(raw);
                self.passive_guides.clear();
            }
        } else {
            self.hover_sketch_pos = None;
            self.passive_guides.clear();
            if self.drag.is_none() {
                self.active_snap = None;
            }
        }

        if self.tool == Tool::Arc && self.arc_mode == ArcMode::ThreePoint {
            let snapped = self.unproject(viewport, camera, lens_shift, pointer).map(|raw| {
                let (start_opt, end_opt) =
                    self.arc_draft.as_ref().map_or((None, None), |d| (Some(d.start), d.end));
                match (start_opt, end_opt) {
                    (Some(start), Some(end)) => self.resolve_snap(
                        raw,
                        SnapToolMode::ArcThreePoint { start, end },
                        &snap_config,
                    ),
                    (Some(start), None) => {
                        let own = [start];
                        self.resolve_snap(
                            raw,
                            SnapToolMode::Point { own_points: &own },
                            &snap_config,
                        )
                    }
                    _ => self.resolve_snap(
                        raw,
                        SnapToolMode::Point { own_points: &[] },
                        &snap_config,
                    ),
                }
            });
            if let (Some(draft), Some(snap)) = (&mut self.arc_draft, &snapped) {
                draft.current = snap.pos;
            }
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                let Some(snap) = snapped else {
                    return;
                };
                let point = snap.pos;
                match &mut self.arc_draft {
                    None => {
                        self.arc_draft = Some(ArcDraft {
                            start: point,
                            start_snap: Some(snap),
                            end: None,
                            end_snap: None,
                            current: point,
                        });
                    }
                    Some(draft) if draft.end.is_none() => {
                        if draft.start.dist(point) > 1.0e-6 {
                            draft.end = Some(point);
                            draft.end_snap = Some(snap);
                            draft.current = point;
                        }
                    }
                    Some(_) => {
                        let draft = self.arc_draft.take().expect("arc draft present");
                        let end = draft.end.expect("arc end checked");
                        self.add_three_point_arc_with_snaps(
                            draft.start,
                            end,
                            point,
                            draft.start_snap.as_ref(),
                            draft.end_snap.as_ref(),
                            Some(&snap),
                        );
                    }
                }
            }
            return;
        }
        if matches!(self.tool, Tool::Polyline | Tool::Ellipse | Tool::Slot)
            || (self.tool == Tool::Arc && self.arc_mode == ArcMode::CenterStartEnd)
            || (self.tool == Tool::Circle && self.circle_mode == CircleMode::ThreePoint)
            || (self.tool == Tool::Rectangle && self.rect_mode == RectMode::ThreePoint)
        {
            let snapped = self.unproject(viewport, camera, lens_shift, pointer).map(|raw| {
                let own_pts: Vec<Vec2> =
                    self.multi_draft.as_ref().map(|d| d.points.clone()).unwrap_or_default();
                if self.tool == Tool::Polyline
                    && self.polyline_mode == PolylineMode::Polyline
                    && let Some(&prev) = own_pts.last()
                {
                    self.resolve_snap(
                        raw,
                        SnapToolMode::Line { prev, own_points: &own_pts },
                        &snap_config,
                    )
                } else {
                    self.resolve_snap(
                        raw,
                        SnapToolMode::Point { own_points: &own_pts },
                        &snap_config,
                    )
                }
            });
            if let (Some(draft), Some(snap)) = (&mut self.multi_draft, &snapped) {
                draft.current = snap.pos;
            }
            if self.tool == Tool::Polyline
                && ctx.input(|input| input.pointer.secondary_clicked())
                && self.multi_draft.is_some()
            {
                self.finish_polyline(false);
                return;
            }
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                let Some(snap) = snapped else { return };
                let point = snap.pos;
                match self.tool {
                    Tool::Polyline => {
                        if let Some(draft) = &mut self.multi_draft {
                            let close_tol = (8.0 * mm_per_px).max(1.0);
                            if draft.points.len() >= 3 && draft.points[0].dist(point) <= close_tol {
                                self.finish_polyline(true);
                            } else if draft
                                .points
                                .last()
                                .is_none_or(|last| last.dist(point) > 1.0e-6)
                            {
                                draft.points.push(point);
                                draft.snaps.push(Some(snap));
                                draft.current = point;
                            }
                        } else {
                            self.multi_draft = Some(MultiClickDraft {
                                points: vec![point],
                                snaps: vec![Some(snap)],
                                current: point,
                            });
                        }
                    }
                    Tool::Slot => {
                        let required_clicks = match self.slot_mode {
                            SlotMode::CenterToCenter | SlotMode::Overall => 3,
                            SlotMode::ArcSlot => 4,
                        };
                        if let Some(draft) = &mut self.multi_draft {
                            if draft.points.len() + 1 < required_clicks {
                                if draft.points.last().is_none_or(|last| last.dist(point) > 1.0e-6)
                                {
                                    draft.points.push(point);
                                    draft.snaps.push(Some(snap));
                                    draft.current = point;
                                }
                            } else {
                                let pts = draft.points.clone();
                                self.multi_draft = None;
                                match self.slot_mode {
                                    SlotMode::CenterToCenter => {
                                        self.add_straight_slot_from_pts(
                                            pts[0], pts[1], point, false,
                                        );
                                    }
                                    SlotMode::Overall => {
                                        self.add_straight_slot_from_pts(
                                            pts[0], pts[1], point, true,
                                        );
                                    }
                                    SlotMode::ArcSlot => {
                                        self.add_arc_slot_from_pts(pts[0], pts[1], pts[2], point);
                                    }
                                }
                            }
                        } else {
                            self.multi_draft = Some(MultiClickDraft {
                                points: vec![point],
                                snaps: vec![Some(snap)],
                                current: point,
                            });
                        }
                    }
                    _ => {
                        if let Some(draft) = &mut self.multi_draft {
                            if draft.points.len() == 1 {
                                if draft.points[0].dist(point) > 1.0e-6 {
                                    draft.points.push(point);
                                    draft.snaps.push(Some(snap));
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
                            self.multi_draft = Some(MultiClickDraft {
                                points: vec![point],
                                snaps: vec![Some(snap)],
                                current: point,
                            });
                        }
                    }
                }
            }
            return;
        }
        if self.tool == Tool::Point {
            match self.point_mode {
                PointMode::Point => {
                    self.divide_preview.clear();
                    let snapped =
                        self.unproject(viewport, camera, lens_shift, pointer).map(|raw| {
                            self.resolve_snap(
                                raw,
                                SnapToolMode::Point { own_points: &[] },
                                &snap_config,
                            )
                        });
                    if ctx.input(|input| input.pointer.primary_clicked())
                        && hover.over_viewport()
                        && let Some(snap) = snapped
                    {
                        self.add_standalone_point(snap.pos, Some(&snap));
                    }
                }
                PointMode::DivideCurve => {
                    self.active_snap = None;
                    if hover.over_viewport()
                        && let Some(curve_idx) =
                            self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer)
                    {
                        self.divide_preview =
                            divide_preview_points(&self.sketch, curve_idx, self.divide_segments);
                        if ctx.input(|input| input.pointer.primary_clicked()) {
                            self.apply_divide_curve(curve_idx);
                        }
                    } else {
                        self.divide_preview.clear();
                    }
                }
            }
            return;
        }
        if self.tool == Tool::Trim {
            self.active_snap = None;
            let pressed = ctx.input(|input| input.pointer.primary_pressed());
            let down = ctx.input(|input| input.pointer.primary_down());
            let released = ctx.input(|input| input.pointer.primary_released());
            let clicked = ctx.input(|input| input.pointer.primary_clicked());
            if hover.over_viewport() {
                let world_opt = self.unproject(viewport, camera, lens_shift, pointer);
                let curve_opt =
                    self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer);
                match self.trim_mode {
                    TrimMode::Trim => {
                        self.extend_preview = None;
                        self.break_preview = None;
                        if pressed {
                            self.trim_drag_active = true;
                            self.trim_drag_last_pos = world_opt;
                        }
                        if self.trim_drag_active && down {
                            if let Some(world) = world_opt {
                                if let Some(prev) = self.trim_drag_last_pos {
                                    self.apply_drag_trim(prev, world);
                                }
                                self.trim_drag_last_pos = Some(world);
                            }
                        }
                        if released || !down {
                            self.trim_drag_active = false;
                            self.trim_drag_last_pos = None;
                        }
                        if let (Some(curve_idx), Some(world)) = (curve_opt, world_opt) {
                            self.trim_preview = trim_preview_points(&self.sketch, curve_idx, world);
                            if clicked {
                                self.apply_trim_at(curve_idx, world);
                            }
                        } else {
                            self.trim_preview = None;
                        }
                    }
                    TrimMode::Extend => {
                        self.trim_preview = None;
                        self.break_preview = None;
                        if let (Some(curve_idx), Some(world)) = (curve_opt, world_opt) {
                            self.extend_preview =
                                extend_preview_points(&self.sketch, curve_idx, world);
                            if clicked {
                                self.apply_extend_at(curve_idx, world);
                            }
                        } else {
                            self.extend_preview = None;
                        }
                    }
                    TrimMode::Break => {
                        self.trim_preview = None;
                        self.extend_preview = None;
                        if let (Some(curve_idx), Some(world)) = (curve_opt, world_opt) {
                            self.break_preview =
                                closest_point_on_polyline(&self.sketch.polyline(curve_idx), world);
                            if clicked {
                                self.apply_break_at(curve_idx, world);
                            }
                        } else {
                            self.break_preview = None;
                        }
                    }
                }
            } else {
                self.trim_preview = None;
                self.extend_preview = None;
                self.break_preview = None;
                if released || !down {
                    self.trim_drag_active = false;
                    self.trim_drag_last_pos = None;
                }
            }
            return;
        }
        if self.tool == Tool::Offset {
            self.active_snap = None;
            if hover.over_viewport() {
                if let (Some(curve_idx), Some(world)) = (
                    self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer),
                    self.unproject(viewport, camera, lens_shift, pointer),
                ) {
                    let side_pt = self.offset_side_point(curve_idx, world);
                    self.offset_preview = offset_preview_points(
                        &self.sketch,
                        &[curve_idx],
                        side_pt,
                        self.offset_options(),
                    );
                    if ctx.input(|input| input.pointer.primary_clicked()) {
                        self.apply_offset_at(curve_idx, world);
                    }
                } else {
                    self.offset_preview.clear();
                }
            } else {
                self.offset_preview.clear();
            }
            return;
        }
        if self.tool == Tool::Pattern {
            match self.pattern_mode {
                PatternMode::Mirror => {
                    self.active_snap = None;
                    if ctx.input(|input| input.pointer.primary_clicked())
                        && hover.over_viewport()
                        && let Some(curve_idx) =
                            self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer)
                    {
                        if self.selected_curves.is_empty() {
                            self.selected_curves.insert(curve_idx);
                        } else if matches!(
                            self.sketch.curves.get(curve_idx).map(|c| &c.kind),
                            Some(CurveKind::Line { .. })
                        ) {
                            self.apply_mirror(curve_idx);
                        }
                    }
                }
                PatternMode::Rectangular => {
                    self.active_snap = None;
                }
                PatternMode::Circular => {
                    let snapped =
                        self.unproject(viewport, camera, lens_shift, pointer).map(|raw| {
                            self.resolve_snap(
                                raw,
                                SnapToolMode::Point { own_points: &[] },
                                &snap_config,
                            )
                        });
                    if ctx.input(|input| input.pointer.primary_clicked())
                        && hover.over_viewport()
                        && let Some(snap) = snapped
                    {
                        self.apply_circular_pattern(snap.pos);
                    }
                }
            }
            return;
        }
        if self.tool == Tool::Fillet {
            self.active_snap = None;
            if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                if let Some(curve_idx) =
                    self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer)
                {
                    if self.selected_curves.len() >= 2 {
                        self.selected_curves.clear();
                    }
                    self.selected_curves.insert(curve_idx);
                    if self.selected_curves.len() == 2 {
                        self.apply_fillet_or_chamfer();
                    }
                }
            }
            return;
        }
        if !self.tool.uses_drag(self.rect_mode, self.circle_mode) {
            self.draft = None;
            self.draft_start_snap = None;
            if self.tool == Tool::Select {
                if let Some(c_tool) = self.active_constraint {
                    self.active_snap = None;
                    if ctx.input(|input| input.pointer.primary_clicked()) && hover.over_viewport() {
                        let include_origin = matches!(c_tool, 2 | 9 | 12 | 13);
                        if let Some(hit) = self.hit_test_at_with_origin(
                            viewport,
                            interaction,
                            camera,
                            lens_shift,
                            pointer,
                            include_origin,
                        ) {
                            self.handle_interactive_constraint_pick(hit);
                        }
                    }
                    return;
                }
                let pressed = ctx.input(|input| input.pointer.primary_pressed());
                let down = ctx.input(|input| input.pointer.primary_down());
                let released = ctx.input(|input| input.pointer.primary_released());
                let clamped_pointer = interaction.clamp(pointer);
                if pressed && hover.over_viewport() {
                    if let Some(dim) =
                        dimension_layouts.iter().find(|d| d.pill_rect.expand(2.0).contains(pointer))
                    {
                        self.clear_selection();
                        self.selected_constraint = Some(dim.index);
                        if !dim.driven {
                            let buf = if dim.kind == DimensionKind::Angle {
                                format!("{:.1}", dim.value)
                            } else {
                                format_dim_value(dim.value)
                            };
                            self.editing_dimension = Some((dim.index, buf, true));
                        }
                        self.drag = None;
                        self.select_box = None;
                        return;
                    }
                    if let Some(badge) =
                        badge_layouts.iter().find(|b| b.rect.expand(2.0).contains(pointer))
                    {
                        self.clear_selection();
                        self.selected_constraint = Some(badge.index);
                        self.editing_dimension = None;
                        self.drag = None;
                        self.select_box = None;
                        return;
                    }
                    let additive =
                        ctx.input(|input| input.modifiers.shift || input.modifiers.command);
                    match self.hit_test_at(viewport, interaction, camera, lens_shift, pointer) {
                        Some(hit) => {
                            self.selected_constraint = None;
                            self.select_box = None;
                            let should_drag = self.apply_click_hit(hit, additive);
                            if should_drag {
                                self.begin_drag(viewport, camera, lens_shift, pointer);
                            } else {
                                self.drag = None;
                            }
                        }
                        None => {
                            self.drag = None;
                            self.select_box = Some((clamped_pointer, clamped_pointer));
                        }
                    }
                } else if down && let Some((_, current)) = &mut self.select_box {
                    *current = clamped_pointer;
                    self.active_snap = None;
                } else if down
                    && let Some(drag) = &mut self.drag
                    && (drag.moved || pointer.distance(drag.start_screen) > 3.0)
                    && let Some(point) =
                        unproject_on_plane(viewport, camera, lens_shift, self.plane, pointer)
                {
                    drag.moved = true;
                    self.drag_to_with_snap(point, &snap_config);
                } else if self.drag.is_none() {
                    self.active_snap = None;
                }
                if released {
                    if let Some((start, _)) = self.select_box.take() {
                        let additive =
                            ctx.input(|input| input.modifiers.shift || input.modifiers.command);
                        if start.distance(clamped_pointer) > 4.0 {
                            self.apply_select_box(
                                viewport,
                                camera,
                                lens_shift,
                                start,
                                clamped_pointer,
                                additive,
                            );
                        } else if !additive {
                            self.clear_selection();
                        }
                    } else if self.drag.is_some() {
                        self.finish_drag();
                    }
                } else if !down && self.select_box.is_some() {
                    self.select_box = None;
                }
            }
            return;
        }
        // Support both SolidCraft-style click-move-click AND click-drag-release.
        let snapped = self.unproject(viewport, camera, lens_shift, pointer).map(|raw| {
            let mut cfg = snap_config;
            if self.tool == Tool::Rectangle && self.draft.is_some() && modifiers.shift {
                cfg.midpoint_only = false;
            }
            let mut res = match (self.tool, self.draft.as_ref()) {
                (Tool::Line, Some(d)) => {
                    let own = [d.start];
                    self.resolve_snap(
                        raw,
                        SnapToolMode::Line { prev: d.start, own_points: &own },
                        &cfg,
                    )
                }
                (_, Some(d)) => {
                    let own = [d.start];
                    self.resolve_snap(raw, SnapToolMode::Point { own_points: &own }, &cfg)
                }
                _ => self.resolve_snap(raw, SnapToolMode::Point { own_points: &[] }, &cfg),
            };
            if self.tool == Tool::Rectangle
                && modifiers.shift
                && let Some(d) = &self.draft
            {
                let delta = res.pos - d.start;
                let side = delta.x.abs().max(delta.y.abs());
                if side > 1.0e-9 {
                    let sx = if delta.x < 0.0 { -1.0 } else { 1.0 };
                    let sy = if delta.y < 0.0 { -1.0 } else { 1.0 };
                    res.pos = Vec2::new(d.start.x + side * sx, d.start.y + side * sy);
                    self.active_snap = Some(res.clone());
                }
            }
            res
        });
        if let (Some(draft), Some(snap)) = (&mut self.draft, &snapped) {
            draft.current = snap.pos;
        }
        if ctx.input(|input| input.pointer.primary_pressed()) && hover.over_viewport() {
            if let Some(snap) = snapped {
                let point = snap.pos;
                if let Some(mut draft) = self.draft.take() {
                    let start_snap = self.draft_start_snap.take();
                    draft.current = point;
                    self.commit_with_snaps(draft, start_snap.as_ref(), Some(&snap));
                } else {
                    self.draft_start_snap = Some(snap);
                    self.draft = Some(Draft { tool: self.tool, start: point, current: point });
                }
            }
        } else if ctx.input(|input| input.pointer.primary_released())
            && let Some(draft) = &self.draft
            && draft.start.dist(draft.current) > 0.5
        {
            let draft = self.draft.take().expect("draft was just read");
            let start_snap = self.draft_start_snap.take();
            self.commit_with_snaps(draft, start_snap.as_ref(), snapped.as_ref());
        }
    }

    fn resolve(&mut self) {
        self.solve_report = Some(solve(&mut self.sketch));
    }

    /// Solve while keeping dragged `pinned` points temporarily fixed at their
    /// cursor target. If pinning makes the system inconsistent (e.g. dragging
    /// the free end of a fixed-length or horizontal line with the other end
    /// anchored), restores pre-solve state and re-solves unpinned so the point
    /// slides smoothly along its constraint locus.
    fn resolve_with_pinned(&mut self, pinned: &[usize]) {
        if pinned.is_empty() {
            self.resolve();
            return;
        }
        let snapshot: Vec<Vec2> = self.sketch.points.iter().map(|p| p.pos).collect();
        let radii: Vec<Option<f64>> = self
            .sketch
            .curves
            .iter()
            .map(|c| match c.kind {
                CurveKind::Circle { r, .. } => Some(r),
                _ => None,
            })
            .collect();
        let mut temporarily_fixed = Vec::new();
        for &idx in pinned {
            if let Some(pt) = self.sketch.points.get_mut(idx)
                && !pt.fixed
            {
                pt.fixed = true;
                temporarily_fixed.push(idx);
            }
        }
        let report = solve(&mut self.sketch);
        for idx in temporarily_fixed {
            if let Some(pt) = self.sketch.points.get_mut(idx) {
                pt.fixed = false;
            }
        }
        if report.status == nodecraft_engine::sketch::SolveStatus::Failed {
            for (pt, pos) in self.sketch.points.iter_mut().zip(snapshot) {
                pt.pos = pos;
            }
            for (curve, r0) in self.sketch.curves.iter_mut().zip(radii) {
                if let (CurveKind::Circle { r, .. }, Some(val)) = (&mut curve.kind, r0) {
                    *r = val;
                }
            }
            self.solve_report = Some(solve(&mut self.sketch));
        } else {
            self.solve_report = Some(report);
        }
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
        self.show_constraints_list(ui, &theme);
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
            let (construction, centerline) = self
                .sketch
                .curves
                .get(index)
                .map(|c| (c.construction, c.centerline))
                .unwrap_or((false, false));
            let points = self.sketch.polyline(index);
            self.draw_styled_polyline(
                &painter,
                viewport,
                camera,
                lens_shift,
                &points,
                Stroke::new(2.0, colour),
                construction,
                centerline,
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
                if cr {
                    let r_new = radius.max(0.01);
                    let mut updated_constraint = false;
                    for con in &mut self.sketch.constraints {
                        if con.driven {
                            continue;
                        }
                        match &mut con.kind {
                            ConstraintKind::Radius { c: ci, value } if *ci == curve_idx => {
                                *value = r_new;
                                updated_constraint = true;
                            }
                            ConstraintKind::Diameter { c: ci, value } if *ci == curve_idx => {
                                *value = r_new * 2.0;
                                updated_constraint = true;
                            }
                            _ => {}
                        }
                    }
                    if !updated_constraint
                        && let (Some(da), Some(db)) =
                            ((pa - pc).normalized(), (pb - pc).normalized())
                    {
                        let new_c = self.sketch.point(c).unwrap_or(pc);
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
            CurveKind::Spline { .. } => {
                if let Some(info) = detect_g2_fillet(&self.sketch, curve_idx) {
                    ui.label(
                        egui::RichText::new("SELECTED G2 FILLET")
                            .size(9.0)
                            .color(theme.with_alpha(theme.muted, 190)),
                    );
                    let mut radius = info.radius;
                    let mut smooth = info.smoothness;
                    let cr = num_row(ui, "g2-fillet-r", "Radius", &mut radius, Some(0.01));
                    let cs = num_row(ui, "g2-fillet-s", "Smooth", &mut smooth, Some(0.25));
                    if cr || cs {
                        let clamped_r = radius.clamp(0.01, info.max_radius.max(0.01));
                        let clamped_s = smooth.clamp(0.25, 1.0);
                        if update_g2_fillet(&mut self.sketch, curve_idx, clamped_r, clamped_s)
                            .is_ok()
                        {
                            self.resolve();
                            self.dirty = true;
                        }
                    }
                }
            }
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
        if self.selected_point.is_none()
            && self.selected_points.is_empty()
            && self.selected_curves.len() == 1
        {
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
            for &point in &self.selected_points {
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
            }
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
        let disabled = SnapConfig { enabled: false, ..SnapConfig::default() };
        self.drag_to_with_snap(pointer, &disabled);
    }

    fn drag_to_with_snap(&mut self, pointer: Vec2, config: &SnapConfig) {
        self.active_snap = None;
        self.drag_snap_moving_point = None;
        self.drag_snap_curve = None;

        // Gather drag snap context before mutating sketch geometry.
        let mut pinned = Vec::new();
        let drag_start = match &self.drag {
            Some(d) => d.start,
            None => return,
        };
        let raw_delta = pointer - drag_start;

        match self.drag.as_ref().map(|d| &d.kind) {
            Some(SketchDragKind::MovePoints(points)) => {
                let points_owned = points.clone();
                let moving: Vec<(usize, Vec2)> =
                    points_owned.iter().map(|&(idx, orig)| (idx, orig + raw_delta)).collect();
                let exclude: Vec<usize> = points_owned.iter().map(|&(idx, _)| idx).collect();
                let dragged_curve = (self.selected_curves.len() == 1
                    && self.selected_point.is_none()
                    && self.selected_points.is_empty())
                .then(|| *self.selected_curves.iter().next().unwrap());

                let mut snap_offset = Vec2::ZERO;
                if config.enabled
                    && let Some(snap) = self.snap_engine.snap_drag(
                        &self.sketch,
                        pointer,
                        SnapToolMode::Drag {
                            moving: &moving,
                            exclude: &exclude,
                            dragged_curve,
                            delta: raw_delta,
                        },
                        config,
                    )
                {
                    if let Some(AutoConstraint::CoincidentPoints { moving: mi, .. }) =
                        snap.auto_constraints.first().copied()
                        && let Some(&(_, mp)) = moving.iter().find(|&&(idx, _)| idx == mi)
                    {
                        snap_offset = snap.pos - mp;
                        self.drag_snap_moving_point = Some(mi);
                    } else if snap
                        .auto_constraints
                        .iter()
                        .any(|ac| matches!(ac, AutoConstraint::TangentToCurve(_)))
                        && let Some(dci) = dragged_curve
                        && let Some(CurveKind::Line { a, b }) =
                            self.sketch.curves.get(dci).map(|c| c.kind.clone())
                        && let (Some(pa), Some(pb)) = (self.sketch.point(a), self.sketch.point(b))
                        && let Some(dir) = (pb - pa).normalized()
                    {
                        let a_m = pa + raw_delta;
                        let foot = a_m + dir * (snap.pos - a_m).dot(dir);
                        snap_offset = snap.pos - foot;
                        self.drag_snap_curve = Some(dci);
                    } else if let Some(&(mi, mp)) = moving
                        .iter()
                        .min_by(|a, b| a.1.dist(snap.pos).total_cmp(&b.1.dist(snap.pos)))
                    {
                        snap_offset = snap.pos - mp;
                        self.drag_snap_moving_point = Some(mi);
                    }
                    self.active_snap = Some(snap);
                }

                let final_delta = raw_delta + snap_offset;
                for (index, origin) in points_owned {
                    if let Some(point) = self.sketch.points.get_mut(index) {
                        point.pos = origin + final_delta;
                        pinned.push(index);
                    }
                }
            }
            Some(SketchDragKind::ResizeCircle { curve, center, start_radius }) => {
                let (curve, center, start_radius) = (*curve, *center, *start_radius);
                let delta_r = center.dist(pointer) - center.dist(drag_start);
                let mut new_r = (start_radius + delta_r).max(0.1);
                let exclude: Vec<usize> =
                    self.sketch.curves.get(curve).map(|c| c.kind.point_ids()).unwrap_or_default();
                if config.enabled
                    && let Some(snap) = self.snap_engine.snap_drag(
                        &self.sketch,
                        pointer,
                        SnapToolMode::Drag {
                            moving: &[],
                            exclude: &exclude,
                            dragged_curve: Some(curve),
                            delta: raw_delta,
                        },
                        config,
                    )
                {
                    let snapped_r = center.dist(snap.pos);
                    if snapped_r.is_finite() && snapped_r > 0.1 {
                        new_r = snapped_r;
                    }
                    self.drag_snap_curve = Some(curve);
                    self.active_snap = Some(snap);
                }
                if let Some(CurveKind::Circle { r, .. }) =
                    self.sketch.curves.get_mut(curve).map(|c| &mut c.kind)
                {
                    *r = new_r;
                }
            }
            Some(SketchDragKind::ResizeArc { a, b, center, dir_a, dir_b, start_radius }) => {
                let (a, b, center, dir_a, dir_b, start_radius) =
                    (*a, *b, *center, *dir_a, *dir_b, *start_radius);
                let delta_r = center.dist(pointer) - center.dist(drag_start);
                let new_r = (start_radius + delta_r).max(0.1);
                if let Some(pt) = self.sketch.points.get_mut(a)
                    && !pt.fixed
                {
                    pt.pos = center + dir_a * new_r;
                }
                if let Some(pt) = self.sketch.points.get_mut(b)
                    && !pt.fixed
                {
                    pt.pos = center + dir_b * new_r;
                }
            }
            Some(SketchDragKind::ResizeEllipse { curve, center, minor_axis, start_radius }) => {
                let (curve, center, minor_axis, start_radius) =
                    (*curve, *center, *minor_axis, *start_radius);
                let delta_r = (pointer - center).dot(minor_axis).abs()
                    - (drag_start - center).dot(minor_axis).abs();
                let new_r = (start_radius + delta_r).max(0.1);
                if let Some(CurveKind::Ellipse { r, .. }) =
                    self.sketch.curves.get_mut(curve).map(|c| &mut c.kind)
                {
                    *r = new_r;
                }
            }
            None => return,
        }
        // Keep constraints satisfied live while dragging: pin the moved points
        // so connected geometry follows smoothly, falling back to unpinned
        // projection when the dragged point hits a fixed constraint locus.
        self.resolve_with_pinned(&pinned);
    }

    fn finish_drag(&mut self) {
        let Some(drag) = self.drag.take() else { return };
        let snap = self.active_snap.take();
        let moving_pt = self.drag_snap_moving_point.take();
        let dragged_curve = self.drag_snap_curve.take();
        if !drag.moved {
            return;
        }
        if let Some(snap) = snap {
            for &ac in &snap.auto_constraints {
                match ac {
                    AutoConstraint::CoincidentPoints { moving, target } => {
                        self.sketch.try_add_auto_constraint(ConstraintKind::Coincident {
                            a: moving,
                            b: target,
                        });
                    }
                    AutoConstraint::MidpointOfLine(l) => {
                        if let Some(p) = moving_pt {
                            self.sketch.try_add_auto_constraint(ConstraintKind::Midpoint { p, l });
                        }
                    }
                    AutoConstraint::PointOnLine(l) => {
                        if let Some(p) = moving_pt {
                            self.sketch
                                .try_add_auto_constraint(ConstraintKind::PointOnLine { p, l });
                        }
                    }
                    AutoConstraint::PointOnCircle(c) => {
                        if let Some(p) = moving_pt {
                            self.sketch
                                .try_add_auto_constraint(ConstraintKind::PointOnCircle { p, c });
                        }
                    }
                    AutoConstraint::TangentToCurve(ci) => {
                        if let Some(dc) = dragged_curve
                            && dc != ci
                        {
                            self.sketch
                                .try_add_auto_constraint(ConstraintKind::Tangent { a: dc, b: ci });
                        }
                    }
                    _ => {}
                }
            }
        }
        self.resolve();
        self.dirty = true;
    }

    fn cancel_drag(&mut self) {
        let Some(drag) = self.drag.take() else { return };
        if !drag.moved {
            return;
        }
        match drag.kind {
            SketchDragKind::MovePoints(points) => {
                for (index, origin) in points {
                    if let Some(point) = self.sketch.points.get_mut(index) {
                        point.pos = origin;
                    }
                }
            }
            SketchDragKind::ResizeCircle { curve, start_radius, .. } => {
                if let Some(CurveKind::Circle { r, .. }) =
                    self.sketch.curves.get_mut(curve).map(|c| &mut c.kind)
                {
                    *r = start_radius;
                }
            }
            SketchDragKind::ResizeArc { a, b, center, dir_a, dir_b, start_radius } => {
                if let Some(pt) = self.sketch.points.get_mut(a)
                    && !pt.fixed
                {
                    pt.pos = center + dir_a * start_radius;
                }
                if let Some(pt) = self.sketch.points.get_mut(b)
                    && !pt.fixed
                {
                    pt.pos = center + dir_b * start_radius;
                }
            }
            SketchDragKind::ResizeEllipse { curve, start_radius, .. } => {
                if let Some(CurveKind::Ellipse { r, .. }) =
                    self.sketch.curves.get_mut(curve).map(|c| &mut c.kind)
                {
                    *r = start_radius;
                }
            }
        }
        self.resolve();
    }

    fn clear_sketch(&mut self) {
        let view = self.sketch.view.clone();
        self.sketch = Sketch::default();
        self.sketch.view = view;
        self.draft = None;
        self.arc_draft = None;
        self.multi_draft = None;
        self.clear_selection();
        self.cancel_active_constraint();
        self.editing_dimension = None;
        self.clear_tool_previews();
        self.drag = None;
        self.select_box = None;
        self.draw_type = 0;
        self.clear_sketch_armed = false;
        self.clear_snap_state();
        self.resolve();
        self.dirty = true;
    }

    fn delete_selection(&mut self) {
        if let Some(c_idx) = self.selected_constraint.take() {
            self.delete_constraint(c_idx);
            return;
        }
        let changed = if !self.selected_curves.is_empty() {
            let curves: Vec<usize> = self.selected_curves.iter().copied().collect();
            self.sketch.remove_curves(&curves);
            true
        } else {
            let mut pts: Vec<usize> = self.selected_points.iter().copied().collect();
            if let Some(point) = self.selected_point {
                pts.push(point);
            }
            pts.sort_unstable();
            pts.dedup();
            pts.retain(|idx| self.sketch.points.get(*idx).is_some_and(|p| p.id != "origin"));
            if pts.is_empty() {
                false
            } else {
                self.sketch.remove_points(&pts);
                true
            }
        };
        if changed {
            self.clear_selection();
            self.editing_dimension = None;
            self.resolve();
            self.dirty = true;
        }
    }

    fn delete_constraint(&mut self, index: usize) -> bool {
        if index >= self.sketch.constraints.len() {
            return false;
        }
        let removed = self.sketch.constraints.remove(index);
        if let ConstraintKind::Fix { p } = removed.kind
            && let Some(pt) = self.sketch.points.get_mut(p)
            && pt.id != "origin"
            && !self
                .sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Fix { p: other } if other == p))
        {
            pt.fixed = false;
        }
        if let Some(sel) = self.selected_constraint {
            if sel == index {
                self.selected_constraint = None;
            } else if sel > index {
                self.selected_constraint = Some(sel - 1);
            }
        }
        if let Some((ed_idx, _, _)) = &self.editing_dimension {
            if *ed_idx == index {
                self.editing_dimension = None;
            } else if *ed_idx > index
                && let Some((idx_mut, _, _)) = &mut self.editing_dimension
            {
                *idx_mut -= 1;
            }
        }
        self.resolve();
        self.dirty = true;
        true
    }

    fn set_dimension_value(&mut self, index: usize, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        let Some(constraint) = self.sketch.constraints.get_mut(index) else {
            return false;
        };
        if constraint.driven {
            return false;
        }
        match &mut constraint.kind {
            ConstraintKind::Length { value: v, .. }
            | ConstraintKind::Distance { value: v, .. }
            | ConstraintKind::Radius { value: v, .. }
            | ConstraintKind::Diameter { value: v, .. } => {
                if value <= 0.0 {
                    return false;
                }
                *v = value;
            }
            ConstraintKind::DistanceX { value: v, .. }
            | ConstraintKind::DistanceY { value: v, .. } => {
                *v = value;
            }
            ConstraintKind::Angle { value: v, .. } => {
                if value.abs() > 360.0 {
                    return false;
                }
                *v = value;
            }
            _ => return false,
        }
        self.resolve();
        self.dirty = true;
        true
    }

    fn active_constraint_hint(&self, index: usize) -> &'static str {
        let has_pending_pt = self.pending_constraint_point.is_some();
        let has_pending_pt2 = self.pending_constraint_point_2.is_some();
        let has_pending_cv = self.pending_constraint_curve.is_some();
        match index {
            0 => "Horizontal: click a line · Esc to cancel",
            1 => "Vertical: click a line · Esc to cancel",
            2 => {
                if has_pending_pt {
                    "Coincident: click 2nd point, a line, or a circle/arc · Esc to cancel"
                } else if has_pending_cv {
                    "Point on Curve: click a point · Esc to cancel"
                } else {
                    "Coincident: click 2 points (or point + line/circle/arc) · Esc to cancel"
                }
            }
            3 => {
                if has_pending_cv {
                    "Equal: click 2nd matching curve · Esc to cancel"
                } else {
                    "Equal: click 2 lines or 2 circles/arcs · Esc to cancel"
                }
            }
            4 => {
                if has_pending_cv {
                    "Parallel: click 2nd line · Esc to cancel"
                } else {
                    "Parallel: click 2 lines · Esc to cancel"
                }
            }
            5 => {
                if has_pending_cv {
                    "Perpendicular: click 2nd line · Esc to cancel"
                } else {
                    "Perpendicular: click 2 lines · Esc to cancel"
                }
            }
            6 => {
                if has_pending_cv {
                    "Tangent: click 2nd curve (line/circle/arc) · Esc to cancel"
                } else {
                    "Tangent: click line + circle/arc or 2 circles/arcs · Esc to cancel"
                }
            }
            7 => {
                if has_pending_cv {
                    "Concentric: click 2nd circle/arc/ellipse · Esc to cancel"
                } else {
                    "Concentric: click 2 circles/arcs/ellipses · Esc to cancel"
                }
            }
            8 => {
                if has_pending_cv {
                    "Collinear: click 2nd line · Esc to cancel"
                } else {
                    "Collinear: click 2 lines · Esc to cancel"
                }
            }
            9 => {
                if has_pending_pt {
                    "Distance: click 2nd point · Esc to cancel"
                } else {
                    "Length / Distance: click a line or 2 points · Esc to cancel"
                }
            }
            10 => "Radius: click a circle or arc · Esc to cancel",
            11 => "Fix: click a point to lock · Esc to cancel",
            12 => {
                if has_pending_pt {
                    "Midpoint: click a line · Esc to cancel"
                } else if has_pending_cv {
                    "Midpoint: click a point · Esc to cancel"
                } else {
                    "Midpoint: click a point and a line · Esc to cancel"
                }
            }
            13 => {
                if has_pending_pt && has_pending_pt2 {
                    "Symmetry: click the mirror line · Esc to cancel"
                } else if has_pending_pt && has_pending_cv {
                    "Symmetry: click 2nd point · Esc to cancel"
                } else if has_pending_pt {
                    "Symmetry: click 2nd point (or mirror line) · Esc to cancel"
                } else {
                    "Symmetry: click 2 points and a mirror line · Esc to cancel"
                }
            }
            14 => {
                if has_pending_cv {
                    "Angle: click 2nd line · Esc to cancel"
                } else {
                    "Angle: click 2 lines · Esc to cancel"
                }
            }
            _ => "Select entity · Esc to cancel",
        }
    }

    fn selected_points_list(&self) -> Vec<usize> {
        let mut pts: Vec<usize> = self.selected_points.iter().copied().collect();
        if let Some(p) = self.selected_point {
            pts.push(p);
        }
        pts.sort_unstable();
        pts.dedup();
        pts
    }

    fn is_line(&self, index: usize) -> bool {
        matches!(self.sketch.curves.get(index).map(|c| &c.kind), Some(CurveKind::Line { .. }))
    }

    fn is_round(&self, index: usize) -> bool {
        matches!(
            self.sketch.curves.get(index).map(|c| &c.kind),
            Some(CurveKind::Circle { .. } | CurveKind::Arc { .. })
        )
    }

    fn is_concentric_target(&self, index: usize) -> bool {
        matches!(
            self.sketch.curves.get(index).map(|c| &c.kind),
            Some(CurveKind::Circle { .. } | CurveKind::Arc { .. } | CurveKind::Ellipse { .. })
        )
    }

    fn curve_radius(&self, index: usize) -> Option<f64> {
        match self.sketch.curves.get(index)?.kind {
            CurveKind::Circle { r, .. } => Some(r),
            CurveKind::Arc { c, a, .. } => {
                let pc = self.sketch.point(c)?;
                let pa = self.sketch.point(a)?;
                Some(pc.dist(pa))
            }
            _ => None,
        }
    }

    fn line_endpoints(&self, index: usize) -> Option<(usize, usize)> {
        match self.sketch.curves.get(index)?.kind {
            CurveKind::Line { a, b } => Some((a, b)),
            _ => None,
        }
    }

    fn line_angle_degrees(&self, a: usize, b: usize) -> Option<f64> {
        let (a0, b0) = self.line_endpoints(a)?;
        let (a1, b1) = self.line_endpoints(b)?;
        let (pa0, pb0) = (self.sketch.point(a0)?, self.sketch.point(b0)?);
        let (pa1, pb1) = (self.sketch.point(a1)?, self.sketch.point(b1)?);
        let da = pb0 - pa0;
        let db = pb1 - pa1;
        if da.length() <= 1.0e-9 || db.length() <= 1.0e-9 {
            return None;
        }
        let ang_a = da.y.atan2(da.x);
        let ang_b = db.y.atan2(db.x);
        let mut deg = (ang_b - ang_a).to_degrees().rem_euclid(360.0);
        if deg > 180.0 {
            deg = 360.0 - deg;
        }
        Some(deg)
    }

    fn commit_new_constraint(&mut self, kind: ConstraintKind, open_dim_editor: bool) -> bool {
        let dim_buf = match &kind {
            ConstraintKind::Length { value, .. }
            | ConstraintKind::Distance { value, .. }
            | ConstraintKind::DistanceX { value, .. }
            | ConstraintKind::DistanceY { value, .. }
            | ConstraintKind::Radius { value, .. }
            | ConstraintKind::Diameter { value, .. } => Some(format_dim_value(*value)),
            ConstraintKind::Angle { value, .. } => Some(format!("{value:.1}")),
            _ => None,
        };
        if let ConstraintKind::Fix { p } = kind
            && let Some(pt) = self.sketch.points.get_mut(p)
        {
            pt.fixed = true;
        }
        let Ok(idx) = self.sketch.add_constraint(kind, None) else {
            return false;
        };
        self.selected_constraint = Some(idx);
        self.resolve();
        self.dirty = true;
        if open_dim_editor && let Some(buf) = dim_buf {
            self.editing_dimension = Some((idx, buf, true));
        }
        true
    }

    fn try_apply_constraint_from_selection(&mut self, index: usize) -> bool {
        let pts = self.selected_points_list();
        match index {
            0 => {
                let Some(l) = self.selected_line() else { return false };
                self.commit_new_constraint(ConstraintKind::Horizontal { l }, false)
            }
            1 => {
                let Some(l) = self.selected_line() else { return false };
                self.commit_new_constraint(ConstraintKind::Vertical { l }, false)
            }
            2 => {
                if pts.len() == 2 && pts[0] != pts[1] {
                    self.commit_new_constraint(
                        ConstraintKind::Coincident { a: pts[0], b: pts[1] },
                        false,
                    )
                } else if pts.len() == 1 && self.selected_curves.len() == 1 {
                    if let Some(l) = self.selected_line() {
                        self.commit_new_constraint(
                            ConstraintKind::PointOnLine { p: pts[0], l },
                            false,
                        )
                    } else if let Some((c, _)) = self.selected_round() {
                        self.commit_new_constraint(
                            ConstraintKind::PointOnCircle { p: pts[0], c },
                            false,
                        )
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            3 => {
                let pair = self.selected_line_pair().or_else(|| self.selected_round_pair());
                let Some((a, b)) = pair else { return false };
                self.commit_new_constraint(ConstraintKind::Equal { a, b }, false)
            }
            4 => {
                let Some((a, b)) = self.selected_line_pair() else { return false };
                self.commit_new_constraint(ConstraintKind::Parallel { a, b }, false)
            }
            5 => {
                let Some((a, b)) = self.selected_line_pair() else { return false };
                self.commit_new_constraint(ConstraintKind::Perpendicular { a, b }, false)
            }
            6 => {
                let Some((a, b)) = self.selected_tangent_pair() else { return false };
                self.commit_new_constraint(ConstraintKind::Tangent { a, b }, false)
            }
            7 => {
                let Some((a, b)) = self.selected_concentric_pair() else { return false };
                self.commit_new_constraint(ConstraintKind::Concentric { a, b }, false)
            }
            8 => {
                let Some((a, b)) = self.selected_line_pair() else { return false };
                self.commit_new_constraint(ConstraintKind::Collinear { a, b }, false)
            }
            9 => {
                if let Some(l) = self.selected_line()
                    && let Some((a, b)) = self.line_endpoints(l)
                    && let (Some(pa), Some(pb)) = (self.sketch.point(a), self.sketch.point(b))
                {
                    return self.commit_new_constraint(
                        ConstraintKind::Length { l, value: pa.dist(pb) },
                        true,
                    );
                }
                if pts.len() == 2
                    && pts[0] != pts[1]
                    && let (Some(pa), Some(pb)) =
                        (self.sketch.point(pts[0]), self.sketch.point(pts[1]))
                {
                    return self.commit_new_constraint(
                        ConstraintKind::Distance { a: pts[0], b: pts[1], value: pa.dist(pb) },
                        true,
                    );
                }
                false
            }
            10 => {
                let Some((c, value)) = self.selected_round() else { return false };
                self.commit_new_constraint(ConstraintKind::Radius { c, value }, true)
            }
            11 => {
                if pts.is_empty() {
                    return false;
                }
                let mut applied = false;
                for p in pts {
                    let already_fixed =
                        self.sketch.constraints.iter().any(
                            |c| matches!(c.kind, ConstraintKind::Fix { p: other } if other == p),
                        );
                    if !already_fixed {
                        if let Some(pt) = self.sketch.points.get_mut(p) {
                            pt.fixed = true;
                        }
                        if self.sketch.add_constraint(ConstraintKind::Fix { p }, None).is_ok() {
                            applied = true;
                        }
                    } else if let Some(pt) = self.sketch.points.get_mut(p) {
                        pt.fixed = true;
                        applied = true;
                    }
                }
                if applied {
                    self.resolve();
                    self.dirty = true;
                }
                applied
            }
            12 => {
                if pts.len() == 1
                    && self.selected_curves.len() == 1
                    && let Some(l) = self.selected_line()
                {
                    self.commit_new_constraint(ConstraintKind::Midpoint { p: pts[0], l }, false)
                } else {
                    false
                }
            }
            13 => {
                if pts.len() == 2
                    && pts[0] != pts[1]
                    && let Some(line) = self.selected_line()
                {
                    self.commit_new_constraint(
                        ConstraintKind::Symmetric { a: pts[0], b: pts[1], line },
                        false,
                    )
                } else {
                    false
                }
            }
            14 => {
                let Some((a, b)) = self.selected_line_pair() else { return false };
                let Some(value) = self.line_angle_degrees(a, b) else { return false };
                self.commit_new_constraint(ConstraintKind::Angle { a, b, value }, true)
            }
            _ => false,
        }
    }

    /// Apply the constraint dock's button at `index`. If the current selection
    /// already satisfies the constraint it is applied immediately; otherwise
    /// toggles interactive click-to-apply mode for that constraint tool.
    fn apply_constraint(&mut self, index: usize) {
        if index >= CONSTRAINTS.len() {
            return;
        }
        if self.try_apply_constraint_from_selection(index) {
            self.cancel_active_constraint();
            return;
        }
        self.pending_constraint_point = None;
        self.pending_constraint_point_2 = None;
        self.pending_constraint_curve = None;
        self.tool = Tool::Select;
        self.options_open = false;
        self.active_constraint =
            if self.active_constraint == Some(index) { None } else { Some(index) };
    }

    fn handle_interactive_constraint_pick(&mut self, hit: SketchHit) {
        let Some(c_tool) = self.active_constraint else { return };
        match c_tool {
            0 => {
                if let SketchHit::Curve(l) = hit
                    && self.is_line(l)
                    && self.commit_new_constraint(ConstraintKind::Horizontal { l }, false)
                {
                    self.cancel_active_constraint();
                }
            }
            1 => {
                if let SketchHit::Curve(l) = hit
                    && self.is_line(l)
                    && self.commit_new_constraint(ConstraintKind::Vertical { l }, false)
                {
                    self.cancel_active_constraint();
                }
            }
            2 => match hit {
                SketchHit::Point(p) => {
                    if let Some(a) = self.pending_constraint_point {
                        if a != p
                            && self.commit_new_constraint(
                                ConstraintKind::Coincident { a, b: p },
                                false,
                            )
                        {
                            self.cancel_active_constraint();
                        }
                    } else if let Some(c) = self.pending_constraint_curve {
                        let kind = if self.is_line(c) {
                            ConstraintKind::PointOnLine { p, l: c }
                        } else {
                            ConstraintKind::PointOnCircle { p, c }
                        };
                        if self.commit_new_constraint(kind, false) {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_point = Some(p);
                    }
                }
                SketchHit::Curve(c) if self.is_line(c) || self.is_round(c) => {
                    if let Some(p) = self.pending_constraint_point {
                        let kind = if self.is_line(c) {
                            ConstraintKind::PointOnLine { p, l: c }
                        } else {
                            ConstraintKind::PointOnCircle { p, c }
                        };
                        if self.commit_new_constraint(kind, false) {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
                _ => {}
            },
            3 => {
                if let SketchHit::Curve(c) = hit
                    && (self.is_line(c) || self.is_round(c))
                {
                    if let Some(a) = self.pending_constraint_curve {
                        let compatible = (self.is_line(a) && self.is_line(c))
                            || (self.is_round(a) && self.is_round(c));
                        if a != c
                            && compatible
                            && self.commit_new_constraint(ConstraintKind::Equal { a, b: c }, false)
                        {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
            }
            4 | 5 | 8 => {
                if let SketchHit::Curve(c) = hit
                    && self.is_line(c)
                {
                    if let Some(a) = self.pending_constraint_curve {
                        if a != c {
                            let kind = match c_tool {
                                4 => ConstraintKind::Parallel { a, b: c },
                                5 => ConstraintKind::Perpendicular { a, b: c },
                                _ => ConstraintKind::Collinear { a, b: c },
                            };
                            if self.commit_new_constraint(kind, false) {
                                self.cancel_active_constraint();
                            }
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
            }
            6 => {
                if let SketchHit::Curve(c) = hit
                    && (self.is_line(c) || self.is_round(c))
                {
                    if let Some(a) = self.pending_constraint_curve {
                        let valid = a != c && (self.is_round(a) || self.is_round(c));
                        if valid
                            && self
                                .commit_new_constraint(ConstraintKind::Tangent { a, b: c }, false)
                        {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
            }
            7 => {
                if let SketchHit::Curve(c) = hit
                    && self.is_concentric_target(c)
                {
                    if let Some(a) = self.pending_constraint_curve {
                        if a != c
                            && self.commit_new_constraint(
                                ConstraintKind::Concentric { a, b: c },
                                false,
                            )
                        {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
            }
            9 => match hit {
                SketchHit::Curve(l) if self.is_line(l) => {
                    if let Some((a, b)) = self.line_endpoints(l)
                        && let (Some(pa), Some(pb)) = (self.sketch.point(a), self.sketch.point(b))
                        && self.commit_new_constraint(
                            ConstraintKind::Length { l, value: pa.dist(pb) },
                            true,
                        )
                    {
                        self.cancel_active_constraint();
                    }
                }
                SketchHit::Point(p) => {
                    if let Some(a) = self.pending_constraint_point {
                        if a != p
                            && let (Some(pa), Some(pb)) =
                                (self.sketch.point(a), self.sketch.point(p))
                            && self.commit_new_constraint(
                                ConstraintKind::Distance { a, b: p, value: pa.dist(pb) },
                                true,
                            )
                        {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_point = Some(p);
                    }
                }
                _ => {}
            },
            10 => {
                if let SketchHit::Curve(c) = hit
                    && let Some(value) = self.curve_radius(c)
                    && self.commit_new_constraint(ConstraintKind::Radius { c, value }, true)
                {
                    self.cancel_active_constraint();
                }
            }
            11 => {
                if let SketchHit::Point(p) = hit
                    && self.commit_new_constraint(ConstraintKind::Fix { p }, false)
                {
                    self.cancel_active_constraint();
                }
            }
            12 => match hit {
                SketchHit::Point(p) => {
                    if let Some(l) = self.pending_constraint_curve {
                        if self.commit_new_constraint(ConstraintKind::Midpoint { p, l }, false) {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_point = Some(p);
                    }
                }
                SketchHit::Curve(l) if self.is_line(l) => {
                    if let Some(p) = self.pending_constraint_point {
                        if self.commit_new_constraint(ConstraintKind::Midpoint { p, l }, false) {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(l);
                    }
                }
                _ => {}
            },
            13 => match hit {
                SketchHit::Point(p) => {
                    if self.pending_constraint_point.is_none() {
                        self.pending_constraint_point = Some(p);
                    } else if self.pending_constraint_point != Some(p)
                        && self.pending_constraint_point_2.is_none()
                    {
                        self.pending_constraint_point_2 = Some(p);
                    }
                    if let (Some(a), Some(b), Some(line)) = (
                        self.pending_constraint_point,
                        self.pending_constraint_point_2,
                        self.pending_constraint_curve,
                    ) && self
                        .commit_new_constraint(ConstraintKind::Symmetric { a, b, line }, false)
                    {
                        self.cancel_active_constraint();
                    }
                }
                SketchHit::Curve(line) if self.is_line(line) => {
                    self.pending_constraint_curve = Some(line);
                    if let (Some(a), Some(b)) =
                        (self.pending_constraint_point, self.pending_constraint_point_2)
                        && self
                            .commit_new_constraint(ConstraintKind::Symmetric { a, b, line }, false)
                    {
                        self.cancel_active_constraint();
                    }
                }
                _ => {}
            },
            14 => {
                if let SketchHit::Curve(c) = hit
                    && self.is_line(c)
                {
                    if let Some(a) = self.pending_constraint_curve {
                        if a != c
                            && let Some(value) = self.line_angle_degrees(a, c)
                            && self.commit_new_constraint(
                                ConstraintKind::Angle { a, b: c, value },
                                true,
                            )
                        {
                            self.cancel_active_constraint();
                        }
                    } else {
                        self.pending_constraint_curve = Some(c);
                    }
                }
            }
            _ => {}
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

    fn selected_tangent_pair(&self) -> Option<(usize, usize)> {
        let valid: Vec<usize> = self
            .selected_curves
            .iter()
            .copied()
            .filter(|&i| self.is_line(i) || self.is_round(i))
            .collect();
        if valid.len() != 2 {
            return None;
        }
        let (a, b) = (valid[0], valid[1]);
        (a != b && (self.is_round(a) || self.is_round(b))).then_some((a, b))
    }

    fn selected_concentric_pair(&self) -> Option<(usize, usize)> {
        let mut targets =
            self.selected_curves.iter().copied().filter(|&index| self.is_concentric_target(index));
        let a = targets.next()?;
        let b = targets.next()?;
        (a != b).then_some((a, b))
    }

    fn selected_line_pair(&self) -> Option<(usize, usize)> {
        let mut lines: Vec<usize> =
            self.selected_curves.iter().copied().filter(|&index| self.is_line(index)).collect();
        lines.sort_unstable();
        if lines.len() < 2 || lines[0] == lines[1] {
            return None;
        }
        Some((lines[0], lines[1]))
    }

    fn selected_round(&self) -> Option<(usize, f64)> {
        self.selected_curves
            .iter()
            .copied()
            .find_map(|index| self.curve_radius(index).map(|r| (index, r)))
    }

    fn selected_round_pair(&self) -> Option<(usize, usize)> {
        let mut rounds = self.selected_curves.iter().copied().filter(|&index| self.is_round(index));
        let a = rounds.next()?;
        let b = rounds.next()?;
        (a != b).then_some((a, b))
    }

    fn show_constraints_list(&mut self, ui: &mut egui::Ui, theme: &crate::theme::Theme) {
        if self.sketch.constraints.is_empty() {
            return;
        }
        ui.add_space(8.0);
        let unmet: HashSet<usize> = self
            .solve_report
            .as_ref()
            .map(|r| r.unmet.iter().copied().collect())
            .unwrap_or_default();
        let mut pending_delete: Option<usize> = None;
        let mut pending_edit: Option<(usize, f64)> = None;
        let mut pending_select: Option<usize> = None;
        egui::CollapsingHeader::new(
            egui::RichText::new("CONSTRAINTS").size(10.0).color(theme.color(theme.muted)),
        )
        .default_open(true)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            for (idx, constraint) in self.sketch.constraints.iter().enumerate() {
                let is_unmet = unmet.contains(&idx);
                let is_selected = self.selected_constraint == Some(idx);
                let label_color = if is_unmet {
                    egui::Color32::from_rgb(245, 92, 92)
                } else if is_selected {
                    theme.color(theme.highlight)
                } else {
                    theme.color(theme.text)
                };
                let name = constraint_display_name(&constraint.kind);
                let dim_info = match constraint.kind {
                    ConstraintKind::Length { value, .. }
                    | ConstraintKind::Distance { value, .. }
                    | ConstraintKind::Radius { value, .. }
                    | ConstraintKind::Diameter { value, .. } => Some((
                        value,
                        nodecraft_node_contract::NumberKind::Length,
                        Some(0.01),
                        Some(1.0e6),
                    )),
                    ConstraintKind::DistanceX { value, .. }
                    | ConstraintKind::DistanceY { value, .. } => {
                        Some((value, nodecraft_node_contract::NumberKind::Length, None, None))
                    }
                    ConstraintKind::Angle { value, .. } => Some((
                        value,
                        nodecraft_node_contract::NumberKind::Angle,
                        Some(-360.0),
                        Some(360.0),
                    )),
                    _ => None,
                };
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::Label::new(egui::RichText::new(name).size(11.0).color(label_color))
                            .sense(egui::Sense::click()),
                    );
                    if resp.clicked() {
                        pending_select = Some(idx);
                    }
                    if let Some((mut val, num_kind, min_v, max_v)) = dim_info {
                        if constraint.driven {
                            let text = if matches!(constraint.kind, ConstraintKind::Angle { .. }) {
                                format!("({val:.1}°)")
                            } else {
                                format!("({})", format_dim_value(val))
                            };
                            ui.label(
                                egui::RichText::new(text)
                                    .size(11.0)
                                    .color(theme.color(theme.muted)),
                            );
                        } else {
                            let id = egui::Id::new(("sketch-constraint-dim", idx));
                            let mut drag = crate::expression_input::number_drag(
                                ui, &mut val, num_kind, 0.1, 2, id, None,
                            );
                            if let (Some(lo), Some(hi)) = (min_v, max_v) {
                                drag = drag.range(lo..=hi);
                            }
                            let mut dresp = ui.add(drag);
                            crate::widgets::locked_number_drag(
                                ui, &mut dresp, &mut val, 0.1, 2, min_v, max_v,
                            );
                            crate::expression_input::remember_rect(id, dresp.rect);
                            if dresp.changed() {
                                pending_edit = Some((idx, val));
                            }
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (rect, del) =
                            ui.allocate_exact_size(EVec2::new(18.0, 18.0), egui::Sense::click());
                        let tint = if del.hovered() {
                            egui::Color32::from_rgb(245, 92, 92)
                        } else {
                            theme.color(theme.muted)
                        };
                        if del.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            ui.painter().rect_filled(
                                rect,
                                egui::CornerRadius::same(4),
                                egui::Color32::from_rgba_unmultiplied(245, 92, 92, 36),
                            );
                        }
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            "×",
                            egui::FontId::proportional(13.0),
                            tint,
                        );
                        if del.on_hover_text("Delete constraint").clicked() {
                            pending_delete = Some(idx);
                        }
                    });
                });
            }
        });
        if let Some(idx) = pending_select {
            self.clear_selection();
            self.selected_constraint = Some(idx);
        }
        if let Some((idx, val)) = pending_edit {
            self.set_dimension_value(idx, val);
        }
        if let Some(idx) = pending_delete {
            self.delete_constraint(idx);
        }
    }

    fn show_dimension_editor(
        &mut self,
        ctx: &egui::Context,
        interaction: Rect,
        dims: &[DimensionLayout],
        theme: &crate::theme::Theme,
    ) -> Option<Rect> {
        let (edit_idx, mut buf, mut needs_focus) = self.editing_dimension.take()?;
        let Some(dim) = dims.iter().find(|d| d.index == edit_idx) else {
            return None;
        };
        let editor_pos = interaction.clamp(dim.pill_rect.center());
        let mut keep_open = true;
        let mut commit_value: Option<f64> = None;
        let area_resp = egui::Area::new(egui::Id::new("sketch-dimension-editor"))
            .order(egui::Order::Tooltip)
            .fixed_pos(editor_pos)
            .pivot(egui::Align2::CENTER_CENTER)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(theme.color(theme.popup))
                    .stroke(Stroke::new(1.5, theme.color(theme.accent)))
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(4, 2))
                    .show(ui, |ui| {
                        let edit = egui::TextEdit::singleline(&mut buf)
                            .desired_width(64.0)
                            .font(egui::FontId::proportional(11.5))
                            .horizontal_align(egui::Align::Center);
                        let resp = ui.add(edit);
                        let just_focused = needs_focus;
                        if needs_focus {
                            resp.request_focus();
                            if let Some(mut state) = egui::TextEdit::load_state(ui.ctx(), resp.id) {
                                let ccursor = egui::text::CCursor::new(buf.chars().count());
                                state.cursor.set_char_range(Some(egui::text::CCursorRange::two(
                                    egui::text::CCursor::new(0),
                                    ccursor,
                                )));
                                state.store(ui.ctx(), resp.id);
                            }
                            needs_focus = false;
                        }
                        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                        if enter {
                            let cleaned = buf.trim().trim_end_matches('°');
                            if let Ok(v) = cleaned.parse::<f64>()
                                && v.is_finite()
                            {
                                commit_value = Some(v);
                            }
                            keep_open = false;
                        } else if esc || (!just_focused && resp.lost_focus()) {
                            keep_open = false;
                        }
                    });
            });
        if let Some(v) = commit_value {
            self.set_dimension_value(edit_idx, v);
        } else if keep_open {
            self.editing_dimension = Some((edit_idx, buf, needs_focus));
        }
        Some(area_resp.response.rect)
    }

    fn compute_constraint_badges(
        &self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
    ) -> Vec<ConstraintBadgeLayout> {
        let unmet: HashSet<usize> = self
            .solve_report
            .as_ref()
            .map(|r| r.unmet.iter().copied().collect())
            .unwrap_or_default();
        let mut owner_counts: std::collections::HashMap<BadgeOwner, usize> =
            std::collections::HashMap::new();
        let mut badges = Vec::new();
        let badge_size = EVec2::new(18.0, 18.0);
        for (idx, constraint) in self.sketch.constraints.iter().enumerate() {
            let Some((owner, world_anchor, base_offset, kind)) =
                constraint_badge_anchor(&self.sketch, &constraint.kind)
            else {
                continue;
            };
            let Some(screen) = self.project(viewport, camera, lens_shift, world_anchor) else {
                continue;
            };
            let slot = owner_counts.entry(owner).or_insert(0);
            let stagger = EVec2::new(*slot as f32 * 21.0, 0.0);
            *slot += 1;
            let center = screen + base_offset + stagger;
            let rect = Rect::from_center_size(center, badge_size);
            if !interaction.intersects(rect) {
                continue;
            }
            badges.push(ConstraintBadgeLayout {
                index: idx,
                rect,
                kind,
                unmet: unmet.contains(&idx),
                selected: self.selected_constraint == Some(idx),
            });
        }
        badges
    }

    fn compute_dimension_layouts(
        &self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
    ) -> Vec<DimensionLayout> {
        let unmet: HashSet<usize> = self
            .solve_report
            .as_ref()
            .map(|r| r.unmet.iter().copied().collect())
            .unwrap_or_default();
        let mm_per_px = self.compute_mm_per_px(viewport, camera, lens_shift);
        let mut dims = Vec::new();
        for (idx, constraint) in self.sketch.constraints.iter().enumerate() {
            let driven = constraint.driven;
            let is_unmet = unmet.contains(&idx);
            let is_selected = self.selected_constraint == Some(idx);
            match constraint.kind {
                ConstraintKind::Length { l, value } => {
                    let Some((a, b)) = self.line_endpoints(l) else { continue };
                    let (Some(wa), Some(wb)) = (self.sketch.point(a), self.sketch.point(b)) else {
                        continue;
                    };
                    if let Some(layout) = build_linear_dimension(
                        idx,
                        wa,
                        wb,
                        value,
                        is_unmet,
                        is_selected,
                        driven,
                        |p| self.project(viewport, camera, lens_shift, p),
                    ) && interaction.intersects(layout.pill_rect)
                    {
                        dims.push(layout);
                    }
                }
                ConstraintKind::Distance { a, b, value } => {
                    let (Some(wa), Some(wb)) = (self.sketch.point(a), self.sketch.point(b)) else {
                        continue;
                    };
                    if let Some(layout) = build_linear_dimension(
                        idx,
                        wa,
                        wb,
                        value,
                        is_unmet,
                        is_selected,
                        driven,
                        |p| self.project(viewport, camera, lens_shift, p),
                    ) && interaction.intersects(layout.pill_rect)
                    {
                        dims.push(layout);
                    }
                }
                ConstraintKind::DistanceX { a, b, value } => {
                    let (Some(wa), Some(wb)) = (self.sketch.point(a), self.sketch.point(b)) else {
                        continue;
                    };
                    let y_ref = wa.y.max(wb.y);
                    let pa = Vec2::new(wa.x, y_ref);
                    let pb = Vec2::new(wb.x, y_ref);
                    if let Some(mut layout) = build_linear_dimension(
                        idx,
                        pa,
                        pb,
                        value.abs(),
                        is_unmet,
                        is_selected,
                        driven,
                        |p| self.project(viewport, camera, lens_shift, p),
                    ) && interaction.intersects(layout.pill_rect)
                    {
                        if let Some(p0) = self.project(viewport, camera, lens_shift, wa) {
                            layout.p0 = p0;
                        }
                        if let Some(p1) = self.project(viewport, camera, lens_shift, wb) {
                            layout.p1 = p1;
                        }
                        layout.value = value;
                        dims.push(layout);
                    }
                }
                ConstraintKind::DistanceY { a, b, value } => {
                    let (Some(wa), Some(wb)) = (self.sketch.point(a), self.sketch.point(b)) else {
                        continue;
                    };
                    let x_ref = wa.x.max(wb.x);
                    let pa = Vec2::new(x_ref, wa.y);
                    let pb = Vec2::new(x_ref, wb.y);
                    if let Some(mut layout) = build_linear_dimension(
                        idx,
                        pa,
                        pb,
                        value.abs(),
                        is_unmet,
                        is_selected,
                        driven,
                        |p| self.project(viewport, camera, lens_shift, p),
                    ) && interaction.intersects(layout.pill_rect)
                    {
                        if let Some(p0) = self.project(viewport, camera, lens_shift, wa) {
                            layout.p0 = p0;
                        }
                        if let Some(p1) = self.project(viewport, camera, lens_shift, wb) {
                            layout.p1 = p1;
                        }
                        layout.value = value;
                        dims.push(layout);
                    }
                }
                ConstraintKind::Radius { c, value } | ConstraintKind::Diameter { c, value } => {
                    let is_diameter = matches!(constraint.kind, ConstraintKind::Diameter { .. });
                    let Some(curve) = self.sketch.curves.get(c) else { continue };
                    let (wc, wr) = match curve.kind {
                        CurveKind::Circle { c: center_id, r } => {
                            let Some(wc) = self.sketch.point(center_id) else { continue };
                            let s = std::f64::consts::FRAC_1_SQRT_2;
                            (wc, wc + Vec2::new(r * s, r * s))
                        }
                        CurveKind::Arc { c: center_id, a, b } => {
                            let (Some(wc), Some(pa), Some(pb)) = (
                                self.sketch.point(center_id),
                                self.sketch.point(a),
                                self.sketch.point(b),
                            ) else {
                                continue;
                            };
                            let r = wc.dist(pa);
                            let a0 = (pa.y - wc.y).atan2(pa.x - wc.x);
                            let a1 = (pb.y - wc.y).atan2(pb.x - wc.x);
                            let mut sweep = a1 - a0;
                            while sweep < 0.0 {
                                sweep += std::f64::consts::TAU;
                            }
                            let mid = a0 + sweep * 0.5;
                            (wc, wc + Vec2::new(r * mid.cos(), r * mid.sin()))
                        }
                        _ => continue,
                    };
                    let (Some(p0), Some(p1)) = (
                        self.project(viewport, camera, lens_shift, wc),
                        self.project(viewport, camera, lens_shift, wr),
                    ) else {
                        continue;
                    };
                    let dir = (p1 - p0).normalized();
                    let raw_label = if is_diameter {
                        format!("Ø {}", format_dim_value(value))
                    } else {
                        format!("R {}", format_dim_value(value))
                    };
                    let label = format_driven_label(raw_label, driven);
                    let pill_w = (label.len() as f32 * 6.8 + 12.0).max(48.0);
                    let pill_center = if p0.distance(p1) < 60.0 {
                        p1 + dir * 24.0
                    } else {
                        p0 + (p1 - p0) * 0.55
                    };
                    let pill_rect = Rect::from_center_size(pill_center, EVec2::new(pill_w, 20.0));
                    if !interaction.intersects(pill_rect) {
                        continue;
                    }
                    dims.push(DimensionLayout {
                        index: idx,
                        kind: DimensionKind::Radius,
                        pill_rect,
                        label,
                        value,
                        unmet: is_unmet,
                        selected: is_selected,
                        driven,
                        p0,
                        p1,
                        d0: p0,
                        d1: pill_center,
                        arc_points: Vec::new(),
                    });
                }
                ConstraintKind::Angle { a, b, value } => {
                    let (Some((a0, b0)), Some((a1, b1))) =
                        (self.line_endpoints(a), self.line_endpoints(b))
                    else {
                        continue;
                    };
                    let (Some(pa0), Some(pb0), Some(pa1), Some(pb1)) = (
                        self.sketch.point(a0),
                        self.sketch.point(b0),
                        self.sketch.point(a1),
                        self.sketch.point(b1),
                    ) else {
                        continue;
                    };
                    let da = pb0 - pa0;
                    let db = pb1 - pa1;
                    let denom = da.cross(db);
                    let vertex = if denom.abs() > 1.0e-9 {
                        let t = (pa1 - pa0).cross(db) / denom;
                        pa0 + da * t
                    } else {
                        (pa0 + pb0 + pa1 + pb1) * 0.25
                    };
                    let ang_a = da.y.atan2(da.x);
                    let ang_b = db.y.atan2(db.x);
                    let mut sweep = (ang_b - ang_a).rem_euclid(std::f64::consts::TAU);
                    if sweep > std::f64::consts::PI {
                        sweep -= std::f64::consts::TAU;
                    }
                    let arc_r = (32.0 * mm_per_px).max(1.0e-3);
                    let steps = 20;
                    let arc_points: Vec<Pos2> = (0..=steps)
                        .filter_map(|i| {
                            let ang = ang_a + sweep * (i as f64 / steps as f64);
                            let pt = vertex + Vec2::new(arc_r * ang.cos(), arc_r * ang.sin());
                            self.project(viewport, camera, lens_shift, pt)
                        })
                        .collect();
                    if arc_points.len() < 2 {
                        continue;
                    }
                    let mid_ang = ang_a + sweep * 0.5;
                    let label_world = vertex
                        + Vec2::new(
                            (arc_r + 14.0 * mm_per_px) * mid_ang.cos(),
                            (arc_r + 14.0 * mm_per_px) * mid_ang.sin(),
                        );
                    let Some(pill_center) = self.project(viewport, camera, lens_shift, label_world)
                    else {
                        continue;
                    };
                    let raw_label = format!("{value:.1}°");
                    let label = format_driven_label(raw_label, driven);
                    let pill_w = (label.len() as f32 * 6.8 + 12.0).max(46.0);
                    let pill_rect = Rect::from_center_size(pill_center, EVec2::new(pill_w, 20.0));
                    if !interaction.intersects(pill_rect) {
                        continue;
                    }
                    let Some(p0) = self.project(viewport, camera, lens_shift, vertex) else {
                        continue;
                    };
                    dims.push(DimensionLayout {
                        index: idx,
                        kind: DimensionKind::Angle,
                        pill_rect,
                        label,
                        value,
                        unmet: is_unmet,
                        selected: is_selected,
                        driven,
                        p0,
                        p1: *arc_points.last().unwrap(),
                        d0: arc_points[0],
                        d1: *arc_points.last().unwrap(),
                        arc_points,
                    });
                }
                _ => {}
            }
        }
        dims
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
        if let Ok(arc_idx) = self.sketch.add_arc(
            center,
            start,
            end,
            [Some(center_point), Some(start_point), Some(end_point)],
            None,
        ) {
            self.style_curve(arc_idx);
            let _ = self
                .sketch
                .try_add_auto_constraint(ConstraintKind::Tangent { a: first, b: arc_idx });
            let _ = self
                .sketch
                .try_add_auto_constraint(ConstraintKind::Tangent { a: second, b: arc_idx });
            let _ = self
                .sketch
                .add_constraint(ConstraintKind::Radius { c: arc_idx, value: radius }, None);
        }
        self.resolve();
        self.selected_curves.clear();
        self.dirty = true;
    }

    fn hit_test_at(
        &self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Pos2,
    ) -> Option<SketchHit> {
        self.hit_test_at_with_origin(viewport, interaction, camera, lens_shift, pointer, false)
    }

    fn hit_test_at_with_origin(
        &self,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Pos2,
        include_origin: bool,
    ) -> Option<SketchHit> {
        let point_radius = 9.0_f32;
        let mut best_point: Option<(f32, usize)> = None;
        for (index, point) in self.sketch.points.iter().enumerate() {
            if (point.id == "origin" && !include_origin) || self.sketch.view.hide_points {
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
            return Some(SketchHit::Point(index));
        }
        self.pick_curve_at(viewport, interaction, camera, lens_shift, pointer).map(SketchHit::Curve)
    }

    /// Apply a click hit and return whether pressing should begin a drag.
    fn apply_click_hit(&mut self, hit: SketchHit, additive: bool) -> bool {
        match hit {
            SketchHit::Point(index) => {
                if additive {
                    if let Some(prev) = self.selected_point.take() {
                        self.selected_points.insert(prev);
                    }
                    let inserted = self.selected_points.insert(index);
                    if !inserted {
                        self.selected_points.remove(&index);
                    }
                    if self.selected_curves.is_empty() && self.selected_points.len() == 1 {
                        self.selected_point = self.selected_points.iter().copied().next();
                    } else {
                        self.selected_point = None;
                    }
                    inserted
                } else {
                    self.clear_selection();
                    self.selected_point = Some(index);
                    self.selected_points.insert(index);
                    true
                }
            }
            SketchHit::Curve(index) => {
                if additive {
                    if let Some(prev) = self.selected_point.take() {
                        self.selected_points.insert(prev);
                    }
                    let inserted = self.selected_curves.insert(index);
                    if !inserted {
                        self.selected_curves.remove(&index);
                    }
                    inserted
                } else {
                    self.clear_selection();
                    self.selected_curves.insert(index);
                    true
                }
            }
        }
    }

    fn marquee_selection(
        &self,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        start: Pos2,
        end: Pos2,
    ) -> MarqueeSelection {
        let rect = Rect::from_two_pos(start, end);
        let crossing = end.x < start.x;
        let mut points = HashSet::new();
        let mut curves = HashSet::new();
        if !self.sketch.view.hide_points {
            for (index, point) in self.sketch.points.iter().enumerate() {
                if point.id == "origin" {
                    continue;
                }
                if let Some(screen) = self.project(viewport, camera, lens_shift, point.pos)
                    && rect.contains(screen)
                {
                    points.insert(index);
                }
            }
        }
        for index in 0..self.sketch.curves.len() {
            if !self.curve_visible(index) {
                continue;
            }
            let raw = self.sketch.polyline(index);
            if raw.is_empty() {
                continue;
            }
            let projected: Vec<Option<Pos2>> =
                raw.iter().map(|p| self.project(viewport, camera, lens_shift, *p)).collect();
            let matched = if crossing {
                projected.iter().any(|p| p.is_some_and(|s| rect.contains(s)))
                    || projected.windows(2).any(|w| {
                        matches!((w[0], w[1]), (Some(a), Some(b)) if segment_hits_rect(a, b, rect))
                    })
            } else {
                projected.iter().all(|p| p.is_some_and(|s| rect.contains(s)))
            };
            if matched {
                curves.insert(index);
            }
        }
        MarqueeSelection { points, curves }
    }

    fn apply_select_box(
        &mut self,
        viewport: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        start: Pos2,
        end: Pos2,
        additive: bool,
    ) {
        let found = self.marquee_selection(viewport, camera, lens_shift, start, end);
        if !additive {
            self.clear_selection();
        } else if let Some(prev) = self.selected_point.take() {
            self.selected_points.insert(prev);
        }
        self.selected_points.extend(found.points);
        self.selected_curves.extend(found.curves);
        if self.selected_curves.is_empty() && self.selected_points.len() == 1 {
            self.selected_point = self.selected_points.iter().copied().next();
        } else {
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
        self.commit_with_snaps(draft, None, None);
    }

    fn commit_with_snaps(
        &mut self,
        draft: Draft,
        start_snap: Option<&SnapResult>,
        end_snap: Option<&SnapResult>,
    ) {
        if draft.start.dist(draft.current) <= 1.0e-6 {
            return;
        }
        let first_new = self.sketch.curves.len();
        match draft.tool {
            Tool::Line => match self.line_mode {
                LineMode::TwoPoint => {
                    if let (Some(pa), Some(pb)) = (
                        self.add_or_reuse_point(draft.start, start_snap),
                        self.add_or_reuse_point(draft.current, end_snap),
                    ) && pa != pb
                        && let Ok(line_idx) = self.sketch.add_line_pts(pa, pb, None)
                    {
                        self.style_curve(line_idx);
                        if let Some(s) = start_snap {
                            self.apply_point_auto_constraints(pa, s);
                        }
                        if let Some(s) = end_snap {
                            self.apply_point_auto_constraints(pb, s);
                            self.apply_line_auto_constraints(line_idx, s);
                        }
                    }
                }
                LineMode::Midpoint => {
                    let line_idx = add_midpoint_line(&mut self.sketch, draft.start, draft.current);
                    self.style_curve(line_idx);
                    if let Some(s) = end_snap {
                        self.apply_line_auto_constraints(line_idx, s);
                    }
                }
            },
            Tool::Rectangle => match self.rect_mode {
                RectMode::Rounded => {
                    let w = (draft.current.x - draft.start.x).abs();
                    let h = (draft.current.y - draft.start.y).abs();
                    let r = self.rect_corner_radius.clamp(0.0, (0.49 * w.min(h)).max(0.0));
                    let _ = add_rounded_rectangle(&mut self.sketch, draft.start, draft.current, r);
                }
                _ => {
                    let (p0, p1) = match self.rect_mode {
                        RectMode::Center => {
                            let half = draft.current - draft.start;
                            (draft.start - half, draft.start + half)
                        }
                        _ => (draft.start, draft.current),
                    };
                    let (id0, id2) = if self.rect_mode == RectMode::Corner {
                        (
                            self.add_or_reuse_point(p0, start_snap),
                            self.add_or_reuse_point(p1, end_snap),
                        )
                    } else {
                        (self.sketch.add_point(p0, None).ok(), self.sketch.add_point(p1, None).ok())
                    };
                    if let (Some(i0), Ok(i1), Some(i2), Ok(i3)) = (
                        id0,
                        self.sketch.add_point(Vec2::new(p1.x, p0.y), None),
                        id2,
                        self.sketch.add_point(Vec2::new(p0.x, p1.y), None),
                    ) {
                        let ids = [i0, i1, i2, i3];
                        for i in 0..4 {
                            let _ = self.sketch.add_line_pts(ids[i], ids[(i + 1) % 4], None);
                        }
                        if self.rect_mode == RectMode::Corner {
                            if let Some(s) = start_snap {
                                self.apply_point_auto_constraints(i0, s);
                            }
                            if let Some(s) = end_snap {
                                self.apply_point_auto_constraints(i2, s);
                            }
                        }
                    }
                }
            },
            Tool::Circle => match self.circle_mode {
                CircleMode::TwoPoint => {
                    let center = (draft.start + draft.current) * 0.5;
                    let radius = draft.start.dist(draft.current) * 0.5;
                    let _ = self.sketch.add_circle(center, radius, None, None);
                }
                _ => {
                    let radius = draft.start.dist(draft.current);
                    if let Some(c) = self.add_or_reuse_point(draft.start, start_snap)
                        && self.sketch.add_curve(CurveKind::Circle { c, r: radius }, None).is_ok()
                        && let Some(s) = start_snap
                    {
                        self.apply_point_auto_constraints(c, s);
                    }
                }
            },
            Tool::Polygon => match self.polygon_mode {
                PolygonMode::Inscribed => {
                    let _ = self.sketch.add_polygon(draft.start, draft.current, self.polygon_sides);
                }
                PolygonMode::Circumscribed => {
                    let _ = add_polygon_circumscribed(
                        &mut self.sketch,
                        draft.start,
                        draft.current,
                        self.polygon_sides,
                    );
                }
                PolygonMode::Edge => {
                    let _ = add_polygon_edge(
                        &mut self.sketch,
                        draft.start,
                        draft.current,
                        self.polygon_sides,
                    );
                }
            },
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

    #[allow(clippy::too_many_arguments)]
    fn paint_snap_overlays(
        &self,
        painter: &egui::Painter,
        viewport: Rect,
        interaction: Rect,
        camera: &Camera,
        lens_shift: [f32; 2],
        pointer: Option<Pos2>,
        theme: &crate::theme::Theme,
    ) {
        let guide_color = |kind: GuideKind| -> egui::Color32 {
            match kind {
                GuideKind::Tracking => egui::Color32::from_rgb(72, 209, 204),
                GuideKind::Alignment => egui::Color32::from_rgb(245, 176, 65),
                GuideKind::Direction | GuideKind::Extension | GuideKind::Tangent => {
                    theme.with_alpha(theme.accent, 215)
                }
            }
        };

        let paint_guide = |guide: &SnapGuide| {
            let (Some(a), Some(b)) = (
                self.project(viewport, camera, lens_shift, guide.from),
                self.project(viewport, camera, lens_shift, guide.to),
            ) else {
                return;
            };
            let color = guide_color(guide.kind);
            painter.add(egui::Shape::dashed_line(&[a, b], Stroke::new(1.2, color), 5.0, 4.0));
            painter.circle_stroke(a, 4.0, Stroke::new(1.2, color));
        };

        // 1. Passive hover-wake tracking guides.
        for guide in &self.passive_guides {
            paint_guide(guide);
        }

        // 2. Active snap guides, highlights, glyph, and badge row.
        if let Some(snap) = &self.active_snap {
            for guide in &snap.guides {
                paint_guide(guide);
            }
            for highlight in &snap.highlights {
                match *highlight {
                    SnapHighlight::Point(pt) => {
                        if let Some(s) = self.project(viewport, camera, lens_shift, pt) {
                            painter.circle_stroke(
                                s,
                                6.0,
                                Stroke::new(1.5, theme.with_alpha(theme.accent, 195)),
                            );
                        }
                    }
                    SnapHighlight::Curve(ci) => {
                        let pts = self.sketch.polyline(ci);
                        self.draw_polyline(
                            painter,
                            viewport,
                            camera,
                            lens_shift,
                            &pts,
                            Stroke::new(4.5, theme.with_alpha(theme.accent, 90)),
                        );
                    }
                }
            }
            if let Some(primary) = snap.primary
                && primary != SnapKind::Grid
                && let Some(screen) = self.project(viewport, camera, lens_shift, snap.pos)
            {
                paint_snap_glyph(painter, screen, primary, theme);
            }
            let badge_labels: Vec<&'static str> =
                snap.badges.iter().filter_map(|&k| snap_badge_label(k)).collect();
            if !badge_labels.is_empty()
                && let Some(screen) = self.project(viewport, camera, lens_shift, snap.pos)
            {
                paint_snap_badge_row(
                    painter,
                    screen + EVec2::new(14.0, -22.0),
                    &badge_labels,
                    theme,
                );
            }
        }

        // 3. Live cursor HUD readout offset (+24, +14) px from pointer.
        if let (Some(ptr), Some(hover_pos)) = (pointer, self.hover_sketch_pos)
            && interaction.contains(ptr)
        {
            let snapped_pos = self.active_snap.as_ref().map_or(hover_pos, |s| s.pos);
            let hud_text = if let Some(draft) = &self.draft {
                match draft.tool {
                    Tool::Line => {
                        let d = draft.current - draft.start;
                        let len = if self.line_mode == LineMode::Midpoint {
                            d.length() * 2.0
                        } else {
                            d.length()
                        };
                        let deg = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
                        format!("L {len:.2}  {deg:.1}°")
                    }
                    Tool::Rectangle => {
                        let d = draft.current - draft.start;
                        let (w, h) = if self.rect_mode == RectMode::Center {
                            (d.x.abs() * 2.0, d.y.abs() * 2.0)
                        } else {
                            (d.x.abs(), d.y.abs())
                        };
                        format!("{w:.2} × {h:.2}")
                    }
                    Tool::Circle => {
                        let r = if self.circle_mode == CircleMode::TwoPoint {
                            draft.start.dist(draft.current) * 0.5
                        } else {
                            draft.start.dist(draft.current)
                        };
                        format!("R {r:.2}")
                    }
                    Tool::Polygon => {
                        let r = draft.start.dist(draft.current);
                        format!("R {r:.2}")
                    }
                    _ => format!("X {:.2}  Y {:.2}", snapped_pos.x, snapped_pos.y),
                }
            } else if let Some(multi) = &self.multi_draft
                && let Some(&prev) = multi.points.last()
            {
                let d = multi.current - prev;
                let len = d.length();
                let deg = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
                format!("L {len:.2}  {deg:.1}°")
            } else if let Some(arc) = &self.arc_draft {
                if let Some(end) = arc.end
                    && let Some(a) = arc_through_three_points(arc.start, end, arc.current)
                {
                    format!("R {:.2}", a.center.dist(a.start))
                } else {
                    let d = arc.current - arc.start;
                    format!("L {:.2}", d.length())
                }
            } else {
                format!("X {:.2}  Y {:.2}", snapped_pos.x, snapped_pos.y)
            };
            paint_cursor_hud(painter, interaction, ptr + EVec2::new(24.0, 14.0), &hud_text, theme);
        }
    }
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
    line_mode: LineMode,
    rect_mode: RectMode,
    rect_corner_radius: f64,
    circle_mode: CircleMode,
    polygon_mode: PolygonMode,
    polygon_sides: usize,
) -> Vec<Vec<Vec2>> {
    match draft.tool {
        Tool::Line => match line_mode {
            LineMode::TwoPoint => vec![vec![draft.start, draft.current]],
            LineMode::Midpoint => vec![vec![draft.start * 2.0 - draft.current, draft.current]],
        },
        Tool::Rectangle => match rect_mode {
            RectMode::Rounded => {
                rounded_rect_preview(draft.start, draft.current, rect_corner_radius)
            }
            _ => {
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
        },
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
            if polygon_sides < 3 {
                return Vec::new();
            }
            match polygon_mode {
                PolygonMode::Inscribed => {
                    let r = draft.start.dist(draft.current);
                    if r <= 1.0e-6 {
                        return Vec::new();
                    }
                    let base =
                        (draft.current.y - draft.start.y).atan2(draft.current.x - draft.start.x);
                    let pts: Vec<Vec2> = (0..=polygon_sides)
                        .map(|i| {
                            let theta =
                                base + std::f64::consts::TAU * (i as f64) / (polygon_sides as f64);
                            draft.start + Vec2::new(r * theta.cos(), r * theta.sin())
                        })
                        .collect();
                    vec![pts]
                }
                PolygonMode::Circumscribed => {
                    let apothem = draft.start.dist(draft.current);
                    if apothem <= 1.0e-6 {
                        return Vec::new();
                    }
                    let half_step = std::f64::consts::PI / (polygon_sides as f64);
                    let circum_r = apothem / half_step.cos();
                    let base = (draft.current.y - draft.start.y)
                        .atan2(draft.current.x - draft.start.x)
                        - half_step;
                    let pts: Vec<Vec2> = (0..=polygon_sides)
                        .map(|i| {
                            let theta =
                                base + std::f64::consts::TAU * (i as f64) / (polygon_sides as f64);
                            draft.start + Vec2::new(circum_r * theta.cos(), circum_r * theta.sin())
                        })
                        .collect();
                    vec![pts]
                }
                PolygonMode::Edge => {
                    let edge = draft.current - draft.start;
                    let s = edge.length();
                    let Some(u) = edge.normalized() else { return Vec::new() };
                    let n = Vec2::new(-u.y, u.x);
                    let half_step = std::f64::consts::PI / (polygon_sides as f64);
                    let apothem = s / (2.0 * half_step.tan());
                    let center = (draft.start + draft.current) * 0.5 + n * apothem;
                    let r = center.dist(draft.start);
                    let start_angle = (draft.start.y - center.y).atan2(draft.start.x - center.x);
                    let pts: Vec<Vec2> = (0..=polygon_sides)
                        .map(|i| {
                            let theta = start_angle
                                + std::f64::consts::TAU * (i as f64) / (polygon_sides as f64);
                            center + Vec2::new(r * theta.cos(), r * theta.sin())
                        })
                        .collect();
                    vec![pts]
                }
            }
        }
        _ => Vec::new(),
    }
}

fn rounded_rect_preview(a: Vec2, b: Vec2, corner_radius: f64) -> Vec<Vec<Vec2>> {
    let x0 = a.x.min(b.x);
    let x1 = a.x.max(b.x);
    let y0 = a.y.min(b.y);
    let y1 = a.y.max(b.y);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 1.0e-6 || h <= 1.0e-6 {
        return Vec::new();
    }
    let r = corner_radius.clamp(0.0, 0.49 * w.min(h));
    if r <= 1.0e-6 {
        return vec![vec![
            Vec2::new(x0, y0),
            Vec2::new(x1, y0),
            Vec2::new(x1, y1),
            Vec2::new(x0, y1),
            Vec2::new(x0, y0),
        ]];
    }
    let steps = 8usize;
    let corners = [
        (Vec2::new(x1 - r, y0 + r), -std::f64::consts::FRAC_PI_2, 0.0),
        (Vec2::new(x1 - r, y1 - r), 0.0, std::f64::consts::FRAC_PI_2),
        (Vec2::new(x0 + r, y1 - r), std::f64::consts::FRAC_PI_2, std::f64::consts::PI),
        (Vec2::new(x0 + r, y0 + r), std::f64::consts::PI, 1.5 * std::f64::consts::PI),
    ];
    let mut pts = Vec::with_capacity(corners.len() * (steps + 1) + 1);
    for (c, a0, a1) in corners {
        for i in 0..=steps {
            let ang = a0 + (a1 - a0) * (i as f64) / (steps as f64);
            pts.push(c + Vec2::new(r * ang.cos(), r * ang.sin()));
        }
    }
    if let Some(&first) = pts.first() {
        pts.push(first);
    }
    vec![pts]
}

fn straight_slot_preview(p0: Vec2, p1: Vec2, width_pt: Vec2, overall: bool) -> Vec<Vec<Vec2>> {
    let len = p0.dist(p1);
    let Some(u) = (p1 - p0).normalized() else { return Vec::new() };
    let n = Vec2::new(-u.y, u.x);
    let raw_hw = (width_pt - p0).dot(n).abs();
    let hw = if raw_hw > 1.0e-3 { raw_hw } else { p1.dist(width_pt) };
    let hw = if overall { hw.clamp(0.1, (len * 0.49).max(0.1)) } else { hw.max(0.1) };
    let (c0, c1) = if overall { (p0 + u * hw, p1 - u * hw) } else { (p0, p1) };
    let base_ang = u.y.atan2(u.x);
    let steps = 16usize;
    let mut pts = Vec::with_capacity(steps * 2 + 4);
    for i in 0..=steps {
        let ang = base_ang - std::f64::consts::FRAC_PI_2
            + std::f64::consts::PI * (i as f64) / (steps as f64);
        pts.push(c1 + Vec2::new(hw * ang.cos(), hw * ang.sin()));
    }
    for i in 0..=steps {
        let ang = base_ang
            + std::f64::consts::FRAC_PI_2
            + std::f64::consts::PI * (i as f64) / (steps as f64);
        pts.push(c0 + Vec2::new(hw * ang.cos(), hw * ang.sin()));
    }
    if let Some(&first) = pts.first() {
        pts.push(first);
    }
    vec![pts]
}

fn arc_slot_preview(center: Vec2, a: Vec2, b: Vec2, width_pt: Vec2) -> Vec<Vec<Vec2>> {
    let r = center.dist(a);
    if r <= 0.2 {
        return Vec::new();
    }
    let hw = (center.dist(width_pt) - r).abs().clamp(0.1, r * 0.95);
    let ang_a = (a.y - center.y).atan2(a.x - center.x);
    let ang_b = (b.y - center.y).atan2(b.x - center.x);
    let sweep = (ang_b - ang_a).rem_euclid(std::f64::consts::TAU);
    if sweep <= 1.0e-4 || sweep >= std::f64::consts::TAU - 1.0e-4 {
        return Vec::new();
    }
    let r_out = r + hw;
    let r_in = r - hw;
    let arc_steps = 24usize;
    let cap_steps = 12usize;
    let mut pts = Vec::new();
    for i in 0..=arc_steps {
        let ang = ang_a + sweep * (i as f64) / (arc_steps as f64);
        pts.push(center + Vec2::new(r_out * ang.cos(), r_out * ang.sin()));
    }
    let cb = center + Vec2::new(r * ang_b.cos(), r * ang_b.sin());
    for i in 1..=cap_steps {
        let ang = ang_b + std::f64::consts::PI * (i as f64) / (cap_steps as f64);
        pts.push(cb + Vec2::new(hw * ang.cos(), hw * ang.sin()));
    }
    for i in 1..=arc_steps {
        let ang = ang_b - sweep * (i as f64) / (arc_steps as f64);
        pts.push(center + Vec2::new(r_in * ang.cos(), r_in * ang.sin()));
    }
    let ca = center + Vec2::new(r * ang_a.cos(), r * ang_a.sin());
    for i in 1..=cap_steps {
        let ang =
            ang_a + std::f64::consts::PI + std::f64::consts::PI * (i as f64) / (cap_steps as f64);
        pts.push(ca + Vec2::new(hw * ang.cos(), hw * ang.sin()));
    }
    vec![pts]
}

fn segment_intersection_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<Vec2> {
    let da = a1 - a0;
    let db = b1 - b0;
    let denom = da.cross(db);
    if denom.abs() <= 1.0e-12 {
        return None;
    }
    let diff = b0 - a0;
    let t = diff.cross(db) / denom;
    let u = diff.cross(da) / denom;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) { Some(a0 + da * t) } else { None }
}

fn closest_point_on_polyline(poly: &[Vec2], pt: Vec2) -> Option<Vec2> {
    if poly.is_empty() {
        return None;
    }
    if poly.len() == 1 {
        return Some(poly[0]);
    }
    let mut best = poly[0];
    let mut best_d2 = f64::INFINITY;
    for w in poly.windows(2) {
        let d = w[1] - w[0];
        let len_sq = d.length_sq();
        let q = if len_sq <= 1.0e-12 {
            w[0]
        } else {
            let t = ((pt - w[0]).dot(d) / len_sq).clamp(0.0, 1.0);
            w[0] + d * t
        };
        let d2 = (pt - q).length_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best = q;
        }
    }
    Some(best)
}

fn divide_preview_points(sketch: &Sketch, curve_idx: usize, segments: usize) -> Vec<Vec2> {
    if segments < 2 || curve_idx >= sketch.curves.len() {
        return Vec::new();
    }
    let mut clone = sketch.clone();
    let Ok(ids) = divide_curve(&mut clone, curve_idx, segments) else {
        return Vec::new();
    };
    ids.into_iter().filter_map(|id| clone.point(id)).collect()
}

fn multi_draft_paths(
    tool: Tool,
    polyline_mode: PolylineMode,
    rect_mode: RectMode,
    circle_mode: CircleMode,
    arc_mode: ArcMode,
    slot_mode: SlotMode,
    draft: &MultiClickDraft,
) -> Vec<Vec<Vec2>> {
    if draft.points.is_empty() {
        return Vec::new();
    }
    match tool {
        Tool::Polyline => {
            let mut pts = draft.points.clone();
            if pts.last().is_none_or(|p| p.dist(draft.current) > 1.0e-6) {
                pts.push(draft.current);
            }
            match polyline_mode {
                PolylineMode::Polyline => vec![pts],
                PolylineMode::FitSpline => {
                    if pts.len() >= 3
                        && let Some((ctrl, nurbs)) = catmull_rom_to_nurbs(&pts, false)
                    {
                        vec![nurbs.polyline(&ctrl, 3, 48)]
                    } else {
                        vec![pts]
                    }
                }
                PolylineMode::ControlSpline => {
                    let n = pts.len();
                    if n >= 3 {
                        let d = 3usize.min(n - 1);
                        let spans = n - d;
                        let mut knots = Vec::with_capacity(n + d + 1);
                        knots.extend(std::iter::repeat_n(0.0, d + 1));
                        for i in 1..spans {
                            knots.push((i as f64) / (spans as f64));
                        }
                        knots.extend(std::iter::repeat_n(1.0, d + 1));
                        let nurbs = Nurbs { knots, weights: Vec::new() };
                        vec![nurbs.polyline(&pts, d as u8, 48)]
                    } else {
                        vec![pts]
                    }
                }
            }
        }
        Tool::Slot => match slot_mode {
            SlotMode::CenterToCenter | SlotMode::Overall => {
                if draft.points.len() == 1 {
                    vec![vec![draft.points[0], draft.current]]
                } else {
                    straight_slot_preview(
                        draft.points[0],
                        draft.points[1],
                        draft.current,
                        slot_mode == SlotMode::Overall,
                    )
                }
            }
            SlotMode::ArcSlot => {
                if draft.points.len() == 1 {
                    vec![vec![draft.points[0], draft.current]]
                } else if draft.points.len() == 2 {
                    let (center, start) = (draft.points[0], draft.points[1]);
                    let radius = center.dist(start);
                    let Some(u) = (draft.current - center).normalized() else {
                        return vec![vec![center, start]];
                    };
                    let end = center + u * radius;
                    let preview = ThreePointArc { center, start, end };
                    vec![preview.sample(48)]
                } else {
                    arc_slot_preview(
                        draft.points[0],
                        draft.points[1],
                        draft.points[2],
                        draft.current,
                    )
                }
            }
        },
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
    draw_styled_polyline_on_plane(
        painter, viewport, camera, lens_shift, plane, points, stroke, false, false,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_styled_polyline_on_plane(
    painter: &egui::Painter,
    viewport: Rect,
    camera: &Camera,
    lens_shift: [f32; 2],
    plane: nodecraft_exact::DatumPlane,
    points: &[Vec2],
    stroke: Stroke,
    construction: bool,
    centerline: bool,
) {
    let projected: Vec<Option<Pos2>> = points
        .iter()
        .map(|point| project_on_plane(viewport, camera, lens_shift, plane, *point))
        .collect();
    if !construction && !centerline {
        for pair in projected.windows(2) {
            if let (Some(a), Some(b)) = (pair[0], pair[1]) {
                painter.line_segment([a, b], stroke);
            }
        }
        return;
    }
    let mut run = Vec::new();
    for opt in projected {
        match opt {
            Some(p) => run.push(p),
            None => {
                if run.len() >= 2 {
                    if centerline {
                        paint_dash_dot_polyline(painter, &run, stroke, [10.0, 3.0, 2.0, 3.0]);
                    } else {
                        painter.add(egui::Shape::dashed_line(&run, stroke, 6.0, 4.0));
                    }
                }
                run.clear();
            }
        }
    }
    if run.len() >= 2 {
        if centerline {
            paint_dash_dot_polyline(painter, &run, stroke, [10.0, 3.0, 2.0, 3.0]);
        } else {
            painter.add(egui::Shape::dashed_line(&run, stroke, 6.0, 4.0));
        }
    }
}

/// Paint a screen-space polyline using a repeating `[dash, gap, dot, gap]` pattern.
fn paint_dash_dot_polyline(
    painter: &egui::Painter,
    pts: &[Pos2],
    stroke: Stroke,
    pattern: [f32; 4],
) {
    let mut phase = 0usize;
    let mut remaining = pattern[0];
    for seg in pts.windows(2) {
        let mut cursor = seg[0];
        let mut dist_left = seg[0].distance(seg[1]);
        if dist_left <= f32::EPSILON {
            continue;
        }
        let dir = (seg[1] - seg[0]) / dist_left;
        while dist_left > f32::EPSILON {
            let step = dist_left.min(remaining);
            let next = cursor + dir * step;
            if phase % 2 == 0 {
                painter.line_segment([cursor, next], stroke);
            }
            cursor = next;
            dist_left -= step;
            remaining -= step;
            if remaining <= f32::EPSILON {
                phase = (phase + 1) % pattern.len();
                remaining = pattern[phase];
            }
        }
    }
}

fn snap_badge_label(kind: SnapKind) -> Option<&'static str> {
    let s = match kind {
        SnapKind::Origin => "Orig",
        SnapKind::Point => "Pt",
        SnapKind::Midpoint => "Mid",
        SnapKind::Center | SnapKind::ThroughCenter => "Ctr",
        SnapKind::Quadrant => "Q",
        SnapKind::Intersection => "X",
        SnapKind::TrackingCrossing => "+",
        SnapKind::OnCurve => "On",
        SnapKind::Horizontal => "H",
        SnapKind::Vertical => "V",
        SnapKind::Parallel => "//",
        SnapKind::Perpendicular => "\u{22a5}",
        SnapKind::Tangent => "T",
        SnapKind::Extension => "Ext",
        SnapKind::Grid => return None,
    };
    Some(s)
}

fn paint_snap_glyph(
    painter: &egui::Painter,
    screen: Pos2,
    kind: SnapKind,
    theme: &crate::theme::Theme,
) {
    let halo = Stroke::new(3.2, egui::Color32::from_rgba_unmultiplied(14, 16, 20, 215));
    let fg_color = match kind {
        SnapKind::TrackingCrossing => egui::Color32::from_rgb(72, 209, 204),
        SnapKind::Horizontal | SnapKind::Vertical => egui::Color32::from_rgb(245, 176, 65),
        _ => theme.color(theme.highlight),
    };
    let fg = Stroke::new(1.6, fg_color);
    let draw = |stroke: Stroke| match kind {
        SnapKind::Origin | SnapKind::Point => {
            let rect = Rect::from_center_size(screen, EVec2::splat(7.0));
            painter.rect_stroke(rect, egui::CornerRadius::ZERO, stroke, egui::StrokeKind::Middle);
        }
        SnapKind::Midpoint => {
            let r = 5.5_f32;
            let top = Pos2::new(screen.x, screen.y - r);
            let bl = Pos2::new(screen.x - r * 0.866, screen.y + r * 0.5);
            let br = Pos2::new(screen.x + r * 0.866, screen.y + r * 0.5);
            painter.line_segment([top, bl], stroke);
            painter.line_segment([bl, br], stroke);
            painter.line_segment([br, top], stroke);
        }
        SnapKind::Center | SnapKind::ThroughCenter => {
            painter.circle_stroke(screen, 4.5, stroke);
            painter.line_segment(
                [Pos2::new(screen.x - 6.5, screen.y), Pos2::new(screen.x + 6.5, screen.y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(screen.x, screen.y - 6.5), Pos2::new(screen.x, screen.y + 6.5)],
                stroke,
            );
        }
        SnapKind::Quadrant => {
            let r = 5.0_f32;
            let n = Pos2::new(screen.x, screen.y - r);
            let e = Pos2::new(screen.x + r, screen.y);
            let s = Pos2::new(screen.x, screen.y + r);
            let w = Pos2::new(screen.x - r, screen.y);
            painter.line_segment([n, e], stroke);
            painter.line_segment([e, s], stroke);
            painter.line_segment([s, w], stroke);
            painter.line_segment([w, n], stroke);
        }
        SnapKind::Intersection => {
            let r = 4.5_f32;
            painter.line_segment(
                [Pos2::new(screen.x - r, screen.y - r), Pos2::new(screen.x + r, screen.y + r)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(screen.x + r, screen.y - r), Pos2::new(screen.x - r, screen.y + r)],
                stroke,
            );
        }
        SnapKind::TrackingCrossing => {
            let r = 5.0_f32;
            painter.line_segment(
                [Pos2::new(screen.x - r, screen.y), Pos2::new(screen.x + r, screen.y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(screen.x, screen.y - r), Pos2::new(screen.x, screen.y + r)],
                stroke,
            );
        }
        SnapKind::OnCurve => {
            painter.circle_stroke(screen, 4.0, stroke);
        }
        _ => {
            painter.circle_stroke(screen, 3.5, stroke);
        }
    };
    draw(halo);
    draw(fg);
}

fn paint_snap_badge_row(
    painter: &egui::Painter,
    origin: Pos2,
    labels: &[&'static str],
    theme: &crate::theme::Theme,
) {
    let mut x = origin.x;
    let y = origin.y;
    let h = 16.0_f32;
    let bg = theme.with_alpha(theme.popup, 235);
    let border = Stroke::new(1.0, theme.with_alpha(theme.accent, 210));
    let text_color = theme.color(theme.text);
    for &label in labels {
        let w = (label.chars().count() as f32 * 6.4 + 8.0).max(18.0);
        let rect = Rect::from_min_size(Pos2::new(x, y - h * 0.5), EVec2::new(w, h));
        painter.rect_filled(rect, egui::CornerRadius::same(4), bg);
        painter.rect_stroke(rect, egui::CornerRadius::same(4), border, egui::StrokeKind::Inside);
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(10.0),
            text_color,
        );
        x += w + 3.0;
    }
}

fn paint_cursor_hud(
    painter: &egui::Painter,
    interaction: Rect,
    anchor: Pos2,
    text: &str,
    theme: &crate::theme::Theme,
) {
    let w = (text.chars().count() as f32 * 6.0 + 12.0).max(48.0);
    let h = 18.0_f32;
    let max_x = (interaction.right() - w - 6.0).max(interaction.left() + 6.0);
    let max_y = (interaction.bottom() - h - 6.0).max(interaction.top() + 6.0);
    let pos = Pos2::new(
        anchor.x.clamp(interaction.left() + 6.0, max_x),
        anchor.y.clamp(interaction.top() + 6.0, max_y),
    );
    let rect = Rect::from_min_size(pos, EVec2::new(w, h));
    painter.rect_filled(rect, egui::CornerRadius::same(4), theme.with_alpha(theme.popup, 210));
    painter.rect_stroke(
        rect,
        egui::CornerRadius::same(4),
        Stroke::new(1.0, theme.with_alpha(theme.border, 180)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        text,
        egui::FontId::monospace(10.0),
        theme.color(theme.text),
    );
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SketchHit {
    Point(usize),
    Curve(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BadgeOwner {
    Curve(usize),
    Point(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BadgeKind {
    Horizontal,
    Vertical,
    Equal,
    Parallel,
    Perpendicular,
    Tangent,
    Concentric,
    Collinear,
    Coincident,
    Midpoint,
    PointOnLine,
    PointOnCircle,
    Symmetric,
    Fix,
}

struct ConstraintBadgeLayout {
    index: usize,
    rect: Rect,
    kind: BadgeKind,
    unmet: bool,
    selected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DimensionKind {
    Linear,
    Radius,
    Angle,
}

struct DimensionLayout {
    index: usize,
    kind: DimensionKind,
    pill_rect: Rect,
    label: String,
    value: f64,
    unmet: bool,
    selected: bool,
    driven: bool,
    p0: Pos2,
    p1: Pos2,
    d0: Pos2,
    d1: Pos2,
    arc_points: Vec<Pos2>,
}

fn format_dim_value(value: f64) -> String {
    format!("{value:.2}")
}

fn format_driven_label(label: String, driven: bool) -> String {
    if driven { format!("({label})") } else { label }
}

fn constraint_display_name(kind: &ConstraintKind) -> &'static str {
    match kind {
        ConstraintKind::Horizontal { .. } => "Horizontal",
        ConstraintKind::Vertical { .. } => "Vertical",
        ConstraintKind::HorizontalPoints { .. } => "Horizontal Points",
        ConstraintKind::VerticalPoints { .. } => "Vertical Points",
        ConstraintKind::Coincident { .. } => "Coincident",
        ConstraintKind::Equal { .. } => "Equal",
        ConstraintKind::Parallel { .. } => "Parallel",
        ConstraintKind::Perpendicular { .. } => "Perpendicular",
        ConstraintKind::Tangent { .. } => "Tangent",
        ConstraintKind::Concentric { .. } => "Concentric",
        ConstraintKind::Collinear { .. } => "Collinear",
        ConstraintKind::Length { .. } => "Length",
        ConstraintKind::Distance { .. } => "Distance",
        ConstraintKind::DistanceX { .. } => "Distance X",
        ConstraintKind::DistanceY { .. } => "Distance Y",
        ConstraintKind::Radius { .. } => "Radius",
        ConstraintKind::Diameter { .. } => "Diameter",
        ConstraintKind::Angle { .. } => "Angle",
        ConstraintKind::Midpoint { .. } => "Midpoint",
        ConstraintKind::PointOnLine { .. } => "Point on Line",
        ConstraintKind::PointOnCircle { .. } => "Point on Circle",
        ConstraintKind::Symmetric { .. } => "Symmetric",
        ConstraintKind::Fix { .. } => "Fix",
    }
}

fn constraint_curve_refs(kind: &ConstraintKind) -> HashSet<usize> {
    match *kind {
        ConstraintKind::Horizontal { l }
        | ConstraintKind::Vertical { l }
        | ConstraintKind::Length { l, .. }
        | ConstraintKind::Midpoint { l, .. }
        | ConstraintKind::PointOnLine { l, .. } => HashSet::from([l]),
        ConstraintKind::Radius { c, .. }
        | ConstraintKind::Diameter { c, .. }
        | ConstraintKind::PointOnCircle { c, .. } => HashSet::from([c]),
        ConstraintKind::Symmetric { line, .. } => HashSet::from([line]),
        ConstraintKind::Equal { a, b }
        | ConstraintKind::Parallel { a, b }
        | ConstraintKind::Perpendicular { a, b }
        | ConstraintKind::Tangent { a, b }
        | ConstraintKind::Concentric { a, b }
        | ConstraintKind::Collinear { a, b }
        | ConstraintKind::Angle { a, b, .. } => HashSet::from([a, b]),
        ConstraintKind::Coincident { .. }
        | ConstraintKind::HorizontalPoints { .. }
        | ConstraintKind::VerticalPoints { .. }
        | ConstraintKind::Distance { .. }
        | ConstraintKind::DistanceX { .. }
        | ConstraintKind::DistanceY { .. }
        | ConstraintKind::Fix { .. } => HashSet::new(),
    }
}

fn constraint_point_refs(kind: &ConstraintKind) -> HashSet<usize> {
    match *kind {
        ConstraintKind::Coincident { a, b }
        | ConstraintKind::HorizontalPoints { a, b }
        | ConstraintKind::VerticalPoints { a, b }
        | ConstraintKind::Distance { a, b, .. }
        | ConstraintKind::DistanceX { a, b, .. }
        | ConstraintKind::DistanceY { a, b, .. }
        | ConstraintKind::Symmetric { a, b, .. } => HashSet::from([a, b]),
        ConstraintKind::Midpoint { p, .. }
        | ConstraintKind::PointOnLine { p, .. }
        | ConstraintKind::PointOnCircle { p, .. }
        | ConstraintKind::Fix { p } => HashSet::from([p]),
        _ => HashSet::new(),
    }
}

fn curve_midpoint(sketch: &Sketch, curve_idx: usize) -> Option<Vec2> {
    let curve = sketch.curves.get(curve_idx)?;
    match curve.kind {
        CurveKind::Line { a, b } => Some((sketch.point(a)? + sketch.point(b)?) * 0.5),
        CurveKind::Circle { c, r } => Some(sketch.point(c)? + Vec2::new(0.0, r)),
        CurveKind::Arc { c, a, b } => {
            let (pc, pa, pb) = (sketch.point(c)?, sketch.point(a)?, sketch.point(b)?);
            let r = pc.dist(pa);
            let a0 = (pa.y - pc.y).atan2(pa.x - pc.x);
            let a1 = (pb.y - pc.y).atan2(pb.x - pc.x);
            let mut sweep = a1 - a0;
            while sweep < 0.0 {
                sweep += std::f64::consts::TAU;
            }
            let mid = a0 + sweep * 0.5;
            Some(pc + Vec2::new(r * mid.cos(), r * mid.sin()))
        }
        CurveKind::Ellipse { c, .. } => sketch.point(c),
        CurveKind::Spline { .. } => {
            let pts = sketch.polyline(curve_idx);
            pts.get(pts.len() / 2).copied()
        }
    }
}

fn curve_center_pos(sketch: &Sketch, curve_idx: usize) -> Option<Vec2> {
    match sketch.curves.get(curve_idx)?.kind {
        CurveKind::Circle { c, .. } | CurveKind::Arc { c, .. } | CurveKind::Ellipse { c, .. } => {
            sketch.point(c)
        }
        _ => curve_midpoint(sketch, curve_idx),
    }
}

fn constraint_badge_anchor(
    sketch: &Sketch,
    kind: &ConstraintKind,
) -> Option<(BadgeOwner, Vec2, EVec2, BadgeKind)> {
    match *kind {
        ConstraintKind::Horizontal { l } => Some((
            BadgeOwner::Curve(l),
            curve_midpoint(sketch, l)?,
            EVec2::new(0.0, -18.0),
            BadgeKind::Horizontal,
        )),
        ConstraintKind::Vertical { l } => Some((
            BadgeOwner::Curve(l),
            curve_midpoint(sketch, l)?,
            EVec2::new(18.0, 0.0),
            BadgeKind::Vertical,
        )),
        ConstraintKind::Equal { a, .. } => Some((
            BadgeOwner::Curve(a),
            curve_midpoint(sketch, a)?,
            EVec2::new(0.0, -18.0),
            BadgeKind::Equal,
        )),
        ConstraintKind::Parallel { a, .. } => Some((
            BadgeOwner::Curve(a),
            curve_midpoint(sketch, a)?,
            EVec2::new(0.0, -18.0),
            BadgeKind::Parallel,
        )),
        ConstraintKind::Perpendicular { a, b } => {
            let shared =
                match (sketch.curves.get(a)?.kind.clone(), sketch.curves.get(b)?.kind.clone()) {
                    (CurveKind::Line { a: a0, b: b0 }, CurveKind::Line { a: a1, b: b1 }) => {
                        if a0 == a1 || a0 == b1 {
                            Some(a0)
                        } else if b0 == a1 || b0 == b1 {
                            Some(b0)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
            if let Some(p) = shared {
                Some((
                    BadgeOwner::Point(p),
                    sketch.point(p)?,
                    EVec2::new(14.0, -14.0),
                    BadgeKind::Perpendicular,
                ))
            } else {
                Some((
                    BadgeOwner::Curve(a),
                    curve_midpoint(sketch, a)?,
                    EVec2::new(0.0, -18.0),
                    BadgeKind::Perpendicular,
                ))
            }
        }
        ConstraintKind::Tangent { a, b } => {
            let anchor = tangent_badge_point(sketch, a, b).or_else(|| curve_midpoint(sketch, a))?;
            Some((BadgeOwner::Curve(a), anchor, EVec2::new(12.0, -14.0), BadgeKind::Tangent))
        }
        ConstraintKind::Concentric { a, .. } => Some((
            BadgeOwner::Curve(a),
            curve_center_pos(sketch, a)?,
            EVec2::new(16.0, -16.0),
            BadgeKind::Concentric,
        )),
        ConstraintKind::Collinear { a, .. } => Some((
            BadgeOwner::Curve(a),
            curve_midpoint(sketch, a)?,
            EVec2::new(0.0, -18.0),
            BadgeKind::Collinear,
        )),
        ConstraintKind::Coincident { a, .. } => Some((
            BadgeOwner::Point(a),
            sketch.point(a)?,
            EVec2::new(14.0, -14.0),
            BadgeKind::Coincident,
        )),
        ConstraintKind::Midpoint { p, .. } => Some((
            BadgeOwner::Point(p),
            sketch.point(p)?,
            EVec2::new(14.0, -14.0),
            BadgeKind::Midpoint,
        )),
        ConstraintKind::HorizontalPoints { a, b } => {
            let mid = (sketch.point(a)? + sketch.point(b)?) * 0.5;
            Some((BadgeOwner::Point(a), mid, EVec2::new(0.0, -16.0), BadgeKind::Horizontal))
        }
        ConstraintKind::VerticalPoints { a, b } => {
            let mid = (sketch.point(a)? + sketch.point(b)?) * 0.5;
            Some((BadgeOwner::Point(a), mid, EVec2::new(16.0, 0.0), BadgeKind::Vertical))
        }
        ConstraintKind::PointOnLine { p, .. } => Some((
            BadgeOwner::Point(p),
            sketch.point(p)?,
            EVec2::new(14.0, -14.0),
            BadgeKind::PointOnLine,
        )),
        ConstraintKind::PointOnCircle { p, .. } => Some((
            BadgeOwner::Point(p),
            sketch.point(p)?,
            EVec2::new(14.0, -14.0),
            BadgeKind::PointOnCircle,
        )),
        ConstraintKind::Symmetric { a, b, line } => {
            let anchor = sketch
                .point(a)
                .zip(sketch.point(b))
                .map(|(pa, pb)| (pa + pb) * 0.5)
                .or_else(|| curve_midpoint(sketch, line))?;
            Some((BadgeOwner::Curve(line), anchor, EVec2::new(0.0, -18.0), BadgeKind::Symmetric))
        }
        ConstraintKind::Fix { p } => {
            Some((BadgeOwner::Point(p), sketch.point(p)?, EVec2::new(-14.0, -14.0), BadgeKind::Fix))
        }
        ConstraintKind::Length { .. }
        | ConstraintKind::Distance { .. }
        | ConstraintKind::DistanceX { .. }
        | ConstraintKind::DistanceY { .. }
        | ConstraintKind::Radius { .. }
        | ConstraintKind::Diameter { .. }
        | ConstraintKind::Angle { .. } => None,
    }
}

fn tangent_badge_point(sketch: &Sketch, a: usize, b: usize) -> Option<Vec2> {
    let info = |idx: usize| -> Option<(Vec2, f64)> {
        match sketch.curves.get(idx)?.kind {
            CurveKind::Circle { c, r } => Some((sketch.point(c)?, r)),
            CurveKind::Arc { c, a, .. } => {
                let pc = sketch.point(c)?;
                Some((pc, pc.dist(sketch.point(a)?)))
            }
            _ => None,
        }
    };
    let line_pts = |idx: usize| -> Option<(Vec2, Vec2)> {
        match sketch.curves.get(idx)?.kind {
            CurveKind::Line { a, b } => Some((sketch.point(a)?, sketch.point(b)?)),
            _ => None,
        }
    };
    if let (Some((la, lb)), Some((cc, _))) = (line_pts(a), info(b)) {
        let ab = lb - la;
        let len_sq = ab.length_sq();
        if len_sq > 1.0e-9 {
            let t = ((cc - la).dot(ab) / len_sq).clamp(0.0, 1.0);
            return Some(la + ab * t);
        }
    } else if let (Some((cc, _)), Some((la, lb))) = (info(a), line_pts(b)) {
        let ab = lb - la;
        let len_sq = ab.length_sq();
        if len_sq > 1.0e-9 {
            let t = ((cc - la).dot(ab) / len_sq).clamp(0.0, 1.0);
            return Some(la + ab * t);
        }
    } else if let (Some((ca, ra)), Some((cb, _))) = (info(a), info(b))
        && let Some(dir) = (cb - ca).normalized()
    {
        return Some(ca + dir * ra);
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn build_linear_dimension(
    index: usize,
    wa: Vec2,
    wb: Vec2,
    value: f64,
    unmet: bool,
    selected: bool,
    driven: bool,
    project_pt: impl Fn(Vec2) -> Option<Pos2>,
) -> Option<DimensionLayout> {
    let p0 = project_pt(wa)?;
    let p1 = project_pt(wb)?;
    let seg = p1 - p0;
    let dir = if seg.length() > 1.0 { seg.normalized() } else { EVec2::new(1.0, 0.0) };
    let mut n = EVec2::new(-dir.y, dir.x);
    if n.y > 0.25 {
        n = -n;
    }
    let offset = 20.0_f32;
    let d0 = p0 + n * offset;
    let d1 = p1 + n * offset;
    let label = format_driven_label(format_dim_value(value), driven);
    let pill_w = (label.len() as f32 * 6.8 + 12.0).max(44.0);
    let pill_rect = Rect::from_center_size(d0 + (d1 - d0) * 0.5, EVec2::new(pill_w, 20.0));
    Some(DimensionLayout {
        index,
        kind: DimensionKind::Linear,
        pill_rect,
        label,
        value,
        unmet,
        selected,
        driven,
        p0,
        p1,
        d0,
        d1,
        arc_points: Vec::new(),
    })
}

fn paint_arrow(painter: &egui::Painter, tip: Pos2, dir_from_tip: EVec2, color: egui::Color32) {
    let d = dir_from_tip.normalized();
    if d.length() <= f32::EPSILON {
        return;
    }
    let perp = EVec2::new(-d.y, d.x);
    let back = tip + d * 6.0;
    let wing = perp * 2.5;
    painter.add(egui::Shape::convex_polygon(
        vec![tip, back + wing, back - wing],
        color,
        Stroke::NONE,
    ));
}

fn paint_dimensions(
    painter: &egui::Painter,
    dims: &[DimensionLayout],
    editing_idx: Option<usize>,
    theme: &crate::theme::Theme,
) {
    for dim in dims {
        let color = if dim.unmet {
            egui::Color32::from_rgb(245, 92, 92)
        } else if dim.selected {
            theme.color(theme.highlight)
        } else if dim.driven {
            theme.color(theme.muted)
        } else {
            theme.with_alpha(theme.accent, 220)
        };
        let line_stroke = Stroke::new(if dim.selected { 1.5 } else { 1.0 }, color);
        let ext_stroke = Stroke::new(1.0, color.gamma_multiply(0.55));
        match dim.kind {
            DimensionKind::Linear => {
                let ext = dim.d0 - dim.p0;
                let ext_dir = ext.normalized();
                painter.line_segment([dim.p0 + ext_dir * 3.0, dim.d0 + ext_dir * 5.0], ext_stroke);
                painter.line_segment([dim.p1 + ext_dir * 3.0, dim.d1 + ext_dir * 5.0], ext_stroke);
                painter.line_segment([dim.d0, dim.d1], line_stroke);
                let seg_dir = (dim.d1 - dim.d0).normalized();
                if dim.d0.distance(dim.d1) > 14.0 {
                    paint_arrow(painter, dim.d0, seg_dir, color);
                    paint_arrow(painter, dim.d1, -seg_dir, color);
                }
            }
            DimensionKind::Radius => {
                let leader_dir = (dim.p1 - dim.p0).normalized();
                painter.line_segment([dim.p0, dim.p1], line_stroke);
                if dim.d1.distance(dim.p0) > dim.p1.distance(dim.p0) {
                    painter.line_segment([dim.p1, dim.d1], ext_stroke);
                }
                paint_arrow(painter, dim.p1, -leader_dir, color);
                painter.circle_filled(dim.p0, 2.0, color);
            }
            DimensionKind::Angle => {
                for seg in dim.arc_points.windows(2) {
                    painter.line_segment([seg[0], seg[1]], line_stroke);
                }
                if dim.arc_points.len() >= 2 {
                    let start_dir = (dim.arc_points[1] - dim.arc_points[0]).normalized();
                    let n = dim.arc_points.len();
                    let end_dir = (dim.arc_points[n - 2] - dim.arc_points[n - 1]).normalized();
                    paint_arrow(painter, dim.arc_points[0], start_dir, color);
                    paint_arrow(painter, dim.arc_points[n - 1], end_dir, color);
                }
            }
        }
        if editing_idx == Some(dim.index) {
            continue;
        }
        let bg = if dim.unmet {
            egui::Color32::from_rgba_unmultiplied(110, 26, 26, 235)
        } else if dim.selected {
            theme.with_alpha(theme.popup, 250)
        } else {
            theme.with_alpha(theme.popup, 225)
        };
        painter.rect_filled(dim.pill_rect, egui::CornerRadius::same(4), bg);
        painter.rect_stroke(
            dim.pill_rect,
            egui::CornerRadius::same(4),
            Stroke::new(if dim.selected || dim.unmet { 1.4 } else { 1.0 }, color),
            egui::StrokeKind::Inside,
        );
        let text_color = if dim.unmet {
            egui::Color32::from_rgb(255, 220, 220)
        } else if dim.driven {
            theme.color(theme.muted)
        } else {
            theme.color(theme.text)
        };
        painter.text(
            dim.pill_rect.center(),
            egui::Align2::CENTER_CENTER,
            &dim.label,
            egui::FontId::proportional(11.0),
            text_color,
        );
    }
}

fn paint_constraint_badges(
    painter: &egui::Painter,
    badges: &[ConstraintBadgeLayout],
    theme: &crate::theme::Theme,
) {
    for badge in badges {
        let (bg, border, fg) = if badge.unmet {
            (
                egui::Color32::from_rgba_unmultiplied(150, 32, 32, 235),
                egui::Color32::from_rgb(245, 92, 92),
                egui::Color32::WHITE,
            )
        } else if badge.selected {
            (theme.color(theme.highlight), egui::Color32::WHITE, egui::Color32::WHITE)
        } else {
            (
                theme.with_alpha(theme.popup, 220),
                theme.with_alpha(theme.accent, 190),
                theme.color(theme.text),
            )
        };
        let radius = egui::CornerRadius::same(4);
        painter.rect_filled(badge.rect, radius, bg);
        painter.rect_stroke(badge.rect, radius, Stroke::new(1.0, border), egui::StrokeKind::Inside);
        let c = badge.rect.center();
        let s = Stroke::new(1.4, fg);
        match badge.kind {
            BadgeKind::Horizontal => {
                painter.line_segment([Pos2::new(c.x - 5.0, c.y), Pos2::new(c.x + 5.0, c.y)], s);
            }
            BadgeKind::Vertical => {
                painter.line_segment([Pos2::new(c.x, c.y - 5.0), Pos2::new(c.x, c.y + 5.0)], s);
            }
            BadgeKind::Equal => {
                painter.line_segment(
                    [Pos2::new(c.x - 4.5, c.y - 2.2), Pos2::new(c.x + 4.5, c.y - 2.2)],
                    s,
                );
                painter.line_segment(
                    [Pos2::new(c.x - 4.5, c.y + 2.2), Pos2::new(c.x + 4.5, c.y + 2.2)],
                    s,
                );
            }
            BadgeKind::Parallel => {
                painter.line_segment(
                    [Pos2::new(c.x - 3.6, c.y + 4.5), Pos2::new(c.x - 0.6, c.y - 4.5)],
                    s,
                );
                painter.line_segment(
                    [Pos2::new(c.x + 0.6, c.y + 4.5), Pos2::new(c.x + 3.6, c.y - 4.5)],
                    s,
                );
            }
            BadgeKind::Perpendicular => {
                painter.line_segment(
                    [Pos2::new(c.x - 5.0, c.y + 3.8), Pos2::new(c.x + 5.0, c.y + 3.8)],
                    s,
                );
                painter.line_segment([Pos2::new(c.x, c.y - 4.2), Pos2::new(c.x, c.y + 3.8)], s);
            }
            BadgeKind::Tangent => {
                painter.text(
                    c,
                    egui::Align2::CENTER_CENTER,
                    "T",
                    egui::FontId::proportional(11.0),
                    fg,
                );
            }
            BadgeKind::Concentric => {
                painter.circle_stroke(c, 4.6, s);
                painter.circle_stroke(c, 2.0, s);
            }
            BadgeKind::Collinear => {
                for dy in [-3.2_f32, 0.0, 3.2] {
                    painter.line_segment(
                        [Pos2::new(c.x - 4.5, c.y + dy), Pos2::new(c.x + 4.5, c.y + dy)],
                        Stroke::new(1.2, fg),
                    );
                }
            }
            BadgeKind::Coincident => {
                painter.circle_filled(c, 2.8, fg);
            }
            BadgeKind::Midpoint => {
                painter.text(
                    c,
                    egui::Align2::CENTER_CENTER,
                    "M",
                    egui::FontId::proportional(10.5),
                    fg,
                );
            }
            BadgeKind::PointOnLine => {
                painter.line_segment(
                    [Pos2::new(c.x - 5.0, c.y + 3.2), Pos2::new(c.x + 5.0, c.y - 3.2)],
                    Stroke::new(1.2, fg),
                );
                painter.circle_filled(c, 2.2, fg);
            }
            BadgeKind::PointOnCircle => {
                painter.circle_stroke(c, 4.2, Stroke::new(1.2, fg));
                painter.circle_filled(Pos2::new(c.x + 3.0, c.y - 3.0), 2.0, fg);
            }
            BadgeKind::Symmetric => {
                painter.line_segment(
                    [Pos2::new(c.x, c.y - 5.0), Pos2::new(c.x, c.y + 5.0)],
                    Stroke::new(1.2, fg),
                );
                painter.circle_filled(Pos2::new(c.x - 3.8, c.y), 1.8, fg);
                painter.circle_filled(Pos2::new(c.x + 3.8, c.y), 1.8, fg);
            }
            BadgeKind::Fix => {
                let body = Rect::from_center_size(Pos2::new(c.x, c.y + 2.0), EVec2::new(7.5, 5.5));
                painter.rect_filled(body, egui::CornerRadius::same(1), fg);
                painter.circle_stroke(Pos2::new(c.x, c.y - 2.2), 2.3, Stroke::new(1.2, fg));
            }
        }
    }
}

struct MarqueeSelection {
    points: HashSet<usize>,
    curves: HashSet<usize>,
}

fn options_popover_pos(
    dock: Rect,
    active_tool_rect: Option<Rect>,
    interaction: Rect,
    popover_size: EVec2,
) -> Pos2 {
    let margin = 8.0;
    let raw_x = dock.max.x + margin;
    let raw_y = active_tool_rect.map(|r| r.top()).unwrap_or_else(|| dock.center().y - 54.0);
    let x = raw_x.clamp(
        interaction.left() + margin,
        (interaction.right() - popover_size.x - margin).max(interaction.left() + margin),
    );
    let y = raw_y.clamp(
        interaction.top() + margin,
        (interaction.bottom() - popover_size.y - margin).max(interaction.top() + margin),
    );
    Pos2::new(x, y)
}

fn paint_marquee_box(painter: &egui::Painter, start: Pos2, end: Pos2) {
    let rect = Rect::from_two_pos(start, end);
    let crossing = end.x < start.x;
    if crossing {
        let border = egui::Color32::from_rgb(52, 199, 130);
        let fill = egui::Color32::from_rgba_unmultiplied(52, 199, 130, 36);
        painter.rect_filled(rect, 0.0, fill);
        let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom()];
        let stroke = Stroke::new(1.5, border);
        for i in 0..4 {
            painter.add(egui::Shape::dashed_line(
                &[corners[i], corners[(i + 1) % 4]],
                stroke,
                6.0,
                4.0,
            ));
        }
    } else {
        let border = egui::Color32::from_rgb(64, 152, 255);
        let fill = egui::Color32::from_rgba_unmultiplied(64, 152, 255, 36);
        painter.rect_filled(rect, 0.0, fill);
        painter.rect_stroke(rect, 0.0, Stroke::new(1.5, border), egui::StrokeKind::Inside);
    }
}

/// Does the segment `a..=b` intersect or lie inside `rect` (Liang-Barsky)?
fn segment_hits_rect(a: Pos2, b: Pos2, rect: Rect) -> bool {
    if rect.contains(a) || rect.contains(b) {
        return true;
    }
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;
    let checks = [
        (-dx, a.x - rect.left()),
        (dx, rect.right() - a.x),
        (-dy, a.y - rect.top()),
        (dy, rect.bottom() - a.y),
    ];
    for (p, q) in checks {
        if p.abs() <= f32::EPSILON {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return false;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    t0 <= t1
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
            snaps: Vec::new(),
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
            snaps: Vec::new(),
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

    #[test]
    fn escape_cancels_drag_select_box_options_then_clears_selection() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(10.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let pt = match gui.sketch.curves[line].kind {
            CurveKind::Line { b, .. } => b,
            _ => unreachable!(),
        };
        let orig = gui.sketch.point(pt).unwrap();

        // Active drag is canceled and restores point position.
        gui.selected_point = Some(pt);
        gui.drag = Some(SketchDrag {
            start: orig,
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::MovePoints(vec![(pt, orig)]),
        });
        gui.drag_to(Vec2::new(35.0, 12.0));
        assert!(gui.sketch.point(pt).unwrap().dist(Vec2::new(35.0, 12.0)) < 1.0e-6);
        gui.handle_escape();
        assert!(gui.drag.is_none());
        assert!(gui.sketch.point(pt).unwrap().dist(orig) < 1.0e-6);
        assert_eq!(gui.selected_point, Some(pt));

        // Active marquee box is canceled without clearing selection.
        gui.select_box = Some((Pos2::new(10.0, 10.0), Pos2::new(120.0, 90.0)));
        gui.handle_escape();
        assert!(gui.select_box.is_none());
        assert_eq!(gui.selected_point, Some(pt));

        // Escape in a non-Select tool switches back to Select and closes options.
        gui.tool = Tool::Rectangle;
        gui.options_open = true;
        gui.handle_escape();
        assert!(gui.tool == Tool::Select);
        assert!(!gui.options_open);

        // Escape in Select with options open closes options before clearing selection.
        gui.selected_curves.insert(line);
        gui.selected_points.insert(pt);
        gui.selected_point = None;
        gui.options_open = true;
        gui.handle_escape();
        assert!(!gui.options_open);
        assert!(gui.selected_curves.contains(&line));

        // Final Escape clears all selection fields.
        gui.handle_escape();
        assert!(gui.selected_point.is_none());
        assert!(gui.selected_points.is_empty());
        assert!(gui.selected_curves.is_empty());
    }

    #[test]
    fn marquee_window_vs_crossing_selects_expected_points_and_curves() {
        let mut gui = SketchGui::default();
        // Line 0: wholly inside box.
        let inside = gui
            .sketch
            .add_line(Vec2::new(-5.0, -5.0), Vec2::new(5.0, 5.0), None, None, None)
            .unwrap();
        // Line 1: spans completely across the box with both endpoints outside.
        let crossing = gui
            .sketch
            .add_line(Vec2::new(-40.0, 0.0), Vec2::new(40.0, 0.0), None, None, None)
            .unwrap();
        // Line 2: completely outside.
        let outside = gui
            .sketch
            .add_line(Vec2::new(-50.0, 40.0), Vec2::new(50.0, 40.0), None, None, None)
            .unwrap();

        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, EVec2::new(800.0, 600.0));
        let screen_box = |x0: f64, y0: f64, x1: f64, y1: f64| -> (Pos2, Pos2) {
            let corners =
                [Vec2::new(x0, y0), Vec2::new(x1, y0), Vec2::new(x1, y1), Vec2::new(x0, y1)];
            let mut rect = Rect::NOTHING;
            for c in corners {
                let s = project(viewport, &camera, [0.0; 2], c).unwrap();
                rect.extend_with(s);
            }
            (rect.min, rect.max)
        };
        let (left_top, right_bottom) = screen_box(-12.0, -12.0, 12.0, 12.0);

        // Left-to-right (window): only fully enclosed line and its endpoints.
        gui.apply_select_box(viewport, &camera, [0.0; 2], left_top, right_bottom, false);
        assert!(gui.selected_curves.contains(&inside));
        assert!(!gui.selected_curves.contains(&crossing));
        assert!(!gui.selected_curves.contains(&outside));
        assert_eq!(gui.selected_points.len(), 2);
        // Origin point must never be included in marquee selections.
        assert!(!gui.selected_points.iter().any(|&i| gui.sketch.points[i].id == "origin"));

        // Right-to-left (crossing): includes both enclosed and crossing lines.
        gui.apply_select_box(viewport, &camera, [0.0; 2], right_bottom, left_top, false);
        assert!(gui.selected_curves.contains(&inside));
        assert!(gui.selected_curves.contains(&crossing));
        assert!(!gui.selected_curves.contains(&outside));

        // Additive L->R marquee around Line 2 keeps prior selection and adds Line 2.
        let (o_lt, o_rb) = screen_box(-60.0, 30.0, 60.0, 50.0);
        gui.apply_select_box(viewport, &camera, [0.0; 2], o_lt, o_rb, true);
        assert!(gui.selected_curves.contains(&inside));
        assert!(gui.selected_curves.contains(&crossing));
        assert!(gui.selected_curves.contains(&outside));
    }

    #[test]
    fn options_popover_defaults_closed_and_toggles_cleanly() {
        let mut gui = SketchGui::default();
        assert!(!gui.options_open);

        // Switching to a tool with options via its body keeps options closed.
        gui.select_tool(Tool::Rectangle, false);
        assert!(gui.tool == Tool::Rectangle);
        assert!(!gui.options_open);

        // Clicking the already-active tool with options toggles it open then closed.
        gui.select_tool(Tool::Rectangle, false);
        assert!(gui.options_open);
        gui.select_tool(Tool::Rectangle, false);
        assert!(!gui.options_open);

        // Clicking the chevron on the active tool opens it; switching tools closes it.
        gui.select_tool(Tool::Rectangle, true);
        assert!(gui.options_open);
        gui.select_tool(Tool::Circle, false);
        assert!(gui.tool == Tool::Circle);
        assert!(!gui.options_open);

        // Clicking the chevron on an inactive tool switches and opens its options.
        gui.select_tool(Tool::Polygon, true);
        assert!(gui.tool == Tool::Polygon);
        assert!(gui.options_open);

        // Switching to a tool without options always closes options.
        gui.select_tool(Tool::Ellipse, true);
        assert!(gui.tool == Tool::Ellipse);
        assert!(!gui.options_open);

        // Popover position anchors to the active tool row and clamps to interaction bounds.
        let interaction = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(800.0, 500.0));
        let dock = Rect::from_min_max(Pos2::new(0.0, 100.0), Pos2::new(44.0, 460.0));
        let active_row = Rect::from_min_max(Pos2::new(0.0, 430.0), Pos2::new(44.0, 465.0));
        let pos =
            options_popover_pos(dock, Some(active_row), interaction, EVec2::new(180.0, 120.0));
        assert_eq!(pos.x, dock.max.x + 8.0);
        assert_eq!(pos.y, interaction.bottom() - 120.0 - 8.0);
    }

    #[test]
    fn segment_hits_rect_handles_collinear_and_diagonal_crossings() {
        let r = Rect::from_min_max(Pos2::new(10.0, 10.0), Pos2::new(50.0, 50.0));
        assert!(segment_hits_rect(Pos2::new(0.0, 30.0), Pos2::new(60.0, 30.0), r));
        assert!(segment_hits_rect(Pos2::new(0.0, 0.0), Pos2::new(60.0, 60.0), r));
        assert!(segment_hits_rect(Pos2::new(0.0, 10.0), Pos2::new(60.0, 10.0), r));
        assert!(segment_hits_rect(Pos2::new(20.0, 20.0), Pos2::new(30.0, 30.0), r));
        assert!(!segment_hits_rect(Pos2::new(0.0, 5.0), Pos2::new(60.0, 5.0), r));
        assert!(!segment_hits_rect(Pos2::new(55.0, 0.0), Pos2::new(55.0, 60.0), r));
    }

    #[test]
    fn click_hit_supports_single_and_additive_point_and_curve_selection() {
        let mut gui = SketchGui::default();
        let l0 = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let l1 = gui
            .sketch
            .add_line(Vec2::new(0.0, 10.0), Vec2::new(10.0, 10.0), None, None, None)
            .unwrap();

        assert!(gui.apply_click_hit(SketchHit::Curve(l0), false));
        assert_eq!(gui.selected_curves, HashSet::from([l0]));

        // Shift-click adds l1; Shift-clicking l0 again removes it without starting drag.
        assert!(gui.apply_click_hit(SketchHit::Curve(l1), true));
        assert_eq!(gui.selected_curves, HashSet::from([l0, l1]));
        assert!(!gui.apply_click_hit(SketchHit::Curve(l0), true));
        assert_eq!(gui.selected_curves, HashSet::from([l1]));
    }

    #[test]
    fn single_mode_tools_have_no_options_chevron() {
        assert!(!Tool::Select.has_options());
        assert!(!Tool::Ellipse.has_options());
        assert!(Tool::Line.has_options());
        assert!(Tool::Polyline.has_options());
        assert!(Tool::Rectangle.has_options());
        assert!(Tool::Circle.has_options());
        assert!(Tool::Arc.has_options());
        assert!(Tool::Slot.has_options());
        assert!(Tool::Polygon.has_options());
        assert!(Tool::Point.has_options());
        assert!(Tool::Fillet.has_options());
        assert!(Tool::Trim.has_options());
        assert!(Tool::Offset.has_options());
        assert!(Tool::Pattern.has_options());
    }

    #[test]
    fn horizontal_constraint_works_preselected_and_interactive() {
        let mut gui = SketchGui::default();
        let l1 = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 4.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(l1);
        gui.apply_constraint(0);
        assert!(gui.active_constraint.is_none());
        let (a1, b1) = gui.line_endpoints(l1).unwrap();
        let (pa1, pb1) = (gui.sketch.point(a1).unwrap(), gui.sketch.point(b1).unwrap());
        assert!((pa1.y - pb1.y).abs() < 1.0e-4, "expected horizontal: {} vs {}", pa1.y, pb1.y);

        // Interactive click-to-apply with empty selection.
        let l2 = gui
            .sketch
            .add_line(Vec2::new(20.0, 0.0), Vec2::new(30.0, 6.0), None, None, None)
            .unwrap();
        gui.clear_selection();
        gui.apply_constraint(0);
        assert_eq!(gui.active_constraint, Some(0));
        gui.handle_interactive_constraint_pick(SketchHit::Curve(l2));
        assert!(gui.active_constraint.is_none());
        let (a2, b2) = gui.line_endpoints(l2).unwrap();
        let (pa2, pb2) = (gui.sketch.point(a2).unwrap(), gui.sketch.point(b2).unwrap());
        assert!((pa2.y - pb2.y).abs() < 1.0e-4, "expected horizontal: {} vs {}", pa2.y, pb2.y);

        // Escape cancels interactive mode cleanly.
        gui.apply_constraint(1);
        assert_eq!(gui.active_constraint, Some(1));
        gui.handle_escape();
        assert!(gui.active_constraint.is_none());
    }

    #[test]
    fn coincident_constraint_merges_two_points_and_point_on_line() {
        let mut gui = SketchGui::default();
        let p1 = gui.sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p2 = gui.sketch.add_point(Vec2::new(6.0, 8.0), None).unwrap();
        gui.selected_points.insert(p1);
        gui.selected_points.insert(p2);
        gui.apply_constraint(2); // Coincident
        assert!(gui.active_constraint.is_none());
        assert!(
            gui.sketch.point(p1).unwrap().dist(gui.sketch.point(p2).unwrap()) < 1.0e-4,
            "coincident points did not merge"
        );

        // Interactive coincident pick.
        let p3 = gui.sketch.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let p4 = gui.sketch.add_point(Vec2::new(15.0, 5.0), None).unwrap();
        gui.clear_selection();
        gui.apply_constraint(2);
        assert_eq!(gui.active_constraint, Some(2));
        gui.handle_interactive_constraint_pick(SketchHit::Point(p3));
        assert_eq!(gui.pending_constraint_point, Some(p3));
        gui.handle_interactive_constraint_pick(SketchHit::Point(p4));
        assert!(gui.active_constraint.is_none());
        assert!(
            gui.sketch.point(p3).unwrap().dist(gui.sketch.point(p4).unwrap()) < 1.0e-4,
            "interactive coincident points did not merge"
        );

        // Interactive point-on-line via Coincident tool.
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 20.0), Vec2::new(20.0, 20.0), None, None, None)
            .unwrap();
        let (la, lb) = gui.line_endpoints(line).unwrap();
        gui.sketch.points[la].fixed = true;
        gui.sketch.points[lb].fixed = true;
        let p5 = gui.sketch.add_point(Vec2::new(10.0, 25.0), None).unwrap();
        gui.apply_constraint(2);
        gui.handle_interactive_constraint_pick(SketchHit::Point(p5));
        gui.handle_interactive_constraint_pick(SketchHit::Curve(line));
        assert!(matches!(
            gui.sketch.constraints.last().map(|c| &c.kind),
            Some(ConstraintKind::PointOnLine { p, l }) if *p == p5 && *l == line
        ));
        assert!((gui.sketch.point(p5).unwrap().y - 20.0).abs() < 1.0e-4);
    }

    #[test]
    fn length_radius_and_distance_dimensions_solve_on_edit() {
        let mut gui = SketchGui::default();
        // Length -> 25.0
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(line);
        gui.apply_constraint(9);
        let (len_idx, _, needs_focus) =
            gui.editing_dimension.clone().expect("length opens inline editor");
        assert!(needs_focus);
        assert!(gui.set_dimension_value(len_idx, 25.0));
        let (la, lb) = gui.line_endpoints(line).unwrap();
        let len = gui.sketch.point(la).unwrap().dist(gui.sketch.point(lb).unwrap());
        assert!((len - 25.0).abs() < 1.0e-4, "expected length 25.0, got {len}");

        // Radius -> 15.0
        let circ = gui.sketch.add_circle(Vec2::new(40.0, 0.0), 8.0, None, None).unwrap();
        gui.clear_selection();
        gui.selected_curves.insert(circ);
        gui.apply_constraint(10);
        let (rad_idx, _, _) = gui.editing_dimension.clone().expect("radius opens inline editor");
        assert!(gui.set_dimension_value(rad_idx, 15.0));
        match gui.sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => {
                assert!((r - 15.0).abs() < 1.0e-4, "expected radius 15.0, got {r}")
            }
            _ => unreachable!(),
        }

        // Distance between 2 points -> 12.0
        let pa = gui.sketch.add_point(Vec2::new(0.0, 30.0), None).unwrap();
        let pb = gui.sketch.add_point(Vec2::new(5.0, 30.0), None).unwrap();
        gui.clear_selection();
        gui.selected_points.insert(pa);
        gui.selected_points.insert(pb);
        gui.apply_constraint(9);
        let (dist_idx, _, _) = gui.editing_dimension.clone().expect("distance opens inline editor");
        assert!(gui.set_dimension_value(dist_idx, 12.0));
        let d = gui.sketch.point(pa).unwrap().dist(gui.sketch.point(pb).unwrap());
        assert!((d - 12.0).abs() < 1.0e-4, "expected distance 12.0, got {d}");
    }

    #[test]
    fn deleting_selected_constraint_removes_it_and_unfixes_point() {
        let mut gui = SketchGui::default();
        let p = gui.sketch.add_point(Vec2::new(5.0, 5.0), None).unwrap();
        gui.selected_point = Some(p);
        gui.apply_constraint(11); // Fix
        assert!(gui.sketch.points[p].fixed);
        assert_eq!(gui.sketch.constraints.len(), 1);

        gui.selected_constraint = Some(0);
        gui.delete_selection();
        assert!(gui.sketch.constraints.is_empty());
        assert!(!gui.sketch.points[p].fixed);
        assert!(gui.selected_constraint.is_none());
    }

    #[test]
    fn constrained_drag_pins_free_end_and_slides_when_anchored() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let (a, b) = gui.line_endpoints(line).unwrap();
        gui.selected_curves.insert(line);
        gui.apply_constraint(0); // Horizontal

        // Free end A follows dragged B to y = 6 while B stays right at cursor (14, 6).
        gui.drag = Some(SketchDrag {
            start: Vec2::new(10.0, 0.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::MovePoints(vec![(b, Vec2::new(10.0, 0.0))]),
        });
        gui.drag_to(Vec2::new(14.0, 6.0));
        assert!((gui.sketch.point(b).unwrap().y - 6.0).abs() < 1.0e-4);
        assert!((gui.sketch.point(a).unwrap().y - 6.0).abs() < 1.0e-4);
        assert!(!gui.sketch.points[b].fixed);

        // Now anchor A at (0, 0): dragging B to (14, 10) slides B along y = 0.
        gui.sketch.points[a].pos = Vec2::ZERO;
        gui.sketch.points[a].fixed = true;
        gui.sketch.points[b].pos = Vec2::new(10.0, 0.0);
        gui.drag = Some(SketchDrag {
            start: Vec2::new(10.0, 0.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::MovePoints(vec![(b, Vec2::new(10.0, 0.0))]),
        });
        gui.drag_to(Vec2::new(14.0, 10.0));
        assert!(gui.sketch.point(a).unwrap().dist(Vec2::ZERO) < 1.0e-4);
        assert!((gui.sketch.point(b).unwrap().y).abs() < 1.0e-4);
        assert!(!gui.sketch.points[b].fixed);
    }

    #[test]
    fn constraint_badges_stagger_and_dimensions_project() {
        let mut gui = SketchGui::default();
        let line = gui
            .sketch
            .add_line(Vec2::new(-10.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let circ = gui.sketch.add_circle(Vec2::new(0.0, 20.0), 8.0, None, None).unwrap();
        gui.sketch.add_constraint(ConstraintKind::Horizontal { l: line }, None).unwrap();
        gui.sketch.add_constraint(ConstraintKind::Parallel { a: line, b: line }, None).unwrap();
        gui.sketch.add_constraint(ConstraintKind::Length { l: line, value: 20.0 }, None).unwrap();
        gui.sketch.add_constraint(ConstraintKind::Radius { c: circ, value: 8.0 }, None).unwrap();

        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, EVec2::new(800.0, 600.0));
        let badges = gui.compute_constraint_badges(viewport, viewport, &camera, [0.0; 2]);
        assert_eq!(badges.len(), 2);
        assert!(!badges[0].rect.intersects(badges[1].rect), "badges on same curve must stagger");

        let dims = gui.compute_dimension_layouts(viewport, viewport, &camera, [0.0; 2]);
        assert_eq!(dims.len(), 2);
        assert_eq!(dims[0].label, "20.00");
        assert_eq!(dims[1].label, "R 8.00");
    }

    #[test]
    fn x_hotkey_toggles_construction_on_selection_and_draw_mode_when_empty() {
        let mut gui = SketchGui::default();
        assert_eq!(gui.draw_type, 0);

        // Nothing selected -> toggles draw_type 0 <-> 1.
        gui.toggle_construction();
        assert_eq!(gui.draw_type, 1);
        gui.toggle_construction();
        assert_eq!(gui.draw_type, 0);

        // Selected curves -> toggles curve.construction on all selected curves.
        let l0 = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();
        let l1 = gui
            .sketch
            .add_line(Vec2::new(0.0, 10.0), Vec2::new(10.0, 10.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(l0);
        gui.selected_curves.insert(l1);
        gui.dirty = false;
        gui.toggle_construction();
        assert!(gui.sketch.curves[l0].construction);
        assert!(gui.sketch.curves[l1].construction);
        assert!(gui.dirty);

        gui.dirty = false;
        gui.toggle_construction();
        assert!(!gui.sketch.curves[l0].construction);
        assert!(!gui.sketch.curves[l1].construction);
        assert!(gui.dirty);
    }

    #[test]
    fn resolve_snap_and_auto_constraints_create_expected_constraints() {
        let mut gui = SketchGui { tool: Tool::Line, ..SketchGui::default() };
        let cfg = SnapConfig { mm_per_px: 0.25, snap_to_grid: false, ..SnapConfig::default() };

        // 1. Horizontal new line auto-constraint.
        let s0 =
            gui.resolve_snap(Vec2::new(0.0, 0.0), SnapToolMode::Point { own_points: &[] }, &cfg);
        let s1 = gui.resolve_snap(
            Vec2::new(20.0, 0.3),
            SnapToolMode::Line { prev: s0.pos, own_points: &[s0.pos] },
            &cfg,
        );
        assert_eq!(s1.primary, Some(SnapKind::Horizontal));
        gui.commit_with_snaps(
            Draft { tool: Tool::Line, start: s0.pos, current: s1.pos },
            Some(&s0),
            Some(&s1),
        );
        assert!(
            gui.sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Horizontal { l: 0 })),
            "expected Horizontal auto-constraint on line 0"
        );

        // 2. Vertical new line starting from midpoint of line 0.
        let sm =
            gui.resolve_snap(Vec2::new(10.1, 0.1), SnapToolMode::Point { own_points: &[] }, &cfg);
        assert_eq!(sm.primary, Some(SnapKind::Midpoint));
        let sv = gui.resolve_snap(
            Vec2::new(10.2, 15.0),
            SnapToolMode::Line { prev: sm.pos, own_points: &[sm.pos] },
            &cfg,
        );
        assert_eq!(sv.primary, Some(SnapKind::Vertical));
        gui.commit_with_snaps(
            Draft { tool: Tool::Line, start: sm.pos, current: sv.pos },
            Some(&sm),
            Some(&sv),
        );
        assert!(
            gui.sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Midpoint { l: 0, .. })),
            "expected Midpoint auto-constraint on line 0"
        );
        assert!(
            gui.sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Vertical { l: 1 })),
            "expected Vertical auto-constraint on line 1"
        );

        // 3. PointOnCircle auto-constraint when snapping onto a circle rim.
        let circ = gui.sketch.add_circle(Vec2::new(40.0, 0.0), 10.0, None, None).unwrap();
        let sc_start =
            gui.resolve_snap(Vec2::new(50.0, 0.2), SnapToolMode::Point { own_points: &[] }, &cfg);
        let sc_end = gui.resolve_snap(
            Vec2::new(65.0, 12.0),
            SnapToolMode::Line { prev: sc_start.pos, own_points: &[sc_start.pos] },
            &cfg,
        );
        gui.commit_with_snaps(
            Draft { tool: Tool::Line, start: sc_start.pos, current: sc_end.pos },
            Some(&sc_start),
            Some(&sc_end),
        );
        assert!(
            gui.sketch.constraints.iter().any(
                |c| matches!(c.kind, ConstraintKind::PointOnCircle { c: ci, .. } if ci == circ)
            ),
            "expected PointOnCircle auto-constraint"
        );

        // 4. Hover-wake tracking downwards -> VerticalPoints alignment auto-constraint.
        let anchor_pt = gui.sketch.add_point(Vec2::new(-25.0, 30.0), None).unwrap();
        let _ = gui.snap_engine.update_tracking(&gui.sketch, Vec2::new(-25.0, 30.0), true, &cfg);
        let guides =
            gui.snap_engine.update_tracking(&gui.sketch, Vec2::new(-24.8, 5.0), true, &cfg);
        assert!(
            guides
                .iter()
                .any(|g| g.kind == GuideKind::Tracking
                    && g.from.dist(Vec2::new(-25.0, 30.0)) < 1.0e-6),
            "expected downward tracking guide from anchor point"
        );
        let s_down =
            gui.resolve_snap(Vec2::new(-24.8, 5.0), SnapToolMode::Point { own_points: &[] }, &cfg);
        assert!((s_down.pos.x - (-25.0)).abs() < 1.0e-6);
        let s_down_end = gui.resolve_snap(
            Vec2::new(-10.0, -5.0),
            SnapToolMode::Line { prev: s_down.pos, own_points: &[s_down.pos] },
            &cfg,
        );
        gui.commit_with_snaps(
            Draft { tool: Tool::Line, start: s_down.pos, current: s_down_end.pos },
            Some(&s_down),
            Some(&s_down_end),
        );
        assert!(
            gui.sketch.constraints.iter().any(|c| matches!(
                c.kind,
                ConstraintKind::VerticalPoints { a, b } if a == anchor_pt || b == anchor_pt
            )),
            "expected VerticalPoints auto-constraint from downward tracking"
        );
    }

    #[test]
    fn drag_snap_snaps_position_and_commits_coincident_on_release() {
        let mut gui = SketchGui::default();
        let target = gui.sketch.add_point(Vec2::new(20.0, 10.0), None).unwrap();
        gui.sketch.points[target].fixed = true;
        let moving = gui.sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        gui.selected_point = Some(moving);
        gui.drag = Some(SketchDrag {
            start: Vec2::new(0.0, 0.0),
            start_screen: Pos2::ZERO,
            moved: true,
            kind: SketchDragKind::MovePoints(vec![(moving, Vec2::new(0.0, 0.0))]),
        });
        let cfg = SnapConfig { mm_per_px: 0.25, ..SnapConfig::default() };
        gui.drag_to_with_snap(Vec2::new(19.6, 10.3), &cfg);
        assert!(gui.active_snap.is_some());
        assert!(gui.sketch.point(moving).unwrap().dist(Vec2::new(20.0, 10.0)) < 1.0e-4);

        gui.finish_drag();
        assert!(gui.sketch.constraints.iter().any(|c| matches!(
            c.kind,
            ConstraintKind::Coincident { a, b }
                if (a == moving && b == target) || (a == target && b == moving)
        )));
    }

    #[test]
    fn new_constraints_midpoint_symmetric_angle_point_on_circle_and_driven_dims() {
        let mut gui = SketchGui::default();
        let camera = Camera::default();
        let viewport = Rect::from_min_size(Pos2::ZERO, EVec2::new(800.0, 600.0));

        // 1. Midpoint (index 12)
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let (la, lb) = gui.line_endpoints(line).unwrap();
        gui.sketch.points[la].fixed = true;
        gui.sketch.points[lb].fixed = true;
        let mp = gui.sketch.add_point(Vec2::new(4.0, 6.0), None).unwrap();
        gui.selected_points.insert(mp);
        gui.selected_curves.insert(line);
        gui.apply_constraint(12); // Midpoint
        assert!(gui.active_constraint.is_none());
        assert!(gui.sketch.point(mp).unwrap().dist(Vec2::new(10.0, 0.0)) < 1.0e-4);

        // 2. Symmetric (index 13): 2 points + vertical mirror line at x = 0.
        let mirror = gui
            .sketch
            .add_line(Vec2::new(0.0, -20.0), Vec2::new(0.0, 20.0), None, None, None)
            .unwrap();
        let (ma, mb) = gui.line_endpoints(mirror).unwrap();
        gui.sketch.points[ma].fixed = true;
        gui.sketch.points[mb].fixed = true;
        let sp1 = gui.sketch.add_point(Vec2::new(-10.0, 8.0), None).unwrap();
        gui.sketch.points[sp1].fixed = true;
        let sp2 = gui.sketch.add_point(Vec2::new(6.0, 12.0), None).unwrap();
        gui.clear_selection();
        gui.apply_constraint(13); // interactive Symmetry
        assert_eq!(gui.active_constraint, Some(13));
        gui.handle_interactive_constraint_pick(SketchHit::Point(sp1));
        gui.handle_interactive_constraint_pick(SketchHit::Point(sp2));
        gui.handle_interactive_constraint_pick(SketchHit::Curve(mirror));
        assert!(gui.active_constraint.is_none());
        assert!(
            gui.sketch.point(sp2).unwrap().dist(Vec2::new(10.0, 8.0)) < 1.0e-4,
            "symmetric point solved to {:?}",
            gui.sketch.point(sp2)
        );

        // 3. Angle (index 14): 2 lines sharing origin -> set to 45.0°.
        let o = 0; // origin (fixed at 0,0)
        let ax = gui.sketch.add_point(Vec2::new(15.0, 0.0), None).unwrap();
        gui.sketch.points[ax].fixed = true;
        let ay = gui.sketch.add_point(Vec2::new(10.0, 12.0), None).unwrap();
        let l_base = gui.sketch.add_line_pts(o, ax, None).unwrap();
        let l_arm = gui.sketch.add_line_pts(o, ay, None).unwrap();
        gui.clear_selection();
        gui.selected_curves.insert(l_base);
        gui.selected_curves.insert(l_arm);
        gui.apply_constraint(14); // Angle
        let (ang_idx, _, needs_focus) =
            gui.editing_dimension.clone().expect("angle opens inline editor");
        assert!(needs_focus);
        assert!(gui.set_dimension_value(ang_idx, 45.0));
        let p_ay = gui.sketch.point(ay).unwrap();
        let solved_deg = p_ay.y.atan2(p_ay.x).to_degrees();
        assert!((solved_deg - 45.0).abs() < 1.0e-2, "expected 45 deg, got {solved_deg}");

        // 4. PointOnCircle via Coincident (index 2).
        let circ = gui.sketch.add_circle(Vec2::new(-30.0, 0.0), 10.0, None, None).unwrap();
        if let CurveKind::Circle { c, .. } = gui.sketch.curves[circ].kind {
            gui.sketch.points[c].fixed = true;
        }
        let cp = gui.sketch.add_point(Vec2::new(-15.0, 0.0), None).unwrap();
        gui.clear_selection();
        gui.selected_points.insert(cp);
        gui.selected_curves.insert(circ);
        gui.apply_constraint(2); // Coincident -> PointOnCircle
        assert!(matches!(
            gui.sketch.constraints.last().map(|c| &c.kind),
            Some(ConstraintKind::PointOnCircle { p, c }) if *p == cp && *c == circ
        ));
        let circle_r = match gui.sketch.curves[circ].kind {
            CurveKind::Circle { r, .. } => r,
            _ => unreachable!(),
        };
        let dist_from_center = gui.sketch.point(cp).unwrap().dist(Vec2::new(-30.0, 0.0));
        assert!(
            (dist_from_center - circle_r).abs() < 1.0e-3,
            "point dist {dist_from_center} != circle radius {circle_r}"
        );

        // 5. Driven dimension renders in parentheses and refuses edits.
        let driven_idx = gui
            .sketch
            .add_constraint(ConstraintKind::Length { l: line, value: 20.0 }, None)
            .unwrap();
        gui.sketch.constraints[driven_idx].driven = true;
        assert!(!gui.set_dimension_value(driven_idx, 30.0));

        // Verify badges and dimension pills project cleanly.
        let badges = gui.compute_constraint_badges(viewport, viewport, &camera, [0.0; 2]);
        assert!(badges.iter().any(|b| b.kind == BadgeKind::Midpoint));
        assert!(badges.iter().any(|b| b.kind == BadgeKind::Symmetric));
        assert!(badges.iter().any(|b| b.kind == BadgeKind::PointOnCircle));

        let dims = gui.compute_dimension_layouts(viewport, viewport, &camera, [0.0; 2]);
        let angle_dim = dims.iter().find(|d| d.kind == DimensionKind::Angle).expect("angle dim");
        assert_eq!(angle_dim.label, "45.0°");
        assert!(angle_dim.arc_points.len() >= 2);
        let driven_dim = dims.iter().find(|d| d.index == driven_idx).expect("driven dim");
        assert_eq!(driven_dim.label, "(20.00)");
        assert!(driven_dim.driven);
    }

    #[test]
    fn midpoint_line_tool_creates_symmetric_line_and_preview() {
        let mut gui =
            SketchGui { tool: Tool::Line, line_mode: LineMode::Midpoint, ..SketchGui::default() };
        let draft =
            Draft { tool: Tool::Line, start: Vec2::new(5.0, 5.0), current: Vec2::new(15.0, 8.0) };
        let preview = draft_paths(
            &draft,
            gui.line_mode,
            gui.rect_mode,
            gui.rect_corner_radius,
            gui.circle_mode,
            gui.polygon_mode,
            gui.polygon_sides,
        );
        assert_eq!(preview.len(), 1);
        assert!((preview[0][0] - Vec2::new(-5.0, 2.0)).length() < 1.0e-6);
        assert!((preview[0][1] - Vec2::new(15.0, 8.0)).length() < 1.0e-6);

        gui.commit(draft);
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 1);
        assert!(
            gui.sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Midpoint { .. }))
        );
    }

    #[test]
    fn fit_and_control_splines_commit_and_preview_from_multi_draft() {
        // FitSpline (open & closed)
        let mut gui = SketchGui {
            tool: Tool::Polyline,
            polyline_mode: PolylineMode::FitSpline,
            ..SketchGui::default()
        };
        let draft = MultiClickDraft {
            points: vec![Vec2::new(0.0, 0.0), Vec2::new(10.0, 8.0), Vec2::new(20.0, 0.0)],
            snaps: vec![None; 3],
            current: Vec2::new(25.0, 5.0),
        };
        let preview = multi_draft_paths(
            gui.tool,
            gui.polyline_mode,
            gui.rect_mode,
            gui.circle_mode,
            gui.arc_mode,
            gui.slot_mode,
            &draft,
        );
        assert_eq!(preview.len(), 1);
        assert!(preview[0].len() > 10, "expected smooth fit spline preview");

        gui.multi_draft = Some(draft);
        gui.finish_polyline(true);
        assert!(gui.dirty);
        assert!(matches!(
            gui.sketch.curves.last().map(|c| &c.kind),
            Some(CurveKind::Spline { control: false, periodic: true, .. })
        ));

        // ControlSpline
        gui.polyline_mode = PolylineMode::ControlSpline;
        gui.dirty = false;
        let ctrl_draft = MultiClickDraft {
            points: vec![
                Vec2::new(0.0, 20.0),
                Vec2::new(5.0, 30.0),
                Vec2::new(15.0, 30.0),
                Vec2::new(20.0, 20.0),
            ],
            snaps: vec![None; 4],
            current: Vec2::new(25.0, 25.0),
        };
        let c_preview = multi_draft_paths(
            gui.tool,
            gui.polyline_mode,
            gui.rect_mode,
            gui.circle_mode,
            gui.arc_mode,
            gui.slot_mode,
            &ctrl_draft,
        );
        assert_eq!(c_preview.len(), 1);
        assert!(c_preview[0].len() > 10, "expected smooth control spline preview");

        gui.multi_draft = Some(ctrl_draft);
        gui.finish_polyline(false);
        assert!(gui.dirty);
        assert!(matches!(
            gui.sketch.curves.last().map(|c| &c.kind),
            Some(CurveKind::Spline { control: true, degree: 3, .. })
        ));
    }

    #[test]
    fn rounded_rectangle_tool_commits_8_curves_and_previews() {
        let mut gui = SketchGui {
            tool: Tool::Rectangle,
            rect_mode: RectMode::Rounded,
            rect_corner_radius: 3.0,
            ..SketchGui::default()
        };
        let draft = Draft {
            tool: Tool::Rectangle,
            start: Vec2::new(0.0, 0.0),
            current: Vec2::new(30.0, 20.0),
        };
        let preview = draft_paths(
            &draft,
            gui.line_mode,
            gui.rect_mode,
            gui.rect_corner_radius,
            gui.circle_mode,
            gui.polygon_mode,
            gui.polygon_sides,
        );
        assert_eq!(preview.len(), 1);
        assert!(preview[0].len() >= 36);

        gui.commit(draft);
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 8);
    }

    #[test]
    fn slot_tool_creates_straight_overall_and_arc_slots() {
        let mut gui = SketchGui { tool: Tool::Slot, ..SketchGui::default() };
        gui.add_straight_slot_from_pts(
            Vec2::new(0.0, 0.0),
            Vec2::new(20.0, 0.0),
            Vec2::new(10.0, 4.0),
            false,
        );
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 4);

        gui.dirty = false;
        gui.add_straight_slot_from_pts(
            Vec2::new(0.0, 20.0),
            Vec2::new(20.0, 20.0),
            Vec2::new(10.0, 23.0),
            true,
        );
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 8);

        gui.dirty = false;
        gui.add_arc_slot_from_pts(
            Vec2::new(50.0, 0.0),
            Vec2::new(70.0, 0.0),
            Vec2::new(50.0, 20.0),
            Vec2::new(73.0, 0.0),
        );
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 12);

        // Verify slot previews produce non-empty outlines.
        let straight_preview = multi_draft_paths(
            Tool::Slot,
            gui.polyline_mode,
            gui.rect_mode,
            gui.circle_mode,
            gui.arc_mode,
            SlotMode::CenterToCenter,
            &MultiClickDraft {
                points: vec![Vec2::ZERO, Vec2::new(20.0, 0.0)],
                snaps: vec![None; 2],
                current: Vec2::new(10.0, 4.0),
            },
        );
        assert_eq!(straight_preview.len(), 1);
        assert!(straight_preview[0].len() > 20);

        let arc_preview = multi_draft_paths(
            Tool::Slot,
            gui.polyline_mode,
            gui.rect_mode,
            gui.circle_mode,
            gui.arc_mode,
            SlotMode::ArcSlot,
            &MultiClickDraft {
                points: vec![Vec2::ZERO, Vec2::new(20.0, 0.0), Vec2::new(0.0, 20.0)],
                snaps: vec![None; 3],
                current: Vec2::new(23.0, 0.0),
            },
        );
        assert_eq!(arc_preview.len(), 1);
        assert!(arc_preview[0].len() > 40);
    }

    #[test]
    fn polygon_tool_supports_circumscribed_and_edge_modes() {
        let mut gui = SketchGui {
            tool: Tool::Polygon,
            polygon_mode: PolygonMode::Circumscribed,
            polygon_sides: 6,
            ..SketchGui::default()
        };
        gui.commit(Draft { tool: Tool::Polygon, start: Vec2::ZERO, current: Vec2::new(10.0, 0.0) });
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 6);

        gui.polygon_mode = PolygonMode::Edge;
        gui.polygon_sides = 4;
        gui.dirty = false;
        gui.commit(Draft {
            tool: Tool::Polygon,
            start: Vec2::new(30.0, 0.0),
            current: Vec2::new(40.0, 0.0),
        });
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 10);
    }

    #[test]
    fn point_and_divide_curve_tools_add_expected_points() {
        let mut gui = SketchGui { tool: Tool::Point, ..SketchGui::default() };
        let initial_pts = gui.sketch.points.len();
        gui.add_standalone_point(Vec2::new(7.0, 9.0), None);
        assert!(gui.dirty);
        assert_eq!(gui.sketch.points.len(), initial_pts + 1);

        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(12.0, 0.0), None, None, None)
            .unwrap();
        gui.point_mode = PointMode::DivideCurve;
        gui.divide_segments = 4;
        let preview = divide_preview_points(&gui.sketch, line, gui.divide_segments);
        assert_eq!(preview.len(), 3);

        let pts_before = gui.sketch.points.len();
        gui.dirty = false;
        gui.apply_divide_curve(line);
        assert!(gui.dirty);
        assert_eq!(gui.sketch.points.len(), pts_before + 3);
    }

    #[test]
    fn chamfer_modes_bevel_corners_correctly() {
        let mut gui = SketchGui {
            tool: Tool::Fillet,
            fillet_mode: FilletMode::ChamferEqual,
            chamfer_dist1: 3.0,
            ..SketchGui::default()
        };
        let p0 = gui.sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = gui.sketch.add_point(Vec2::new(20.0, 0.0), None).unwrap();
        let p2 = gui.sketch.add_point(Vec2::new(20.0, 20.0), None).unwrap();
        let l0 = gui.sketch.add_line_pts(p0, p1, None).unwrap();
        let l1 = gui.sketch.add_line_pts(p1, p2, None).unwrap();
        gui.selected_curves = HashSet::from([l0, l1]);
        gui.apply_fillet_or_chamfer();
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 3);

        // ChamferTwoDist on a second corner
        let q0 = gui.sketch.add_point(Vec2::new(40.0, 0.0), None).unwrap();
        let q1 = gui.sketch.add_point(Vec2::new(60.0, 0.0), None).unwrap();
        let q2 = gui.sketch.add_point(Vec2::new(60.0, 20.0), None).unwrap();
        let m0 = gui.sketch.add_line_pts(q0, q1, None).unwrap();
        let m1 = gui.sketch.add_line_pts(q1, q2, None).unwrap();
        gui.fillet_mode = FilletMode::ChamferTwoDist;
        gui.chamfer_dist1 = 2.0;
        gui.chamfer_dist2 = 5.0;
        gui.dirty = false;
        gui.selected_curves = HashSet::from([m0, m1]);
        gui.apply_fillet_or_chamfer();
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 6);
    }

    #[test]
    fn extend_break_and_drag_trim_work_through_gui_actions() {
        let mut gui = SketchGui { tool: Tool::Trim, ..SketchGui::default() };
        let target = gui
            .sketch
            .add_line(Vec2::new(20.0, -10.0), Vec2::new(20.0, 10.0), None, None, None)
            .unwrap();
        let short = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0), None, None, None)
            .unwrap();

        // Extend short line to meet target at x = 20.
        let ext_prev = extend_preview_points(&gui.sketch, short, Vec2::new(9.0, 0.0));
        assert!(ext_prev.is_some());
        gui.apply_extend_at(short, Vec2::new(9.0, 0.0));
        assert!(gui.dirty);
        let (_, sb) = gui.line_endpoints(short).unwrap();
        assert!((gui.sketch.point(sb).unwrap().x - 20.0).abs() < 1.0e-4);

        // Break target line at its intersection / click point -> splits into 2 lines.
        let count_before = gui.sketch.curves.len();
        gui.dirty = false;
        gui.apply_break_at(target, Vec2::new(20.0, 5.0));
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), count_before + 1);

        // Drag-to-trim crosses a standalone line and removes it.
        let cross_line = gui
            .sketch
            .add_line(Vec2::new(0.0, 30.0), Vec2::new(20.0, 30.0), None, None, None)
            .unwrap();
        let before_drag = gui.sketch.curves.len();
        let _ = cross_line;
        gui.dirty = false;
        gui.apply_drag_trim(Vec2::new(10.0, 25.0), Vec2::new(10.0, 35.0));
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), before_drag - 1);
    }

    #[test]
    fn offset_tool_previews_and_commits_with_flip_and_symmetric() {
        let mut gui = SketchGui {
            tool: Tool::Offset,
            offset_distance: 4.0,
            offset_chain: false,
            offset_symmetric: false,
            ..SketchGui::default()
        };
        let line = gui
            .sketch
            .add_line(Vec2::new(0.0, 0.0), Vec2::new(20.0, 0.0), None, None, None)
            .unwrap();
        let side = gui.offset_side_point(line, Vec2::new(10.0, 5.0));
        let prev = offset_preview_points(&gui.sketch, &[line], side, gui.offset_options());
        assert_eq!(prev.len(), 1);
        assert!((prev[0][0].y - 4.0).abs() < 1.0e-4);

        gui.offset_symmetric = true;
        gui.apply_offset_at(line, Vec2::new(10.0, 5.0));
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 3);
    }

    #[test]
    fn mirror_rectangular_and_circular_pattern_tools_create_expected_copies() {
        // Mirror
        let mut gui = SketchGui { tool: Tool::Pattern, ..SketchGui::default() };
        let axis = gui
            .sketch
            .add_line(Vec2::new(0.0, -20.0), Vec2::new(0.0, 20.0), None, None, None)
            .unwrap();
        let seg = gui
            .sketch
            .add_line(Vec2::new(5.0, 0.0), Vec2::new(10.0, 5.0), None, None, None)
            .unwrap();
        gui.selected_curves.insert(seg);
        assert!(gui.apply_mirror(axis));
        assert!(gui.dirty);
        assert_eq!(gui.sketch.curves.len(), 3);
        assert!(
            gui.sketch
                .constraints
                .iter()
                .any(|c| matches!(c.kind, ConstraintKind::Symmetric { .. }))
        );

        // Rectangular pattern (2 x 2 = 3 new copies of 1 circle)
        let mut rect_gui = SketchGui {
            tool: Tool::Pattern,
            pattern_mode: PatternMode::Rectangular,
            pattern_count_x: 2,
            pattern_spacing_x: 15.0,
            pattern_count_y: 2,
            pattern_spacing_y: 15.0,
            ..SketchGui::default()
        };
        let c = rect_gui.sketch.add_circle(Vec2::new(0.0, 0.0), 3.0, None, None).unwrap();
        rect_gui.selected_curves.insert(c);
        assert!(rect_gui.apply_rectangular_pattern());
        assert!(rect_gui.dirty);
        assert_eq!(rect_gui.sketch.curves.len(), 4);

        // Circular pattern (4 instances around origin = 3 new copies)
        let mut circ_gui = SketchGui {
            tool: Tool::Pattern,
            pattern_mode: PatternMode::Circular,
            pattern_circular_count: 4,
            pattern_circular_angle: 360.0,
            ..SketchGui::default()
        };
        let c2 = circ_gui.sketch.add_circle(Vec2::new(10.0, 0.0), 2.0, None, None).unwrap();
        circ_gui.selected_curves.insert(c2);
        assert!(circ_gui.apply_circular_pattern(Vec2::ZERO));
        assert!(circ_gui.dirty);
        assert_eq!(circ_gui.sketch.curves.len(), 4);
    }

    #[test]
    fn fillet_is_editable_after_creation_via_radius_constraint() {
        let mut gui = SketchGui { fillet_radius: 5.0, ..SketchGui::default() };
        let p0 = gui.sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = gui.sketch.add_point(Vec2::new(40.0, 0.0), None).unwrap();
        let p2 = gui.sketch.add_point(Vec2::new(40.0, 40.0), None).unwrap();
        gui.sketch.points[p0].fixed = true;
        gui.sketch.points[p2].fixed = true;
        let l0 = gui.sketch.add_line_pts(p0, p1, None).unwrap();
        let l1 = gui.sketch.add_line_pts(p1, p2, None).unwrap();
        let _ = gui.sketch.add_constraint(ConstraintKind::Horizontal { l: l0 }, None);
        let _ = gui.sketch.add_constraint(ConstraintKind::Vertical { l: l1 }, None);

        gui.selected_curves.insert(l0);
        gui.selected_curves.insert(l1);
        gui.apply_fillet();

        let arc_idx = gui
            .sketch
            .curves
            .iter()
            .position(|c| matches!(c.kind, CurveKind::Arc { .. }))
            .expect("fillet arc created");
        let rad_ci = gui
            .sketch
            .constraints
            .iter()
            .position(|c| matches!(c.kind, ConstraintKind::Radius { c: ci, .. } if ci == arc_idx))
            .expect("fillet adds editable Radius constraint");
        assert!(
            gui.sketch
                .constraints
                .iter()
                .filter(|c| matches!(c.kind, ConstraintKind::Tangent { .. }))
                .count()
                >= 2,
            "fillet adds Tangent constraints to both lines"
        );

        // Edit the fillet radius post-creation from 5.0 -> 10.0.
        assert!(gui.set_dimension_value(rad_ci, 10.0));
        let new_r = gui.curve_radius(arc_idx).expect("arc radius after edit");
        assert!((new_r - 10.0).abs() < 1.0e-3, "expected R=10.0, got {new_r}");
    }

    #[test]
    fn g2_fillet_creates_and_updates_radius_and_smoothness_after_creation() {
        let mut gui = SketchGui {
            tool: Tool::Fillet,
            fillet_mode: FilletMode::FilletG2,
            fillet_radius: 6.0,
            fillet_g2_smoothness: 0.60,
            ..SketchGui::default()
        };
        let p0 = gui.sketch.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = gui.sketch.add_point(Vec2::new(40.0, 0.0), None).unwrap();
        let p2 = gui.sketch.add_point(Vec2::new(40.0, 40.0), None).unwrap();
        let l0 = gui.sketch.add_line_pts(p0, p1, None).unwrap();
        let l1 = gui.sketch.add_line_pts(p1, p2, None).unwrap();

        gui.selected_curves.insert(l0);
        gui.selected_curves.insert(l1);
        gui.apply_fillet_or_chamfer();

        let sp_idx = gui
            .sketch
            .curves
            .iter()
            .position(|c| matches!(c.kind, CurveKind::Spline { degree: 5, .. }))
            .expect("G2 fillet spline created");
        let info = detect_g2_fillet(&gui.sketch, sp_idx).expect("G2 fillet detected");
        assert!((info.radius - 6.0).abs() < 1.0e-4);

        update_g2_fillet(&mut gui.sketch, sp_idx, 10.0, 0.80).expect("update G2 fillet");
        let info2 = detect_g2_fillet(&gui.sketch, sp_idx).expect("G2 fillet detected after edit");
        assert!((info2.radius - 10.0).abs() < 1.0e-4);
        assert!((info2.smoothness - 0.80).abs() < 1.0e-4);
    }
}
