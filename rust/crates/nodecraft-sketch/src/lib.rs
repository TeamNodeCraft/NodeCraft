//! Pure `scx`-backed 2D sketch document, constraint solver, profile detector,
//! and sketch editing operations (`fillet_corner`, `trim_curve`).
//!
//! Built directly on `scx-num`, `scx-planar`, `scx-profile`, and `scx-sketch`
//! with zero `solidcore-record` or `solidcraft-geom` dependencies, while
//! keeping full JSON compatibility with existing `.nodecraft` sketch nodes.

mod model;
mod nurbs;
mod ops;
mod ops_modify;
mod ops_shapes;
mod profiles;
pub mod snap;
mod solver;

pub use model::{
    Constraint, ConstraintKind, Curve, CurveKind, MAX_COORD, MAX_SPLINE_POINTS, SPoint, Sketch,
    SketchError, SketchView, Vec2,
};
pub use nurbs::{Nurbs, catmull_rom_to_nurbs};
pub use ops::{
    ChamferSpec, DEFAULT_G2_SMOOTHNESS, G2FilletInfo, OffsetOptions, add_arc_slot,
    add_midpoint_line, add_polygon_circumscribed, add_polygon_edge, add_rounded_rectangle,
    add_straight_slot, apply_json_ops, break_curve, chamfer_corner, circular_pattern,
    detect_g2_fillet, divide_curve, extend_curve, extend_preview_points, fillet_corner,
    g2_fillet_corner, mirror_entities, offset_curves, offset_preview_points, rectangular_pattern,
    trim_curve, trim_preview_points, update_g2_fillet,
};
pub use profiles::{Profile, find_profiles, loop_polyline, profiles_from_loops, sample_curve};
pub use scx_profile::{Loop2, MAX_BEZIER_DEGREE, Region2, Seg2, SketchPlane};
pub use snap::{
    AutoConstraint, GuideKind, SnapConfig, SnapEngine, SnapGuide, SnapHighlight, SnapKind,
    SnapResult, SnapToolMode, TrackRef, TrackingMemory, adaptive_grid_step,
};
pub use solver::{SolveReport, SolveStatus, solve};
