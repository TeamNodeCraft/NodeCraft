//! Pure `scx`-backed 2D sketch document, constraint solver, profile detector,
//! and sketch editing operations (`fillet_corner`, `trim_curve`).
//!
//! Built directly on `scx-num`, `scx-planar`, `scx-profile`, and `scx-sketch`
//! with zero `solidcore-record` or `solidcraft-geom` dependencies, while
//! keeping full JSON compatibility with existing `.nodecraft` sketch nodes.

mod model;
mod ops;
mod profiles;
mod solver;

pub use model::{
    Constraint, ConstraintKind, Curve, CurveKind, MAX_COORD, MAX_SPLINE_POINTS, SPoint, Sketch,
    SketchError, SketchView, Vec2,
};
pub use ops::{apply_json_ops, fillet_corner, trim_curve};
pub use profiles::{Profile, find_profiles, loop_polyline, profiles_from_loops, sample_curve};
pub use scx_profile::{Loop2, MAX_BEZIER_DEGREE, Region2, Seg2, SketchPlane};
pub use solver::{SolveReport, SolveStatus, solve};
