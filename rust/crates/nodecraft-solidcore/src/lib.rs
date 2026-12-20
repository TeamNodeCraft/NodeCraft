//! The `scx` kernel seam, shared [`Brep`] wrapper, and error mapping.
//!
//! STEP and CAD IO is not here: `nodecraft-step` owns the CADIR/STEP adapter.

pub mod brep;
pub mod error;
pub mod kernel;
pub mod session;
pub mod solid_body;

pub use brep::{BlendFaceKind, Brep, default_document, is_manifold_solid, with_cx, with_cx_stop};
pub use session::{
    CheckLevel, CheckReport, OpKind, ScxSession, SessionError, Validation, cancel, map_scx_error,
    validating, validation,
};
pub use solid_body::{Bounds, ProofState, SolidBody};

pub use scx_algo;
pub use scx_blend;
pub use scx_bodyq;
pub use scx_boolean;
pub use scx_brep;
pub use scx_cadir;
pub use scx_check;
pub use scx_curve;
pub use scx_import_sc;
pub use scx_local;
pub use scx_make;
pub use scx_mass;
pub use scx_num;
pub use scx_nurbs;
pub use scx_nurbs_surface;
pub use scx_offset;
pub use scx_paths;
pub use scx_planar;
pub use scx_record;
pub use scx_repair;
pub use scx_step;
pub use scx_stitch;
pub use scx_surface;
pub use scx_taper;
pub use scx_tess;
pub use scx_tess_model;
