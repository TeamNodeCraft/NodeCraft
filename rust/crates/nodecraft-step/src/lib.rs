//! NodeCraft's CAD import adapter.
//!
//! There is one route in and one route out:
//!
//! * [`cadir::read_cad`] reads a CAD file. STEP text goes through `scx-p21` and `scx-step`.
//!   Any other format cadmpeg recognises (FreeCAD `.FCStd`, Rhino `.3dm`, USD) goes through
//!   [`cadmpeg_import`]: cadmpeg decodes it to its neutral model, which is converted field by
//!   field into `scx_cadir::Model` and read by `scx_cadir::read`. Both give a [`CadImport`].
//! * [`cadir_export`] maps B-rep records (or a display mesh for the faceted format) to STEP
//!   with `scx-step::write`.
//!
//! cadmpeg is named only in [`cadmpeg_import`]. No module in this crate writes or parses
//! STEP Part 21 text by hand.

pub mod cadir;
pub mod cadir_export;
mod cadmpeg_import;

pub use cadir::{
    CAD_EXTS, CadBody, CadFailure, CadImport, CadSolidTypeReport, CadTypeReport, MAX_INPUT_BYTES,
    application_protocol, is_cad_path, read_cad, read_schema,
};
pub use cadir_export::{
    ExportBody, StepExportOptions, bodies_from_breps, record_bounds, record_of_brep, record_volume,
    write_brep_exact, write_breps_exact, write_breps_exact_with_options, write_iges, write_step,
    write_step_faceted, write_step_with_options,
};
