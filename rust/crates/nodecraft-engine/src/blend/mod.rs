//! NodeCraft's Edge node (chamfer / fillet) directly over `scx-blend`.

pub mod edge;
pub mod error;
pub mod exact;
pub mod missing;
pub mod treatment;

pub use edge::{
    EdgeSelection, brep_center, edge_selections, reference_body, select_edge_by_midpoint,
    select_edge_references, select_edges_by_midpoints, select_edges_by_ordinals,
    select_edges_from_values, tangent_chain,
};
pub use error::BlendError;
pub use exact::{Blended, blend_brep_with_session, fillet_brep_exact, fillet_brep_exact_warned};
pub use treatment::{ChamferType, Continuity, CornerTurn, EdgeMode, EdgeTreatment};
