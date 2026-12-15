//! Shared B-rep copy, placement and snapshot helpers.
//!
//! `scx_brep::Brep` is immutable and `Arc`-backed, so copies and snapshots are O(1).

use nodecraft_solidcore::Brep;

pub(crate) fn copy_brep(brep: &Brep) -> Result<Brep, String> {
    Ok(brep.clone())
}

pub(crate) fn snapshot_brep(brep: &Brep) -> Result<Brep, String> {
    Ok(brep.clone())
}
