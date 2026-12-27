//! Domain-scoped node presentation metadata tables, mirroring the dock categories.

use crate::metadata::NodeMetadata;

pub(crate) mod analyse;
pub(crate) mod assemble;
pub(crate) mod boolean_pattern;
pub(crate) mod create;
pub(crate) mod fabrication;
pub(crate) mod io;
pub(crate) mod logic;
pub(crate) mod modify;
pub(crate) mod motion;
pub(crate) mod optics;
pub(crate) mod surfacing;

const GROUPS: &[&[NodeMetadata]] = &[
    create::NODES,
    modify::NODES,
    boolean_pattern::NODES,
    assemble::NODES,
    analyse::NODES,
    logic::NODES,
    io::NODES,
    fabrication::NODES,
    surfacing::NODES,
    motion::NODES,
    optics::NODES,
];

const fn total_len() -> usize {
    let mut len = 0;
    let mut i = 0;
    while i < GROUPS.len() {
        len += GROUPS[i].len();
        i += 1;
    }
    len
}

const TOTAL_NODES: usize = total_len();

const fn concat_all() -> [NodeMetadata; TOTAL_NODES] {
    let mut out = [create::NODES[0]; TOTAL_NODES];
    let mut dst = 0;
    let mut g = 0;
    while g < GROUPS.len() {
        let group = GROUPS[g];
        let mut i = 0;
        while i < group.len() {
            out[dst] = group[i];
            dst += 1;
            i += 1;
        }
        g += 1;
    }
    out
}

const ALL_STORAGE: [NodeMetadata; TOTAL_NODES] = concat_all();

/// Every node-type metadata row, combined at compile time in domain order.
pub(crate) const ALL: &[NodeMetadata] = &ALL_STORAGE;
