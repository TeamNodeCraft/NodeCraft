//! The JSON worker protocol shared by the Python and Rust evaluation workers.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn default_run_exporters() -> bool {
    true
}

/// One self-contained CAD source stored inside a `.nodecraft` document.
///
/// The bytes are compressed with flate2 and base64-encoded so the document
/// stays valid JSON. `content_hash` is the sha256 hex digest of the original
/// (uncompressed) bytes; one record exists per distinct hash and importers
/// reference it by hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct IngestRecord {
    /// Version of this record's payload encoding.
    pub schema_version: u32,
    /// Original file name, for diagnostics and a useful fallback label.
    pub file_name: String,
    /// Original (uncompressed) byte length.
    pub byte_length: u64,
    /// sha256 hex digest of the original bytes.
    pub content_hash: String,
    /// Payload codec; currently `flate2+base64`.
    pub compression: String,
    /// When this copy was embedded, as a UTC ISO-8601 instant. Older documents
    /// and records have no timestamp; they stay valid and simply omit it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedded_at: Option<String>,
    /// Compressed bytes, base64-encoded.
    pub data: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    pub request_id: u64,
    #[serde(default)]
    pub tab_id: Option<String>,
    #[serde(default)]
    pub graph_revision: Option<String>,
    #[serde(default)]
    pub targets: Vec<String>,
    #[serde(default)]
    pub mesh_targets: Option<Vec<String>>,
    #[serde(default)]
    pub nodes: Vec<Node>,
    #[serde(default)]
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub binary_mesh: bool,
    #[serde(default)]
    pub project_directory: Option<String>,
    #[serde(default)]
    pub progress: bool,
    /// Run exporter side effects (write STEP files). Normal UI evaluation
    /// leaves this false so editing export metadata cannot write files.
    #[serde(default = "default_run_exporters")]
    pub run_exporters: bool,
    /// Display max-sag override for LOD. `None` uses the viewport default.
    #[serde(default)]
    pub mesh_tolerance: Option<f64>,
    /// Coarse provisional display plan detail (1–8). `None` uses the full
    /// display plan.
    #[serde(default)]
    pub preview_detail: Option<u8>,
    /// Developer rebuild: ignore every cache entry, so each node is evaluated
    /// again even when a fresh cache would be populated within the same pass.
    #[serde(default)]
    pub bypass_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Node {
    pub id: String,
    #[serde(rename = "type")]
    pub node_type: String,
    #[serde(default)]
    pub values: serde_json::Value,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expressions: BTreeMap<String, String>,
    #[serde(default)]
    pub suppressed: bool,
    #[serde(default)]
    pub cache: Option<CacheState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheState {
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub state: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Connection {
    pub from: String,
    pub to: String,
    #[serde(rename = "in")]
    pub input: String,
    #[serde(default)]
    pub out: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Mesh {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vertices: Vec<[f32; 3]>,
    #[serde(default)]
    pub faces: Vec<[u32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normals: Vec<[f32; 3]>,
    /// True when `normals` are the surface's evaluated normals, already split
    /// per B-rep face by `solidcore-tess` (including one copy per incident
    /// triangle at a pole). Consumers must not rebuild them with a crease rule.
    /// Meshes built without an upstream evaluation leave this false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub exact_normals: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertices_data: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normals_data: Option<String>,
    #[serde(default)]
    pub face_groups: Vec<String>,
    /// Optional per-face sRGB colour (parallel to `face_groups`). Empty means
    /// the renderer's default body colour.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub face_colors: Vec<[f32; 3]>,
    #[serde(default)]
    pub brep_edges: Vec<BrepEdge>,
    #[serde(default)]
    pub lightweight: bool,
    /// Optional additive/removal tool preview drawn over the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_preview: Option<Box<Mesh>>,
    /// `join`/`new` draw the preview additively; `remove`/`intersect` cut it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_preview_operation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrepEdge {
    pub id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub segments: Vec<[u32; 2]>,
    /// Display class from the tessellator's per-edge flags: bit 0 is a seam
    /// between two pieces of one smooth surface, bit 1 a smooth/tangent join.
    /// Zero is an ordinary edge. The GPU and CPU edge paths read the same value.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub class: u32,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MeshPayload {
    pub key: Option<String>,
    pub mesh: Mesh,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Response {
    pub request_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tab_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_revision: Option<String>,
    #[serde(default)]
    pub empty_targets: Vec<String>,
    #[serde(default)]
    pub node_errors: BTreeMap<String, String>,
    /// Non-fatal warnings per node, kept alongside errors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_warnings: BTreeMap<String, Vec<String>>,
    /// Structured analysis/report outputs per node (`Measure`, `Clearance`,
    /// `DfmCnc`, `SheetMetal`, `Bom`, `Drawing`, `SelectFaces`, `SelectEdges`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub node_reports: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    #[serde(default)]
    pub evaluation_order: Vec<String>,
    #[serde(default)]
    pub timings: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub brep_timings: BTreeMap<String, f64>,
    #[serde(default)]
    pub evaluation_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_stats: Option<CacheStats>,
    pub engine: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheStats {
    #[serde(default)]
    pub hits: u32,
    #[serde(default)]
    pub misses: u32,
    /// Exact B-rep cache hits during this evaluation.
    #[serde(default)]
    pub brep_hits: u32,
    /// Exact Part cache hits during this evaluation.
    #[serde(default)]
    pub part_hits: u32,
    /// Display-mesh cache hits during this evaluation.
    #[serde(default)]
    pub display_mesh_hits: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    #[serde(rename = "type")]
    pub kind: String,
    pub phase: String,
    pub request_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    #[serde(default)]
    pub cached: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The comparison request field was removed. Old request JSON that still
    /// carries `comparisonTargets` must keep deserialising: the struct has no
    /// `deny_unknown_fields`, so the stale field is ignored.
    #[test]
    fn a_request_with_a_stale_comparison_targets_field_deserialises() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 7,
            "targets": ["box", "fillet"],
            "comparisonTargets": ["box", "fillet"],
        }))
        .expect("old request with comparisonTargets");
        assert_eq!(request.request_id, 7);
        assert_eq!(request.targets, ["box", "fillet"]);
    }
}
