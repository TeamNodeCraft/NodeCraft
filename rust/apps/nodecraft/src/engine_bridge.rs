//! The UI-to-engine boundary. NodeCraft's session/engine remain the authority.

use std::collections::HashSet;
use std::time::Instant;

use nodecraft_engine::EngineCache;
use nodecraft_protocol::{CacheState, Connection, Node, Request};
use nodecraft_session::GraphDocument;

#[derive(Clone)]
pub struct Evaluation {
    pub target: String,
    pub node_errors: std::collections::BTreeMap<String, String>,
    pub node_warnings: std::collections::BTreeMap<String, Vec<String>>,
    pub node_reports:
        std::collections::BTreeMap<String, std::collections::BTreeMap<String, serde_json::Value>>,
    pub error: Option<String>,
    pub elapsed_ms: f64,
    /// B-rep evaluation time for the viewed target, excluding tessellation.
    pub kernel_ms: f64,
    pub cache_hits: u32,
    pub cache_misses: u32,
    pub brep_hits: u32,
    pub part_hits: u32,
    /// Exact Part/BRep handles from the exact pass; empty after a display pass.
    pub exact_parts: std::collections::BTreeMap<String, nodecraft_exact::ExactPart>,
    /// World-space 3D polylines for every evaluated sketch/curve node so
    /// selecting a spline/sketch in the NodeEditor displays it in the 3D viewer.
    pub node_curves: std::collections::BTreeMap<String, Vec<Vec<[f64; 3]>>>,
    /// The background proof queue's generation for this evaluation. A refusal report that
    /// carries this generation belongs to the result on screen.
    pub proof_generation: u64,
}

/// Split the evaluation total into kernel and display work.
///
/// The engine's per-node timing includes tessellation; its B-rep timing is the
/// exact pass alone. The viewed node's difference is the display pass, and the
/// rest of the total is the B-rep work for that target's upstream nodes.
fn timing_breakdown(elapsed_ms: f64, target_ms: f64, target_brep_ms: f64) -> (f64, f64) {
    let mesh_ms = (target_ms - target_brep_ms).max(0.0);
    ((elapsed_ms - mesh_ms).max(0.0), mesh_ms)
}

pub fn target_for(document: &GraphDocument, viewer_breakpoint: Option<&str>) -> Option<String> {
    // The viewer breakpoint is explicit: selection never changes it. Interface
    // outputs are the fallback when no breakpoint is pinned.
    if let Some(selected) = viewer_breakpoint {
        if document.nodes.iter().any(|node| node.id == selected) {
            return Some(selected.to_owned());
        }
    }
    if let Some(output) = document.interface.outputs.last() {
        if document.nodes.iter().any(|node| &node.id == output) {
            return Some(output.clone());
        }
    }
    document
        .nodes
        .iter()
        .rev()
        .find(|node| {
            node.node_type != "exporter"
                && nodecraft_node_contract::supports_viewer_breakpoint(&node.node_type)
                && !document.connections.iter().any(|link| link.from == node.id)
        })
        .or_else(|| document.nodes.last())
        .map(|node| node.id.clone())
}

pub fn evaluate(
    document: &GraphDocument,
    cache: EngineCache,
    selected: Option<&str>,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_with_linked(document, cache, selected, &std::collections::BTreeMap::new())
}

pub fn evaluate_with_linked(
    document: &GraphDocument,
    cache: EngineCache,
    selected: Option<&str>,
    linked_documents: &std::collections::BTreeMap<std::path::PathBuf, GraphDocument>,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_with_linked_progress(document, cache, selected, linked_documents, None)
}

pub fn evaluate_with_linked_progress(
    document: &GraphDocument,
    cache: EngineCache,
    selected: Option<&str>,
    linked_documents: &std::collections::BTreeMap<std::path::PathBuf, GraphDocument>,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_with_linked_progress_exporters(
        document,
        cache,
        selected,
        linked_documents,
        progress,
        false,
    )
}

pub fn evaluate_with_linked_progress_exporters(
    document: &GraphDocument,
    cache: EngineCache,
    selected: Option<&str>,
    linked_documents: &std::collections::BTreeMap<std::path::PathBuf, GraphDocument>,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
) -> (Option<Evaluation>, EngineCache) {
    let Some(target) = target_for(document, selected) else {
        return (None, cache);
    };
    let started = Instant::now();
    let expanded = match nodecraft_session::flatten_inline_graphs(document)
        .and_then(|grouped| nodecraft_session::expand_linked_parts_with(&grouped, linked_documents))
    {
        Ok(expanded) => expanded,
        Err(error) => {
            return (
                Some(Evaluation {
                    target,
                    node_errors: Default::default(),
                    node_warnings: Default::default(),
                    node_reports: Default::default(),
                    error: Some(error.to_string()),
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                    kernel_ms: 0.0,
                    cache_hits: 0,
                    cache_misses: 0,
                    brep_hits: 0,
                    part_hits: 0,
                    exact_parts: Default::default(),
                    node_curves: Default::default(),
                    proof_generation: 0,
                }),
                cache,
            );
        }
    };
    evaluate_flat_with_progress_exporters(&expanded, target, cache, progress, run_exporters)
}

/// Evaluate an already-flattened graph. Linked-document expansion is cached by
/// [`nodecraft_session::flat::FlatGraphCache`], so this function must not expand
/// again.
/// Immediate a/b sources when `target` is a Boolean with both operands.
pub(crate) fn pre_merge_sources(
    document: &GraphDocument,
    target: &str,
) -> Option<(String, String)> {
    let node = document.nodes.iter().find(|node| node.id == target)?;
    if !matches!(node.node_type.as_str(), "boolean" | "fuse") {
        return None;
    }
    let source = |input: &str| {
        document
            .connections
            .iter()
            .find(|link| link.to == target && link.input == input)
            .map(|link| link.from.clone())
    };
    Some((source("a")?, source("b")?))
}

pub fn evaluate_flat_with_progress_exporters(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_with_progress_dirty(
        document,
        target,
        cache,
        progress,
        run_exporters,
        &HashSet::new(),
        None,
        None,
        &[],
        None,
        false,
    )
}

pub fn evaluate_flat_with_progress_dirty(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    bypass_cache: bool,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_with_progress_mode(
        document,
        target,
        cache,
        progress,
        run_exporters,
        dirty_nodes,
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        false,
        bypass_cache,
        None,
        &nodecraft_engine::ImportContext::default(),
        None,
    )
}

/// Display evaluation with a provisional preview detail. Used for coarse-first
/// display; the exact pass remains full quality.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_flat_with_progress_dirty_preview(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    bypass_cache: bool,
    preview_detail: Option<u8>,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_with_progress_mode(
        document,
        target,
        cache,
        progress,
        run_exporters,
        dirty_nodes,
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        false,
        bypass_cache,
        preview_detail,
        &nodecraft_engine::ImportContext::default(),
        None,
    )
}

/// Exact-only pre-pass for the display scheduler. It fills the Part cache but
/// produces no display meshes, so the app can publish errors/status before the
/// final display evaluation.
pub fn evaluate_flat_exact(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    bypass_cache: bool,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_exact_with_imports(
        document,
        target,
        cache,
        progress,
        run_exporters,
        dirty_nodes,
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        bypass_cache,
        &nodecraft_engine::ImportContext::default(),
    )
}

/// Exact evaluation with the active document's folder and ingested sources, so
/// relative importer paths and missing-file fallbacks resolve identically in
/// every app path. Hashing/reading happens on the evaluation worker.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_flat_exact_with_imports(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    bypass_cache: bool,
    imports: &nodecraft_engine::ImportContext,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_exact_with_imports_and_hashes(
        document,
        target,
        cache,
        progress,
        run_exporters,
        dirty_nodes,
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        bypass_cache,
        imports,
        None,
    )
}

/// Exact evaluation that can reuse hashes the caller already computed for this
/// exact document revision.
///
/// `hashes` must be the node hashes of `document` under `imports.source_hashes`.
/// The session cache is one such map; when the caller cannot prove the flat
/// document equals the hashed document it must pass `None` and let the bridge
/// do its one full pass.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_flat_exact_with_imports_and_hashes(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    bypass_cache: bool,
    imports: &nodecraft_engine::ImportContext,
    hashes: Option<&std::collections::BTreeMap<String, nodecraft_session::ContentHash>>,
) -> (Option<Evaluation>, EngineCache) {
    evaluate_flat_with_progress_mode(
        document,
        target,
        cache,
        progress,
        run_exporters,
        dirty_nodes,
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        true,
        bypass_cache,
        None,
        imports,
        hashes,
    )
}

/// Whole-document content hashes for one engine request.
///
/// This is the bridge's own hash pass, distinct from the session's dirty-set
/// passes. It is a separate function so a benchmark can measure the request
/// build from the same code the app runs.
pub(crate) fn document_hashes(
    document: &GraphDocument,
    imports: &nodecraft_engine::ImportContext,
) -> std::collections::BTreeMap<String, nodecraft_session::ContentHash> {
    document.node_hashes_with_sources(&imports.source_hashes).unwrap_or_default()
}

/// Materialise the engine request from an already-hashed document.
///
/// Every node and connection is copied here, and the dirty set decides each
/// node's cache state. The app calls this once per evaluation job.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_exact_request(
    document: &GraphDocument,
    target: &str,
    hashes: &std::collections::BTreeMap<String, nodecraft_session::ContentHash>,
    dirty_nodes: &HashSet<String>,
    pre_merge: Option<(&str, &str)>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    run_exporters: bool,
    preview_detail: Option<u8>,
    bypass_cache: bool,
    progress_enabled: bool,
) -> Request {
    Request {
        request_id: 1,
        tab_id: None,
        graph_revision: None,
        targets: {
            let mut targets = vec![target.to_owned()];
            if let Some((a, b)) = pre_merge {
                for id in [a, b] {
                    if !targets.iter().any(|existing| existing == id) {
                        targets.push(id.to_owned());
                    }
                }
            }
            if let Some(ghost) = ghost_input
                && !targets.iter().any(|existing| existing == ghost)
            {
                targets.push(ghost.to_owned());
            }
            if let Some(selected) = selected_node
                && !targets.iter().any(|existing| existing == selected)
            {
                targets.push(selected.to_owned());
            }
            if let Some(preview) = edit_preview
                && !targets.iter().any(|existing| existing == preview)
            {
                targets.push(preview.to_owned());
            }
            for id in validation_targets {
                if !targets.iter().any(|existing| existing == id) {
                    targets.push(id.clone());
                }
            }
            targets
        },
        mesh_targets: Some({
            let mut targets = vec![target.to_owned()];
            if let Some((a, b)) = pre_merge {
                for id in [a, b] {
                    if !targets.iter().any(|existing| existing == id) {
                        targets.push(id.to_owned());
                    }
                }
            }
            if let Some(ghost) = ghost_input
                && !targets.iter().any(|existing| existing == ghost)
            {
                targets.push(ghost.to_owned());
            }
            if let Some(selected) = selected_node
                && !targets.iter().any(|existing| existing == selected)
            {
                targets.push(selected.to_owned());
            }
            if let Some(preview) = edit_preview
                && !targets.iter().any(|existing| existing == preview)
            {
                targets.push(preview.to_owned());
            }
            for id in validation_targets {
                if !targets.iter().any(|existing| existing == id) {
                    targets.push(id.clone());
                }
            }
            targets
        }),
        nodes: document
            .nodes
            .iter()
            .map(|node| Node {
                id: node.id.clone(),
                node_type: node.node_type.clone(),
                values: node.values.clone(),
                expressions: node.expressions.clone(),
                suppressed: node.suppressed,
                cache: Some(CacheState {
                    key: hashes.get(&node.id).map(|hash| {
                        format!(
                            "{}@{}",
                            hash.to_hex(),
                            nodecraft_kernel_profile::profile_generation()
                        )
                    }),
                    state: Some(if dirty_nodes.contains(&node.id) {
                        "dirty".into()
                    } else {
                        "cached".into()
                    }),
                }),
            })
            .collect(),
        connections: document
            .connections
            .iter()
            .map(|link| Connection {
                from: link.from.clone(),
                to: link.to.clone(),
                input: link.input.clone(),
                out: link.out.clone(),
            })
            .collect(),
        binary_mesh: false,
        project_directory: None,
        progress: progress_enabled,
        run_exporters,
        mesh_tolerance: None,
        preview_detail,
        bypass_cache,
    }
}

fn evaluate_flat_with_progress_mode(
    document: &GraphDocument,
    target: String,
    cache: EngineCache,
    progress: Option<&mut dyn FnMut(nodecraft_engine::ProgressEvent)>,
    run_exporters: bool,
    dirty_nodes: &HashSet<String>,
    ghost_input: Option<&str>,
    selected_node: Option<&str>,
    validation_targets: &[String],
    edit_preview: Option<&str>,
    exact_only: bool,
    bypass_cache: bool,
    preview_detail: Option<u8>,
    imports: &nodecraft_engine::ImportContext,
    known_hashes: Option<&std::collections::BTreeMap<String, nodecraft_session::ContentHash>>,
) -> (Option<Evaluation>, EngineCache) {
    let started = Instant::now();
    // Reuse the caller's revision hashes when it proved they describe this exact
    // document; otherwise the importer's runtime source hash is part of its
    // cache identity, so a changed source changes this node's hash and every
    // descendant's hash. One full pass is the correctness fallback.
    let computed_hashes;
    let hashes = match known_hashes {
        Some(hashes) => hashes,
        None => {
            computed_hashes = document_hashes(document, imports);
            &computed_hashes
        }
    };
    let pre_merge = pre_merge_sources(document, &target);
    let request = build_exact_request(
        document,
        &target,
        &hashes,
        dirty_nodes,
        pre_merge.as_ref().map(|(a, b)| (a.as_str(), b.as_str())),
        ghost_input,
        selected_node,
        validation_targets,
        edit_preview,
        run_exporters,
        preview_detail,
        bypass_cache,
        progress.is_some(),
    );
    let output =
        nodecraft_engine::evaluate_exact_with_imports(request, cache, progress, imports.clone());
    let cache = output.cache;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    let cache_stats = output.response.cache_stats;
    let exact_parts = output.exact_parts;
    let node_curves = output.node_curves;
    let (kernel_ms, _) = timing_breakdown(
        elapsed_ms,
        output.response.timings.get(&target).copied().unwrap_or(0.0),
        output.response.brep_timings.get(&target).copied().unwrap_or(0.0),
    );
    let error = output.response.node_errors.get(&target).cloned();
    let exact_parts = if exact_only { exact_parts } else { Default::default() };
    (
        Some(Evaluation {
            target,
            // An errored node bypasses to its input, so the mesh can still be
            // valid even though the node reports its own error.
            node_errors: output.response.node_errors,
            node_warnings: output.response.node_warnings,
            node_reports: output.response.node_reports,
            error,
            elapsed_ms,
            kernel_ms,
            cache_hits: cache_stats.as_ref().map_or(0, |stats| stats.hits),
            cache_misses: cache_stats.as_ref().map_or(0, |stats| stats.misses),
            brep_hits: cache_stats.as_ref().map_or(0, |stats| stats.brep_hits),
            part_hits: cache_stats.as_ref().map_or(0, |stats| stats.part_hits),
            exact_parts,
            node_curves,
            proof_generation: output.proof_generation,
        }),
        cache,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_session::GraphDocument;

    fn node(id: &str) -> nodecraft_session::GraphNode {
        nodecraft_session::GraphNode {
            expressions: Default::default(),
            id: id.into(),
            node_type: "primitive".into(),
            values: serde_json::json!({"primitiveType": "box"}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        }
    }

    #[test]
    fn selected_node_by_stable_id_is_a_target() {
        let mut document = GraphDocument::new("target-test");
        document.nodes = vec![node("a"), node("b")];
        assert_eq!(target_for(&document, Some("a")).as_deref(), Some("a"));
        assert_eq!(target_for(&document, Some("missing")).as_deref(), Some("b"));
        document.interface.outputs = vec!["b".into()];
        assert_eq!(target_for(&document, Some("a")).as_deref(), Some("a"));
        assert_eq!(target_for(&document, None).as_deref(), Some("b"));

        let mut branching = GraphDocument::new("branching-target");
        branching.nodes = vec![node("a"), node("b"), node("c")];
        branching.connections = vec![
            nodecraft_session::GraphConnection {
                from: "a".into(),
                to: "b".into(),
                input: "a".into(),
                out: "shape".into(),
            },
            nodecraft_session::GraphConnection {
                from: "c".into(),
                to: "b".into(),
                input: "b".into(),
                out: "shape".into(),
            },
        ];
        assert_eq!(target_for(&branching, None).as_deref(), Some("b"));
    }

    /// The display boundary looks the viewed target's exact Part up by id. A
    /// suppressed breakpoint must therefore carry its source's Part under its
    /// own id, or the viewport renders an empty exact snapshot.
    #[test]
    fn a_suppressed_breakpoint_keeps_its_passthrough_part() {
        let mut document = GraphDocument::new("suppressed-breakpoint");
        let mut source = node("a");
        source.values = serde_json::json!({
            "primitiveType": "box", "length": 10, "width": 10, "height": 10
        });
        let mut suppressed = node("t");
        suppressed.node_type = "translate".into();
        suppressed.suppressed = true;
        suppressed.values = serde_json::json!({"x": 25.0});
        document.nodes = vec![source, suppressed];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "t".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        let (evaluation, _) = evaluate_flat_exact(
            &document,
            "t".into(),
            EngineCache::new(),
            None,
            false,
            &HashSet::new(),
            None,
            None,
            &[],
            None,
            false,
        );
        let evaluation = evaluation.expect("evaluation");
        assert_eq!(evaluation.target, "t");
        let part =
            evaluation.exact_parts.get("t").expect("suppressed target has a Part under its own id");
        assert!(!part.bodies.is_empty());
        assert_eq!(
            part.bodies.iter().map(|body| body.key).collect::<Vec<_>>(),
            evaluation.exact_parts["a"].bodies.iter().map(|body| body.key).collect::<Vec<_>>(),
        );
    }

    fn cache_key(request: &Request, id: &str) -> String {
        request
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.cache.as_ref()?.key.clone())
            .expect("node has a cache key")
    }

    fn cache_state(request: &Request, id: &str) -> String {
        request
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.cache.as_ref()?.state.clone())
            .expect("node has a cache state")
    }

    fn translate_document() -> GraphDocument {
        let mut document = GraphDocument::new("hash-reuse");
        document.nodes = vec![node("a"), {
            let mut translate = node("b");
            translate.node_type = "translate".into();
            translate.values = serde_json::json!({"x": 5.0});
            translate
        }];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "a".into(),
            to: "b".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        document
    }

    fn box_fillet_document() -> GraphDocument {
        let mut document = GraphDocument::new("selection-request");
        let mut source = node("box");
        source.values = serde_json::json!({
            "primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0
        });
        let mut fillet = node("fillet");
        fillet.node_type = "fillet".into();
        fillet.values = serde_json::json!({"length": 1.0, "edges": [{"ordinal": 0}]});
        document.nodes = vec![source, fillet];
        document.connections = vec![nodecraft_session::GraphConnection {
            from: "box".into(),
            to: "fillet".into(),
            input: "shape".into(),
            out: "shape".into(),
        }];
        document
    }

    /// Selecting a feature may add display targets (its ghost input), but must
    /// not add any request field that makes the engine do more work. Before the
    /// fix selection added `comparisonTargets`, which ran two exact Boolean
    /// subtractions inside the evaluation.
    #[test]
    fn selected_fillet_adds_no_request_work_beyond_display_targets() {
        let document = box_fillet_document();
        let hashes = document_hashes(&document, &nodecraft_engine::ImportContext::default());
        let unselected = build_exact_request(
            &document,
            "fillet",
            &hashes,
            &HashSet::new(),
            None,
            None,
            None,
            &[],
            None,
            false,
            None,
            false,
            false,
        );
        let selected = build_exact_request(
            &document,
            "fillet",
            &hashes,
            &HashSet::new(),
            None,
            Some("box"),
            None,
            &[],
            None,
            false,
            None,
            false,
            false,
        );
        let without_targets = |request: &Request| {
            let mut value = serde_json::to_value(request).expect("request json");
            let object = value.as_object_mut().expect("request object");
            object.remove("targets");
            object.remove("meshTargets");
            value
        };
        assert_eq!(
            without_targets(&unselected),
            without_targets(&selected),
            "selection added a request field that can trigger evaluation work",
        );
        let added: Vec<&str> = selected
            .targets
            .iter()
            .filter(|target| !unselected.targets.contains(target))
            .map(String::as_str)
            .collect();
        assert_eq!(added, ["box"], "selection may only add the ghost display target");
        let added_mesh: Vec<&str> = selected
            .mesh_targets
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|target| {
                !unselected.mesh_targets.as_deref().unwrap_or_default().contains(target)
            })
            .map(String::as_str)
            .collect();
        assert_eq!(added_mesh, ["box"], "only display meshes may be added");
    }

    fn build_with_session_hashes(
        session: &nodecraft_session::Session,
        target: &str,
        dirty: &HashSet<String>,
    ) -> Request {
        let hashes = session
            .hashes_for_sources(session.source_hashes())
            .expect("the revision cache matches the session source map");
        build_exact_request(
            session.document(),
            target,
            &hashes,
            dirty,
            None,
            None,
            None,
            &[],
            None,
            false,
            None,
            false,
            false,
        )
    }

    /// The app path used to hash once per session pass and once again in the
    /// bridge. The session now computes the revision once and the request
    /// builder reuses that map, so a value edit is one full pass total.
    #[test]
    fn one_full_hash_pass_per_edit_from_session_to_request() {
        let mut session = nodecraft_session::Session::new(translate_document());
        nodecraft_session::reset_thread_node_hash_pass_count();
        let change = session
            .apply_commands(&[nodecraft_session::Command::SetValue {
                node: "a".into(),
                field: "length".into(),
                value: serde_json::json!(20.0),
            }])
            .expect("edit applies");
        assert_eq!(
            nodecraft_session::thread_node_hash_pass_count(),
            1,
            "session apply computes the new revision once"
        );
        let dirty: HashSet<String> = change.dirty_nodes.iter().cloned().collect();
        assert_eq!(dirty, HashSet::from(["a".to_owned(), "b".to_owned()]));

        let hashes =
            session.hashes_for_sources(session.source_hashes()).expect("session revision hashes");
        let request = build_exact_request(
            session.document(),
            "b",
            &hashes,
            &dirty,
            None,
            None,
            None,
            &[],
            None,
            false,
            None,
            false,
            false,
        );
        assert_eq!(
            nodecraft_session::thread_node_hash_pass_count(),
            1,
            "building the request from session hashes must not hash"
        );
        assert_eq!(cache_state(&request, "a"), "dirty");
        assert_eq!(cache_state(&request, "b"), "dirty");
        assert_eq!(
            cache_key(&request, "a"),
            format!("{}@{}", hashes["a"].to_hex(), nodecraft_kernel_profile::profile_generation())
        );
    }

    /// Undo/redo and a runtime source-hash change must still put the right keys
    /// and dirty states into the request even though the hash map is reused.
    #[test]
    fn history_and_source_changes_keep_request_keys_and_dirty_sets() {
        let mut document = translate_document();
        document.nodes.insert(0, {
            let mut importer = node("imp");
            importer.node_type = "stepimporter".into();
            importer.values = serde_json::json!({"path": "input.step"});
            importer
        });
        document.connections.insert(
            0,
            nodecraft_session::GraphConnection {
                from: "imp".into(),
                to: "b".into(),
                input: "shape".into(),
                out: "shape".into(),
            },
        );
        let mut session = nodecraft_session::Session::new(document);
        let initial = session.node_hashes().expect("initial hashes");

        let sources =
            std::collections::BTreeMap::from([("imp".to_owned(), "source-v1".to_owned())]);
        session.set_source_hashes(sources.clone());
        nodecraft_session::reset_thread_node_hash_pass_count();
        let change = session
            .apply_commands(&[nodecraft_session::Command::SetValue {
                node: "a".into(),
                field: "length".into(),
                value: serde_json::json!(20.0),
            }])
            .expect("edit applies");
        assert_eq!(nodecraft_session::thread_node_hash_pass_count(), 1);
        assert_eq!(change.dirty_nodes, vec!["a", "b", "imp"]);
        let dirty: HashSet<String> = change.dirty_nodes.iter().cloned().collect();
        let request = build_with_session_hashes(&session, "b", &dirty);
        assert_eq!(nodecraft_session::thread_node_hash_pass_count(), 1);
        assert_ne!(
            cache_key(&request, "imp"),
            format!(
                "{}@{}",
                initial["imp"].to_hex(),
                nodecraft_kernel_profile::profile_generation()
            ),
            "the changed source must produce a new importer cache key"
        );
        assert_eq!(cache_state(&request, "imp"), "dirty");
        let source_key = cache_key(&request, "imp");

        nodecraft_session::reset_thread_node_hash_pass_count();
        let undo = session.undo().expect("undo runs").expect("undo entry");
        assert_eq!(nodecraft_session::thread_node_hash_pass_count(), 1);
        assert_eq!(undo.dirty_nodes, vec!["a", "b"]);
        let undo_dirty: HashSet<String> = undo.dirty_nodes.iter().cloned().collect();
        let undo_request = build_with_session_hashes(&session, "b", &undo_dirty);
        assert_eq!(cache_state(&undo_request, "a"), "dirty");
        assert_eq!(cache_state(&undo_request, "b"), "dirty");
        assert_eq!(cache_state(&undo_request, "imp"), "cached");
        assert_eq!(
            cache_key(&undo_request, "imp"),
            source_key,
            "undo must not roll the runtime source identity back"
        );

        nodecraft_session::reset_thread_node_hash_pass_count();
        let redo = session.redo().expect("redo runs").expect("redo entry");
        assert_eq!(nodecraft_session::thread_node_hash_pass_count(), 1);
        assert_eq!(redo.dirty_nodes, vec!["a", "b"]);
        let redo_dirty: HashSet<String> = redo.dirty_nodes.iter().cloned().collect();
        let redo_request = build_with_session_hashes(&session, "b", &redo_dirty);
        assert_eq!(cache_state(&redo_request, "a"), "dirty");
        assert_eq!(cache_state(&redo_request, "b"), "dirty");
        assert_eq!(cache_key(&redo_request, "imp"), source_key);
    }
}
