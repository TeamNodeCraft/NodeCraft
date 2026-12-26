//! Content-addressed caches owned by one evaluation worker.
//!
//! Cache keys are `(node identity, content hash)` pairs. A node marked dirty
//! must bypass every cache even if a caller supplied a stale key. Failed nodes
//! store a failure entry and must never be answered by a healthy mesh entry.

use std::collections::HashMap;
use std::sync::Arc;

use nodecraft_protocol::Node;

use crate::Part;
use crate::nodes::DataOutputs;

/// Shared key for every content-addressed cache entry: node identity plus the
/// node's content hash. Dirty nodes must bypass lookups using this key.
pub(crate) type CacheKey = (String, String);

const BREP_CACHE_BYTES: usize = 256 << 20;
const DEFAULT_PART_CACHE_ENTRIES: usize = 8192;
const MAX_PART_CACHE_ENTRIES: usize = 65_536;
const FAILURE_CACHE_ENTRIES: usize = 4096;

/// A node marked dirty must not be answered from any content-addressed cache,
/// even when a caller supplied a key that matches an older result.
pub(crate) fn node_cache_is_fresh(node: &Node) -> bool {
    node.cache.as_ref().and_then(|cache| cache.state.as_deref()) != Some("dirty")
}

#[derive(Clone, Debug)]
pub struct EngineCache {
    breps: HashMap<CacheKey, Arc<nodecraft_solidcore::Brep>>,
    brep_order: std::collections::VecDeque<CacheKey>,
    brep_bytes: usize,
    brep_limit: usize,
    brep_hits: u64,
    /// Exact multi-solid Part results. Parts are independently cached from
    /// meshes so display-quality changes and viewport eviction cannot discard
    /// exact export data.
    parts: HashMap<CacheKey, Arc<Part>>,
    part_order: std::collections::VecDeque<CacheKey>,
    part_limit: usize,
    parts_hits: u64,
    warnings: HashMap<CacheKey, Vec<String>>,
    /// Data output values of the cached Parts, kept as long as their Part.
    data_outputs: HashMap<CacheKey, Arc<DataOutputs>>,
    failures: HashMap<CacheKey, String>,
    failure_order: std::collections::VecDeque<CacheKey>,
    failure_hits: u64,
    imports: HashMap<(String, String, String), Arc<nodecraft_mesh::StepImport>>,
    import_order: std::collections::VecDeque<(String, String, String)>,
    import_hits: u64,
}

impl Default for EngineCache {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineCache {
    #[must_use]
    /// Whether this thread's evaluation may still write the cache. A cache entry must be the
    /// result of its content key. Once the revision token is cancelled, a kernel call can fail for
    /// that reason alone, and its node passes its input through; anything built after that may
    /// stand on such a pass-through, so no write of any kind is accepted.
    fn accepts_writes() -> bool {
        !crate::kernel_pool::current_revision_token().is_cancelled()
    }

    pub fn new() -> Self {
        Self {
            breps: HashMap::new(),
            brep_order: std::collections::VecDeque::new(),
            brep_bytes: 0,
            brep_limit: BREP_CACHE_BYTES,
            brep_hits: 0,
            parts: HashMap::new(),
            part_order: std::collections::VecDeque::new(),
            part_limit: DEFAULT_PART_CACHE_ENTRIES,
            parts_hits: 0,
            warnings: HashMap::new(),
            data_outputs: HashMap::new(),
            failures: HashMap::new(),
            failure_order: std::collections::VecDeque::new(),
            failure_hits: 0,
            imports: HashMap::new(),
            import_order: std::collections::VecDeque::new(),
            import_hits: 0,
        }
    }

    #[must_use]
    pub fn with_limits(brep_limit: usize) -> Self {
        let mut cache = Self::new();
        cache.brep_limit = brep_limit;
        cache
    }

    pub(crate) fn note_brep_hit(&mut self) {
        self.brep_hits = self.brep_hits.saturating_add(1);
    }
    pub(crate) fn note_part_hit(&mut self) {
        self.parts_hits = self.parts_hits.saturating_add(1);
    }
    pub(crate) fn note_failure_hit(&mut self) {
        self.failure_hits = self.failure_hits.saturating_add(1);
    }
    pub(crate) fn note_import_hit(&mut self) {
        self.import_hits = self.import_hits.saturating_add(1);
    }

    #[must_use]
    pub fn brep(&self, key: &CacheKey) -> Option<Arc<nodecraft_solidcore::Brep>> {
        self.breps.get(key).cloned()
    }

    pub fn insert_brep(&mut self, key: CacheKey, brep: Arc<nodecraft_solidcore::Brep>) {
        if !Self::accepts_writes() {
            return;
        }
        let bytes = brep_bytes(&brep);
        if let Some(old) = self.breps.insert(key.clone(), brep) {
            self.brep_bytes = self.brep_bytes.saturating_sub(brep_bytes(&old));
        } else {
            self.brep_order.push_back(key);
        }
        self.brep_bytes = self.brep_bytes.saturating_add(bytes);
        while self.brep_bytes > self.brep_limit && self.breps.len() > 1 {
            let Some(oldest) = self.brep_order.pop_front() else {
                break;
            };
            if let Some(old) = self.breps.remove(&oldest) {
                self.brep_bytes = self.brep_bytes.saturating_sub(brep_bytes(&old));
            }
        }
    }

    #[must_use]
    pub fn brep_entries(&self) -> usize {
        self.breps.len()
    }

    #[must_use]
    pub fn brep_hits(&self) -> u64 {
        self.brep_hits
    }

    #[must_use]
    pub(crate) fn part(&self, key: &CacheKey) -> Option<Arc<Part>> {
        self.parts.get(key).cloned()
    }

    /// Size the Part cache for the current graph. A large flat forest can have
    /// more Part-producing nodes than the default budget; evicting them between
    /// transform edits makes upstream combines recompute on every drag.
    pub fn ensure_part_capacity(&mut self, node_count: usize) {
        self.part_limit = node_count
            .saturating_add(2048)
            .clamp(DEFAULT_PART_CACHE_ENTRIES, MAX_PART_CACHE_ENTRIES);
        while self.parts.len() > self.part_limit {
            let Some(oldest) = self.part_order.pop_front() else {
                break;
            };
            self.parts.remove(&oldest);
            self.warnings.remove(&oldest);
            self.data_outputs.remove(&oldest);
        }
    }

    pub(crate) fn insert_warnings(&mut self, key: CacheKey, warnings: Vec<String>) {
        if !Self::accepts_writes() {
            return;
        }
        self.warnings.insert(key, warnings);
    }

    pub(crate) fn warnings(&self, key: &CacheKey) -> Option<Vec<String>> {
        self.warnings.get(key).cloned()
    }

    pub(crate) fn data_outputs(&self, key: &CacheKey) -> Option<Arc<DataOutputs>> {
        self.data_outputs.get(key).cloned()
    }

    pub(crate) fn insert_data_outputs(&mut self, key: CacheKey, outputs: Arc<DataOutputs>) {
        if Self::accepts_writes() && self.parts.contains_key(&key) {
            self.data_outputs.insert(key, outputs);
        }
    }

    pub(crate) fn insert_part(&mut self, key: CacheKey, part: Arc<Part>) {
        if !Self::accepts_writes() {
            return;
        }
        self.data_outputs.remove(&key);
        if self.parts.insert(key.clone(), part).is_none() {
            self.part_order.push_back(key);
        }
        while self.parts.len() > self.part_limit {
            let Some(oldest) = self.part_order.pop_front() else {
                break;
            };
            self.parts.remove(&oldest);
            self.warnings.remove(&oldest);
            self.data_outputs.remove(&oldest);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_part_limit(&mut self, limit: usize) {
        self.part_limit = limit;
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn warning_entries(&self) -> usize {
        self.warnings.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn part_entries(&self) -> usize {
        self.parts.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn part_hits(&self) -> u64 {
        self.parts_hits
    }

    #[must_use]
    pub fn failure(&self, key: &CacheKey) -> Option<String> {
        self.failures.get(key).cloned()
    }

    pub fn insert_failure(&mut self, key: CacheKey, error: String) {
        if !Self::accepts_writes() {
            return;
        }
        if self.failures.insert(key.clone(), error).is_none() {
            self.failure_order.push_back(key);
        }
        while self.failure_order.len() > FAILURE_CACHE_ENTRIES {
            if let Some(oldest) = self.failure_order.pop_front() {
                self.failures.remove(&oldest);
            }
        }
    }

    pub fn remove_failure(&mut self, key: &CacheKey) {
        if self.failures.remove(key).is_some() {
            self.failure_order.retain(|existing| existing != key);
        }
    }

    #[must_use]
    pub fn failure_entries(&self) -> usize {
        self.failures.len()
    }

    #[must_use]
    pub fn failure_hits(&self) -> u64 {
        self.failure_hits
    }

    #[must_use]
    pub fn import(
        &self,
        key: &(String, String, String),
    ) -> Option<Arc<nodecraft_mesh::StepImport>> {
        self.imports.get(key).cloned()
    }

    pub fn insert_import(
        &mut self,
        key: (String, String, String),
        import: Arc<nodecraft_mesh::StepImport>,
    ) {
        if !Self::accepts_writes() {
            return;
        }
        if self.imports.insert(key.clone(), import).is_none() {
            self.import_order.push_back(key);
        }
        while self.import_order.len() > 32 {
            if let Some(oldest) = self.import_order.pop_front() {
                self.imports.remove(&oldest);
            }
        }
    }

    #[must_use]
    pub fn import_hits(&self) -> u64 {
        self.import_hits
    }
}

/// Import cache identity: content hash, import options and the importer/cadmpeg
/// version. The path, size and mtime are deliberately absent, so a renamed or
/// moved copy of the same bytes hits the same entry.
pub(crate) fn import_cache_key(content_hash: &str, options: &str) -> (String, String, String) {
    (
        content_hash.to_owned(),
        options.to_owned(),
        crate::import_io::IMPORT_FORMAT_VERSION.to_owned(),
    )
}

fn brep_bytes(brep: &nodecraft_solidcore::Brep) -> usize {
    brep.faces().len() * 1024 + brep.edges().len() * 512 + brep.vertices().len() * 128 + 4096
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_cache_capacity_grows_for_large_graphs() {
        let mut cache = EngineCache::new();
        cache.ensure_part_capacity(10_000);
        assert!(cache.part_limit >= 10_000, "large graph should size the Part cache");
        cache.ensure_part_capacity(1);
        assert_eq!(cache.part_limit, DEFAULT_PART_CACHE_ENTRIES);
    }

    #[test]
    fn cancelled_runs_do_not_store_failures() {
        let token = crate::kernel_pool::RevisionToken::new();
        token.cancel();
        crate::kernel_pool::set_current_revision_token(token);
        let mut cache = EngineCache::new();
        cache.insert_failure(("n".into(), String::new()), "cancelled".into());
        assert!(cache.failure(&("n".into(), String::new())).is_none());
    }

    #[test]
    fn warnings_are_evicted_with_their_parts() {
        let mut cache = EngineCache::new();
        cache.set_part_limit(2);
        for index in 0..3 {
            let key = (format!("node{index}"), String::new());
            cache.insert_part(key.clone(), Arc::new(Part::empty()));
            cache.insert_warnings(key, vec!["warning".to_owned()]);
        }
        assert_eq!(cache.part_entries(), 2);
        assert_eq!(cache.warning_entries(), 2);
        assert!(cache.warnings(&("node0".to_owned(), String::new())).is_none());
    }

    #[test]
    fn warnings_are_kept_with_the_cache_entry() {
        let mut cache = EngineCache::new();
        let key = ("warning-node".to_owned(), "hash".to_owned());
        cache.insert_warnings(key.clone(), vec!["edge 2 was removed by a larger round".to_owned()]);
        assert_eq!(
            cache.warnings(&key),
            Some(vec!["edge 2 was removed by a larger round".to_owned()])
        );
    }

    #[test]
    fn failure_entries_are_bounded() {
        let mut cache = EngineCache::new();
        for index in 0..(FAILURE_CACHE_ENTRIES + 4) {
            cache.insert_failure((format!("node-{index}"), String::new()), "failed".into());
        }
        assert_eq!(cache.failure_entries(), FAILURE_CACHE_ENTRIES);
    }

    #[test]
    fn remove_failure_cleans_failure_order() {
        let mut cache = EngineCache::new();
        let key = ("n".to_owned(), "k".to_owned());
        cache.insert_failure(key.clone(), "boom".into());
        assert_eq!(cache.failure_order.len(), 1);
        cache.remove_failure(&key);
        assert!(cache.failure(&key).is_none());
        assert!(cache.failure_order.is_empty(), "failure_order must not retain removed keys");
    }
}
