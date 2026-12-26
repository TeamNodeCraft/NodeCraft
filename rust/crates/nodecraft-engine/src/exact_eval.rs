//! Exact Part evaluation: B-rep construction, placement and caches.

use super::*;
use crate::cache::node_cache_is_fresh;

impl<'req, 'prog> Eval<'req, 'prog> {
    pub(crate) fn cached_primitive_brep_arc(
        &mut self,
        node: &Node,
    ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
        if let Some(brep) = self.breps.get(&node.id) {
            return Ok(brep.clone());
        }
        let cache_key = self.node_cache_key(node);
        let cache_is_fresh = node_cache_is_fresh(node);
        if !self.bypass_cache
            && cache_is_fresh
            && let Some(brep) = self.cache.brep(&cache_key)
        {
            self.cache.note_brep_hit();
            self.cache_hits += 1;
            self.brep_cache_hits += 1;
            self.breps.insert(node.id.clone(), brep.clone());
            return Ok(brep);
        }
        let seed = fnv_seed(&node.id);
        let brep = crate::node_task::execute_exact(
            crate::node_task::ExactNodeTask::Primitive(node.clone()),
            &node.id,
            seed,
        )?
        .into_shared_brep()
        .ok_or("primitive task returned no shape")?;
        self.breps.insert(node.id.clone(), brep.clone());
        self.cache.insert_brep(cache_key, brep.clone());
        Ok(brep)
    }

    pub(crate) fn cached_primitive_brep(
        &mut self,
        node: &Node,
    ) -> Result<nodecraft_solidcore::Brep, String> {
        let brep = self.cached_primitive_brep_arc(node)?;
        snapshot_brep(&brep)
    }

    /// Evaluate the exact target closure in parallel across [`KernelPool`] workers
    /// using a ready-queue DAG scheduler. Independent branches (including `pipe`,
    /// `sweep`, `extrude`, `revolve`, `loft`, `boolean`, `fillet`, `chamfer`,
    /// `shell`, `primitive`, etc.) run concurrently on worker threads while
    /// preserving identical exact results, caches, warnings, and bypass semantics.
    ///
    /// Returns `false` when the workload is serial or the pool has only 1 worker,
    /// letting the caller fall through to the zero-overhead serial loop.
    pub(crate) fn try_evaluate_exact_parallel(&mut self, evaluation_order: &[String]) -> bool {
        let profile = crate::workload::profile_request(self.request);
        if !profile.exact_dispatch_is_worthwhile() {
            return false;
        }
        let pool = crate::kernel_pool::shared_pool();
        if pool.workers() <= 1 {
            return false;
        }

        // Collect the active exact nodes in topological order, skipping fused
        // union intermediates and effect terminals (exporters run in the effect
        // pass after their inputs have been evaluated).
        let mut active_order: Vec<String> = Vec::with_capacity(evaluation_order.len());
        let mut active_set: HashSet<String> = HashSet::with_capacity(evaluation_order.len());
        for id in evaluation_order {
            if self.folded_into_union.contains(id) {
                continue;
            }
            let Some(node) = self.index.node(id) else {
                continue;
            };
            if !part_supported(&node.node_type) {
                continue;
            }
            if active_set.insert(id.clone()) {
                active_order.push(id.clone());
            }
        }
        if active_order.is_empty() {
            return true;
        }

        // Compute effective DAG dependencies within `active_set`. For the top of
        // a fused union run, depend directly on the union leaves instead of the
        // skipped intermediate union nodes.
        let mut remaining_deps: HashMap<String, usize> = HashMap::with_capacity(active_order.len());
        let mut dependents: HashMap<String, Vec<String>> =
            HashMap::with_capacity(active_order.len());
        let mut union_leaves_by_node: HashMap<String, Vec<String>> = HashMap::new();

        for id in &active_order {
            let Some(node) = self.index.node(id) else { continue };
            let mut deps: HashSet<String> = HashSet::new();
            let fused = if !node.suppressed
                && matches!(node.node_type.as_str(), "boolean" | "fuse")
                && matches!(
                    crate::boolean_mode(&node.values),
                    Ok((scx_boolean::BooleanOp::Union, false))
                ) {
                let a = self.index.first_incoming(id, "a").map(|link| link.from.clone());
                let b = self.index.first_incoming(id, "b").map(|link| link.from.clone());
                match (a, b) {
                    (Some(a), Some(b))
                        if !crate::bypass::effective_output_suppressed(&self.index, &a)
                            && !crate::bypass::effective_output_suppressed(&self.index, &b) =>
                    {
                        fused_union_leaves(&self.index, id, &a, &b)
                    }
                    _ => None,
                }
            } else {
                None
            };

            // A fused run reads geometry only, so its top never waits for a value.
            if let Some(leaves) = fused {
                for leaf in &leaves {
                    if active_set.contains(leaf) {
                        deps.insert(leaf.clone());
                    }
                }
                union_leaves_by_node.insert(id.clone(), leaves);
            } else {
                for from in self.index.dependencies(id) {
                    if active_set.contains(from) {
                        deps.insert(from.to_owned());
                    }
                }
            }

            remaining_deps.insert(id.clone(), deps.len());
            for dep in deps {
                dependents.entry(dep).or_default().push(id.clone());
            }
        }

        let mut ready: std::collections::VecDeque<String> = active_order
            .iter()
            .filter(|id| remaining_deps.get(*id).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();

        let max_in_flight = profile.recommended_exact_in_flight(pool.workers());
        let token = crate::kernel_pool::current_revision_token();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<(
            String,
            Result<crate::nodes::ParallelNodeOutcome, String>,
        )>();
        let mut in_flight: HashMap<String, (Instant, (String, String))> = HashMap::new();

        let unlock_dependents =
            |completed: &str,
             remaining_deps: &mut HashMap<String, usize>,
             dependents: &HashMap<String, Vec<String>>,
             ready: &mut std::collections::VecDeque<String>| {
                if let Some(children) = dependents.get(completed) {
                    for child in children {
                        if let Some(count) = remaining_deps.get_mut(child) {
                            *count = count.saturating_sub(1);
                            if *count == 0 {
                                ready.push_back(child.clone());
                            }
                        }
                    }
                }
            };

        while !ready.is_empty() || !in_flight.is_empty() {
            if token.is_cancelled() {
                break;
            }
            while in_flight.len() < max_in_flight {
                let Some(id) = ready.pop_front() else { break };
                self.bind_measured_inputs(&id);
                let Some(node) = self.index.node(&id).cloned() else {
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                };

                // Suppressed pass-through nodes resolve cheaply on the coordinator.
                if node.suppressed {
                    let part = suppression_source(&node, &self.index)
                        .and_then(|source| self.parts.get(&source).cloned())
                        .unwrap_or_else(|| Arc::new(Part::empty()));
                    self.parts.insert(id.clone(), part);
                    self.emit_progress(&id, ProgressPhase::Complete);
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                }

                // Check Part cache before dispatching to a worker.
                let cache_key = self.node_cache_key(&node);
                let cache_is_fresh = node_cache_is_fresh(&node);
                if !self.bypass_cache
                    && cache_is_fresh
                    && let Some(part) = self.cache.part(&cache_key)
                {
                    self.cache.note_part_hit();
                    self.cache_hits += 1;
                    self.part_cache_hits += 1;
                    self.parts.insert(id.clone(), part);
                    if let Some(warnings) = self.cache.warnings(&cache_key) {
                        self.warnings.insert(id.clone(), warnings);
                    }
                    self.emit_progress(&id, ProgressPhase::Complete);
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                }

                // Coordinator-only nodes: stepimporter (needs Eval::imports/import cache),
                // non-builtin group nodes, and zero-kernel placement/combine nodes.
                // A node whose wire has no usable value fails there as well.
                let runs_on_coordinator = crate::nodes::find(&node.node_type).is_none()
                    || crate::dataflow::unresolved_input(&node).is_some()
                    || matches!(
                        node.node_type.as_str(),
                        "stepimporter"
                            | "translate"
                            | "mirror"
                            | "combine"
                            | "plane"
                            | "axis"
                            | "linearpattern"
                            | "circularpattern"
                            | "scatter"
                    );
                if runs_on_coordinator {
                    self.evaluate_part_only(&id);
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                }

                // Dispatch to a KernelPool worker thread.
                let incoming: Vec<(String, String)> = self
                    .index
                    .incoming(&id)
                    .map(|link| (link.input.clone(), link.from.clone()))
                    .collect();
                let mut upstream_parts: HashMap<String, Result<Arc<Part>, String>> = HashMap::new();
                for (_, from) in &incoming {
                    if upstream_parts.contains_key(from) {
                        continue;
                    }
                    let resolved = if let Some(part) = self.parts.get(from) {
                        Ok(part.clone())
                    } else if let Some(err) = self.errors.get(from) {
                        Err(err.clone())
                    } else {
                        Err("Part evaluation failed".to_owned())
                    };
                    upstream_parts.insert(from.clone(), resolved);
                }

                let mut input_states: HashMap<String, crate::nodes::InputState> = HashMap::new();
                for (port, from) in &incoming {
                    input_states.entry(port.clone()).or_insert_with(|| {
                        if crate::bypass::effective_output_suppressed(&self.index, from) {
                            crate::nodes::InputState::Inactive
                        } else {
                            crate::nodes::InputState::Active
                        }
                    });
                }

                let union_run = union_leaves_by_node.get(&id).map(|leaves| {
                    let operands = leaves
                        .iter()
                        .map(|leaf| {
                            if let Some(part) = self.parts.get(leaf) {
                                Ok(part.clone())
                            } else if let Some(err) = self.errors.get(leaf) {
                                Err(err.clone())
                            } else {
                                Err("Part evaluation failed".to_owned())
                            }
                        })
                        .collect();
                    crate::nodes::UnionRun { operands }
                });

                let mut upstream_nodes = HashMap::new();
                for (_, source) in &incoming {
                    if let Some(up) = self.index.node(source) {
                        upstream_nodes.insert(source.clone(), up.clone());
                    }
                }
                let selection_out_of_reach =
                    crate::nodes::selection_out_of_reach(&self.index, &node);
                let inputs = crate::nodes::ParallelNodeInputs {
                    node,
                    incoming,
                    upstream_nodes,
                    selection_out_of_reach,
                    upstream_parts,
                    input_states,
                    union_run,
                };
                self.cache_misses += 1;
                self.emit_progress(&id, ProgressPhase::Start);
                let started = Instant::now();
                let submitted = pool.submit_tagged(
                    fnv_seed(&id),
                    token.clone(),
                    id.clone(),
                    done_tx.clone(),
                    move |kernel| crate::nodes::evaluate_node_on_worker(kernel, inputs),
                );
                if submitted {
                    in_flight.insert(id, (started, cache_key));
                } else {
                    self.evaluate_part_only(&id);
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                }
            }

            if in_flight.is_empty() {
                continue;
            }
            let Ok((id, worker_result)) = done_rx.recv() else {
                break;
            };
            let Some((started, cache_key)) = in_flight.remove(&id) else {
                continue;
            };
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let outcome = match worker_result {
                Ok(outcome) => outcome,
                Err(panic_err) => {
                    if !token.is_cancelled() {
                        self.errors.insert(id.clone(), panic_err);
                    }
                    self.timings.insert(id.clone(), elapsed_ms);
                    self.emit_progress(&id, ProgressPhase::Complete);
                    unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
                    continue;
                }
            };

            #[cfg(test)]
            self.parallel_worker_threads.insert(outcome.worker_thread_id);

            for (sketch_id, sketch) in outcome.published_sketches {
                self.publish_sketch_output(&sketch_id, sketch);
            }
            if !outcome.warnings.is_empty() {
                self.warnings.entry(id.clone()).or_default().extend(outcome.warnings);
            }
            if !outcome.diagnostics.is_empty() {
                self.diagnostics.entry(id.clone()).or_default().extend(outcome.diagnostics);
            }
            if let Some(error) = outcome.non_fatal_error
                && !token.is_cancelled()
            {
                self.errors.insert(id.clone(), error);
            }
            if let Some(brep) = outcome.cached_brep {
                self.breps.insert(id.clone(), brep.clone());
                self.cache.insert_brep(cache_key.clone(), brep);
            }

            match outcome.part {
                Ok(mut part) => {
                    self.stamp_part_provenance(&id, &mut part);
                    let part = Arc::new(part);
                    self.parts.insert(id.clone(), part.clone());
                    if let Some(warnings) = self.warnings.get(&id) {
                        self.cache.insert_warnings(cache_key.clone(), warnings.clone());
                    }
                    self.cache.insert_part(cache_key, part);
                    self.order.push(id.clone());
                    self.brep_timings.insert(id.clone(), elapsed_ms);
                }
                Err(error) => {
                    if !token.is_cancelled() {
                        self.errors.insert(id.clone(), error);
                    }
                    if let Some(node) = self.index.node(&id).cloned()
                        && let Some(source) = bypass_source(&node, &self.index)
                        && let Some(part) = self.parts.get(&source).cloned()
                    {
                        self.bypassed.insert(id.clone());
                        let part = Arc::new(part.as_ref().clone());
                        self.parts.insert(id.clone(), part);
                    }
                }
            }
            self.timings.insert(id.clone(), elapsed_ms);
            self.emit_progress(&id, ProgressPhase::Complete);
            unlock_dependents(&id, &mut remaining_deps, &dependents, &mut ready);
        }

        true
    }

    /// Collect typed inputs by the node descriptor's flat-graph port names.
    /// Evaluation is requested first so cached mesh/Part/Sketch values exist.
    #[allow(dead_code)] // Planned typed-input path; scheduler dispatch will consume it.
    pub(crate) fn collect_node_inputs(&mut self, node: &Node) -> crate::node_task::NodeInputs {
        use crate::node_task::{NodeInputs, NodeOutput};
        let Some(descriptor) = nodecraft_node_contract::descriptor(&node.node_type) else {
            return NodeInputs::new();
        };
        let ports: Vec<&'static str> = descriptor.inputs.iter().map(|port| port.name).collect();
        let mut inputs = NodeInputs::new();
        for port in ports {
            let Some(link) = self.index.first_incoming(&node.id, port) else {
                continue;
            };
            let source = link.from.clone();
            let value = if let Some(shape) = self.breps.get(&source) {
                Some(NodeOutput::Shape(nodecraft_solidcore::SolidBody::from_arc(shape.clone())))
            } else if let Some(part) = self.parts.get(&source) {
                Some(NodeOutput::Part(part.clone()))
            } else if let Some(sketch) = self.sketches.get(&source) {
                Some(NodeOutput::Sketch(sketch.clone()))
            } else {
                self.objects
                    .get(&source)
                    .cloned()
                    .map(|mesh| NodeOutput::Mesh(std::sync::Arc::new(mesh)))
            };
            if let Some(value) = value {
                inputs.insert(port, value);
            }
        }
        inputs
    }

    pub(crate) fn emit_progress(&mut self, node_id: &str, phase: ProgressPhase) {
        if !self.request.progress {
            return;
        }
        let Some(callback) = self.progress.as_mut() else {
            return;
        };
        callback(ProgressEvent {
            request_id: self.request.request_id,
            tab_id: self.request.tab_id.clone(),
            graph_revision: self.request.graph_revision.clone(),
            node_id: node_id.to_string(),
            phase,
        });
    }

    /// Exact Part for part-shaped chains. This is the first normal-evaluation
    /// path that consumes and returns Part values instead of meshes.
    /// Collect upstream ancestor node IDs of `node_id` in earliest-to-latest
    /// topological order. Used to seed provenance on newly generated bodies
    /// (such as `Pipe`, `Sweep`, `Extrude`, `Revolve`, `Loft`) so upstream
    /// `Spline`, `Sketch`, `Helix`, `Plane`, and any `Transform`/`Pattern`
    /// applied to them appear in the body's provenance chain.
    fn upstream_provenance(&self, node_id: &str) -> Vec<String> {
        fn visit<'a>(
            index: &RequestIndex<'a>,
            data_ancestors: &HashMap<String, Vec<String>>,
            curr: &'a str,
            visited: &mut HashSet<&'a str>,
            out: &mut Vec<String>,
        ) {
            if !visited.insert(curr) {
                return;
            }
            for link in index.incoming(curr) {
                let from = link.from.as_str();
                visit(index, data_ancestors, from, visited, out);
                if let Some(ancestors) = data_ancestors.get(from) {
                    for ancestor in ancestors {
                        crate::push_provenance(out, ancestor);
                    }
                }
                crate::push_provenance(out, from);
            }
        }
        let mut visited = HashSet::new();
        let mut out = Vec::new();
        visit(&self.index, &self.data_ancestors, node_id, &mut visited, &mut out);
        out
    }

    /// Tag every body in `part` with `node_id`'s source seed (when newly
    /// created) and provenance. Freshly generated bodies (`provenance.is_empty()`)
    /// are seeded with `node_id`'s upstream graph ancestors first so non-body
    /// inputs (Spline, Sketch, Helix, Plane, Transform, etc.) and upstream
    /// Maths/List/Parameters nodes are included in earliest-to-latest order.
    fn stamp_part_provenance(&mut self, node_id: &str, part: &mut Part) {
        let node_source = self.memoized_content_seed(node_id);
        let mut upstream: Option<Vec<String>> = None;
        let data_ancestors = self.data_ancestors.get(node_id).cloned();
        // New bodies that share one B-rep are copies of one geometry (a blended pattern), so
        // they get one key and stay instances for the display.
        let mut first_with: HashMap<*const nodecraft_solidcore::Brep, u32> = HashMap::new();
        for (index, body) in part.bodies.iter_mut().enumerate() {
            if body.source.is_none() {
                body.source = Some(node_source);
                body.source_body =
                    *first_with.entry(std::ptr::from_ref(body.body.brep())).or_insert(index as u32);
            }
            if body.provenance.is_empty() {
                let ancestors = upstream.get_or_insert_with(|| self.upstream_provenance(node_id));
                for ancestor in ancestors {
                    crate::push_provenance(&mut body.provenance, ancestor);
                }
            }
            if let Some(ancestors) = &data_ancestors {
                for ancestor in ancestors {
                    crate::push_provenance(&mut body.provenance, ancestor);
                }
            }
            body.stamp_node(node_id);
        }
    }

    pub(crate) fn evaluate_part(&mut self, start: &str) -> Result<Arc<Part>, String> {
        if let Some(part) = self.parts.get(start) {
            return Ok(part.clone());
        }
        if self.part_visiting.iter().any(|id| id == start) {
            return Err("Part cycle detected".into());
        }
        let node = self.index.node(start).cloned().ok_or("Part node missing")?;
        if node.suppressed {
            // A suppressed node is a pass-through: publish its source's Part
            // under this node's id as well. Every consumer (display
            // breakpoint, picking and validation) looks a target
            // up by id, so returning the source Part without registering it
            // here would make the suppressed target look empty.
            let part = suppression_source(&node, &self.index)
                .map(|source| self.evaluate_part(&source))
                .unwrap_or_else(|| Ok(std::sync::Arc::new(Part::empty())))?;
            self.parts.insert(start.to_owned(), part.clone());
            return Ok(part);
        }
        let cache_key = self.node_cache_key(&node);
        let cache_is_fresh = node_cache_is_fresh(&node);
        if !self.bypass_cache
            && cache_is_fresh
            && let Some(part) = self.cache.part(&cache_key)
        {
            self.cache.note_part_hit();
            self.cache_hits += 1;
            self.part_cache_hits += 1;
            self.parts.insert(start.to_owned(), part.clone());
            if let Some(warnings) = self.cache.warnings(&cache_key) {
                self.warnings.insert(start.to_owned(), warnings);
            }
            return Ok(part);
        }
        if self.prewarmed.contains(start)
            && let Some(brep) = self.breps.get(start).cloned()
        {
            let node_source = self.memoized_content_seed(&node.id);
            let mut part = Part::from_arc(brep).tagged(node_source);
            self.stamp_part_provenance(&node.id, &mut part);
            let part = Arc::new(part);
            self.parts.insert(start.to_owned(), part.clone());
            self.cache.insert_part(cache_key, part.clone());
            return Ok(part);
        }
        self.part_visiting.push(start.to_owned());
        let result = (|| -> Result<Part, String> {
            if let Some(error) = crate::dataflow::unresolved_input(&node) {
                return Err(error.to_owned());
            }
            if crate::nodes::find(&node.node_type).is_some() {
                let builtin = crate::nodes::find(&node.node_type).expect("registered node");
                return builtin.evaluate(
                    crate::nodes::NodeView::from(&node),
                    &mut crate::nodes::EnginePartEval::new(self, &node),
                );
            }
            match node.node_type.as_str() {
                "groupinput" => Ok(Part::empty()),
                "groupoutput" => {
                    let link = self
                        .index
                        .first_incoming(&node.id, "shape")
                        .ok_or("Group output has no connected input")?;
                    self.evaluate_part(&link.from).map(|part| part.as_ref().clone())
                }
                other => Err(format!("exact Part evaluation does not support {other:?}")),
            }
        })();
        self.part_visiting.pop();
        if let Ok(part) = &result {
            let mut part = part.clone();
            // Newly generated bodies inherit this node's content key and its
            // upstream non-body provenance (e.g. Plane -> Sketch -> Transform ->
            // Pipe); bodies passed through from an upstream Part keep their
            // producing key and existing provenance chain.
            self.stamp_part_provenance(&node.id, &mut part);
            let part = Arc::new(part);
            self.parts.insert(start.to_owned(), part.clone());
            if let Some(warnings) = self.warnings.get(start) {
                self.cache.insert_warnings(cache_key.clone(), warnings.clone());
            }
            self.cache.insert_part(cache_key, part.clone());
            result.map(|_| part)
        } else if let Err(error) = result {
            if !crate::kernel_pool::current_revision_token().is_cancelled() {
                self.errors.insert(start.to_owned(), error);
            }
            if let Some(source) = bypass_source(&node, &self.index)
                && let Ok(part) = self.evaluate_part(&source)
            {
                self.bypassed.insert(start.to_owned());
                let part = Arc::new(part.as_ref().clone());
                self.parts.insert(start.to_owned(), part.clone());
                return Ok(part);
            }
            Err(self.errors.get(start).cloned().unwrap_or_else(|| "Part evaluation failed".into()))
        } else {
            unreachable!()
        }
    }
}

/// Whether the mode of a Boolean can be read before it is evaluated: a wire may still set it, or
/// have failed to.
fn values_are_final(index: &RequestIndex<'_>, node: &Node) -> bool {
    !index.is_late(&node.id) && crate::dataflow::unresolved_input(node).is_none()
}

/// Whether `id` is a Union node this evaluation may fold into its parent: an unrequested
/// `boolean`/`fuse` with `union` mode whose only reader is `parent`.
fn fusable_union(index: &RequestIndex<'_>, id: &str, parent: &str) -> bool {
    if index.targets().iter().any(|target| target == id) {
        return false;
    }
    if index.mesh_targets().is_some_and(|targets| targets.iter().any(|target| target == id)) {
        return false;
    }
    let Some(node) = index.node(id) else {
        return false;
    };
    if node.suppressed || !matches!(node.node_type.as_str(), "boolean" | "fuse") {
        return false;
    }
    if !values_are_final(index, node) {
        return false;
    }
    if index.outgoing(id).count() != 1 {
        return false;
    }
    if !index.outgoing(id).any(|link| link.to == parent) {
        return false;
    }
    matches!(crate::boolean_mode(&node.values), Ok((scx_boolean::BooleanOp::Union, false)))
}

/// The leaf operands of a run of Union nodes ending at `start`, in the order a node-by-node
/// chain would apply them (A's leaves then B's). `None` when `start` is a leaf.
fn union_leaves(index: &RequestIndex<'_>, start: &str, parent: &str) -> Option<Vec<String>> {
    if !fusable_union(index, start, parent) {
        return None;
    }
    let a = index.first_incoming(start, "a")?.from.clone();
    let b = index.first_incoming(start, "b")?.from.clone();
    let mut leaves = Vec::new();
    leaves.extend(union_leaves(index, &a, start).unwrap_or_else(|| vec![a]));
    leaves.extend(union_leaves(index, &b, start).unwrap_or_else(|| vec![b]));
    Some(leaves)
}

/// Every Union node folded into a Union above it, so the exact loop does not evaluate it
/// separately before the top of its run has had the chance to fuse it.
pub(crate) fn union_run_intermediates(
    index: &RequestIndex<'_>,
) -> std::collections::HashSet<String> {
    let mut folded = std::collections::HashSet::new();
    for node in index.nodes() {
        if node.suppressed
            || !matches!(node.node_type.as_str(), "boolean" | "fuse")
            || index.targets().iter().any(|target| target == &node.id)
            || index
                .mesh_targets()
                .is_some_and(|targets| targets.iter().any(|target| target == &node.id))
        {
            continue;
        }
        if !matches!(crate::boolean_mode(&node.values), Ok((scx_boolean::BooleanOp::Union, false)))
        {
            continue;
        }
        let mut readers = index.outgoing(&node.id);
        let Some(reader) = readers.next() else { continue };
        if readers.next().is_some() {
            continue;
        }
        let parent_id = reader.to.clone();
        let Some(parent) = index.node(&parent_id) else {
            continue;
        };
        if parent.suppressed
            || !matches!(parent.node_type.as_str(), "boolean" | "fuse")
            || !matches!(
                crate::boolean_mode(&parent.values),
                Ok((scx_boolean::BooleanOp::Union, false))
            )
        {
            continue;
        }
        if !values_are_final(index, node) || !values_are_final(index, parent) {
            continue;
        }
        // The parent must take this node on A or B and have both operands: a Union missing an
        // operand is a pass-through and folding changes what it means.
        let has_a = index.first_incoming(&parent_id, "a").is_some();
        let has_b = index.first_incoming(&parent_id, "b").is_some();
        let on_operand = index
            .outgoing(&node.id)
            .any(|link| link.to == parent_id && (link.input == "a" || link.input == "b"));
        if has_a && has_b && on_operand {
            folded.insert(node.id.clone());
        }
    }
    folded
}

/// The leaves of a Union run that may replace `parent`'s node-by-node chain with one
/// `union_all`, or `None` when there is nothing to fuse (fewer than three leaves, or a leaf is
/// itself the parent's only operand). Requested intermediates stay computable: they are in
/// `request.targets` and are never folded away.
pub(crate) fn fused_union_leaves(
    index: &RequestIndex<'_>,
    parent: &str,
    a: &str,
    b: &str,
) -> Option<Vec<String>> {
    if index.is_late(parent) {
        return None;
    }
    let mut leaves = Vec::new();
    leaves.extend(union_leaves(index, a, parent).unwrap_or_else(|| vec![a.to_owned()]));
    leaves.extend(union_leaves(index, b, parent).unwrap_or_else(|| vec![b.to_owned()]));
    (leaves.len() >= 3).then_some(leaves)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn multi_pipe_request() -> Request {
        // 4 independent 3D spline -> pipe runners (V8 bank manifold topology) merged via combine.
        let mut nodes = Vec::new();
        let mut connections = Vec::new();
        for i in 0..4 {
            let y = (i as f64) * 40.0;
            let spline_id = format!("s{i}");
            let pipe_id = format!("p{i}");
            nodes.push(serde_json::json!({
                "id": spline_id,
                "type": "spline",
                "values": {
                    "points": [
                        {"x": 0.0, "y": y, "z": 0.0},
                        {"x": 30.0, "y": y + 10.0, "z": 20.0},
                        {"x": 70.0, "y": y + 5.0, "z": 45.0},
                        {"x": 100.0, "y": y, "z": 60.0}
                    ],
                    "degree": 3,
                    "control": false,
                    "periodic": false
                }
            }));
            nodes.push(serde_json::json!({
                "id": pipe_id,
                "type": "pipe",
                "values": {
                    "diameter": 12.0 + (i as f64),
                    "wallThickness": 0.0,
                    "endScale": 1.0
                }
            }));
            connections.push(serde_json::json!({
                "from": spline_id, "to": pipe_id, "in": "path", "out": "shape"
            }));
            connections.push(serde_json::json!({
                "from": pipe_id, "to": "manifold", "in": "shape", "out": "shape"
            }));
        }
        nodes.push(serde_json::json!({
            "id": "manifold",
            "type": "combine",
            "values": {}
        }));
        serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["manifold", "p0", "p1", "p2", "p3"],
            "meshTargets": [],
            "nodes": nodes,
            "connections": connections
        }))
        .expect("multi-pipe request")
    }

    #[test]
    fn parallel_multi_pipe_dag_matches_serial_and_uses_multiple_workers() {
        let request = multi_pipe_request();
        let evaluation_order = evaluation_order_for_targets(&request);

        // Run parallel DAG directly on Eval to observe worker threads.
        let mut parallel_eval = Eval::new(&request, None);
        let ran_parallel = parallel_eval.try_evaluate_exact_parallel(&evaluation_order);
        let pool_workers = crate::kernel_pool::shared_pool().workers();
        if pool_workers > 1 {
            assert!(ran_parallel, "4-branch pipe DAG must dispatch in parallel");
            assert!(
                parallel_eval.parallel_worker_threads.len() >= 2,
                "expected multiple KernelPool workers to run 4 independent pipe branches, got {:?}",
                parallel_eval.parallel_worker_threads.len(),
            );
        }
        assert!(parallel_eval.errors.is_empty(), "parallel errors: {:?}", parallel_eval.errors);

        // Compare exact volume of every pipe against serial evaluation.
        let mut serial_eval = Eval::new(&request, None);
        for id in &evaluation_order {
            serial_eval.evaluate_part_only(id);
        }
        assert!(serial_eval.errors.is_empty(), "serial errors: {:?}", serial_eval.errors);

        for i in 0..4 {
            let id = format!("p{i}");
            let par_part = parallel_eval.parts.get(&id).expect("parallel pipe part");
            let ser_part = serial_eval.parts.get(&id).expect("serial pipe part");
            assert_eq!(par_part.bodies.len(), 1);
            assert_eq!(ser_part.bodies.len(), 1);
            let par_vol = par_part.bodies[0].body.volume().expect("parallel volume");
            let ser_vol = ser_part.bodies[0].body.volume().expect("serial volume");
            assert!(
                (par_vol - ser_vol).abs() < 1.0e-3,
                "{id} volume mismatch: parallel={par_vol}, serial={ser_vol}"
            );
        }
        let par_manifold = parallel_eval.parts.get("manifold").expect("parallel manifold");
        assert_eq!(par_manifold.bodies.len(), 4);
    }

    #[test]
    fn unkeyed_nodes_do_not_hit_stale_cache_when_values_change() {
        let req1: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["b"],
            "meshTargets": [],
            "nodes": [
                {"id": "b", "type": "primitive", "values": {"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0}}
            ],
            "connections": []
        }))
        .expect("req1");
        let out1 = crate::evaluate_exact(req1, crate::EngineCache::new(), None);
        let vol1 = nodecraft_layers::kernel_volume(&out1.exact_parts["b"].bodies[0].brep).unwrap();
        assert!((vol1 - 1000.0).abs() < 1.0e-3, "vol1={vol1}");

        // Same node id, cache still None, length changed to 20 -> must NOT hit stale cache.
        let req2: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2,
            "targets": ["b"],
            "meshTargets": [],
            "nodes": [
                {"id": "b", "type": "primitive", "values": {"primitiveType": "box", "length": 20.0, "width": 10.0, "height": 10.0}}
            ],
            "connections": []
        }))
        .expect("req2");
        let out2 = crate::evaluate_exact(req2, out1.cache, None);
        let vol2 = nodecraft_layers::kernel_volume(&out2.exact_parts["b"].bodies[0].brep).unwrap();
        assert!((vol2 - 2000.0).abs() < 1.0e-3, "stale cache returned vol2={vol2}");
    }
}
