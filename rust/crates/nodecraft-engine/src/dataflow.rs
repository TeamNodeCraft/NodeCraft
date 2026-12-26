//! Values that wires carry into fields and data nodes.
//!
//! [`Dataflow::take`] moves the data nodes (Maths, lists, Parameters) and their wires out of the
//! request, so geometry evaluators only see geometry. Most values depend on nothing else and are
//! written into the fields they drive before evaluation starts.
//!
//! A value measured on a geometry node (a volume, a distance) exists only once that node is
//! evaluated, so its readers are late:
//!
//! - the request gets a [`MEASURED_INPUT`] connection from the measured node to the reader, and
//!   every walk that orders the graph follows it like any other connection;
//! - [`Eval::bind_measured_inputs`] writes the value into the reader just before it is evaluated.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use nodecraft_node_contract::{is_realtime_animation_node, scalar_field};
use nodecraft_protocol::{Connection, Node, Request};

use crate::Eval;
use crate::cache::node_cache_is_fresh;
use crate::data_eval::{
    DataConnectionRef, DataEvaluator, DataNodeRef, DataValue, ExternalOutputs, WireKind,
    computes_values, data_evaluator, geometry_output, is_data_node, missing_value,
    populate_boundaries, wire_kind, wired_field_value,
};
use crate::nodes::DataOutputs;

/// Input name of a connection that only orders a measured node before a reader of its value.
/// [`crate::RequestIndex`] keeps it apart from the geometry inputs.
pub(crate) const MEASURED_INPUT: &str = "#measured";

/// Key in a node's values that holds the error of a wire without a usable value. It is part of
/// the values, so every cache key and worker copy of the node has it.
const UNRESOLVED_INPUT: &str = "#unresolvedInput";

/// Why `node` cannot be evaluated, when a wire into one of its fields has no usable value.
pub(crate) fn unresolved_input(node: &Node) -> Option<&str> {
    node.values.get(UNRESOLVED_INPUT)?.as_str()
}

/// A wire that sets a field.
struct FieldWire {
    from: String,
    out: String,
    input: String,
    /// Set when the wire can never have a value.
    missing: Option<String>,
}

/// The dataflow part of one request.
#[derive(Default)]
pub(crate) struct Dataflow {
    /// Data nodes, and copies of the scripts that may give values.
    nodes: Vec<Node>,
    /// The wires those nodes read.
    wires: Vec<Connection>,
    /// Why an output read by one of those wires can never have a value.
    missing: HashMap<(String, String), String>,
    /// Data nodes that would read their own result through a measurement.
    refused: BTreeMap<String, String>,
    /// Data nodes that need a measured value.
    late_nodes: HashSet<String>,
    /// Wires of the fields whose values are known before evaluation, by reader.
    fields: HashMap<String, Vec<FieldWire>>,
    /// Wires of the readers that need a measured value.
    late_fields: HashMap<String, Vec<FieldWire>>,
    /// The measured nodes behind each late reader and late data node.
    sources: HashMap<String, Vec<String>>,
    /// The late readers and every geometry node below them, with their final values and cache
    /// key once these are known.
    bound: HashMap<String, OnceLock<Node>>,
    /// Upstream nodes that reach a geometry node through values, earliest first.
    pub(crate) ancestors: HashMap<String, Vec<String>>,
}

impl Dataflow {
    /// Take the dataflow out of `request`. A request without values on its wires is left as it is.
    pub(crate) fn take(request: &mut Request) -> Self {
        let refs: Vec<DataNodeRef<'_>> = request.nodes.iter().map(node_ref).collect();
        let mut by_id: HashMap<&str, &DataNodeRef<'_>> = HashMap::with_capacity(refs.len());
        for node in &refs {
            by_id.entry(node.id).or_insert(node);
        }
        let kinds: Vec<WireKind> = request
            .connections
            .iter()
            .map(|wire| match (by_id.get(wire.from.as_str()), by_id.get(wire.to.as_str())) {
                (Some(source), Some(reader)) => wire_kind(source, &wire.out, reader, &wire.input),
                _ => WireKind::Geometry,
            })
            .collect();
        let value_nodes: HashSet<&str> =
            refs.iter().filter(|node| computes_values(node)).map(|node| node.id).collect();
        if value_nodes.is_empty() && kinds.iter().all(|kind| *kind == WireKind::Geometry) {
            return Self::default();
        }

        let mut flow = Self {
            ancestors: value_ancestors(&request.connections, &kinds, &by_id),
            ..Self::default()
        };
        let cycles = measured_cycles(&request.connections, &kinds);
        for (&wire, cycle) in &cycles {
            let reader = request.connections[wire].to.as_str();
            if value_nodes.contains(reader) {
                flow.refused.entry(reader.to_owned()).or_insert_with(|| cycle.clone());
            }
        }

        // Everything a measured value reaches through data nodes is late.
        let mut value_readers: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut value_sources: HashMap<&str, Vec<(&str, bool)>> = HashMap::new();
        let mut queue: VecDeque<&str> = VecDeque::new();
        for (index, (wire, kind)) in request.connections.iter().zip(&kinds).enumerate() {
            let (from, to) = (wire.from.as_str(), wire.to.as_str());
            let measured = *kind == WireKind::Measured && !cycles.contains_key(&index);
            if !measured && *kind != WireKind::Value {
                continue;
            }
            value_sources.entry(to).or_default().push((from, measured));
            if value_nodes.contains(to) && !flow.refused.contains_key(to) {
                if measured {
                    queue.push_back(to);
                } else {
                    value_readers.entry(from).or_default().push(to);
                }
            }
        }
        while let Some(id) = queue.pop_front() {
            if flow.late_nodes.insert(id.to_owned()) {
                queue.extend(value_readers.get(id).into_iter().flatten());
            }
        }

        let sources_of = |id: &str, late: &HashSet<String>| {
            let mut found = Vec::new();
            let mut seen = HashSet::from([id.to_owned()]);
            let mut stack = vec![id.to_owned()];
            while let Some(id) = stack.pop() {
                for &(from, measured) in value_sources.get(id.as_str()).into_iter().flatten() {
                    if measured {
                        if !found.iter().any(|source| source == from) {
                            found.push(from.to_owned());
                        }
                    } else if late.contains(from) && seen.insert(from.to_owned()) {
                        stack.push(from.to_owned());
                    }
                }
            }
            found
        };
        for (index, (wire, kind)) in request.connections.iter().zip(&kinds).enumerate() {
            let Some(reader) = by_id.get(wire.to.as_str()) else { continue };
            if value_nodes.contains(reader.id) && *kind != WireKind::Geometry {
                flow.wires.push(wire.clone());
                if let WireKind::Missing(cause) = kind {
                    flow.missing.insert((wire.from.clone(), wire.out.clone()), cause.clone());
                }
            }
            if is_data_node(reader.node_type) {
                continue;
            }
            let cycle = cycles.get(&index);
            let (late, missing) = match kind {
                WireKind::Geometry => continue,
                WireKind::Value => (flow.late_nodes.contains(&wire.from), None),
                WireKind::Measured => (cycle.is_none(), cycle.cloned()),
                WireKind::Missing(cause) => (false, Some(cause.clone())),
            };
            let fields = if late { &mut flow.late_fields } else { &mut flow.fields };
            fields.entry(wire.to.clone()).or_default().push(FieldWire {
                from: wire.from.clone(),
                out: wire.out.clone(),
                input: wire.input.clone(),
                missing,
            });
        }
        for id in flow.late_fields.keys().chain(&flow.late_nodes) {
            flow.sources.entry(id.clone()).or_insert_with(|| sources_of(id, &flow.late_nodes));
        }

        let boundaries = populate_boundaries(&refs, &connection_refs(&request.connections));
        let removed: HashSet<String> =
            refs.iter().filter(|node| is_data_node(node.node_type)).map(|n| n.id.into()).collect();
        let value_nodes: HashSet<String> = value_nodes.into_iter().map(str::to_owned).collect();
        flow.nodes =
            request.nodes.iter().filter(|node| value_nodes.contains(&node.id)).cloned().collect();
        for node in &mut flow.nodes {
            if let Some(values) = boundaries.get(&node.id) {
                node.values = values.clone();
            }
        }
        // A wire from a script stays: the script is a geometry node too.
        let mut kinds = kinds.into_iter();
        request.connections.retain(|wire| {
            let value =
                matches!(kinds.next(), Some(WireKind::Measured | WireKind::Missing(_)) | None);
            !value && !removed.contains(&wire.from) && !removed.contains(&wire.to)
        });
        request.nodes.retain(|node| !removed.contains(&node.id));
        flow.order_after_measured(request);
        flow
    }

    /// Put the measured nodes before the nodes that read their values, and find what depends on
    /// those readers.
    fn order_after_measured(&mut self, request: &mut Request) {
        let mut below: HashMap<&str, Vec<&str>> = HashMap::new();
        for wire in &request.connections {
            below.entry(wire.from.as_str()).or_default().push(wire.to.as_str());
        }
        let mut stack: Vec<&str> = self.late_fields.keys().map(String::as_str).collect();
        while let Some(id) = stack.pop() {
            if !self.bound.contains_key(id) {
                self.bound.insert(id.to_owned(), OnceLock::new());
                stack.extend(below.get(id).into_iter().flatten());
            }
        }
        let mut readers: Vec<&String> = self.late_fields.keys().collect();
        readers.sort();
        for reader in readers {
            request.connections.extend(self.sources[reader].iter().map(|source| Connection {
                from: source.clone(),
                to: reader.clone(),
                input: MEASURED_INPUT.to_owned(),
                out: String::new(),
            }));
        }
        // A requested data node is not in the request any more; its measured nodes stand for it.
        let wanted: Vec<String> = request
            .targets
            .iter()
            .filter(|target| self.late_nodes.contains(*target))
            .flat_map(|target| self.sources[target].iter().cloned())
            .collect();
        for source in wanted {
            if !request.targets.contains(&source) {
                request.targets.push(source);
            }
        }
    }

    pub(crate) fn evaluator(&self) -> DataEvaluator<'_> {
        let nodes: Vec<DataNodeRef<'_>> = self.nodes.iter().map(node_ref).collect();
        data_evaluator(&nodes, &connection_refs(&self.wires))
    }

    /// Evaluate the data nodes that need no measured value, and write their values into the fields
    /// they drive.
    pub(crate) fn resolve_fields(&self, request: &mut Request, data: &mut DataEvaluator<'_>) {
        for (id, cycle) in &self.refused {
            data.refuse(id, cycle);
        }
        let external = self.outputs(None);
        for node in &self.nodes {
            if !self.late_nodes.contains(&node.id) {
                data.evaluate(&node.id, &external);
            }
        }
        for node in &mut request.nodes {
            if let Some(wires) = self.fields.get(&node.id) {
                set_fields(node, wires, data, &external);
            }
        }
    }

    /// Answers for the outputs that are not data nodes.
    fn outputs<'e>(
        &'e self,
        measured: Option<&'e HashMap<String, Result<Arc<DataOutputs>, String>>>,
    ) -> impl Fn(&str, &str) -> Option<Result<DataValue, String>> + 'e {
        move |from, out| {
            if let Some(cause) = self.missing.get(&(from.to_owned(), out.to_owned())) {
                return Some(Err(cause.clone()));
            }
            Some(match measured?.get(from)? {
                Ok(outputs) => outputs
                    .get(out)
                    .cloned()
                    .ok_or_else(|| format!("{from} has no {out} for this geometry")),
                Err(cause) => Err(cause.clone()),
            })
        }
    }

    /// The node as it is evaluated, once its measured values are known.
    pub(crate) fn bound(&self, id: &str) -> Option<&Node> {
        self.bound.get(id)?.get()
    }

    /// Whether a wire carries a value that only an evaluated node has.
    pub(crate) fn reads_measurements(&self) -> bool {
        !self.sources.is_empty()
    }

    /// Whether fields of `id` get their values only during evaluation.
    pub(crate) fn is_late(&self, id: &str) -> bool {
        self.late_fields.contains_key(id)
    }

    /// Whether the values of `node` lack an input that a wire sets later, or failed to set.
    pub(crate) fn has_unset_inputs(&self, node: &Node) -> bool {
        self.is_late(&node.id) || unresolved_input(node).is_some()
    }
}

fn node_ref(node: &Node) -> DataNodeRef<'_> {
    DataNodeRef {
        id: &node.id,
        node_type: &node.node_type,
        values: &node.values,
        suppressed: node.suppressed,
    }
}

fn connection_refs(connections: &[Connection]) -> Vec<DataConnectionRef<'_>> {
    connections
        .iter()
        .map(|c| DataConnectionRef { from: &c.from, out: &c.out, to: &c.to, input: &c.input })
        .collect()
}

/// The upstream nodes of each geometry node that reach it through values: data nodes, and
/// everything a measured node was made from. Body provenance then traces through both.
///
/// Animation nodes are left out. The viewer moves every body whose provenance names one, and a
/// body that only takes a dimension from an animated solid does not move with it.
fn value_ancestors(
    connections: &[Connection],
    kinds: &[WireKind],
    by_id: &HashMap<&str, &DataNodeRef<'_>>,
) -> HashMap<String, Vec<String>> {
    let mut incoming: HashMap<&str, Vec<(&str, &WireKind)>> = HashMap::new();
    for (wire, kind) in connections.iter().zip(kinds) {
        incoming.entry(wire.to.as_str()).or_default().push((wire.from.as_str(), kind));
    }
    let is_data = |id: &str| by_id.get(id).is_some_and(|node| is_data_node(node.node_type));
    let is_animated =
        |id: &str| by_id.get(id).is_some_and(|node| is_realtime_animation_node(node.node_type));
    fn visit<'a>(
        id: &str,
        measured: bool,
        incoming: &HashMap<&str, Vec<(&'a str, &WireKind)>>,
        is_data: &dyn Fn(&str) -> bool,
        is_animated: &dyn Fn(&str) -> bool,
        seen: &mut HashSet<&'a str>,
        out: &mut Vec<String>,
    ) {
        for &(from, kind) in incoming.get(id).into_iter().flatten() {
            // A script that feeds a geometry node is upstream of it as geometry already.
            let value = match kind {
                WireKind::Measured => true,
                WireKind::Value => is_data(from) || is_data(id),
                WireKind::Geometry | WireKind::Missing(_) => is_data(from),
            };
            if !(measured || value) || !seen.insert(from) {
                continue;
            }
            visit(from, !is_data(from), incoming, is_data, is_animated, seen, out);
            if !is_animated(from) {
                crate::push_provenance(out, from);
            }
        }
    }
    by_id
        .keys()
        .filter(|id| incoming.contains_key(**id) && !is_data(id))
        .filter_map(|id| {
            let mut chain = Vec::new();
            let mut seen = HashSet::from([*id]);
            visit(id, false, &incoming, &is_data, &is_animated, &mut seen, &mut chain);
            (!chain.is_empty()).then(|| ((*id).to_owned(), chain))
        })
        .collect()
}

/// The measured wires that close a cycle, by position in `connections`, each with the error that
/// names the nodes on it.
fn measured_cycles(connections: &[Connection], kinds: &[WireKind]) -> HashMap<usize, String> {
    let measured = |index: &usize| kinds[*index] == WireKind::Measured;
    if !(0..connections.len()).any(|index| measured(&index)) {
        return HashMap::new();
    }
    // Drop everything that has no input left, over and over: what stays is on or below a cycle.
    let mut readers: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut inputs: HashMap<&str, usize> = HashMap::new();
    for wire in connections {
        readers.entry(wire.from.as_str()).or_default().push(wire.to.as_str());
        *inputs.entry(wire.to.as_str()).or_default() += 1;
        inputs.entry(wire.from.as_str()).or_default();
    }
    let mut ready: Vec<&str> =
        inputs.iter().filter(|(_, count)| **count == 0).map(|(id, _)| *id).collect();
    while let Some(id) = ready.pop() {
        inputs.remove(id);
        for reader in readers.get(id).into_iter().flatten() {
            if let Some(count) = inputs.get_mut(reader) {
                *count -= 1;
                if *count == 0 {
                    ready.push(reader);
                }
            }
        }
    }
    let mut cycles = HashMap::new();
    for index in (0..connections.len()).filter(measured) {
        let (source, reader) = (connections[index].from.as_str(), connections[index].to.as_str());
        if !inputs.contains_key(source) {
            continue;
        }
        // The shortest way from the reader back to the measured node.
        let mut reached_from: HashMap<&str, &str> = HashMap::from([(reader, reader)]);
        let mut queue = VecDeque::from([reader]);
        while let Some(id) = queue.pop_front() {
            if id == source {
                break;
            }
            for next in readers.get(id).into_iter().flatten() {
                if !reached_from.contains_key(next) {
                    reached_from.insert(next, id);
                    queue.push_back(next);
                }
            }
        }
        if !reached_from.contains_key(source) {
            continue;
        }
        let mut path = vec![source];
        while path[path.len() - 1] != reader {
            path.push(reached_from[path[path.len() - 1]]);
        }
        path.push(source);
        path.reverse();
        cycles.insert(index, format!("cycle through data wires: {}", path.join(" -> ")));
    }
    cycles
}

/// Write the values on `wires` into the fields of `node`, and into its cache key: the caller's key
/// covers the graph, not what a wire turned out to carry. A wire without a usable value leaves its
/// error on the node instead.
fn set_fields(
    node: &mut Node,
    wires: &[FieldWire],
    data: &mut DataEvaluator<'_>,
    external: &ExternalOutputs<'_>,
) {
    let mut fields = BTreeMap::new();
    for wire in wires {
        let FieldWire { from, out, input, missing } = wire;
        // An expression on the same field is evaluated last and wins.
        if node.expressions.contains_key(input) {
            continue;
        }
        let value = match missing {
            Some(cause) => Some(Err(cause.clone())),
            None => data.value(from, out, external),
        };
        let value = match value {
            Some(Ok(value)) => wired_field_value(&node.node_type, &node.values, input, value),
            Some(Err(cause)) => Err(missing_value(input, from, out, &cause)),
            None if scalar_field(&node.node_type, &node.values, input).is_some() => {
                Err(missing_value(input, from, out, &geometry_output(from)))
            }
            None => continue,
        };
        match value {
            Ok(value) => {
                fields.insert(input.clone(), field_json(&value));
            }
            Err(error) => {
                fields.entry(UNRESOLVED_INPUT.to_owned()).or_insert(error.into());
            }
        }
    }
    if fields.is_empty() {
        return;
    }
    fold_into_key(node, "data", &serde_json::to_string(&fields).unwrap_or_default());
    let mut values = match &node.values {
        serde_json::Value::Object(map) => map.clone(),
        _ => serde_json::Map::new(),
    };
    values.extend(fields);
    node.values = serde_json::Value::Object(values);
}

fn field_json(value: &DataValue) -> serde_json::Value {
    match value {
        DataValue::List(items) if items.len() == 1 => match value.as_number() {
            Some(number) => serde_json::json!(number),
            None => value.to_json(),
        },
        _ => value.to_json(),
    }
}

/// Extend the caller's cache key, if there is one, with content only the engine knows.
pub(crate) fn fold_into_key(node: &mut Node, label: &str, content: &str) {
    if let Some(key) = node.cache.as_mut().and_then(|cache| cache.key.as_mut()) {
        *key = format!("{key}#{label}:{:016x}", crate::fnv_seed(content));
    }
}

/// Measured values during one evaluation.
pub(crate) struct MeasuredInputs<'req> {
    flow: &'req Dataflow,
    data: DataEvaluator<'req>,
    /// Data outputs of the measured nodes read so far, or why a node has none.
    measured: HashMap<String, Result<Arc<DataOutputs>, String>>,
    binding: HashSet<String>,
}

impl<'req> MeasuredInputs<'req> {
    pub(crate) fn new(flow: &'req Dataflow, data: DataEvaluator<'req>) -> Self {
        Self { flow, data, measured: HashMap::new(), binding: HashSet::new() }
    }
}

impl Eval<'_, '_> {
    /// Give `id` its measured values. Every node it depends on must be evaluated.
    pub(crate) fn bind_measured_inputs(&mut self, id: &str) {
        let Some(inputs) = self.measured_inputs.as_mut() else { return };
        let flow = inputs.flow;
        let Some(slot) = flow.bound.get(id) else { return };
        if !inputs.binding.insert(id.to_owned()) {
            return;
        }
        let Some(mut node) = self.index.node(id).cloned() else { return };
        // The loop skips a Union folded into the one above it, so it is bound from here.
        let upstream: Vec<String> = self
            .index
            .incoming(id)
            .filter(|link| flow.bound.contains_key(&link.from))
            .map(|link| link.from.clone())
            .collect();
        for source in &upstream {
            self.bind_measured_inputs(source);
        }
        if let Some(wires) = flow.late_fields.get(id) {
            for source in &flow.sources[id] {
                self.read_outputs(source);
            }
            if let Some(MeasuredInputs { data, measured, .. }) = self.measured_inputs.as_mut() {
                set_fields(&mut node, wires, data, &flow.outputs(Some(measured)));
            }
        }
        // The caller's key of a node below a late reader does not know the measured value either.
        if !upstream.is_empty() {
            let seeds: Vec<String> = upstream
                .iter()
                .map(|source| format!("{:016x}", self.memoized_content_seed(source)))
                .collect();
            fold_into_key(&mut node, "measured", &seeds.join(" "));
        }
        let _ = slot.set(node);
    }

    fn read_outputs(&mut self, source: &str) {
        if self.measured_inputs.as_ref().is_none_or(|inputs| inputs.measured.contains_key(source)) {
            return;
        }
        let outputs = self.data_outputs(source);
        if let Some(inputs) = self.measured_inputs.as_mut() {
            inputs.measured.insert(source.to_owned(), outputs);
        }
    }

    /// The data output values of an evaluated node.
    fn data_outputs(&mut self, id: &str) -> Result<Arc<DataOutputs>, String> {
        let node = self.index.node(id).cloned().ok_or_else(|| format!("there is no node {id}"))?;
        if node.suppressed {
            return Err(format!("{id} is suppressed"));
        }
        let failed = |error: String| format!("{id} failed: {error}");
        if let Some(error) = self.errors.get(id) {
            return Err(failed(error.clone()));
        }
        let part = self.parts.get(id).cloned().ok_or_else(|| format!("{id} was not evaluated"))?;
        let key = self.node_cache_key(&node);
        if !self.bypass_cache
            && node_cache_is_fresh(&node)
            && let Some(outputs) = self.cache.data_outputs(&key)
        {
            return Ok(outputs);
        }
        let builtin = crate::nodes::find(&node.node_type)
            .ok_or_else(|| failed(format!("{} has no data outputs", node.node_type)))?;
        let outputs = builtin
            .data_outputs(
                crate::nodes::NodeView::from(&node),
                &part,
                &mut crate::nodes::EnginePartEval::new(self, &node),
            )
            .map_err(failed)?;
        let outputs = Arc::new(outputs);
        self.cache.insert_data_outputs(key, outputs.clone());
        Ok(outputs)
    }

    /// After the geometry pass: report what a wire without a value stopped, and evaluate the data
    /// nodes that end on a measured value without driving anything.
    pub(crate) fn finish_values(&mut self, evaluation_order: &[String]) {
        if crate::kernel_pool::current_revision_token().is_cancelled() {
            return;
        }
        for id in evaluation_order {
            self.bind_measured_inputs(id);
            if let Some(node) = self.index.node(id)
                && !node.suppressed
                && let Some(error) = unresolved_input(node)
            {
                self.errors.entry(id.clone()).or_insert_with(|| error.to_owned());
            }
        }
        let Some(flow) = self.measured_inputs.as_ref().map(|inputs| inputs.flow) else { return };
        let evaluated: HashSet<&str> = evaluation_order.iter().map(String::as_str).collect();
        for node in &flow.nodes {
            let Some(sources) = flow.sources.get(&node.id) else { continue };
            if !sources.iter().all(|source| evaluated.contains(source.as_str())) {
                continue;
            }
            for source in sources {
                self.read_outputs(source);
            }
            if let Some(MeasuredInputs { data, measured, .. }) = self.measured_inputs.as_mut() {
                data.evaluate(&node.id, &flow.outputs(Some(measured)));
            }
        }
        if let Some(inputs) = &self.measured_inputs {
            for (id, error) in &inputs.data.output().errors {
                self.errors.entry(id.clone()).or_insert_with(|| error.clone());
            }
        }
    }

    /// The measured values this evaluation read, by node, for the Inspector's data preview.
    pub(crate) fn measured_reports(&self) -> impl Iterator<Item = (&String, serde_json::Value)> {
        self.measured_inputs.iter().flat_map(|inputs| &inputs.measured).filter_map(
            |(id, outputs)| {
                let outputs = outputs.as_ref().ok()?;
                let ports = outputs.iter().map(|(port, value)| (port.clone(), value.to_json()));
                Some((id, serde_json::Value::Object(ports.collect())))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;
    use serde_json::{Value, json};

    use crate::{EngineCache, EngineOutput, evaluate, evaluate_exact};

    fn request(targets: &[&str], nodes: Vec<Value>, wires: &[(&str, &str, &str, &str)]) -> Request {
        let connections: Vec<Value> = wires
            .iter()
            .map(|(from, out, to, input)| json!({"from": from, "out": out, "to": to, "in": input}))
            .collect();
        serde_json::from_value(json!({
            "requestId": 1, "targets": targets, "meshTargets": [], "binaryMesh": false,
            "nodes": nodes, "connections": connections,
        }))
        .expect("request")
    }

    fn node(id: &str, node_type: &str, values: Value) -> Value {
        json!({"id": id, "type": node_type, "values": values})
    }

    fn keyed(mut node: Value, key: &str) -> Value {
        node["cache"] = json!({"key": key});
        node
    }

    fn box_node(id: &str, size: [f64; 3]) -> Value {
        node(
            id,
            "primitive",
            json!({"primitiveType": "box", "length": size[0], "width": size[1], "height": size[2]}),
        )
    }

    fn math(id: &str, expression: &str) -> Value {
        node(id, "math", json!({"expression": expression}))
    }

    fn run(request: Request) -> EngineOutput {
        evaluate_exact(request, EngineCache::new(), None)
    }

    #[track_caller]
    fn assert_clean(output: &EngineOutput) {
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
    }

    #[track_caller]
    fn size(output: &EngineOutput, id: &str) -> [f64; 3] {
        let part = output.exact_parts.get(id).unwrap_or_else(|| panic!("{id} has no exact part"));
        let breps = part.realized_breps().expect("realized bodies");
        assert_eq!(breps.len(), 1, "{id} body count");
        let (lo, hi) = breps[0].bounds().expect("bounds");
        [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]
    }

    #[track_caller]
    fn volume(output: &EngineOutput, id: &str) -> f64 {
        let part = output.exact_parts.get(id).unwrap_or_else(|| panic!("{id} has no exact part"));
        let breps = part.realized_breps().expect("realized bodies");
        breps.iter().map(|brep| nodecraft_layers::kernel_volume(brep).expect("volume")).sum()
    }

    #[track_caller]
    fn assert_size(output: &EngineOutput, id: &str, expected: [f64; 3]) {
        let actual = size(output, id);
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1.0e-3,
                "{id} is {actual:?}, expected {expected:?}"
            );
        }
    }

    #[track_caller]
    fn error<'a>(output: &'a EngineOutput, id: &str) -> &'a str {
        output.response.node_errors.get(id).unwrap_or_else(|| {
            panic!("{id} reported no error; errors: {:?}", output.response.node_errors)
        })
    }

    /// Box -> Measure -> Math -> Box -> Measure -> Math -> Box: 10*10*10 = 1000 mm3,
    /// / 50 = 20 mm; the 20 mm long second box, + 5 = 25 mm.
    fn deep_chain(prefix: &str) -> (Vec<Value>, Vec<[String; 4]>) {
        let id = |name: &str| format!("{prefix}{name}");
        let nodes = vec![
            box_node(&id("box1"), [10.0, 10.0, 10.0]),
            node(&id("m1"), "measure", json!({})),
            math(&id("f1"), "a / 50"),
            box_node(&id("box2"), [1.0, 10.0, 5.0]),
            node(&id("m2"), "measure", json!({})),
            math(&id("f2"), "a + 5"),
            box_node(&id("box3"), [1.0, 4.0, 4.0]),
        ];
        let wires = [
            ["box1", "shape", "m1", "shape"],
            ["m1", "volume", "f1", "a"],
            ["f1", "value", "box2", "length"],
            ["box2", "shape", "m2", "shape"],
            ["m2", "sizeX", "f2", "a"],
            ["f2", "value", "box3", "length"],
        ]
        .into_iter()
        .map(|[from, out, to, input]| [id(from), out.to_owned(), id(to), input.to_owned()])
        .collect();
        (nodes, wires)
    }

    fn deep_chain_request() -> Request {
        let (nodes, wires) = deep_chain("");
        let wires: Vec<_> = wires
            .iter()
            .map(|[from, out, to, input]| {
                (from.as_str(), out.as_str(), to.as_str(), input.as_str())
            })
            .collect();
        request(&["box3"], nodes, &wires)
    }

    #[test]
    fn measured_volume_drives_a_box_through_math() {
        let output = run(request(
            &["box2"],
            vec![
                box_node("box1", [20.0, 20.0, 10.0]),
                node("m", "measure", json!({})),
                math("f", "a / 50"),
                box_node("box2", [40.0, 10.0, 10.0]),
            ],
            &[
                ("box1", "shape", "m", "shape"),
                ("m", "volume", "f", "a"),
                ("f", "value", "box2", "length"),
            ],
        ));
        assert_clean(&output);
        assert_size(&output, "box2", [80.0, 10.0, 10.0]);
    }

    #[test]
    fn measured_volume_drives_a_box_length_directly() {
        let output = run(request(
            &["box2"],
            vec![
                box_node("box1", [10.0, 10.0, 1.0]),
                node("m", "measure", json!({})),
                box_node("box2", [40.0, 10.0, 10.0]),
            ],
            &[("box1", "shape", "m", "shape"), ("m", "volume", "box2", "length")],
        ));
        assert_clean(&output);
        assert_size(&output, "box2", [100.0, 10.0, 10.0]);
    }

    /// Along one 20 mm edge a radius of 3 removes (1 - pi/4) 3^2 * 20 mm3 and a chamfer of 3
    /// removes 3^2 / 2 * 20 mm3.
    #[test]
    fn measured_volume_drives_a_fillet_radius_and_a_chamfer_length() {
        for (kind, section) in
            [("fillet", 9.0 * (1.0 - std::f64::consts::FRAC_PI_4)), ("chamfer", 4.5)]
        {
            let output = run(request(
                &["blend"],
                vec![
                    box_node("small", [3.0, 1.0, 1.0]),
                    node("m", "measure", json!({})),
                    box_node("block", [20.0, 20.0, 20.0]),
                    node("blend", kind, json!({"length": 1.0, "edges": [{"ordinal": 0}]})),
                ],
                &[
                    ("small", "shape", "m", "shape"),
                    ("m", "volume", "blend", "length"),
                    ("block", "shape", "blend", "shape"),
                ],
            ));
            assert_clean(&output);
            let removed = 8000.0 - volume(&output, "blend");
            let expected = section * 20.0;
            assert!((removed - expected).abs() < 1.0e-3, "{kind}: removed {removed} of {expected}");
        }
    }

    /// The same wire from a Parameters node, which needs no measurement.
    #[test]
    fn a_parameter_drives_a_fillet_radius() {
        let output = run(request(
            &["blend"],
            vec![
                node("p", "parameters", json!({"entries": {"r": 3.0}})),
                box_node("block", [20.0, 20.0, 20.0]),
                node("blend", "fillet", json!({"length": 1.0, "edges": [{"ordinal": 0}]})),
            ],
            &[("p", "r", "blend", "length"), ("block", "shape", "blend", "shape")],
        ));
        assert_clean(&output);
        let removed = 8000.0 - volume(&output, "blend");
        let expected = 9.0 * (1.0 - std::f64::consts::FRAC_PI_4) * 20.0;
        assert!((removed - expected).abs() < 1.0e-3, "removed {removed} of {expected}");
    }

    #[test]
    fn measured_values_chain_through_several_solids() {
        let output = run(deep_chain_request());
        assert_clean(&output);
        assert_size(&output, "box2", [20.0, 10.0, 5.0]);
        assert_size(&output, "box3", [25.0, 4.0, 4.0]);
    }

    #[test]
    fn measured_values_chain_in_the_display_pass() {
        let mut display = deep_chain_request();
        display.mesh_targets = None;
        let output = evaluate(display, EngineCache::new(), None);
        assert_clean(&output);
        assert_size(&output, "box3", [25.0, 4.0, 4.0]);
        let mesh = &output.meshes.get("box3").expect("box3 mesh").mesh;
        let xs = mesh.vertices.iter().map(|vertex| vertex[0]);
        let width = xs.clone().fold(f32::MIN, f32::max) - xs.fold(f32::MAX, f32::min);
        assert!((width - 25.0).abs() < 1.0e-3, "mesh width {width}");
    }

    /// Eight independent chains, so the exact pass uses the ready-queue scheduler.
    #[test]
    fn measured_values_chain_in_the_parallel_scheduler() {
        let mut nodes = vec![node("all", "combine", json!({}))];
        let mut wires = Vec::new();
        for branch in 0..8 {
            let prefix = format!("b{branch}_");
            let (branch_nodes, branch_wires) = deep_chain(&prefix);
            nodes.extend(branch_nodes);
            wires.extend(branch_wires);
            wires.push([format!("{prefix}box3"), "shape".into(), "all".into(), "shape".into()]);
        }
        let wires: Vec<_> = wires
            .iter()
            .map(|[from, out, to, input]| {
                (from.as_str(), out.as_str(), to.as_str(), input.as_str())
            })
            .collect();
        let request = request(&["all"], nodes, &wires);
        assert!(crate::kernel_pool::shared_pool().workers() > 1);
        assert!(crate::workload::profile_request(&request).exact_dispatch_is_worthwhile());

        let output = run(request);
        assert_clean(&output);
        for branch in 0..8 {
            assert_size(&output, &format!("b{branch}_box3"), [25.0, 4.0, 4.0]);
        }
        let mut order = output.response.evaluation_order.clone();
        order.sort();
        let count = order.len();
        order.dedup();
        assert_eq!(count, order.len(), "a node was evaluated twice");
        assert_eq!(count, 8 * 5 + 1, "five solids and measures per branch, one combine");
    }

    /// A measured solid is evaluated once, also when every cache read is off.
    #[test]
    fn measured_geometry_is_evaluated_once() {
        for bypass in [false, true] {
            let mut request = deep_chain_request();
            request.bypass_cache = bypass;
            let mut order = run(request).response.evaluation_order;
            order.sort();
            assert_eq!(order, ["box1", "box2", "box3", "m1", "m2"], "bypass_cache {bypass}");
        }
        crate::request_index::test_counters::reset();
        run(deep_chain_request());
        assert_eq!(crate::request_index::test_counters::builds(), 1);
    }

    /// `box2` and `moved` keep the caller's keys while `box1` changes, as they do when the
    /// caller cannot know what a measurement will return.
    fn cached_chain(size: [f64; 3], box_key: &str, keys: bool) -> Request {
        let key = |value: Value, key: &str| if keys { keyed(value, key) } else { value };
        request(
            &["moved"],
            vec![
                key(box_node("box1", size), box_key),
                key(node("m", "measure", json!({})), &format!("m-{box_key}")),
                key(box_node("box2", [40.0, 10.0, 10.0]), "box2"),
                key(node("moved", "translate", json!({"x": 5.0})), "moved"),
            ],
            &[
                ("box1", "shape", "m", "shape"),
                ("m", "volume", "box2", "length"),
                ("box2", "shape", "moved", "shape"),
            ],
        )
    }

    #[test]
    fn a_changed_measurement_recomputes_its_readers_and_an_equal_one_reuses_them() {
        for keys in [true, false] {
            let first = evaluate_exact(
                cached_chain([10.0, 10.0, 1.0], "first", keys),
                EngineCache::new(),
                None,
            );
            assert_clean(&first);
            assert_size(&first, "moved", [100.0, 10.0, 10.0]);

            // 5 * 20 * 1 = 100 mm3 again: only the measured branch is new.
            let same =
                evaluate_exact(cached_chain([5.0, 20.0, 1.0], "same", keys), first.cache, None);
            assert_clean(&same);
            assert_eq!(same.response.evaluation_order, ["box1", "m"], "keys {keys}");
            assert_size(&same, "moved", [100.0, 10.0, 10.0]);

            let changed =
                evaluate_exact(cached_chain([5.0, 5.0, 2.0], "changed", keys), same.cache, None);
            assert_clean(&changed);
            assert_eq!(
                changed.response.evaluation_order,
                ["box1", "m", "box2", "moved"],
                "keys {keys}"
            );
            assert_size(&changed, "moved", [50.0, 10.0, 10.0]);

            // Everything is cached now, the measured values included.
            let again =
                evaluate_exact(cached_chain([5.0, 5.0, 2.0], "changed", keys), changed.cache, None);
            assert_clean(&again);
            assert!(again.response.evaluation_order.is_empty(), "keys {keys}");
            assert_size(&again, "moved", [50.0, 10.0, 10.0]);
        }
    }

    #[test]
    fn provenance_traces_a_measured_value_back_to_its_solid() {
        let output = run(request(
            &["box2"],
            vec![
                box_node("box1", [20.0, 20.0, 10.0]),
                node("m", "measure", json!({})),
                math("f", "a / 50"),
                math("unrelated", "1 + 1"),
                box_node("box2", [40.0, 10.0, 10.0]),
            ],
            &[
                ("box1", "shape", "m", "shape"),
                ("m", "volume", "f", "a"),
                ("f", "value", "box2", "length"),
            ],
        ));
        assert_clean(&output);
        let part = output.exact_parts.get("box2").expect("box2 part");
        assert_eq!(part.bodies[0].provenance, ["box1", "m", "f", "box2"]);
    }

    #[test]
    fn a_cycle_through_data_wires_is_an_error() {
        let output = run(request(
            &["box1"],
            vec![
                box_node("box1", [10.0, 10.0, 10.0]),
                node("m", "measure", json!({})),
                math("f", "a / 50"),
            ],
            &[
                ("box1", "shape", "m", "shape"),
                ("m", "volume", "f", "a"),
                ("f", "value", "box1", "length"),
            ],
        ));
        for id in ["box1", "f"] {
            let error = error(&output, id);
            assert!(error.contains("cycle"), "{id}: {error}");
            for member in ["box1", "m", "f"] {
                assert!(error.contains(member), "{id}: {error}");
            }
        }
        assert!(!output.exact_parts.contains_key("box1"), "no solid from an unresolved size");
    }

    /// A wired input without a value fails its reader and names the source and the port. It is
    /// never 0 and never the field's stored value.
    #[test]
    fn a_wired_value_that_does_not_exist_is_an_error_on_the_reader() {
        let mut suppressed = node("m", "measure", json!({}));
        suppressed["suppressed"] = json!(true);
        let measure = || node("m", "measure", json!({}));
        let cases = [
            ("failed source", measure(), "volume", false, "Measure has no shape input"),
            ("suppressed source", suppressed, "volume", true, "suppressed"),
            ("unknown port", measure(), "vol", true, "no output"),
        ];
        for (case, measure, port, shape_wired, reason) in cases {
            for through_math in [false, true] {
                let mut wires =
                    vec![("m", port, if through_math { "f" } else { "box2" }, "length")];
                if through_math {
                    wires[0].3 = "a";
                    wires.push(("f", "value", "box2", "length"));
                }
                if shape_wired {
                    wires.push(("box1", "shape", "m", "shape"));
                }
                let output = run(request(
                    &["box2"],
                    vec![
                        box_node("box1", [10.0, 10.0, 1.0]),
                        measure.clone(),
                        math("f", "a"),
                        box_node("box2", [40.0, 10.0, 10.0]),
                    ],
                    &wires,
                ));
                let message = error(&output, "box2");
                assert!(message.contains("length"), "{case}: {message}");
                assert!(!output.exact_parts.contains_key("box2"), "{case}: box2 used a default");
                let reader = error(&output, if through_math { "f" } else { "box2" });
                assert!(reader.contains(&format!("m.{port}")), "{case}: {reader}");
                assert!(reader.contains(reason), "{case}: {reader}");
            }
        }
    }

    /// Time, Wave and Keyframe values exist only during playback.
    #[test]
    fn an_animation_value_cannot_drive_a_solid() {
        for (kind, port) in [("time", "phase"), ("wave", "value"), ("keyframe", "value")] {
            let output = run(request(
                &["box"],
                vec![node("d", kind, json!({})), box_node("box", [40.0, 10.0, 10.0])],
                &[("d", port, "box", "length")],
            ));
            let message = error(&output, "box");
            assert!(message.contains(&format!("d.{port}")), "{message}");
            assert!(message.contains("animation"), "{message}");
        }
    }

    fn wired_length(source: Value, port: &str) -> EngineOutput {
        run(request(
            &["box"],
            vec![source, box_node("box", [40.0, 10.0, 10.0])],
            &[("s", port, "box", "length")],
        ))
    }

    #[test]
    fn a_scalar_field_rejects_everything_but_one_number() {
        let list = |items: &str| node("s", "valuelist", json!({"items": items}));
        let vector = node("s", "vector", json!({"mode": "xyz", "x": 1.0, "y": 2.0, "z": 3.0}));
        let text = node("s", "parameters", json!({"entries": {"name": "steel"}}));
        let cases = [
            (list("[10, 20, 30]"), "list", "the wired list has 3 values"),
            (list("[]"), "list", "the wired list has 0 values"),
            (list("[[10, 20]]"), "list", "the wired list has 2 values"),
            (list("[\"steel\"]"), "list", "the wired value is text"),
            (vector, "vec", "the wired value is a point"),
            (text, "name", "the wired value is text"),
        ];
        for (source, port, found) in cases {
            let output = wired_length(source, port);
            assert_eq!(error(&output, "box"), format!("length needs one number, but {found}"));
            assert!(!output.exact_parts.contains_key("box"), "{found}: box used its default");
        }
        for (source, expected) in [(list("[25]"), 25.0), (list("12.5"), 12.5)] {
            let output = wired_length(source, "list");
            assert_clean(&output);
            assert_size(&output, "box", [expected, 10.0, 10.0]);
        }
    }

    /// The same contract check guards the number fields of data nodes.
    #[test]
    fn a_data_nodes_scalar_field_rejects_a_list() {
        let output = run(request(
            &["box"],
            vec![
                node("s", "valuelist", json!({"items": "[2, 3]"})),
                node("r", "range", json!({"mode": "linspace", "start": 7.0, "end": 9.0, "n": 1})),
                box_node("box", [40.0, 10.0, 10.0]),
            ],
            &[("s", "list", "r", "n"), ("r", "list", "box", "length")],
        ));
        assert_eq!(error(&output, "r"), "n needs one number, but the wired list has 2 values");
        assert!(error(&output, "box").contains("r.list"), "{:?}", output.response.node_errors);
    }

    #[test]
    fn fields_that_take_lists_and_points_still_do() {
        let output = run(request(
            &["move", "cells"],
            vec![
                node("v", "vector", json!({"mode": "xyz", "x": 1.0, "y": 2.0, "z": 3.0})),
                box_node("box", [10.0, 10.0, 10.0]),
                node("move", "translate", json!({})),
                node("pts", "populate", json!({"mode": "grid", "count": 9, "radius": 40.0})),
                node("cells", "pattern2d", json!({})),
                node("l", "valuelist", json!({"items": "[1, 2, 3]"})),
                math("sum", "a * 2"),
            ],
            &[
                ("v", "vec", "move", "pos"),
                ("box", "shape", "move", "shape"),
                ("pts", "points", "cells", "points"),
                ("l", "list", "sum", "a"),
            ],
        ));
        assert_clean(&output);
        let moved = output.exact_parts["move"].realized_breps().expect("moved");
        let still = output.exact_parts["box"].realized_breps().expect("still");
        let (moved, still) = (moved[0].bounds().unwrap().0, still[0].bounds().unwrap().0);
        for (axis, expected) in [1.0, 2.0, 3.0].into_iter().enumerate() {
            assert!((moved[axis] - still[axis] - expected).abs() < 1.0e-9);
        }
    }

    #[test]
    fn a_point_or_text_field_rejects_what_it_cannot_read() {
        let moved = |items: &str| {
            run(request(
                &["move"],
                vec![
                    node("l", "valuelist", json!({"items": items})),
                    box_node("box", [10.0, 10.0, 10.0]),
                    node("move", "translate", json!({})),
                ],
                &[("l", "list", "move", "pos"), ("box", "shape", "move", "shape")],
            ))
        };
        for (items, cause) in [
            ("[1, 2, 3, 4]", "pos needs one point, but the wired list has 4 values"),
            ("[\"up\"]", "pos needs one point, but the wired value is text"),
        ] {
            assert_eq!(error(&moved(items), "move"), cause);
        }
        for items in ["[1, 2, 3]", "[[1, 2, 3]]"] {
            let output = moved(items);
            assert_clean(&output);
            let part = output.exact_parts["move"].realized_breps().expect("moved");
            let shift = part[0].bounds().unwrap().1[2] - 5.0;
            assert!((shift - 3.0).abs() < 1.0e-3, "{items}: moved up {shift}");
        }

        let output = run(request(
            &["select"],
            vec![
                node("p", "parameters", json!({"entries": {"n": 3.0}})),
                box_node("box", [10.0, 10.0, 10.0]),
                node("select", "selectbody", json!({"mode": "name"})),
            ],
            &[("p", "n", "select", "matchName"), ("box", "shape", "select", "shape")],
        ));
        let cause = "matchName needs text, but the wired value is a number";
        assert_eq!(error(&output, "select"), cause);
    }

    /// The fixes for patterns, blends, selections and measured values in one graph: three 10 mm
    /// cubes hold 3000 mm3, / 1500 is a radius of 2, and the wired selection rounds the four
    /// upright edges of every copy: 12 edges * (1 - pi/4) 2^2 * 10 mm3.
    #[test]
    fn a_measured_pattern_drives_the_fillet_of_its_selected_edges() {
        let graph = |edges: Value| {
            request(
                &["round", "count"],
                vec![
                    box_node("cube", [10.0, 10.0, 10.0]),
                    node(
                        "row",
                        "linearpattern",
                        json!({"count": [3, 1, 1], "spacing": [25.0, 0.0, 0.0]}),
                    ),
                    node("m", "measure", json!({})),
                    math("f", "a / 1500"),
                    node("pick", "selectedges", edges),
                    math("count", "a"),
                    node("round", "fillet", json!({"length": 0.5})),
                ],
                &[
                    ("cube", "shape", "row", "shape"),
                    ("row", "shape", "m", "shape"),
                    ("m", "volume", "f", "a"),
                    ("f", "value", "round", "length"),
                    ("row", "shape", "pick", "shape"),
                    ("pick", "count", "count", "a"),
                    ("row", "shape", "round", "shape"),
                    ("pick", "edges", "round", "edges"),
                ],
            )
        };
        let output = run(graph(json!({"mode": "vertical"})));
        assert_clean(&output);
        let part = &output.exact_parts["round"];
        assert_eq!(part.realized_breps().expect("bodies").len(), 3);
        let removed = 3000.0 - volume(&output, "round");
        let expected = 12.0 * 4.0 * (1.0 - std::f64::consts::FRAC_PI_4) * 10.0;
        assert!((removed - expected).abs() < 1.0e-2, "removed {removed} of {expected}");
        assert_eq!(output.response.node_reports["pick"]["_outputs"]["count"], json!(12.0));
        assert_eq!(
            output.response.node_reports["m"]["_outputs"]["volume"].as_f64().map(f64::round),
            Some(3000.0)
        );
    }

    /// The upstream graph of one node of `node_type`, wired so that all its outputs exist.
    fn measured_fixture(node_type: &str) -> (Vec<Value>, Vec<(&'static str, &'static str)>) {
        let block = || box_node("block", [10.0, 20.0, 30.0]);
        let path = || {
            let points = json!([
                {"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 30.0, "y": 0.0, "z": 0.0},
                {"x": 60.0, "y": 30.0, "z": 0.0}, {"x": 60.0, "y": 90.0, "z": 0.0}
            ]);
            node("path", "spline", json!({"points": points, "degree": 3}))
        };
        let (values, upstream, wires) = match node_type {
            "point" => (json!({"mode": "world", "pos": [1.0, 2.0, 3.0]}), vec![], vec![]),
            "measure" => (json!({"density": 2.0}), vec![block()], vec![("block", "shape")]),
            "selectfaces" => (json!({"mode": "topmost"}), vec![block()], vec![("block", "shape")]),
            "selectedges" => (json!({}), vec![block()], vec![("block", "shape")]),
            "dfmcnc" | "bom" | "drawing" => (json!({}), vec![block()], vec![("block", "shape")]),
            "sheetmetal" => (
                json!({"mode": "flange", "thickness": 1.0, "bendRadius": 2.0, "kFactor": 0.5,
                       "bendAngle": 90.0}),
                vec![box_node("block", [40.0, 40.0, 1.0])],
                vec![("block", "shape")],
            ),
            "tubebend" => (json!({}), vec![path()], vec![("path", "path")]),
            "cableroute" => (json!({"slackPercent": 0.0}), vec![path()], vec![("path", "path")]),
            "clearance" => (
                json!({"minClearance": 8.0}),
                vec![
                    block(),
                    node(
                        "far",
                        "primitive",
                        json!({
                    "primitiveType": "box", "length": 10, "width": 20, "height": 30,
                    "pos": [15.0, 0.0, 0.0]}),
                    ),
                ],
                vec![("block", "a"), ("far", "b")],
            ),
            other => panic!("contract lists data outputs for {other:?}; add a fixture for it"),
        };
        let mut nodes = upstream;
        nodes.push(node("n", node_type, values));
        (nodes, wires)
    }

    /// The contract's port names are the source of truth: every data output it lists for a
    /// geometry node must come out of the engine.
    #[test]
    fn every_contract_data_output_of_a_geometry_node_is_produced() {
        use nodecraft_node_contract::{OutputPortKind, output_port_kind};
        let mut checked = 0;
        for row in nodecraft_node_contract::metadata_rows() {
            let kind = row.node_type;
            if nodecraft_node_contract::is_data_node(kind)
                || nodecraft_node_contract::is_realtime_animation_node(kind)
            {
                continue;
            }
            for port in row.output_ports.unwrap_or(&[]) {
                if output_port_kind(kind, port) != Some(OutputPortKind::Data) {
                    continue;
                }
                let (mut nodes, wires) = measured_fixture(kind);
                nodes.push(node("watch", "valuelist", json!({})));
                let mut all: Vec<_> =
                    wires.iter().map(|(from, input)| (*from, "shape", "n", *input)).collect();
                all.push(("n", *port, "watch", "list"));
                let output = run(request(&["n"], nodes, &all));
                assert_clean(&output);
                let value = output.response.node_reports.get("n").and_then(|r| r.get("_outputs"));
                let value = value.and_then(|outputs| outputs.get(port));
                assert!(value.is_some_and(|value| !value.is_null()), "{kind}.{port}: {value:?}");
                checked += 1;
            }
        }
        assert!(checked >= 30, "only {checked} data outputs in the contract");
    }

    /// Some measured nodes have no Part to display (a bill of materials, a drawing). The solid
    /// that takes their value still has one.
    #[test]
    fn a_solid_driven_by_any_measured_node_is_displayed() {
        use nodecraft_node_contract::{OutputPortKind, output_port_kind};
        let mut checked = 0;
        for row in nodecraft_node_contract::metadata_rows() {
            let kind = row.node_type;
            let ports = row.output_ports.unwrap_or(&[]);
            let data = |port: &&&str| output_port_kind(kind, port) == Some(OutputPortKind::Data);
            let Some(port) = ports.iter().find(data) else { continue };
            if nodecraft_node_contract::is_data_node(kind)
                || nodecraft_node_contract::is_realtime_animation_node(kind)
            {
                continue;
            }
            let (mut nodes, wires) = measured_fixture(kind);
            nodes.push(node("ten", "parameters", json!({"entries": {"n": 10.0}})));
            nodes.push(node("pair", "listcombine", json!({"mode": "join"})));
            nodes.push(node("first", "listslice", json!({"mode": "count", "start": 0, "end": 1})));
            nodes.push(box_node("bar", [40.0, 10.0, 10.0]));
            let mut all: Vec<_> =
                wires.iter().map(|(from, input)| (*from, "shape", "n", *input)).collect();
            all.extend([
                ("n", *port, "pair", "b"),
                ("ten", "n", "pair", "a"),
                ("pair", "list", "first", "list"),
                ("first", "list", "bar", "length"),
            ]);
            let mut display = request(&["bar"], nodes, &all);
            display.mesh_targets = None;
            let output = evaluate(display, EngineCache::new(), None);
            assert_clean(&output);
            assert!(output.meshes.contains_key("bar"), "{kind}.{port}: bar has no mesh");
            checked += 1;
        }
        assert!(checked >= 9, "only {checked} measured nodes");
    }

    /// The parallel scheduler builds a run of unions in one step, at its top, and never visits
    /// those below. The top is still computed again when a measured operand far down changes.
    #[test]
    fn a_changed_measurement_reaches_the_top_of_a_run_of_unions() {
        let graph = |measured: f64| {
            let mut nodes = vec![
                keyed(box_node("small", [measured, 5.0, 2.0]), &format!("small{measured}")),
                keyed(node("m", "measure", json!({})), &format!("m{measured}")),
            ];
            let mut wires: Vec<[String; 4]> = vec![
                ["small", "shape", "m", "shape"].map(str::to_owned),
                ["m", "volume", "box0", "height"].map(str::to_owned),
            ];
            for index in 0..16 {
                let id = format!("box{index}");
                let mut operand = keyed(box_node(&id, [10.0, 10.0, 10.0]), &id);
                operand["values"]["pos"] = json!([30.0 * f64::from(index), 0.0, 0.0]);
                nodes.push(operand);
                if index == 0 {
                    continue;
                }
                let union = format!("u{index}");
                nodes.push(keyed(node(&union, "boolean", json!({"mode": "union"})), &union));
                let below = if index == 1 { "box0".into() } else { format!("u{}", index - 1) };
                wires.push([below, "shape".into(), union.clone(), "a".into()]);
                wires.push([id, "shape".into(), union, "b".into()]);
            }
            let wires: Vec<_> = wires
                .iter()
                .map(|[from, out, to, input]| {
                    (from.as_str(), out.as_str(), to.as_str(), input.as_str())
                })
                .collect();
            request(&["u15"], nodes, &wires)
        };
        assert!(crate::workload::profile_request(&graph(1.0)).exact_dispatch_is_worthwhile());
        let mut cache = EngineCache::new();
        for height in [20.0, 40.0] {
            let output = evaluate_exact(graph(height / 10.0), cache, None);
            assert_clean(&output);
            let total = volume(&output, "u15");
            assert!((total - (15_000.0 + 100.0 * height)).abs() < 1.0e-6, "{height}: {total}");
            cache = output.cache;
        }
    }

    /// A value wire into a node that needs none of the measured branch adds nothing to it.
    #[test]
    fn a_graph_without_measured_wires_keeps_its_evaluation_order() {
        let output = run(request(
            &["box"],
            vec![
                node("p", "parameters", json!({"entries": {"n": 25.0}})),
                box_node("other", [10.0, 10.0, 10.0]),
                node("m", "measure", json!({})),
                box_node("box", [40.0, 10.0, 10.0]),
            ],
            &[("p", "n", "box", "length"), ("other", "shape", "m", "shape")],
        ));
        assert_clean(&output);
        assert_size(&output, "box", [25.0, 10.0, 10.0]);
        assert_eq!(output.response.evaluation_order, ["box"]);
        assert!(output.response.node_reports.values().all(|r| !r.contains_key("_outputs")));
    }

    /// Expressions are resolved before any solid exists, so they cannot follow a script whose
    /// input is measured. They must not use what it returns for the stored input either.
    #[test]
    fn expressions_do_not_read_a_script_with_a_measured_input() {
        let graph = |wired: bool| {
            let mut post = box_node("post", [1.0, 10.0, 10.0]);
            post["expressions"] = json!({"length": "span"});
            let mut wires = vec![("small", "shape", "m", "shape")];
            if wired {
                wires.push(("m", "volume", "s", "r"));
            }
            request(
                &["post", "s"],
                vec![
                    box_node("small", [5.0, 1.0, 1.0]),
                    node("m", "measure", json!({})),
                    node("s", "script", json!({"code": "#{ span: r * 2.0 }", "r": 2.0})),
                    post,
                ],
                &wires,
            )
        };
        assert_size(&run(graph(false)), "post", [4.0, 10.0, 10.0]);
        assert_eq!(
            error(&run(graph(true)), "post"),
            "expression for \"length\": span comes from s, whose wired inputs have no value before \
             geometry is evaluated"
        );
    }

    /// A script counts as a data node on the way: 5 mm3 * 2 = 10 mm.
    #[test]
    fn a_measured_value_drives_a_box_through_a_script() {
        let output = run(request(
            &["bar"],
            vec![
                box_node("small", [5.0, 1.0, 1.0]),
                node("m", "measure", json!({})),
                node("s", "script", json!({"code": "#{ span: r * 2.0 }", "r": 2.0})),
                box_node("bar", [40.0, 10.0, 10.0]),
            ],
            &[
                ("small", "shape", "m", "shape"),
                ("m", "volume", "s", "r"),
                ("s", "span", "bar", "length"),
            ],
        ));
        assert_clean(&output);
        assert_size(&output, "bar", [10.0, 10.0, 10.0]);
    }

    /// The Inspector's preview has no solids: it shows the values of the last evaluation.
    #[test]
    fn the_preview_reads_measured_values_from_the_last_reports() {
        use crate::data_eval::{
            DataConnectionRef, DataNodeRef, DataValue, evaluate_data_nodes_with_boundaries,
            evaluate_data_nodes_with_reports,
        };
        let request = deep_chain_request();
        let nodes: Vec<_> = request
            .nodes
            .iter()
            .map(|n| DataNodeRef {
                id: &n.id,
                node_type: &n.node_type,
                values: &n.values,
                suppressed: n.suppressed,
            })
            .collect();
        let wires: Vec<_> = request
            .connections
            .iter()
            .map(|c| DataConnectionRef { from: &c.from, out: &c.out, to: &c.to, input: &c.input })
            .collect();
        let before = evaluate_data_nodes_with_boundaries(&nodes, &wires);
        assert!(before.errors["f1"].ends_with("m1 has not been evaluated"), "{:?}", before.errors);
        assert!(before.output_value("f1", "value").is_none());

        let reports = run(deep_chain_request()).response.node_reports;
        let after = evaluate_data_nodes_with_reports(&nodes, &wires, &reports);
        assert!(after.errors.is_empty(), "{:?}", after.errors);
        let Some(DataValue::Number(length)) = after.output_value("f1", "value") else {
            panic!("f1 has no number");
        };
        assert!((length - 20.0).abs() < 1.0e-6, "{length}");
    }

    /// A is two bodies 5 mm apart and B is 8 mm above them: only distances from A to B count.
    #[test]
    fn a_clearance_distance_is_measured_from_a_to_b() {
        let at = |id: &str, pos: [f64; 3]| {
            let mut value = box_node(id, [10.0, 10.0, 10.0]);
            value["values"]["pos"] = json!(pos);
            value
        };
        let graph = |b: &[(&str, &str, &str, &str)]| {
            let mut wires = vec![
                ("a1", "shape", "a", "shape"),
                ("a2", "shape", "a", "shape"),
                ("a", "shape", "gap", "a"),
                ("gap", "minDistance", "bar", "length"),
            ];
            wires.extend(b);
            request(
                &["bar"],
                vec![
                    at("a1", [0.0, 0.0, 0.0]),
                    at("a2", [15.0, 0.0, 0.0]),
                    at("b1", [0.0, 0.0, 18.0]),
                    node("a", "combine", json!({})),
                    node("gap", "clearance", json!({"minClearance": 1.0})),
                    box_node("bar", [40.0, 10.0, 10.0]),
                ],
                &wires,
            )
        };
        let output = run(graph(&[("b1", "shape", "gap", "b")]));
        assert_clean(&output);
        assert_size(&output, "bar", [8.0, 10.0, 10.0]);
        let output = run(graph(&[]));
        assert_clean(&output);
        assert_size(&output, "bar", [5.0, 10.0, 10.0]);
    }

    /// One body has nothing to be apart from, so there is no distance to use.
    #[test]
    fn a_distance_that_was_not_measured_is_an_error_on_the_reader() {
        let output = run(request(
            &["bar"],
            vec![
                box_node("one", [10.0, 10.0, 10.0]),
                node("gap", "clearance", json!({})),
                box_node("bar", [40.0, 10.0, 10.0]),
            ],
            &[("one", "shape", "gap", "a"), ("gap", "minDistance", "bar", "length")],
        ));
        assert_eq!(
            error(&output, "bar"),
            "length is wired to gap.minDistance, which has no value: gap has no minDistance for \
             this geometry"
        );
    }

    /// In flat mode the value comes from the bends of the parts that are unfolded, not from the
    /// node's own angle: two 90 degree bends of radius 2, thickness 1, K 0.5 give
    /// 2 * pi/2 * 2.5 mm.
    #[test]
    fn a_flat_pattern_gives_the_allowance_of_all_its_bends() {
        let sheet = |mode: &str, angle: f64| {
            json!({"mode": mode, "thickness": 1.0, "bendRadius": 2.0, "kFactor": 0.5,
                   "bendAngle": angle})
        };
        let output = run(request(
            &["bar"],
            vec![
                box_node("plate", [40.0, 40.0, 1.0]),
                node("bent", "sheetmetal", sheet("flange", 90.0)),
                node("twin", "translate", json!({"pos": [200.0, 0.0, 0.0]})),
                node("both", "combine", json!({})),
                node("unfold", "sheetmetal", sheet("flat", 30.0)),
                box_node("bar", [40.0, 10.0, 10.0]),
            ],
            &[
                ("plate", "shape", "bent", "shape"),
                ("bent", "shape", "twin", "shape"),
                ("bent", "shape", "both", "shape"),
                ("twin", "shape", "both", "shape"),
                ("both", "shape", "unfold", "shape"),
                ("unfold", "bendAllowance", "bar", "length"),
            ],
        ));
        assert_clean(&output);
        assert_size(&output, "bar", [std::f64::consts::PI * 2.5, 10.0, 10.0]);
    }
}
