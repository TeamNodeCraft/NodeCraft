//! Top-down layered layout for NodeCraft's node graph.
//!
//! Pipeline: longest-path ranking, barycentre ordering, and 1D cluster-merging
//! (PAVA) x-placement. Inputs sit above consumers, so every cable flows
//! downwards; joins are centred below their inputs.

use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Clone)]
struct Node {
    id: String,
    width: f64,
    height: f64,
    rank: usize,
    x: f64,
    y: f64,
}

fn number(value: Option<&Value>, default: f64) -> f64 {
    value
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(default)
}

fn packed_box(
    node: usize,
    items: &Vec<Node>,
    input_tree: &Vec<Vec<usize>>,
    gap: f64,
    memo: &mut Vec<Option<(f64, f64)>>,
) -> (f64, f64) {
    if let Some(value) = memo[node] {
        return value;
    }
    if input_tree[node].is_empty() {
        memo[node] = Some((items[node].width, items[node].height));
        return (items[node].width, items[node].height);
    }
    let child_dims: Vec<(f64, f64)> = input_tree[node]
        .iter()
        .map(|&child| packed_box(child, items, input_tree, gap, memo))
        .collect();
    let area: f64 = child_dims.iter().map(|(w, h)| (w + gap) * (h + gap)).sum();
    let target = (area.sqrt() * 1.45).max(items[node].width);
    let mut cursor = 0.0f64;
    let mut shelf_y = 0.0f64;
    let mut shelf_h = 0.0f64;
    let mut max_w = 0.0f64;
    for (w, h) in &child_dims {
        if cursor > 0.0 && cursor + w > target {
            shelf_y += shelf_h + gap;
            cursor = 0.0;
            shelf_h = 0.0;
        }
        cursor += w + gap;
        max_w = max_w.max(cursor - gap);
        shelf_h = shelf_h.max(*h);
    }
    let width = max_w.max(items[node].width);
    let height = shelf_y + shelf_h + gap + items[node].height;
    memo[node] = Some((width, height));
    (width, height)
}

fn place_packed(
    node: usize,
    left: f64,
    top: f64,
    items: &mut Vec<Node>,
    input_tree: &Vec<Vec<usize>>,
    dims: &Vec<(f64, f64)>,
    gap: f64,
) {
    if input_tree[node].is_empty() {
        items[node].x = left;
        items[node].y = top;
        return;
    }
    let area: f64 =
        input_tree[node].iter().map(|&child| (dims[child].0 + gap) * (dims[child].1 + gap)).sum();
    let target = (area.sqrt() * 1.45).max(items[node].width);
    let mut cursor = 0.0f64;
    let mut shelf_y = 0.0f64;
    let mut shelf_h = 0.0f64;
    for &child in &input_tree[node] {
        let (child_w, child_h) = dims[child];
        if cursor > 0.0 && cursor + child_w > target {
            shelf_y += shelf_h + gap;
            cursor = 0.0;
            shelf_h = 0.0;
        }
        place_packed(child, left + cursor, top + shelf_y, items, input_tree, dims, gap);
        cursor += child_w + gap;
        shelf_h = shelf_h.max(child_h);
    }
    let children_bottom = top + shelf_y + shelf_h;
    items[node].y = children_bottom + gap;
    items[node].x = left + (dims[node].0 - items[node].width) / 2.0;
}

fn layout(
    nodes: &[Value],
    connections: &[Value],
    spaced: bool,
    centered: bool,
) -> Result<Value, String> {
    let mut items: Vec<Node> = nodes
        .iter()
        .map(|node| Node {
            id: node.get("id").and_then(Value::as_str).unwrap_or("").to_owned(),
            width: number(node.get("width"), 200.0),
            height: number(node.get("height"), 130.0),
            rank: 0,
            x: 0.0,
            y: 0.0,
        })
        .filter(|node| !node.id.is_empty())
        .collect();
    if items.is_empty() {
        return Ok(json!({"positions": [], "width": 0, "height": 0}));
    }
    let index: BTreeMap<String, usize> =
        items.iter().enumerate().map(|(i, n)| (n.id.clone(), i)).collect();
    let mut edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for link in connections {
        let (Some(from), Some(to)) =
            (link.get("from").and_then(Value::as_str), link.get("to").and_then(Value::as_str))
        else {
            continue;
        };
        if let (Some(&from), Some(&to)) = (index.get(from), index.get(to)) {
            if from != to {
                edges.insert((from, to));
            }
        }
    }
    let mut parents = vec![Vec::new(); items.len()];
    let mut children = vec![Vec::new(); items.len()];
    let mut indegree = vec![0usize; items.len()];
    for &(from, to) in &edges {
        parents[to].push(from);
        children[from].push(to);
        indegree[to] += 1;
    }

    // Longest-path ranking from the inputs.
    let mut queue: VecDeque<usize> = (0..items.len()).filter(|&i| indegree[i] == 0).collect();
    let mut topo = Vec::new();
    while let Some(from) = queue.pop_front() {
        topo.push(from);
        for &to in &children[from] {
            items[to].rank = items[to].rank.max(items[from].rank + 1);
            indegree[to] -= 1;
            if indegree[to] == 0 {
                queue.push_back(to);
            }
        }
    }
    // Cycle fallback: rank unresolved nodes one below their highest parent.
    for node in 0..items.len() {
        if !topo.contains(&node) {
            items[node].rank = parents[node].iter().map(|&p| items[p].rank + 1).max().unwrap_or(0);
        }
    }
    // Pull upstream branches down toward their earliest consumer so helper nodes
    // (frames, sketches, parameters) sit directly above the node that uses them
    // instead of floating at rank 0 many rows away.
    for &node in topo.iter().rev() {
        if !children[node].is_empty() {
            let target_rank = children[node]
                .iter()
                .map(|&c| items[c].rank.saturating_sub(1))
                .min()
                .unwrap_or(items[node].rank);
            if target_rank > items[node].rank {
                items[node].rank = target_rank;
            }
        }
    }
    let rank_count = items.iter().map(|n| n.rank).max().unwrap_or(0) + 1;
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); rank_count];
    for (i, node) in items.iter().enumerate() {
        layers[node.rank].push(i);
    }

    // Model order first, then alternating barycentre sweeps to minimise edge crossings
    // and place every node adjacent to its connected parents/children.
    for layer in &mut layers {
        layer.sort_unstable();
    }
    let mut order_in_layer = vec![0usize; items.len()];
    let update_layer_orders = |layers: &[Vec<usize>], order: &mut [usize]| {
        for layer in layers {
            for (pos, &node) in layer.iter().enumerate() {
                order[node] = pos;
            }
        }
    };
    update_layer_orders(&layers, &mut order_in_layer);
    for _ in 0..10 {
        for r in 1..rank_count {
            let cur_order = order_in_layer.clone();
            layers[r].sort_by(|&a, &b| {
                let key = |node: usize| -> f64 {
                    if parents[node].is_empty() {
                        cur_order[node] as f64
                    } else {
                        parents[node].iter().map(|&p| cur_order[p] as f64).sum::<f64>()
                            / parents[node].len() as f64
                    }
                };
                key(a)
                    .partial_cmp(&key(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| cur_order[a].cmp(&cur_order[b]))
            });
            update_layer_orders(&layers[r..=r], &mut order_in_layer);
        }
        for r in (0..rank_count.saturating_sub(1)).rev() {
            let cur_order = order_in_layer.clone();
            layers[r].sort_by(|&a, &b| {
                let key = |node: usize| -> f64 {
                    if children[node].is_empty() {
                        cur_order[node] as f64
                    } else {
                        children[node].iter().map(|&c| cur_order[c] as f64).sum::<f64>()
                            / children[node].len() as f64
                    }
                };
                key(a)
                    .partial_cmp(&key(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| cur_order[a].cmp(&cur_order[b]))
            });
            update_layer_orders(&layers[r..=r], &mut order_in_layer);
        }
    }

    // Horizontal coordinate assignment on the crossing-minimised `layers` using
    // iterative median/mean alignment + 1D cluster merging (Pool Adjacent Violators)
    // so every node sits directly above its consumers / below its inputs with zero
    // horizontal overlap and zero arbitrary left-packing into column 0.
    const NODE_GAP: f64 = 28.0;
    for layer in &layers {
        let mut cursor_x = 0.0f64;
        for &node in layer {
            items[node].x = cursor_x;
            cursor_x += items[node].width + NODE_GAP;
        }
    }

    // Project a layer's desired node centers onto the closest non-overlapping
    // left-to-right placement preserving `layer` order (exact 1D PAVA).
    let pack_layer = |layer: &[usize], targets: &[f64], items: &mut [Node]| {
        if layer.is_empty() {
            return;
        }
        // Prefix offsets from the start of a cluster: for node k in layer,
        // `offset[k]` is its center position relative to the start of the whole
        // layer if all nodes were tightly packed with `NODE_GAP`.
        let mut rel_center = Vec::with_capacity(layer.len());
        let mut cursor = 0.0f64;
        for &node in layer {
            let w = items[node].width;
            rel_center.push(cursor + w * 0.5);
            cursor += w + NODE_GAP;
        }
        // Each cluster `first..=last` is placed by a single shift `s` such that
        // node `k` has center `s + rel_center[k]`. Optimal `s` minimising squared
        // distance to `targets[k]` is `mean(targets[k] - rel_center[k])`.
        struct Cluster {
            first: usize,
            last: usize,
            shift_sum: f64,
            count: usize,
        }
        impl Cluster {
            fn shift(&self) -> f64 {
                self.shift_sum / self.count as f64
            }
        }
        let mut stack: Vec<Cluster> = Vec::with_capacity(layer.len());
        for i in 0..layer.len() {
            let mut cur =
                Cluster { first: i, last: i, shift_sum: targets[i] - rel_center[i], count: 1 };
            while let Some(prev) = stack.last() {
                // Non-overlap between `prev.last` and `cur.first` holds iff
                // `prev.shift() <= cur.shift()` (since `rel_center` already
                // includes exact half-widths + NODE_GAP).
                if prev.shift() > cur.shift() {
                    let prev = stack.pop().unwrap();
                    cur = Cluster {
                        first: prev.first,
                        last: cur.last,
                        shift_sum: prev.shift_sum + cur.shift_sum,
                        count: prev.count + cur.count,
                    };
                } else {
                    break;
                }
            }
            stack.push(cur);
        }
        for cluster in stack {
            let s = cluster.shift();
            for i in cluster.first..=cluster.last {
                let node = layer[i];
                items[node].x = s + rel_center[i] - items[node].width * 0.5;
            }
        }
    };

    for _ in 0..14 {
        // Downward sweep: align each node below the mean center of its parents.
        for r in 1..rank_count {
            let targets: Vec<f64> = layers[r]
                .iter()
                .map(|&node| {
                    if parents[node].is_empty() {
                        if children[node].is_empty() {
                            items[node].x + items[node].width * 0.5
                        } else {
                            children[node]
                                .iter()
                                .map(|&c| items[c].x + items[c].width * 0.5)
                                .sum::<f64>()
                                / children[node].len() as f64
                        }
                    } else {
                        parents[node]
                            .iter()
                            .map(|&p| items[p].x + items[p].width * 0.5)
                            .sum::<f64>()
                            / parents[node].len() as f64
                    }
                })
                .collect();
            pack_layer(&layers[r], &targets, &mut items);
        }
        // Upward sweep: align each node above the mean center of its children
        // (and softly blend with parents when it has both).
        for r in (0..rank_count.saturating_sub(1)).rev() {
            let targets: Vec<f64> = layers[r]
                .iter()
                .map(|&node| {
                    let child_avg = if children[node].is_empty() {
                        None
                    } else {
                        Some(
                            children[node]
                                .iter()
                                .map(|&c| items[c].x + items[c].width * 0.5)
                                .sum::<f64>()
                                / children[node].len() as f64,
                        )
                    };
                    let parent_avg = if parents[node].is_empty() {
                        None
                    } else {
                        Some(
                            parents[node]
                                .iter()
                                .map(|&p| items[p].x + items[p].width * 0.5)
                                .sum::<f64>()
                                / parents[node].len() as f64,
                        )
                    };
                    match (parent_avg, child_avg) {
                        (Some(p), Some(c)) => 0.45 * p + 0.55 * c,
                        (None, Some(c)) => c,
                        (Some(p), None) => p,
                        (None, None) => items[node].x + items[node].width * 0.5,
                    }
                })
                .collect();
            pack_layer(&layers[r], &targets, &mut items);
        }
    }
    // Fanout-based layer Y offsets, always respecting each row's tallest node/group.
    let rank_count = items.iter().map(|node| node.rank).max().unwrap_or(0) + 1;
    let mut row_heights = vec![0.0f64; rank_count];
    for node in &items {
        row_heights[node.rank] = row_heights[node.rank].max(node.height);
    }
    let mut fanout = vec![0usize; rank_count];
    for &(from, to) in &edges {
        if items[to].rank == items[from].rank + 1 {
            fanout[items[from].rank] += 1;
        }
    }
    let mut row_y = vec![0.0f64; rank_count];
    let mut y = 233.0f64;
    for rank in 0..rank_count {
        row_y[rank] = y;
        let gap = if rank + 1 >= rank_count {
            0.0
        } else {
            let base = if rank == 0 {
                181.0 + 24.0
            } else {
                180.0 + 40.0 * (fanout[rank] as f64).sqrt() + 24.0
            };
            base.max(row_heights[rank] + 64.0)
        };
        y += gap;
        if spaced && rank + 1 < rank_count {
            y += fanout[rank] as f64 * 6.0;
        }
    }
    // Per-node fanout offset: a node with many outgoing cables lifts upwards, opening
    // vertical space below it. Single-output nodes stay on their layer row.
    let max_height_by_rank: Vec<f64> = (0..rank_count)
        .map(|rank| {
            items
                .iter()
                .filter(|node| node.rank == rank)
                .map(|node| node.height)
                .fold(130.0f64, f64::max)
        })
        .collect();
    // First lift high-fanout nodes upwards.
    for node in 0..items.len() {
        let rank = items[node].rank;
        let fanout = children[node].len();
        let mut y = row_y[rank];
        if fanout > 1 {
            let desired = ((fanout - 1) as f64 * 26.0).min(140.0);
            let available = if rank == 0 {
                desired
            } else {
                (row_y[rank] - (row_y[rank - 1] + max_height_by_rank[rank - 1] + 16.0)).max(0.0)
            };
            y -= desired.min(available);
        }
        items[node].y = y;
    }
    // Then move single-output nodes closer to the next row on Y.
    let row_min_y: Vec<f64> = (0..rank_count)
        .map(|rank| {
            items
                .iter()
                .filter(|node| node.rank == rank)
                .map(|node| node.y)
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    for node in 0..items.len() {
        let rank = items[node].rank;
        if rank + 1 >= rank_count || children[node].len() != 1 {
            continue;
        }
        let max_down = (row_min_y[rank + 1] - (items[node].y + items[node].height) - 16.0).max(0.0);
        items[node].y += max_down.min(90.0);
    }
    if centered {
        // Build a consumer tree from the result backwards: each node has one primary
        // consumer, and inputs are its children. Subtrees are shelf-packed above joins.
        let mut primary_consumer: Vec<Option<usize>> = vec![None; items.len()];
        for node in 0..items.len() {
            primary_consumer[node] = children[node].iter().copied().min();
        }
        let mut input_tree: Vec<Vec<usize>> = vec![Vec::new(); items.len()];
        for node in 0..items.len() {
            if let Some(consumer) = primary_consumer[node] {
                input_tree[consumer].push(node);
            }
        }
        for kids in &mut input_tree {
            kids.sort_by_key(|&child| (items[child].rank, child));
        }
        let roots: Vec<usize> =
            (0..items.len()).filter(|&node| primary_consumer[node].is_none()).collect();
        let mut memo = vec![None; items.len()];
        let dims: Vec<(f64, f64)> = (0..items.len())
            .map(|node| packed_box(node, &items, &input_tree, 12.0, &mut memo))
            .collect();
        let mut cursor = 0.0f64;
        for &root in &roots {
            place_packed(root, cursor, 0.0, &mut items, &input_tree, &dims, 12.0);
            cursor += dims[root].0 + 12.0;
        }
        // Shelf packing can put a non-primary consumer above an input; push it down.
        for _ in 0..80 {
            let mut moved = false;
            for &(upstream, consumer) in &edges {
                let minimum = items[upstream].y + items[upstream].height + 10.0;
                if items[consumer].y < minimum {
                    items[consumer].y = minimum;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        // Resolve any remaining card collisions by pushing the later node down,
        // then restore downstream ordering for its consumers.
        for _ in 0..120 {
            let mut moved = false;
            for i in 0..items.len() {
                for j in (i + 1)..items.len() {
                    let x_overlap = (items[i].x - items[j].x).abs()
                        < (items[i].width.min(items[j].width) - 2.0);
                    let y_overlap = (items[i].y - items[j].y).abs()
                        < (items[i].height.min(items[j].height) - 2.0);
                    if !x_overlap || !y_overlap {
                        continue;
                    }
                    let mover = if items[j].rank > items[i].rank {
                        j
                    } else if items[i].rank > items[j].rank {
                        i
                    } else if items[i].y <= items[j].y {
                        j
                    } else {
                        i
                    };
                    let other = if mover == i { j } else { i };
                    items[mover].y = items[other].y + items[other].height + 10.0;
                    moved = true;
                }
            }
            for &(upstream, consumer) in &edges {
                let minimum = items[upstream].y + items[upstream].height + 10.0;
                if items[consumer].y < minimum {
                    items[consumer].y = minimum;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
    }

    let min_x = items.iter().map(|n| n.x).fold(f64::INFINITY, f64::min);
    for node in &mut items {
        node.x -= min_x;
    }
    let width = items.iter().map(|n| n.x + n.width).fold(0.0f64, f64::max);
    let height = items.iter().map(|n| n.y + n.height).fold(0.0f64, f64::max);
    Ok(json!({
        "positions": items.iter().map(|n| json!({"id": n.id, "x": n.x, "y": n.y})).collect::<Vec<_>>(),
        "width": width,
        "height": height,
    }))
}

/// Compute positions for the node graph using one of the layout modes.
///
/// `mode` is `"timeline"` or `"centered"`; unknown modes fall back to
/// the timeline layout.
#[allow(dead_code)] // public worker API; the app calls it through the worker
pub fn compute(mode: &str, nodes: &[Value], connections: &[Value]) -> Result<Value, String> {
    match mode {
        "centered" => layout(nodes, connections, false, true),
        _ => layout(nodes, connections, true, false),
    }
}

/// Compute positions for a grouped node graph: each group's internal subgraph is
/// laid out tightly first, then groups (and ungrouped nodes) are arranged as
/// super-nodes using the same top-down layout so group frames stay compact,
/// readable, and non-overlapping.
#[allow(dead_code)]
pub fn compute_grouped(
    mode: &str,
    nodes: &[Value],
    connections: &[Value],
    groups: &[Vec<String>],
) -> Result<Value, String> {
    if groups.is_empty() {
        return compute(mode, nodes, connections);
    }

    let node_by_id: BTreeMap<&str, &Value> =
        nodes.iter().filter_map(|n| Some((n.get("id")?.as_str()?, n))).collect();

    // Assign each node to its first (outermost) group.
    let mut node_group: BTreeMap<&str, usize> = BTreeMap::new();
    let mut active_groups: Vec<(usize, Vec<&str>)> = Vec::new();
    for (g_idx, members) in groups.iter().enumerate() {
        let mut owned = Vec::new();
        for id in members {
            let id_str = id.as_str();
            if node_by_id.contains_key(id_str) && !node_group.contains_key(id_str) {
                node_group.insert(id_str, active_groups.len());
                owned.push(id_str);
            }
        }
        if !owned.is_empty() {
            active_groups.push((g_idx, owned));
        }
    }
    if active_groups.is_empty() {
        return compute(mode, nodes, connections);
    }

    const GROUP_PAD_X: f64 = 44.0;
    const GROUP_PAD_TOP: f64 = 72.0;
    const GROUP_PAD_BOTTOM: f64 = 44.0;

    // 1. Lay out each group internally and record its local positions and size.
    let mut group_local: Vec<(Vec<(String, f64, f64)>, f64, f64, f64, f64)> =
        Vec::with_capacity(active_groups.len());
    let mut super_nodes: Vec<Value> = Vec::new();

    for (super_idx, (_, members)) in active_groups.iter().enumerate() {
        let member_set: BTreeSet<&str> = members.iter().copied().collect();
        let sub_nodes: Vec<Value> =
            members.iter().filter_map(|id| node_by_id.get(id).cloned().cloned()).collect();
        let sub_conns: Vec<Value> = connections
            .iter()
            .filter(|c| {
                let f = c.get("from").and_then(Value::as_str).unwrap_or("");
                let t = c.get("to").and_then(Value::as_str).unwrap_or("");
                member_set.contains(f) && member_set.contains(t)
            })
            .cloned()
            .collect();

        let sub_layout = compute(mode, &sub_nodes, &sub_conns)?;
        let mut local_pos = Vec::with_capacity(members.len());
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        if let Some(arr) = sub_layout.get("positions").and_then(Value::as_array) {
            for p in arr {
                if let (Some(id), Some(x), Some(y)) = (
                    p.get("id").and_then(Value::as_str),
                    p.get("x").and_then(Value::as_f64),
                    p.get("y").and_then(Value::as_f64),
                ) {
                    let w =
                        node_by_id.get(id).map(|n| number(n.get("width"), 200.0)).unwrap_or(200.0);
                    let h =
                        node_by_id.get(id).map(|n| number(n.get("height"), 130.0)).unwrap_or(130.0);
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + w);
                    max_y = max_y.max(y + h);
                    local_pos.push((id.to_owned(), x, y));
                }
            }
        }
        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 200.0;
            max_y = 130.0;
        }
        let box_w = (max_x - min_x) + GROUP_PAD_X * 2.0;
        let box_h = (max_y - min_y) + GROUP_PAD_TOP + GROUP_PAD_BOTTOM;
        group_local.push((local_pos, min_x, min_y, box_w, box_h));
        super_nodes.push(json!({
            "id": format!("__grp_{super_idx}"),
            "width": box_w,
            "height": box_h,
        }));
    }

    // Add ungrouped nodes directly as singleton super-nodes.
    for node in nodes {
        if let Some(id) = node.get("id").and_then(Value::as_str)
            && !node_group.contains_key(id)
        {
            super_nodes.push(json!({
                "id": id,
                "width": number(node.get("width"), 200.0),
                "height": number(node.get("height"), 130.0),
            }));
        }
    }

    // 2. Build inter-group edges and lay out super-nodes top-down.
    let super_id_of = |node_id: &str| -> String {
        if let Some(&g) = node_group.get(node_id) {
            format!("__grp_{g}")
        } else {
            node_id.to_owned()
        }
    };
    let mut super_edges_set: BTreeSet<(String, String)> = BTreeSet::new();
    for c in connections {
        let (Some(f), Some(t)) =
            (c.get("from").and_then(Value::as_str), c.get("to").and_then(Value::as_str))
        else {
            continue;
        };
        let sf = super_id_of(f);
        let st = super_id_of(t);
        if sf != st {
            super_edges_set.insert((sf, st));
        }
    }
    let super_conns: Vec<Value> =
        super_edges_set.into_iter().map(|(f, t)| json!({"from": f, "to": t})).collect();

    let meta_layout = compute(mode, &super_nodes, &super_conns)?;
    let meta_pos: BTreeMap<String, (f64, f64)> = meta_layout
        .get("positions")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|p| {
                    Some((
                        p.get("id")?.as_str()?.to_owned(),
                        (p.get("x")?.as_f64()?, p.get("y")?.as_f64()?),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();

    // 3. Combine super-node origin + local node offset.
    let mut out_positions: Vec<Value> = Vec::with_capacity(nodes.len());
    for (super_idx, (local_pos, min_x, min_y, _, _)) in group_local.into_iter().enumerate() {
        let (gx, gy) = meta_pos.get(&format!("__grp_{super_idx}")).copied().unwrap_or((0.0, 0.0));
        for (id, lx, ly) in local_pos {
            out_positions.push(json!({
                "id": id,
                "x": gx + GROUP_PAD_X + (lx - min_x),
                "y": gy + GROUP_PAD_TOP + (ly - min_y),
            }));
        }
    }
    for node in nodes {
        if let Some(id) = node.get("id").and_then(Value::as_str)
            && !node_group.contains_key(id)
            && let Some(&(x, y)) = meta_pos.get(id)
        {
            out_positions.push(json!({"id": id, "x": x, "y": y}));
        }
    }

    Ok(json!({
        "positions": out_positions,
        "width": meta_layout.get("width").and_then(Value::as_f64).unwrap_or(0.0),
        "height": meta_layout.get("height").and_then(Value::as_f64).unwrap_or(0.0),
    }))
}

/// Node-graph auto-layout entry point. Kept in the worker binary so the app
/// ships a single Rust executable; Swift invokes it with the `layout` argument.
pub struct GraphLayout;

impl GraphLayout {
    pub fn run() {
        let mut input = String::new();
        if std::io::Read::read_to_string(&mut std::io::stdin(), &mut input).is_err() {
            std::process::exit(2);
        }
        let payload: Value = match serde_json::from_str(&input) {
            Ok(value) => value,
            Err(error) => {
                eprintln!("invalid layout json: {error}");
                std::process::exit(2);
            }
        };
        let nodes = payload.get("nodes").and_then(Value::as_array).cloned().unwrap_or_default();
        let connections =
            payload.get("connections").and_then(Value::as_array).cloned().unwrap_or_default();
        let mode = payload.get("mode").and_then(Value::as_str).unwrap_or("timeline-compact");
        let result = match mode {
            "centered" => layout(&nodes, &connections, false, true),
            _ => layout(&nodes, &connections, true, false),
        };
        match result {
            Ok(result) => println!("{result}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn puts_consumers_below_inputs() {
        let nodes = vec![json!({"id":"a"}), json!({"id":"b"}), json!({"id":"c"})];
        let links = vec![json!({"from":"a","to":"b"}), json!({"from":"a","to":"c"})];
        let layout = layout(&nodes, &links, false, false).unwrap();
        let positions = layout["positions"].as_array().unwrap();
        let by = |id: &str| positions.iter().find(|p| p["id"] == id).unwrap();
        assert!(by("a")["y"].as_f64().unwrap() < by("b")["y"].as_f64().unwrap());
        assert!(by("a")["y"].as_f64().unwrap() < by("c")["y"].as_f64().unwrap());
    }

    #[test]
    fn grouped_layout_keeps_groups_compact_and_pulls_sources_near_consumers() {
        let nodes = vec![
            json!({"id":"a1","width":120.0,"height":80.0}),
            json!({"id":"a2","width":120.0,"height":80.0}),
            json!({"id":"a3","width":120.0,"height":80.0}),
            json!({"id":"f1","width":120.0,"height":80.0}),
            json!({"id":"j1","width":120.0,"height":80.0}),
        ];
        let links = vec![
            json!({"from":"a1","to":"a2"}),
            json!({"from":"a2","to":"a3"}),
            json!({"from":"a3","to":"j1"}),
            json!({"from":"f1","to":"j1"}),
        ];
        let groups =
            vec![vec!["a1".into(), "a2".into(), "a3".into()], vec!["f1".into(), "j1".into()]];
        let res = compute_grouped("timeline", &nodes, &links, &groups).unwrap();
        let pos = res["positions"].as_array().unwrap();
        let by = |id: &str| {
            let p = pos.iter().find(|p| p["id"] == id).unwrap();
            (p["x"].as_f64().unwrap(), p["y"].as_f64().unwrap())
        };
        let (f1x, f1y) = by("f1");
        let (j1x, j1y) = by("j1");
        let (_, a3y) = by("a3");
        assert!(f1y > a3y, "group 2 should sit below group 1");
        assert!(j1y > f1y, "j1 should sit below f1");
        assert!((f1x - j1x).abs() < 300.0, "f1 should stay close to j1 horizontally");
    }

    #[test]
    fn leaf_input_aligns_above_its_far_right_consumer() {
        // Three parallel chains on the left/middle/right, plus a standalone
        // helper node `helper` whose ONLY consumer is `r2` on the far right.
        // Previously, greedy lane recycling shoved `helper` into column 0 on
        // the far left, stretching a cable across the entire graph.
        let nodes = vec![
            json!({"id":"l1","width":160.0,"height":80.0}),
            json!({"id":"l2","width":160.0,"height":80.0}),
            json!({"id":"m1","width":160.0,"height":80.0}),
            json!({"id":"m2","width":160.0,"height":80.0}),
            json!({"id":"r1","width":160.0,"height":80.0}),
            json!({"id":"r2","width":160.0,"height":80.0}),
            json!({"id":"r3","width":160.0,"height":80.0}),
            json!({"id":"helper","width":160.0,"height":80.0}),
        ];
        let links = vec![
            json!({"from":"l1","to":"l2"}),
            json!({"from":"m1","to":"m2"}),
            json!({"from":"r1","to":"r2"}),
            json!({"from":"helper","to":"r2"}),
            json!({"from":"r2","to":"r3"}),
        ];
        let res = compute("timeline", &nodes, &links).unwrap();
        let pos = res["positions"].as_array().unwrap();
        let x_of = |id: &str| pos.iter().find(|p| p["id"] == id).unwrap()["x"].as_f64().unwrap();
        let dx = (x_of("helper") - x_of("r2")).abs();
        assert!(
            dx < 200.0,
            "helper must align directly above its sole consumer r2, got dx={dx:.1}"
        );
    }
}
