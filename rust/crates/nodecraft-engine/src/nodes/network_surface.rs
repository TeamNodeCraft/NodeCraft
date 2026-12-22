//! Network Surface: Coons / Gordon transfinite interpolation over a network of
//! U-curves (`u_curves` / `sections`) and optional V-curves (`v_curves` / `guides`),
//! fitted to an exact B-rep NURBS sheet (optionally thickened to a solid).

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_nurbs_surface::{Net, fit};
use nodecraft_solidcore::{Brep, SolidBody};

use super::{BuiltinNode, NodeView, PartEval, section_sketch};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput};

const BODY_NAME: &str = "Network Surface";
const MIN_SAMPLES: usize = 4;
const MAX_SAMPLES: usize = 128;
const THICKEN_EPS: f64 = 1.0e-6;

/// Registered for the `network_surface` contract id.
pub(crate) struct NetworkSurfaceNode;

impl BuiltinNode for NetworkSurfaceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["network_surface"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut raw_u = ctx.input_sections("u_curves");
        if raw_u.is_empty() {
            raw_u = ctx.input_sections("sections");
        }
        let mut raw_v = ctx.input_sections("v_curves");
        if raw_v.is_empty() {
            raw_v = ctx.input_sections("guides");
        }

        if raw_u.len() < 2 {
            return Err(
                "Network Surface requires at least 2 curves connected to u_curves (or sections)."
                    .into(),
            );
        }

        let mut u_polylines = Vec::with_capacity(raw_u.len());
        for section in raw_u {
            let part = section.part?;
            let sketch = section_sketch(&part).ok_or_else(|| {
                format!(
                    "Network Surface u_curve {} must be a sketch or spline curve.",
                    section.from
                )
            })?;
            let poly = extract_world_polyline(&sketch)
                .map_err(|e| format!("Network Surface u_curve {}: {e}", section.from))?;
            u_polylines.push(poly);
        }

        let mut v_polylines = Vec::with_capacity(raw_v.len());
        for section in raw_v {
            let part = section.part?;
            let sketch = section_sketch(&part).ok_or_else(|| {
                format!(
                    "Network Surface v_curve {} must be a sketch or spline curve.",
                    section.from
                )
            })?;
            let poly = extract_world_polyline(&sketch)
                .map_err(|e| format!("Network Surface v_curve {}: {e}", section.from))?;
            v_polylines.push(poly);
        }

        let continuity = parse_continuity(node.values)?;
        let thickness = read_number("network_surface", node.values, "thickness", 0.0).max(0.0);
        if !thickness.is_finite() {
            return Err("Network Surface: thickness must be finite.".into());
        }
        let u_samples = read_sample_count(node.values, "uSamples", 16);
        let v_samples = read_sample_count(node.values, "vSamples", 16);

        // If 4 boundary curves are provided on u_curves with no v_curves and they
        // meet end-to-end in a closed 4-sided loop, partition them into a 2x2 Coons
        // patch: (bottom, top) as U-curves and (left, right) as V-curves.
        let (u_curves, v_curves) = if v_polylines.is_empty() && u_polylines.len() == 4 {
            if let Some((u_pair, v_pair)) = try_split_four_curve_coons(&u_polylines) {
                (u_pair, v_pair)
            } else {
                (u_polylines, v_polylines)
            }
        } else {
            (u_polylines, v_polylines)
        };

        let grid = evaluate_network_grid(&u_curves, &v_curves, u_samples, v_samples, continuity)?;

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = build_nurbs_brep(kernel, u_samples, v_samples, grid, thickness)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Network Surface task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        12
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContinuityMode {
    G0,
    G1,
    G2,
}

fn read_number(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    if let Some(v) = nodecraft_node_contract::resolve_number(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok())))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(v) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(std::borrow::Cow::Borrowed)
        .unwrap_or(std::borrow::Cow::Borrowed(default))
}

fn read_sample_count(values: &serde_json::Value, key: &str, default: usize) -> usize {
    let raw = read_number("network_surface", values, key, default as f64);
    if !raw.is_finite() {
        return default;
    }
    (raw.round() as isize).clamp(MIN_SAMPLES as isize, MAX_SAMPLES as isize) as usize
}

fn parse_continuity(values: &serde_json::Value) -> Result<ContinuityMode, String> {
    let raw = read_text("network_surface", values, "continuity", "g1").trim().to_ascii_lowercase();
    match raw.as_str() {
        "g0" => Ok(ContinuityMode::G0),
        "g1" => Ok(ContinuityMode::G1),
        "g2" => Ok(ContinuityMode::G2),
        other => Err(format!(
            "Network Surface: unsupported continuity {other:?}; expected \"g0\", \"g1\", or \"g2\"."
        )),
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn extract_world_polyline(sketch: &SketchOutput) -> Result<Vec<[f64; 3]>, String> {
    if let Some(pts) = sketch.path_3d_world() {
        let cleaned = dedup_polyline(pts);
        if cleaned.len() >= 2 {
            return Ok(cleaned);
        }
    }

    let mut pieces: Vec<Vec<[f64; 3]>> = Vec::new();
    for (idx, curve) in sketch.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        let raw = sketch.sketch.polyline(idx);
        if raw.len() < 2 {
            continue;
        }
        let world: Vec<[f64; 3]> = raw.into_iter().map(|p| sketch.point(p.x, p.y)).collect();
        pieces.push(world);
    }

    if pieces.is_empty() {
        return Err("curve contains no geometry.".into());
    }

    // Chain pieces end-to-end into one continuous polyline.
    let mut chained = pieces.remove(0);
    while !pieces.is_empty() {
        let tail = *chained.last().expect("non-empty");
        let head = chained[0];
        let mut best_idx = 0;
        let mut best_dist = f64::INFINITY;
        let mut best_mode = 0u8; // 0: append forward, 1: append rev, 2: prepend rev, 3: prepend fwd

        for (i, piece) in pieces.iter().enumerate() {
            let p_start = piece[0];
            let p_end = *piece.last().expect("non-empty");
            let candidates = [
                (dist3(tail, p_start), 0u8),
                (dist3(tail, p_end), 1u8),
                (dist3(head, p_start), 2u8),
                (dist3(head, p_end), 3u8),
            ];
            for (d, mode) in candidates {
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                    best_mode = mode;
                }
            }
        }

        let mut next = pieces.remove(best_idx);
        match best_mode {
            0 => chained.extend_from_slice(&next[1..]),
            1 => {
                next.reverse();
                chained.extend_from_slice(&next[1..]);
            }
            2 => {
                next.reverse();
                next.pop();
                next.extend(chained);
                chained = next;
            }
            _ => {
                next.pop();
                next.extend(chained);
                chained = next;
            }
        }
    }

    let cleaned = dedup_polyline(chained);
    if cleaned.len() < 2 {
        return Err("curve has fewer than 2 distinct points.".into());
    }
    Ok(cleaned)
}

fn dedup_polyline(pts: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for p in pts {
        if out.last().map_or(true, |prev| dist3(*prev, p) > 1.0e-7) {
            out.push(p);
        }
    }
    out
}

/// Arc-length parameterized polyline for fast evaluation at any `t in [0, 1]`.
struct ArcPolyline {
    pts: Vec<[f64; 3]>,
    cum_s: Vec<f64>,
    total_len: f64,
}

impl ArcPolyline {
    fn new(pts: Vec<[f64; 3]>) -> Self {
        let mut cum_s = Vec::with_capacity(pts.len());
        cum_s.push(0.0);
        let mut total = 0.0;
        for pair in pts.windows(2) {
            total += dist3(pair[0], pair[1]);
            cum_s.push(total);
        }
        Self { pts, cum_s, total_len: total }
    }

    fn start(&self) -> [f64; 3] {
        self.pts[0]
    }

    fn end(&self) -> [f64; 3] {
        *self.pts.last().expect("non-empty")
    }

    fn eval(&self, t: f64) -> [f64; 3] {
        let t = t.clamp(0.0, 1.0);
        if self.total_len <= 1.0e-12 || self.pts.len() == 1 {
            return self.pts[0];
        }
        let target = t * self.total_len;
        let idx = match self
            .cum_s
            .binary_search_by(|s| s.partial_cmp(&target).unwrap_or(std::cmp::Ordering::Equal))
        {
            Ok(i) => return self.pts[i],
            Err(i) => i.saturating_sub(1).min(self.pts.len() - 2),
        };
        let s0 = self.cum_s[idx];
        let s1 = self.cum_s[idx + 1];
        let span = (s1 - s0).max(1.0e-12);
        let alpha = ((target - s0) / span).clamp(0.0, 1.0);
        let a = self.pts[idx];
        let b = self.pts[idx + 1];
        [a[0] + (b[0] - a[0]) * alpha, a[1] + (b[1] - a[1]) * alpha, a[2] + (b[2] - a[2]) * alpha]
    }

    /// Approximate normalized arc-length parameter `t in [0, 1]` of the closest point to `q`.
    fn closest_param(&self, q: [f64; 3]) -> f64 {
        if self.total_len <= 1.0e-12 || self.pts.len() < 2 {
            return 0.0;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_s = 0.0;
        for (i, pair) in self.pts.windows(2).enumerate() {
            let a = pair[0];
            let b = pair[1];
            let ab = sub3(b, a);
            let len2 = dot3(ab, ab);
            let frac =
                if len2 > 1.0e-18 { (dot3(sub3(q, a), ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let proj = add3(a, scale3(ab, frac));
            let d = sub3(q, proj);
            let d2 = dot3(d, d);
            if d2 < best_d2 {
                best_d2 = d2;
                let seg_len = self.cum_s[i + 1] - self.cum_s[i];
                best_s = self.cum_s[i] + frac * seg_len;
            }
        }
        (best_s / self.total_len).clamp(0.0, 1.0)
    }
}

/// If 4 curves form a closed 4-sided loop, orient them around the boundary and
/// split into `(U_curves = [bottom, top], V_curves = [left, right])`.
fn try_split_four_curve_coons(
    curves: &[Vec<[f64; 3]>],
) -> Option<(Vec<Vec<[f64; 3]>>, Vec<Vec<[f64; 3]>>)> {
    if curves.len() != 4 {
        return None;
    }

    // Compute overall bounding-box diagonal to scale corner tolerance.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for c in curves {
        for p in c {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    let diag = dist3(lo, hi).max(1.0);
    let corner_tol = (diag * 0.02).max(0.5);

    // Order the 4 curves into a cycle [s0, s1, s2, s3] where end(s_k) ≈ start(s_{k+1}).
    let mut remaining: Vec<Vec<[f64; 3]>> = curves.to_vec();
    let mut ring: Vec<Vec<[f64; 3]>> = Vec::with_capacity(4);
    ring.push(remaining.remove(0));

    while !remaining.is_empty() {
        let tail = *ring.last().unwrap().last().unwrap();
        let mut best_i = 0;
        let mut best_d = f64::INFINITY;
        let mut best_rev = false;
        for (i, c) in remaining.iter().enumerate() {
            let d_fwd = dist3(tail, c[0]);
            if d_fwd < best_d {
                best_d = d_fwd;
                best_i = i;
                best_rev = false;
            }
            let d_rev = dist3(tail, *c.last().unwrap());
            if d_rev < best_d {
                best_d = d_rev;
                best_i = i;
                best_rev = true;
            }
        }
        if best_d > corner_tol {
            return None;
        }
        let mut next = remaining.remove(best_i);
        if best_rev {
            next.reverse();
        }
        ring.push(next);
    }

    // Check closing corner end(s3) ≈ start(s0).
    let close_gap = dist3(*ring[3].last().unwrap(), ring[0][0]);
    if close_gap > corner_tol {
        return None;
    }

    // s0 = bottom (u: 0->1, v=0)
    // s1 = right  (u=1, v: 0->1)
    // s2 = top    (u: 1->0, v=1) => reverse for u: 0->1
    // s3 = left   (u=0, v: 1->0) => reverse for v: 0->1
    let bottom = ring[0].clone();
    let right = ring[1].clone();
    let mut top = ring[2].clone();
    top.reverse();
    let mut left = ring[3].clone();
    left.reverse();

    Some((vec![bottom, top], vec![left, right]))
}

/// Evaluate the Gordon / Coons transfinite surface on a `(u_samples x v_samples)` grid.
fn evaluate_network_grid(
    raw_u: &[Vec<[f64; 3]>],
    raw_v: &[Vec<[f64; 3]>],
    u_samples: usize,
    v_samples: usize,
    continuity: ContinuityMode,
) -> Result<Vec<[f64; 3]>, String> {
    // Orient all U-curves consistently with the first U-curve.
    let mut u_oriented: Vec<Vec<[f64; 3]>> = Vec::with_capacity(raw_u.len());
    u_oriented.push(raw_u[0].clone());
    let ref_dir = sub3(*raw_u[0].last().unwrap(), raw_u[0][0]);
    for c in &raw_u[1..] {
        let mut copy = c.clone();
        let d = sub3(*copy.last().unwrap(), copy[0]);
        if dot3(ref_dir, d) < 0.0 {
            copy.reverse();
        }
        u_oriented.push(copy);
    }

    let u_arcs: Vec<ArcPolyline> = u_oriented.into_iter().map(ArcPolyline::new).collect();

    // Case A: No V-curves -> loft / skin across U-curves.
    if raw_v.is_empty() {
        let v_nodes = uniform_params(u_arcs.len());
        let mut grid = Vec::with_capacity(u_samples * v_samples);
        for i in 0..u_samples {
            let u = (i as f64) / ((u_samples - 1) as f64);
            let col_pts: Vec<[f64; 3]> = u_arcs.iter().map(|c| c.eval(u)).collect();
            for j in 0..v_samples {
                let v = (j as f64) / ((v_samples - 1) as f64);
                grid.push(interp_1d(&v_nodes, &col_pts, v, continuity));
            }
        }
        return Ok(grid);
    }

    // Orient V-curves so each runs from u_arcs[0] toward u_arcs[last].
    let u_first = &u_arcs[0];
    let u_last = u_arcs.last().unwrap();
    let mut v_arcs: Vec<ArcPolyline> = Vec::with_capacity(raw_v.len());
    for c in raw_v {
        let mut copy = c.clone();
        let p0 = copy[0];
        let p1 = *copy.last().unwrap();
        let d0_first = dist3(p0, u_first.eval(u_first.closest_param(p0)));
        let d1_first = dist3(p1, u_first.eval(u_first.closest_param(p1)));
        let d0_last = dist3(p0, u_last.eval(u_last.closest_param(p0)));
        let d1_last = dist3(p1, u_last.eval(u_last.closest_param(p1)));
        if d1_first + d0_last < d0_first + d1_last {
            copy.reverse();
        }
        v_arcs.push(ArcPolyline::new(copy));
    }

    // Case B: Single V-curve guide rail across U-curves.
    if v_arcs.len() == 1 {
        let guide = &v_arcs[0];
        let u0 = u_first.closest_param(guide.start());
        let v_nodes = compute_u_curve_v_positions(&u_arcs, &[guide]);
        let mut grid = Vec::with_capacity(u_samples * v_samples);
        for i in 0..u_samples {
            let u = (i as f64) / ((u_samples - 1) as f64);
            let col_pts: Vec<[f64; 3]> = u_arcs.iter().map(|c| c.eval(u)).collect();
            let col_u0: Vec<[f64; 3]> = u_arcs.iter().map(|c| c.eval(u0)).collect();
            for j in 0..v_samples {
                let v = (j as f64) / ((v_samples - 1) as f64);
                let s_u = interp_1d(&v_nodes, &col_pts, v, continuity);
                let s_u0 = interp_1d(&v_nodes, &col_u0, v, continuity);
                let g = guide.eval(v);
                grid.push(add3(s_u, sub3(g, s_u0)));
            }
        }
        return Ok(grid);
    }

    // Case C: Full Gordon / Coons network (M >= 2 U-curves, N >= 2 V-curves).
    // Sort V-curves by their crossing position along u_first.
    v_arcs.sort_by(|a, b| {
        let pa = u_first.closest_param(a.start());
        let pb = u_first.closest_param(b.start());
        pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
    });

    let v_refs: Vec<&ArcPolyline> = v_arcs.iter().collect();
    let v_nodes = compute_u_curve_v_positions(&u_arcs, &v_refs);
    let u_nodes = compute_v_curve_u_positions(&u_arcs, &v_arcs);

    // Intersection grid P[k][l] = 0.5 * (U_k(u_l) + V_l(v_k)).
    let m = u_arcs.len();
    let n = v_arcs.len();
    let mut cross = vec![vec![[0.0; 3]; n]; m];
    for k in 0..m {
        for l in 0..n {
            let pu = u_arcs[k].eval(u_nodes[l]);
            let pv = v_arcs[l].eval(v_nodes[k]);
            cross[k][l] = scale3(add3(pu, pv), 0.5);
        }
    }

    // Precompute S_V(u_i, v_j) and S_UV(u_i, v_j) cleanly via the shared 1D interpolator.
    let mut grid = Vec::with_capacity(u_samples * v_samples);
    let mut v_eval_cache = vec![vec![[0.0; 3]; n]; v_samples];
    let mut uv_v_interp = vec![vec![[0.0; 3]; n]; v_samples];
    for j in 0..v_samples {
        let v = (j as f64) / ((v_samples - 1) as f64);
        for l in 0..n {
            v_eval_cache[j][l] = v_arcs[l].eval(v);
            let col_cross: Vec<[f64; 3]> = (0..m).map(|k| cross[k][l]).collect();
            uv_v_interp[j][l] = interp_1d(&v_nodes, &col_cross, v, continuity);
        }
    }

    for i in 0..u_samples {
        let u = (i as f64) / ((u_samples - 1) as f64);
        let u_col: Vec<[f64; 3]> = u_arcs.iter().map(|c| c.eval(u)).collect();
        for j in 0..v_samples {
            let v = (j as f64) / ((v_samples - 1) as f64);
            let s_u = interp_1d(&v_nodes, &u_col, v, continuity);
            let s_v = interp_1d(&u_nodes, &v_eval_cache[j], u, continuity);
            let s_uv = interp_1d(&u_nodes, &uv_v_interp[j], u, continuity);
            grid.push(sub3(add3(s_u, s_v), s_uv));
        }
    }

    Ok(grid)
}

fn compute_u_curve_v_positions(u_arcs: &[ArcPolyline], v_arcs: &[&ArcPolyline]) -> Vec<f64> {
    let m = u_arcs.len();
    if m <= 2 {
        return uniform_params(m);
    }
    let mut pos = vec![0.0; m];
    pos[0] = 0.0;
    pos[m - 1] = 1.0;
    for k in 1..(m - 1) {
        let mut sum = 0.0;
        for v_arc in v_arcs {
            let p_start = u_arcs[k].start();
            let p_end = u_arcs[k].end();
            let t0 = v_arc.closest_param(p_start);
            let t1 = v_arc.closest_param(p_end);
            let d0 = dist3(p_start, v_arc.eval(t0));
            let d1 = dist3(p_end, v_arc.eval(t1));
            sum += if d0 <= d1 { t0 } else { t1 };
        }
        pos[k] = (sum / (v_arcs.len() as f64)).clamp(0.0, 1.0);
    }
    ensure_strictly_increasing(&mut pos);
    pos
}

fn compute_v_curve_u_positions(u_arcs: &[ArcPolyline], v_arcs: &[ArcPolyline]) -> Vec<f64> {
    let n = v_arcs.len();
    if n <= 2 {
        return uniform_params(n);
    }
    let mut pos = vec![0.0; n];
    pos[0] = 0.0;
    pos[n - 1] = 1.0;
    for l in 1..(n - 1) {
        let mut sum = 0.0;
        for u_arc in u_arcs {
            let p_start = v_arcs[l].start();
            let p_end = v_arcs[l].end();
            let t0 = u_arc.closest_param(p_start);
            let t1 = u_arc.closest_param(p_end);
            let d0 = dist3(p_start, u_arc.eval(t0));
            let d1 = dist3(p_end, u_arc.eval(t1));
            sum += if d0 <= d1 { t0 } else { t1 };
        }
        pos[l] = (sum / (u_arcs.len() as f64)).clamp(0.0, 1.0);
    }
    ensure_strictly_increasing(&mut pos);
    pos
}

fn ensure_strictly_increasing(params: &mut [f64]) {
    let n = params.len();
    if n <= 2 {
        return;
    }
    let mut valid = true;
    for pair in params.windows(2) {
        if pair[1] <= pair[0] + 1.0e-4 {
            valid = false;
            break;
        }
    }
    if !valid {
        let denom = (n - 1) as f64;
        for (i, slot) in params.iter_mut().enumerate() {
            *slot = (i as f64) / denom;
        }
    }
}

/// Linear-in-values 1D interpolation operator over `nodes` at parameter `t`.
///
/// Being linear in `vals` guarantees that the Gordon Boolean sum
/// `S = S_U + S_V - S_UV` interpolates every U-curve and V-curve identically.
fn interp_1d(nodes: &[f64], vals: &[[f64; 3]], t: f64, continuity: ContinuityMode) -> [f64; 3] {
    let n = vals.len();
    if n == 0 {
        return [0.0; 3];
    }
    if n == 1 {
        return vals[0];
    }
    let t = t.clamp(nodes[0], nodes[n - 1]);

    if n == 2 {
        let span = (nodes[1] - nodes[0]).max(1.0e-12);
        let s = ((t - nodes[0]) / span).clamp(0.0, 1.0);
        let w = match continuity {
            ContinuityMode::G0 => s,
            ContinuityMode::G1 => s * s * (3.0 - 2.0 * s),
            ContinuityMode::G2 => s * s * s * (10.0 + s * (-15.0 + 6.0 * s)),
        };
        return add3(scale3(vals[0], 1.0 - w), scale3(vals[1], w));
    }

    // Find segment index i such that nodes[i] <= t <= nodes[i + 1].
    let mut i = 0;
    while i + 2 < n && t > nodes[i + 1] {
        i += 1;
    }
    let h = (nodes[i + 1] - nodes[i]).max(1.0e-12);
    let s = ((t - nodes[i]) / h).clamp(0.0, 1.0);

    match continuity {
        ContinuityMode::G0 => add3(scale3(vals[i], 1.0 - s), scale3(vals[i + 1], s)),
        ContinuityMode::G1 | ContinuityMode::G2 => {
            // Catmull-Rom / cubic Hermite with linear finite-difference tangents
            // (strictly linear in `vals`, C1 continuous across interior curves).
            let m0 = finite_diff_tangent(nodes, vals, i);
            let m1 = finite_diff_tangent(nodes, vals, i + 1);
            let s2 = s * s;
            let s3 = s2 * s;
            let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
            let h10 = s3 - 2.0 * s2 + s;
            let h01 = -2.0 * s3 + 3.0 * s2;
            let h11 = s3 - s2;
            add3(
                add3(scale3(vals[i], h00), scale3(m0, h10 * h)),
                add3(scale3(vals[i + 1], h01), scale3(m1, h11 * h)),
            )
        }
    }
}

fn finite_diff_tangent(nodes: &[f64], vals: &[[f64; 3]], i: usize) -> [f64; 3] {
    let n = vals.len();
    if i == 0 {
        let dt = (nodes[1] - nodes[0]).max(1.0e-12);
        scale3(sub3(vals[1], vals[0]), 1.0 / dt)
    } else if i + 1 == n {
        let dt = (nodes[n - 1] - nodes[n - 2]).max(1.0e-12);
        scale3(sub3(vals[n - 1], vals[n - 2]), 1.0 / dt)
    } else {
        let dt = (nodes[i + 1] - nodes[i - 1]).max(1.0e-12);
        scale3(sub3(vals[i + 1], vals[i - 1]), 1.0 / dt)
    }
}

fn uniform_params(count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![0.0];
    }
    let denom = (count - 1) as f64;
    (0..count).map(|i| (i as f64) / denom).collect()
}

fn build_nurbs_brep(
    kernel: &mut crate::kernel_pool::Kernel,
    u_count: usize,
    v_count: usize,
    points: Vec<[f64; 3]>,
    thickness: f64,
) -> Result<Brep, String> {
    let net =
        Net::new(u_count, v_count, points).map_err(|e| format!("Network Surface net: {e}"))?;
    let u_params = uniform_params(u_count);
    let v_params = uniform_params(v_count);
    let deg_u = (u_count - 1).min(3);
    let deg_v = (v_count - 1).min(3);

    let surface = fit::interpolate(&net, &u_params, &v_params, (deg_u, deg_v))
        .map_err(|e| format!("Network Surface NURBS fit: {e}"))?;

    let made = kernel
        .with_cx(|cx| scx_make::nurbs_sheet(surface, None, cx))
        .map_err(|e| format!("Network Surface B-rep sheet: {e}"))?;
    let sheet = Brep::new(made.body);

    if thickness > THICKEN_EPS {
        let how = scx_offset::Thicken::Out(Length::from_mm(thickness));
        let done = kernel
            .with_cx(|cx| scx_offset::thicken(sheet.inner(), how, scx_offset::Join::Extend, cx))
            .map_err(|e| format!("Network Surface thicken: {e}"))?;
        Ok(sheet.carry_changes(done.body, &done.changes, &[]))
    } else {
        Ok(sheet)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestNetworkEval {
        u_curves: Vec<(String, Arc<Part>)>,
        v_curves: Vec<(String, Arc<Part>)>,
    }

    impl PartEval for TestNetworkEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(None)
        }
        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }
        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("unused")
        }
        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "u_curves" | "sections" if !self.u_curves.is_empty() => InputState::Active,
                "v_curves" | "guides" if !self.v_curves.is_empty() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }
        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }
        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }
        fn input_sketch(&mut self, _port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            Ok(None)
        }
        fn input_sections(&mut self, port: &str) -> Vec<InputSection> {
            let list = match port {
                "u_curves" | "sections" => &self.u_curves,
                "v_curves" | "guides" => &self.v_curves,
                _ => return Vec::new(),
            };
            list.iter()
                .map(|(from, part)| InputSection { from: from.clone(), part: Ok(part.clone()) })
                .collect()
        }
        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }
        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}
        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }
        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "network-surface-test", 0).map(TaskResult::from)
        }
        fn warn(&mut self, _warnings: Vec<String>) {}
        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}
        fn record_error(&mut self, _message: String) {}
    }

    fn curve_3d_part(pts: Vec<[f64; 3]>) -> Arc<Part> {
        let out = SketchOutput::from_spline_3d(pts, None);
        Arc::new(Part::from_sketch(Arc::new(out)))
    }

    fn arch_x(y: f64, peak_z: f64) -> Arc<Part> {
        let pts = (0..=16)
            .map(|i| {
                let t = (i as f64) / 16.0;
                let x = t * 40.0;
                let z = peak_z * (t * std::f64::consts::PI).sin();
                [x, y, z]
            })
            .collect();
        curve_3d_part(pts)
    }

    fn arch_y(x: f64, peak_z: f64) -> Arc<Part> {
        let pts = (0..=16)
            .map(|i| {
                let t = (i as f64) / 16.0;
                let y = t * 40.0;
                let z = peak_z * (t * std::f64::consts::PI).sin();
                [x, y, z]
            })
            .collect();
        curve_3d_part(pts)
    }

    #[test]
    fn four_curve_coons_patch_produces_valid_brep_sheet() {
        // Four boundary curves forming a closed 40x40 arched Coons boundary.
        let bottom = arch_x(0.0, 5.0);
        let right = arch_y(40.0, 8.0);
        let top = arch_x(40.0, 5.0);
        let left = arch_y(0.0, 8.0);

        let mut ctx = TestNetworkEval {
            u_curves: vec![
                ("c0".into(), bottom),
                ("c1".into(), right),
                ("c2".into(), top),
                ("c3".into(), left),
            ],
            v_curves: Vec::new(),
        };
        let values = serde_json::json!({
            "continuity": "g1",
            "thickness": 0.0,
            "uSamples": 12,
            "vSamples": 12
        });
        let view = NodeView::new("ns-coons", "network_surface", &values, false);
        let part = NetworkSurfaceNode.evaluate(view, &mut ctx).expect("4-curve Coons patch");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[0] - 0.0).abs() < 0.5 && (hi[0] - 40.0).abs() < 0.5);
        assert!((lo[1] - 0.0).abs() < 0.5 && (hi[1] - 40.0).abs() < 0.5);
        assert!(hi[2] >= 7.5, "expected arched Z peak >= 7.5, got {}", hi[2]);
    }

    #[test]
    fn two_section_two_guide_network_surface_produces_valid_brep() {
        let u0 = arch_x(0.0, 6.0);
        let u1 = arch_x(40.0, 10.0);
        let v0 = arch_y(0.0, 4.0);
        let v1 = arch_y(40.0, 4.0);

        let mut ctx = TestNetworkEval {
            u_curves: vec![("u0".into(), u0), ("u1".into(), u1)],
            v_curves: vec![("v0".into(), v0), ("v1".into(), v1)],
        };
        let values = serde_json::json!({
            "continuity": "g1",
            "thickness": 0.0,
            "uSamples": 14,
            "vSamples": 14
        });
        let view = NodeView::new("ns-gordon", "network_surface", &values, false);
        let part =
            NetworkSurfaceNode.evaluate(view, &mut ctx).expect("2-section + 2-guide network");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[0] - 0.0).abs() < 0.5 && (hi[0] - 40.0).abs() < 0.5);
        assert!((lo[1] - 0.0).abs() < 0.5 && (hi[1] - 40.0).abs() < 0.5);
        assert!(hi[2] >= 9.5, "expected max Z >= 9.5, got {}", hi[2]);
    }
}
