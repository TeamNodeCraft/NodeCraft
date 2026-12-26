//! Pure-Rust deterministic motion discovery and trajectory planning.
//!
//! Provides two complementary planners:
//! - **RRT-Connect** ([`plan_rrt_connect`], [`plan_motion_rrt_with_scene`]):
//!   bidirectional rapidly-exploring random tree in normalized joint space with
//!   greedy + randomized shortcut smoothing.
//! - **Cross-Entropy Method (CEM)** ([`plan_motion_optimize`],
//!   [`plan_motion_optimize_rapier`]): deterministic parallel elite-evolution
//!   trajectory optimizer over spline knots (or periodic gaits for
//!   [`MotionPlanObjective::WalkForward`]).

use crate::{BodyMotion, M_TO_MM, MM_TO_M, PhysicsScene, RapierWorld, matrix_mm_to_pose};
use rapier3d_f64::parry::query;
use rapier3d_f64::prelude::{Pose, SharedShape};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Motion planning algorithm selector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MotionPlanMode {
    #[default]
    RrtConnect,
    Optimize,
}

/// High-level physical objective for trajectory optimization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MotionPlanObjective {
    #[default]
    ReachTarget,
    WalkForward,
    KeepUpright,
}

/// Specification of one controllable joint / channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionPlanJointSpec {
    pub name: String,
    pub min_val: f64,
    pub max_val: f64,
    pub start_val: f64,
    pub goal_val: f64,
}

impl MotionPlanJointSpec {
    fn bounds(&self) -> (f64, f64) {
        if self.min_val <= self.max_val {
            (self.min_val, self.max_val)
        } else {
            (self.max_val, self.min_val)
        }
    }

    fn normalize(&self, val: f64) -> f64 {
        let (lo, hi) = self.bounds();
        let span = hi - lo;
        if span <= 1.0e-12 { 0.0 } else { ((val - lo) / span).clamp(0.0, 1.0) }
    }

    fn denormalize(&self, u: f64) -> f64 {
        let (lo, hi) = self.bounds();
        lo + (hi - lo) * u.clamp(0.0, 1.0)
    }
}

/// Input request for [`plan_rrt_connect`], [`plan_motion_rrt_with_scene`],
/// [`plan_motion_optimize`], and [`plan_motion_optimize_rapier`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionPlanRequest {
    #[serde(default)]
    pub mode: MotionPlanMode,
    #[serde(default)]
    pub objective: MotionPlanObjective,
    pub joints: Vec<MotionPlanJointSpec>,
    #[serde(default = "default_duration_sec")]
    pub duration_sec: f64,
    #[serde(default)]
    pub clearance_mm: f64,
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracked_body: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_mm: Option<[f64; 3]>,
    #[serde(default = "default_knots_per_joint")]
    pub knots_per_joint: usize,
}

fn default_duration_sec() -> f64 {
    2.0
}

fn default_iterations() -> usize {
    200
}

fn default_seed() -> u64 {
    42
}

fn default_knots_per_joint() -> usize {
    4
}

/// One planned joint trajectory channel in both structured `(t, value)` and
/// compact `"t:v, ..."` string formats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlannedChannel {
    pub name: String,
    pub keyframes: String,
    pub keys: Vec<(f64, f64)>,
}

/// Result returned by both RRT-Connect and CEM optimization planners.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MotionPlanResult {
    pub ok: bool,
    pub mode: MotionPlanMode,
    pub collision_free: bool,
    pub best_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_error_mm: Option<f64>,
    pub iterations_run: usize,
    pub duration_sec: f64,
    pub channels: Vec<PlannedChannel>,
    pub summary: String,
}

/// Scalar rollout evaluation returned by a trajectory evaluator callback in
/// [`plan_motion_optimize`]. Lower `cost` is better.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RolloutScore {
    pub cost: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_error_mm: Option<f64>,
    pub collision_free: bool,
}

// ---------------------------------------------------------------------------
// Deterministic xorshift64* PRNG
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        s = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        s = (s ^ (s >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        s ^= s >> 31;
        if s == 0 {
            s = 0xD1B5_4A32_D192_ED03;
        }
        Self { state: s }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 { 0 } else { (self.next_u64() as usize) % bound }
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1.0e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Keyframe formatting & piecewise-linear sampling
// ---------------------------------------------------------------------------

fn fmt_compact(v: f64) -> String {
    let rounded = (v * 10_000.0).round() / 10_000.0;
    let clean = if rounded == 0.0 { 0.0 } else { rounded };
    let mut s = format!("{clean:.4}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    s
}

/// Format `(time_sec, value)` keyframes into `"t:v, ..."` notation.
#[must_use]
pub fn format_keyframes(keys: &[(f64, f64)]) -> String {
    keys.iter()
        .map(|&(t, v)| format!("{}:{}", fmt_compact(t), fmt_compact(v)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Evaluate a sorted slice of `(time_sec, value)` keyframes at time `t` using
/// clamped piecewise-linear interpolation.
#[must_use]
pub fn sample_channel(keys: &[(f64, f64)], t: f64) -> f64 {
    if keys.is_empty() {
        return 0.0;
    }
    if keys.len() == 1 || t <= keys[0].0 {
        return keys[0].1;
    }
    let last = keys[keys.len() - 1];
    if t >= last.0 {
        return last.1;
    }
    let idx = keys.partition_point(|&(kt, _)| kt <= t);
    let i1 = idx.min(keys.len() - 1);
    let i0 = i1.saturating_sub(1);
    let (t0, v0) = keys[i0];
    let (t1, v1) = keys[i1];
    let dt = t1 - t0;
    if dt <= 1.0e-12 {
        v1
    } else {
        let alpha = ((t - t0) / dt).clamp(0.0, 1.0);
        v0 + (v1 - v0) * alpha
    }
}

fn build_channels_from_keys(
    joints: &[MotionPlanJointSpec],
    per_joint_keys: Vec<Vec<(f64, f64)>>,
) -> Vec<PlannedChannel> {
    joints
        .iter()
        .zip(per_joint_keys)
        .map(|(joint, keys)| PlannedChannel {
            name: joint.name.clone(),
            keyframes: format_keyframes(&keys),
            keys,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Mode A: Deterministic RRT-Connect + shortcut smoothing
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RrtNode {
    q_norm: Vec<f64>,
    parent: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExtendStatus {
    Trapped,
    Advanced,
    Reached,
}

fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    dist_sq(a, b).sqrt()
}

fn nearest_index(tree: &[RrtNode], q: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_d2 = f64::INFINITY;
    for (i, node) in tree.iter().enumerate() {
        let d2 = dist_sq(&node.q_norm, q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    best_i
}

fn trace_path(tree: &[RrtNode], mut idx: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    loop {
        out.push(tree[idx].q_norm.clone());
        match tree[idx].parent {
            Some(p) => idx = p,
            None => break,
        }
    }
    out.reverse();
    out
}

fn denormalize_point(joints: &[MotionPlanJointSpec], q_norm: &[f64], buf: &mut [f64]) {
    for (i, joint) in joints.iter().enumerate() {
        buf[i] = joint.denormalize(q_norm[i]);
    }
}

fn segment_is_free<F>(
    joints: &[MotionPlanJointSpec],
    a: &[f64],
    b: &[f64],
    edge_step: f64,
    is_free: &F,
    scratch: &mut [f64],
) -> bool
where
    F: Fn(&[f64]) -> bool,
{
    let d = dist(a, b);
    let steps = ((d / edge_step).ceil() as usize).max(1);
    for s in 1..=steps {
        let alpha = s as f64 / steps as f64;
        for (i, joint) in joints.iter().enumerate() {
            let u = a[i] + (b[i] - a[i]) * alpha;
            scratch[i] = joint.denormalize(u);
        }
        if !is_free(scratch) {
            return false;
        }
    }
    true
}

fn extend_tree<F>(
    tree: &mut Vec<RrtNode>,
    target: &[f64],
    step_size: f64,
    edge_step: f64,
    joints: &[MotionPlanJointSpec],
    is_free: &F,
    scratch: &mut [f64],
) -> ExtendStatus
where
    F: Fn(&[f64]) -> bool,
{
    let near_idx = nearest_index(tree, target);
    let q_near = &tree[near_idx].q_norm;
    let d = dist(q_near, target);
    if d <= 1.0e-9 {
        return ExtendStatus::Reached;
    }
    let (q_new, reached) = if d <= step_size {
        (target.to_vec(), true)
    } else {
        let scale = step_size / d;
        let q: Vec<f64> = q_near
            .iter()
            .zip(target.iter())
            .map(|(a, b)| (a + (b - a) * scale).clamp(0.0, 1.0))
            .collect();
        (q, false)
    };
    if !segment_is_free(joints, q_near, &q_new, edge_step, is_free, scratch) {
        return ExtendStatus::Trapped;
    }
    tree.push(RrtNode { q_norm: q_new, parent: Some(near_idx) });
    if reached { ExtendStatus::Reached } else { ExtendStatus::Advanced }
}

fn connect_tree<F>(
    tree: &mut Vec<RrtNode>,
    target: &[f64],
    step_size: f64,
    edge_step: f64,
    joints: &[MotionPlanJointSpec],
    is_free: &F,
    scratch: &mut [f64],
) -> ExtendStatus
where
    F: Fn(&[f64]) -> bool,
{
    loop {
        match extend_tree(tree, target, step_size, edge_step, joints, is_free, scratch) {
            ExtendStatus::Advanced => continue,
            status => return status,
        }
    }
}

fn smooth_path<F>(
    mut path: Vec<Vec<f64>>,
    joints: &[MotionPlanJointSpec],
    edge_step: f64,
    is_free: &F,
    rng: &mut XorShift64Star,
    scratch: &mut [f64],
) -> Vec<Vec<f64>>
where
    F: Fn(&[f64]) -> bool,
{
    if path.len() <= 2 {
        return path;
    }
    // Pass 1: greedy forward shortcutting from each retained anchor.
    let mut greedy = Vec::with_capacity(path.len());
    let mut i = 0usize;
    greedy.push(path[0].clone());
    while i + 1 < path.len() {
        let mut furthest = i + 1;
        for j in ((i + 2)..path.len()).rev() {
            if segment_is_free(joints, &path[i], &path[j], edge_step, is_free, scratch) {
                furthest = j;
                break;
            }
        }
        greedy.push(path[furthest].clone());
        i = furthest;
    }
    path = greedy;

    // Pass 2: randomized shortcut attempts to eliminate remaining bends.
    let attempts = (path.len() * 8).clamp(16, 64);
    for _ in 0..attempts {
        if path.len() <= 2 {
            break;
        }
        let a = rng.next_usize(path.len());
        let b = rng.next_usize(path.len());
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if hi <= lo + 1 {
            continue;
        }
        if segment_is_free(joints, &path[lo], &path[hi], edge_step, is_free, scratch) {
            path.drain((lo + 1)..hi);
        }
    }
    path
}

fn waypoints_to_channels(
    joints: &[MotionPlanJointSpec],
    waypoints_norm: &[Vec<f64>],
    duration_sec: f64,
) -> Vec<PlannedChannel> {
    let duration = duration_sec.max(1.0e-3);
    let mut cum_len = Vec::with_capacity(waypoints_norm.len());
    cum_len.push(0.0);
    for w in waypoints_norm.windows(2) {
        let prev = *cum_len.last().unwrap_or(&0.0);
        cum_len.push(prev + dist(&w[0], &w[1]));
    }
    let total = *cum_len.last().unwrap_or(&0.0);
    let times: Vec<f64> = if total <= 1.0e-12 {
        let n = waypoints_norm.len().max(2);
        (0..waypoints_norm.len()).map(|i| duration * (i as f64) / ((n - 1) as f64)).collect()
    } else {
        cum_len.iter().map(|&s| duration * (s / total)).collect()
    };

    let mut per_joint_keys: Vec<Vec<(f64, f64)>> =
        (0..joints.len()).map(|_| Vec::with_capacity(waypoints_norm.len())).collect();
    for (wp_idx, wp) in waypoints_norm.iter().enumerate() {
        let t = times[wp_idx];
        for (j, joint) in joints.iter().enumerate() {
            per_joint_keys[j].push((t, joint.denormalize(wp[j])));
        }
    }
    build_channels_from_keys(joints, per_joint_keys)
}

/// Plan a collision-free joint-space trajectory from `start_val` to `goal_val`
/// using a deterministic seeded bidirectional RRT-Connect planner with greedy
/// and randomized shortcut smoothing.
///
/// `is_free(q)` receives a joint-space configuration slice of length
/// `req.joints.len()` and must return `true` iff the configuration is
/// collision-free.
pub fn plan_rrt_connect<F>(req: &MotionPlanRequest, is_free: F) -> MotionPlanResult
where
    F: Fn(&[f64]) -> bool,
{
    let duration_sec = req.duration_sec.max(1.0e-3);
    let dim = req.joints.len();
    if dim == 0 {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::RrtConnect,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: "RRT-Connect requires at least one joint".to_owned(),
        };
    }

    let start_norm: Vec<f64> = req.joints.iter().map(|j| j.normalize(j.start_val)).collect();
    let goal_norm: Vec<f64> = req.joints.iter().map(|j| j.normalize(j.goal_val)).collect();
    let mut scratch = vec![0.0; dim];

    denormalize_point(&req.joints, &start_norm, &mut scratch);
    if !is_free(&scratch) {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::RrtConnect,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: "Start configuration is in collision".to_owned(),
        };
    }

    denormalize_point(&req.joints, &goal_norm, &mut scratch);
    if !is_free(&scratch) {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::RrtConnect,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: "Goal configuration is in collision".to_owned(),
        };
    }

    let diag = (dim as f64).sqrt();
    let step_size = (0.09 * diag).clamp(0.06, 0.25);
    let edge_step = (0.015 * diag).clamp(0.01, 0.04);

    // Direct straight-line fast path.
    if segment_is_free(&req.joints, &start_norm, &goal_norm, edge_step, &is_free, &mut scratch) {
        let waypoints = vec![start_norm, goal_norm];
        let path_len = dist(&waypoints[0], &waypoints[1]);
        let channels = waypoints_to_channels(&req.joints, &waypoints, duration_sec);
        return MotionPlanResult {
            ok: true,
            mode: MotionPlanMode::RrtConnect,
            collision_free: true,
            best_score: path_len,
            goal_error_mm: Some(0.0),
            iterations_run: 1,
            duration_sec,
            channels,
            summary: format!("Direct collision-free path found ({dim} DOF, 2 waypoints)"),
        };
    }

    let mut rng = XorShift64Star::new(req.seed);
    let max_iters = req.iterations.max(1);
    let mut tree_a = vec![RrtNode { q_norm: start_norm.clone(), parent: None }];
    let mut tree_b = vec![RrtNode { q_norm: goal_norm.clone(), parent: None }];
    let mut swapped = false;
    let mut found_path: Option<Vec<Vec<f64>>> = None;
    let mut iterations_run = 0usize;

    for iter in 0..max_iters {
        iterations_run = iter + 1;
        let q_rand: Vec<f64> = if rng.next_f64() < 0.08 {
            tree_b[0].q_norm.clone()
        } else {
            (0..dim).map(|_| rng.next_f64()).collect()
        };

        let status = extend_tree(
            &mut tree_a,
            &q_rand,
            step_size,
            edge_step,
            &req.joints,
            &is_free,
            &mut scratch,
        );
        if status != ExtendStatus::Trapped {
            let q_new = tree_a.last().unwrap().q_norm.clone();
            let connect_status = connect_tree(
                &mut tree_b,
                &q_new,
                step_size,
                edge_step,
                &req.joints,
                &is_free,
                &mut scratch,
            );
            if connect_status == ExtendStatus::Reached {
                let mut path_a = trace_path(&tree_a, tree_a.len() - 1);
                let mut path_b = trace_path(&tree_b, tree_b.len() - 1);
                let full = if !swapped {
                    // tree_a is start, tree_b is goal.
                    path_b.reverse();
                    if !path_b.is_empty() && dist(&path_a[path_a.len() - 1], &path_b[0]) <= 1.0e-9 {
                        path_b.remove(0);
                    }
                    path_a.extend(path_b);
                    path_a
                } else {
                    // tree_b is start, tree_a is goal.
                    path_a.reverse();
                    if !path_a.is_empty() && dist(&path_b[path_b.len() - 1], &path_a[0]) <= 1.0e-9 {
                        path_a.remove(0);
                    }
                    path_b.extend(path_a);
                    path_b
                };
                found_path = Some(full);
                break;
            }
        }

        std::mem::swap(&mut tree_a, &mut tree_b);
        swapped = !swapped;
    }

    let Some(raw_path) = found_path else {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::RrtConnect,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run,
            duration_sec,
            channels: Vec::new(),
            summary: format!(
                "RRT-Connect did not find a collision-free path within {iterations_run} iterations"
            ),
        };
    };

    let raw_len = raw_path.len();
    let smoothed = smooth_path(raw_path, &req.joints, edge_step, &is_free, &mut rng, &mut scratch);
    let path_len: f64 = smoothed.windows(2).map(|w| dist(&w[0], &w[1])).sum();
    let channels = waypoints_to_channels(&req.joints, &smoothed, duration_sec);

    MotionPlanResult {
        ok: true,
        mode: MotionPlanMode::RrtConnect,
        collision_free: true,
        best_score: path_len,
        goal_error_mm: Some(0.0),
        iterations_run,
        duration_sec,
        channels,
        summary: format!(
            "RRT-Connect found collision-free path in {iterations_run} iterations ({raw_len} -> {} waypoints)",
            smoothed.len()
        ),
    }
}

/// Convenience wrapper around [`plan_rrt_connect`] that checks minimum body-pair
/// clearance using `parry3d-f64` contact queries against `scene`.
///
/// `pose_fn(q)` maps a joint configuration slice `q` to one row-major 4x4 mm
/// affine transform matrix per entry in `scene.bodies`.
pub fn plan_motion_rrt_with_scene<F>(
    scene: &PhysicsScene,
    req: &MotionPlanRequest,
    pose_fn: F,
) -> MotionPlanResult
where
    F: Fn(&[f64]) -> Vec<[[f64; 4]; 4]>,
{
    let mut shapes: Vec<SharedShape> = Vec::with_capacity(scene.bodies.len());
    for body in &scene.bodies {
        match body.shape.to_shared_shape() {
            Ok(s) => shapes.push(s),
            Err(err) => {
                return MotionPlanResult {
                    ok: false,
                    mode: MotionPlanMode::RrtConnect,
                    collision_free: false,
                    best_score: f64::INFINITY,
                    goal_error_mm: None,
                    iterations_run: 0,
                    duration_sec: req.duration_sec.max(1.0e-3),
                    channels: Vec::new(),
                    summary: format!("Failed to build collider for {:?}: {err}", body.id),
                };
            }
        }
    }

    let id_to_idx: HashMap<&str, usize> =
        scene.bodies.iter().enumerate().map(|(i, b)| (b.id.as_str(), i)).collect();
    let mut adjacent: HashSet<(usize, usize)> = HashSet::new();
    for joint in &scene.joints {
        if let (Some(&p), Some(&c)) =
            (id_to_idx.get(joint.parent.as_str()), id_to_idx.get(joint.child.as_str()))
        {
            adjacent.insert((p, c));
            adjacent.insert((c, p));
        }
    }

    let min_clearance_mm = req.clearance_mm;
    let prediction = min_clearance_mm.max(0.0) * MM_TO_M + 1.0e-4;

    plan_rrt_connect(req, |q| {
        let mats = pose_fn(q);
        if mats.len() != scene.bodies.len() {
            return false;
        }
        let poses: Vec<Pose> = mats.iter().copied().map(matrix_mm_to_pose).collect();
        for i in 0..scene.bodies.len() {
            for j in (i + 1)..scene.bodies.len() {
                if scene.bodies[i].motion == BodyMotion::Fixed
                    && scene.bodies[j].motion == BodyMotion::Fixed
                {
                    continue;
                }
                if !scene.allow_adjacent_collision && adjacent.contains(&(i, j)) {
                    continue;
                }
                if let Ok(Some(contact)) = query::contact(
                    &poses[i],
                    shapes[i].as_ref(),
                    &poses[j],
                    shapes[j].as_ref(),
                    prediction,
                ) {
                    let clearance_mm = contact.dist * M_TO_MM;
                    if clearance_mm < min_clearance_mm - 1.0e-6 {
                        return false;
                    }
                }
            }
        }
        true
    })
}

// ---------------------------------------------------------------------------
// Mode B: Parallel Deterministic Cross-Entropy Method (CEM) optimizer
// ---------------------------------------------------------------------------

fn decode_candidate_to_keys(
    req: &MotionPlanRequest,
    params: &[f64],
    duration_sec: f64,
) -> Vec<Vec<(f64, f64)>> {
    let knots = req.knots_per_joint.max(2);
    match req.objective {
        MotionPlanObjective::WalkForward => {
            // 3 parameters per joint: (offset, amplitude, phase).
            let sample_knots = knots.max(6);
            let omega =
                std::f64::consts::TAU * (duration_sec.max(1.0) / 1.0).min(4.0) / duration_sec;
            req.joints
                .iter()
                .enumerate()
                .map(|(j, joint)| {
                    let (lo, hi) = joint.bounds();
                    let offset = params[j * 3].clamp(lo, hi);
                    let amp = params[j * 3 + 1].clamp(0.0, 0.5 * (hi - lo));
                    let phase = params[j * 3 + 2];
                    (0..sample_knots)
                        .map(|k| {
                            let t = duration_sec * (k as f64) / ((sample_knots - 1) as f64);
                            let v = if k == 0 {
                                joint.start_val.clamp(lo, hi)
                            } else {
                                (offset + amp * (omega * t + phase).sin()).clamp(lo, hi)
                            };
                            (t, v)
                        })
                        .collect()
                })
                .collect()
        }
        MotionPlanObjective::ReachTarget | MotionPlanObjective::KeepUpright => {
            let free_knots = knots - 1;
            req.joints
                .iter()
                .enumerate()
                .map(|(j, joint)| {
                    let (lo, hi) = joint.bounds();
                    let mut keys = Vec::with_capacity(knots);
                    keys.push((0.0, joint.start_val.clamp(lo, hi)));
                    for m in 0..free_knots {
                        let t = duration_sec * ((m + 1) as f64) / (free_knots as f64);
                        let v = params[j * free_knots + m].clamp(lo, hi);
                        keys.push((t, v));
                    }
                    keys
                })
                .collect()
        }
    }
}

fn initial_cem_distribution(req: &MotionPlanRequest) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut mean = Vec::new();
    let mut std = Vec::new();
    let mut lo_bounds = Vec::new();
    let mut hi_bounds = Vec::new();

    match req.objective {
        MotionPlanObjective::WalkForward => {
            for joint in &req.joints {
                let (lo, hi) = joint.bounds();
                let span = (hi - lo).max(1.0e-6);
                let mid = 0.5 * (lo + hi);
                // offset
                mean.push(mid);
                std.push(0.25 * span);
                lo_bounds.push(lo);
                hi_bounds.push(hi);
                // amplitude
                mean.push(0.2 * span);
                std.push(0.2 * span);
                lo_bounds.push(0.0);
                hi_bounds.push(0.5 * span);
                // phase
                mean.push(0.0);
                std.push(std::f64::consts::FRAC_PI_2);
                lo_bounds.push(-std::f64::consts::PI);
                hi_bounds.push(std::f64::consts::PI);
            }
        }
        MotionPlanObjective::ReachTarget | MotionPlanObjective::KeepUpright => {
            let free_knots = req.knots_per_joint.max(2) - 1;
            for joint in &req.joints {
                let (lo, hi) = joint.bounds();
                let span = (hi - lo).max(1.0e-6);
                let start = joint.start_val.clamp(lo, hi);
                let goal = joint.goal_val.clamp(lo, hi);
                for m in 0..free_knots {
                    let u = (m + 1) as f64 / free_knots as f64;
                    mean.push(start + (goal - start) * u);
                    std.push(0.35 * span);
                    lo_bounds.push(lo);
                    hi_bounds.push(hi);
                }
            }
        }
    }

    (mean, std, lo_bounds, hi_bounds)
}

fn rank_cost(score: RolloutScore) -> f64 {
    if !score.cost.is_finite() {
        f64::INFINITY
    } else if score.collision_free {
        score.cost
    } else {
        score.cost + 1.0e6
    }
}

/// Optimize joint trajectory knots in parallel using a deterministic
/// Cross-Entropy Method (CEM) / Elite Evolution Strategy.
///
/// `evaluate(per_joint_keys)` scores a candidate trajectory (one
/// `Vec<(time_sec, value)>` per joint) and returns a [`RolloutScore`].
pub fn plan_motion_optimize<F>(req: &MotionPlanRequest, evaluate: F) -> MotionPlanResult
where
    F: Fn(&[Vec<(f64, f64)>]) -> RolloutScore + Sync,
{
    let duration_sec = req.duration_sec.max(1.0e-3);
    if req.joints.is_empty() {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::Optimize,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: "CEM optimization requires at least one joint".to_owned(),
        };
    }

    let (mut mean, mut std, lo_bounds, hi_bounds) = initial_cem_distribution(req);
    let dim = mean.len();
    let generations = req.iterations.max(1);
    let pop_size = (dim * 4).clamp(16, 40);
    let elite_count = (pop_size / 4).clamp(3, pop_size);
    let alpha = 0.7;

    let mut rng = XorShift64Star::new(req.seed);
    let mut best_params = mean.clone();
    let mut best_score =
        RolloutScore { cost: f64::INFINITY, goal_error_mm: None, collision_free: false };
    let mut iterations_run = 0usize;

    for generation in 0..generations {
        iterations_run = generation + 1;
        // Generate all candidate parameter vectors deterministically before
        // parallel evaluation so results are bit-for-bit reproducible.
        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(pop_size);
        candidates.push(mean.clone());
        if generation > 0 && candidates.len() < pop_size {
            candidates.push(best_params.clone());
        }
        while candidates.len() < pop_size {
            let cand: Vec<f64> = (0..dim)
                .map(|d| {
                    let v = mean[d] + std[d] * rng.next_normal();
                    v.clamp(lo_bounds[d], hi_bounds[d])
                })
                .collect();
            candidates.push(cand);
        }

        let scores: Vec<RolloutScore> = candidates
            .par_iter()
            .map(|cand| {
                let keys = decode_candidate_to_keys(req, cand, duration_sec);
                evaluate(&keys)
            })
            .collect();

        let mut order: Vec<usize> = (0..pop_size).collect();
        order.sort_by(|&a, &b| {
            rank_cost(scores[a]).total_cmp(&rank_cost(scores[b])).then_with(|| a.cmp(&b))
        });

        let top_idx = order[0];
        if rank_cost(scores[top_idx]) < rank_cost(best_score) {
            best_score = scores[top_idx];
            best_params = candidates[top_idx].clone();
        }

        // Update mean & std from elites.
        for d in 0..dim {
            let mut sum = 0.0;
            for &idx in &order[..elite_count] {
                sum += candidates[idx][d];
            }
            let e_mean = sum / elite_count as f64;
            let mut var = 0.0;
            for &idx in &order[..elite_count] {
                let diff = candidates[idx][d] - e_mean;
                var += diff * diff;
            }
            let e_std = (var / elite_count as f64).sqrt();
            let span = (hi_bounds[d] - lo_bounds[d]).max(1.0e-6);
            let min_std = 0.005 * span;
            let max_std = 0.5 * span;
            mean[d] = (alpha * e_mean + (1.0 - alpha) * mean[d]).clamp(lo_bounds[d], hi_bounds[d]);
            std[d] = (alpha * e_std + (1.0 - alpha) * std[d]).clamp(min_std, max_std);
        }

        if best_score.collision_free
            && let Some(err) = best_score.goal_error_mm
            && err < 0.25
            && generation >= 3
        {
            break;
        }
    }

    let best_keys = decode_candidate_to_keys(req, &best_params, duration_sec);
    let channels = build_channels_from_keys(&req.joints, best_keys);
    let ok = best_score.cost.is_finite();

    let summary = match best_score.goal_error_mm {
        Some(err) => format!(
            "CEM optimized {} channels over {iterations_run} generations (cost={:.3}, goal_error={err:.2} mm)",
            channels.len(),
            best_score.cost
        ),
        None => format!(
            "CEM optimized {} channels over {iterations_run} generations (cost={:.3})",
            channels.len(),
            best_score.cost
        ),
    };

    MotionPlanResult {
        ok,
        mode: MotionPlanMode::Optimize,
        collision_free: best_score.collision_free,
        best_score: best_score.cost,
        goal_error_mm: best_score.goal_error_mm,
        iterations_run,
        duration_sec,
        channels,
        summary,
    }
}

/// Optimize joint trajectories directly against a live `rapier3d-f64` physics
/// simulation by rolling out fresh [`RapierWorld`] instances in parallel.
///
/// `apply_fn(&mut world, q, t_sec)` applies the interpolated joint values `q`
/// at time `t_sec` (e.g., driving kinematic bodies or updating joint motors)
/// immediately before each fixed `1/60 s` physics step.
pub fn plan_motion_optimize_rapier<F>(
    scene: &PhysicsScene,
    req: &MotionPlanRequest,
    apply_fn: F,
) -> MotionPlanResult
where
    F: Fn(&mut RapierWorld, &[f64], f64) + Sync,
{
    let duration_sec = req.duration_sec.max(1.0e-3);
    if let Err(err) = RapierWorld::build(scene) {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::Optimize,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: format!("Failed to build RapierWorld: {err}"),
        };
    }

    let tracked_id: Option<String> = req
        .tracked_body
        .clone()
        .or_else(|| {
            scene.bodies.iter().find(|b| b.motion == BodyMotion::Dynamic).map(|b| b.id.clone())
        })
        .or_else(|| scene.bodies.first().map(|b| b.id.clone()));

    let Some(tracked_id) = tracked_id else {
        return MotionPlanResult {
            ok: false,
            mode: MotionPlanMode::Optimize,
            collision_free: false,
            best_score: f64::INFINITY,
            goal_error_mm: None,
            iterations_run: 0,
            duration_sec,
            channels: Vec::new(),
            summary: "PhysicsScene has no bodies to track".to_owned(),
        };
    };

    let dt = 1.0 / 60.0;
    let steps = (duration_sec / dt).ceil().max(1.0) as usize;
    let target_mm = req.target_mm.unwrap_or([0.0, 0.0, 0.0]);
    let objective = req.objective;

    plan_motion_optimize(req, |per_joint_keys| {
        let Ok(mut world) = RapierWorld::build(scene) else {
            return RolloutScore {
                cost: f64::INFINITY,
                goal_error_mm: None,
                collision_free: false,
            };
        };

        let Some(init_pose) = world.pose(&tracked_id) else {
            return RolloutScore {
                cost: f64::INFINITY,
                goal_error_mm: None,
                collision_free: false,
            };
        };
        let init_pos = init_pose.pos_mm;
        let mut q = vec![0.0; per_joint_keys.len()];
        let mut min_z = init_pos[2];
        let mut tilt_accum = 0.0;
        let mut z_drop_accum = 0.0;

        for step in 0..steps {
            let t = step as f64 * dt;
            for (j, keys) in per_joint_keys.iter().enumerate() {
                q[j] = sample_channel(keys, t);
            }
            apply_fn(&mut world, &q, t);
            world.step(dt);

            if let Some(pose) = world.pose(&tracked_id) {
                min_z = min_z.min(pose.pos_mm[2]);
                let up_z = pose.matrix_mm[2][2];
                tilt_accum += (1.0 - up_z).max(0.0);
                z_drop_accum += (init_pos[2] - pose.pos_mm[2]).max(0.0);
            }
        }

        let Some(final_pose) = world.pose(&tracked_id) else {
            return RolloutScore {
                cost: f64::INFINITY,
                goal_error_mm: None,
                collision_free: false,
            };
        };
        let p = final_pose.pos_mm;

        match objective {
            MotionPlanObjective::ReachTarget => {
                let dx = p[0] - target_mm[0];
                let dy = p[1] - target_mm[1];
                let dz = p[2] - target_mm[2];
                let err_mm = (dx * dx + dy * dy + dz * dz).sqrt();
                RolloutScore { cost: err_mm, goal_error_mm: Some(err_mm), collision_free: true }
            }
            MotionPlanObjective::WalkForward => {
                let forward_dx = p[0] - init_pos[0];
                let min_allowed_z = init_pos[2] * 0.5;
                let upright = min_z >= min_allowed_z;
                let fallen_penalty =
                    if upright { 0.0 } else { (min_allowed_z - min_z) * 50.0 + 500.0 };
                let tilt_penalty = (tilt_accum / steps as f64) * 100.0;
                RolloutScore {
                    cost: -forward_dx + fallen_penalty + tilt_penalty,
                    goal_error_mm: None,
                    collision_free: upright,
                }
            }
            MotionPlanObjective::KeepUpright => {
                let avg_tilt = tilt_accum / steps as f64;
                let avg_drop = z_drop_accum / steps as f64;
                RolloutScore {
                    cost: avg_tilt * 1000.0 + avg_drop,
                    goal_error_mm: Some(avg_drop),
                    collision_free: true,
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CollisionShape, RigidBodySpec};

    fn translation_matrix_mm(x: f64, y: f64, z: f64) -> [[f64; 4]; 4] {
        [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]
    }

    #[test]
    fn rrt_connect_navigates_around_obstacle_and_smooths() {
        // 2D joint space [0..100, 0..100] with a tall central wall blocking the
        // direct path from (10, 50) to (90, 50).
        let is_free = |q: &[f64]| -> bool {
            let x = q[0];
            let y = q[1];
            let in_wall = (40.0..=60.0).contains(&x) && (18.0..=82.0).contains(&y);
            !in_wall
        };

        let req = MotionPlanRequest {
            mode: MotionPlanMode::RrtConnect,
            objective: MotionPlanObjective::ReachTarget,
            joints: vec![
                MotionPlanJointSpec {
                    name: "x".into(),
                    min_val: 0.0,
                    max_val: 100.0,
                    start_val: 10.0,
                    goal_val: 90.0,
                },
                MotionPlanJointSpec {
                    name: "y".into(),
                    min_val: 0.0,
                    max_val: 100.0,
                    start_val: 50.0,
                    goal_val: 50.0,
                },
            ],
            duration_sec: 4.0,
            clearance_mm: 0.0,
            iterations: 800,
            seed: 1337,
            tracked_body: None,
            target_mm: None,
            knots_per_joint: 4,
        };

        let res = plan_rrt_connect(&req, is_free);
        assert!(res.ok, "RRT-Connect should navigate around wall: {}", res.summary);
        assert!(res.collision_free);
        assert_eq!(res.channels.len(), 2);

        // Determinism check.
        let res2 = plan_rrt_connect(&req, is_free);
        assert_eq!(res.channels, res2.channels);

        // Verify start & goal endpoints and smoothing compactness.
        let x_keys = &res.channels[0].keys;
        let y_keys = &res.channels[1].keys;
        assert!(x_keys.len() >= 3, "path must bend around the wall, got {} knots", x_keys.len());
        assert!(
            x_keys.len() <= 8,
            "shortcut smoothing should yield a compact path, got {} knots",
            x_keys.len()
        );
        assert!((x_keys.first().unwrap().1 - 10.0).abs() < 1.0e-6);
        assert!((y_keys.first().unwrap().1 - 50.0).abs() < 1.0e-6);
        assert!((x_keys.last().unwrap().1 - 90.0).abs() < 1.0e-6);
        assert!((y_keys.last().unwrap().1 - 50.0).abs() < 1.0e-6);
        assert!(!res.channels[0].keyframes.is_empty());

        // Dense trajectory verification: every interpolated sample must be collision-free.
        for s in 0..=200 {
            let t = res.duration_sec * (s as f64 / 200.0);
            let q = [sample_channel(x_keys, t), sample_channel(y_keys, t)];
            assert!(is_free(&q), "interpolated sample at t={t:.3} hit wall: {q:?}");
        }
    }

    #[test]
    fn cem_optimize_discovers_trajectory_to_target() {
        // 2-link planar arm (L1 = 60mm, L2 = 40mm) reaching target (50, 60, 0).
        let target = [50.0_f64, 60.0, 0.0];
        let req = MotionPlanRequest {
            mode: MotionPlanMode::Optimize,
            objective: MotionPlanObjective::ReachTarget,
            joints: vec![
                MotionPlanJointSpec {
                    name: "shoulder".into(),
                    min_val: -std::f64::consts::PI,
                    max_val: std::f64::consts::PI,
                    start_val: 0.0,
                    goal_val: 0.0,
                },
                MotionPlanJointSpec {
                    name: "elbow".into(),
                    min_val: -std::f64::consts::PI,
                    max_val: std::f64::consts::PI,
                    start_val: 0.0,
                    goal_val: 0.0,
                },
            ],
            duration_sec: 2.0,
            clearance_mm: 0.0,
            iterations: 35,
            seed: 77,
            tracked_body: None,
            target_mm: Some(target),
            knots_per_joint: 3,
        };

        let eval = |channels: &[Vec<(f64, f64)>]| -> RolloutScore {
            let q1 = sample_channel(&channels[0], req.duration_sec);
            let q2 = sample_channel(&channels[1], req.duration_sec);
            let x = 60.0 * q1.cos() + 40.0 * (q1 + q2).cos();
            let y = 60.0 * q1.sin() + 40.0 * (q1 + q2).sin();
            let err = ((x - target[0]).powi(2) + (y - target[1]).powi(2)).sqrt();
            RolloutScore { cost: err, goal_error_mm: Some(err), collision_free: true }
        };

        let res = plan_motion_optimize(&req, eval);
        assert!(res.ok, "CEM should succeed: {}", res.summary);
        assert!(res.collision_free);
        assert_eq!(res.channels.len(), 2);
        let err = res.goal_error_mm.expect("goal error reported");
        assert!(err < 1.5, "CEM should reach target within 1.5mm, got {err:.3}mm");

        // Determinism check across parallel rayon runs.
        let res2 = plan_motion_optimize(&req, eval);
        assert_eq!(res.channels, res2.channels);
        assert_eq!(res.best_score, res2.best_score);
    }

    #[test]
    fn cem_optimize_rapier_pushes_dynamic_body_to_target() {
        let scene = PhysicsScene {
            gravity_m_s2: [0.0, 0.0, -9.81],
            ground_plane_z_mm: Some(0.0),
            bodies: vec![
                RigidBodySpec {
                    id: "pusher".into(),
                    motion: BodyMotion::Kinematic,
                    shape: CollisionShape::Box { half_extents_mm: [10.0, 15.0, 10.0] },
                    initial_pos_mm: [-35.0, 0.0, 10.0],
                    initial_rot_quat: [0.0, 0.0, 0.0, 1.0],
                    density_kg_m3: 2700.0,
                    mass_override_kg: None,
                    friction: 0.4,
                    restitution: 0.0,
                    linear_damping: 0.0,
                    angular_damping: 0.0,
                    feature_node: None,
                },
                RigidBodySpec {
                    id: "puck".into(),
                    motion: BodyMotion::Dynamic,
                    shape: CollisionShape::Box { half_extents_mm: [10.0, 10.0, 10.0] },
                    initial_pos_mm: [0.0, 0.0, 10.0],
                    initial_rot_quat: [0.0, 0.0, 0.0, 1.0],
                    density_kg_m3: 2700.0,
                    mass_override_kg: None,
                    friction: 0.5,
                    restitution: 0.0,
                    linear_damping: 2.0,
                    angular_damping: 2.0,
                    feature_node: None,
                },
            ],
            joints: Vec::new(),
            allow_adjacent_collision: false,
        };

        let target = [70.0, 0.0, 10.0];
        let req = MotionPlanRequest {
            mode: MotionPlanMode::Optimize,
            objective: MotionPlanObjective::ReachTarget,
            joints: vec![MotionPlanJointSpec {
                name: "pusher_x".into(),
                min_val: -35.0,
                max_val: 100.0,
                start_val: -35.0,
                goal_val: 0.0,
            }],
            duration_sec: 1.5,
            clearance_mm: 0.0,
            iterations: 18,
            seed: 2026,
            tracked_body: Some("puck".into()),
            target_mm: Some(target),
            knots_per_joint: 3,
        };

        let res = plan_motion_optimize_rapier(&scene, &req, |world, q, t| {
            world.set_kinematic_pose_mm("pusher", translation_matrix_mm(q[0], 0.0, 10.0), t == 0.0);
        });

        assert!(res.ok, "Rapier CEM should succeed: {}", res.summary);
        let err = res.goal_error_mm.expect("goal error reported");
        assert!(
            err < 8.0,
            "CEM should discover pusher stroke placing dynamic puck near x=70mm (got error {err:.2}mm, keyframes={})",
            res.channels[0].keyframes
        );
    }
}
