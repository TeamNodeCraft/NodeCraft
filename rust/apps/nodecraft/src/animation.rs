//! Dedicated strictly-realtime animation thread driving the GPU scene graph.
//!
//! Architecture invariants:
//! - Runs on its own OS thread (`nodecraft-anim`), completely decoupled from
//!   `nodecraft-engine`, `scx`, and tessellation.
//! - Zero B-rep rebuilds and zero vertex uploads during playback or scrubbing:
//!   evaluates scalar driver channels (`time`, `wave`, `keyframe`) and composes
//!   per-body `[[f32; 4]; 4]` delta transforms for `sceneTransform` and
//!   `animjoint` nodes from `PlanInstance` provenance chains.
//! - Blocks with zero CPU usage when paused; ticks at 60–120 Hz while playing
//!   and wakes the UI via `egui::Context::request_repaint()`.

use std::collections::HashMap;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use glam::{Mat4, Vec3};
use nodecraft_display::PlanInstance;
use nodecraft_node_contract::{
    is_realtime_animation_node, resolve_choice_value, resolve_number, resolve_text,
};
use nodecraft_session::{GraphDocument, GraphNode};

const ANIM_JOINT_CHILD_SUFFIX: &str = ":child";

/// Playback loop policy shared by the transport bar and `time` nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum AnimLoopMode {
    #[default]
    Loop,
    PingPong,
    Once,
}

impl AnimLoopMode {
    pub(crate) fn from_str(raw: &str) -> Self {
        match raw.to_ascii_lowercase().as_str() {
            "pingpong" => Self::PingPong,
            "once" | "clamp" => Self::Once,
            _ => Self::Loop,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Loop => "Loop",
            Self::PingPong => "Ping-Pong",
            Self::Once => "Once",
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            Self::Loop => Self::PingPong,
            Self::PingPong => Self::Once,
            Self::Once => Self::Loop,
        }
    }
}

/// Immutable snapshot published by the animation thread for the GPU viewport
/// and playback transport UI.
#[derive(Clone, Debug)]
pub(crate) struct AnimFrame {
    pub(crate) revision: u64,
    pub(crate) time_sec: f64,
    pub(crate) duration_sec: f64,
    pub(crate) fps: f64,
    pub(crate) playing: bool,
    pub(crate) speed: f64,
    pub(crate) loop_mode: AnimLoopMode,
    pub(crate) actual_hz: f32,
    pub(crate) has_animation: bool,
    /// Per-body world-space delta transform `M_delta` composed over each
    /// `PlanInstance`'s rest-pose `placement` (`M_final = M_delta * M_rest`).
    pub(crate) body_overrides: HashMap<u64, [[f32; 4]; 4]>,
}

impl Default for AnimFrame {
    fn default() -> Self {
        Self {
            revision: 0,
            time_sec: 0.0,
            duration_sec: 5.0,
            fps: 60.0,
            playing: false,
            speed: 1.0,
            loop_mode: AnimLoopMode::Loop,
            actual_hz: 0.0,
            has_animation: false,
            body_overrides: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug)]
struct DriverLink {
    from_node: String,
    from_port: String,
}

/// One named keyframe layer (Vezér-style independent timebase clip) inside a
/// `keyframe` node. Its `name` is exposed as an output port on the node.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct KeyframeLayerSpec {
    pub(crate) name: String,
    /// Clip start offset on the master timeline (seconds).
    #[serde(default)]
    pub(crate) start: f64,
    /// Clip duration on the master timeline (seconds). When `<= 0`, derived
    /// from the layer's own keyframes span.
    #[serde(default)]
    pub(crate) duration: f64,
    /// Keyframes in clip-local time (`t_local:value`).
    #[serde(default)]
    pub(crate) keyframes: String,
    #[serde(default = "default_kf_easing")]
    pub(crate) easing: String,
    #[serde(default = "default_kf_loop_mode")]
    pub(crate) loop_mode: String,
    #[serde(default)]
    pub(crate) collapsed: bool,
}

fn default_kf_easing() -> String {
    "smoothstep".to_owned()
}

fn default_kf_loop_mode() -> String {
    "loop".to_owned()
}

impl KeyframeLayerSpec {
    /// Effective clip duration on the master timeline (`end = start + effective_duration()`).
    pub(crate) fn effective_duration(&self, keys: &[(f64, f64)]) -> f64 {
        if self.duration > 1e-6 {
            self.duration
        } else if keys.len() >= 2 {
            (keys[keys.len() - 1].0 - keys[0].0).max(0.1)
        } else {
            5.0
        }
    }
}

/// Resolve all keyframe layers from a `keyframe` node's `values`, seamlessly
/// upgrading legacy single-channel `keyframes`/`easing`/`loopMode` nodes into
/// a single `"value"` layer.
pub(crate) fn resolve_keyframe_layers(vals: &serde_json::Value) -> Vec<KeyframeLayerSpec> {
    if let Some(raw_layers) = vals.get("layers")
        && let Ok(layers) = serde_json::from_value::<Vec<KeyframeLayerSpec>>(raw_layers.clone())
        && !layers.is_empty()
    {
        return layers;
    }
    let keyframes = resolve_text("keyframe", vals, "keyframes")
        .map(|s| s.into_owned())
        .unwrap_or_else(|| "0:0, 1.5:45, 3.0:-45, 5.0:0".to_owned());
    let easing =
        resolve_choice_value("keyframe", vals, "easing").unwrap_or("smoothstep").to_owned();
    let loop_mode = resolve_choice_value("keyframe", vals, "loopMode").unwrap_or("loop").to_owned();
    let keys = parse_keyframes(&keyframes);
    let duration =
        if keys.len() >= 2 { (keys[keys.len() - 1].0 - keys[0].0).max(0.1) } else { 5.0 };
    vec![KeyframeLayerSpec {
        name: "value".to_owned(),
        start: 0.0,
        duration,
        keyframes,
        easing,
        loop_mode,
        collapsed: false,
    }]
}

/// Resolve keyframe layers from a `motionplan` node's `values`.
/// Uses `values["layers"]` if present and non-empty; otherwise synthesizes
/// default zero-value layers (`"0:0, 4:0"`) for the configured joints/outputs
/// or `j1..j6` so downstream wiring works immediately.
pub(crate) fn resolve_motion_plan_layers(vals: &serde_json::Value) -> Vec<KeyframeLayerSpec> {
    if let Some(raw_layers) = vals.get("layers")
        && let Ok(layers) = serde_json::from_value::<Vec<KeyframeLayerSpec>>(raw_layers.clone())
        && !layers.is_empty()
    {
        return layers;
    }
    let dur = resolve_number("motionplan", vals, "duration").unwrap_or(4.0).max(0.1);
    let dur_str = if (dur - dur.round()).abs() < 1e-6 {
        format!("{}", dur.round() as i64)
    } else {
        format!("{dur:.2}")
    };
    let names: Vec<String> = vals
        .get("joints")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|j| j.get("name").and_then(serde_json::Value::as_str))
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .or_else(|| {
            vals.get("outputs")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .collect::<Vec<_>>()
                })
                .filter(|v| !v.is_empty())
        })
        .unwrap_or_else(|| (1..=6).map(|i| format!("j{i}")).collect());
    names
        .into_iter()
        .map(|name| KeyframeLayerSpec {
            name,
            start: 0.0,
            duration: dur,
            keyframes: format!("0:0, {dur_str}:0"),
            easing: "linear".to_owned(),
            loop_mode: "once".to_owned(),
            collapsed: false,
        })
        .collect()
}

/// Compiled runtime form of one [`KeyframeLayerSpec`].
#[derive(Clone, Debug)]
struct CompiledKeyframeLayer {
    name: String,
    start: f64,
    duration: f64,
    keys: Vec<(f64, f64)>,
    easing: String,
    loop_mode: AnimLoopMode,
}

/// Evaluate one Vezér-style keyframe layer at master timeline time `master_t`.
///
/// Each layer has its own `[start, start + duration]` clip window on the master
/// timeline; keyframes are stored in clip-local time `[0, duration]` and
/// wrapped/clamped according to the layer's own `loop_mode`.
pub(crate) fn eval_keyframe_layer(
    keys: &[(f64, f64)],
    start: f64,
    duration: f64,
    master_t: f64,
    easing: &str,
    loop_mode: AnimLoopMode,
) -> f64 {
    if keys.is_empty() {
        return 0.0;
    }
    if keys.len() == 1 {
        return keys[0].1;
    }
    let span =
        if duration > 1e-6 { duration } else { (keys[keys.len() - 1].0 - keys[0].0).max(1e-6) };
    let rel_t = master_t - start;
    let wrapped = wrap_time(rel_t, span, loop_mode);
    eval_keyframes(keys, wrapped, easing, AnimLoopMode::Once)
}

#[derive(Clone, Debug)]
enum DriverSpec {
    Time {
        duration: f64,
        fps: f64,
        speed: f64,
        loop_mode: AnimLoopMode,
        offset: f64,
    },
    Wave {
        waveform: String,
        frequency: f64,
        amplitude: f64,
        phase_deg: f64,
        offset: f64,
        time_input: Option<DriverLink>,
    },
    Keyframe {
        layers: Vec<CompiledKeyframeLayer>,
        time_input: Option<DriverLink>,
    },
    Ik {
        solver: String,
        target_pos: [f64; 3],
        target_rot_deg: [f64; 3],
        base_z: f64,
        link1: f64,
        link2: f64,
        wrist_len: f64,
        elbow_up: bool,
        inputs: Vec<(String, DriverLink)>,
    },
    Script {
        code: String,
        values: serde_json::Value,
        inputs: Vec<(String, DriverLink)>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DriveChannel {
    Tx,
    Ty,
    Tz,
    Rx,
    Ry,
    Rz,
    None,
}

impl DriveChannel {
    fn from_str(raw: &str) -> Self {
        match raw.to_ascii_lowercase().as_str() {
            "tx" => Self::Tx,
            "ty" => Self::Ty,
            "tz" => Self::Tz,
            "rx" => Self::Rx,
            "ry" => Self::Ry,
            "rz" => Self::Rz,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Debug)]
struct SceneTransformSpec {
    node_id: String,
    drive_channel: DriveChannel,
    tx: f64,
    ty: f64,
    tz: f64,
    rx: f64,
    ry: f64,
    rz: f64,
    pivot: Vec3,
    driver: Option<DriverLink>,
    tx_in: Option<DriverLink>,
    ty_in: Option<DriverLink>,
    tz_in: Option<DriverLink>,
    rx_in: Option<DriverLink>,
    ry_in: Option<DriverLink>,
    rz_in: Option<DriverLink>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnimJointKind {
    Revolute,
    Prismatic,
}

#[derive(Clone, Debug)]
struct AnimJointSpec {
    child_tag: String,
    kind: AnimJointKind,
    base_angle: f64,
    base_travel: f64,
    min_limit: f64,
    max_limit: f64,
    frame_origin: Vec3,
    frame_axis: Vec3,
    driver: Option<DriverLink>,
}

#[derive(Clone, Copy, Debug)]
enum SceneOp {
    Transform(usize),
    Joint(usize),
}

#[derive(Clone, Debug)]
struct BodyAnimBinding {
    body_id: u64,
    /// Ordered from innermost (earliest in provenance) to outermost.
    ops: Vec<SceneOp>,
}

/// Compiled lightweight realtime scene graph sent to the animation thread
/// whenever the CAD graph or evaluated display plans change.
#[derive(Clone, Debug, Default)]
pub(crate) struct AnimScene {
    pub(crate) has_animation: bool,
    pub(crate) default_duration: f64,
    pub(crate) default_fps: f64,
    pub(crate) default_loop_mode: AnimLoopMode,
    drivers: HashMap<String, DriverSpec>,
    transforms: Vec<SceneTransformSpec>,
    joints: Vec<AnimJointSpec>,
    bindings: Vec<BodyAnimBinding>,
}

impl AnimScene {
    /// Compile the realtime animation scene graph from the active document and
    /// its current GPU-resident `PlanInstance` list.
    pub(crate) fn compile(document: &GraphDocument, plans: &[PlanInstance]) -> Self {
        let mut scene = Self {
            has_animation: false,
            default_duration: 5.0,
            default_fps: 60.0,
            default_loop_mode: AnimLoopMode::Loop,
            ..Self::default()
        };

        let nodes_by_id: HashMap<&str, &GraphNode> =
            document.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
        let mut incoming: HashMap<(&str, &str), DriverLink> = HashMap::new();
        for conn in &document.connections {
            incoming.insert(
                (conn.to.as_str(), conn.input.as_str()),
                DriverLink { from_node: conn.from.clone(), from_port: conn.out.clone() },
            );
        }

        let mut saw_time_node = false;
        let mut transform_by_id: HashMap<String, usize> = HashMap::new();
        let mut joint_by_tag: HashMap<String, usize> = HashMap::new();

        for node in &document.nodes {
            if node.suppressed {
                continue;
            }
            let nt = node.node_type.as_str();
            let vals = &node.values;
            if nt == "ik" {
                let solver =
                    resolve_choice_value("ik", vals, "solver").unwrap_or("arm6").to_owned();
                let target_pos = [
                    resolve_number("ik", vals, "targetX").unwrap_or(220.0),
                    resolve_number("ik", vals, "targetY").unwrap_or(40.0),
                    resolve_number("ik", vals, "targetZ").unwrap_or(260.0),
                ];
                let target_rot_deg = [
                    resolve_number("ik", vals, "targetRx").unwrap_or(0.0),
                    resolve_number("ik", vals, "targetRy").unwrap_or(0.0),
                    resolve_number("ik", vals, "targetRz").unwrap_or(0.0),
                ];
                let base_z = resolve_number("ik", vals, "baseZ").unwrap_or(128.0);
                let link1 = resolve_number("ik", vals, "link1").unwrap_or(180.0);
                let link2 = resolve_number("ik", vals, "link2").unwrap_or(160.0);
                let wrist_len = resolve_number("ik", vals, "wristLen").unwrap_or(42.0);
                let elbow_up =
                    nodecraft_node_contract::resolve_bool("ik", vals, "elbowUp").unwrap_or(true);
                let inputs = incoming
                    .iter()
                    .filter(|((to, _), _)| *to == node.id.as_str())
                    .map(|((_, port), link)| ((*port).to_owned(), link.clone()))
                    .collect();
                scene.drivers.insert(
                    node.id.clone(),
                    DriverSpec::Ik {
                        solver,
                        target_pos,
                        target_rot_deg,
                        base_z,
                        link1,
                        link2,
                        wrist_len,
                        elbow_up,
                        inputs,
                    },
                );
                continue;
            }
            if nt == "script" {
                let code = vals.get("code").and_then(serde_json::Value::as_str).unwrap_or("");
                if nodecraft_script::script_rhai::may_compute_data(code, vals) {
                    let inputs = incoming
                        .iter()
                        .filter(|((to, _), _)| *to == node.id.as_str())
                        .map(|((_, port), link)| ((*port).to_owned(), link.clone()))
                        .collect();
                    scene.drivers.insert(
                        node.id.clone(),
                        DriverSpec::Script { code: code.to_owned(), values: vals.clone(), inputs },
                    );
                }
                continue;
            }
            if nt == "joint" {
                let Some(driver) = incoming.get(&(node.id.as_str(), "driver")).cloned() else {
                    continue;
                };
                scene.has_animation = true;
                // Static `angle`/`travel` are already baked into the rest-pose
                // placement by `JointNode`, so the realtime delta starts at 0.
                compile_joint_spec(
                    &mut scene,
                    &mut joint_by_tag,
                    &nodes_by_id,
                    &incoming,
                    node,
                    0.0,
                    0.0,
                    Some(driver),
                );
                continue;
            }
            if !is_realtime_animation_node(nt) {
                continue;
            }
            scene.has_animation = true;
            match nt {
                "time" => {
                    let duration =
                        resolve_number("time", vals, "duration").unwrap_or(5.0).max(0.05);
                    let fps = resolve_number("time", vals, "fps").unwrap_or(60.0).clamp(1.0, 240.0);
                    let speed = resolve_number("time", vals, "speed").unwrap_or(1.0);
                    let loop_mode = AnimLoopMode::from_str(
                        resolve_choice_value("time", vals, "loopMode").unwrap_or("loop"),
                    );
                    let offset = resolve_number("time", vals, "offset").unwrap_or(0.0);
                    if !saw_time_node {
                        scene.default_duration = duration;
                        scene.default_fps = fps;
                        scene.default_loop_mode = loop_mode;
                        saw_time_node = true;
                    }
                    scene.drivers.insert(
                        node.id.clone(),
                        DriverSpec::Time { duration, fps, speed, loop_mode, offset },
                    );
                }
                "wave" => {
                    let waveform =
                        resolve_choice_value("wave", vals, "waveform").unwrap_or("sine").to_owned();
                    let frequency = resolve_number("wave", vals, "frequency").unwrap_or(0.5);
                    let amplitude = resolve_number("wave", vals, "amplitude").unwrap_or(30.0);
                    let phase_deg = resolve_number("wave", vals, "phase").unwrap_or(0.0);
                    let offset = resolve_number("wave", vals, "offset").unwrap_or(0.0);
                    let time_input = incoming.get(&(node.id.as_str(), "time")).cloned();
                    scene.drivers.insert(
                        node.id.clone(),
                        DriverSpec::Wave {
                            waveform,
                            frequency,
                            amplitude,
                            phase_deg,
                            offset,
                            time_input,
                        },
                    );
                }
                "keyframe" | "motionplan" => {
                    let raw_layers = if nt == "motionplan" {
                        resolve_motion_plan_layers(vals)
                    } else {
                        resolve_keyframe_layers(vals)
                    };
                    let layers: Vec<CompiledKeyframeLayer> = raw_layers
                        .into_iter()
                        .map(|layer| {
                            let keys = parse_keyframes(&layer.keyframes);
                            let duration = layer.effective_duration(&keys);
                            CompiledKeyframeLayer {
                                name: layer.name,
                                start: layer.start,
                                duration,
                                keys,
                                easing: layer.easing,
                                loop_mode: AnimLoopMode::from_str(&layer.loop_mode),
                            }
                        })
                        .collect();
                    let time_input = incoming.get(&(node.id.as_str(), "time")).cloned();
                    scene
                        .drivers
                        .insert(node.id.clone(), DriverSpec::Keyframe { layers, time_input });
                }
                "sceneTransform" => {
                    let drive_channel = DriveChannel::from_str(
                        resolve_choice_value("sceneTransform", vals, "driveChannel")
                            .unwrap_or("rz"),
                    );
                    let spec = SceneTransformSpec {
                        node_id: node.id.clone(),
                        drive_channel,
                        tx: resolve_number("sceneTransform", vals, "tx").unwrap_or(0.0),
                        ty: resolve_number("sceneTransform", vals, "ty").unwrap_or(0.0),
                        tz: resolve_number("sceneTransform", vals, "tz").unwrap_or(0.0),
                        rx: resolve_number("sceneTransform", vals, "rx").unwrap_or(0.0),
                        ry: resolve_number("sceneTransform", vals, "ry").unwrap_or(0.0),
                        rz: resolve_number("sceneTransform", vals, "rz").unwrap_or(0.0),
                        pivot: Vec3::new(
                            resolve_number("sceneTransform", vals, "pivotX").unwrap_or(0.0) as f32,
                            resolve_number("sceneTransform", vals, "pivotY").unwrap_or(0.0) as f32,
                            resolve_number("sceneTransform", vals, "pivotZ").unwrap_or(0.0) as f32,
                        ),
                        driver: incoming.get(&(node.id.as_str(), "driver")).cloned(),
                        tx_in: incoming.get(&(node.id.as_str(), "tx")).cloned(),
                        ty_in: incoming.get(&(node.id.as_str(), "ty")).cloned(),
                        tz_in: incoming.get(&(node.id.as_str(), "tz")).cloned(),
                        rx_in: incoming.get(&(node.id.as_str(), "rx")).cloned(),
                        ry_in: incoming.get(&(node.id.as_str(), "ry")).cloned(),
                        rz_in: incoming.get(&(node.id.as_str(), "rz")).cloned(),
                    };
                    let idx = scene.transforms.len();
                    transform_by_id.insert(node.id.clone(), idx);
                    scene.transforms.push(spec);
                }
                "animjoint" => {
                    let base_angle = resolve_number("animjoint", vals, "angle").unwrap_or(0.0);
                    let base_travel = resolve_number("animjoint", vals, "travel").unwrap_or(0.0);
                    let driver = incoming.get(&(node.id.as_str(), "driver")).cloned();
                    compile_joint_spec(
                        &mut scene,
                        &mut joint_by_tag,
                        &nodes_by_id,
                        &incoming,
                        node,
                        base_angle,
                        base_travel,
                        driver,
                    );
                }
                _ => {}
            }
        }

        // Bind each GPU PlanInstance to its ordered chain of RT scene-graph ops.
        for inst in plans {
            let mut ops = Vec::new();
            for prov in inst.provenance.iter() {
                if let Some(&idx) = transform_by_id.get(prov) {
                    ops.push(SceneOp::Transform(idx));
                } else if let Some(&idx) = joint_by_tag.get(prov) {
                    ops.push(SceneOp::Joint(idx));
                }
            }
            if !ops.is_empty() {
                scene.bindings.push(BodyAnimBinding { body_id: inst.body, ops });
            }
        }

        scene
    }

    /// Body IDs controlled by realtime animation transforms or driven joints.
    #[allow(dead_code)]
    pub(crate) fn driven_body_ids(&self) -> std::collections::HashSet<u64> {
        self.bindings.iter().map(|b| b.body_id).collect()
    }

    /// Evaluate every body's realtime delta transform at `global_time` (seconds).
    pub(crate) fn evaluate(&self, global_time: f64) -> HashMap<u64, [[f32; 4]; 4]> {
        let mut driver_cache: HashMap<(String, String), f64> = HashMap::new();
        self.evaluate_with_cache(global_time, &mut driver_cache)
    }

    /// Evaluate every body's realtime delta transform with explicit output channel
    /// values injected for `node_id` (e.g. a `motionplan` node's joint angles `q`).
    /// Shares the exact same kinematic evaluation path as [`Self::evaluate`].
    pub(crate) fn evaluate_with_node_outputs(
        &self,
        node_id: &str,
        channel_overrides: &[(&str, f64)],
    ) -> HashMap<u64, [[f32; 4]; 4]> {
        let mut driver_cache: HashMap<(String, String), f64> =
            HashMap::with_capacity(channel_overrides.len());
        for &(port, val) in channel_overrides {
            driver_cache.insert((node_id.to_owned(), port.to_owned()), val);
        }
        self.evaluate_with_cache(0.0, &mut driver_cache)
    }

    fn evaluate_with_cache(
        &self,
        global_time: f64,
        driver_cache: &mut HashMap<(String, String), f64>,
    ) -> HashMap<u64, [[f32; 4]; 4]> {
        if self.bindings.is_empty() {
            return HashMap::new();
        }
        let mut transform_mats: Vec<Mat4> = Vec::with_capacity(self.transforms.len());
        for spec in &self.transforms {
            let drv = spec.driver.as_ref().map(|l| self.eval_link(l, global_time, driver_cache, 0));
            let mut tx = spec
                .tx_in
                .as_ref()
                .map_or(spec.tx, |l| self.eval_link(l, global_time, driver_cache, 0));
            let mut ty = spec
                .ty_in
                .as_ref()
                .map_or(spec.ty, |l| self.eval_link(l, global_time, driver_cache, 0));
            let mut tz = spec
                .tz_in
                .as_ref()
                .map_or(spec.tz, |l| self.eval_link(l, global_time, driver_cache, 0));
            let mut rx = spec
                .rx_in
                .as_ref()
                .map_or(spec.rx, |l| self.eval_link(l, global_time, driver_cache, 0));
            let mut ry = spec
                .ry_in
                .as_ref()
                .map_or(spec.ry, |l| self.eval_link(l, global_time, driver_cache, 0));
            let mut rz = spec
                .rz_in
                .as_ref()
                .map_or(spec.rz, |l| self.eval_link(l, global_time, driver_cache, 0));
            if let Some(v) = drv {
                match spec.drive_channel {
                    DriveChannel::Tx => tx += v,
                    DriveChannel::Ty => ty += v,
                    DriveChannel::Tz => tz += v,
                    DriveChannel::Rx => rx += v,
                    DriveChannel::Ry => ry += v,
                    DriveChannel::Rz => rz += v,
                    DriveChannel::None => {}
                }
            }
            let rot = Mat4::from_rotation_z((rz as f32).to_radians())
                * Mat4::from_rotation_y((ry as f32).to_radians())
                * Mat4::from_rotation_x((rx as f32).to_radians());
            let trans = Mat4::from_translation(Vec3::new(tx as f32, ty as f32, tz as f32));
            let mat = if spec.pivot.length_squared() > 1e-12 {
                trans
                    * Mat4::from_translation(spec.pivot)
                    * rot
                    * Mat4::from_translation(-spec.pivot)
            } else {
                trans * rot
            };
            transform_mats.push(mat);
        }

        let mut joint_mats: Vec<Mat4> = Vec::with_capacity(self.joints.len());
        for spec in &self.joints {
            let drv = spec
                .driver
                .as_ref()
                .map_or(0.0, |l| self.eval_link(l, global_time, driver_cache, 0));
            let (lo, hi) = if spec.min_limit <= spec.max_limit {
                (spec.min_limit, spec.max_limit)
            } else {
                (spec.max_limit, spec.min_limit)
            };
            let axis = spec.frame_axis.normalize_or_zero();
            let axis = if axis.length_squared() < 1e-12 { Vec3::Z } else { axis };
            let mat = match spec.kind {
                AnimJointKind::Revolute => {
                    let angle_deg = (spec.base_angle + drv).clamp(lo, hi);
                    Mat4::from_translation(spec.frame_origin)
                        * Mat4::from_axis_angle(axis, (angle_deg as f32).to_radians())
                        * Mat4::from_translation(-spec.frame_origin)
                }
                AnimJointKind::Prismatic => {
                    let travel = (spec.base_travel + drv).clamp(lo, hi);
                    Mat4::from_translation(axis * travel as f32)
                }
            };
            joint_mats.push(mat);
        }

        let mut out = HashMap::with_capacity(self.bindings.len());
        for binding in &self.bindings {
            // Compose inner -> outer: M_total = M_outer * ... * M_inner.
            let mut acc = Mat4::IDENTITY;
            for &op in &binding.ops {
                let step = match op {
                    SceneOp::Transform(i) => transform_mats[i],
                    SceneOp::Joint(i) => joint_mats[i],
                };
                acc = step * acc;
            }
            out.insert(binding.body_id, acc.to_cols_array_2d());
        }
        out
    }

    fn eval_link(
        &self,
        link: &DriverLink,
        global_time: f64,
        cache: &mut HashMap<(String, String), f64>,
        depth: usize,
    ) -> f64 {
        if depth > 16 {
            return 0.0;
        }
        let key = (link.from_node.clone(), link.from_port.clone());
        if let Some(&v) = cache.get(&key) {
            return v;
        }
        let Some(spec) = self.drivers.get(&link.from_node) else {
            return 0.0;
        };
        let value = match spec {
            DriverSpec::Time { duration, fps, speed, loop_mode, offset } => {
                let t = wrap_time(global_time * *speed + *offset, *duration, *loop_mode);
                match link.from_port.as_str() {
                    "phase" => {
                        if *duration > 1e-9 {
                            t / *duration
                        } else {
                            0.0
                        }
                    }
                    "frame" => (t * *fps).floor(),
                    _ => t,
                }
            }
            DriverSpec::Wave { waveform, frequency, amplitude, phase_deg, offset, time_input } => {
                let t = time_input
                    .as_ref()
                    .map_or(global_time, |l| self.eval_link(l, global_time, cache, depth + 1));
                let phase_cycles = t * *frequency + *phase_deg / 360.0;
                let unit = eval_waveform(waveform, phase_cycles);
                *offset + *amplitude * unit
            }
            DriverSpec::Keyframe { layers, time_input } => {
                let t = time_input
                    .as_ref()
                    .map_or(global_time, |l| self.eval_link(l, global_time, cache, depth + 1));
                let layer =
                    layers.iter().find(|l| l.name == link.from_port).or_else(|| layers.first());
                layer.map_or(0.0, |l| {
                    eval_keyframe_layer(&l.keys, l.start, l.duration, t, &l.easing, l.loop_mode)
                })
            }
            DriverSpec::Ik {
                solver,
                target_pos,
                target_rot_deg,
                base_z,
                link1,
                link2,
                wrist_len,
                elbow_up,
                inputs,
            } => {
                let mut pos = *target_pos;
                let mut rot = *target_rot_deg;
                let mut bz = *base_z;
                let mut l1 = *link1;
                let mut l2 = *link2;
                let mut wl = *wrist_len;
                for (port, src) in inputs {
                    let v = self.eval_link(src, global_time, cache, depth + 1);
                    match port.as_str() {
                        "targetX" => pos[0] = v,
                        "targetY" => pos[1] = v,
                        "targetZ" => pos[2] = v,
                        "targetRx" => rot[0] = v,
                        "targetRy" => rot[1] = v,
                        "targetRz" => rot[2] = v,
                        "baseZ" => bz = v,
                        "link1" => l1 = v,
                        "link2" => l2 = v,
                        "wristLen" => wl = v,
                        _ => {}
                    }
                }
                let sol =
                    nodecraft_data::solve_ik_analytic(solver, pos, rot, bz, l1, l2, wl, *elbow_up);
                for (p, v) in [
                    ("j1", sol.j1_deg),
                    ("j2", sol.j2_deg),
                    ("j3", sol.j3_deg),
                    ("j4", sol.j4_deg),
                    ("j5", sol.j5_deg),
                    ("j6", sol.j6_deg),
                    ("reachable", if sol.reachable { 1.0 } else { 0.0 }),
                    ("error", sol.error_mm),
                ] {
                    cache.insert((link.from_node.clone(), p.to_owned()), v);
                }
                cache.get(&key).copied().unwrap_or(0.0)
            }
            DriverSpec::Script { code, values, inputs } => {
                let mut wired_owned: Vec<(String, nodecraft_data::DataValue)> =
                    Vec::with_capacity(inputs.len() + 1);
                wired_owned
                    .push(("time".to_owned(), nodecraft_data::DataValue::Number(global_time)));
                for (port, src) in inputs {
                    let v = self.eval_link(src, global_time, cache, depth + 1);
                    wired_owned.push((port.clone(), nodecraft_data::DataValue::Number(v)));
                }
                let wired_map: HashMap<&str, nodecraft_data::DataValue> =
                    wired_owned.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
                if let Ok(Some(out)) =
                    nodecraft_script::script_rhai::evaluate_script_data(code, values, &wired_map)
                {
                    match out {
                        nodecraft_data::ScriptDataOutput::Single(dv) => {
                            let n = dv.as_number().unwrap_or(0.0);
                            cache.insert((link.from_node.clone(), "value".to_owned()), n);
                        }
                        nodecraft_data::ScriptDataOutput::Map(entries) => {
                            for (k, dv) in entries {
                                if let Some(n) = dv.as_number() {
                                    cache.insert((link.from_node.clone(), k), n);
                                }
                            }
                        }
                    }
                }
                cache.get(&key).copied().unwrap_or(0.0)
            }
        };
        cache.insert(key, value);
        value
    }
}

fn wrap_time(t: f64, duration: f64, mode: AnimLoopMode) -> f64 {
    if duration <= 1e-9 {
        return 0.0;
    }
    match mode {
        AnimLoopMode::Loop => t.rem_euclid(duration),
        AnimLoopMode::PingPong => {
            let period = duration * 2.0;
            let p = t.rem_euclid(period);
            if p <= duration { p } else { period - p }
        }
        AnimLoopMode::Once => t.clamp(0.0, duration),
    }
}

fn eval_waveform(waveform: &str, cycles: f64) -> f64 {
    let frac = cycles.rem_euclid(1.0);
    let tau = std::f64::consts::TAU;
    match waveform {
        "cosine" => (cycles * tau).cos(),
        "triangle" => {
            if frac < 0.25 {
                frac * 4.0
            } else if frac < 0.75 {
                2.0 - frac * 4.0
            } else {
                frac * 4.0 - 4.0
            }
        }
        "sawtooth" => 2.0 * frac - 1.0,
        "square" => {
            if frac < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        "smoothstep" => {
            let s = if frac < 0.5 { frac * 2.0 } else { (1.0 - frac) * 2.0 };
            s * s * (3.0 - 2.0 * s)
        }
        _ => (cycles * tau).sin(),
    }
}

pub(crate) fn parse_keyframes(raw: &str) -> Vec<(f64, f64)> {
    let mut keys: Vec<(f64, f64)> = raw
        .split([',', ';', '\n'])
        .filter_map(|token| {
            let (t_str, v_str) = token.trim().split_once(':')?;
            let t = t_str.trim().parse::<f64>().ok()?;
            let v = v_str.trim().parse::<f64>().ok()?;
            if t.is_finite() && v.is_finite() { Some((t, v)) } else { None }
        })
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    keys
}

pub(crate) fn format_keyframes(keys: &[(f64, f64)]) -> String {
    let mut sorted: Vec<(f64, f64)> =
        keys.iter().copied().filter(|(t, v)| t.is_finite() && v.is_finite()).collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    sorted
        .into_iter()
        .map(|(t, v)| {
            let tr = (t * 1000.0).round() / 1000.0;
            let vr = (v * 1000.0).round() / 1000.0;
            format!("{tr}:{vr}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn eval_keyframes(
    keys: &[(f64, f64)],
    t: f64,
    easing: &str,
    loop_mode: AnimLoopMode,
) -> f64 {
    if keys.is_empty() {
        return 0.0;
    }
    if keys.len() == 1 {
        return keys[0].1;
    }
    let t_start = keys[0].0;
    let t_end = keys[keys.len() - 1].0;
    let span = t_end - t_start;
    let local_t =
        if span <= 1e-9 { t_start } else { t_start + wrap_time(t - t_start, span, loop_mode) };
    if local_t <= t_start {
        return keys[0].1;
    }
    if local_t >= t_end {
        return keys[keys.len() - 1].1;
    }
    for win in keys.windows(2) {
        let (t0, v0) = win[0];
        let (t1, v1) = win[1];
        if local_t >= t0 && local_t <= t1 {
            let seg = t1 - t0;
            if seg <= 1e-9 {
                return v1;
            }
            let u = ((local_t - t0) / seg).clamp(0.0, 1.0);
            let eased = match easing {
                "linear" => u,
                "ease_in" => u * u,
                "ease_out" => 1.0 - (1.0 - u) * (1.0 - u),
                "step" => 0.0,
                _ => u * u * (3.0 - 2.0 * u),
            };
            return v0 + (v1 - v0) * eased;
        }
    }
    keys[keys.len() - 1].1
}

#[allow(clippy::too_many_arguments)]
fn compile_joint_spec(
    scene: &mut AnimScene,
    joint_by_tag: &mut HashMap<String, usize>,
    nodes_by_id: &HashMap<&str, &GraphNode>,
    incoming: &HashMap<(&str, &str), DriverLink>,
    node: &GraphNode,
    base_angle: f64,
    base_travel: f64,
    driver: Option<DriverLink>,
) {
    let nt = node.node_type.as_str();
    let vals = &node.values;
    let kind = match resolve_choice_value(nt, vals, "kind").unwrap_or("revolute") {
        "prismatic" => AnimJointKind::Prismatic,
        _ => AnimJointKind::Revolute,
    };
    let min_limit = resolve_number(nt, vals, "minLimit").unwrap_or(-180.0);
    let max_limit = resolve_number(nt, vals, "maxLimit").unwrap_or(180.0);
    let (frame_origin, frame_axis) = incoming
        .get(&(node.id.as_str(), "parentFrame"))
        .and_then(|link| nodes_by_id.get(link.from_node.as_str()))
        .map(|frame_node| extract_frame_origin_axis(frame_node))
        .unwrap_or((Vec3::ZERO, Vec3::Z));
    let child_tag = format!("{}{ANIM_JOINT_CHILD_SUFFIX}", node.id);
    let spec = AnimJointSpec {
        child_tag: child_tag.clone(),
        kind,
        base_angle,
        base_travel,
        min_limit,
        max_limit,
        frame_origin,
        frame_axis,
        driver,
    };
    let idx = scene.joints.len();
    joint_by_tag.insert(child_tag, idx);
    scene.joints.push(spec);
}

fn legacy_num(vals: &serde_json::Value, key: &str) -> f32 {
    vals.get(key).and_then(serde_json::Value::as_f64).unwrap_or(0.0) as f32
}

/// Extract origin and Z-axis from a `frame` or `plane` node's authored values
/// so `animjoint` can articulate around it strictly on the RT thread.
fn extract_frame_origin_axis(node: &GraphNode) -> (Vec3, Vec3) {
    let vals = &node.values;
    let origin = if let Some(pos) = vals.get("pos").and_then(serde_json::Value::as_array)
        && pos.len() >= 3
    {
        Vec3::new(
            pos[0].as_f64().unwrap_or(0.0) as f32,
            pos[1].as_f64().unwrap_or(0.0) as f32,
            pos[2].as_f64().unwrap_or(0.0) as f32,
        )
    } else if vals.get("originX").is_some()
        || vals.get("originY").is_some()
        || vals.get("originZ").is_some()
    {
        Vec3::new(
            legacy_num(vals, "originX"),
            legacy_num(vals, "originY"),
            legacy_num(vals, "originZ"),
        )
    } else {
        Vec3::new(legacy_num(vals, "x"), legacy_num(vals, "y"), legacy_num(vals, "z"))
    };
    let axis = if let Some(rot) = vals.get("rot").and_then(serde_json::Value::as_array)
        && rot.len() >= 3
    {
        let rx = (rot[0].as_f64().unwrap_or(0.0) as f32).to_radians();
        let ry = (rot[1].as_f64().unwrap_or(0.0) as f32).to_radians();
        let rz = (rot[2].as_f64().unwrap_or(0.0) as f32).to_radians();
        let m = Mat4::from_rotation_z(rz) * Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx);
        m.transform_vector3(Vec3::Z).normalize_or_zero()
    } else if vals.get("rx").is_some() || vals.get("ry").is_some() || vals.get("rz").is_some() {
        let rx = legacy_num(vals, "rx").to_radians();
        let ry = legacy_num(vals, "ry").to_radians();
        let rz = legacy_num(vals, "rz").to_radians();
        let m = Mat4::from_rotation_z(rz) * Mat4::from_rotation_y(ry) * Mat4::from_rotation_x(rx);
        m.transform_vector3(Vec3::Z).normalize_or_zero()
    } else if let Some(plane) = vals.get("plane").and_then(serde_json::Value::as_str) {
        match plane {
            "xz" => Vec3::Y,
            "yz" => Vec3::X,
            _ => Vec3::Z,
        }
    } else {
        Vec3::Z
    };
    (origin, if axis.length_squared() < 1e-12 { Vec3::Z } else { axis })
}

enum AnimCommand {
    SetScene(AnimScene),
    Play,
    Pause,
    TogglePlay,
    Reset,
    Seek(f64),
    SetSpeed(f64),
    SetLoopMode(AnimLoopMode),
    SetDuration(f64),
    Shutdown,
}

/// Handle to the dedicated realtime animation OS thread (`nodecraft-anim`).
pub(crate) struct AnimationRuntime {
    tx: Sender<AnimCommand>,
    frame: Arc<Mutex<AnimFrame>>,
    handle: Option<JoinHandle<()>>,
}

impl AnimationRuntime {
    /// Spawn the dedicated `nodecraft-anim` OS thread.
    pub(crate) fn spawn(repaint_ctx: Option<egui::Context>) -> Self {
        let (tx, rx) = mpsc::channel::<AnimCommand>();
        let frame = Arc::new(Mutex::new(AnimFrame::default()));
        let shared = Arc::clone(&frame);
        let handle = thread::Builder::new()
            .name("nodecraft-anim".into())
            .spawn(move || {
                let mut scene = AnimScene::default();
                let mut playing = false;
                let mut time_sec = 0.0_f64;
                let mut duration_sec = 5.0_f64;
                let mut fps = 60.0_f64;
                let mut speed = 1.0_f64;
                let mut loop_mode = AnimLoopMode::Loop;
                let mut revision = 0_u64;
                let mut last_tick = Instant::now();
                let mut smoothed_hz = 0.0_f32;

                let publish = |shared: &Arc<Mutex<AnimFrame>>,
                               repaint: &Option<egui::Context>,
                               scene: &AnimScene,
                               rev: &mut u64,
                               t: f64,
                               dur: f64,
                               fps: f64,
                               playing: bool,
                               speed: f64,
                               loop_mode: AnimLoopMode,
                               hz: f32| {
                    *rev = rev.wrapping_add(1);
                    let overrides =
                        if scene.has_animation { scene.evaluate(t) } else { HashMap::new() };
                    if let Ok(mut guard) = shared.lock() {
                        *guard = AnimFrame {
                            revision: *rev,
                            time_sec: t,
                            duration_sec: dur,
                            fps,
                            playing,
                            speed,
                            loop_mode,
                            actual_hz: hz,
                            has_animation: scene.has_animation,
                            body_overrides: overrides,
                        };
                    }
                    if let Some(ctx) = repaint {
                        ctx.request_repaint();
                    }
                };

                loop {
                    let msg = if playing {
                        let step =
                            Duration::from_secs_f64((1.0 / fps.clamp(15.0, 120.0)).min(0.05));
                        match rx.recv_timeout(step) {
                            Ok(cmd) => Some(cmd),
                            Err(RecvTimeoutError::Timeout) => None,
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        match rx.recv() {
                            Ok(cmd) => Some(cmd),
                            Err(_) => break,
                        }
                    };

                    let mut dirty = false;
                    if let Some(cmd) = msg {
                        match cmd {
                            AnimCommand::SetScene(next) => {
                                if next.has_animation {
                                    duration_sec = next.default_duration;
                                    fps = next.default_fps;
                                    if !scene.has_animation {
                                        loop_mode = next.default_loop_mode;
                                    }
                                } else {
                                    playing = false;
                                }
                                scene = next;
                                dirty = true;
                            }
                            AnimCommand::Play => {
                                if scene.has_animation {
                                    if loop_mode == AnimLoopMode::Once && time_sec >= duration_sec {
                                        time_sec = 0.0;
                                    }
                                    playing = true;
                                    last_tick = Instant::now();
                                    dirty = true;
                                }
                            }
                            AnimCommand::Pause => {
                                playing = false;
                                smoothed_hz = 0.0;
                                dirty = true;
                            }
                            AnimCommand::TogglePlay => {
                                if playing {
                                    playing = false;
                                    smoothed_hz = 0.0;
                                } else if scene.has_animation {
                                    if loop_mode == AnimLoopMode::Once && time_sec >= duration_sec {
                                        time_sec = 0.0;
                                    }
                                    playing = true;
                                    last_tick = Instant::now();
                                }
                                dirty = true;
                            }
                            AnimCommand::Reset => {
                                time_sec = 0.0;
                                last_tick = Instant::now();
                                dirty = true;
                            }
                            AnimCommand::Seek(t) => {
                                time_sec = t.clamp(0.0, duration_sec.max(0.05));
                                last_tick = Instant::now();
                                dirty = true;
                            }
                            AnimCommand::SetSpeed(s) => {
                                speed = s.clamp(-10.0, 10.0);
                                dirty = true;
                            }
                            AnimCommand::SetLoopMode(mode) => {
                                loop_mode = mode;
                                dirty = true;
                            }
                            AnimCommand::SetDuration(d) => {
                                duration_sec = d.max(0.1);
                                time_sec = time_sec.min(duration_sec);
                                dirty = true;
                            }
                            AnimCommand::Shutdown => break,
                        }
                    }

                    if playing {
                        let now = Instant::now();
                        let dt = now.saturating_duration_since(last_tick).as_secs_f64().min(0.1);
                        last_tick = now;
                        if dt > 1e-6 {
                            let inst_hz = (1.0 / dt) as f32;
                            smoothed_hz = if smoothed_hz <= 0.1 {
                                inst_hz
                            } else {
                                smoothed_hz * 0.85 + inst_hz * 0.15
                            };
                        }
                        let raw_next = time_sec + dt * speed;
                        match loop_mode {
                            AnimLoopMode::Once => {
                                if raw_next >= duration_sec {
                                    time_sec = duration_sec;
                                    playing = false;
                                    smoothed_hz = 0.0;
                                } else if raw_next <= 0.0 && speed < 0.0 {
                                    time_sec = 0.0;
                                    playing = false;
                                    smoothed_hz = 0.0;
                                } else {
                                    time_sec = raw_next;
                                }
                            }
                            AnimLoopMode::Loop | AnimLoopMode::PingPong => {
                                time_sec = wrap_time(raw_next, duration_sec, loop_mode);
                            }
                        }
                        dirty = true;
                    }

                    if dirty {
                        publish(
                            &shared,
                            &repaint_ctx,
                            &scene,
                            &mut revision,
                            time_sec,
                            duration_sec,
                            fps,
                            playing,
                            speed,
                            loop_mode,
                            smoothed_hz,
                        );
                    }
                }
            })
            .expect("spawn nodecraft-anim thread");

        Self { tx, frame, handle: Some(handle) }
    }

    pub(crate) fn set_scene(&self, scene: AnimScene) {
        let _ = self.tx.send(AnimCommand::SetScene(scene));
    }

    pub(crate) fn play(&self) {
        let _ = self.tx.send(AnimCommand::Play);
    }

    pub(crate) fn pause(&self) {
        let _ = self.tx.send(AnimCommand::Pause);
    }

    pub(crate) fn toggle_play(&self) {
        let _ = self.tx.send(AnimCommand::TogglePlay);
    }

    pub(crate) fn reset(&self) {
        let _ = self.tx.send(AnimCommand::Reset);
    }

    pub(crate) fn seek(&self, time_sec: f64) {
        let _ = self.tx.send(AnimCommand::Seek(time_sec));
    }

    pub(crate) fn set_speed(&self, speed: f64) {
        let _ = self.tx.send(AnimCommand::SetSpeed(speed));
    }

    pub(crate) fn set_loop_mode(&self, mode: AnimLoopMode) {
        let _ = self.tx.send(AnimCommand::SetLoopMode(mode));
    }

    #[allow(dead_code)]
    pub(crate) fn set_duration(&self, duration_sec: f64) {
        let _ = self.tx.send(AnimCommand::SetDuration(duration_sec));
    }

    pub(crate) fn snapshot(&self) -> AnimFrame {
        self.frame.lock().map(|guard| guard.clone()).unwrap_or_default()
    }
}

impl Drop for AnimationRuntime {
    fn drop(&mut self) {
        let _ = self.tx.send(AnimCommand::Shutdown);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_session::GraphConnection;

    fn dummy_plan(body: u64, provenance: &[&str]) -> PlanInstance {
        PlanInstance {
            target: "root".into(),
            plan: Arc::new(nodecraft_layers::tess::TessPlan {
                faces: Vec::new(),
                edges: Vec::new(),
                edge_faces: Vec::new(),
            }),
            face_colors: Vec::new(),
            material: None,
            body,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: Arc::from([]),
            edge_classes: Arc::from([]),
            provenance: Arc::from(provenance.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()),
            face_origins: Arc::from([]),
        }
    }

    #[test]
    fn wave_and_keyframe_channels_evaluate_accurately() {
        assert!((eval_waveform("sine", 0.25) - 1.0).abs() < 1e-9);
        assert!((eval_waveform("cosine", 0.5) + 1.0).abs() < 1e-9);
        assert!((eval_waveform("triangle", 0.25) - 1.0).abs() < 1e-9);
        assert!((eval_waveform("square", 0.75) + 1.0).abs() < 1e-9);

        let keys = parse_keyframes("0:0, 1:90, 2:0");
        assert!((eval_keyframes(&keys, 0.5, "linear", AnimLoopMode::Loop) - 45.0).abs() < 1e-9);
        assert!((eval_keyframes(&keys, 1.0, "smoothstep", AnimLoopMode::Loop) - 90.0).abs() < 1e-9);
        assert!((eval_keyframes(&keys, 2.5, "linear", AnimLoopMode::Loop) - 45.0).abs() < 1e-9);
    }

    #[test]
    fn hierarchical_anim_joint_composes_parent_and_child_transforms() {
        let mut doc = GraphDocument::new("anim-chain");
        doc.nodes.push(GraphNode {
            id: "w1".into(),
            node_type: "wave".into(),
            values: serde_json::json!({"waveform": "sine", "frequency": 0.25, "amplitude": 90.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.nodes.push(GraphNode {
            id: "st".into(),
            node_type: "sceneTransform".into(),
            values: serde_json::json!({"driveChannel": "tx", "tx": 10.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.nodes.push(GraphNode {
            id: "j1".into(),
            node_type: "animjoint".into(),
            values: serde_json::json!({"kind": "revolute", "angle": 0.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.connections.push(GraphConnection {
            from: "w1".into(),
            to: "j1".into(),
            input: "driver".into(),
            out: "value".into(),
        });

        let plans = vec![dummy_plan(101, &["base"]), dummy_plan(202, &["arm", "st", "j1:child"])];
        let scene = AnimScene::compile(&doc, &plans);
        assert!(scene.has_animation);

        // At t = 1.0 s, sine(0.25 Hz * 1.0 s) = sin(90 deg) = 1.0 -> j1 rotates +90 deg about Z.
        // st translates +10 along X first, then j1 rotates +90 deg -> (10, 0, 0) maps to (0, 10, 0).
        let overrides = scene.evaluate(1.0);
        assert!(!overrides.contains_key(&101), "static parent body must not be overridden");
        let mat = Mat4::from_cols_array_2d(&overrides[&202]);
        let mapped = mat.transform_point3(Vec3::ZERO);
        assert!((mapped.x - 0.0).abs() < 1e-4, "expected x≈0, got {mapped:?}");
        assert!((mapped.y - 10.0).abs() < 1e-4, "expected y≈10, got {mapped:?}");
        assert!((mapped.z - 0.0).abs() < 1e-4, "expected z≈0, got {mapped:?}");
    }

    #[test]
    fn animation_thread_advances_time_and_publishes_frames_strictly_realtime() {
        let mut doc = GraphDocument::new("anim-thread");
        doc.nodes.push(GraphNode {
            id: "t".into(),
            node_type: "time".into(),
            values: serde_json::json!({"duration": 2.0, "fps": 120.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.nodes.push(GraphNode {
            id: "st".into(),
            node_type: "sceneTransform".into(),
            values: serde_json::json!({"driveChannel": "rz"}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.connections.push(GraphConnection {
            from: "t".into(),
            to: "st".into(),
            input: "driver".into(),
            out: "time".into(),
        });

        let runtime = AnimationRuntime::spawn(None);
        runtime.set_scene(AnimScene::compile(&doc, &[dummy_plan(7, &["box", "st"])]));
        runtime.play();
        thread::sleep(Duration::from_millis(60));
        let frame = runtime.snapshot();
        runtime.pause();

        assert!(frame.has_animation);
        assert!(frame.revision >= 2, "expected multiple RT frames, got {}", frame.revision);
        assert!(
            frame.time_sec > 0.01,
            "expected time to advance on RT thread, got {}",
            frame.time_sec
        );
        assert!(frame.body_overrides.contains_key(&7));
    }

    #[test]
    fn driven_joint_animates_while_static_joint_stays_passive() {
        let mut doc = GraphDocument::new("unified-joint");
        doc.nodes.push(GraphNode {
            id: "j_static".into(),
            node_type: "joint".into(),
            values: serde_json::json!({"kind": "revolute", "angle": 45.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });

        let static_scene = AnimScene::compile(&doc, &[dummy_plan(10, &["arm", "j_static:child"])]);
        assert!(!static_scene.has_animation, "static joint must not activate animation");
        assert!(static_scene.joints.is_empty(), "static joint must not compile into scene.joints");
        assert!(static_scene.driven_body_ids().is_empty());

        doc.nodes.push(GraphNode {
            id: "w1".into(),
            node_type: "wave".into(),
            values: serde_json::json!({"waveform": "sine", "frequency": 0.25, "amplitude": 90.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });

        doc.nodes.push(GraphNode {
            id: "j_driven".into(),
            node_type: "joint".into(),
            values: serde_json::json!({
                "kind": "revolute",
                "angle": 45.0,
                "minLimit": -180.0,
                "maxLimit": 180.0
            }),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.connections.push(GraphConnection {
            from: "w1".into(),
            to: "j_driven".into(),
            input: "driver".into(),
            out: "value".into(),
        });

        let plans = vec![
            dummy_plan(10, &["arm", "j_static:child"]),
            dummy_plan(20, &["link", "j_driven:child"]),
        ];
        let scene = AnimScene::compile(&doc, &plans);
        assert!(scene.has_animation);
        assert_eq!(scene.joints.len(), 1);
        let driven = scene.driven_body_ids();
        assert!(!driven.contains(&10));
        assert!(driven.contains(&20));

        // Base angle for `joint` is 0.0 because JointNode baked `angle: 45.0` into rest pose.
        // At t = 0.0 s, sine(0) = 0.0 -> identity delta.
        let at_zero = scene.evaluate(0.0);
        let m0 = Mat4::from_cols_array_2d(&at_zero[&20]);
        assert!((m0.transform_point3(Vec3::X) - Vec3::X).length() < 1e-4);

        // At t = 1.0 s, sine(0.25) = 1.0 -> +90 deg delta about Z.
        let at_one = scene.evaluate(1.0);
        let m1 = Mat4::from_cols_array_2d(&at_one[&20]);
        let mapped = m1.transform_point3(Vec3::X);
        assert!((mapped.x - 0.0).abs() < 1e-4, "expected x≈0, got {mapped:?}");
        assert!((mapped.y - 1.0).abs() < 1e-4, "expected y≈1, got {mapped:?}");
    }
}
