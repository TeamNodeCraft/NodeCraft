//! Interactive Motion Planner Editor for `motionplan` nodes.
//!
//! Opens inside the node-editor pane when double-clicking a `motionplan` node
//! (mirroring `keyframe_editor`, `bom_editor`, and `drawing_editor`). Allows
//! configuring the solver mode (`RRT-Connect` / `Physics Optimize (CEM)`),
//! objective, joint bounds/start/goal table, running live collision-free or
//! Rapier physics rollouts via `nodecraft_physics`, previewing the discovered
//! multi-joint curves using `eval_keyframe_layer`, and baking the result into a
//! standalone `keyframe` node.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use nodecraft_exact::Affine3;
use nodecraft_node_contract::{resolve_choice_value, resolve_number, resolve_text};
use nodecraft_physics::{
    MotionPlanJointSpec, MotionPlanMode, MotionPlanObjective, MotionPlanRequest, MotionPlanResult,
    RolloutScore, plan_motion_optimize, plan_motion_optimize_rapier, plan_motion_rrt_with_scene,
    plan_rrt_connect, sample_channel,
};

use crate::animation::{AnimLoopMode, KeyframeLayerSpec, eval_keyframe_layer, parse_keyframes};
use crate::physics_sim::PhysicsSession;

const LAYER_COLORS: [Color32; 6] = [
    Color32::from_rgb(59, 130, 246), // blue
    Color32::from_rgb(16, 185, 129), // emerald
    Color32::from_rgb(245, 158, 11), // amber
    Color32::from_rgb(236, 72, 153), // pink
    Color32::from_rgb(139, 92, 246), // violet
    Color32::from_rgb(6, 182, 212),  // cyan
];

/// Persistent UI state for the active Motion Planner Editor session.
#[derive(Clone, Debug)]
pub struct MotionPlanEditorState {
    pub node_id: String,
    pub display_name: String,
    /// Temporary name edit buffers indexed by joint index.
    rename_drafts: Vec<String>,
}

impl MotionPlanEditorState {
    pub fn open(node_id: String, display_name: String) -> Self {
        Self { node_id, display_name, rename_drafts: Vec::new() }
    }
}

/// Owned `Send + 'static` snapshot of the active physics scene and animation
/// graph so motion planning runs on a background thread without ever blocking
/// the UI or node-canvas redraws.
pub struct MotionPlanContext {
    pub scene: nodecraft_physics::PhysicsScene,
    pub anim_scene: crate::animation::AnimScene,
    pub base_plans: Vec<nodecraft_display::PlanInstance>,
    pub body_ids: Vec<String>,
}

impl MotionPlanContext {
    pub fn from_physics_session(sim: &PhysicsSession) -> Option<Self> {
        let anim_scene = sim.anim_scene.clone()?;
        Some(Self {
            scene: sim.scene.clone(),
            anim_scene,
            base_plans: sim.base_plans.clone(),
            body_ids: sim.body_ids.clone(),
        })
    }
}

/// Live data passed into [`show_motion_plan_editor`] for the active `motionplan` node.
pub struct MotionPlanEditorInput<'a> {
    pub values: &'a serde_json::Value,
    pub joints: &'a [MotionPlanJointSpec],
    pub layers: &'a [KeyframeLayerSpec],
    pub last_result: Option<&'a MotionPlanResult>,
    pub current_time: f64,
    pub has_physics_scene: bool,
    pub planning_in_progress: bool,
}

/// Actions emitted by [`show_motion_plan_editor`] back to `NodeCraftApp`.
#[derive(Default)]
pub struct MotionPlanEditorOutput {
    /// Updated scalar/choice field values `(field_key, json_value)`.
    pub updated_fields: Vec<(String, serde_json::Value)>,
    /// Updated joint spec list (persisted into `values["joints"]` and `values["outputs"]`).
    pub updated_joints: Option<Vec<MotionPlanJointSpec>>,
    /// Any joint port renames `(old_name, new_name)` so outgoing cables can be rewired.
    pub renamed_joints: Vec<(String, String)>,
    /// Any removed joint port names so outgoing cables can be disconnected.
    pub removed_joints: Vec<String>,
    /// User clicked "Run Motion Planner".
    pub run_requested: bool,
    /// User clicked "Bake to Keyframes".
    pub bake_to_keyframes: bool,
    /// User clicked "Done".
    pub close_requested: bool,
}

/// Resolve the editable joint specifications from a `motionplan` node's `values`
/// and any existing outgoing connection port names.
pub fn resolve_motion_plan_joints(
    vals: &serde_json::Value,
    outgoing_ports: &[String],
) -> Vec<MotionPlanJointSpec> {
    if let Some(raw) = vals.get("joints")
        && let Ok(joints) = serde_json::from_value::<Vec<MotionPlanJointSpec>>(raw.clone())
        && !joints.is_empty()
    {
        return joints;
    }

    let mut names: Vec<String> = Vec::new();
    for port in outgoing_ports {
        if !port.is_empty() && !names.iter().any(|n| n == port) {
            names.push(port.clone());
        }
    }
    if names.is_empty()
        && let Some(arr) = vals.get("outputs").and_then(serde_json::Value::as_array)
    {
        for p in arr.iter().filter_map(serde_json::Value::as_str) {
            if !p.is_empty() && !names.iter().any(|n| n == p) {
                names.push(p.to_owned());
            }
        }
    }
    if names.is_empty() {
        names = (1..=6).map(|i| format!("j{i}")).collect();
    }

    names
        .into_iter()
        .map(|name| MotionPlanJointSpec {
            name,
            min_val: -180.0,
            max_val: 180.0,
            start_val: 0.0,
            goal_val: 45.0,
        })
        .collect()
}

/// Build a [`MotionPlanRequest`] from a `motionplan` node's authored values and
/// resolved joint specifications.
pub fn build_motion_plan_request(
    vals: &serde_json::Value,
    joints: Vec<MotionPlanJointSpec>,
) -> MotionPlanRequest {
    let mode = match resolve_choice_value("motionplan", vals, "mode").unwrap_or("rrt") {
        "optimize" => MotionPlanMode::Optimize,
        _ => MotionPlanMode::RrtConnect,
    };
    let objective = match resolve_choice_value("motionplan", vals, "objective").unwrap_or("reach") {
        "walk" => MotionPlanObjective::WalkForward,
        "upright" => MotionPlanObjective::KeepUpright,
        _ => MotionPlanObjective::ReachTarget,
    };
    let duration_sec = resolve_number("motionplan", vals, "duration").unwrap_or(4.0).max(0.2);
    let clearance_mm = resolve_number("motionplan", vals, "clearance").unwrap_or(2.0).max(0.0);
    let iterations = resolve_number("motionplan", vals, "iterations")
        .unwrap_or(120.0)
        .clamp(10.0, 5000.0) as usize;
    let seed = resolve_number("motionplan", vals, "seed").unwrap_or(42.0).max(0.0) as u64;
    let tracked_body = resolve_text("motionplan", vals, "body")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let target_mm = Some([
        resolve_number("motionplan", vals, "targetX").unwrap_or(0.0),
        resolve_number("motionplan", vals, "targetY").unwrap_or(0.0),
        resolve_number("motionplan", vals, "targetZ").unwrap_or(40.0),
    ]);

    MotionPlanRequest {
        mode,
        objective,
        joints,
        duration_sec,
        clearance_mm,
        iterations,
        seed,
        tracked_body,
        target_mm,
        knots_per_joint: 4,
    }
}

/// Convert a [`MotionPlanResult`] into [`KeyframeLayerSpec`] entries suitable for
/// realtime playback on both `motionplan` and baked `keyframe` nodes.
pub(crate) fn result_to_keyframe_layers(res: &MotionPlanResult) -> Vec<KeyframeLayerSpec> {
    let duration = res.duration_sec.max(0.1);
    res.channels
        .iter()
        .map(|ch| KeyframeLayerSpec {
            name: ch.name.clone(),
            start: 0.0,
            duration,
            keyframes: ch.keyframes.clone(),
            easing: "linear".to_owned(),
            loop_mode: "once".to_owned(),
            collapsed: false,
        })
        .collect()
}

fn f32_cols_to_affine3(col_f32: [[f32; 4]; 4]) -> Affine3 {
    let mut col_f64 = [[0.0f64; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            col_f64[c][r] = f64::from(col_f32[c][r]);
        }
    }
    Affine3::from_column_major(col_f64)
}

/// Execute the motion planner for `node_id` using an owned [`MotionPlanContext`]
/// (safe to run on a background worker thread without blocking UI redraws).
pub fn execute_motion_plan_with_context(
    node_id: &str,
    req: &MotionPlanRequest,
    ctx_opt: Option<&MotionPlanContext>,
) -> MotionPlanResult {
    if let Some(ctx) = ctx_opt {
        let joint_names: Vec<&str> = req.joints.iter().map(|j| j.name.as_str()).collect();
        match req.mode {
            MotionPlanMode::RrtConnect => {
                return plan_motion_rrt_with_scene(&ctx.scene, req, |q| {
                    let pairs: Vec<(&str, f64)> =
                        joint_names.iter().copied().zip(q.iter().copied()).collect();
                    let overrides = ctx.anim_scene.evaluate_with_node_outputs(node_id, &pairs);
                    ctx.base_plans
                        .iter()
                        .map(|base| {
                            if let Some(&col_f32) = overrides.get(&base.body) {
                                let delta = f32_cols_to_affine3(col_f32);
                                delta.compose(*base.placement.matrix()).rows()
                            } else {
                                base.placement.matrix().rows()
                            }
                        })
                        .collect()
                });
            }
            MotionPlanMode::Optimize => {
                return plan_motion_optimize_rapier(&ctx.scene, req, |world, q, t| {
                    let pairs: Vec<(&str, f64)> =
                        joint_names.iter().copied().zip(q.iter().copied()).collect();
                    let overrides = ctx.anim_scene.evaluate_with_node_outputs(node_id, &pairs);
                    for (idx, base) in ctx.base_plans.iter().enumerate() {
                        if let Some(&col_f32) = overrides.get(&base.body)
                            && let Some(id) = ctx.body_ids.get(idx)
                        {
                            let delta = f32_cols_to_affine3(col_f32);
                            let target = delta.compose(*base.placement.matrix());
                            world.set_kinematic_pose_mm(id, target.rows(), t == 0.0);
                        }
                    }
                });
            }
        }
    }

    // Standalone fallback when no physics session is active.
    match req.mode {
        MotionPlanMode::RrtConnect => plan_rrt_connect(req, |_| true),
        MotionPlanMode::Optimize => {
            let duration = req.duration_sec.max(1.0e-3);
            let goals: Vec<f64> = req.joints.iter().map(|j| j.goal_val).collect();
            plan_motion_optimize(req, |per_joint_keys| {
                let mut sq_err = 0.0;
                for (j, keys) in per_joint_keys.iter().enumerate() {
                    let end_v = sample_channel(keys, duration);
                    let diff = end_v - goals[j];
                    sq_err += diff * diff;
                }
                let err = sq_err.sqrt();
                RolloutScore { cost: err, goal_error_mm: Some(err), collision_free: true }
            })
        }
    }
}

/// Execute the motion planner for `node_id` using the active [`PhysicsSession`]
/// when available (delegates to [`execute_motion_plan_with_context`]).
pub fn execute_motion_plan(
    node_id: &str,
    req: &MotionPlanRequest,
    physics_sim_opt: Option<&PhysicsSession>,
) -> MotionPlanResult {
    let ctx = physics_sim_opt.and_then(MotionPlanContext::from_physics_session);
    execute_motion_plan_with_context(node_id, req, ctx.as_ref())
}

fn unique_joint_name(joints: &[MotionPlanJointSpec]) -> String {
    let mut idx = joints.len() + 1;
    loop {
        let candidate = format!("j{idx}");
        if !joints.iter().any(|j| j.name == candidate) {
            return candidate;
        }
        idx += 1;
    }
}

/// Render the interactive Motion Planner Editor inside `panel_rect`.
pub fn show_motion_plan_editor(
    ui: &mut egui::Ui,
    panel_rect: Rect,
    state: &mut MotionPlanEditorState,
    input: MotionPlanEditorInput<'_>,
) -> MotionPlanEditorOutput {
    let mut out = MotionPlanEditorOutput::default();
    let theme = crate::theme::get();

    // Leave top room for the shared breadcrumb bar (mirrors keyframe_editor / bom_editor).
    let inner = Rect::from_min_max(
        Pos2::new(panel_rect.min.x + 16.0, panel_rect.min.y + 42.0),
        Pos2::new(panel_rect.max.x - 14.0, panel_rect.max.y - 12.0),
    );
    if !inner.is_positive() {
        return out;
    }

    let mut joints: Vec<MotionPlanJointSpec> = input.joints.to_vec();
    if state.rename_drafts.len() != joints.len() {
        state.rename_drafts = joints.iter().map(|j| j.name.clone()).collect();
    }
    let mut joints_dirty = false;

    let mut mode_str =
        resolve_choice_value("motionplan", input.values, "mode").unwrap_or("rrt").to_owned();
    let mut obj_str =
        resolve_choice_value("motionplan", input.values, "objective").unwrap_or("reach").to_owned();
    let mut duration = resolve_number("motionplan", input.values, "duration").unwrap_or(4.0);
    let mut clearance = resolve_number("motionplan", input.values, "clearance").unwrap_or(2.0);
    let mut iterations =
        resolve_number("motionplan", input.values, "iterations").unwrap_or(120.0) as i64;
    let mut seed = resolve_number("motionplan", input.values, "seed").unwrap_or(42.0) as i64;
    let mut body = resolve_text("motionplan", input.values, "body")
        .map(|s| s.into_owned())
        .unwrap_or_else(|| "ball_rb".to_owned());
    let mut target_x = resolve_number("motionplan", input.values, "targetX").unwrap_or(0.0);
    let mut target_y = resolve_number("motionplan", input.values, "targetY").unwrap_or(0.0);
    let mut target_z = resolve_number("motionplan", input.values, "targetZ").unwrap_or(40.0);

    let has_planned_layers = input
        .layers
        .iter()
        .any(|l| parse_keyframes(&l.keyframes).len() >= 2 && input.last_result.is_some());

    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_clip_rect(inner);

        // 1. Primary Action Bar: Run Motion Planner, Bake to Keyframes, Done.
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;

            let run_label =
                if input.planning_in_progress { "Planning..." } else { "Run Motion Planner" };
            let run_btn =
                egui::Button::new(egui::RichText::new(run_label).strong().color(Color32::WHITE))
                    .fill(theme.color(theme.accent))
                    .corner_radius(6.0);
            if ui.add_enabled(!input.planning_in_progress, run_btn).clicked() {
                out.run_requested = true;
            }

            let bake_btn = egui::Button::new("Bake to Keyframes").corner_radius(6.0);
            if ui
                .add_enabled(has_planned_layers, bake_btn)
                .on_hover_text("Create a standalone Keyframe node with the planned trajectories")
                .clicked()
            {
                out.bake_to_keyframes = true;
            }

            let scene_tag = if input.has_physics_scene {
                ("Physics Scene Live", Color32::from_rgb(16, 185, 129))
            } else {
                ("Standalone Joint Space", theme.color(theme.muted))
            };
            ui.label(egui::RichText::new(scene_tag.0).size(11.0).color(scene_tag.1));

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Done").clicked() {
                    out.close_requested = true;
                }
            });
        });

        ui.add_space(6.0);

        // 2. Solver Configuration Controls (aligned grid so labels, dropdowns & fields line up).
        egui::Frame::new()
            .fill(theme.with_alpha(theme.control, 175))
            .stroke(Stroke::new(1.0, theme.color(theme.border)))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.spacing_mut().interact_size.y = 22.0;
                egui::Grid::new("mp-solver-config-grid").num_columns(4).spacing([10.0, 6.0]).show(
                    ui,
                    |ui| {
                        let lbl = |ui: &mut egui::Ui, text: &str| {
                            ui.label(
                                egui::RichText::new(text)
                                    .size(11.5)
                                    .color(theme.color(theme.muted)),
                            );
                        };

                        lbl(ui, "Solver");
                        let prev_mode = mode_str.clone();
                        egui::ComboBox::from_id_salt("mp-solver-mode")
                            .width(180.0)
                            .selected_text(if mode_str == "optimize" {
                                "Physics Optimize (CEM)"
                            } else {
                                "RRT-Connect (Collision-Free)"
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut mode_str,
                                    "rrt".to_owned(),
                                    "RRT-Connect (Collision-Free)",
                                );
                                ui.selectable_value(
                                    &mut mode_str,
                                    "optimize".to_owned(),
                                    "Physics Optimize (CEM)",
                                );
                            });
                        if mode_str != prev_mode {
                            out.updated_fields
                                .push(("mode".to_owned(), serde_json::json!(mode_str)));
                        }

                        lbl(ui, "Objective");
                        let prev_obj = obj_str.clone();
                        egui::ComboBox::from_id_salt("mp-objective")
                            .width(130.0)
                            .selected_text(match obj_str.as_str() {
                                "walk" => "Walk Forward",
                                "upright" => "Keep Upright",
                                _ => "Reach Target",
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut obj_str,
                                    "reach".to_owned(),
                                    "Reach Target",
                                );
                                ui.selectable_value(
                                    &mut obj_str,
                                    "walk".to_owned(),
                                    "Walk Forward",
                                );
                                ui.selectable_value(
                                    &mut obj_str,
                                    "upright".to_owned(),
                                    "Keep Upright",
                                );
                            });
                        if obj_str != prev_obj {
                            out.updated_fields
                                .push(("objective".to_owned(), serde_json::json!(obj_str)));
                        }
                        ui.end_row();

                        lbl(ui, "Duration");
                        if ui
                            .add(
                                egui::DragValue::new(&mut duration)
                                    .range(0.2..=120.0)
                                    .speed(0.1)
                                    .suffix(" s"),
                            )
                            .changed()
                        {
                            out.updated_fields
                                .push(("duration".to_owned(), serde_json::json!(duration)));
                        }

                        lbl(ui, "Clearance");
                        if ui
                            .add(
                                egui::DragValue::new(&mut clearance)
                                    .range(0.0..=50.0)
                                    .speed(0.2)
                                    .suffix(" mm"),
                            )
                            .changed()
                        {
                            out.updated_fields
                                .push(("clearance".to_owned(), serde_json::json!(clearance)));
                        }
                        ui.end_row();

                        lbl(ui, "Iterations");
                        if ui
                            .add(egui::DragValue::new(&mut iterations).range(10..=5000).speed(5.0))
                            .changed()
                        {
                            out.updated_fields.push((
                                "iterations".to_owned(),
                                serde_json::json!(iterations as f64),
                            ));
                        }

                        lbl(ui, "Seed");
                        if ui.add(egui::DragValue::new(&mut seed).range(0..=999_999)).changed() {
                            out.updated_fields
                                .push(("seed".to_owned(), serde_json::json!(seed as f64)));
                        }
                        ui.end_row();

                        lbl(ui, "Target Body");
                        if ui
                            .add(egui::TextEdit::singleline(&mut body).desired_width(120.0))
                            .changed()
                        {
                            out.updated_fields.push(("body".to_owned(), serde_json::json!(body)));
                        }

                        lbl(ui, "Target XYZ");
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if ui
                                .add(
                                    egui::DragValue::new(&mut target_x)
                                        .speed(1.0)
                                        .prefix("X ")
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                out.updated_fields
                                    .push(("targetX".to_owned(), serde_json::json!(target_x)));
                            }
                            if ui
                                .add(
                                    egui::DragValue::new(&mut target_y)
                                        .speed(1.0)
                                        .prefix("Y ")
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                out.updated_fields
                                    .push(("targetY".to_owned(), serde_json::json!(target_y)));
                            }
                            if ui
                                .add(
                                    egui::DragValue::new(&mut target_z)
                                        .speed(1.0)
                                        .prefix("Z ")
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                out.updated_fields
                                    .push(("targetZ".to_owned(), serde_json::json!(target_z)));
                            }
                        });
                        ui.end_row();
                    },
                );
            });

        ui.add_space(6.0);

        // 3. Status Summary Banner (when a run result exists).
        if let Some(res) = input.last_result {
            let (badge_col, badge_text) = if res.ok && res.collision_free {
                (Color32::from_rgb(16, 185, 129), "OK · Collision-Free")
            } else if res.ok {
                (Color32::from_rgb(245, 158, 11), "OK · Contact Warning")
            } else {
                (Color32::from_rgb(239, 68, 68), "Failed")
            };
            egui::Frame::new()
                .fill(theme.with_alpha(theme.control, 200))
                .stroke(Stroke::new(1.0, badge_col))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        ui.label(
                            egui::RichText::new(badge_text).strong().size(11.5).color(badge_col),
                        );
                        if let Some(err_mm) = res.goal_error_mm {
                            ui.label(
                                egui::RichText::new(format!("Goal Error: {err_mm:.2} mm"))
                                    .size(11.5),
                            );
                        }
                        if res.best_score.is_finite() {
                            ui.label(
                                egui::RichText::new(format!("Score: {:.3}", res.best_score))
                                    .size(11.5),
                            );
                        }
                        ui.label(
                            egui::RichText::new(format!("Iters: {}", res.iterations_run))
                                .size(11.5)
                                .color(theme.color(theme.muted)),
                        );
                        ui.label(
                            egui::RichText::new(&res.summary)
                                .size(11.5)
                                .color(theme.color(theme.muted)),
                        );
                    });
                });
            ui.add_space(6.0);
        }

        // 4. Split remaining space between Joint Spec Table and Curve Preview.
        let avail_h = ui.available_height().max(180.0);
        let preview_h = (avail_h * 0.42).clamp(110.0, 220.0);
        let table_h = (avail_h - preview_h - 10.0).max(80.0);

        // 4a. Editable Joint Spec Table.
        egui::Frame::new()
            .fill(theme.with_alpha(theme.window, 225))
            .stroke(Stroke::new(1.0, theme.color(theme.border)))
            .corner_radius(8.0)
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.set_min_height(table_h);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Joint Specifications ({})", joints.len()))
                            .strong()
                            .size(12.0),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("+ Add Joint").clicked() {
                            let name = unique_joint_name(&joints);
                            joints.push(MotionPlanJointSpec {
                                name: name.clone(),
                                min_val: -180.0,
                                max_val: 180.0,
                                start_val: 0.0,
                                goal_val: 45.0,
                            });
                            state.rename_drafts.push(name);
                            joints_dirty = true;
                        }
                    });
                });
                ui.add_space(4.0);

                egui::ScrollArea::vertical()
                    .id_salt("mp-joints-scroll")
                    .max_height((table_h - 32.0).max(48.0))
                    .show(ui, |ui| {
                        egui::Grid::new("mp-joints-grid")
                            .num_columns(6)
                            .spacing([8.0, 4.0])
                            .striped(true)
                            .show(ui, |ui| {
                                let hdr = |ui: &mut egui::Ui, text: &str| {
                                    ui.label(
                                        egui::RichText::new(text)
                                            .size(11.0)
                                            .color(theme.color(theme.muted)),
                                    );
                                };
                                hdr(ui, "Joint");
                                hdr(ui, "Min");
                                hdr(ui, "Max");
                                hdr(ui, "Start");
                                hdr(ui, "Goal");
                                hdr(ui, "");
                                ui.end_row();

                                let mut remove_idx: Option<usize> = None;
                                for idx in 0..joints.len() {
                                    let col = LAYER_COLORS[idx % LAYER_COLORS.len()];
                                    ui.horizontal(|ui| {
                                        let (dot, _) = ui
                                            .allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                                        ui.painter().circle_filled(dot.center(), 3.5, col);
                                        let draft = &mut state.rename_drafts[idx];
                                        let resp = ui.add(
                                            egui::TextEdit::singleline(draft).desired_width(72.0),
                                        );
                                        if resp.lost_focus()
                                            || ui.input(|i| i.key_pressed(egui::Key::Enter))
                                        {
                                            let trimmed = draft.trim().to_owned();
                                            if !trimmed.is_empty()
                                                && trimmed != joints[idx].name
                                                && !joints
                                                    .iter()
                                                    .enumerate()
                                                    .any(|(j, x)| j != idx && x.name == trimmed)
                                            {
                                                let old = joints[idx].name.clone();
                                                joints[idx].name = trimmed.clone();
                                                out.renamed_joints.push((old, trimmed));
                                                joints_dirty = true;
                                            } else {
                                                *draft = joints[idx].name.clone();
                                            }
                                        }
                                    });

                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut joints[idx].min_val)
                                                .speed(1.0),
                                        )
                                        .changed()
                                    {
                                        joints_dirty = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut joints[idx].max_val)
                                                .speed(1.0),
                                        )
                                        .changed()
                                    {
                                        joints_dirty = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut joints[idx].start_val)
                                                .speed(1.0),
                                        )
                                        .changed()
                                    {
                                        joints_dirty = true;
                                    }
                                    if ui
                                        .add(
                                            egui::DragValue::new(&mut joints[idx].goal_val)
                                                .speed(1.0),
                                        )
                                        .changed()
                                    {
                                        joints_dirty = true;
                                    }

                                    let can_remove = joints.len() > 1;
                                    if ui
                                        .add_enabled(can_remove, egui::Button::new("×").small())
                                        .clicked()
                                    {
                                        remove_idx = Some(idx);
                                    }
                                    ui.end_row();
                                }

                                if let Some(idx) = remove_idx {
                                    let removed = joints.remove(idx);
                                    state.rename_drafts.remove(idx);
                                    out.removed_joints.push(removed.name);
                                    joints_dirty = true;
                                }
                            });
                    });
            });

        ui.add_space(6.0);

        // 4b. Compact Multi-Layer Curve Preview (evaluated via `eval_keyframe_layer`).
        show_trajectory_preview(ui, input.layers, input.current_time, duration.max(0.2), preview_h);
    });

    if joints_dirty {
        out.updated_joints = Some(joints);
    }

    out
}

fn show_trajectory_preview(
    ui: &mut egui::Ui,
    layers: &[KeyframeLayerSpec],
    current_time: f64,
    fallback_duration: f64,
    height: f32,
) {
    let theme = crate::theme::get();
    let avail = ui.available_rect_before_wrap();
    let rect = Rect::from_min_size(avail.min, Vec2::new(avail.width().max(60.0), height));
    ui.allocate_rect(rect, Sense::hover());

    let painter = ui.painter().with_clip_rect(rect);
    painter.rect(
        rect,
        8.0,
        theme.with_alpha(theme.window, 235),
        Stroke::new(1.0, theme.color(theme.border)),
        egui::StrokeKind::Inside,
    );

    let header_h = 22.0;
    painter.text(
        Pos2::new(rect.min.x + 10.0, rect.min.y + header_h * 0.5),
        egui::Align2::LEFT_CENTER,
        format!("Trajectory Preview ({} channels)", layers.len()),
        egui::FontId::proportional(11.5),
        theme.color(theme.muted),
    );

    // Legend on the right of the preview header.
    let mut lx = rect.max.x - 10.0;
    for (idx, layer) in layers.iter().enumerate().rev() {
        let col = LAYER_COLORS[idx % LAYER_COLORS.len()];
        let galley = painter.layout_no_wrap(layer.name.clone(), egui::FontId::monospace(10.5), col);
        let w = galley.size().x;
        if lx - w - 14.0 < rect.min.x + 165.0 {
            break;
        }
        lx -= w;
        painter.galley(Pos2::new(lx, rect.min.y + 4.0), galley, col);
        lx -= 10.0;
    }

    let plot = Rect::from_min_max(
        Pos2::new(rect.min.x + 10.0, rect.min.y + header_h + 2.0),
        Pos2::new(rect.max.x - 10.0, rect.max.y - 10.0),
    );
    if !plot.is_positive() {
        return;
    }

    let parsed: Vec<(&KeyframeLayerSpec, Vec<(f64, f64)>, f64)> = layers
        .iter()
        .map(|l| {
            let ks = parse_keyframes(&l.keyframes);
            let dur = l.effective_duration(&ks);
            (l, ks, dur)
        })
        .collect();

    let mut t_max = fallback_duration.max(0.2);
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for (l, ks, dur) in &parsed {
        t_max = t_max.max(l.start + *dur);
        for &(_, v) in ks {
            v_min = v_min.min(v);
            v_max = v_max.max(v);
        }
    }
    if !v_min.is_finite() || !v_max.is_finite() {
        v_min = -10.0;
        v_max = 10.0;
    }
    if (v_max - v_min).abs() < 1.0e-3 {
        v_min -= 10.0;
        v_max += 10.0;
    } else {
        let pad = (v_max - v_min) * 0.1;
        v_min -= pad;
        v_max += pad;
    }

    let t_to_x =
        |t: f64| -> f32 { plot.min.x + ((t / t_max).clamp(0.0, 1.0) as f32) * plot.width() };
    let v_to_y = |v: f64| -> f32 {
        let u = ((v - v_min) / (v_max - v_min)).clamp(0.0, 1.0) as f32;
        plot.max.y - u * plot.height()
    };

    // Subtle zero line when 0 is within vertical bounds.
    if v_min < 0.0 && v_max > 0.0 {
        let y0 = v_to_y(0.0);
        painter.line_segment(
            [Pos2::new(plot.min.x, y0), Pos2::new(plot.max.x, y0)],
            Stroke::new(1.0, theme.with_alpha(theme.border, 120)),
        );
    }

    let samples = 96usize;
    for (idx, (layer, ks, dur)) in parsed.iter().enumerate() {
        if ks.is_empty() {
            continue;
        }
        let col = LAYER_COLORS[idx % LAYER_COLORS.len()];
        let mode = AnimLoopMode::from_str(&layer.loop_mode);
        let pts: Vec<Pos2> = (0..=samples)
            .map(|s| {
                let t = t_max * (s as f64 / samples as f64);
                let v = eval_keyframe_layer(ks, layer.start, *dur, t, &layer.easing, mode);
                Pos2::new(t_to_x(t), v_to_y(v))
            })
            .collect();
        painter.add(egui::Shape::line(pts, Stroke::new(1.75, col)));

        for &(kt, kv) in ks {
            let p = Pos2::new(t_to_x(layer.start + kt), v_to_y(kv));
            painter.circle_filled(p, 2.5, col);
        }
    }

    // Playhead indicator.
    if current_time >= 0.0 && current_time <= t_max {
        let px = t_to_x(current_time);
        painter.line_segment(
            [Pos2::new(px, plot.min.y), Pos2::new(px, plot.max.y)],
            Stroke::new(1.25, Color32::from_rgb(245, 158, 11)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execute_motion_plan_converts_to_keyframe_layers_cleanly() {
        let req = MotionPlanRequest {
            mode: MotionPlanMode::RrtConnect,
            objective: MotionPlanObjective::ReachTarget,
            joints: vec![
                MotionPlanJointSpec {
                    name: "j1".to_owned(),
                    min_val: -180.0,
                    max_val: 180.0,
                    start_val: 0.0,
                    goal_val: 60.0,
                },
                MotionPlanJointSpec {
                    name: "j2".to_owned(),
                    min_val: -90.0,
                    max_val: 90.0,
                    start_val: -15.0,
                    goal_val: 30.0,
                },
            ],
            duration_sec: 4.0,
            clearance_mm: 2.0,
            iterations: 100,
            seed: 42,
            tracked_body: None,
            target_mm: Some([0.0, 0.0, 40.0]),
            knots_per_joint: 4,
        };

        let res = execute_motion_plan("mp_1", &req, None);
        assert!(res.ok, "standalone RRT-Connect should succeed: {}", res.summary);
        assert!(res.collision_free);

        let layers = result_to_keyframe_layers(&res);
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].name, "j1");
        assert_eq!(layers[1].name, "j2");
        assert!((layers[0].duration - 4.0).abs() < 1e-6);

        let k0 = parse_keyframes(&layers[0].keyframes);
        let k1 = parse_keyframes(&layers[1].keyframes);
        assert!(k0.len() >= 2);
        assert!(k1.len() >= 2);
        let v0_start = eval_keyframe_layer(
            &k0,
            0.0,
            layers[0].duration,
            0.0,
            &layers[0].easing,
            AnimLoopMode::Once,
        );
        let v0_end = eval_keyframe_layer(
            &k0,
            0.0,
            layers[0].duration,
            4.0,
            &layers[0].easing,
            AnimLoopMode::Once,
        );
        assert!((v0_start - 0.0).abs() < 1e-4);
        assert!((v0_end - 60.0).abs() < 1e-4);

        let v1_end = eval_keyframe_layer(
            &k1,
            0.0,
            layers[1].duration,
            4.0,
            &layers[1].easing,
            AnimLoopMode::Once,
        );
        assert!((v1_end - 30.0).abs() < 1e-4);

        // Also verify standalone Optimize fallback converts cleanly.
        let mut opt_req = req;
        opt_req.mode = MotionPlanMode::Optimize;
        opt_req.iterations = 25;
        let opt_res = execute_motion_plan("mp_1", &opt_req, None);
        assert!(opt_res.ok, "standalone CEM should succeed: {}", opt_res.summary);
        let opt_layers = result_to_keyframe_layers(&opt_res);
        assert_eq!(opt_layers.len(), 2);
        assert_eq!(opt_layers[0].name, "j1");
        assert_eq!(opt_layers[1].name, "j2");
    }
}
