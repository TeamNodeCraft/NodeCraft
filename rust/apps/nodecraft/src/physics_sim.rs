//! Live in-viewport Rapier physics session & kinematic motion sweep controller.
//!
//! Converts an evaluated `ExactPart` with `PhysicsAssembly` metadata + its
//! resident `Vec<PlanInstance>` into a `nodecraft_physics::RapierWorld`.
//! Stepping the simulation only updates `PlanInstance::placement` transforms —
//! zero CAD re-evaluation and zero mesh re-tessellation while playing.

use nodecraft_display::PlanInstance;
use nodecraft_exact::{Affine3, AssemblyJointKind, BodyMotionKind, ExactPart, Placement};
use nodecraft_physics::{
    BodyMotion, CollisionShape, JointKind, JointMotor, JointSpec, MeshColliderMode, PhysicsScene,
    RapierWorld, RigidBodySpec, sweep_no_collisions,
};

const MAX_CACHED_FRAMES: usize = 3600;

pub struct PhysicsSession {
    pub scene: PhysicsScene,
    pub world: RapierWorld,
    pub base_plans: Vec<PlanInstance>,
    pub body_ids: Vec<String>,
    /// True for bodies whose CAD rest placement is an improper reflection
    /// (`det(L) < 0`, e.g. from `mirror`). Rapier simulates their centrally
    /// inverted collider (`v' = -v`) under the proper rigid rotation `-L`, and
    /// visual placements multiply back by `S = diag(-1, -1, -1, 1)`.
    body_reflected: Vec<bool>,
    pub anim_scene: Option<crate::animation::AnimScene>,
    pub playing: bool,
    pub substeps: u32,
    pub fps: f64,
    pub duration_sec: f64,
    pub speed: f64,
    pub loop_mode: crate::animation::AnimLoopMode,
    pub current_time: f64,
    frame_cache: Vec<Vec<Affine3>>,
    accum_sec: f64,
    ping_pong_rev: bool,
    pub sweep_status: Option<(bool, String)>,
    pub witness_points_mm: Vec<[f64; 3]>,
    pub sim_check: Option<nodecraft_exact::SimCheckConfig>,
    pub trail_points_mm: Vec<[f64; 3]>,
    pub goal_status: Option<(bool, String)>,
}

impl PhysicsSession {
    /// Build a live simulation session from an evaluated `ExactPart` and its
    /// resident GPU display `PlanInstance`s. Returns `None` if the part carries
    /// no physics metadata.
    pub fn from_exact_part(
        part: &ExactPart,
        mut base_plans: Vec<PlanInstance>,
        anim_scene: Option<crate::animation::AnimScene>,
        duration_sec: f64,
        fps: f64,
        loop_mode: crate::animation::AnimLoopMode,
    ) -> Result<Option<Self>, String> {
        let Some(assembly) = part.physics.as_ref() else {
            return Ok(None);
        };
        if part.bodies.is_empty() || base_plans.len() != part.bodies.len() {
            return Ok(None);
        }

        // Always anchor base_plans to the immutable CAD rest pose from ExactPart
        // so rebuilding a PhysicsSession from live viewport plans never
        // double-applies animation or physics transforms.
        for (plan, body) in base_plans.iter_mut().zip(part.bodies.iter()) {
            plan.placement = body.placement.clone();
        }

        let world_cfg = assembly.world;
        let gravity_m_s2 = world_cfg.map_or([0.0, 0.0, -9.81], |w| w.gravity_m_s2);
        let ground_plane_z_mm = world_cfg.and_then(|w| w.ground_plane_z_mm);
        let substeps = world_cfg.map_or(2, |w| w.substeps.clamp(1, 16));

        let driven_bodies = anim_scene
            .as_ref()
            .map(crate::animation::AnimScene::driven_body_ids)
            .unwrap_or_default();

        let mut bodies = Vec::with_capacity(part.bodies.len());
        let mut body_ids = Vec::with_capacity(part.bodies.len());
        let mut body_reflected = Vec::with_capacity(part.bodies.len());

        for (idx, body) in part.bodies.iter().enumerate() {
            let meta = assembly.bodies.get(idx).and_then(|m| m.as_ref());
            let id = meta.map_or_else(|| format!("body_{idx}"), |m| m.id.clone());
            let is_driven = base_plans.get(idx).is_some_and(|p| driven_bodies.contains(&p.body));
            let motion = if is_driven {
                BodyMotion::Kinematic
            } else {
                meta.map_or(if idx == 0 { BodyMotion::Fixed } else { BodyMotion::Dynamic }, |m| {
                    match m.motion {
                        BodyMotionKind::Dynamic => BodyMotion::Dynamic,
                        BodyMotionKind::Fixed => BodyMotion::Fixed,
                        BodyMotionKind::Kinematic => BodyMotion::Kinematic,
                    }
                })
            };
            let mode = match meta.map(|m| m.collider.as_str()) {
                Some("convexHull") => MeshColliderMode::ConvexHull,
                Some("trimesh") => MeshColliderMode::Trimesh,
                _ => MeshColliderMode::ConvexDecomposition,
            };
            let raw_mat = *body.placement.matrix();
            let reflected = linear_det3(&raw_mat.rows()) < 0.0;
            let display = nodecraft_layers::tessellate_kernel(&body.brep, 0.5)?;
            let shape = {
                let s = CollisionShape::from_protocol_mesh(&display.mesh, mode);
                if reflected { s.inverted() } else { s }
            };
            let m = to_rapier_pose(raw_mat, reflected).rows();
            let initial_pos_mm = [m[0][3], m[1][3], m[2][3]];
            let initial_rot_quat = rot3_to_quat([
                [m[0][0], m[0][1], m[0][2]],
                [m[1][0], m[1][1], m[1][2]],
                [m[2][0], m[2][1], m[2][2]],
            ]);

            bodies.push(RigidBodySpec {
                id: id.clone(),
                motion,
                shape,
                initial_pos_mm,
                initial_rot_quat,
                density_kg_m3: meta.map_or(2700.0, |m| m.density_kg_m3),
                mass_override_kg: None,
                friction: meta.map_or(0.5, |m| m.friction),
                restitution: meta.map_or(0.0, |m| m.restitution),
                linear_damping: 0.05,
                angular_damping: 0.05,
                feature_node: meta
                    .and_then(|m| m.feature_node.clone())
                    .or_else(|| body.provenance.last().cloned()),
            });
            body_ids.push(id);
            body_reflected.push(reflected);
        }

        let reflected_by_id: std::collections::HashMap<&str, bool> =
            body_ids.iter().zip(body_reflected.iter()).map(|(id, &r)| (id.as_str(), r)).collect();
        let joints = assembly
            .joints
            .iter()
            .filter(|j| {
                reflected_by_id.contains_key(j.parent.as_str())
                    && reflected_by_id.contains_key(j.child.as_str())
            })
            .map(|j| {
                let p_refl = reflected_by_id.get(j.parent.as_str()).copied().unwrap_or(false);
                let c_refl = reflected_by_id.get(j.child.as_str()).copied().unwrap_or(false);
                let anchor_parent_mm = if p_refl {
                    [-j.anchor_parent_mm[0], -j.anchor_parent_mm[1], -j.anchor_parent_mm[2]]
                } else {
                    j.anchor_parent_mm
                };
                let anchor_child_mm = if c_refl {
                    [-j.anchor_child_mm[0], -j.anchor_child_mm[1], -j.anchor_child_mm[2]]
                } else {
                    j.anchor_child_mm
                };
                JointSpec {
                    id: j.id.clone(),
                    parent: j.parent.clone(),
                    child: j.child.clone(),
                    anchor_parent_mm,
                    anchor_child_mm,
                    kind: match j.kind {
                        AssemblyJointKind::Fixed => JointKind::Fixed,
                        AssemblyJointKind::Revolute { axis, limits_rad } => JointKind::Revolute {
                            axis: if p_refl { [-axis[0], -axis[1], -axis[2]] } else { axis },
                            limits_rad,
                        },
                        AssemblyJointKind::Prismatic { axis, limits_mm } => JointKind::Prismatic {
                            axis: if p_refl { [-axis[0], -axis[1], -axis[2]] } else { axis },
                            limits_mm,
                        },
                        AssemblyJointKind::Spherical => JointKind::Spherical,
                    },
                    motor: j.motor.map(|m| JointMotor {
                        target_pos: m.target_pos,
                        target_vel: m.target_vel,
                        stiffness: m.stiffness,
                        damping: m.damping,
                        max_force: m.max_force,
                    }),
                    use_multibody: true,
                    feature_node: j.feature_node.clone(),
                }
            })
            .collect();

        let scene = PhysicsScene {
            gravity_m_s2,
            ground_plane_z_mm,
            bodies,
            joints,
            allow_adjacent_collision: false,
        };
        let fps = if fps.is_finite() { fps.clamp(1.0, 240.0) } else { 60.0 };
        let duration_sec = if duration_sec.is_finite() { duration_sec.max(1.0 / fps) } else { 8.0 };
        let world = RapierWorld::build(&scene)?;
        let mut session = Self {
            scene,
            world,
            base_plans,
            body_ids,
            body_reflected,
            anim_scene,
            playing: false,
            substeps,
            fps,
            duration_sec,
            speed: 1.0,
            loop_mode,
            current_time: 0.0,
            frame_cache: Vec::new(),
            accum_sec: 0.0,
            ping_pong_rev: false,
            sweep_status: None,
            witness_points_mm: Vec::new(),
            sim_check: assembly.sim_check.clone(),
            trail_points_mm: Vec::new(),
            goal_status: None,
        };
        session.apply_anim_at(0.0, true);
        let frame0 = session.capture_poses();
        session.frame_cache.push(frame0);
        Ok(Some(session))
    }

    fn apply_anim_at(&mut self, time_sec: f64, immediate: bool) {
        let Some(anim) = self.anim_scene.as_ref() else {
            return;
        };
        let overrides = anim.evaluate(time_sec);
        if overrides.is_empty() {
            return;
        }
        for (idx, base) in self.base_plans.iter().enumerate() {
            if let Some(col_f32) = overrides.get(&base.body)
                && let Some(id) = self.body_ids.get(idx)
            {
                let mut col_f64 = [[0.0f64; 4]; 4];
                for c in 0..4 {
                    for r in 0..4 {
                        col_f64[c][r] = f64::from(col_f32[c][r]);
                    }
                }
                let delta = Affine3::from_column_major(col_f64);
                let target = delta.compose(*base.placement.matrix());
                let reflected = self.body_reflected.get(idx).copied().unwrap_or(false);
                let rapier_target = to_rapier_pose(target, reflected);
                self.world.set_kinematic_pose_mm(id, rapier_target.rows(), immediate);
            }
        }
    }

    /// Seek deterministically to `time_sec` using the per-frame pose cache.
    /// Scrubbing backward or within already-simulated frames is O(1).
    pub fn seek_to_time(&mut self, time_sec: f64) -> Vec<PlanInstance> {
        let clamped = time_sec.clamp(0.0, self.duration_sec);
        let target_frame = ((clamped * self.fps).round() as usize).min(MAX_CACHED_FRAMES);
        let dt = 1.0 / self.fps;
        let substeps = self.substeps.max(1);
        let sub_dt = (dt / f64::from(substeps)).clamp(1.0e-4, 1.0 / 30.0);
        while self.frame_cache.len() <= target_frame {
            for _ in 0..substeps {
                let next_t = self.world.time() + sub_dt;
                self.apply_anim_at(next_t, false);
                self.world.step(sub_dt);
            }
            self.frame_cache.push(self.capture_poses());
        }
        self.current_time = (target_frame as f64 / self.fps).min(self.duration_sec);
        self.plans_from_frame(target_frame)
    }

    /// Pause playback and advance deterministically by one frame.
    pub fn step_one_frame(&mut self) -> Vec<PlanInstance> {
        self.playing = false;
        self.accum_sec = 0.0;
        let next_t = (self.current_time + 1.0 / self.fps).min(self.duration_sec);
        self.seek_to_time(next_t)
    }

    /// Advance the unified timeline clock by `wall_dt * speed` (respecting loop
    /// mode and ping-pong direction) and return the posed `PlanInstance`s.
    pub fn advance_playback(&mut self, wall_dt: f64) -> Vec<PlanInstance> {
        let frame_dt = 1.0 / self.fps;
        self.accum_sec += wall_dt.max(0.0) * self.speed;
        let frames = (self.accum_sec / frame_dt + 1.0e-9).floor();
        if frames < 1.0 {
            return self.current_plans();
        }
        let step_t = frames * frame_dt;
        self.accum_sec = (self.accum_sec - step_t).max(0.0);

        let mut next_t = if self.ping_pong_rev {
            self.current_time - step_t
        } else {
            self.current_time + step_t
        };
        match self.loop_mode {
            crate::animation::AnimLoopMode::Once => {
                if next_t >= self.duration_sec {
                    next_t = self.duration_sec;
                    self.playing = false;
                } else if next_t <= 0.0 {
                    next_t = 0.0;
                    self.playing = false;
                }
            }
            crate::animation::AnimLoopMode::Loop => {
                if self.duration_sec > 1.0e-9 && next_t >= self.duration_sec {
                    next_t = next_t.rem_euclid(self.duration_sec);
                } else if next_t < 0.0 {
                    next_t = 0.0;
                }
            }
            crate::animation::AnimLoopMode::PingPong => {
                let period = self.duration_sec * 2.0;
                if period > 1.0e-9 {
                    if next_t >= self.duration_sec {
                        let p = next_t.rem_euclid(period);
                        if p < self.duration_sec {
                            next_t = p;
                            self.ping_pong_rev = false;
                        } else {
                            next_t = period - p;
                            self.ping_pong_rev = true;
                        }
                    } else if next_t <= 0.0 {
                        let p = (-next_t).rem_euclid(period);
                        if p <= self.duration_sec {
                            next_t = p;
                            self.ping_pong_rev = false;
                        } else {
                            next_t = period - p;
                            self.ping_pong_rev = true;
                        }
                    }
                } else {
                    next_t = 0.0;
                    self.ping_pong_rev = false;
                }
            }
        }
        self.seek_to_time(next_t)
    }

    pub fn cycle_loop_mode(&mut self) {
        self.loop_mode = self.loop_mode.next();
        if self.loop_mode != crate::animation::AnimLoopMode::PingPong {
            self.ping_pong_rev = false;
        }
    }

    pub fn cycle_speed(&mut self) {
        const SPEEDS: [f64; 4] = [0.25, 0.5, 1.0, 2.0];
        let next_idx = SPEEDS
            .iter()
            .position(|&s| (self.speed - s).abs() < 0.05)
            .map_or(2, |i| (i + 1) % SPEEDS.len());
        self.speed = SPEEDS[next_idx];
    }

    /// Hot-swap the realtime `AnimScene` and timeline settings without
    /// re-tessellating B-reps or rebuilding Rapier VHACD colliders (< 1 ms).
    pub fn update_animation(
        &mut self,
        anim_scene: Option<crate::animation::AnimScene>,
        duration_sec: f64,
        fps: f64,
        loop_mode: crate::animation::AnimLoopMode,
    ) -> Vec<PlanInstance> {
        self.anim_scene = anim_scene;
        self.fps = if fps.is_finite() { fps.clamp(1.0, 240.0) } else { 60.0 };
        self.duration_sec =
            if duration_sec.is_finite() { duration_sec.max(1.0 / self.fps) } else { 8.0 };
        self.loop_mode = loop_mode;
        let saved_t = self.current_time.clamp(0.0, self.duration_sec);
        let _ = self.world.reset();
        self.apply_anim_at(0.0, true);
        self.frame_cache.clear();
        self.frame_cache.push(self.capture_poses());
        self.current_time = 0.0;
        self.accum_sec = 0.0;
        self.ping_pong_rev = false;
        self.witness_points_mm.clear();
        if saved_t > 1e-6 {
            // Apply instantaneous kinematic pose at `saved_t` so dragging
            // keyframes gives immediate 60 FPS visual feedback without stepping
            // hundreds of physics substeps on every drag pixel.
            self.apply_anim_at(saved_t, true);
            self.current_time = saved_t;
            self.updated_plans()
        } else {
            self.current_plans()
        }
    }

    /// Reset back to `t = 0`, clear the frame cache, and return the initial
    /// posed placements.
    pub fn reset(&mut self) -> Result<Vec<PlanInstance>, String> {
        self.playing = false;
        self.world.reset()?;
        self.apply_anim_at(0.0, true);
        self.frame_cache.clear();
        self.frame_cache.push(self.capture_poses());
        self.current_time = 0.0;
        self.accum_sec = 0.0;
        self.ping_pong_rev = false;
        self.witness_points_mm.clear();
        Ok(self.current_plans())
    }

    pub fn current_plans(&self) -> Vec<PlanInstance> {
        if self.frame_cache.is_empty() {
            return self.updated_plans();
        }
        let idx = ((self.current_time * self.fps).round() as usize).min(self.frame_cache.len() - 1);
        self.plans_from_frame(idx)
    }

    /// Run `no_collisions()` / tolerance check: for animated physics scenes,
    /// inspects dynamic-vs-kinematic contact tolerances across the full
    /// simulated trajectory (`0..duration_sec`); otherwise sweeps all 1-DOF
    /// passive joints.
    pub fn run_collision_sweep(&mut self) {
        let has_driven = self.anim_scene.as_ref().is_some_and(|a| !a.driven_body_ids().is_empty());
        let result = if has_driven {
            let saved_t = self.current_time;
            let _ = self.seek_to_time(self.duration_sec);
            let stride = (self.frame_cache.len() / 64).max(1);
            let sampled: Vec<(f64, Vec<[[f64; 4]; 4]>)> = self
                .frame_cache
                .iter()
                .enumerate()
                .filter(|(i, _)| i % stride == 0 || *i + 1 == self.frame_cache.len())
                .map(|(i, poses)| (i as f64 / self.fps, poses.iter().map(|m| m.rows()).collect()))
                .collect();
            let _ = self.seek_to_time(saved_t);
            nodecraft_physics::check_trajectory_tolerances(&self.scene, &sampled, -0.35, true)
        } else {
            sweep_no_collisions(&self.scene, 24, 0.5)
        };
        match result {
            Ok(Ok(cert)) => {
                self.witness_points_mm.clear();
                self.sweep_status = Some((
                    true,
                    format!(
                        "Clear ({} poses, min {:.2} mm)",
                        cert.samples_tested, cert.min_clearance_mm
                    ),
                ));
            }
            Ok(Err(w)) => {
                self.witness_points_mm = vec![w.point_a_mm, w.point_b_mm];
                let detail = if w.joint_id == "t" {
                    format!(
                        "Crush {:.2} mm: {} ↔ {} at t = {:.2}s",
                        w.penetration_mm, w.body_a, w.body_b, w.joint_value
                    )
                } else {
                    format!(
                        "Collision: {} ↔ {} at {} = {:.2}",
                        w.body_a, w.body_b, w.joint_id, w.joint_value
                    )
                };
                self.sweep_status = Some((false, detail));
            }
            Err(err) => {
                self.witness_points_mm.clear();
                self.sweep_status = Some((false, format!("Sweep error: {err}")));
            }
        }
    }

    /// Find the index of the tracked body (matching `filter` if non-empty, else
    /// the first `Dynamic` body in the scene).
    pub fn tracked_body_index(&self, filter: Option<&str>) -> Option<usize> {
        let f = filter.map(str::trim).filter(|s| !s.is_empty());
        if let Some(needle) = f {
            if let Some(idx) = self.body_ids.iter().position(|id| id == needle) {
                return Some(idx);
            }
            if let Some(idx) = self.body_ids.iter().position(|id| id.contains(needle)) {
                return Some(idx);
            }
        }
        self.scene.bodies.iter().position(|b| b.motion == BodyMotion::Dynamic)
    }

    /// Extract the 3D world-space trajectory trail of the tracked body up to
    /// `current_time`, and evaluate the `sim_check` goal if configured.
    pub fn current_trail_and_target(&self) -> (Vec<[f64; 3]>, Option<([f64; 3], bool)>) {
        let Some(cfg) = self.sim_check.as_ref() else {
            return (self.trail_points_mm.clone(), None);
        };
        if !cfg.show_trail {
            return (Vec::new(), None);
        }
        let Some(idx) = self.tracked_body_index(Some(&cfg.body)) else {
            return (Vec::new(), None);
        };
        let end_frame = ((self.current_time * self.fps).round() as usize)
            .min(self.frame_cache.len().saturating_sub(1));
        let mut pts = Vec::with_capacity(end_frame + 1);
        for f in 0..=end_frame {
            if let Some(m) = self.frame_cache.get(f).and_then(|row| row.get(idx)) {
                let r = m.rows();
                pts.push([r[0][3], r[1][3], r[2][3]]);
            }
        }
        let passed = pts.last().is_some_and(|p| {
            let dx = p[0] - cfg.target_mm[0];
            let dy = p[1] - cfg.target_mm[1];
            let dz = p[2] - cfg.target_mm[2];
            (dx * dx + dy * dy + dz * dz).sqrt() <= cfg.tolerance_mm
        });
        (pts, Some((cfg.target_mm, passed)))
    }

    /// Run the full deterministic trajectory (`0..duration_sec`) and return a
    /// structured JSON telemetry & tolerance report for closed-loop inspection.
    pub fn run_trajectory_report(
        &mut self,
        body_filter: Option<&str>,
        target_mm: Option<[f64; 3]>,
        tolerance_mm: f64,
    ) -> serde_json::Value {
        let _ = self.reset();
        let _ = self.seek_to_time(self.duration_sec);

        let effective_filter = body_filter
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.sim_check.as_ref().map(|c| c.body.as_str()));
        let effective_target = target_mm.or_else(|| self.sim_check.as_ref().map(|c| c.target_mm));
        let effective_tol = if target_mm.is_some() {
            tolerance_mm.max(0.1)
        } else {
            self.sim_check.as_ref().map_or(tolerance_mm.max(0.1), |c| c.tolerance_mm)
        };

        let Some(body_idx) = self.tracked_body_index(effective_filter) else {
            return serde_json::json!({
                "ok": false,
                "error": "no dynamic body found in physics scene",
                "bodies": self.body_ids,
            });
        };

        let mut trail = Vec::with_capacity(self.frame_cache.len());
        let mut waypoints = Vec::new();
        let mut max_z = f64::NEG_INFINITY;
        let mut min_z = f64::INFINITY;
        let stride = (self.fps * 0.25).round().max(1.0) as usize;

        for (i, poses) in self.frame_cache.iter().enumerate() {
            let r = poses[body_idx].rows();
            let p = [r[0][3], r[1][3], r[2][3]];
            max_z = max_z.max(p[2]);
            min_z = min_z.min(p[2]);
            trail.push(p);
            if i % stride == 0 || i + 1 == self.frame_cache.len() {
                waypoints.push(serde_json::json!({
                    "t": (i as f64 / self.fps * 100.0).round() / 100.0,
                    "x": (p[0] * 100.0).round() / 100.0,
                    "y": (p[1] * 100.0).round() / 100.0,
                    "z": (p[2] * 100.0).round() / 100.0,
                }));
            }
        }
        self.trail_points_mm = trail.clone();
        let start_pos = trail.first().copied().unwrap_or([0.0; 3]);
        let end_pos = trail.last().copied().unwrap_or([0.0; 3]);

        let (goal_error_mm, passed) = if let Some(tgt) = effective_target {
            let err = ((end_pos[0] - tgt[0]).powi(2)
                + (end_pos[1] - tgt[1]).powi(2)
                + (end_pos[2] - tgt[2]).powi(2))
            .sqrt();
            let ok = err <= effective_tol;
            self.goal_status =
                Some((ok, format!("Goal: {:.1} mm {}", err, if ok { "✓" } else { "✗" })));
            (Some((err * 100.0).round() / 100.0), Some(ok))
        } else {
            (None, None)
        };

        // Run dynamic-vs-kinematic contact tolerance check on the baked frames.
        let check_stride = (self.frame_cache.len() / 64).max(1);
        let sampled: Vec<(f64, Vec<[[f64; 4]; 4]>)> = self
            .frame_cache
            .iter()
            .enumerate()
            .filter(|(i, _)| i % check_stride == 0 || *i + 1 == self.frame_cache.len())
            .map(|(i, poses)| (i as f64 / self.fps, poses.iter().map(|m| m.rows()).collect()))
            .collect();
        let clearance_json = match nodecraft_physics::check_trajectory_tolerances(
            &self.scene,
            &sampled,
            -0.35,
            true,
        ) {
            Ok(Ok(cert)) => serde_json::json!({
                "passed": true,
                "samplesTested": cert.samples_tested,
                "minClearanceMm": (cert.min_clearance_mm * 100.0).round() / 100.0,
                "closestPair": cert.closest_pair,
            }),
            Ok(Err(w)) => {
                self.witness_points_mm = vec![w.point_a_mm, w.point_b_mm];
                serde_json::json!({
                    "passed": false,
                    "penetrationMm": (w.penetration_mm * 100.0).round() / 100.0,
                    "bodyA": w.body_a,
                    "bodyB": w.body_b,
                    "t": (w.joint_value * 100.0).round() / 100.0,
                })
            }
            Err(err) => serde_json::json!({ "passed": false, "error": err }),
        };

        serde_json::json!({
            "ok": true,
            "bodyId": self.body_ids[body_idx],
            "durationSec": self.duration_sec,
            "frames": self.frame_cache.len(),
            "startPos": start_pos,
            "endPos": end_pos,
            "maxZ": (max_z * 100.0).round() / 100.0,
            "minZ": (min_z * 100.0).round() / 100.0,
            "target": effective_target,
            "toleranceMm": effective_tol,
            "goalErrorMm": goal_error_mm,
            "passed": passed,
            "clearance": clearance_json,
            "waypoints": waypoints,
        })
    }

    fn capture_poses(&self) -> Vec<Affine3> {
        self.base_plans
            .iter()
            .enumerate()
            .map(|(idx, base)| {
                if let Some(id) = self.body_ids.get(idx)
                    && let Some(pose) = self.world.pose(id)
                {
                    Affine3::from_rows(pose.matrix_mm)
                } else {
                    *base.placement.matrix()
                }
            })
            .collect()
    }

    fn plans_from_frame(&self, frame_idx: usize) -> Vec<PlanInstance> {
        let Some(poses) = self.frame_cache.get(frame_idx) else {
            return self.updated_plans();
        };
        self.base_plans
            .iter()
            .enumerate()
            .map(|(idx, base)| {
                let mut plan = base.clone();
                if let Some(mat) = poses.get(idx) {
                    let reflected = self.body_reflected.get(idx).copied().unwrap_or(false);
                    plan.placement = to_visual_placement(*mat, reflected);
                }
                plan
            })
            .collect()
    }

    fn updated_plans(&self) -> Vec<PlanInstance> {
        self.base_plans
            .iter()
            .enumerate()
            .map(|(idx, base)| {
                let mut plan = base.clone();
                if let Some(id) = self.body_ids.get(idx)
                    && let Some(pose) = self.world.pose(id)
                {
                    let reflected = self.body_reflected.get(idx).copied().unwrap_or(false);
                    plan.placement =
                        to_visual_placement(Affine3::from_rows(pose.matrix_mm), reflected);
                }
                plan
            })
            .collect()
    }
}

fn linear_det3(m: &[[f64; 4]; 4]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Right-multiply by `S = diag(-1, -1, -1, 1)` (central inversion).
/// Maps between a CAD body's reflected placement (`det < 0`) and the proper
/// `SE(3)` pose (`det > 0`) used by Rapier for the inverted collider mesh.
fn negate_linear_3x3(m: Affine3) -> Affine3 {
    let mut r = m.rows();
    for row in r.iter_mut().take(3) {
        row[0] = -row[0];
        row[1] = -row[1];
        row[2] = -row[2];
    }
    Affine3::from_rows(r)
}

fn to_rapier_pose(m: Affine3, reflected: bool) -> Affine3 {
    if reflected { negate_linear_3x3(m) } else { m }
}

fn to_visual_placement(rapier_pose: Affine3, reflected: bool) -> Placement {
    Placement::from_matrix(if reflected { negate_linear_3x3(rapier_pose) } else { rapier_pose })
}

/// Convert a 3x3 rotation matrix (row-major) into a unit quaternion `[x, y, z, w]`.
fn rot3_to_quat(m: [[f64; 3]; 3]) -> [f64; 4] {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let (x, y, z, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s)
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        (0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s)
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        ((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s)
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        ((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s)
    };
    let len = (x * x + y * y + z * z + w * w).sqrt().max(1.0e-12);
    [x / len, y / len, z / len, w / len]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn robot_pick_and_place_reaches_goal_in_locating_nest() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../examples/manufacturable-ik-robot-pick-place.nodecraft");
        if !path.exists() {
            // `examples/` is not exported in the public source snapshot.
            return;
        }
        let raw = std::fs::read_to_string(&path).expect("read example");
        let val: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
        let doc: nodecraft_session::GraphDocument =
            serde_json::from_value(val.clone()).expect("parse doc");
        let req_val = serde_json::json!({
            "requestId": 1,
            "targets": ["physics_world"],
            "nodes": val["root"]["nodes"],
            "connections": val["root"]["connections"],
        });
        let request: nodecraft_protocol::Request =
            serde_json::from_value(req_val).expect("parse request");
        let out =
            nodecraft_engine::evaluate_exact(request, nodecraft_engine::EngineCache::new(), None);
        assert!(
            out.response.node_errors.is_empty(),
            "robot example must have zero node errors: {:?}",
            out.response.node_errors
        );
        let part = out.exact_parts.get("physics_world").expect("physics_world");
        let plans: Vec<PlanInstance> = part
            .bodies
            .iter()
            .enumerate()
            .map(|(i, b)| PlanInstance {
                target: "physics_world".into(),
                plan: Arc::new(nodecraft_layers::tess::TessPlan {
                    faces: Vec::new(),
                    edges: Vec::new(),
                    edge_faces: Vec::new(),
                }),
                face_colors: Vec::new(),
                material: None,
                body: (i as u64) + 1,
                placement: b.placement.clone(),
                edge_ids: Arc::from([]),
                edge_classes: Arc::from([]),
                provenance: Arc::from(b.provenance.clone()),
                face_origins: Arc::from([]),
            })
            .collect();
        let anim = crate::animation::AnimScene::compile(&doc, &plans);
        assert!(anim.has_animation, "example must compile realtime animation");
        let mut session = PhysicsSession::from_exact_part(
            part,
            plans,
            Some(anim),
            8.0,
            60.0,
            crate::animation::AnimLoopMode::Once,
        )
        .expect("build physics")
        .expect("some session");
        let report =
            session.run_trajectory_report(Some("ball_rb"), Some([-65.0, 180.0, 36.7]), 8.0);
        assert_eq!(
            report["passed"].as_bool(),
            Some(true),
            "ball must land inside placement locating nest: {report}"
        );
        let end_z = report["endPos"][2].as_f64().unwrap_or(0.0);
        assert!(end_z > 30.0, "ball must rest on pedestal, not floor (end_z={end_z})");

        // Regression test: mirrored bodies (det < 0, e.g. `bearing_sh_pair`)
        // must keep their exact reflected orientation throughout animation
        // rather than collapsing to an identity quaternion in Rapier.
        let reflected_indices: Vec<usize> = session
            .body_reflected
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| r.then_some(i))
            .collect();
        assert!(
            !reflected_indices.is_empty(),
            "robot example must include mirrored bodies (bearing_sh_pair)"
        );
        let anim_check = session.anim_scene.as_ref().expect("anim_scene").clone();
        for &t in &[0.0_f64, 2.0, 4.0] {
            let posed = session.seek_to_time(t);
            let overrides = anim_check.evaluate(t);
            for &idx in &reflected_indices {
                let base = &part.bodies[idx];
                let expected = if let Some(col_f32) = overrides.get(&posed[idx].body) {
                    let mut col_f64 = [[0.0f64; 4]; 4];
                    for c in 0..4 {
                        for r in 0..4 {
                            col_f64[c][r] = f64::from(col_f32[c][r]);
                        }
                    }
                    Affine3::from_column_major(col_f64).compose(*base.placement.matrix())
                } else {
                    *base.placement.matrix()
                };
                let got = posed[idx].placement.matrix().rows();
                let exp = expected.rows();
                assert!(
                    linear_det3(&got) < -0.5,
                    "reflected body {idx} at t={t} lost negative determinant: {got:?}"
                );
                for r in 0..3 {
                    for c in 0..4 {
                        assert!(
                            (got[r][c] - exp[r][c]).abs() < 1.0e-3,
                            "reflected body {idx} at t={t} mismatch at [{r}][{c}]: got {} vs exp {}",
                            got[r][c],
                            exp[r][c]
                        );
                    }
                }
            }
        }

        // Regression test: rebuilding PhysicsSession from already-posed viewport
        // plans (e.g. after switching inspector/viewed nodes) must reset base
        // placements from ExactPart rather than double-applying transforms.
        let posed_plans = session.seek_to_time(4.0);
        let anim2 = crate::animation::AnimScene::compile(&doc, &posed_plans);
        let mut rebuilt = PhysicsSession::from_exact_part(
            part,
            posed_plans,
            Some(anim2),
            8.0,
            60.0,
            crate::animation::AnimLoopMode::Once,
        )
        .expect("rebuild physics from posed plans")
        .expect("some rebuilt session");
        let report2 =
            rebuilt.run_trajectory_report(Some("ball_rb"), Some([-65.0, 180.0, 36.7]), 8.0);
        assert_eq!(
            report2["passed"].as_bool(),
            Some(true),
            "rebuilt session from posed plans must match original trajectory: {report2}"
        );
        for axis in 0..3 {
            let a = report["endPos"][axis].as_f64().unwrap();
            let b = report2["endPos"][axis].as_f64().unwrap();
            assert!(
                (a - b).abs() < 1.0e-3,
                "axis {axis} diverged after rebuild from posed plans: {a} vs {b}"
            );
        }
    }
}
