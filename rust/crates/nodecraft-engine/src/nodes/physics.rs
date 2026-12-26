//! Physics assembly nodes (`rigidbody` and `physics`) plus shared `Part.physics`
//! merging used by `joint` and `combine`.

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_number, contract_text};
use nodecraft_exact::{
    BodyMotionKind, BodyPhysics, PhysicsAssembly, PhysicsWorldConfig, SimCheckConfig,
};

/// Registered for the `rigidbody` contract id.
pub(crate) struct RigidBody;

impl BuiltinNode for RigidBody {
    fn node_types(&self) -> &'static [&'static str] {
        &["rigidbody"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Rigid Body has no input shape".into());
        };
        let motion =
            match contract_text("rigidbody", node.values, "motion").to_ascii_lowercase().as_str() {
                "fixed" => BodyMotionKind::Fixed,
                "kinematic" => BodyMotionKind::Kinematic,
                _ => BodyMotionKind::Dynamic,
            };
        let collider = contract_text("rigidbody", node.values, "collider").to_string();
        let density_kg_m3 = contract_number("rigidbody", node.values, "density").max(1.0);
        let friction = contract_number("rigidbody", node.values, "friction").max(0.0);
        let restitution = contract_number("rigidbody", node.values, "restitution").clamp(0.0, 1.0);

        let mut assembly = source.physics.clone().unwrap_or_default();
        let multi = source.bodies.len() > 1;
        assembly.bodies = (0..source.bodies.len())
            .map(|idx| {
                let id = if multi { format!("{}#{idx}", node.id) } else { node.id.to_owned() };
                Some(BodyPhysics {
                    id,
                    motion,
                    density_kg_m3,
                    friction,
                    restitution,
                    collider: collider.clone(),
                    feature_node: Some(node.id.to_owned()),
                })
            })
            .collect();

        let mut out = (*source).clone();
        out.physics = Some(assembly);
        Ok(out)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

/// Registered for the `physics` contract id.
pub(crate) struct PhysicsWorld;

impl BuiltinNode for PhysicsWorld {
    fn node_types(&self) -> &'static [&'static str] {
        &["physics"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut combined: Option<Part> = None;
        let mut first_error: Option<String> = None;
        for operand in ctx.input_parts("shape") {
            match operand {
                Ok(part) => {
                    combined = Some(match combined {
                        Some(acc) => merge_physics_parts(&acc, &part),
                        None => (*part).clone(),
                    });
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if let Some(error) = &first_error {
            ctx.record_error(format!("Physics has failed operands: {error}"));
        }
        let Some(mut out) = combined else {
            return Err(first_error
                .map(|error| format!("Physics has failed operands: {error}"))
                .unwrap_or_else(|| "Physics has no input shape".into()));
        };
        if out.bodies.is_empty() && out.sketches.is_empty() {
            return Err(first_error
                .map(|error| format!("Physics has failed operands: {error}"))
                .unwrap_or_else(|| "Physics has no input shape".into()));
        }
        out.datums.clear();

        let gravity_z = contract_number("physics", node.values, "gravity");
        let ground_plane = contract_bool("physics", node.values, "groundPlane");
        let ground_z = contract_number("physics", node.values, "groundZ");
        let substeps =
            contract_number("physics", node.values, "substeps").round().clamp(1.0, 16.0) as u32;

        let assembly = out.physics.get_or_insert_with(PhysicsAssembly::default);
        assembly.world = Some(PhysicsWorldConfig {
            gravity_m_s2: [0.0, 0.0, gravity_z],
            ground_plane_z_mm: ground_plane.then_some(ground_z),
            substeps,
        });
        Ok(out)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let mut layout = Vec::new();
        for (port, input) in inputs {
            if *port == "shape" {
                layout.extend(input.iter().cloned());
            }
        }
        Some(layout)
    }
}

/// Registered for the `simcheck` contract id ("Track / Sim Check").
pub(crate) struct SimCheck;

impl BuiltinNode for SimCheck {
    fn node_types(&self) -> &'static [&'static str] {
        &["simcheck"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Track / Sim Check has no input shape".into());
        };
        let body = contract_text("simcheck", node.values, "body").trim().to_owned();
        let target_x = contract_number("simcheck", node.values, "targetX");
        let target_y = contract_number("simcheck", node.values, "targetY");
        let target_z = contract_number("simcheck", node.values, "targetZ");
        let tolerance_mm = contract_number("simcheck", node.values, "tolerance").max(0.1);
        let show_trail = contract_bool("simcheck", node.values, "showTrail");

        let mut out = (*source).clone();
        let assembly = out.physics.get_or_insert_with(PhysicsAssembly::default);
        assembly.sim_check = Some(SimCheckConfig {
            body,
            target_mm: [target_x, target_y, target_z],
            tolerance_mm,
            show_trail,
        });
        Ok(out)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

pub(crate) fn first_body_id(part: &Part, fallback: &str) -> String {
    if let Some(assembly) = &part.physics
        && let Some(Some(meta)) = assembly.bodies.first()
    {
        return meta.id.clone();
    }
    if let Some(body) = part.bodies.first()
        && let Some(name) = &body.name
    {
        return name.clone();
    }
    fallback.to_owned()
}

pub(crate) fn last_body_id(part: &Part, fallback: &str) -> String {
    if let Some(assembly) = &part.physics
        && let Some(Some(meta)) = assembly.bodies.last()
    {
        return meta.id.clone();
    }
    if let Some(body) = part.bodies.last()
        && let Some(name) = &body.name
    {
        return name.clone();
    }
    fallback.to_owned()
}

pub(crate) fn merge_physics_parts(a: &Part, b: &Part) -> Part {
    let mut bodies = a.bodies.clone();
    bodies.extend(b.bodies.clone());
    let mut sketches = a.sketches.clone();
    sketches.extend(b.sketches.clone());
    let mut datums = a.datums.clone();
    datums.extend(b.datums.clone());

    let physics = if a.physics.is_some() || b.physics.is_some() {
        let mut merged = PhysicsAssembly::default();
        let mut push_part_bodies = |part: &Part| {
            if let Some(p) = &part.physics {
                for idx in 0..part.bodies.len() {
                    merged.bodies.push(p.bodies.get(idx).cloned().flatten());
                }
                merged.joints.extend(p.joints.clone());
                if p.world.is_some() {
                    merged.world = p.world;
                }
                if p.sim_check.is_some() {
                    merged.sim_check = p.sim_check.clone();
                }
            } else {
                merged.bodies.extend(std::iter::repeat_n(None, part.bodies.len()));
            }
        };
        push_part_bodies(a);
        push_part_bodies(b);
        Some(merged)
    } else {
        None
    };

    let optics = if a.optics.is_some() || b.optics.is_some() {
        let mut merged = nodecraft_exact::OpticsAssembly::default();
        let mut push_optics = |part: &Part| {
            if let Some(o) = &part.optics {
                for idx in 0..part.bodies.len() {
                    merged.bodies.push(o.bodies.get(idx).cloned().flatten());
                }
                merged.lights.extend(o.lights.clone());
                merged.screens.extend(o.screens.clone());
                if o.sim.is_some() {
                    merged.sim = o.sim.clone();
                }
            } else {
                merged.bodies.extend(std::iter::repeat_n(None, part.bodies.len()));
            }
        };
        push_optics(a);
        push_optics(b);
        Some(merged)
    } else {
        None
    };

    Part { bodies, sketches, datums, physics, optics }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::part::PartNode;
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestPhysicsEval {
        input: Option<Arc<Part>>,
        inputs: Vec<Result<Arc<Part>, String>>,
    }

    impl TestPhysicsEval {
        fn single(part: Part) -> Self {
            Self { input: Some(Arc::new(part)), inputs: Vec::new() }
        }

        fn multi(parts: Vec<Part>) -> Self {
            let inputs: Vec<_> = parts.into_iter().map(|p| Ok(Arc::new(p))).collect();
            let first = inputs.first().and_then(|r| r.as_ref().ok()).cloned();
            Self { input: first, inputs }
        }
    }

    impl PartEval for TestPhysicsEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(self.input.clone())
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in physics tests")
        }

        fn input_state(&mut self, _port: &str) -> InputState {
            if self.input.is_some() || !self.inputs.is_empty() {
                InputState::Active
            } else {
                InputState::Unconnected
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            self.inputs.clone()
        }

        fn input_sketch(
            &mut self,
            _port: &str,
        ) -> Result<Option<Arc<crate::SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<crate::SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "physics-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn eval_part(id: &str, material: &str) -> Part {
        let source = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx = TestPhysicsEval::single(source);
        let values = serde_json::json!({
            "partNumber": "P-01",
            "partName": "Link",
            "material": material
        });
        PartNode.evaluate(NodeView::new(id, "part", &values, false), &mut ctx).expect("part eval")
    }

    #[test]
    fn part_supplies_default_physics_density_without_rigidbody() {
        let part = eval_part("part-al", "al6061");
        let part_assembly = part.physics.as_ref().expect("part should attach default physics");
        assert!(part_assembly.world.is_none(), "part alone must not activate physics world");

        let mut ctx = TestPhysicsEval::multi(vec![part]);
        let world_values = serde_json::json!({});
        let world = PhysicsWorld
            .evaluate(NodeView::new("phys-1", "physics", &world_values, false), &mut ctx)
            .expect("physics eval");

        let assembly = world.physics.as_ref().expect("physics assembly");
        assert!(assembly.world.is_some());
        assert_eq!(assembly.bodies.len(), 1);
        let body = assembly.bodies[0].as_ref().expect("default body physics");
        assert_eq!(body.id, "part-al");
        assert_eq!(body.motion, BodyMotionKind::Dynamic);
        assert!((body.density_kg_m3 - 2700.0).abs() < 1.0e-9);
        assert!((body.friction - 0.5).abs() < 1.0e-9);
        assert!((body.restitution - 0.1).abs() < 1.0e-9);
        assert_eq!(body.collider, "convexHull");
        assert_eq!(body.feature_node.as_deref(), Some("part-al"));
    }

    #[test]
    fn rigidbody_overrides_part_default_motion_and_friction() {
        let part = eval_part("part-al", "al6061");
        let mut ctx = TestPhysicsEval::single(part);
        let rb_values = serde_json::json!({
            "motion": "fixed",
            "friction": 1.5
        });
        let overridden = RigidBody
            .evaluate(NodeView::new("rb-1", "rigidbody", &rb_values, false), &mut ctx)
            .expect("rigidbody eval");

        let assembly = overridden.physics.as_ref().expect("physics assembly");
        assert_eq!(assembly.bodies.len(), 1);
        let body = assembly.bodies[0].as_ref().expect("overridden body physics");
        assert_eq!(body.id, "rb-1");
        assert_eq!(body.motion, BodyMotionKind::Fixed);
        assert!((body.friction - 1.5).abs() < 1.0e-9);
        assert_eq!(body.feature_node.as_deref(), Some("rb-1"));
    }

    #[test]
    fn physics_world_merges_multiple_inputs() {
        let al_part = eval_part("part-al", "al6061");
        let ss_part = eval_part("part-ss", "ss304");
        let mut rb_ctx = TestPhysicsEval::single(ss_part);
        let rb_values = serde_json::json!({
            "motion": "fixed",
            "friction": 1.2
        });
        let fixed_ss = RigidBody
            .evaluate(NodeView::new("rb-base", "rigidbody", &rb_values, false), &mut rb_ctx)
            .expect("rigidbody eval");

        let mut ctx = TestPhysicsEval::multi(vec![al_part, fixed_ss]);
        let world_values = serde_json::json!({});
        let world = PhysicsWorld
            .evaluate(NodeView::new("phys-2", "physics", &world_values, false), &mut ctx)
            .expect("physics eval");

        assert_eq!(world.bodies.len(), 2);
        let assembly = world.physics.as_ref().expect("physics assembly");
        assert!(assembly.world.is_some());
        assert_eq!(assembly.bodies.len(), 2);

        let b0 = assembly.bodies[0].as_ref().expect("first body physics");
        assert_eq!(b0.id, "part-al");
        assert_eq!(b0.motion, BodyMotionKind::Dynamic);
        assert!((b0.density_kg_m3 - 2700.0).abs() < 1.0e-9);

        let b1 = assembly.bodies[1].as_ref().expect("second body physics");
        assert_eq!(b1.id, "rb-base");
        assert_eq!(b1.motion, BodyMotionKind::Fixed);
        assert!((b1.friction - 1.2).abs() < 1.0e-9);
    }
}
