//! Pocket: cuts a weight-relief pocket from a 2D profile with wall inset and
//! machinable corner tool radius.
//!
//! Offsets the input `profile` sketch inward by `-wall` (with tangent circular
//! corner rounding `cornerRadius`) via [`super::offsetcurve::evaluate_offset_sketch`],
//! extrudes every resulting profile to `depth + 1.0`, positions the cutter at
//! the top (`max_z - depth` to `max_z + 1.0` when `fromTop`) or bottom
//! (`min_z - 1.0` to `min_z + depth`) of `shape`, and subtracts it from `shape`
//! via `scx_boolean::boolean(..., BooleanOp::Subtract, ...)`.

use std::sync::Arc;

use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex, contract_bool, contract_number};

/// Registered for the `pocket` contract id.
pub(crate) struct PocketNode;

impl BuiltinNode for PocketNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["pocket"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(shape_part) = ctx.input_part(&["shape"])? else {
            return Err("Pocket requires a shape input".into());
        };
        let Some(profile_sketch) = ctx.input_sketch("profile")? else {
            return Err("Pocket requires a profile sketch input".into());
        };

        let depth = contract_number("pocket", node.values, "depth");
        let wall = contract_number("pocket", node.values, "wall").max(0.0);
        let corner_radius = contract_number("pocket", node.values, "cornerRadius").max(0.0);
        let from_top = contract_bool("pocket", node.values, "fromTop");

        if !depth.is_finite() || depth <= 1.0e-4 {
            return Err("Pocket: depth must be positive.".into());
        }

        let solids = shape_part.realized_bodies()?;
        if solids.is_empty() {
            return Err("Pocket shape input has no solid geometry".into());
        }

        let (min_z, max_z) = bodies_z_bounds(&solids)
            .ok_or_else(|| "Pocket: target shape has no finite bounds".to_owned())?;

        let offset_values = serde_json::json!({
            "distance": -wall,
            "cornerRadius": corner_radius,
        });
        let inset = super::offsetcurve::evaluate_offset_sketch(&profile_sketch, &offset_values)?;
        if inset.profiles.is_empty() {
            return Err("Pocket: wall inset collapsed the profile to empty geometry.".into());
        }

        let extrude_height = depth + 1.0;
        let z_start = if from_top { max_z - depth } else { min_z - 1.0 };

        let mut cutters = Vec::with_capacity(inset.profiles.len());
        for profile in &inset.profiles {
            let mut single = inset.clone();
            single.profiles = vec![profile.clone()];
            let brep = ctx
                .execute_warned(ExactNodeTask::ExtrudeSketch {
                    output: Arc::new(single),
                    amount: extrude_height,
                })?
                .output
                .into_brep()
                .ok_or_else(|| "Pocket: sketch extrude returned no shape".to_owned())?;
            let cutter_min_z = brep.bounds().map(|(lo, _)| lo[2]).unwrap_or(0.0);
            let positioned = translate_brep_z(brep, z_start - cutter_min_z)?;
            cutters.push(SolidBody::new(positioned));
        }

        let mut result_bodies = Vec::with_capacity(solids.len());
        for (index, body) in solids.into_iter().enumerate() {
            let mut current = body;
            for cutter in &cutters {
                let done = nodecraft_solidcore::with_cx(|cx| {
                    scx_boolean::boolean(
                        current.brep().inner(),
                        cutter.brep().inner(),
                        BooleanOp::Subtract,
                        cx,
                    )
                })
                .map_err(|error| format!("Pocket boolean subtract failed: {error}"))?;
                if done.body.faces().len() == 0 {
                    return Err("Pocket removed the entire solid body".into());
                }
                let carried =
                    current.brep().carry_changes(done.body, &done.changes, &[cutter.brep()]);
                current = SolidBody::new(carried);
            }

            let source_inst = shape_part.bodies.get(index);
            let face_count = current.brep().faces().count();
            let face_origins = source_inst
                .map(|b| crate::inherited_face_origins(&b.face_origins, face_count, node.id))
                .unwrap_or_default();
            result_bodies.push(crate::BodyInstance {
                body: current,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|b| b.name.clone()),
                color: source_inst.and_then(|b| b.color),
                material: source_inst.and_then(|b| b.material),
                provenance: source_inst.map(|b| b.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }

        Ok(Part {
            bodies: result_bodies,
            sketches: shape_part.sketches.clone(),
            datums: shape_part.datums.clone(),
        })
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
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

fn bodies_z_bounds(bodies: &[SolidBody]) -> Option<(f64, f64)> {
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for body in bodies {
        if let Some((lo, hi)) = body.brep().bounds() {
            min_z = min_z.min(lo[2]);
            max_z = max_z.max(hi[2]);
        }
    }
    (min_z.is_finite() && max_z.is_finite()).then_some((min_z, max_z))
}

fn translate_brep_z(brep: Brep, dz: f64) -> Result<Brep, String> {
    if dz.abs() <= 1.0e-12 {
        return Ok(brep);
    }
    let doc = nodecraft_kernel_profile::document();
    let affine = Affine::from_axes(Vec3::X, Vec3::Y, Vec3::Z, Point3::new(0.0, 0.0, dz));
    let mut draft = brep.inner().edit();
    draft.transform(&affine, &doc).map_err(|error| error.to_string())?;
    let (shifted, _) = draft.finish(&doc).map_err(|error| error.to_string())?;
    Ok(brep.with_inner(shifted))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::sync::Arc;

    use super::*;
    use crate::SketchOutput;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };
    use crate::sketch::{Sketch, Vec2};

    struct TestPocketEval {
        shape: Option<Arc<Part>>,
        profile: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestPocketEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in PocketNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "profile" if self.profile.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(&mut self, port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            if port == "profile" { Ok(self.profile.clone()) } else { Ok(None) }
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}

        fn cached_brep(&mut self, _node: NodeView<'_>) -> Result<Arc<Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "pocket-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn square_sketch(half: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let a = s.add_point(Vec2::new(-half, -half), None).expect("a");
        let b = s.add_point(Vec2::new(half, -half), None).expect("b");
        let c = s.add_point(Vec2::new(half, half), None).expect("c");
        let d = s.add_point(Vec2::new(-half, half), None).expect("d");
        s.add_line_pts(a, b, None).expect("ab");
        s.add_line_pts(b, c, None).expect("bc");
        s.add_line_pts(c, d, None).expect("cd");
        s.add_line_pts(d, a, None).expect("da");
        SketchOutput::new(s)
    }

    fn part_volume(part: &Part) -> f64 {
        part.realized_bodies()
            .expect("realized bodies")
            .iter()
            .map(|b| nodecraft_layers::kernel_volume(b.brep()).expect("volume"))
            .sum()
    }

    #[test]
    fn pocket_cuts_40x40x12_block_and_reduces_volume_accurately() {
        let block = Part::from_brep(crate::scx_test_box([-20.0, -20.0, 0.0], [40.0, 40.0, 12.0]));
        let initial_vol = part_volume(&block);
        assert!((initial_vol - 19_200.0).abs() < 1.0, "initial volume = {initial_vol}");

        let profile = Arc::new(square_sketch(20.0));
        let depth = 6.0;
        let wall = 2.0;
        let corner_radius = 2.0;

        // Cut from top (+Z).
        let mut ctx_top = TestPocketEval {
            shape: Some(Arc::new(block.clone())),
            profile: Some(profile.clone()),
            warnings: Vec::new(),
        };
        let values_top = serde_json::json!({
            "depth": depth,
            "wall": wall,
            "cornerRadius": corner_radius,
            "fromTop": true
        });
        let view_top = NodeView::new("pocket-top", "pocket", &values_top, false);
        let pocketed_top = PocketNode.evaluate(view_top, &mut ctx_top).expect("top pocket");
        assert_eq!(pocketed_top.bodies.len(), 1);

        // Inset 36x36 square with r=2 corner fillets: area = 36^2 - (4 - pi) * 2^2.
        let pocket_area = 36.0 * 36.0 - (4.0 - PI) * corner_radius * corner_radius;
        let expected_vol = initial_vol - pocket_area * depth;
        let actual_top = part_volume(&pocketed_top);
        assert!(
            (actual_top - expected_vol).abs() < 10.0,
            "top pocket volume = {actual_top}, expected ~{expected_vol}"
        );

        // Cut from bottom (-Z).
        let mut ctx_bot = TestPocketEval {
            shape: Some(Arc::new(block)),
            profile: Some(profile),
            warnings: Vec::new(),
        };
        let values_bot = serde_json::json!({
            "depth": depth,
            "wall": wall,
            "cornerRadius": corner_radius,
            "fromTop": false
        });
        let view_bot = NodeView::new("pocket-bot", "pocket", &values_bot, false);
        let pocketed_bot = PocketNode.evaluate(view_bot, &mut ctx_bot).expect("bottom pocket");
        let actual_bot = part_volume(&pocketed_bot);
        assert!(
            (actual_bot - expected_vol).abs() < 10.0,
            "bottom pocket volume = {actual_bot}, expected ~{expected_vol}"
        );
    }
}
