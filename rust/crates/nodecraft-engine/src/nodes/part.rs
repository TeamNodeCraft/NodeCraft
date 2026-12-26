//! Part: tag geometry with part metadata (part number, name, material, process,
//! quantity) and apply a default material PBR look when no upstream Look exists.

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::ExactNodeTask;
use crate::{Part, RequestIndex, contract_number, contract_text};

/// Engineering material density in g/cm^3 for the contract's material presets.
pub(crate) fn material_density_g_cm3(material_id: &str) -> f64 {
    match material_id {
        "ss304" => 7.93,
        "ss316" => 8.00,
        "al6061" => 2.70,
        "al7075" => 2.81,
        "ti6al4v" => 4.43,
        "delrin" => 1.41,
        "cfrp" => 1.60,
        _ => 7.93,
    }
}

/// Default `(hex_color, look_material_preset)` for visual PBR differentiation
/// by engineering material id.
pub(crate) fn material_default_look(material_id: &str) -> (&'static str, &'static str) {
    match material_id {
        "ss304" => ("#b8bec4", "brushed_metal"),
        "ss316" => ("#c6ccd2", "chrome"),
        "al6061" => ("#d2d7dd", "anodized"),
        "al7075" => ("#bcc6d2", "anodized"),
        "ti6al4v" => ("#98958f", "brushed_metal"),
        "delrin" => ("#f0efe9", "plastic"),
        "cfrp" => ("#2c2e32", "matte"),
        _ => ("#b8bec4", "brushed_metal"),
    }
}

/// Registered for the `part` contract id.
pub(crate) struct PartNode;

impl BuiltinNode for PartNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["part"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("Part has no shape input".into());
        };

        let part_number = contract_text("part", node.values, "partNumber");
        let name = contract_text("part", node.values, "partName");
        let material =
            nodecraft_node_contract::resolve_choice_value("part", node.values, "material")?;
        let _process =
            nodecraft_node_contract::resolve_choice_value("part", node.values, "process")?;
        let _quantity = contract_number("part", node.values, "quantity");

        let tag_name = format!("{part_number} {name}");
        let (default_hex, default_preset) = material_default_look(material);
        let default_pbr = nodecraft_node_contract::look_material_preset(default_preset)
            .map(|[r, m]| [r.clamp(0.045, 1.0) as f32, m.clamp(0.0, 1.0) as f32]);
        let default_color =
            crate::look::parse_look_color(&serde_json::json!({ "color": default_hex }))?;

        // Only bodies without an upstream Look material or colour receive the
        // default material face colour via `LookMany`; explicit upstream Look
        // overrides stay untouched.
        let color_targets: Vec<usize> = source
            .bodies
            .iter()
            .enumerate()
            .filter(|(_, body)| body.material.is_none() && body.color.is_none())
            .map(|(index, _)| index)
            .collect();

        let mut colored_bodies = if color_targets.is_empty() {
            Vec::new()
        } else {
            let breps: Vec<std::sync::Arc<_>> =
                color_targets.iter().map(|&idx| source.bodies[idx].body.shared()).collect();
            let looked = ctx
                .execute_warned(ExactNodeTask::LookMany { breps, colour: default_color })?
                .output
                .into_shapes()
                .ok_or_else(|| "Part look task returned no shapes".to_owned())?;
            if looked.len() != color_targets.len() {
                return Err("Part look task returned the wrong body count".to_owned());
            }
            looked
        }
        .into_iter();

        let bodies: Vec<_> = source
            .bodies
            .iter()
            .map(|body| {
                if body.material.is_some() {
                    let mut out = body.clone();
                    out.name = Some(tag_name.clone());
                    out
                } else if body.color.is_some() {
                    let mut out = body.clone();
                    out.name = Some(tag_name.clone());
                    out.material = default_pbr;
                    out
                } else {
                    let colored =
                        colored_bodies.next().expect("colored body count matches target indices");
                    crate::BodyInstance {
                        body: colored,
                        placement: body.placement.clone(),
                        realized: Default::default(),
                        source: body.source,
                        source_body: body.source_body,
                        name: Some(tag_name.clone()),
                        color: Some(default_color),
                        material: default_pbr,
                        provenance: body.provenance.clone(),
                        face_origins: body.face_origins.clone(),
                    }
                }
            })
            .collect();

        // Preserve any upstream physics metadata (from `rigidbody`/`joint`) and
        // populate default `BodyPhysics` entries for bodies without an explicit
        // override. Do NOT set `assembly.world` here so viewing a `part` alone
        // does not activate physics mode.
        let physics = if bodies.is_empty() {
            source.physics.clone()
        } else {
            let mut assembly = source.physics.clone().unwrap_or_default();
            if assembly.bodies.len() < bodies.len() {
                assembly.bodies.resize(bodies.len(), None);
            }
            let multi = bodies.len() > 1;
            let density_kg_m3 = (material_density_g_cm3(material) * 1000.0).max(1.0);
            for (idx, slot) in assembly.bodies.iter_mut().enumerate().take(bodies.len()) {
                if slot.is_none() {
                    let id = if multi { format!("{}#{idx}", node.id) } else { node.id.to_owned() };
                    *slot = Some(nodecraft_exact::BodyPhysics {
                        id,
                        motion: nodecraft_exact::BodyMotionKind::Dynamic,
                        density_kg_m3,
                        friction: 0.5,
                        restitution: 0.1,
                        collider: "convexHull".to_owned(),
                        feature_node: Some(node.id.to_owned()),
                    });
                }
            }
            Some(assembly)
        };

        Ok(Part {
            bodies,
            sketches: source.sketches.clone(),
            datums: source.datums.clone(),
            physics,
            optics: source.optics.clone(),
        })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::TaskResult;
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestPartEval {
        input: Option<Arc<Part>>,
    }

    impl PartEval for TestPartEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(self.input.clone())
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in PartNode tests")
        }

        fn input_state(&mut self, _port: &str) -> InputState {
            if self.input.is_some() { InputState::Active } else { InputState::Unconnected }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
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
            crate::node_task::execute_exact(task, "part-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn material_density_table_matches_engineering_values() {
        for (material, expected) in [
            ("ss304", 7.93),
            ("ss316", 8.00),
            ("al6061", 2.70),
            ("al7075", 2.81),
            ("ti6al4v", 4.43),
            ("delrin", 1.41),
            ("cfrp", 1.60),
            ("custom", 7.93),
            ("unknown_material", 7.93),
        ] {
            assert!(
                (material_density_g_cm3(material) - expected).abs() < 1.0e-12,
                "density mismatch for {material}"
            );
        }
    }

    #[test]
    fn material_default_look_returns_valid_hex_and_preset() {
        for material in ["ss304", "ss316", "al6061", "al7075", "ti6al4v", "delrin", "cfrp", "other"]
        {
            let (hex, preset) = material_default_look(material);
            assert!(
                crate::look::parse_look_color(&serde_json::json!({ "color": hex })).is_ok(),
                "invalid hex {hex} for {material}"
            );
            assert!(
                nodecraft_node_contract::look_material_preset(preset).is_some(),
                "invalid preset {preset} for {material}"
            );
        }
    }

    #[test]
    fn part_node_tags_body_names_and_applies_default_material_look() {
        let source = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx = TestPartEval { input: Some(Arc::new(source)) };
        let values = serde_json::json!({
            "partNumber": "BRK-102",
            "partName": "Left Bracket",
            "material": "al6061",
            "process": "cnc",
            "quantity": 2
        });
        let view = NodeView::new("part-1", "part", &values, false);
        let result = PartNode.evaluate(view, &mut ctx).expect("part evaluate");

        assert_eq!(result.bodies.len(), 1);
        assert_eq!(result.bodies[0].name.as_deref(), Some("BRK-102 Left Bracket"));
        assert_eq!(result.bodies[0].material, Some([0.28, 0.82]));
        assert!(result.bodies[0].color.is_some());
    }

    #[test]
    fn part_node_preserves_upstream_look_override() {
        let mut source = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let upstream_color = [1.0, 0.0, 0.0];
        let upstream_material = [0.07_f32, 0.98_f32];
        source.bodies[0].color = Some(upstream_color);
        source.bodies[0].material = Some(upstream_material);

        let mut ctx = TestPartEval { input: Some(Arc::new(source)) };
        let values = serde_json::json!({
            "partNumber": "SHF-004",
            "partName": "Drive Shaft",
            "material": "delrin"
        });
        let view = NodeView::new("part-2", "part", &values, false);
        let result = PartNode.evaluate(view, &mut ctx).expect("part evaluate");

        assert_eq!(result.bodies.len(), 1);
        assert_eq!(result.bodies[0].name.as_deref(), Some("SHF-004 Drive Shaft"));
        assert_eq!(result.bodies[0].color, Some(upstream_color));
        assert_eq!(result.bodies[0].material, Some(upstream_material));
    }
}
