//! Boss: cylindrical screw/pin standoff with optional central bore and radial
//! stiffening gusset ribs.
//!
//! Builds an outer cylinder (`diameter / 2` × `height`), unions `gussets`
//! (0..=8) evenly-spaced triangular stiffening ribs around the base when
//! `gussets >= 1`, subtracts the central bore (`innerDiameter / 2`) when
//! `innerDiameter > 0.1`, places the standoff on `frame` (or at `(x, y, z)`),
//! and unions (or combines when disjoint) with `shape` if connected.

use std::f64::consts::TAU;

use nodecraft_exact::DatumPlane;
use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_planar::{Region, Segment};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// Registered for the `boss` contract id.
pub(crate) struct BossNode;

impl BuiltinNode for BossNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["boss"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let shape_part = ctx.input_part(&["shape"])?;
        let datum_frame = ctx.input_part(&["frame"])?.as_deref().and_then(Part::datum_plane);

        let diameter = contract_number("boss", node.values, "diameter");
        let inner_diameter = contract_number("boss", node.values, "innerDiameter").max(0.0);
        let height = contract_number("boss", node.values, "height");
        let x = contract_number("boss", node.values, "x");
        let y = contract_number("boss", node.values, "y");
        let z = contract_number("boss", node.values, "z");
        let gussets =
            (contract_number("boss", node.values, "gussets").round() as i64).clamp(0, 8) as usize;

        if !diameter.is_finite() || diameter <= 1.0e-3 {
            return Err("Boss: diameter must be positive.".into());
        }
        if !height.is_finite() || height <= 1.0e-3 {
            return Err("Boss: height must be positive.".into());
        }
        if inner_diameter > 0.1 && inner_diameter >= diameter - 1.0e-3 {
            return Err("Boss: innerDiameter must be smaller than diameter.".into());
        }

        let local_boss = build_boss_solid(diameter, inner_diameter, height, gussets)?;
        let placed_brep = place_brep(local_boss.brep().clone(), datum_frame, [x, y, z])?;
        let placed_boss = SolidBody::new(placed_brep);

        if let Some(shape) = shape_part {
            let base_bodies = shape.realized_bodies()?;
            let combined = if base_bodies.is_empty() {
                vec![placed_boss]
            } else {
                union_or_combine(base_bodies, vec![placed_boss])
            };
            let mut result = Part::from_bodies(combined);
            result.sketches = shape.sketches.clone();
            result.datums = shape.datums.clone();
            Ok(result)
        } else {
            Ok(Part::from_bodies(vec![placed_boss]))
        }
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape")
            .map(<[String]>::to_vec)
            .or_else(|| Some(vec![node.id.to_owned()]))
    }
}

fn build_boss_solid(
    diameter: f64,
    inner_diameter: f64,
    height: f64,
    gussets: usize,
) -> Result<SolidBody, String> {
    let outer_r = diameter * 0.5;
    let outer_made = nodecraft_solidcore::with_cx(|cx| {
        scx_make::cylinder(&Frame::WORLD, Length::from_mm(outer_r), Length::from_mm(height), cx)
    })
    .map_err(|error| format!("Boss outer cylinder failed: {error}"))?;
    let mut boss = SolidBody::new(Brep::new(outer_made.body));

    // Add evenly-spaced triangular stiffening gusset ribs around the base.
    if gussets >= 1 {
        let gusset_reach = (outer_r * 0.7).clamp(1.5, (height * 0.8).max(1.5));
        let gusset_h = (height * 0.65).clamp(0.5_f64.min(height), height);
        let gusset_t = (outer_r * 0.35).clamp(0.8, outer_r * 0.8);
        let r_in = (outer_r * 0.5).min(outer_r - 0.1).max(0.05);
        let r_out = outer_r + gusset_reach;
        let resolution = nodecraft_solidcore::default_document().resolution();

        let corners = [
            Point2::new(r_in, 0.0),
            Point2::new(r_out, 0.0),
            Point2::new(outer_r, gusset_h),
            Point2::new(r_in, gusset_h),
        ];
        let segs: Vec<Segment> =
            (0..4).map(|k| Segment::line(corners[k], corners[(k + 1) % 4])).collect();
        let region = Region::new_collapsing(segs, Vec::new(), resolution)
            .map_err(|error| format!("Boss gusset region failed: {error}"))?;
        let span =
            scx_make::Span::new(Length::from_mm(-gusset_t * 0.5), Length::from_mm(gusset_t * 0.5));

        for i in 0..gussets {
            let theta = TAU * (i as f64) / (gussets as f64);
            let (sin_t, cos_t) = theta.sin_cos();
            let axis_x = Vec3::new(cos_t, sin_t, 0.0);
            let axis_z = Vec3::new(sin_t, -cos_t, 0.0);
            let gusset_frame = Frame::new(Point3::new(0.0, 0.0, 0.0), axis_z, axis_x)
                .ok_or_else(|| "Boss: degenerate gusset frame".to_owned())?;
            let made = nodecraft_solidcore::with_cx(|cx| {
                scx_make::extrude(&region, &gusset_frame, span, cx)
            })
            .map_err(|error| format!("Boss gusset extrude failed: {error}"))?;
            let gusset_body = SolidBody::new(Brep::new(made.body));

            let done = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::boolean(
                    boss.brep().inner(),
                    gusset_body.brep().inner(),
                    BooleanOp::Union,
                    cx,
                )
            })
            .map_err(|error| format!("Boss gusset union failed: {error}"))?;
            if done.body.faces().len() > 0 {
                let carried =
                    boss.brep().carry_changes(done.body, &done.changes, &[gusset_body.brep()]);
                boss = SolidBody::new(carried);
            }
        }
    }

    // Subtract central bore after unioning gussets so the bore stays clean.
    if inner_diameter > 0.1 {
        let inner_r = inner_diameter * 0.5;
        let bore_frame = Frame::new(Point3::new(0.0, 0.0, -1.0), Vec3::Z, Vec3::X)
            .ok_or_else(|| "Boss: degenerate bore frame".to_owned())?;
        let bore_made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(
                &bore_frame,
                Length::from_mm(inner_r),
                Length::from_mm(height + 2.0),
                cx,
            )
        })
        .map_err(|error| format!("Boss bore cylinder failed: {error}"))?;
        let bore_body = SolidBody::new(Brep::new(bore_made.body));

        let done = nodecraft_solidcore::with_cx(|cx| {
            scx_boolean::boolean(
                boss.brep().inner(),
                bore_body.brep().inner(),
                BooleanOp::Subtract,
                cx,
            )
        })
        .map_err(|error| format!("Boss bore subtract failed: {error}"))?;
        if done.body.faces().len() == 0 {
            return Err("Boss bore removed the entire standoff".into());
        }
        let carried = boss.brep().carry_changes(done.body, &done.changes, &[bore_body.brep()]);
        boss = SolidBody::new(carried);
    }

    Ok(boss)
}

fn place_brep(brep: Brep, frame: Option<DatumPlane>, offset: [f64; 3]) -> Result<Brep, String> {
    let [x, y, z] = offset;
    let affine = if let Some(plane) = frame {
        let origin = Point3::new(
            plane.origin[0] + plane.x[0] * x + plane.y[0] * y + plane.normal[0] * z,
            plane.origin[1] + plane.x[1] * x + plane.y[1] * y + plane.normal[1] * z,
            plane.origin[2] + plane.x[2] * x + plane.y[2] * y + plane.normal[2] * z,
        );
        Affine::from_axes(
            Vec3::new(plane.x[0], plane.x[1], plane.x[2]),
            Vec3::new(plane.y[0], plane.y[1], plane.y[2]),
            Vec3::new(plane.normal[0], plane.normal[1], plane.normal[2]),
            origin,
        )
    } else {
        if x.abs() <= 1.0e-12 && y.abs() <= 1.0e-12 && z.abs() <= 1.0e-12 {
            return Ok(brep);
        }
        Affine::from_axes(Vec3::X, Vec3::Y, Vec3::Z, Point3::new(x, y, z))
    };

    let doc = nodecraft_kernel_profile::document();
    let mut draft = brep.inner().edit();
    draft.transform(&affine, &doc).map_err(|error| error.to_string())?;
    let (placed, _) = draft.finish(&doc).map_err(|error| error.to_string())?;
    Ok(brep.with_inner(placed))
}

fn aabb_touches(a: &SolidBody, b: &SolidBody, tol: f64) -> bool {
    let (Some((alo, ahi)), Some((blo, bhi))) = (a.brep().bounds(), b.brep().bounds()) else {
        return true;
    };
    alo[0] - tol <= bhi[0]
        && blo[0] - tol <= ahi[0]
        && alo[1] - tol <= bhi[1]
        && blo[1] - tol <= ahi[1]
        && alo[2] - tol <= bhi[2]
        && blo[2] - tol <= ahi[2]
}

fn union_or_combine(mut targets: Vec<SolidBody>, additions: Vec<SolidBody>) -> Vec<SolidBody> {
    for add in additions {
        let mut merged = false;
        for target in &mut targets {
            if !aabb_touches(target, &add, 1.0e-3) {
                continue;
            }
            let result = nodecraft_solidcore::with_cx(|cx| {
                scx_boolean::boolean(
                    target.brep().inner(),
                    add.brep().inner(),
                    BooleanOp::Union,
                    cx,
                )
            });
            if let Ok(done) = result
                && done.body.faces().len() > 0
            {
                let carried = target.brep().carry_changes(done.body, &done.changes, &[add.brep()]);
                *target = SolidBody::new(carried);
                merged = true;
                break;
            }
        }
        if !merged {
            targets.push(add);
        }
    }
    targets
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

    struct TestBossEval {
        shape: Option<Arc<Part>>,
        frame: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestBossEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") {
                Ok(self.shape.clone())
            } else if ports.contains(&"frame") {
                Ok(self.frame.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in BossNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "frame" if self.frame.is_some() => InputState::Active,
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
            crate::node_task::execute_exact(task, "boss-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn part_volume(part: &Part) -> f64 {
        part.realized_bodies()
            .expect("realized bodies")
            .iter()
            .map(|b| nodecraft_layers::kernel_volume(b.brep()).expect("volume"))
            .sum()
    }

    #[test]
    fn boss_10mm_with_4_gussets_builds_cleanly_and_reduces_volume_when_bored() {
        // Unbored Ø10 x 10 mm boss with 4 gussets.
        let unbored_vals = serde_json::json!({
            "diameter": 10.0,
            "innerDiameter": 0.0,
            "height": 10.0,
            "gussets": 4
        });
        let mut ctx_solid = TestBossEval { shape: None, frame: None, warnings: Vec::new() };
        let solid_boss = BossNode
            .evaluate(NodeView::new("boss-solid", "boss", &unbored_vals, false), &mut ctx_solid)
            .expect("unbored boss with 4 gussets");
        assert_eq!(solid_boss.bodies.len(), 1);

        let plain_cyl_vol = PI * 5.0 * 5.0 * 10.0;
        let solid_vol = part_volume(&solid_boss);
        assert!(
            solid_vol > plain_cyl_vol + 10.0,
            "4 gussets should add material beyond plain cylinder ({solid_vol} vs {plain_cyl_vol})"
        );

        // Bored Ø10 / Ø4.2 x 10 mm boss with 4 gussets.
        let bored_vals = serde_json::json!({
            "diameter": 10.0,
            "innerDiameter": 4.2,
            "height": 10.0,
            "gussets": 4
        });
        let mut ctx_bored = TestBossEval { shape: None, frame: None, warnings: Vec::new() };
        let bored_boss = BossNode
            .evaluate(NodeView::new("boss-bored", "boss", &bored_vals, false), &mut ctx_bored)
            .expect("bored boss with 4 gussets");
        assert_eq!(bored_boss.bodies.len(), 1);

        let bored_vol = part_volume(&bored_boss);
        let expected_bore_vol = PI * 2.1 * 2.1 * 10.0;
        let delta = solid_vol - bored_vol;
        assert!(
            bored_vol < solid_vol && (delta - expected_bore_vol).abs() < 2.0,
            "bore removed {delta} mm^3, expected ~{expected_bore_vol} mm^3 (solid={solid_vol}, bored={bored_vol})"
        );
    }
}
