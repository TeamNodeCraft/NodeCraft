//! COTS Hardware: parametric ISO/DIN fasteners (SHCS bolts, hex nuts, flat
//! washers, dowel pins) and deep-groove ball bearings, plus mating clearance /
//! counterbore / bearing-seat cutters, optionally aligned to a wired `frame`.

use nodecraft_solidcore::{Brep, with_cx};
use scx_boolean::BooleanOp;
use scx_make::Span;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};

use super::frame::{align_frames_affine, apply_rigid_affine, world_xy_plane};
use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_number};

/// Standard diametral clearance (mm) added to bolt / nut / washer cutter
/// envelopes.
const BOLT_CLEARANCE_MM: f64 = 0.3;

/// Standard diametral clearance (mm) added to dowel pin cutter envelopes.
const PIN_CLEARANCE_MM: f64 = 0.1;

/// ISO/DIN metric fastener dimensions in millimeters.
#[derive(Clone, Copy, Debug)]
struct MetricSpec {
    /// Nominal shank / thread diameter (mm).
    d: f64,
    /// ISO 4762 SHCS head diameter (mm).
    head_d: f64,
    /// ISO 4762 SHCS head height (mm).
    head_h: f64,
    /// ISO 4762 hex socket across-flats (mm).
    hex_s: f64,
    /// ISO 4762 hex socket depth (mm).
    hex_t: f64,
    /// ISO 4032 hex nut across-flats (mm).
    nut_af: f64,
    /// ISO 4032 hex nut height (mm).
    nut_h: f64,
    /// ISO 7089 flat washer outer diameter (mm).
    washer_od: f64,
    /// ISO 7089 flat washer inner diameter (mm).
    washer_id: f64,
    /// ISO 7089 flat washer thickness (mm).
    washer_t: f64,
}

/// Deep-groove ball bearing dimensions in millimeters.
#[derive(Clone, Copy, Debug)]
struct BearingSpec {
    /// Bore inner diameter (mm).
    id: f64,
    /// Outer race diameter (mm).
    od: f64,
    /// Axial width (mm).
    width: f64,
}

fn metric_spec(size: &str) -> (&'static str, MetricSpec) {
    match size {
        "M2" => (
            "M2",
            MetricSpec {
                d: 2.0,
                head_d: 3.8,
                head_h: 2.0,
                hex_s: 1.5,
                hex_t: 1.0,
                nut_af: 4.0,
                nut_h: 1.6,
                washer_od: 5.0,
                washer_id: 2.2,
                washer_t: 0.3,
            },
        ),
        "M2.5" => (
            "M2.5",
            MetricSpec {
                d: 2.5,
                head_d: 4.5,
                head_h: 2.5,
                hex_s: 2.0,
                hex_t: 1.1,
                nut_af: 5.0,
                nut_h: 2.0,
                washer_od: 6.0,
                washer_id: 2.7,
                washer_t: 0.5,
            },
        ),
        "M3" => (
            "M3",
            MetricSpec {
                d: 3.0,
                head_d: 5.5,
                head_h: 3.0,
                hex_s: 2.5,
                hex_t: 1.3,
                nut_af: 5.5,
                nut_h: 2.4,
                washer_od: 7.0,
                washer_id: 3.2,
                washer_t: 0.5,
            },
        ),
        "M5" => (
            "M5",
            MetricSpec {
                d: 5.0,
                head_d: 8.5,
                head_h: 5.0,
                hex_s: 4.0,
                hex_t: 2.5,
                nut_af: 8.0,
                nut_h: 4.7,
                washer_od: 10.0,
                washer_id: 5.3,
                washer_t: 1.0,
            },
        ),
        "M6" => (
            "M6",
            MetricSpec {
                d: 6.0,
                head_d: 10.0,
                head_h: 6.0,
                hex_s: 5.0,
                hex_t: 3.0,
                nut_af: 10.0,
                nut_h: 5.2,
                washer_od: 12.0,
                washer_id: 6.4,
                washer_t: 1.6,
            },
        ),
        "M8" => (
            "M8",
            MetricSpec {
                d: 8.0,
                head_d: 13.0,
                head_h: 8.0,
                hex_s: 6.0,
                hex_t: 4.0,
                nut_af: 13.0,
                nut_h: 6.8,
                washer_od: 16.0,
                washer_id: 8.4,
                washer_t: 1.6,
            },
        ),
        "M10" => (
            "M10",
            MetricSpec {
                d: 10.0,
                head_d: 16.0,
                head_h: 10.0,
                hex_s: 8.0,
                hex_t: 5.0,
                nut_af: 16.0,
                nut_h: 8.4,
                washer_od: 20.0,
                washer_id: 10.5,
                washer_t: 2.0,
            },
        ),
        "M12" => (
            "M12",
            MetricSpec {
                d: 12.0,
                head_d: 18.0,
                head_h: 12.0,
                hex_s: 10.0,
                hex_t: 6.0,
                nut_af: 18.0,
                nut_h: 10.8,
                washer_od: 24.0,
                washer_id: 13.0,
                washer_t: 2.5,
            },
        ),
        // Default to M4 (including when a bearing code is selected with a fastener kind).
        _ => (
            "M4",
            MetricSpec {
                d: 4.0,
                head_d: 7.0,
                head_h: 4.0,
                hex_s: 3.0,
                hex_t: 2.0,
                nut_af: 7.0,
                nut_h: 3.2,
                washer_od: 9.0,
                washer_id: 4.3,
                washer_t: 0.8,
            },
        ),
    }
}

fn bearing_spec(size: &str) -> (&'static str, BearingSpec) {
    match size {
        "6804" => ("6804", BearingSpec { id: 20.0, od: 32.0, width: 7.0 }),
        "6002" => ("6002", BearingSpec { id: 15.0, od: 32.0, width: 9.0 }),
        // Default to 608 (including when a metric size is selected with kind = bearing).
        _ => ("608", BearingSpec { id: 8.0, od: 22.0, width: 7.0 }),
    }
}

fn z_frame(z0: f64) -> Result<Frame, String> {
    Frame::new(Point3::new(0.0, 0.0, z0), Vec3::Z, Vec3::X)
        .ok_or_else(|| "Hardware: invalid local frame".to_owned())
}

fn make_cylinder(z0: f64, radius: f64, height: f64) -> Result<Brep, String> {
    let frame = z_frame(z0)?;
    let made = with_cx(|cx| {
        scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
    })
    .map_err(|error| format!("Hardware cylinder: {error}"))?;
    Ok(Brep::new(made.body))
}

fn make_hex_prism(z0: f64, across_flats: f64, height: f64) -> Result<Brep, String> {
    let circumradius = across_flats / 3.0_f64.sqrt();
    let vertices: Vec<[f64; 2]> = (0..6)
        .map(|i| {
            let angle = std::f64::consts::FRAC_PI_3 * (i as f64);
            [circumradius * angle.cos(), circumradius * angle.sin()]
        })
        .collect();
    let segments: Vec<Segment> = (0..6)
        .map(|i| {
            let a = vertices[i];
            let b = vertices[(i + 1) % 6];
            Segment::line(Point2::new(a[0], a[1]), Point2::new(b[0], b[1]))
        })
        .collect();
    let doc = nodecraft_kernel_profile::document();
    let region = Region::new_collapsing(segments, Vec::new(), doc.resolution())
        .map_err(|error| format!("Hardware hex region: {error}"))?;
    let frame = z_frame(z0)?;
    let span = Span::new(Length::from_mm(0.0), Length::from_mm(height));
    let made = with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
        .map_err(|error| format!("Hardware hex extrude: {error}"))?;
    Ok(Brep::new(made.body))
}

fn boolean_op(a: &Brep, b: &Brep, op: BooleanOp) -> Result<Brep, String> {
    let done = with_cx(|cx| scx_boolean::boolean(a.inner(), b.inner(), op, cx))
        .map_err(|error| format!("Hardware boolean: {error}"))?;
    Ok(Brep::new(done.body))
}

fn format_length(length: f64) -> String {
    if (length - length.round()).abs() < 1.0e-6 {
        format!("{}", length.round() as i64)
    } else {
        format!("{length:.1}")
    }
}

/// Build the local-frame B-rep and display label for a COTS hardware item
/// seated at `z = 0`.
pub(crate) fn build_hardware_brep(
    kind: &str,
    size: &str,
    length: f64,
    as_cutter: bool,
) -> Result<(Brep, String), String> {
    let len = length.clamp(1.0, 200.0);

    match kind {
        "bolt" => {
            let (code, spec) = metric_spec(size);
            let overlap = (spec.head_h * 0.25).min(0.5);
            if as_cutter {
                let shank = make_cylinder(-len, 0.5 * (spec.d + BOLT_CLEARANCE_MM), len + overlap)?;
                let counterbore =
                    make_cylinder(0.0, 0.5 * (spec.head_d + BOLT_CLEARANCE_MM), spec.head_h)?;
                let combined = boolean_op(&shank, &counterbore, BooleanOp::Union)?;
                let label = format!("COTS {code}x{} SHCS Cutter", format_length(len));
                Ok((combined, label))
            } else {
                let shank = make_cylinder(-len, 0.5 * spec.d, len + overlap)?;
                let head = make_cylinder(0.0, 0.5 * spec.head_d, spec.head_h)?;
                let body = boolean_op(&shank, &head, BooleanOp::Union)?;
                let socket_z0 = spec.head_h - spec.hex_t;
                let socket = make_hex_prism(socket_z0, spec.hex_s, spec.hex_t + 0.5)?;
                let bolt = boolean_op(&body, &socket, BooleanOp::Subtract)?;
                let label = format!("COTS {code}x{} SHCS", format_length(len));
                Ok((bolt, label))
            }
        }
        "nut" => {
            let (code, spec) = metric_spec(size);
            if as_cutter {
                let pocket = make_hex_prism(0.0, spec.nut_af + BOLT_CLEARANCE_MM, spec.nut_h)?;
                Ok((pocket, format!("COTS {code} Hex Nut Cutter")))
            } else {
                let outer = make_hex_prism(0.0, spec.nut_af, spec.nut_h)?;
                let bore = make_cylinder(-0.5, 0.5 * spec.d, spec.nut_h + 1.0)?;
                let nut = boolean_op(&outer, &bore, BooleanOp::Subtract)?;
                Ok((nut, format!("COTS {code} Hex Nut")))
            }
        }
        "washer" => {
            let (code, spec) = metric_spec(size);
            if as_cutter {
                let seat =
                    make_cylinder(0.0, 0.5 * (spec.washer_od + BOLT_CLEARANCE_MM), spec.washer_t)?;
                Ok((seat, format!("COTS {code} Washer Cutter")))
            } else {
                let outer = make_cylinder(0.0, 0.5 * spec.washer_od, spec.washer_t)?;
                let bore = make_cylinder(-0.5, 0.5 * spec.washer_id, spec.washer_t + 1.0)?;
                let washer = boolean_op(&outer, &bore, BooleanOp::Subtract)?;
                Ok((washer, format!("COTS {code} Washer")))
            }
        }
        "pin" => {
            let (code, spec) = metric_spec(size);
            let diam = if as_cutter { spec.d + PIN_CLEARANCE_MM } else { spec.d };
            let pin = make_cylinder(0.0, 0.5 * diam, len)?;
            let suffix = if as_cutter { " Cutter" } else { "" };
            Ok((pin, format!("COTS {code}x{} Dowel Pin{suffix}", format_length(len))))
        }
        "bearing" => {
            let (code, spec) = bearing_spec(size);
            if as_cutter {
                let seat = make_cylinder(0.0, 0.5 * spec.od, spec.width)?;
                Ok((seat, format!("COTS Bearing {code} Seat Cutter")))
            } else {
                let outer = make_cylinder(0.0, 0.5 * spec.od, spec.width)?;
                let bore = make_cylinder(-0.5, 0.5 * spec.id, spec.width + 1.0)?;
                let bearing = boolean_op(&outer, &bore, BooleanOp::Subtract)?;
                Ok((bearing, format!("COTS Bearing {code}")))
            }
        }
        other => Err(format!("Hardware: unknown kind {other:?}")),
    }
}

/// Registered for the `hardware` contract id.
pub(crate) struct HardwareNode;

impl BuiltinNode for HardwareNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["hardware"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let kind = nodecraft_node_contract::resolve_choice_value("hardware", node.values, "kind")?;
        let size = nodecraft_node_contract::resolve_choice_value("hardware", node.values, "size")?;
        let length = contract_number("hardware", node.values, "length");
        let as_cutter = contract_bool("hardware", node.values, "asCutter");

        let (brep, label) = build_hardware_brep(kind, size, length, as_cutter)?;
        let mut part = Part::from_brep(brep);

        if let Some(target) = ctx.input_part(&["frame"])?.as_deref().and_then(Part::datum_plane) {
            let affine = align_frames_affine(world_xy_plane(), target, [0.0, 0.0, 0.0], false);
            part = apply_rigid_affine(&part, affine);
        }

        if let Some(body) = part.bodies.first_mut() {
            body.name = Some(label);
        }

        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn mesh_bodies(&self, _node: NodeView<'_>) -> usize {
        1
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_exact::{Datum, DatumPlane};

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestHardwareEval {
        frame: Option<Arc<Part>>,
    }

    impl PartEval for TestHardwareEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"frame") { Ok(self.frame.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in HardwareNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if port == "frame" && self.frame.is_some() {
                InputState::Active
            } else {
                InputState::Unconnected
            }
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
            crate::node_task::execute_exact(task, "hardware-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn eval_hardware(values: serde_json::Value, frame: Option<DatumPlane>) -> Part {
        let mut ctx = TestHardwareEval {
            frame: frame.map(|plane| Arc::new(Part::from_datum(Datum::Plane(plane)))),
        };
        let view = NodeView::new("hw-1", "hardware", &values, false);
        HardwareNode.evaluate(view, &mut ctx).expect("hardware evaluate")
    }

    fn realized_bounds(part: &Part) -> ([f64; 3], [f64; 3]) {
        let bodies = part.realized_bodies().expect("realized bodies");
        assert_eq!(bodies.len(), 1);
        bodies[0].brep().bounds().expect("body bounds")
    }

    #[test]
    fn m4_shcs_bolt_dimensions_and_label() {
        let part = eval_hardware(
            serde_json::json!({ "kind": "bolt", "size": "M4", "length": 12.0, "asCutter": false }),
            None,
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS M4x12 SHCS"));
        let (lo, hi) = realized_bounds(&part);
        // Head Ø7 mm => [-3.5, 3.5] in X/Y; shank -12..0, head 0..4 => Z in [-12, 4].
        assert!((hi[0] - lo[0] - 7.0).abs() < 1.0e-3, "head dx={}", hi[0] - lo[0]);
        assert!((hi[1] - lo[1] - 7.0).abs() < 1.0e-3, "head dy={}", hi[1] - lo[1]);
        assert!((lo[2] + 12.0).abs() < 1.0e-3, "shank min z={}", lo[2]);
        assert!((hi[2] - 4.0).abs() < 1.0e-3, "head max z={}", hi[2]);
    }

    #[test]
    fn m4_hex_nut_dimensions_and_label() {
        let part = eval_hardware(
            serde_json::json!({ "kind": "nut", "size": "M4", "asCutter": false }),
            None,
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS M4 Hex Nut"));
        let (lo, hi) = realized_bounds(&part);
        // Across-flats = 7.0 mm along Y, circumdiameter = 2 * 7 / sqrt(3) along X, height = 3.2 mm.
        assert!((hi[1] - lo[1] - 7.0).abs() < 1.0e-3, "nut AF={}", hi[1] - lo[1]);
        assert!((hi[2] - lo[2] - 3.2).abs() < 1.0e-3, "nut h={}", hi[2] - lo[2]);
    }

    #[test]
    fn m4_washer_dimensions_and_label() {
        let part = eval_hardware(
            serde_json::json!({ "kind": "washer", "size": "M4", "asCutter": false }),
            None,
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS M4 Washer"));
        let (lo, hi) = realized_bounds(&part);
        assert!((hi[0] - lo[0] - 9.0).abs() < 1.0e-3, "washer OD={}", hi[0] - lo[0]);
        assert!((hi[2] - lo[2] - 0.8).abs() < 1.0e-3, "washer t={}", hi[2] - lo[2]);
    }

    #[test]
    fn m4_dowel_pin_dimensions_and_label() {
        let part = eval_hardware(
            serde_json::json!({ "kind": "pin", "size": "M4", "length": 16.0, "asCutter": false }),
            None,
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS M4x16 Dowel Pin"));
        let (lo, hi) = realized_bounds(&part);
        assert!((hi[0] - lo[0] - 4.0).abs() < 1.0e-3, "pin d={}", hi[0] - lo[0]);
        assert!((hi[2] - lo[2] - 16.0).abs() < 1.0e-3, "pin len={}", hi[2] - lo[2]);
    }

    #[test]
    fn bearing_6804_dimensions_and_label() {
        let part = eval_hardware(
            serde_json::json!({ "kind": "bearing", "size": "6804", "asCutter": false }),
            None,
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS Bearing 6804"));
        let (lo, hi) = realized_bounds(&part);
        assert!((hi[0] - lo[0] - 32.0).abs() < 1.0e-3, "bearing OD={}", hi[0] - lo[0]);
        assert!((hi[1] - lo[1] - 32.0).abs() < 1.0e-3, "bearing OD y={}", hi[1] - lo[1]);
        assert!((hi[2] - lo[2] - 7.0).abs() < 1.0e-3, "bearing W={}", hi[2] - lo[2]);
    }

    #[test]
    fn cutter_mode_adds_bolt_clearance_and_uses_exact_bearing_od() {
        let bolt_cutter = eval_hardware(
            serde_json::json!({ "kind": "bolt", "size": "M4", "length": 12.0, "asCutter": true }),
            None,
        );
        let (lo, hi) = realized_bounds(&bolt_cutter);
        assert!(
            (hi[0] - lo[0] - 7.3).abs() < 1.0e-3,
            "bolt counterbore cutter should be 7.0 + 0.3 mm, got {}",
            hi[0] - lo[0]
        );

        let bearing_cutter = eval_hardware(
            serde_json::json!({ "kind": "bearing", "size": "6804", "asCutter": true }),
            None,
        );
        let (blo, bhi) = realized_bounds(&bearing_cutter);
        assert!(
            (bhi[0] - blo[0] - 32.0).abs() < 1.0e-3,
            "bearing seat cutter should have exact OD 32.0 mm, got {}",
            bhi[0] - blo[0]
        );
        let bearing_part = eval_hardware(
            serde_json::json!({ "kind": "bearing", "size": "6804", "asCutter": false }),
            None,
        );
        let cutter_vol =
            nodecraft_layers::kernel_volume(bearing_cutter.realized_bodies().unwrap()[0].brep())
                .expect("cutter volume");
        let bearing_vol =
            nodecraft_layers::kernel_volume(bearing_part.realized_bodies().unwrap()[0].brep())
                .expect("bearing volume");
        assert!(
            cutter_vol > bearing_vol,
            "solid bearing seat cutter ({cutter_vol}) must have larger volume than hollow bearing ({bearing_vol})"
        );
    }

    #[test]
    fn wired_frame_aligns_hardware_position_and_orientation() {
        let target = DatumPlane::from_normal_and_x(
            [10.0, 20.0, 30.0],
            [1.0, 0.0, 0.0],
            Some([0.0, 1.0, 0.0]),
        )
        .expect("valid target frame");
        let part = eval_hardware(
            serde_json::json!({ "kind": "pin", "size": "M4", "length": 10.0, "asCutter": false }),
            Some(target),
        );
        assert_eq!(part.bodies[0].name.as_deref(), Some("COTS M4x10 Dowel Pin"));
        let (lo, hi) = realized_bounds(&part);
        // Pin axis (+Z local) now runs along +X from x = 10 to x = 20, centered on y = 20, z = 30.
        assert!((lo[0] - 10.0).abs() < 1.0e-3, "aligned min x={}", lo[0]);
        assert!((hi[0] - 20.0).abs() < 1.0e-3, "aligned max x={}", hi[0]);
        assert!((lo[1] - 18.0).abs() < 1.0e-3, "aligned min y={}", lo[1]);
        assert!((hi[1] - 22.0).abs() < 1.0e-3, "aligned max y={}", hi[1]);
        assert!((lo[2] - 28.0).abs() < 1.0e-3, "aligned min z={}", lo[2]);
        assert!((hi[2] - 32.0).abs() < 1.0e-3, "aligned max z={}", hi[2]);
    }
}
