//! Gear: exact involute spur gear solid via `scx-teeth` + `scx-gears` + `scx-gears-scx`.
//!
//! Builds an external involute spur gear from ISO 53 basic rack parameters
//! (`teeth`, `module`, `pressureAngle`, `thickness`, `boreDiameter`, `profileShift`),
//! placed on the optional `frame` datum plane (or world XY).

use std::collections::BTreeMap;

use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_gears::{Fill, Gear, Teeth};
use scx_gears_scx::Scx;
use scx_teeth::InvoluteRack;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// Certified curve-fit tolerance for involute flanks and trochoid root fillets (mm).
const FLANK_FIT_WITHIN_MM: f64 = 0.01;

/// Registered for the `gear` contract id.
pub(crate) struct GearNode;

impl BuiltinNode for GearNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["gear"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let datum_frame = ctx.input_part(&["frame"])?.as_deref().and_then(Part::datum_plane);

        let teeth_f = contract_number("gear", node.values, "teeth");
        let module = contract_number("gear", node.values, "module");
        let pressure_angle_deg = contract_number("gear", node.values, "pressureAngle");
        let thickness = contract_number("gear", node.values, "thickness");
        let bore_diameter = contract_number("gear", node.values, "boreDiameter").max(0.0);
        let profile_shift = contract_number("gear", node.values, "profileShift");

        if !teeth_f.is_finite() || teeth_f.round() < 6.0 {
            return Err("Gear: teeth must be at least 6.".into());
        }
        let teeth = teeth_f.round() as u32;
        if !module.is_finite() || module <= 1.0e-3 {
            return Err("Gear: module must be positive.".into());
        }
        if !pressure_angle_deg.is_finite()
            || pressure_angle_deg <= 0.0
            || pressure_angle_deg >= 45.0
        {
            return Err("Gear: pressureAngle must be between 0° and 45°.".into());
        }
        if !thickness.is_finite() || thickness <= 1.0e-3 {
            return Err("Gear: thickness must be positive.".into());
        }
        if !profile_shift.is_finite() {
            return Err("Gear: profileShift must be finite.".into());
        }

        let frame = if let Some(plane) = datum_frame {
            Frame::new(
                Point3::new(plane.origin[0], plane.origin[1], plane.origin[2]),
                Vec3::new(plane.normal[0], plane.normal[1], plane.normal[2]),
                Vec3::new(plane.x[0], plane.x[1], plane.x[2]),
            )
            .ok_or_else(|| "Gear: degenerate input frame".to_owned())?
        } else {
            Frame::WORLD
        };

        let mut rack = InvoluteRack::spur(module, teeth);
        rack.pressure_angle = pressure_angle_deg.to_radians();
        rack.shift = profile_shift;

        let bore = if bore_diameter > 1.0e-3 { Some(bore_diameter * 0.5) } else { None };

        let brep = nodecraft_solidcore::with_cx(|cx| {
            let mut budget = cx.budget();
            let rack_cut = rack
                .cut(&mut budget, cx.stop)
                .map_err(|error| format!("Gear tooth profile invalid: {error}"))?;
            let spec = Gear {
                teeth: Teeth::External(&rack_cut),
                fill: Fill::Within { bore },
                frame,
                width: thickness,
                within: FLANK_FIT_WITHIN_MM,
            };
            let made = scx_gears::gear::<Scx>(&spec, cx)
                .map_err(|error| format!("Gear solid generation failed: {error}"))?;
            Ok::<_, String>(made.body.body.into_body())
        })?;

        Ok(Part::from_bodies(vec![SolidBody::new(Brep::new(brep))]))
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        8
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

    fn node_report(
        &self,
        node: NodeView<'_>,
        _part: &Part,
    ) -> Option<BTreeMap<String, serde_json::Value>> {
        let teeth = contract_number("gear", node.values, "teeth").round().max(1.0);
        let module = contract_number("gear", node.values, "module");
        let shift = contract_number("gear", node.values, "profileShift");
        let pitch_d = module * teeth;
        let outer_d = pitch_d + 2.0 * (1.0 + shift) * module;
        let root_d = pitch_d - 2.0 * (1.25 - shift) * module;
        let mut map = BTreeMap::new();
        map.insert("teeth".into(), serde_json::json!(teeth as u32));
        map.insert("pitchDiameter".into(), serde_json::json!((pitch_d * 1000.0).round() / 1000.0));
        map.insert("outerDiameter".into(), serde_json::json!((outer_d * 1000.0).round() / 1000.0));
        map.insert("rootDiameter".into(), serde_json::json!((root_d * 1000.0).round() / 1000.0));
        Some(map)
    }
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    #[test]
    fn gear_generates_valid_involute_spur_gear_solid() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["g"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "g",
                    "type": "gear",
                    "cache": {"key": "g"},
                    "values": {
                        "teeth": 16,
                        "module": 2.0,
                        "pressureAngle": 20.0,
                        "thickness": 8.0,
                        "boreDiameter": 6.0,
                        "profileShift": 0.0
                    }
                }
            ],
            "connections": []
        }))
        .expect("gear request");

        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("g").expect("gear part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!(vol > 1000.0, "expected realistic spur gear volume, got {vol}");
        let (lo, hi) = part.bodies[0].brep.bounds().expect("gear bounds");
        assert!(
            (hi[2] - lo[2] - 8.0).abs() < 1.0e-3,
            "face width should match thickness: {lo:?}..{hi:?}"
        );
    }
}
