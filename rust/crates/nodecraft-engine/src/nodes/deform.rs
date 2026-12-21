//! Deform: closed-form exact B-rep bend and twist deformations via `scx-deform`.
//!
//! Applies `scx_deform::deform` with either `VolumeMap::Bend` (neutral radius
//! `radius`, direction sign from `angle`) or `VolumeMap::Twist` (total twist
//! `angle` in degrees across the body's span along `axis`).

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_surface::{Bend, Twist, VolumeMap};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number, contract_text};

/// Registered for the `deform` contract id.
pub(crate) struct DeformNode;

impl BuiltinNode for DeformNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["deform"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Deform has no shape input.".into());
        };

        let mode = contract_text("deform", node.values, "mode").to_ascii_lowercase();
        let angle = contract_number("deform", node.values, "angle");
        let radius = contract_number("deform", node.values, "radius");
        let axis = contract_text("deform", node.values, "axis").to_ascii_lowercase();

        if !angle.is_finite() {
            return Err("Deform: angle must be finite.".into());
        }
        if angle.abs() <= 1.0e-9 {
            return Ok((*source).clone());
        }
        if !matches!(mode.as_str(), "bend" | "twist") {
            return Err(format!("Deform: unknown mode '{mode}'."));
        }
        if !matches!(axis.as_str(), "x" | "y" | "z") {
            return Err(format!("Deform: unknown axis '{axis}'."));
        }
        if mode == "bend" && (!radius.is_finite() || radius <= 1.0e-3) {
            return Err("Deform: bend radius must be positive.".into());
        }

        let solids = source.realized_bodies()?;
        if solids.is_empty() {
            return Ok((*source).clone());
        }

        let mut out_bodies = Vec::with_capacity(solids.len());
        for body in solids {
            let (lo, hi) = body
                .brep()
                .bounds()
                .ok_or_else(|| "Deform: input body has empty bounds.".to_owned())?;
            let center = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])];
            let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];

            let map = match mode.as_str() {
                "bend" => {
                    let sign = if angle >= 0.0 { 1.0 } else { -1.0 };
                    let (z_dir, x_dir) = match axis.as_str() {
                        "x" => (Vec3::X, Vec3::Y * sign),
                        "y" => (Vec3::Y, Vec3::Z * sign),
                        _ => (Vec3::Z, Vec3::X * sign),
                    };
                    let origin = Point3::new(
                        center[0] - x_dir.x * radius,
                        center[1] - x_dir.y * radius,
                        center[2] - x_dir.z * radius,
                    );
                    let frame = Frame::new(origin, z_dir, x_dir)
                        .ok_or_else(|| "Deform: degenerate bend frame.".to_owned())?;
                    let bend = Bend::new(frame, Length::from_mm(radius))
                        .map_err(|error| format!("Deform bend parameters invalid: {error}"))?;
                    VolumeMap::Bend(bend)
                }
                _ => {
                    let (z_dir, x_dir, span) = match axis.as_str() {
                        "x" => (Vec3::X, Vec3::Y, extent[0]),
                        "y" => (Vec3::Y, Vec3::Z, extent[1]),
                        _ => (Vec3::Z, Vec3::X, extent[2]),
                    };
                    let span = span.max(1.0e-3);
                    let pitch = 360.0 * span / angle;
                    let frame =
                        Frame::new(Point3::new(center[0], center[1], center[2]), z_dir, x_dir)
                            .ok_or_else(|| "Deform: degenerate twist frame.".to_owned())?;
                    let twist = Twist::new(frame, Length::from_mm(pitch))
                        .map_err(|error| format!("Deform twist parameters invalid: {error}"))?;
                    VolumeMap::Twist(twist)
                }
            };

            let done = nodecraft_solidcore::with_cx(|cx| {
                scx_deform::deform(body.brep().inner(), &map, cx)
            })
            .map_err(|error| format!("Deform ({mode}) failed: {error}"))?;

            let carried = body.brep().carry_changes(done.body, &done.changes, &[]);
            out_bodies.push(SolidBody::new(carried));
        }

        let mut result = Part::from_bodies(out_bodies);
        for (dst, src) in result.bodies.iter_mut().zip(source.bodies.iter()) {
            dst.name = src.name.clone();
            dst.color = src.color;
            dst.material = src.material;
            dst.provenance = src.provenance.clone();
        }
        result.sketches = source.sketches.clone();
        result.datums = source.datums.clone();
        Ok(result)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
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

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    #[test]
    fn deform_bend_and_twist_preserve_valid_solid() {
        let bend_req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["box", "def"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10, "width": 40, "height": 10}
                },
                {
                    "id": "def",
                    "type": "deform",
                    "cache": {"key": "def"},
                    "values": {"mode": "bend", "angle": 90.0, "radius": 30.0, "axis": "z"}
                }
            ],
            "connections": [
                {"from": "box", "to": "def", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("bend request");

        let out = crate::evaluate_exact(bend_req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let before = volume(&out.exact_parts.get("box").expect("box").bodies[0].brep);
        let after = volume(&out.exact_parts.get("def").expect("def").bodies[0].brep);
        assert!(after > 0.0, "bent solid must have positive volume, got {after}");
        assert!(
            (after - before).abs() / before < 0.05,
            "neutral-axis bend should roughly conserve volume: {after} vs {before}"
        );

        let twist_req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 2,
            "targets": ["box", "def"],
            "meshTargets": [],
            "binaryMesh": false,
            "nodes": [
                {
                    "id": "box",
                    "type": "primitive",
                    "cache": {"key": "box"},
                    "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 40}
                },
                {
                    "id": "def",
                    "type": "deform",
                    "cache": {"key": "def"},
                    "values": {"mode": "twist", "angle": 90.0, "radius": 50.0, "axis": "z"}
                }
            ],
            "connections": [
                {"from": "box", "to": "def", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("twist request");

        let out = crate::evaluate_exact(twist_req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "{:?}", out.response.node_errors);
        let twisted = &out.exact_parts.get("def").expect("twisted").bodies[0].brep;
        assert!(twisted.inner().faces().len() >= 6, "twisted box keeps its faces");
    }
}
