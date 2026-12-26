//! Optics assembly nodes (`optical_material`, `light_source`, `optical_screen`,
//! `optical_sim`).
//!
//! Every optics node attaches pure-POD [`OpticsAssembly`] sidecar metadata while
//! passing upstream cached `Arc<Brep>` bodies through untouched downstream.

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_bool, contract_number, contract_text};
use nodecraft_exact::{
    OpticsAssembly, OpticsBodyMeta, OpticsLightSpec, OpticsScreenSpec, OpticsSimConfig,
};

fn normalize3(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1.0e-9 { [v[0] / len, v[1] / len, v[2] / len] } else { fallback }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn orthonormal_basis(normal: [f64; 3]) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let n = normalize3(normal, [0.0, 0.0, 1.0]);
    let up_hint = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
    let right = normalize3(cross3(up_hint, n), [1.0, 0.0, 0.0]);
    let up = normalize3(cross3(n, right), [0.0, 1.0, 0.0]);
    (right, up, n)
}

/// Registered for `optical_material`.
pub(crate) struct OpticalMaterialNode;

impl BuiltinNode for OpticalMaterialNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["optical_material"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Optical Material has no input shape".into());
        };
        let preset = contract_text("optical_material", node.values, "preset").to_string();
        let (ior_d, abbe, absorption, roughness, reflectivity) = if preset == "custom" {
            (
                contract_number("optical_material", node.values, "ior").max(1.0),
                contract_number("optical_material", node.values, "abbe").max(0.0),
                contract_number("optical_material", node.values, "absorption").max(0.0),
                contract_number("optical_material", node.values, "roughness").clamp(0.0, 1.0),
                contract_number("optical_material", node.values, "reflectivity").clamp(0.0, 1.0),
            )
        } else {
            let p = nodecraft_optics::OpticalMaterial::from_preset(&preset);
            (
                f64::from(p.ior_d),
                f64::from(p.abbe),
                f64::from(p.absorption),
                contract_number("optical_material", node.values, "roughness")
                    .max(f64::from(p.roughness))
                    .clamp(0.0, 1.0),
                f64::from(p.reflectivity),
            )
        };

        let mut assembly = source.optics.clone().unwrap_or_default();
        let multi = source.bodies.len() > 1;
        assembly.bodies = (0..source.bodies.len())
            .map(|idx| {
                let id = if multi { format!("{}#{idx}", node.id) } else { node.id.to_owned() };
                Some(OpticsBodyMeta {
                    id,
                    preset: preset.clone(),
                    ior_d,
                    abbe,
                    absorption,
                    roughness,
                    reflectivity,
                    feature_node: Some(node.id.to_owned()),
                })
            })
            .collect();

        let mut out = (*source).clone();
        out.optics = Some(assembly);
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

/// Registered for `light_source`.
pub(crate) struct LightSourceNode;

impl BuiltinNode for LightSourceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["light_source"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut origin = [
            contract_number("light_source", node.values, "x"),
            contract_number("light_source", node.values, "y"),
            contract_number("light_source", node.values, "z"),
        ];
        let mut dir = normalize3(
            [
                contract_number("light_source", node.values, "dx"),
                contract_number("light_source", node.values, "dy"),
                contract_number("light_source", node.values, "dz"),
            ],
            [1.0, 0.0, 0.0],
        );
        let mut up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };

        if let Some(frame_part) = ctx.input_part(&["frame"])? {
            if let Some(nodecraft_exact::Datum::Plane(plane)) = frame_part.datums.first() {
                origin = plane.origin;
                dir = normalize3(plane.normal, dir);
                up = normalize3(plane.y, up);
            }
        }

        let spec = OpticsLightSpec {
            id: node.id.to_owned(),
            kind: contract_text("light_source", node.values, "kind").to_string(),
            origin_mm: origin,
            dir,
            up,
            beam_diameter_mm: contract_number("light_source", node.values, "beamDiameter").max(0.5),
            divergence_deg: contract_number("light_source", node.values, "divergenceDeg")
                .clamp(0.0, 170.0),
            wavelength_mode: contract_text("light_source", node.values, "wavelengthMode")
                .to_string(),
            wavelength_nm: contract_number("light_source", node.values, "wavelengthNm")
                .clamp(380.0, 750.0),
            ray_count: contract_number("light_source", node.values, "rayCount")
                .round()
                .clamp(12.0, 100_000.0) as u32,
            intensity: contract_number("light_source", node.values, "intensity").max(0.05),
        };

        let mut assembly = OpticsAssembly::default();
        assembly.lights.push(spec);
        Ok(Part {
            bodies: Vec::new(),
            sketches: Vec::new(),
            datums: Vec::new(),
            physics: None,
            optics: Some(assembly),
        })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }
}

/// Registered for `optical_screen`.
pub(crate) struct OpticalScreenNode;

impl BuiltinNode for OpticalScreenNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["optical_screen"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut origin = [
            contract_number("optical_screen", node.values, "x"),
            contract_number("optical_screen", node.values, "y"),
            contract_number("optical_screen", node.values, "z"),
        ];
        let normal_in = [
            contract_number("optical_screen", node.values, "nx"),
            contract_number("optical_screen", node.values, "ny"),
            contract_number("optical_screen", node.values, "nz"),
        ];
        let (mut right, mut up, mut normal) = orthonormal_basis(normal_in);

        if let Some(frame_part) = ctx.input_part(&["frame"])? {
            if let Some(nodecraft_exact::Datum::Plane(plane)) = frame_part.datums.first() {
                origin = plane.origin;
                right = normalize3(plane.x, right);
                up = normalize3(plane.y, up);
                normal = normalize3(plane.normal, normal);
            }
        }

        let spec = OpticsScreenSpec {
            id: node.id.to_owned(),
            origin_mm: origin,
            right,
            up,
            normal,
            width_mm: contract_number("optical_screen", node.values, "width").max(2.0),
            height_mm: contract_number("optical_screen", node.values, "height").max(2.0),
            resolution: contract_number("optical_screen", node.values, "resolution")
                .round()
                .clamp(32.0, 1024.0) as u32,
            mode: contract_text("optical_screen", node.values, "mode").to_string(),
        };

        let mut assembly = OpticsAssembly::default();
        assembly.screens.push(spec);
        Ok(Part {
            bodies: Vec::new(),
            sketches: Vec::new(),
            datums: Vec::new(),
            physics: None,
            optics: Some(assembly),
        })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        None
    }
}

/// Registered for `optical_sim`.
pub(crate) struct OpticalSimNode;

impl BuiltinNode for OpticalSimNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["optical_sim"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let mut combined: Option<Part> = None;
        let mut first_error: Option<String> = None;
        for operand in ctx.input_parts("shape") {
            match operand {
                Ok(part) => {
                    combined = Some(match combined {
                        Some(acc) => super::physics::merge_physics_parts(&acc, &part),
                        None => (*part).clone(),
                    });
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if let Some(error) = &first_error {
            ctx.record_error(format!("Optical Sim has failed operands: {error}"));
        }
        let mut out = combined.unwrap_or_default();
        let assembly = out.optics.get_or_insert_with(OpticsAssembly::default);
        assembly.sim = Some(OpticsSimConfig {
            max_bounces: contract_number("optical_sim", node.values, "maxBounces")
                .round()
                .clamp(1.0, 32.0) as u32,
            preview_rays: contract_number("optical_sim", node.values, "previewRays")
                .round()
                .clamp(0.0, 2000.0) as u32,
            gpu_rays: contract_number("optical_sim", node.values, "gpuRays")
                .round()
                .clamp(1024.0, 1_000_000.0) as u32,
            use_gpu: contract_bool("optical_sim", node.values, "useGpu"),
            show_rays: contract_bool("optical_sim", node.values, "showRays"),
            exposure: contract_number("optical_sim", node.values, "exposure").clamp(0.05, 20.0),
        });
        Ok(out)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let out: Vec<String> = inputs
            .iter()
            .filter(|(port, _)| *port == "shape")
            .flat_map(|(_, ids)| ids.iter().cloned())
            .collect();
        (!out.is_empty()).then_some(out)
    }
}
