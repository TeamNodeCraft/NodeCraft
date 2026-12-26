//! Live Rust + WGSL GPU optical ray tracing & lumia caustics bridge.
//!
//! Builds a shared SAH BVH directly from the resident `PlanInstance` `TessPlan`
//! mesh sidecar (with exact B-Rep vertex normals — zero B-Rep re-tessellation),
//! runs the `wgpu` WGSL compute solver for high-ray-count lumia/caustic maps on
//! `optical_screen` targets, and runs Rayon CPU tracing for 3D spectral ray
//! bundles and focal/RMS spot metrics.

use nodecraft_display::PlanInstance;
use nodecraft_exact::ExactPart;
use nodecraft_optics::{
    LightKind, LightSource, OpticalMaterial, OpticalScreen, OpticsBvh, OpticsResult, OpticsScene,
    OpticsTriangle, OpticsVertex, WavelengthMode, trace_scene_cpu, trace_screens_gpu,
};

/// 3D screen frame for viewport outline rendering.
#[derive(Clone, Debug)]
pub struct OpticsScreenFrame {
    pub id: String,
    pub corners_mm: [[f64; 3]; 4],
    pub origin_mm: [f64; 3],
    pub normal: [f64; 3],
}

/// Complete live optical simulation result ready for the 3D viewport and HUD.
#[derive(Clone, Debug)]
pub struct OpticsRunOutput {
    pub result: OpticsResult,
    pub show_rays: bool,
    pub screen_frames: Vec<OpticsScreenFrame>,
}

/// Build an [`OpticsScene`] from an evaluated [`ExactPart`] and its resident
/// display `PlanInstance`s (reusing cached `TessPlan` meshes + exact B-Rep
/// vertex normals). Returns `None` if the part has no active `optical_sim`.
pub fn build_optics_scene(
    part: &ExactPart,
    plans: &[PlanInstance],
) -> Option<(OpticsScene, bool, Vec<OpticsScreenFrame>)> {
    let assembly = part.optics.as_ref()?;
    let sim = assembly.sim.as_ref()?;
    if assembly.lights.is_empty() {
        return None;
    }

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut materials = Vec::new();

    for (idx, body) in part.bodies.iter().enumerate() {
        let mat = if let Some(Some(meta)) = assembly.bodies.get(idx) {
            let mut m = OpticalMaterial::from_preset(&meta.preset);
            if meta.preset == "custom" {
                m.ior_d = meta.ior_d as f32;
                m.abbe = meta.abbe as f32;
                m.absorption = meta.absorption as f32;
                m.roughness = meta.roughness as f32;
                m.reflectivity = meta.reflectivity as f32;
            } else {
                m.roughness = (meta.roughness as f32).max(m.roughness);
            }
            m
        } else {
            OpticalMaterial::from_preset("bk7")
        };
        let mat_index = materials.len() as u32;
        materials.push(mat);

        let Some(plan_inst) = plans.get(idx) else {
            continue;
        };
        let m = body.placement.matrix().rows();
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let flip_winding = det < 0.0;

        for face in &plan_inst.plan.faces {
            let base_v = vertices.len() as u32;
            for (vi, p) in face.positions.iter().enumerate() {
                let (x, y, z) = (p.x, p.y, p.z);
                let wx = (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) as f32;
                let wy = (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) as f32;
                let wz = (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) as f32;

                let (nx, ny, nz) =
                    face.normals.get(vi).map_or((0.0, 0.0, 1.0), |n| (n.x, n.y, n.z));
                let mut wnx = (m[0][0] * nx + m[0][1] * ny + m[0][2] * nz) as f32;
                let mut wny = (m[1][0] * nx + m[1][1] * ny + m[1][2] * nz) as f32;
                let mut wnz = (m[2][0] * nx + m[2][1] * ny + m[2][2] * nz) as f32;
                let len = (wnx * wnx + wny * wny + wnz * wnz).sqrt();
                if len > 1e-8 {
                    wnx /= len;
                    wny /= len;
                    wnz /= len;
                }
                vertices.push(OpticsVertex::new([wx, wy, wz], [wnx, wny, wnz]));
            }
            for tri in &face.triangles {
                let (a, b, c) = if flip_winding {
                    (base_v + tri[0], base_v + tri[2], base_v + tri[1])
                } else {
                    (base_v + tri[0], base_v + tri[1], base_v + tri[2])
                };
                triangles.push(OpticsTriangle { v0: a, v1: b, v2: c, mat_index });
            }
        }
    }

    let lights: Vec<LightSource> = assembly
        .lights
        .iter()
        .map(|l| LightSource {
            id: l.id.clone(),
            kind: match l.kind.to_ascii_lowercase().as_str() {
                "point" => LightKind::Point,
                "cone" => LightKind::Cone,
                "slit" => LightKind::Slit,
                _ => LightKind::Collimated,
            },
            origin_mm: [l.origin_mm[0] as f32, l.origin_mm[1] as f32, l.origin_mm[2] as f32],
            dir: [l.dir[0] as f32, l.dir[1] as f32, l.dir[2] as f32],
            up: [l.up[0] as f32, l.up[1] as f32, l.up[2] as f32],
            beam_diameter_mm: l.beam_diameter_mm as f32,
            divergence_deg: l.divergence_deg as f32,
            wavelength_mode: match l.wavelength_mode.to_ascii_lowercase().as_str() {
                "mono" => WavelengthMode::Mono,
                "spectrum" => WavelengthMode::Spectrum,
                _ => WavelengthMode::Rgb,
            },
            wavelength_nm: l.wavelength_nm as f32,
            ray_count: l.ray_count,
            intensity: l.intensity as f32,
        })
        .collect();

    let mut screens = Vec::with_capacity(assembly.screens.len());
    let mut screen_frames = Vec::with_capacity(assembly.screens.len());
    for s in &assembly.screens {
        screens.push(OpticalScreen {
            id: s.id.clone(),
            origin_mm: [s.origin_mm[0] as f32, s.origin_mm[1] as f32, s.origin_mm[2] as f32],
            right: [s.right[0] as f32, s.right[1] as f32, s.right[2] as f32],
            up: [s.up[0] as f32, s.up[1] as f32, s.up[2] as f32],
            normal: [s.normal[0] as f32, s.normal[1] as f32, s.normal[2] as f32],
            width_mm: s.width_mm as f32,
            height_mm: s.height_mm as f32,
            resolution: s.resolution,
        });
        let hw = s.width_mm * 0.5;
        let hh = s.height_mm * 0.5;
        let corner = |sx: f64, sy: f64| -> [f64; 3] {
            [
                s.origin_mm[0] + s.right[0] * sx + s.up[0] * sy,
                s.origin_mm[1] + s.right[1] * sx + s.up[1] * sy,
                s.origin_mm[2] + s.right[2] * sx + s.up[2] * sy,
            ]
        };
        screen_frames.push(OpticsScreenFrame {
            id: s.id.clone(),
            corners_mm: [corner(-hw, -hh), corner(hw, -hh), corner(hw, hh), corner(-hw, hh)],
            origin_mm: s.origin_mm,
            normal: s.normal,
        });
    }

    let scene = OpticsScene {
        bvh: OpticsBvh::build(vertices, triangles),
        materials,
        lights,
        screens,
        max_bounces: sim.max_bounces,
        preview_rays: sim.preview_rays,
        gpu_rays: sim.gpu_rays,
        exposure: sim.exposure as f32,
    };
    Some((scene, sim.show_rays, screen_frames))
}

/// Run the optical solver: Rayon CPU for 3D spectral ray bundles + focal/RMS
/// metrics, and `wgpu` WGSL compute for high-ray-count lumia/caustic maps when
/// `use_gpu` is enabled and a GPU device is provided.
pub fn run_optics_solve(
    scene: &OpticsScene,
    use_gpu: bool,
    show_rays: bool,
    screen_frames: Vec<OpticsScreenFrame>,
    gpu: Option<(&egui_wgpu::wgpu::Device, &egui_wgpu::wgpu::Queue)>,
) -> OpticsRunOutput {
    let mut result = trace_scene_cpu(scene);
    if use_gpu && !scene.screens.is_empty() {
        if let Some((device, queue)) = gpu {
            if let Ok((gpu_screens, gpu_rays, gpu_ms)) = trace_screens_gpu(device, queue, scene) {
                let gpu_hits: u64 = gpu_screens.iter().map(|s| s.hit_count).sum();
                if let Some(first) = gpu_screens.first() {
                    result.rms_spot_um = first.rms_spot_mm * 1000.0;
                }
                result.screens = gpu_screens;
                result.total_rays_traced = gpu_rays;
                result.total_screen_hits = gpu_hits;
                result.transmission_pct =
                    if gpu_rays > 0 { (gpu_hits as f32 / gpu_rays as f32) * 100.0 } else { 0.0 };
                result.backend = "GPU (WGSL Compute)";
                result.solve_ms = gpu_ms;
            }
        }
    }
    OpticsRunOutput { result, show_rays, screen_frames }
}
