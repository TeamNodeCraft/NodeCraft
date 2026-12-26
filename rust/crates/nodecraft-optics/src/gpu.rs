//! `wgpu` WGSL Compute GPU solver for high-ray-count lumia & caustic maps.

use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt as _;

use crate::{
    LightKind, OpticalMaterial, OpticsBvhNode, OpticsScene, OpticsTriangle, OpticsVertex,
    ScreenCapture, WavelengthMode, tonemap_screen_buffer,
};

const OPTICS_WGSL: &str = include_str!("optics.wgsl");
const FIXED_SCALE: f32 = 1024.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OpticsUniforms {
    light_origin: [f32; 4],
    light_dir: [f32; 4],
    light_up: [f32; 4],
    light_params: [u32; 4],
    light_wave: [f32; 4],
    screen_origin: [f32; 4],
    screen_right: [f32; 4],
    screen_up: [f32; 4],
    screen_normal: [f32; 4],
}

/// Trace high-ray-count spectral caustics / lumia captures onto every
/// [`crate::OpticalScreen`] using a `wgpu` WGSL compute shader.
pub fn trace_screens_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &OpticsScene,
) -> Result<(Vec<ScreenCapture>, u64, f64), String> {
    let t0 = Instant::now();
    if scene.screens.is_empty() || scene.lights.is_empty() {
        return Ok((Vec::new(), 0, 0.0));
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nodecraft-optics-compute"),
        source: wgpu::ShaderSource::Wgsl(OPTICS_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("optics-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            storage_ro(1),
            storage_ro(2),
            storage_ro(3),
            storage_ro(4),
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("optics-pipeline-layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("optics-compute-pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    // Ensure non-empty storage buffers for WGSL binding rules.
    let verts = if scene.bvh.vertices.is_empty() {
        vec![OpticsVertex::default()]
    } else {
        scene.bvh.vertices.clone()
    };
    let tris = if scene.bvh.triangles.is_empty() {
        vec![OpticsTriangle::default()]
    } else {
        scene.bvh.triangles.clone()
    };
    let nodes = if scene.bvh.nodes.is_empty() {
        vec![OpticsBvhNode::default()]
    } else {
        scene.bvh.nodes.clone()
    };
    let mats = if scene.materials.is_empty() {
        vec![OpticalMaterial::default()]
    } else {
        scene.materials.clone()
    };

    let v_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("optics-verts"),
        contents: bytemuck::cast_slice(&verts),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let t_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("optics-tris"),
        contents: bytemuck::cast_slice(&tris),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let n_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("optics-bvh"),
        contents: bytemuck::cast_slice(&nodes),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let m_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("optics-mats"),
        contents: bytemuck::cast_slice(&mats),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let mut captures = Vec::with_capacity(scene.screens.len());
    let mut total_rays = 0u64;
    let per_light_rays = scene.gpu_rays.clamp(1024, 2_000_000);
    let node_count_f = scene.bvh.nodes.len() as f32;

    for screen in &scene.screens {
        let res = screen.resolution.clamp(16, 1024);
        let pixel_count = (res as usize) * (res as usize);
        let accum_bytes = (pixel_count * 4 * std::mem::size_of::<u32>()) as u64;

        let accum_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optics-screen-accum"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("optics-screen-readback"),
            size: accum_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        for (li, light) in scene.lights.iter().enumerate() {
            let kind_u = match light.kind {
                LightKind::Collimated => 0,
                LightKind::Point => 1,
                LightKind::Cone => 2,
                LightKind::Slit => 3,
            };
            let wmode_u = match light.wavelength_mode {
                WavelengthMode::Mono => 0,
                WavelengthMode::Rgb => 1,
                WavelengthMode::Spectrum => 2,
            };
            let uniforms = OpticsUniforms {
                light_origin: [
                    light.origin_mm[0],
                    light.origin_mm[1],
                    light.origin_mm[2],
                    light.beam_diameter_mm,
                ],
                light_dir: [
                    light.dir[0],
                    light.dir[1],
                    light.dir[2],
                    light.divergence_deg.to_radians(),
                ],
                light_up: [light.up[0], light.up[1], light.up[2], light.intensity],
                light_params: [kind_u, wmode_u, per_light_rays, scene.max_bounces.clamp(1, 32)],
                light_wave: [light.wavelength_nm, (li as f32 + 1.0) * 997.0, node_count_f, 0.0],
                screen_origin: [
                    screen.origin_mm[0],
                    screen.origin_mm[1],
                    screen.origin_mm[2],
                    screen.width_mm,
                ],
                screen_right: [screen.right[0], screen.right[1], screen.right[2], screen.height_mm],
                screen_up: [screen.up[0], screen.up[1], screen.up[2], res as f32],
                screen_normal: [screen.normal[0], screen.normal[1], screen.normal[2], 0.0],
            };
            let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("optics-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("optics-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: v_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: t_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: n_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: m_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: accum_buf.as_entire_binding() },
                ],
            });
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("optics-dispatch"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("optics-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(per_light_rays.div_ceil(64), 1, 1);
            }
            if li + 1 == scene.lights.len() {
                encoder.copy_buffer_to_buffer(&accum_buf, 0, &readback_buf, 0, accum_bytes);
            }
            queue.submit(Some(encoder.finish()));
            total_rays += u64::from(per_light_rays);
        }

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(5)),
        });
        rx.recv()
            .map_err(|_| "GPU optics readback channel closed".to_owned())?
            .map_err(|e| format!("GPU optics buffer map failed: {e}"))?;

        let raw =
            slice.get_mapped_range().map_err(|e| format!("GPU optics mapped range failed: {e}"))?;
        let words: &[u32] = bytemuck::cast_slice(&raw);
        let mut hdr = Vec::with_capacity(pixel_count);
        let mut hit_count = 0u64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut sum_x2 = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let mut sum_w = 0.0f64;

        for py in 0..res as usize {
            for px in 0..res as usize {
                let idx = (py * (res as usize) + px) * 4;
                let r = words[idx] as f32 / FIXED_SCALE;
                let g = words[idx + 1] as f32 / FIXED_SCALE;
                let b = words[idx + 2] as f32 / FIXED_SCALE;
                let h = u64::from(words[idx + 3]);
                hdr.push([r, g, b]);
                if h > 0 {
                    hit_count += h;
                    let w = f64::from(r + g + b).max(h as f64 * 1e-3);
                    let sx =
                        (((px as f64 + 0.5) / f64::from(res)) - 0.5) * f64::from(screen.width_mm);
                    let sy =
                        (0.5 - ((py as f64 + 0.5) / f64::from(res))) * f64::from(screen.height_mm);
                    sum_x += sx * w;
                    sum_y += sy * w;
                    sum_x2 += sx * sx * w;
                    sum_y2 += sy * sy * w;
                    sum_w += w;
                }
            }
        }
        drop(raw);
        readback_buf.unmap();

        let (rgba, peak) = tonemap_screen_buffer(&hdr, res, res, scene.exposure);
        let (cx, cy, rms) = if sum_w > 1e-12 {
            let mx = sum_x / sum_w;
            let my = sum_y / sum_w;
            let vx = (sum_x2 / sum_w - mx * mx).max(0.0);
            let vy = (sum_y2 / sum_w - my * my).max(0.0);
            (mx as f32, my as f32, (vx + vy).sqrt() as f32)
        } else {
            (0.0, 0.0, 0.0)
        };
        captures.push(ScreenCapture {
            screen_id: screen.id.clone(),
            width: res,
            height: res,
            rgba,
            hit_count,
            centroid_mm: [cx, cy],
            rms_spot_mm: rms,
            peak_irradiance: peak,
        });
    }

    Ok((captures, total_rays, t0.elapsed().as_secs_f64() * 1000.0))
}

fn storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
