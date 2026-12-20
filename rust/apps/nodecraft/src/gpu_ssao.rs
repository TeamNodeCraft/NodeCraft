//! Real-time Screen-Space Ambient Occlusion (SSAO) for NodeCraft's wgpu viewport.
//!
//! Runs as three lightweight fullscreen passes after the opaque scene has
//! rendered into a single-sampled color target and `Depth32Float` depth buffer:
//!
//! 1. **SSAO pass** (half-resolution into `raw_ao`): reconstructs view-space
//!    positions and minimum-delta geometric normals from the depth buffer, then
//!    evaluates a 12-tap hemisphere kernel rotated per pixel with Interleaved
//!    Gradient Noise and range-checked smooth falloff.
//! 2. **Bilateral blur pass** (half-resolution into `blurred_ao`): 5×5
//!    depth-aware filter that smooths IGN noise while preserving sharp CAD
//!    edges and silhouettes.
//! 3. **Composite pass** (full-resolution onto `target_view`): multiplicative
//!    blend (`dst.rgb * ao`, preserving `dst.a`) using linear upsampling.

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;

/// Uniform buffer shared by the SSAO and bilateral blur passes.
///
/// Layout matches `struct Uniforms` in [`SSAO_SHADER`] and [`BLUR_SHADER`]:
/// two column-major 4×4 matrices followed by two packed `vec4<f32>`s (160 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SsaoUniforms {
    /// Camera projection matrix (view space -> clip space), column-major.
    pub(crate) proj: [[f32; 4]; 4],
    /// Inverse camera projection matrix (clip space -> view space), column-major.
    pub(crate) inv_proj: [[f32; 4]; 4],
    /// `[radius_world, bias, intensity, is_perspective]` (`1.0` perspective, `0.0` orthographic).
    pub(crate) params: [f32; 4],
    /// `[1.0 / width, 1.0 / height, width, height]` of the full-resolution depth target.
    pub(crate) texel_size: [f32; 4],
}

/// Build [`SsaoUniforms`] from camera projection matrices and viewport size.
pub(crate) fn ssao_uniforms_from_camera(
    proj: [[f32; 4]; 4],
    inv_proj: [[f32; 4]; 4],
    radius: f32,
    is_perspective: bool,
    width: u32,
    height: u32,
) -> SsaoUniforms {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let radius_world = radius.max(1.0e-4);
    let bias = (radius_world * 0.018).clamp(1.0e-4, 2.0);
    let intensity = 0.90;
    let persp = if is_perspective { 1.0 } else { 0.0 };
    SsaoUniforms {
        proj,
        inv_proj,
        params: [radius_world, bias, intensity, persp],
        texel_size: [1.0 / w, 1.0 / h, w, h],
    }
}

/// Pass 1: half-resolution SSAO with minimum-delta depth normals and 12-tap IGN hemisphere kernel.
const SSAO_SHADER: &str = r#"
struct Uniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    // [radius_world, bias, intensity, is_perspective]
    params: vec4<f32>,
    // [1.0 / width, 1.0 / height, width, height]
    texel_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[index];
    var out: VsOut;
    out.position = vec4<f32>(p, 0.0, 1.0);
    // Top-left UV origin matching textureLoad pixel coordinates.
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn load_depth(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
    let clamped = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_tex, clamped, 0);
}

fn uv_from_px(coord: vec2<i32>, dims: vec2<i32>) -> vec2<f32> {
    let clamped = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return (vec2<f32>(clamped) + vec2<f32>(0.5)) / vec2<f32>(dims);
}

fn reconstruct_view(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let view = u.inv_proj * clip;
    let inv_w = select(1.0, 1.0 / view.w, abs(view.w) > 1.0e-7);
    return view.xyz * inv_w;
}

// Interleaved Gradient Noise (Jimenez 2014).
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715))));
}

// 16-tap hemisphere kernel with smooth accelerating radial distribution inside unit hemisphere (+Z up).
fn hemisphere_sample(i: i32) -> vec3<f32> {
    var kernel = array<vec3<f32>, 16>(
        vec3<f32>( 0.115,  0.000, 0.065),
        vec3<f32>(-0.095,  0.118, 0.082),
        vec3<f32>( 0.015, -0.175, 0.105),
        vec3<f32>( 0.212,  0.105, 0.128),
        vec3<f32>(-0.255, -0.118, 0.152),
        vec3<f32>( 0.088,  0.308, 0.180),
        vec3<f32>( 0.285, -0.258, 0.212),
        vec3<f32>(-0.392,  0.162, 0.245),
        vec3<f32>( 0.145,  0.445, 0.285),
        vec3<f32>(-0.185, -0.495, 0.325),
        vec3<f32>( 0.545,  0.145, 0.370),
        vec3<f32>(-0.455,  0.435, 0.420),
        vec3<f32>( 0.365, -0.565, 0.470),
        vec3<f32>(-0.665, -0.285, 0.525),
        vec3<f32>( 0.225,  0.715, 0.585),
        vec3<f32>(-0.285, -0.745, 0.645),
    );
    return kernel[i];
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let intensity = u.params.z;
    if intensity <= 0.0 {
        return vec4<f32>(1.0);
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let px = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let d_c = load_depth(px, dims);
    if d_c >= 0.99999 {
        return vec4<f32>(1.0);
    }

    // Forward axis from near to far plane (invariant to RH/LH view-space Z sign).
    let p_near = reconstruct_view(vec2<f32>(0.5, 0.5), 0.0);
    let p_far = reconstruct_view(vec2<f32>(0.5, 0.5), 1.0);
    let fwd_raw = p_far - p_near;
    let forward = select(
        vec3<f32>(0.0, 0.0, -1.0),
        normalize(fwd_raw),
        dot(fwd_raw, fwd_raw) > 1.0e-10,
    );

    let uv_c = uv_from_px(px, dims);
    let origin = reconstruct_view(uv_c, d_c);

    // Minimum-delta left/right and up/down differences prevent normal bleeding at silhouettes.
    let px_l = px + vec2<i32>(-1, 0);
    let px_r = px + vec2<i32>( 1, 0);
    let px_u = px + vec2<i32>( 0, -1);
    let px_d = px + vec2<i32>( 0,  1);
    let d_l = load_depth(px_l, dims);
    let d_r = load_depth(px_r, dims);
    let d_u = load_depth(px_u, dims);
    let d_d = load_depth(px_d, dims);

    let p_l = reconstruct_view(uv_from_px(px_l, dims), d_l);
    let p_r = reconstruct_view(uv_from_px(px_r, dims), d_r);
    let p_u = reconstruct_view(uv_from_px(px_u, dims), d_u);
    let p_d = reconstruct_view(uv_from_px(px_d, dims), d_d);

    let dx_l = origin - p_l;
    let dx_r = p_r - origin;
    var dpdx = dx_r;
    if d_l < 0.99999 && d_r < 0.99999 {
        dpdx = select(dx_r, dx_l, abs(dot(dx_l, forward)) < abs(dot(dx_r, forward)));
    } else if d_l < 0.99999 {
        dpdx = dx_l;
    }

    let dy_u = origin - p_u;
    let dy_d = p_d - origin;
    var dpdy = dy_d;
    if d_u < 0.99999 && d_d < 0.99999 {
        dpdy = select(dy_d, dy_u, abs(dot(dy_u, forward)) < abs(dot(dy_d, forward)));
    } else if d_u < 0.99999 {
        dpdy = dy_u;
    }

    let n_raw = cross(dpdx, dpdy);
    var normal = select(
        -forward,
        normalize(n_raw),
        dot(n_raw, n_raw) > 1.0e-12,
    );
    // Ray from surface point toward the near plane at this pixel's UV:
    // always points toward the camera eye in both view space and world space,
    // for both perspective and orthographic projections.
    let p_eye_ray = reconstruct_view(uv_c, 0.0) - origin;
    let to_eye = select(
        -forward,
        normalize(p_eye_ray),
        dot(p_eye_ray, p_eye_ray) > 1.0e-10,
    );
    if dot(normal, to_eye) < 0.0 {
        normal = -normal;
    }

    // Orthonormal tangent basis rotated uniformly in the tangent plane by
    // Interleaved Gradient Noise (never collapses when `normal` lies in XY).
    let up_ref = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(normal.z) > 0.9);
    let t0 = normalize(cross(up_ref, normal));
    let b0 = cross(normal, t0);
    let angle = ign(in.position.xy) * 6.28318530718;
    let ca = cos(angle);
    let sa = sin(angle);
    let tangent = t0 * ca + b0 * sa;
    let bitangent = -t0 * sa + b0 * ca;

    let radius = max(u.params.x, 1.0e-4);
    let fdims = vec2<f32>(dims);
    // Tangent-plane elevation threshold (~11 deg) rejects flat-facet curvature
    // self-occlusion on tessellated curved surfaces at grazing angles while
    // keeping true crevices crisp and dark.
    let ndotv_bias = 0.20;
    let depth_bias = max(u.params.y, radius * 0.03);

    var occlusion = 0.0;
    for (var i = 0; i < 16; i = i + 1) {
        let k = hemisphere_sample(i);
        let offset = (tangent * k.x + bitangent * k.y + normal * k.z) * radius;
        let sample_pos = origin + offset;

        let clip = u.proj * vec4<f32>(sample_pos, 1.0);
        if abs(clip.w) <= 1.0e-6 {
            continue;
        }
        let ndc = clip.xyz / clip.w;
        let sample_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0 {
            continue;
        }

        let s_px = clamp(vec2<i32>(sample_uv * fdims), vec2<i32>(0), dims - vec2<i32>(1));
        if s_px.x == px.x && s_px.y == px.y {
            continue;
        }
        let occ_depth = load_depth(s_px, dims);
        if occ_depth >= 0.99999 {
            continue;
        }

        let occ_pos = reconstruct_view(uv_from_px(s_px, dims), occ_depth);
        let v = occ_pos - origin;
        let v_len = length(v);
        if v_len <= depth_bias || v_len >= radius {
            continue;
        }
        let ndotv = dot(normal, v) / v_len;
        if ndotv > ndotv_bias {
            // Smooth horizon-angle contribution * Euclidean distance falloff.
            let horizon = (ndotv - ndotv_bias) / (1.0 - ndotv_bias);
            let falloff = 1.0 - smoothstep(radius * 0.25, radius, v_len);
            occlusion = occlusion + horizon * falloff;
        }
    }

    let ao = clamp(1.0 - (occlusion / 16.0) * intensity * 1.85, 0.0, 1.0);
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

/// Pass 2: separable 5-tap depth-aware bilateral blur on the half-resolution AO buffer.
const BLUR_SHADER: &str = r#"
struct Uniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    params: vec4<f32>,
    texel_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var raw_ao_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[index];
    var out: VsOut;
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn load_depth(coord: vec2<i32>, dims: vec2<i32>) -> f32 {
    let clamped = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(depth_tex, clamped, 0);
}

fn reconstruct_view(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let view = u.inv_proj * vec4<f32>(ndc, depth, 1.0);
    let inv_w = select(1.0, 1.0 / view.w, abs(view.w) > 1.0e-7);
    return view.xyz * inv_w;
}

fn blur_1d(in: VsOut, axis: vec2<i32>) -> vec4<f32> {
    let ao_dims = vec2<i32>(textureDimensions(raw_ao_tex));
    let depth_dims = vec2<i32>(textureDimensions(depth_tex));
    let ao_px = clamp(vec2<i32>(in.uv * vec2<f32>(ao_dims)), vec2<i32>(0), ao_dims - vec2<i32>(1));
    let center_uv = (vec2<f32>(ao_px) + vec2<f32>(0.5)) / vec2<f32>(ao_dims);
    let depth_px = clamp(
        vec2<i32>(center_uv * vec2<f32>(depth_dims)),
        vec2<i32>(0),
        depth_dims - vec2<i32>(1),
    );
    let center_depth = load_depth(depth_px, depth_dims);
    if center_depth >= 0.99999 {
        return vec4<f32>(1.0);
    }

    let p_near = reconstruct_view(vec2<f32>(0.5, 0.5), 0.0);
    let p_far = reconstruct_view(vec2<f32>(0.5, 0.5), 1.0);
    let fwd_raw = p_far - p_near;
    let forward = select(
        vec3<f32>(0.0, 0.0, -1.0),
        normalize(fwd_raw),
        dot(fwd_raw, fwd_raw) > 1.0e-10,
    );
    let center_z = dot(reconstruct_view(center_uv, center_depth), forward);

    let inv_two_sigma_s2 = 1.0 / (2.0 * 2.0 * 2.0);
    let edge_sigma = max(u.params.x * 0.20, 1.0e-4);
    let inv_two_sigma_d2 = 1.0 / (2.0 * edge_sigma * edge_sigma);

    var sum = 0.0;
    var weight_sum = 0.0;
    for (var i = -2; i <= 2; i = i + 1) {
        let s_ao_px = clamp(ao_px + axis * i, vec2<i32>(0), ao_dims - vec2<i32>(1));
        let s_uv = (vec2<f32>(s_ao_px) + vec2<f32>(0.5)) / vec2<f32>(ao_dims);
        let s_depth_px = clamp(
            vec2<i32>(s_uv * vec2<f32>(depth_dims)),
            vec2<i32>(0),
            depth_dims - vec2<i32>(1),
        );
        let s_depth = load_depth(s_depth_px, depth_dims);
        if s_depth >= 0.99999 {
            continue;
        }
        let s_z = dot(reconstruct_view(s_uv, s_depth), forward);
        let dz = s_z - center_z;
        let r2 = f32(i * i);
        let w = exp(-r2 * inv_two_sigma_s2 - dz * dz * inv_two_sigma_d2);
        let ao = textureLoad(raw_ao_tex, s_ao_px, 0).r;
        sum = sum + ao * w;
        weight_sum = weight_sum + w;
    }

    let result = select(1.0, sum / weight_sum, weight_sum > 1.0e-6);
    return vec4<f32>(result, result, result, 1.0);
}

@fragment
fn fs_h(in: VsOut) -> @location(0) vec4<f32> {
    return blur_1d(in, vec2<i32>(1, 0));
}

@fragment
fn fs_v(in: VsOut) -> @location(0) vec4<f32> {
    return blur_1d(in, vec2<i32>(0, 1));
}
"#;

/// Pass 3: full-resolution multiplicative composite onto the lit scene target.
const COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var ao_tex: texture_2d<f32>;
@group(0) @binding(1) var ao_sampler: sampler;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[index];
    var out: VsOut;
    out.position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let ao = textureSampleLevel(ao_tex, ao_sampler, in.uv, 0.0).r;
    return vec4<f32>(ao, ao, ao, 1.0);
}
"#;

const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

struct CachedDepthBinds {
    depth_view: wgpu::TextureView,
    ssao_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
}

struct SsaoTargets {
    size: [u32; 2],
    _raw_ao: wgpu::Texture,
    raw_ao_view: wgpu::TextureView,
    _blurred_ao: wgpu::Texture,
    blurred_ao_view: wgpu::TextureView,
    composite_bind_group: wgpu::BindGroup,
    depth_binds: Option<CachedDepthBinds>,
}

impl SsaoTargets {
    fn new(
        device: &wgpu::Device,
        half_size: [u32; 2],
        composite_bgl: &wgpu::BindGroupLayout,
        linear_sampler: &wgpu::Sampler,
    ) -> Self {
        let make = |label: &str| {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: half_size[0],
                    height: half_size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: AO_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        };
        let (raw_ao, raw_ao_view) = make("ssao-raw");
        let (blurred_ao, blurred_ao_view) = make("ssao-blurred");
        // Separable blur ping-pongs: raw_ao -> blurred_ao (H) -> raw_ao (V),
        // so the final blurred AO resides in `raw_ao_view`.
        let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao-composite-bg"),
            layout: composite_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&raw_ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(linear_sampler),
                },
            ],
        });
        Self {
            size: half_size,
            _raw_ao: raw_ao,
            raw_ao_view,
            _blurred_ao: blurred_ao,
            blurred_ao_view,
            composite_bind_group,
            depth_binds: None,
        }
    }
}

/// Half-resolution Screen-Space Ambient Occlusion renderer (raw AO -> separable
/// H+V bilateral blur -> full-resolution multiply).
pub(crate) struct SsaoPass {
    uniform_buffer: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    ssao_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    composite_bgl: wgpu::BindGroupLayout,
    ssao_pipeline: wgpu::RenderPipeline,
    blur_h_pipeline: wgpu::RenderPipeline,
    blur_v_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    targets: Option<SsaoTargets>,
}

impl SsaoPass {
    pub(crate) fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
        samples: u32,
    ) -> Self {
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao-uniforms"),
            size: std::mem::size_of::<SsaoUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssao-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(
                    std::mem::size_of::<SsaoUniforms>() as u64
                ),
            },
            count: None,
        };
        let depth_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-bgl"),
            entries: &[uniform_entry, depth_entry],
        });

        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-blur-bgl"),
            entries: &[
                uniform_entry,
                depth_entry,
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssao-composite-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let ssao_pipeline = make_fullscreen_pipeline(
            device,
            "ssao",
            SSAO_SHADER,
            "fs",
            &ssao_bgl,
            AO_FORMAT,
            None,
            None,
            1,
        );
        let blur_h_pipeline = make_fullscreen_pipeline(
            device,
            "ssao-blur-h",
            BLUR_SHADER,
            "fs_h",
            &blur_bgl,
            AO_FORMAT,
            None,
            None,
            1,
        );
        let blur_v_pipeline = make_fullscreen_pipeline(
            device,
            "ssao-blur-v",
            BLUR_SHADER,
            "fs_v",
            &blur_bgl,
            AO_FORMAT,
            None,
            None,
            1,
        );
        let multiply_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Src,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let composite_pipeline = make_fullscreen_pipeline(
            device,
            "ssao-composite",
            COMPOSITE_SHADER,
            "fs",
            &composite_bgl,
            target_format,
            Some(multiply_blend),
            Some(depth_format),
            samples,
        );

        Self {
            uniform_buffer,
            linear_sampler,
            ssao_bgl,
            blur_bgl,
            composite_bgl,
            ssao_pipeline,
            blur_h_pipeline,
            blur_v_pipeline,
            composite_pipeline,
            targets: None,
        }
    }

    /// Ensure the half-resolution ping-pong AO textures match `width` × `height`.
    pub(crate) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let half = [width.max(1).div_ceil(2), height.max(1).div_ceil(2)];
        if self.targets.as_ref().is_none_or(|t| t.size != half) {
            self.targets =
                Some(SsaoTargets::new(device, half, &self.composite_bgl, &self.linear_sampler));
        }
    }

    /// Record the half-resolution SSAO and separable H+V bilateral blur passes.
    /// Call [`paint_composite`] inside the main scene pass after shaded faces and
    /// before edges/grid/axes so AO modulates only shaded geometry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        uniforms: SsaoUniforms,
        width: u32,
        height: u32,
    ) {
        self.ensure_size(device, width, height);
        let Some(targets) = self.targets.as_mut() else {
            return;
        };

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if targets.depth_binds.as_ref().is_none_or(|cached| cached.depth_view != *depth_view) {
            let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao-bg"),
                layout: &self.ssao_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            let blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao-blur-h-bg"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.raw_ao_view),
                    },
                ],
            });
            let blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssao-blur-v-bg"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&targets.blurred_ao_view),
                    },
                ],
            });
            targets.depth_binds = Some(CachedDepthBinds {
                depth_view: depth_view.clone(),
                ssao_bg,
                blur_h_bg,
                blur_v_bg,
            });
        }
        let Some(binds) = targets.depth_binds.as_ref() else {
            return;
        };

        // Pass 1: raw SSAO at half resolution.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao-raw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.raw_ao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.ssao_pipeline);
            pass.set_bind_group(0, &binds.ssao_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 2a: horizontal depth-aware bilateral blur at half resolution.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao-blur-h"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.blurred_ao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blur_h_pipeline);
            pass.set_bind_group(0, &binds.blur_h_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Pass 2b: vertical depth-aware bilateral blur at half resolution (back into raw_ao_view).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssao-blur-v"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.raw_ao_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.blur_v_pipeline);
            pass.set_bind_group(0, &binds.blur_v_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Multiplicatively composite the blurred half-res AO onto the active scene
    /// render pass (matching its MSAA sample count and depth attachment without
    /// reading or writing depth).
    pub(crate) fn paint_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(targets) = self.targets.as_ref() else {
            return;
        };
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, &targets.composite_bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[allow(clippy::too_many_arguments)]
fn make_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    fragment_entry: &str,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    depth_format: Option<wgpu::TextureFormat>,
    samples: u32,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: depth_format.map(|format| wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        for (name, source) in
            [("ssao", SSAO_SHADER), ("blur", BLUR_SHADER), ("composite", COMPOSITE_SHADER)]
        {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name} shader failed to parse: {error}"));
            let mut validator = wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|error| panic!("{name} shader failed to validate: {error:?}"));
        }
    }

    #[test]
    fn uniform_layout_matches_wgsl_struct() {
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 160);
        assert_eq!(std::mem::align_of::<SsaoUniforms>(), 4);
        assert_eq!(std::mem::size_of::<SsaoUniforms>() % 16, 0);

        let expected = [
            ("proj", std::mem::offset_of!(SsaoUniforms, proj)),
            ("inv_proj", std::mem::offset_of!(SsaoUniforms, inv_proj)),
            ("params", std::mem::offset_of!(SsaoUniforms, params)),
            ("texel_size", std::mem::offset_of!(SsaoUniforms, texel_size)),
        ];

        for (name, source) in [("ssao", SSAO_SHADER), ("blur", BLUR_SHADER)] {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name} shader failed to parse: {error}"));
            let global = module
                .global_variables
                .iter()
                .find(|(_, global)| global.name.as_deref() == Some("u"))
                .map(|(_, global)| global)
                .unwrap_or_else(|| panic!("{name} shader has no `u` uniform"));
            let wgpu::naga::TypeInner::Struct { members, span } = &module.types[global.ty].inner
            else {
                panic!("{name} `u` is not a struct");
            };
            assert_eq!(*span as usize, std::mem::size_of::<SsaoUniforms>(), "{name} Uniforms size");
            assert_eq!(members.len(), expected.len(), "{name} Uniforms field count");
            for (member, (field, rust_offset)) in members.iter().zip(expected) {
                assert_eq!(member.name.as_deref(), Some(field), "{name} Uniforms field order");
                assert_eq!(member.offset as usize, rust_offset, "{name} Uniforms.{field} offset");
            }
        }
    }

    #[test]
    fn uniforms_helper_sets_expected_fields() {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let persp = ssao_uniforms_from_camera(identity, identity, 4.0, true, 1280, 720);
        assert_eq!(persp.params[0], 4.0);
        assert!(persp.params[1] > 0.0);
        assert_eq!(persp.params[2], 0.90);
        assert_eq!(persp.params[3], 1.0);
        assert_eq!(persp.texel_size, [1.0 / 1280.0, 1.0 / 720.0, 1280.0, 720.0]);

        let ortho = ssao_uniforms_from_camera(identity, identity, 0.0, false, 0, 0);
        assert!(ortho.params[0] > 0.0);
        assert_eq!(ortho.params[3], 0.0);
        assert_eq!(ortho.texel_size, [1.0, 1.0, 1.0, 1.0]);
    }
}
