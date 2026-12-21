//! Startup-generated procedural studio cubemap IBL for NodeCraft's wgpu viewport.
//!
//! Renders two `Rgba16Float` textures on a single `CommandEncoder` submitted at
//! startup (no external HDR assets, zero runtime per-frame cost):
//!
//! 1. **Prefiltered Studio Room Cubemap** (`256×256`, 6 faces, 8 mip levels):
//!    an analytic enclosed CAD studio room in Z-up world coordinates (`+Z` up)
//!    with dark-neutral walls, subtle warm/cool studio bounce, a high-contrast
//!    horizon strip for machined metals, a large overhead rectangular softbox
//!    (`+Z`), a warm-neutral key softbox aligned with `key_light_dir`, a cool
//!    side fill strip, and a crisp back rim strip. Mip 0 evaluates the room
//!    directly; mips 1..7 run 64-sample Hammersley GGX importance-sampled
//!    convolution.
//! 2. **Split-Sum GGX BRDF Integration LUT** (`128×128`, 1 mip):
//!    integrates Karis (2013) `(scale, bias)` for `(NdotV = uv.x, roughness = uv.y)`
//!    using 64 Hammersley GGX samples.
//!
//! [`STUDIO_ENV_WGSL`] is shared verbatim with `gpu_gi.rs` so Phase 1 IBL
//! reflections and Phase 2 path-traced studio lighting share a single source
//! of truth.

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;

/// Face resolution (width and height in texels) of mip 0 of the studio cubemap.
pub(crate) const IBL_CUBE_SIZE: u32 = 256;
/// Number of mip levels in the studio cubemap (`256, 128, 64, 32, 16, 8, 4, 2`).
pub(crate) const IBL_MIP_COUNT: u32 = 8;
/// Highest valid mip index as `f32`, for mapping `roughness -> lod`.
pub(crate) const IBL_MAX_MIP: f32 = (IBL_MIP_COUNT - 1) as f32;
/// Resolution (width and height in texels) of the split-sum BRDF LUT.
pub(crate) const BRDF_LUT_SIZE: u32 = 128;

const IBL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const CUBE_FACE_COUNT: u32 = 6;
const DEFAULT_KEY_LIGHT_DIR: [f32; 3] = {
    let inv_len = 0.998_752_34_f32;
    [-0.80 * inv_len, 0.05 * inv_len, 0.60 * inv_len]
};

/// Uniform payload for one `(face, mip)` slice of the prefilter pass.
///
/// Layout matches `struct Uniforms` in [`PREFILTER_SHADER`] (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct PrefilterUniforms {
    /// `[dir.x, dir.y, dir.z, 0.0]` normalized direction toward the key light.
    key_light: [f32; 4],
    /// `[face_index, roughness, 0.0, 0.0]`.
    params: [f32; 4],
}

/// Shared analytic Z-up CAD studio room environment (`studio_env(dir, key_dir)`).
///
/// Consumed by both [`prefilter_shader`] (Phase 1 256×256 cubemap IBL) and
/// `gpu_gi.rs` (Phase 2 progressive path tracer) so metallic reflections and
/// path-traced studio lighting share one source of truth.
pub(crate) const STUDIO_ENV_WGSL: &str = r#"
fn z_up_right(forward: vec3<f32>) -> vec3<f32> {
    let ref_up = select(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
        abs(forward.z) < 0.95,
    );
    return normalize(cross(ref_up, forward));
}

// Softbox panel with realistic feathered border and subtle center diffusion hotspot.
fn softbox_rect(
    dir: vec3<f32>,
    center: vec3<f32>,
    right: vec3<f32>,
    up: vec3<f32>,
    half_extents: vec2<f32>,
    feather: f32,
) -> f32 {
    let fwd = dot(dir, center);
    if fwd <= 0.05 {
        return 0.0;
    }
    let px = abs(dot(dir, right)) / fwd;
    let py = abs(dot(dir, up)) / fwd;
    let lo_x = max(half_extents.x - feather, 0.0);
    let lo_y = max(half_extents.y - feather, 0.0);
    let mx = 1.0 - smoothstep(lo_x, half_extents.x + feather, px);
    let my = 1.0 - smoothstep(lo_y, half_extents.y + feather, py);
    let nx = px / max(half_extents.x, 1.0e-4);
    let ny = py / max(half_extents.y, 1.0e-4);
    // Physical scrim diffusion falloff: brighter center tapering smoothly toward frame.
    let center_boost = mix(0.76, 1.12, exp(-0.45 * (nx * nx + ny * ny)));
    return mx * my * center_boost;
}

// Analytic enclosed CAD studio room in Z-up world coordinates (+Z up).
fn studio_env(dir: vec3<f32>, key_dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let up = d.z;

    // Subtle warm/cool directional studio wall bounce aligned with key/fill axis.
    let key_align = clamp(dot(d.xy, key_dir.xy), -1.0, 1.0);
    let warm_tint = vec3<f32>(1.06, 1.01, 0.94);
    let cool_tint = vec3<f32>(0.90, 0.96, 1.08);
    let side_tint = mix(cool_tint, warm_tint, key_align * 0.5 + 0.5);

    // Dark-neutral cyclorama walls transitioning to cool ceiling (+Z) and warm sweep floor (-Z).
    let horizon = vec3<f32>(0.075, 0.080, 0.090) * side_tint;
    let ceiling = vec3<f32>(0.26, 0.28, 0.32);
    let floor_bounce = vec3<f32>(0.12, 0.114, 0.108) * mix(vec3<f32>(1.0), warm_tint, 0.45);
    let up_t = smoothstep(0.0, 0.82, max(up, 0.0));
    let down_t = smoothstep(0.0, 0.72, max(-up, 0.0));
    var color = mix(horizon, ceiling, up_t);
    color = mix(color, floor_bounce, down_t);

    // Smooth dark horizon band + soft studio sweep accent for photographic metal roll-off.
    let hz = up / 0.14;
    let horizon_band = exp(-(hz * hz));
    color = mix(color, vec3<f32>(0.032, 0.035, 0.042), horizon_band * 0.65);

    let accent_z = (up - 0.14) / 0.042;
    let horizon_accent = exp(-(accent_z * accent_z));
    color = color + vec3<f32>(0.38, 0.42, 0.50) * side_tint * (horizon_accent * 0.45);

    // Large overhead rectangular softbox panel (+Z) with wide scrim feathering.
    let overhead = softbox_rect(
        d,
        vec3<f32>(0.0, 0.0, 1.0),
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec2<f32>(0.96, 0.56),
        0.24,
    );
    color = color + vec3<f32>(1.0, 0.99, 0.97) * (overhead * 2.15);

    // Warm-neutral key softbox aligned with key_light_dir plus soft wall halo.
    let key_right = z_up_right(key_dir);
    let key_up = cross(key_dir, key_right);
    let key_panel = softbox_rect(
        d,
        key_dir,
        key_right,
        key_up,
        vec2<f32>(0.50, 0.34),
        0.18,
    );
    let key_glow = max(dot(d, key_dir), 0.0);
    let key_glow4 = key_glow * key_glow * key_glow * key_glow;
    color = color + vec3<f32>(1.0, 0.95, 0.88) * (key_panel * 3.1 + key_glow4 * 0.34);

    // Cool side fill light strip on the opposite X/Y side from key_light_dir.
    let k_xy = vec2<f32>(key_dir.x, key_dir.y);
    let k_xy_len = length(k_xy);
    let opp_xy = select(vec2<f32>(1.0, 0.0), -k_xy / max(k_xy_len, 1.0e-4), k_xy_len > 1.0e-3);
    let fill_dir = normalize(vec3<f32>(opp_xy.x, opp_xy.y, 0.24));
    let fill_right = z_up_right(fill_dir);
    let fill_up = cross(fill_dir, fill_right);
    let fill_strip = softbox_rect(
        d,
        fill_dir,
        fill_right,
        fill_up,
        vec2<f32>(0.88, 0.18),
        0.14,
    );
    color = color + vec3<f32>(0.72, 0.84, 1.0) * (fill_strip * 1.75);

    // Crisp back rim strip rotated off the fill axis and elevated for edge separation.
    let rim_xy = vec2<f32>(
        opp_xy.x * 0.42 - opp_xy.y * 0.91,
        opp_xy.x * 0.91 + opp_xy.y * 0.42,
    );
    let rim_dir = normalize(vec3<f32>(rim_xy.x, rim_xy.y, 0.50));
    let rim_right = z_up_right(rim_dir);
    let rim_up = cross(rim_dir, rim_right);
    let rim_strip = softbox_rect(
        d,
        rim_dir,
        rim_right,
        rim_up,
        vec2<f32>(0.56, 0.075),
        0.03,
    );
    color = color + vec3<f32>(0.88, 0.93, 1.0) * (rim_strip * 2.85);

    return color;
}
"#;

/// Pass 1 header: uniforms, vertex stage, cubemap face direction mapping.
const PREFILTER_HEADER_WGSL: &str = r#"
const PI: f32 = 3.14159265359;
const SAMPLE_COUNT: u32 = 64u;

struct Uniforms {
    // [dir.x, dir.y, dir.z, 0.0]
    key_light: vec4<f32>,
    // [face_index, roughness, 0.0, 0.0]
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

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
    // Top-left UV origin matching WebGPU cubemap face addressing.
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// Standard WebGPU/Vulkan cubemap face direction mapping (+X, -X, +Y, -Y, +Z, -Z).
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let a = uv.x * 2.0 - 1.0;
    let b = uv.y * 2.0 - 1.0;
    var dir = vec3<f32>(0.0, 0.0, 1.0);
    switch face {
        case 0u: { dir = vec3<f32>( 1.0,  -b,  -a); } // +X
        case 1u: { dir = vec3<f32>(-1.0,  -b,   a); } // -X
        case 2u: { dir = vec3<f32>(   a, 1.0,   b); } // +Y
        case 3u: { dir = vec3<f32>(   a,-1.0,  -b); } // -Y
        case 4u: { dir = vec3<f32>(   a,  -b, 1.0); } // +Z
        default: { dir = vec3<f32>(  -a,  -b,-1.0); } // -Z
    }
    return normalize(dir);
}
"#;

/// Pass 1 body: Hammersley GGX prefilter convolution calling `studio_env`.
const PREFILTER_BODY_WGSL: &str = r#"
fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1.0e-6));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let face = u32(round(u.params.x));
    let roughness = clamp(u.params.y, 0.0, 1.0);
    let key_dir = normalize(u.key_light.xyz);
    let n = cube_face_dir(face, in.uv);

    if roughness <= 0.001 {
        return vec4<f32>(studio_env(n, key_dir), 1.0);
    }

    let v = n;
    var prefiltered = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var i = 0u; i < SAMPLE_COUNT; i = i + 1u) {
        let xi = hammersley(i, SAMPLE_COUNT);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let ndotl = max(dot(n, l), 0.0);
        if ndotl > 0.0 {
            prefiltered = prefiltered + studio_env(l, key_dir) * ndotl;
            total_weight = total_weight + ndotl;
        }
    }

    let result = prefiltered / max(total_weight, 1.0e-5);
    return vec4<f32>(result, 1.0);
}
"#;

fn prefilter_shader() -> String {
    [PREFILTER_HEADER_WGSL, STUDIO_ENV_WGSL, PREFILTER_BODY_WGSL].concat()
}

/// Pass 2: Karis (2013) split-sum GGX BRDF integration LUT (`uv = (NdotV, roughness)`).
const BRDF_LUT_SHADER: &str = r#"
const PI: f32 = 3.14159265359;
const SAMPLE_COUNT: u32 = 64u;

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
    // Top-left UV origin matching textureSample(brdf_lut, sampler, vec2(NdotV, roughness)).
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1.0e-6));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

// IBL-specific Schlick-GGX geometry term (k = r^2 / 2, per Karis 2013).
fn geometry_schlick_ggx_ibl(ndotx: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    return ndotx / max(ndotx * (1.0 - k) + k, 1.0e-5);
}

fn geometry_smith_ibl(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, roughness: f32) -> f32 {
    let ndotv = max(dot(n, v), 0.0);
    let ndotl = max(dot(n, l), 0.0);
    return geometry_schlick_ggx_ibl(ndotv, roughness) * geometry_schlick_ggx_ibl(ndotl, roughness);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let ndotv = clamp(in.uv.x, 1.0e-4, 1.0);
    let roughness = clamp(in.uv.y, 1.0e-4, 1.0);
    let v = vec3<f32>(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);
    let n = vec3<f32>(0.0, 0.0, 1.0);

    var scale = 0.0;
    var bias = 0.0;
    for (var i = 0u; i < SAMPLE_COUNT; i = i + 1u) {
        let xi = hammersley(i, SAMPLE_COUNT);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);

        let ndotl = max(l.z, 0.0);
        let ndoth = max(h.z, 0.0);
        let vdoth = max(dot(v, h), 0.0);
        if ndotl > 0.0 {
            let g = geometry_smith_ibl(n, v, l, roughness);
            let g_vis = (g * vdoth) / max(ndoth * ndotv, 1.0e-5);
            let one_minus = max(1.0 - vdoth, 0.0);
            let one_minus2 = one_minus * one_minus;
            let fc = one_minus2 * one_minus2 * one_minus;
            scale = scale + (1.0 - fc) * g_vis;
            bias = bias + fc * g_vis;
        }
    }

    let inv_n = 1.0 / f32(SAMPLE_COUNT);
    let integrated = clamp(vec2<f32>(scale, bias) * inv_n, vec2<f32>(0.0), vec2<f32>(1.0));
    return vec4<f32>(integrated, 0.0, 1.0);
}
"#;

/// Startup-generated procedural studio cubemap and split-sum GGX BRDF LUT.
pub(crate) struct StudioIbl {
    _env_texture: wgpu::Texture,
    /// `TextureViewDimension::Cube` covering all 6 faces and [`IBL_MIP_COUNT`] mip levels.
    pub(crate) env_view: wgpu::TextureView,
    _brdf_lut_texture: wgpu::Texture,
    /// `TextureViewDimension::D2` split-sum BRDF LUT (`u = NdotV`, `v = roughness`).
    pub(crate) brdf_lut_view: wgpu::TextureView,
    /// Trilinear clamp-to-edge sampler shared by the cubemap and BRDF LUT.
    pub(crate) sampler: wgpu::Sampler,
}

impl StudioIbl {
    /// Generate the prefiltered studio cubemap and split-sum BRDF LUT in one GPU submit.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, key_light_dir: [f32; 3]) -> Self {
        let key_dir = normalize_or_default(key_light_dir);

        let env_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio-ibl-env"),
            size: wgpu::Extent3d {
                width: IBL_CUBE_SIZE,
                height: IBL_CUBE_SIZE,
                depth_or_array_layers: CUBE_FACE_COUNT,
            },
            mip_level_count: IBL_MIP_COUNT,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let env_view = env_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("studio-ibl-env-cube"),
            format: Some(IBL_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            usage: None,
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(IBL_MIP_COUNT),
            base_array_layer: 0,
            array_layer_count: Some(CUBE_FACE_COUNT),
        });

        let brdf_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio-ibl-brdf-lut"),
            size: wgpu::Extent3d {
                width: BRDF_LUT_SIZE,
                height: BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let brdf_lut_view = brdf_lut_texture.create_view(&Default::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("studio-ibl-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // One dynamic-offset uniform buffer holding all (mip, face) slots so
        // every render pass in the single encoder reads its own parameters.
        let uniform_size = std::mem::size_of::<PrefilterUniforms>();
        let align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let stride = uniform_size.next_multiple_of(align);
        let slot_count = (IBL_MIP_COUNT * CUBE_FACE_COUNT) as usize;
        let mut uniform_bytes = vec![0u8; slot_count * stride];
        for mip in 0..IBL_MIP_COUNT {
            let roughness = mip as f32 / IBL_MAX_MIP;
            for face in 0..CUBE_FACE_COUNT {
                let slot = (mip * CUBE_FACE_COUNT + face) as usize;
                let payload = PrefilterUniforms {
                    key_light: [key_dir[0], key_dir[1], key_dir[2], 0.0],
                    params: [face as f32, roughness, 0.0, 0.0],
                };
                let start = slot * stride;
                uniform_bytes[start..start + uniform_size]
                    .copy_from_slice(bytemuck::bytes_of(&payload));
            }
        }

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("studio-ibl-prefilter-uniforms"),
            size: uniform_bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, &uniform_bytes);

        let prefilter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("studio-ibl-prefilter-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: std::num::NonZeroU64::new(uniform_size as u64),
                },
                count: None,
            }],
        });

        let prefilter_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("studio-ibl-prefilter-bg"),
            layout: &prefilter_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(uniform_size as u64),
                }),
            }],
        });

        let prefilter_src = prefilter_shader();
        let prefilter_pipeline = make_fullscreen_pipeline(
            device,
            "studio-ibl-prefilter",
            &prefilter_src,
            &[Some(&prefilter_bgl)],
            IBL_FORMAT,
        );
        let brdf_lut_pipeline = make_fullscreen_pipeline(
            device,
            "studio-ibl-brdf-lut",
            BRDF_LUT_SHADER,
            &[],
            IBL_FORMAT,
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("studio-ibl-generate"),
        });

        for mip in 0..IBL_MIP_COUNT {
            for face in 0..CUBE_FACE_COUNT {
                let slice_view = env_texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("studio-ibl-env-slice"),
                    format: Some(IBL_FORMAT),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    usage: None,
                    aspect: wgpu::TextureAspect::All,
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                });
                let slot = (mip * CUBE_FACE_COUNT + face) as usize;
                let dynamic_offset = (slot * stride) as u32;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("studio-ibl-prefilter-slice"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slice_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&prefilter_pipeline);
                pass.set_bind_group(0, &prefilter_bg, &[dynamic_offset]);
                pass.draw(0..3, 0..1);
            }
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("studio-ibl-brdf-lut"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &brdf_lut_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&brdf_lut_pipeline);
            pass.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));

        Self {
            _env_texture: env_texture,
            env_view,
            _brdf_lut_texture: brdf_lut_texture,
            brdf_lut_view,
            sampler,
        }
    }

    /// Minimal 1×1×6 cubemap + 1×1 BRDF LUT placeholder for unit tests that
    /// construct `ObjectRenderer` / `PlanState` without a `wgpu::Queue`.
    pub(crate) fn dummy(device: &wgpu::Device) -> Self {
        let env_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio-ibl-dummy-cube"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: CUBE_FACE_COUNT },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let env_view = env_texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("studio-ibl-dummy-cube-view"),
            format: Some(IBL_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            usage: None,
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(CUBE_FACE_COUNT),
        });
        let brdf_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("studio-ibl-dummy-lut"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IBL_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let brdf_lut_view = brdf_lut_texture.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("studio-ibl-dummy-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        Self {
            _env_texture: env_texture,
            env_view,
            _brdf_lut_texture: brdf_lut_texture,
            brdf_lut_view,
            sampler,
        }
    }
}

fn normalize_or_default(v: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if len_sq > 1.0e-8 && len_sq.is_finite() {
        let inv = len_sq.sqrt().recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        DEFAULT_KEY_LIGHT_DIR
    }
}

fn make_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    bind_group_layouts: &[Option<&wgpu::BindGroupLayout>],
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts,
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
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    }

    /// `(forward, right (+u/+a), up (-v/-b))` matching `cube_face_dir` in [`PREFILTER_SHADER`].
    fn cube_face_basis(face: u32) -> ([f32; 3], [f32; 3], [f32; 3]) {
        match face {
            0 => ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]), // +X
            1 => ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]), // -X
            2 => ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]), // +Y
            3 => ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), // -Y
            4 => ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),  // +Z
            5 => ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // -Z
            _ => panic!("invalid cubemap face index: {face}"),
        }
    }

    /// Standard WebGPU/Vulkan cubemap lookup `(face, sc/ma, tc/ma)` for a direction vector.
    fn webgpu_cube_lookup(dir: [f32; 3]) -> (u32, f32, f32) {
        let [x, y, z] = dir;
        let ax = x.abs();
        let ay = y.abs();
        let az = z.abs();
        if ax >= ay && ax >= az {
            if x > 0.0 { (0, -z / ax, -y / ax) } else { (1, z / ax, -y / ax) }
        } else if ay >= ax && ay >= az {
            if y > 0.0 { (2, x / ay, z / ay) } else { (3, x / ay, -z / ay) }
        } else if z > 0.0 {
            (4, x / az, -y / az)
        } else {
            (5, -x / az, -y / az)
        }
    }

    #[test]
    fn ibl_resolution_constants_are_upgraded() {
        assert_eq!(IBL_CUBE_SIZE, 256);
        assert_eq!(IBL_MIP_COUNT, 8);
        assert_eq!(IBL_MAX_MIP, 7.0);
        assert_eq!(BRDF_LUT_SIZE, 128);
    }

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        let prefilter_src = prefilter_shader();
        for (name, source) in [("prefilter", prefilter_src.as_str()), ("brdf_lut", BRDF_LUT_SHADER)]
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
    fn prefilter_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<PrefilterUniforms>(), 32);
        assert_eq!(std::mem::align_of::<PrefilterUniforms>(), 4);
        assert_eq!(std::mem::size_of::<PrefilterUniforms>() % 16, 0);

        let expected = [
            ("key_light", std::mem::offset_of!(PrefilterUniforms, key_light)),
            ("params", std::mem::offset_of!(PrefilterUniforms, params)),
        ];

        let prefilter_src = prefilter_shader();
        let module = wgpu::naga::front::wgsl::parse_str(&prefilter_src)
            .unwrap_or_else(|error| panic!("prefilter shader failed to parse: {error}"));
        let global = module
            .global_variables
            .iter()
            .find(|(_, global)| global.name.as_deref() == Some("u"))
            .map(|(_, global)| global)
            .expect("prefilter shader has no `u` uniform");
        let wgpu::naga::TypeInner::Struct { members, span } = &module.types[global.ty].inner else {
            panic!("prefilter `u` is not a struct");
        };
        assert_eq!(*span as usize, std::mem::size_of::<PrefilterUniforms>());
        assert_eq!(members.len(), expected.len());
        for (member, (field, rust_offset)) in members.iter().zip(expected) {
            assert_eq!(member.name.as_deref(), Some(field));
            assert_eq!(member.offset as usize, rust_offset, "Uniforms.{field} offset");
        }
    }

    #[test]
    fn cube_face_basis_is_orthonormal() {
        let eps = 1.0e-5;
        let expected_forwards = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for (face, expected_fwd) in expected_forwards.into_iter().enumerate() {
            let face_u32 = face as u32;
            let (fwd, right, up) = cube_face_basis(face_u32);
            assert_eq!(fwd, expected_fwd, "face {face} forward axis");
            assert!((dot(fwd, fwd) - 1.0).abs() < eps, "face {face} forward unit length");
            assert!((dot(right, right) - 1.0).abs() < eps, "face {face} right unit length");
            assert!((dot(up, up) - 1.0).abs() < eps, "face {face} up unit length");
            assert!(dot(fwd, right).abs() < eps, "face {face} fwd ortho right");
            assert!(dot(fwd, up).abs() < eps, "face {face} fwd ortho up");
            assert!(dot(right, up).abs() < eps, "face {face} right ortho up");
            let handed = cross(right, up);
            assert!(
                (handed[0] - fwd[0]).abs() < eps
                    && (handed[1] - fwd[1]).abs() < eps
                    && (handed[2] - fwd[2]).abs() < eps,
                "face {face} right-handed basis (right x up == forward)"
            );

            // Verify exact round-trip with WebGPU cubemap sampling coordinates (sc/ma, tc/ma).
            for a in [-0.75_f32, -0.25, 0.0, 0.35, 0.8] {
                for b in [-0.75_f32, -0.25, 0.0, 0.35, 0.8] {
                    let dir = [
                        fwd[0] + a * right[0] - b * up[0],
                        fwd[1] + a * right[1] - b * up[1],
                        fwd[2] + a * right[2] - b * up[2],
                    ];
                    let (sample_face, sc, tc) = webgpu_cube_lookup(dir);
                    assert_eq!(sample_face, face_u32, "face {face} round-trip face for ({a}, {b})");
                    assert!((sc - a).abs() < eps, "face {face} round-trip sc for ({a}, {b})");
                    assert!((tc - b).abs() < eps, "face {face} round-trip tc for ({a}, {b})");
                }
            }
        }

        // Keep WGSL face switch arms aligned with cube_face_basis.
        let expected_arms = [
            "case 0u: { dir = vec3<f32>( 1.0,  -b,  -a); }",
            "case 1u: { dir = vec3<f32>(-1.0,  -b,   a); }",
            "case 2u: { dir = vec3<f32>(   a, 1.0,   b); }",
            "case 3u: { dir = vec3<f32>(   a,-1.0,  -b); }",
            "case 4u: { dir = vec3<f32>(   a,  -b, 1.0); }",
            "default: { dir = vec3<f32>(  -a,  -b,-1.0); }",
        ];
        let prefilter_src = prefilter_shader();
        for arm in expected_arms {
            assert!(prefilter_src.contains(arm), "prefilter shader missing face arm: {arm}");
        }
    }
}
