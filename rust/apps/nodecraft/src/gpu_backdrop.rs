//! GPU-rendered linear-light frosted backdrop blur (lifted from VOS's `ui-kit`
//! `vos-render/src/blur.rs` + `shaders.rs`).
//!
//! Single unified blur used across all panel/backdrop blur use cases:
//! 1. **13-tap Jimenez anti-aliased downsample** (`fs_downsample_srgb` on the
//!    first halving from the sRGB scene into `Rgba16Float` linear light, decoding
//!    sRGB per tap before weighting, then `fs_downsample` in linear light).
//! 2. **Hardware-bilinear separable Gaussian** (`fs_gauss`) at the smallest
//!    pyramid level, pairing adjacent taps so any radius is smooth and exact.
//! 3. **3×3 tent upsample** (`fs_upsample`) back up to level 1 in linear light,
//!    followed by a single linear-light saturation + theme glass tint + sRGB
//!    encode pass (`fs_composite`, or `fs_sharp` when radius == 0).

use std::sync::{Arc, Mutex};

use egui_wgpu::wgpu;
use solidcraft_viewport_gpu::view::{
    Frame, GpuScene, GpuTarget, Renderer, SceneSlot, clip_hatches, clip_planes,
};

// Default fallback scene dimensions (used only when external_source is None).
const WIDTH: u32 = 2048;
const HEIGHT: u32 = 2048;
/// Maximum pyramid dimension along either axis to bound VRAM on ultra-wide displays.
const MAX_PYRAMID_DIM: u32 = 4096;
pub const INNER_UV_MIN: [f32; 2] = [0.0, 0.0];
pub const INNER_UV_MAX: [f32; 2] = [1.0, 1.0];

/// Maximum number of pyramid halvings (1/32 of the working backdrop size).
pub const BLUR_MAX_LEVELS: usize = 5;
/// Dynamic-offset stride per blur pass (meets wgpu's 256-byte uniform alignment).
const BLUR_SLOT: usize = 256;
/// Maximum passes in one blur chain: 5 downs + 2 gauss + 4 ups + 1 composite = 12 <= 16.
const BLUR_MAX_STEPS: usize = 16;

/// Subtle linear-light saturation boost for frosted glass, matching VOS / macOS.
const GLASS_SATURATION: f32 = 1.10;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurUniform {
    /// `[crop_x, crop_y, crop_w, crop_h]` in source UV space.
    crop: [f32; 4],
    /// `[dir_x, dir_y, sigma_texels, saturation]` for Gaussian / composite passes.
    gauss: [f32; 4],
    /// `[linear_r, linear_g, linear_b, alpha]` theme glass tint in linear light.
    tint: [f32; 4],
}

const SHADER: &str = r#"
struct BlurUniform {
  // (crop_x, crop_y, crop_w, crop_h) in source UV space
  crop: vec4<f32>,
  // (dir_x, dir_y, sigma_texels, saturation)
  gauss: vec4<f32>,
  // (linear_r, linear_g, linear_b, alpha)
  tint: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> u: BlurUniform;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let x = f32((vid & 1u) << 2u) - 1.0;
  let y = f32((vid & 2u) << 1u) - 1.0;
  var out: VsOut;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

fn decode_srgb(c: vec3<f32>) -> vec3<f32> {
  return select(c / 12.92, pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c > vec3<f32>(0.04045));
}

fn encode_srgb(c: vec3<f32>) -> vec3<f32> {
  let clamped = max(c, vec3<f32>(0.0));
  return select(clamped * 12.92, 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - 0.055, clamped > vec3<f32>(0.0031308));
}

// Sample `o` input texels from `c`, strictly clamped inside the valid crop rect.
fn tap(c: vec2<f32>, o: vec2<f32>) -> vec4<f32> {
  let texel = 1.0 / vec2<f32>(textureDimensions(src_tex));
  let half_t = texel * 0.5;
  let lo = u.crop.xy + half_t;
  let hi = u.crop.xy + u.crop.zw - half_t;
  let p = clamp(c + o * texel, lo, hi);
  return textureSampleLevel(src_tex, src_sampler, p, 0.0);
}

fn tap_srgb_linear(c: vec2<f32>, o: vec2<f32>) -> vec3<f32> {
  return decode_srgb(tap(c, o).rgb);
}

// First halving from the sRGB-encoded scene into linear light: 13-tap Jimenez
// anti-aliased downsample (five overlapping 4x4 boxes), decoding sRGB per tap
// before weighting so highlights preserve linear-light energy and 1 px edges do
// not shimmer.
@fragment
fn fs_downsample_srgb(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  let inner = tap_srgb_linear(c, vec2<f32>(-1.0, -1.0)) + tap_srgb_linear(c, vec2<f32>(1.0, -1.0))
            + tap_srgb_linear(c, vec2<f32>(-1.0,  1.0)) + tap_srgb_linear(c, vec2<f32>(1.0,  1.0));
  let corners = tap_srgb_linear(c, vec2<f32>(-2.0, -2.0)) + tap_srgb_linear(c, vec2<f32>(2.0, -2.0))
              + tap_srgb_linear(c, vec2<f32>(-2.0,  2.0)) + tap_srgb_linear(c, vec2<f32>(2.0,  2.0));
  let edges = tap_srgb_linear(c, vec2<f32>(0.0, -2.0)) + tap_srgb_linear(c, vec2<f32>(-2.0, 0.0))
            + tap_srgb_linear(c, vec2<f32>(2.0,  0.0)) + tap_srgb_linear(c, vec2<f32>( 0.0, 2.0));
  let rgb = inner * 0.125 + corners * 0.03125 + edges * 0.0625 + tap_srgb_linear(c, vec2<f32>(0.0)) * 0.125;
  return vec4<f32>(rgb, 1.0);
}

// Subsequent halvings in linear Rgba16Float: exact 13-tap Jimenez downsample.
@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  let inner = tap(c, vec2<f32>(-1.0, -1.0)) + tap(c, vec2<f32>(1.0, -1.0))
            + tap(c, vec2<f32>(-1.0,  1.0)) + tap(c, vec2<f32>(1.0,  1.0));
  let corners = tap(c, vec2<f32>(-2.0, -2.0)) + tap(c, vec2<f32>(2.0, -2.0))
              + tap(c, vec2<f32>(-2.0,  2.0)) + tap(c, vec2<f32>(2.0,  2.0));
  let edges = tap(c, vec2<f32>(0.0, -2.0)) + tap(c, vec2<f32>(-2.0, 0.0))
            + tap(c, vec2<f32>(2.0,  0.0)) + tap(c, vec2<f32>( 0.0, 2.0));
  return inner * 0.125 + corners * 0.03125 + edges * 0.0625 + tap(c, vec2<f32>(0.0)) * 0.125;
}

// Separable Gaussian in linear light, pairing two texels per hardware bilinear tap.
@fragment
fn fs_gauss(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  let sigma = u.gauss.z;
  if (sigma < 0.05) {
    return tap(c, vec2<f32>(0.0));
  }
  let dir = u.gauss.xy;
  let reach = i32(ceil(sigma * 3.0));
  let k = -0.5 / (sigma * sigma);
  var sum = tap(c, vec2<f32>(0.0));
  var total = 1.0;
  for (var i = 1; i <= reach; i += 2) {
    let w1 = exp(f32(i * i) * k);
    let w2 = exp(f32((i + 1) * (i + 1)) * k);
    let w = w1 + w2;
    let off = (f32(i) * w1 + f32(i + 1) * w2) / w;
    sum += (tap(c, dir * off) + tap(c, -dir * off)) * w;
    total += 2.0 * w;
  }
  return sum / total;
}

// Doubling in linear light: smooth 3x3 tent filter (no blocks, no diamond pattern).
@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  var sum = tap(c, vec2<f32>(0.0)) * 4.0;
  sum += (tap(c, vec2<f32>(-1.0, 0.0)) + tap(c, vec2<f32>(1.0, 0.0))
        + tap(c, vec2<f32>(0.0, -1.0)) + tap(c, vec2<f32>(0.0, 1.0))) * 2.0;
  sum += tap(c, vec2<f32>(-1.0, -1.0)) + tap(c, vec2<f32>(1.0, -1.0))
       + tap(c, vec2<f32>(-1.0,  1.0)) + tap(c, vec2<f32>(1.0,  1.0));
  return sum * (1.0 / 16.0);
}

fn finish_glass(linear_rgb: vec3<f32>) -> vec4<f32> {
  // Subtle linear-light saturation preservation (BT.709 linear luma weights).
  let luma = dot(linear_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
  let sat = max(u.gauss.w, 0.0);
  let boosted = max(mix(vec3<f32>(luma), linear_rgb, sat), vec3<f32>(0.0));
  // Composite the theme's glass tint in linear light.
  let ta = u.tint.a;
  let composited = u.tint.rgb * ta + boosted * (1.0 - ta);
  return vec4<f32>(encode_srgb(composited), 1.0);
}

// Final composite from the linear-light level-1 pyramid result into the display target.
@fragment
fn fs_composite(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  return finish_glass(tap(c, vec2<f32>(0.0)).rgb);
}

// Zero-blur sharp copy through the exact same linear-light glass tint.
@fragment
fn fs_sharp(in: VsOut) -> @location(0) vec4<f32> {
  let c = u.crop.xy + in.uv * u.crop.zw;
  return finish_glass(tap_srgb_linear(c, vec2<f32>(0.0)));
}
"#;

/// Plan the pyramid depth and residual Gaussian sigma (in texels of the smallest
/// level) for a blur of `radius_pt` points at `backing_scale`, matching VOS's
/// `blur_plan`.
pub(crate) fn blur_plan(radius_pt: f32, backing_scale: f32) -> (usize, f32) {
    let sigma_px = (radius_pt * backing_scale.max(1.0)).max(0.0);
    // Halve until the Gaussian needs at most ~6 texels of sigma.
    let levels =
        (sigma_px / 6.0).max(1.0).log2().ceil().clamp(1.0, BLUR_MAX_LEVELS as f32) as usize;
    let at_level = sigma_px / (1u32 << levels) as f32;
    // The 13-tap downsample and 3x3 tent upsample contribute ~0.8 texels of sigma.
    let residual = (at_level * at_level - 0.64).max(0.0).sqrt();
    (levels, residual)
}

/// Compute isotropic pyramid level sizes `(w, h)` for `k = 1..=BLUR_MAX_LEVELS`
/// from the actual cropped backdrop size in physical pixels. Matching the
/// backdrop's screen aspect ratio guarantees 1:1 square texels so horizontal
/// and vertical blur radii are identical.
pub(crate) fn pyramid_level_sizes(width_px: u32, height_px: u32) -> [(u32, u32); BLUR_MAX_LEVELS] {
    let w0 = width_px.clamp(2, MAX_PYRAMID_DIM);
    let h0 = height_px.clamp(2, MAX_PYRAMID_DIM);
    std::array::from_fn(|i| {
        let shift = (i + 1) as u32;
        (w0.div_ceil(1 << shift).max(1), h0.div_ceil(1 << shift).max(1))
    })
}

fn srgb_to_linear(v: u8) -> f32 {
    let c = f32::from(v) / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

struct PyramidLevel {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    _tmp_tex: wgpu::Texture,
    tmp_view: wgpu::TextureView,
    view_bg: wgpu::BindGroup,
    tmp_bg: wgpu::BindGroup,
}

#[allow(dead_code)] // GPU resources are retained for their lifetime.
pub struct BackdropRenderer {
    renderer: Renderer,
    slot: SceneSlot,
    _scene: wgpu::Texture,
    scene_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    linear_format: wgpu::TextureFormat,
    pyramid_size: (u32, u32),
    levels: Vec<PyramidLevel>,
    _final_texture: wgpu::Texture,
    final_view: wgpu::TextureView,
    down_srgb: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    gauss: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
    sharp: wgpu::RenderPipeline,
    bind_scene: wgpu::BindGroup,
    external_bind: Option<(wgpu::TextureView, wgpu::BindGroup)>,
    params: wgpu::Buffer,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    texture_id: egui::TextureId,
}

fn make_texture(
    device: &wgpu::Device,
    label: &str,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

impl BackdropRenderer {
    pub fn install(rs: &egui_wgpu::RenderState) -> Arc<Mutex<Self>> {
        // Linear-light Rgba16Float working format for every pyramid level and
        // Gaussian pass, falling back to Rgba8Unorm only if unsupported.
        let force_rgba8 = std::env::var_os("NODECRAFT_FORCE_RGBA8").is_some();
        let float_features =
            rs.adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let linear = if !force_rgba8
            && float_features.flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)
            && float_features.allowed_usages.contains(
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            ) {
            wgpu::TextureFormat::Rgba16Float
        } else {
            eprintln!("node backdrop: Rgba16Float unsupported, falling back to Rgba8Unorm");
            wgpu::TextureFormat::Rgba8Unorm
        };
        let display = linear;
        let scene_format = wgpu::TextureFormat::Rgba8Unorm;
        let depth = solidcraft_viewport_gpu::depth_format(&rs.device, true);

        let (scene, scene_view) =
            make_texture(&rs.device, "node-backdrop-scene", scene_format, WIDTH, HEIGHT);
        let depth_texture = rs.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("node-backdrop-depth"),
            size: wgpu::Extent3d { width: WIDTH, height: HEIGHT, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&Default::default());
        let (_final_texture, final_view) =
            make_texture(&rs.device, "node-backdrop-final", display, WIDTH, HEIGHT);

        let target = GpuTarget {
            format: scene_format,
            depth: Some(depth),
            samples: 1,
            tess: false,
            oit: false,
            edges: false,
        };
        let renderer = Renderer::with_window_target(&rs.device, target, target, None);

        let params = rs.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("node-backdrop-blur-uniforms"),
            size: (BLUR_MAX_STEPS * BLUR_SLOT) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = rs.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("node-backdrop-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bgl = rs.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("node-backdrop-bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<BlurUniform>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });
        let make_bg = |view: &wgpu::TextureView| {
            rs.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("node-backdrop-step-bg"),
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params,
                            offset: 0,
                            size: wgpu::BufferSize::new(std::mem::size_of::<BlurUniform>() as u64),
                        }),
                    },
                ],
            })
        };

        let mut levels = Vec::with_capacity(BLUR_MAX_LEVELS);
        for (w, h) in pyramid_level_sizes(WIDTH, HEIGHT) {
            let (tex, view) = make_texture(&rs.device, "node-backdrop-level", linear, w, h);
            let (tmp_tex, tmp_view) =
                make_texture(&rs.device, "node-backdrop-level-tmp", linear, w, h);
            let view_bg = make_bg(&view);
            let tmp_bg = make_bg(&tmp_view);
            levels.push(PyramidLevel {
                _tex: tex,
                view,
                _tmp_tex: tmp_tex,
                tmp_view,
                view_bg,
                tmp_bg,
            });
        }
        let bind_scene = make_bg(&scene_view);

        let module = rs.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("node-backdrop-vos-linear-blur"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = rs.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("node-backdrop-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, label: &str, format: wgpu::TextureFormat| {
            rs.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(entry),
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
        };

        let down_srgb = pipeline("fs_downsample_srgb", "node-backdrop-down-srgb", linear);
        let down = pipeline("fs_downsample", "node-backdrop-down", linear);
        let gauss = pipeline("fs_gauss", "node-backdrop-gauss", linear);
        let up = pipeline("fs_upsample", "node-backdrop-up", linear);
        let composite = pipeline("fs_composite", "node-backdrop-composite", display);
        let sharp = pipeline("fs_sharp", "node-backdrop-sharp", display);

        let texture_id = {
            let mut egui = rs.renderer.write();
            egui.register_native_texture(&rs.device, &final_view, wgpu::FilterMode::Linear)
        };

        Arc::new(Mutex::new(Self {
            renderer,
            slot: Arc::new(Mutex::new(None)),
            _scene: scene,
            scene_view,
            depth_view,
            linear_format: linear,
            pyramid_size: (WIDTH, HEIGHT),
            levels,
            _final_texture,
            final_view,
            down_srgb,
            down,
            gauss,
            up,
            composite,
            sharp,
            bind_scene,
            external_bind: None,
            params,
            bgl,
            sampler,
            texture_id,
        }))
    }

    pub fn set_scene(&mut self, scene: GpuScene) {
        if let Ok(mut slot) = self.slot.lock() {
            *slot = Some(scene);
        }
    }

    pub fn texture_id(&self) -> egui::TextureId {
        self.texture_id
    }

    fn bind_source(&self, device: &wgpu::Device, view: &wgpu::TextureView) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("node-backdrop-external-bind"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<BlurUniform>() as u64),
                    }),
                },
            ],
        })
    }

    fn ensure_pyramid(&mut self, device: &wgpu::Device, width_px: u32, height_px: u32) {
        let target = (width_px.clamp(2, MAX_PYRAMID_DIM), height_px.clamp(2, MAX_PYRAMID_DIM));
        if self.pyramid_size == target && self.levels.len() == BLUR_MAX_LEVELS {
            return;
        }
        let mut levels = Vec::with_capacity(BLUR_MAX_LEVELS);
        for (w, h) in pyramid_level_sizes(target.0, target.1) {
            let (tex, view) = make_texture(device, "node-backdrop-level", self.linear_format, w, h);
            let (tmp_tex, tmp_view) =
                make_texture(device, "node-backdrop-level-tmp", self.linear_format, w, h);
            let view_bg = self.bind_source(device, &view);
            let tmp_bg = self.bind_source(device, &tmp_view);
            levels.push(PyramidLevel {
                _tex: tex,
                view,
                _tmp_tex: tmp_tex,
                tmp_view,
                view_bg,
                tmp_bg,
            });
        }
        self.levels = levels;
        self.pyramid_size = target;
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
        view_proj: [[f32; 4]; 4],
        blur_scale: [f32; 4],
        external_source: Option<(&wgpu::TextureView, [f32; 4])>,
        mut profiler: Option<&mut crate::gpu_profiler::GpuProfilerSlot>,
    ) {
        let theme = crate::theme::get();
        let glass = theme.blur_tint;
        let tint = [
            srgb_to_linear(glass[0]),
            srgb_to_linear(glass[1]),
            srgb_to_linear(glass[2]),
            f32::from(glass[3]) / 255.0,
        ];
        let source_crop = external_source.map_or([0.0, 0.0, 1.0, 1.0], |(_, crop)| crop);
        let full_crop = [0.0, 0.0, 1.0, 1.0];
        let radius_pt = blur_scale[0].max(0.0);
        let backing_scale = blur_scale[1].max(1.0);
        let target_w = if blur_scale[2] >= 2.0 { blur_scale[2].round() as u32 } else { WIDTH };
        let target_h = if blur_scale[3] >= 2.0 { blur_scale[3].round() as u32 } else { HEIGHT };
        self.ensure_pyramid(device, target_w, target_h);

        let backdrop = Frame {
            product: false,
            preview_bounds: None,
            moving: None,
            motions: Default::default(),
            ground: None,
            product_lights: None,
            upload_error: None,
            clouds: Vec::new(),
            key: frame.key,
            turned_depth: None,
            slot: self.slot.clone(),
            sketch_key: 0,
            sketch_slot: Arc::new(Mutex::new(None)),
            hl_key: 0,
            hl_slot: Arc::new(Mutex::new(None)),
            pv_key: 0,
            pv_slot: Arc::new(Mutex::new(None)),
            pv_hide: false,
            view_proj,
            back: frame.back,
            size_px: [WIDTH as f32, HEIGHT as f32],
            clip: clip_planes(&[]),
            clip_hatch: clip_hatches(&[]),
            cap: [0.0; 4],
            images: Vec::new(),
            analysis: [0.0; 8],
            analysis_colors: [0.0; 36],
            access: None,
            outline: false,
            eye: frame.eye,
            ao_radius: 0.0,
            ao_samples: solidcraft_viewport_gpu::view::AO_SAMPLES,
            edge_px: solidcraft_viewport_gpu::view::EDGE_PX,
            occlusion: false,
            selection_all: false,
            hover_body: None,
            ssaa: 1.0,
            hover_tint: [0.0; 3],
            selection_tint: [0.0; 3],
            hatch: Default::default(),
            sky: [0.0, 1.0, 0.0, 0.0],
        };
        if let Some((view, _)) = external_source
            && self.external_bind.as_ref().is_none_or(|(cached, _)| cached != view)
        {
            let bind = self.bind_source(device, view);
            self.external_bind = Some((view.clone(), bind));
        }
        if external_source.is_none() {
            self.renderer.prepare(device, queue, encoder, &backdrop);
            crate::gpu_profiler::render_pass(
                profiler.as_deref_mut(),
                crate::gpu_profiler::pass::BACKDROP_SCENE,
                encoder,
                wgpu::RenderPassDescriptor {
                    label: Some(crate::gpu_profiler::pass::BACKDROP_SCENE),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.scene_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 28.0 / 255.0,
                                g: 28.0 / 255.0,
                                b: 30.0 / 255.0,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                },
                |pass| {
                    self.renderer.paint(&backdrop, pass, [0.0, 0.0, WIDTH as f32, HEIGHT as f32]);
                },
            );
        }

        let run_step =
            |encoder: &mut wgpu::CommandEncoder,
             view: &wgpu::TextureView,
             pipeline: &wgpu::RenderPipeline,
             bind: &wgpu::BindGroup,
             slot: usize,
             label: &'static str,
             profiler: Option<&mut crate::gpu_profiler::GpuProfilerSlot>| {
                let offset = (slot * BLUR_SLOT) as u32;
                let desc = wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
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
                };
                if let Some(slot_prof) = profiler {
                    crate::gpu_profiler::render_pass(
                        Some(slot_prof),
                        label,
                        encoder,
                        desc,
                        |pass| {
                            pass.set_pipeline(pipeline);
                            pass.set_bind_group(0, bind, &[offset]);
                            pass.draw(0..3, 0..1);
                        },
                    );
                } else {
                    let mut pass = encoder.begin_render_pass(&desc);
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind, &[offset]);
                    pass.draw(0..3, 0..1);
                }
            };

        let bind_scene = if external_source.is_some() {
            self.external_bind.as_ref().map_or(&self.bind_scene, |(_, bind)| bind)
        } else {
            &self.bind_scene
        };
        if radius_pt <= f32::EPSILON {
            let u =
                BlurUniform { crop: source_crop, gauss: [0.0, 0.0, 0.0, GLASS_SATURATION], tint };
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&u));
            run_step(
                encoder,
                &self.final_view,
                &self.sharp,
                bind_scene,
                0,
                crate::gpu_profiler::pass::BACKDROP_SHARP,
                profiler.as_deref_mut(),
            );
            return;
        }

        // Plan the linear-light pyramid depth and residual Gaussian sigma (VOS blur).
        let (levels, sigma) = blur_plan(radius_pt, backing_scale);
        let mut uniform_bytes = vec![0u8; BLUR_MAX_STEPS * BLUR_SLOT];
        let mut next_slot = 0usize;
        let mut push_uniform = |u: BlurUniform| -> usize {
            let slot = next_slot;
            next_slot += 1;
            let at = slot * BLUR_SLOT;
            uniform_bytes[at..at + std::mem::size_of::<BlurUniform>()]
                .copy_from_slice(bytemuck::bytes_of(&u));
            slot
        };

        // 1. Downsample chain: sRGB scene -> level 1 (linear), then k = 2..=levels.
        let down_srgb_slot = push_uniform(BlurUniform { crop: source_crop, gauss: [0.0; 4], tint });
        let mut down_slots = Vec::with_capacity(levels.saturating_sub(1));
        for _ in 1..levels {
            down_slots.push(push_uniform(BlurUniform { crop: full_crop, gauss: [0.0; 4], tint }));
        }
        // 2. Separable hardware-bilinear Gaussian at the smallest level.
        let gauss_h_slot =
            push_uniform(BlurUniform { crop: full_crop, gauss: [1.0, 0.0, sigma, 0.0], tint });
        let gauss_v_slot =
            push_uniform(BlurUniform { crop: full_crop, gauss: [0.0, 1.0, sigma, 0.0], tint });
        // 3. 3x3 tent upsample back to level 1.
        let mut up_slots = Vec::with_capacity(levels.saturating_sub(1));
        for _ in 1..levels {
            up_slots.push(push_uniform(BlurUniform { crop: full_crop, gauss: [0.0; 4], tint }));
        }
        // 4. Final linear-light glass composite into the display texture.
        let composite_slot = push_uniform(BlurUniform {
            crop: full_crop,
            gauss: [0.0, 0.0, 0.0, GLASS_SATURATION],
            tint,
        });
        debug_assert!(next_slot <= BLUR_MAX_STEPS);
        queue.write_buffer(&self.params, 0, &uniform_bytes[..next_slot * BLUR_SLOT]);

        // Execute Stage 1: 13-tap Jimenez downsamples.
        run_step(
            encoder,
            &self.levels[0].view,
            &self.down_srgb,
            bind_scene,
            down_srgb_slot,
            "node-backdrop-down-srgb",
            None,
        );
        for (idx, &slot) in down_slots.iter().enumerate() {
            let src_idx = idx;
            let dst_idx = idx + 1;
            run_step(
                encoder,
                &self.levels[dst_idx].view,
                &self.down,
                &self.levels[src_idx].view_bg,
                slot,
                "node-backdrop-down",
                None,
            );
        }

        // Execute Stage 2: separable linear-light Gaussian at the smallest level.
        let low = levels - 1;
        run_step(
            encoder,
            &self.levels[low].tmp_view,
            &self.gauss,
            &self.levels[low].view_bg,
            gauss_h_slot,
            crate::gpu_profiler::pass::BACKDROP_BLUR_H,
            profiler.as_deref_mut(),
        );
        run_step(
            encoder,
            &self.levels[low].view,
            &self.gauss,
            &self.levels[low].tmp_bg,
            gauss_v_slot,
            crate::gpu_profiler::pass::BACKDROP_BLUR_V,
            profiler.as_deref_mut(),
        );

        // Execute Stage 3: 3x3 tent upsamples back up to level 1.
        for (idx, &slot) in up_slots.iter().enumerate() {
            let src_idx = low - idx;
            let dst_idx = src_idx - 1;
            run_step(
                encoder,
                &self.levels[dst_idx].view,
                &self.up,
                &self.levels[src_idx].view_bg,
                slot,
                "node-backdrop-up",
                None,
            );
        }

        // Execute Stage 4: linear-light saturation + theme glass tint + sRGB encode.
        run_step(
            encoder,
            &self.final_view,
            &self.composite,
            &self.levels[0].view_bg,
            composite_slot,
            crate::gpu_profiler::pass::BACKDROP_BLUR_FINAL,
            profiler.as_deref_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_plan_matches_vos_pyramid_and_sigma_math() {
        // Small radius: 1 level, residual sigma smoothly clamped >= 0.
        let (l1, s1) = blur_plan(1.0, 1.0);
        assert_eq!(l1, 1);
        assert!(s1 >= 0.0);

        // Default 18 pt @ 2x Retina: sigma_px = 36 -> 3 halvings (1/8 res),
        // at_level = 4.5 -> residual = sqrt(4.5^2 - 0.64) ~= 4.428.
        let (l18, s18) = blur_plan(18.0, 2.0);
        assert_eq!(l18, 3);
        assert!((s18 - (4.5_f32 * 4.5 - 0.64).sqrt()).abs() < 1.0e-4);

        // Very large radius clamps at BLUR_MAX_LEVELS and carries the rest in sigma.
        let (l_max, s_max) = blur_plan(128.0, 2.0);
        assert_eq!(l_max, BLUR_MAX_LEVELS);
        assert!(s_max > 6.0);
    }

    #[test]
    fn shader_uses_only_vos_linear_light_blur_entry_points() {
        for entry in [
            "fn vs_main",
            "fn fs_downsample_srgb",
            "fn fs_downsample",
            "fn fs_gauss",
            "fn fs_upsample",
            "fn fs_composite",
            "fn fs_sharp",
        ] {
            assert!(SHADER.contains(entry), "missing entry point {entry}");
        }
        // Ensure no legacy Kawase or quarter-res Gaussian entry points remain.
        for legacy in ["fn up_gamma", "fn low_gamma", "fn mix_gamma", "fn gaussian_h_frag"] {
            assert!(!SHADER.contains(legacy), "legacy blur {legacy} must not remain");
        }
    }

    #[test]
    fn pyramid_level_sizes_preserve_screen_aspect_ratio() {
        // Landscape backdrop covering left + right glass panels (e.g. 2850x1700).
        let (w_px, h_px) = (2850_u32, 1700_u32);
        let expected_aspect = w_px as f32 / h_px as f32;
        let sizes = pyramid_level_sizes(w_px, h_px);
        assert_eq!(sizes[0], (1425, 850));
        for (idx, (w, h)) in sizes.into_iter().enumerate() {
            let aspect = w as f32 / h as f32;
            let rel_err = (aspect - expected_aspect).abs() / expected_aspect;
            assert!(
                rel_err < 0.03,
                "level {} size ({w}x{h}) aspect {aspect:.3} drifted from screen aspect {expected_aspect:.3}",
                idx + 1
            );
        }
    }
}
