//! Stencil-capped section / clipping plane renderer for NodeCraft's wgpu 3D viewport.
//!
//! Renders solid cross-section caps in two stages inside the main scene render pass
//! (using a depth-stencil attachment such as `Depth24PlusStencil8` or `Depth32FloatStencil8`):
//!
//! 1. **Stencil mask pass** ([`SectionCapRenderer::begin_stencil_mask`]): draws the
//!    clipped scene geometry with color writes disabled, depth writes disabled,
//!    `depth_compare: Always`, and `cull_mode: None`. Front faces decrement-wrap and
//!    back faces increment-wrap the stencil buffer, leaving a non-zero winding count
//!    strictly on pixels sliced open by the section plane.
//! 2. **Section cap fill pass** ([`SectionCapRenderer::paint_cap`]): draws a single
//!    6-vertex world-space quad spanning the cut plane cross-section where
//!    `stencil != 0`, shading a matte CAD cut surface with world-space 45° hatching
//!    while resetting the stencil buffer back to `0`.

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;
use solidcraft_viewport_gpu::view::depth_compare;

use crate::gpu_plan::plan_vertex_layout;
use crate::gpu_viewport::object_instance_layout;

/// Fractional inset applied to `t ∈ [0, 1]` so cutting at either extreme still
/// intersects solid geometry instead of grazing a coplanar boundary face.
const PLANE_INSET_FRAC: f64 = 1.0e-3;

/// Cross-section padding factor for the world-space cap quad so it covers the
/// entire sliced silhouette with margin.
const CAP_QUAD_PADDING: f64 = 1.35;

/// Minimum bounding-box extent per axis accepted as non-degenerate.
const MIN_EXTENT: f64 = 1.0e-9;

/// World-space clipping plane equation and covering cap quad frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SectionPlaneSpec {
    /// Plane equation `[nx, ny, nz, d]`. Fragments with
    /// `dot(world, plane.xyz) + plane.w > 0.0` are clipped (discarded).
    pub(crate) plane: [f32; 4],
    /// World-space center of the section cap quad (`w = 1.0`).
    pub(crate) quad_center: [f32; 4],
    /// Half-extent U vector lying in the section plane (`w = 0.0`).
    pub(crate) quad_u: [f32; 4],
    /// Half-extent V vector lying in the section plane (`w = 0.0`).
    pub(crate) quad_v: [f32; 4],
}

/// Build an axis-aligned [`SectionPlaneSpec`] from world-space bounding-box limits.
///
/// - `axis`: `0 = X`, `1 = Y`, `2 = Z`.
/// - `t`: normalized cut position clamped to `[0.0, 1.0]` with a small inset from
///   `min[axis]` and `max[axis]`.
/// - `flip`: reverses the plane normal so the opposite half-space is kept.
///
/// Returns `None` when `axis > 2`, any input is non-finite, or the bounds are
/// inverted or degenerate.
pub(crate) fn section_plane_from_bounds(
    min: [f64; 3],
    max: [f64; 3],
    axis: u8,
    t: f32,
    flip: bool,
) -> Option<SectionPlaneSpec> {
    if axis > 2 || !t.is_finite() {
        return None;
    }
    if !min.iter().chain(max.iter()).all(|v| v.is_finite()) {
        return None;
    }

    let extent = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    if extent.iter().any(|&e| e <= MIN_EXTENT) {
        return None;
    }

    let ax = axis as usize;
    let (u_ax, v_ax) = match ax {
        0 => (1, 2),
        1 => (2, 0),
        _ => (0, 1),
    };

    let t_clamped = f64::from(t.clamp(0.0, 1.0));
    let t_inset = PLANE_INSET_FRAC + t_clamped * (1.0 - 2.0 * PLANE_INSET_FRAC);
    let cut = min[ax] + extent[ax] * t_inset;

    let sign = if flip { -1.0 } else { 1.0 };
    let mut plane = [0.0f64; 4];
    plane[ax] = sign;
    plane[3] = -sign * cut;

    let mut center =
        [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2]), 1.0];
    center[ax] = cut;

    let half_u = 0.5 * extent[u_ax] * CAP_QUAD_PADDING;
    let half_v = 0.5 * extent[v_ax] * CAP_QUAD_PADDING;

    let mut quad_u = [0.0f64; 4];
    quad_u[u_ax] = sign * half_u;
    let mut quad_v = [0.0f64; 4];
    quad_v[v_ax] = half_v;

    let spec = SectionPlaneSpec {
        plane: plane.map(|v| v as f32),
        quad_center: center.map(|v| v as f32),
        quad_u: quad_u.map(|v| v as f32),
        quad_v: quad_v.map(|v| v as f32),
    };

    let all_finite = spec
        .plane
        .iter()
        .chain(spec.quad_center.iter())
        .chain(spec.quad_u.iter())
        .chain(spec.quad_v.iter())
        .all(|v| v.is_finite());
    all_finite.then_some(spec)
}

/// Uniform buffer for the stencil mask pass.
///
/// Matches `struct StencilUniforms` in [`SECTION_STENCIL_SHADER`] (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SectionStencilUniforms {
    /// Combined view-projection matrix (world -> clip), column-major.
    pub(crate) view_proj: [[f32; 4]; 4],
    /// Extra transform applied on top of each instance model matrix, column-major.
    pub(crate) extra_model: [[f32; 4]; 4],
    /// Clipping plane equation `[nx, ny, nz, d]`; `dot(world, xyz) + w > 0.0` discards.
    pub(crate) clip_plane: [f32; 4],
}

/// Uniform buffer for the section cap fill pass.
///
/// Matches `struct CapUniforms` in [`SECTION_CAP_SHADER`] (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SectionCapUniforms {
    /// Combined view-projection matrix (world -> clip), column-major.
    pub(crate) view_proj: [[f32; 4]; 4],
    /// World-space center of the cap quad.
    pub(crate) quad_center: [f32; 4],
    /// Half-extent U vector in the cap plane.
    pub(crate) quad_u: [f32; 4],
    /// Half-extent V vector in the cap plane.
    pub(crate) quad_v: [f32; 4],
    /// Base RGBA color of the matte section-cut surface.
    pub(crate) cap_color: [f32; 4],
}

/// Two-sided stencil-count shader sharing the plan vertex and instance layouts.
const SECTION_STENCIL_SHADER: &str = r#"
struct StencilUniforms {
    view_proj: mat4x4<f32>,
    extra_model: mat4x4<f32>,
    clip_plane: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: StencilUniforms;

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs(in: VsIn) -> VsOut {
    let model = u.extra_model * mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let world = (model * vec4<f32>(in.position, 1.0)).xyz;
    var out: VsOut;
    out.position = u.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    if dot(in.world, u.clip_plane.xyz) + u.clip_plane.w > 0.0 {
        discard;
    }
    return vec4<f32>(0.0);
}
"#;

/// Section cap quad shader with matte shading and anti-aliased 45° world-space hatching.
const SECTION_CAP_SHADER: &str = r#"
struct CapUniforms {
    view_proj: mat4x4<f32>,
    quad_center: vec4<f32>,
    quad_u: vec4<f32>,
    quad_v: vec4<f32>,
    cap_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CapUniforms;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs(@builtin(vertex_index) index: u32) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let c = corners[index];
    let world = u.quad_center.xyz + u.quad_u.xyz * c.x + u.quad_v.xyz * c.y;
    var out: VsOut;
    out.position = u.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    return out;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let u_len = length(u.quad_u.xyz);
    let v_len = length(u.quad_v.xyz);
    let u_dir = select(vec3<f32>(1.0, 0.0, 0.0), u.quad_u.xyz / u_len, u_len > 1.0e-6);
    let v_dir = select(vec3<f32>(0.0, 1.0, 0.0), u.quad_v.xyz / v_len, v_len > 1.0e-6);

    let local = in.world - u.quad_center.xyz;
    let pu = dot(local, u_dir);
    let pv = dot(local, v_dir);

    // Fine 45-degree world-space engineering hatching with fwidth anti-aliasing.
    let diag = (pu + pv) * 0.70710678;
    let span = max(u_len, v_len);
    let pitch = max(span * 0.024, 1.0e-4);
    let coord = diag / pitch;
    let dist = abs(fract(coord + 0.5) - 0.5);
    let aa = max(fwidth(coord), 1.0e-4);
    let line_half_width = 0.055;
    let fade = 1.0 - smoothstep(0.22, 0.48, aa);
    let hatch = (1.0 - smoothstep(line_half_width - aa, line_half_width + aa, dist)) * fade;

    let hatch_rgb = u.cap_color.rgb * 0.68;
    let rgb = mix(u.cap_color.rgb, hatch_rgb, hatch * 0.72);
    return vec4<f32>(rgb, 1.0);
}
"#;

/// Renders stencil-masked solid cross-section caps inside the main scene render pass.
pub(crate) struct SectionCapRenderer {
    stencil_uniforms: wgpu::Buffer,
    stencil_bind_group: wgpu::BindGroup,
    stencil_pipeline: wgpu::RenderPipeline,
    cap_uniforms: wgpu::Buffer,
    cap_bind_group: wgpu::BindGroup,
    cap_pipeline: wgpu::RenderPipeline,
}

impl SectionCapRenderer {
    /// Create the stencil-mask and cap-fill pipelines compatible with `target_format`,
    /// `samples`, `depth_stencil_format`, and `reversed_depth`.
    pub(crate) fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        samples: u32,
        depth_stencil_format: wgpu::TextureFormat,
        reversed_depth: bool,
    ) -> Self {
        let stencil_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("section-stencil-uniforms"),
            size: std::mem::size_of::<SectionStencilUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cap_uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("section-cap-uniforms"),
            size: std::mem::size_of::<SectionCapUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let stencil_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("section-stencil-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                        SectionStencilUniforms,
                    >() as u64),
                },
                count: None,
            }],
        });
        let stencil_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("section-stencil-bg"),
            layout: &stencil_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: stencil_uniforms.as_entire_binding(),
            }],
        });

        let cap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("section-cap-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                        SectionCapUniforms,
                    >() as u64),
                },
                count: None,
            }],
        });
        let cap_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("section-cap-bg"),
            layout: &cap_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cap_uniforms.as_entire_binding(),
            }],
        });

        let multisample =
            wgpu::MultisampleState { count: samples, mask: !0, alpha_to_coverage_enabled: false };

        let stencil_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("section-stencil-shader"),
            source: wgpu::ShaderSource::Wgsl(SECTION_STENCIL_SHADER.into()),
        });
        let stencil_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("section-stencil-layout"),
            bind_group_layouts: &[Some(&stencil_bgl)],
            immediate_size: 0,
        });
        let stencil_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("section-stencil-pipeline"),
            layout: Some(&stencil_layout),
            vertex: wgpu::VertexState {
                module: &stencil_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(plan_vertex_layout()), Some(object_instance_layout())],
            },
            fragment: Some(wgpu::FragmentState {
                module: &stencil_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_stencil_format,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState {
                    front: wgpu::StencilFaceState {
                        compare: wgpu::CompareFunction::Always,
                        fail_op: wgpu::StencilOperation::Keep,
                        depth_fail_op: wgpu::StencilOperation::Keep,
                        pass_op: wgpu::StencilOperation::DecrementWrap,
                    },
                    back: wgpu::StencilFaceState {
                        compare: wgpu::CompareFunction::Always,
                        fail_op: wgpu::StencilOperation::Keep,
                        depth_fail_op: wgpu::StencilOperation::Keep,
                        pass_op: wgpu::StencilOperation::IncrementWrap,
                    },
                    read_mask: 0xFF,
                    write_mask: 0xFF,
                },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            multiview_mask: None,
            cache: None,
        });

        let cap_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("section-cap-shader"),
            source: wgpu::ShaderSource::Wgsl(SECTION_CAP_SHADER.into()),
        });
        let cap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("section-cap-layout"),
            bind_group_layouts: &[Some(&cap_bgl)],
            immediate_size: 0,
        });
        let clear_stencil_face = wgpu::StencilFaceState {
            compare: wgpu::CompareFunction::NotEqual,
            fail_op: wgpu::StencilOperation::Zero,
            depth_fail_op: wgpu::StencilOperation::Zero,
            pass_op: wgpu::StencilOperation::Zero,
        };
        let cap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("section-cap-pipeline"),
            layout: Some(&cap_layout),
            vertex: wgpu::VertexState {
                module: &cap_module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &cap_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_stencil_format,
                depth_write_enabled: Some(true),
                depth_compare: Some(depth_compare(
                    reversed_depth,
                    wgpu::CompareFunction::LessEqual,
                )),
                stencil: wgpu::StencilState {
                    front: clear_stencil_face,
                    back: clear_stencil_face,
                    read_mask: 0xFF,
                    write_mask: 0xFF,
                },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample,
            multiview_mask: None,
            cache: None,
        });

        Self {
            stencil_uniforms,
            stencil_bind_group,
            stencil_pipeline,
            cap_uniforms,
            cap_bind_group,
            cap_pipeline,
        }
    }

    /// Upload per-frame uniforms for both the stencil-mask and cap-fill passes.
    pub(crate) fn prepare(
        &self,
        queue: &wgpu::Queue,
        view_proj: [[f32; 4]; 4],
        extra_model: [[f32; 4]; 4],
        spec: &SectionPlaneSpec,
        cap_color: [f32; 4],
    ) {
        let stencil = SectionStencilUniforms { view_proj, extra_model, clip_plane: spec.plane };
        let cap = SectionCapUniforms {
            view_proj,
            quad_center: spec.quad_center,
            quad_u: spec.quad_u,
            quad_v: spec.quad_v,
            cap_color,
        };
        queue.write_buffer(&self.stencil_uniforms, 0, bytemuck::bytes_of(&stencil));
        queue.write_buffer(&self.cap_uniforms, 0, bytemuck::bytes_of(&cap));
    }

    /// Bind the stencil-mask pipeline and uniforms. The caller should follow with
    /// indexed draws binding plan vertex buffer slot 0, instance buffer slot 1,
    /// and the plan index buffer.
    pub(crate) fn begin_stencil_mask(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.stencil_pipeline);
        pass.set_bind_group(0, &self.stencil_bind_group, &[]);
    }

    /// Fill pixels with `stencil != 0` using the hatched section cap quad and
    /// clear the stencil buffer back to `0`.
    pub(crate) fn paint_cap(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.cap_pipeline);
        pass.set_bind_group(0, &self.cap_bind_group, &[]);
        pass.set_stencil_reference(0);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_eval(plane: [f32; 4], p: [f32; 3]) -> f32 {
        p[0] * plane[0] + p[1] * plane[1] + p[2] * plane[2] + plane[3]
    }

    fn check_uniform_layout(
        name: &str,
        source: &str,
        rust_size: usize,
        expected: &[(&str, usize)],
    ) {
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{name} shader failed to parse: {error}"));
        let global = module
            .global_variables
            .iter()
            .find(|(_, global)| global.name.as_deref() == Some("u"))
            .map(|(_, global)| global)
            .unwrap_or_else(|| panic!("{name} shader has no `u` uniform"));
        let wgpu::naga::TypeInner::Struct { members, span } = &module.types[global.ty].inner else {
            panic!("{name} `u` is not a struct");
        };
        assert_eq!(*span as usize, rust_size, "{name} uniform struct size");
        assert_eq!(members.len(), expected.len(), "{name} uniform field count");
        for (member, &(field, rust_offset)) in members.iter().zip(expected) {
            assert_eq!(member.name.as_deref(), Some(field), "{name} uniform field order");
            assert_eq!(member.offset as usize, rust_offset, "{name} uniform.{field} offset");
        }
    }

    #[test]
    fn wgsl_shaders_parse_and_validate() {
        for (name, source) in
            [("section-stencil", SECTION_STENCIL_SHADER), ("section-cap", SECTION_CAP_SHADER)]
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
    fn section_plane_from_bounds_clips_expected_half() {
        let min = [-10.0, 20.0, -5.0];
        let max = [30.0, 60.0, 15.0];
        let center = [10.0f32, 40.0, 5.0];

        for axis in 0..3u8 {
            let ax = axis as usize;
            for flip in [false, true] {
                let spec = section_plane_from_bounds(min, max, axis, 0.5, flip)
                    .expect("valid bounds should produce a section plane");

                let mut pos_side = center;
                pos_side[ax] = max[ax] as f32;
                let mut neg_side = center;
                neg_side[ax] = min[ax] as f32;

                if flip {
                    assert!(
                        plane_eval(spec.plane, neg_side) > 0.0,
                        "axis {axis} flipped clips min"
                    );
                    assert!(
                        plane_eval(spec.plane, pos_side) < 0.0,
                        "axis {axis} flipped keeps max"
                    );
                } else {
                    assert!(plane_eval(spec.plane, pos_side) > 0.0, "axis {axis} clips max");
                    assert!(plane_eval(spec.plane, neg_side) < 0.0, "axis {axis} keeps min");
                }

                // Quad spans 1.35x the cross-section on the two tangent axes.
                let (u_ax, v_ax) = match ax {
                    0 => (1, 2),
                    1 => (2, 0),
                    _ => (0, 1),
                };
                let expected_half_u = (0.5 * (max[u_ax] - min[u_ax]) * CAP_QUAD_PADDING) as f32;
                let expected_half_v = (0.5 * (max[v_ax] - min[v_ax]) * CAP_QUAD_PADDING) as f32;
                assert!((spec.quad_u[u_ax].abs() - expected_half_u).abs() < 1.0e-4);
                assert!((spec.quad_v[v_ax].abs() - expected_half_v).abs() < 1.0e-4);
                assert_eq!(spec.quad_u[ax], 0.0);
                assert_eq!(spec.quad_v[ax], 0.0);
            }

            // Extreme t values stay inset strictly inside (min, max).
            let at_zero = section_plane_from_bounds(min, max, axis, -1.0, false).unwrap();
            let at_one = section_plane_from_bounds(min, max, axis, 2.0, false).unwrap();
            let mut p_min = center;
            p_min[ax] = min[ax] as f32;
            let mut p_max = center;
            p_max[ax] = max[ax] as f32;
            assert!(plane_eval(at_zero.plane, p_min) < 0.0);
            assert!(plane_eval(at_zero.plane, p_max) > 0.0);
            assert!(plane_eval(at_one.plane, p_min) < 0.0);
            assert!(plane_eval(at_one.plane, p_max) > 0.0);
        }

        // Invalid or degenerate inputs return None.
        assert!(section_plane_from_bounds(min, max, 3, 0.5, false).is_none());
        assert!(section_plane_from_bounds(min, max, 0, f32::NAN, false).is_none());
        assert!(section_plane_from_bounds([f64::NAN, 0.0, 0.0], max, 0, 0.5, false).is_none());
        assert!(
            section_plane_from_bounds(min, [10.0, 20.0, f64::INFINITY], 1, 0.5, false).is_none()
        );
        assert!(
            section_plane_from_bounds([5.0, 0.0, 0.0], [5.0, 10.0, 10.0], 0, 0.5, false).is_none()
        );
        assert!(
            section_plane_from_bounds([10.0, 0.0, 0.0], [5.0, 10.0, 10.0], 0, 0.5, false).is_none()
        );
    }

    #[test]
    fn uniform_layouts_match_wgsl() {
        assert_eq!(std::mem::size_of::<SectionStencilUniforms>(), 144);
        assert_eq!(std::mem::align_of::<SectionStencilUniforms>(), 4);
        assert_eq!(std::mem::size_of::<SectionStencilUniforms>() % 16, 0);
        check_uniform_layout(
            "section-stencil",
            SECTION_STENCIL_SHADER,
            std::mem::size_of::<SectionStencilUniforms>(),
            &[
                ("view_proj", std::mem::offset_of!(SectionStencilUniforms, view_proj)),
                ("extra_model", std::mem::offset_of!(SectionStencilUniforms, extra_model)),
                ("clip_plane", std::mem::offset_of!(SectionStencilUniforms, clip_plane)),
            ],
        );

        assert_eq!(std::mem::size_of::<SectionCapUniforms>(), 128);
        assert_eq!(std::mem::align_of::<SectionCapUniforms>(), 4);
        assert_eq!(std::mem::size_of::<SectionCapUniforms>() % 16, 0);
        check_uniform_layout(
            "section-cap",
            SECTION_CAP_SHADER,
            std::mem::size_of::<SectionCapUniforms>(),
            &[
                ("view_proj", std::mem::offset_of!(SectionCapUniforms, view_proj)),
                ("quad_center", std::mem::offset_of!(SectionCapUniforms, quad_center)),
                ("quad_u", std::mem::offset_of!(SectionCapUniforms, quad_u)),
                ("quad_v", std::mem::offset_of!(SectionCapUniforms, quad_v)),
                ("cap_color", std::mem::offset_of!(SectionCapUniforms, cap_color)),
            ],
        );
    }
}
