//! Real-time Screen-Space Global Illumination & Reflections (GTAO + 1-Bounce
//! Colored SSGI + SSR) for NodeCraft's wgpu viewport.
//!
//! Runs as three lightweight fullscreen passes after the opaque lit scene has
//! resolved into a single-sampled color target and `Depth32Float` depth buffer:
//!
//! 1. **GTAO + SSGI + SSR pass** (half-resolution into `Rgba16Float` `raw_gi`):
//!    reconstructs world-space positions and minimum-delta geometric normals
//!    from the depth buffer (invariant to perspective vs. orthographic cameras),
//!    evaluates horizon-angle Ground-Truth Ambient Occlusion (Jimenez et al.
//!    2016) with multi-bounce albedo tint, gathers 1-bounce colored diffuse GI
//!    from the resolved lit scene color buffer along the horizon-marched rays,
//!    and raymarches screen-space glossy/metallic reflections with smooth edge
//!    and thickness fade.
//! 2. **Bilateral blur pass** (half-resolution ping-pong H+V): 5-tap separable
//!    depth-aware filter on all 4 channels `(gi_ssr.rgb, ao)` that smooths IGN
//!    noise while preserving sharp CAD edges and silhouettes.
//! 3. **Composite pass** (full-resolution onto `target_view`): depth-masked
//!    hardware blend (`dst.rgb * ao + gi_ssr.rgb`, preserving `dst.a` and
//!    leaving background pixels 100% untouched).

use bytemuck::{Pod, Zeroable};
use egui_wgpu::wgpu;

/// Uniform buffer shared by the GTAO/SSGI/SSR and bilateral blur passes.
///
/// Layout matches `struct Uniforms` in [`SSAO_SHADER`] and [`BLUR_SHADER`]:
/// two column-major 4×4 matrices followed by three packed `vec4<f32>`s (176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct SsaoUniforms {
    /// Camera view-projection matrix (world space -> clip space), column-major.
    pub(crate) proj: [[f32; 4]; 4],
    /// Inverse camera view-projection matrix (clip space -> world space), column-major.
    pub(crate) inv_proj: [[f32; 4]; 4],
    /// `[radius_world, bias, intensity, is_perspective]` (`1.0` perspective, `0.0` orthographic).
    pub(crate) params: [f32; 4],
    /// `[1.0 / width, 1.0 / height, width, height]` of the full-resolution depth target.
    pub(crate) texel_size: [f32; 4],
    /// `[ssgi_strength, ssr_strength, roughness_hint, metallic_hint]`.
    pub(crate) gi_params: [f32; 4],
}

impl SsaoUniforms {
    /// Configure Ambient Occlusion and Studio GI (1-bounce colored SSGI +
    /// binary-refined SSR + studio floor bounce) independently.
    pub(crate) fn with_studio_gi(
        mut self,
        ao_enabled: bool,
        studio_gi: bool,
        roughness: f32,
        metallic: f32,
        ambient_intensity: f32,
    ) -> Self {
        let amb = ambient_intensity.clamp(0.0, 2.5);
        self.params[2] = if ao_enabled { 0.85 } else { 0.0 };
        self.gi_params = if studio_gi {
            [0.95 * amb, 0.85 * amb, roughness.clamp(0.045, 1.0), metallic.clamp(0.0, 1.0)]
        } else {
            [0.0, 0.0, roughness.clamp(0.045, 1.0), metallic.clamp(0.0, 1.0)]
        };
        self
    }

    /// Override material and ambient hints used by the SSGI/SSR pass.
    #[allow(dead_code)]
    pub(crate) fn with_material(
        self,
        roughness: f32,
        metallic: f32,
        ambient_intensity: f32,
    ) -> Self {
        self.with_studio_gi(true, true, roughness, metallic, ambient_intensity)
    }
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
        gi_params: [0.78, 0.72, 0.42, 0.0],
    }
}

/// Pass 1: half-resolution GTAO + 1-bounce colored SSGI + Screen-Space Reflections.
const SSAO_SHADER: &str = r#"
const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;
const SLICE_COUNT: i32 = 4;
const STEPS_PER_SIDE: i32 = 5;
const SSR_STEPS: i32 = 28;

struct Uniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    // [radius_world, bias, intensity, is_perspective]
    params: vec4<f32>,
    // [1.0 / width, 1.0 / height, width, height]
    texel_size: vec4<f32>,
    // [ssgi_strength, ssr_strength, roughness_hint, metallic_hint]
    gi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var scene_color_tex: texture_2d<f32>;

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

fn decode_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(
        clamped / 12.92,
        pow((clamped + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)),
        clamped > vec3<f32>(0.04045),
    );
}

fn load_linear_color(coord: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let clamped = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    let srgb = textureLoad(scene_color_tex, clamped, 0).rgb;
    return decode_srgb(srgb);
}

fn uv_from_px(coord: vec2<i32>, dims: vec2<i32>) -> vec2<f32> {
    let clamped = clamp(coord, vec2<i32>(0), dims - vec2<i32>(1));
    return (vec2<f32>(clamped) + vec2<f32>(0.5)) / vec2<f32>(dims);
}

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip = vec4<f32>(ndc, depth, 1.0);
    let world = u.inv_proj * clip;
    let inv_w = select(1.0, 1.0 / world.w, abs(world.w) > 1.0e-7);
    return world.xyz * inv_w;
}

fn project_uv(world_pos: vec3<f32>) -> vec3<f32> {
    let clip = u.proj * vec4<f32>(world_pos, 1.0);
    if abs(clip.w) <= 1.0e-6 {
        return vec3<f32>(-1.0, -1.0, 2.0);
    }
    let ndc = clip.xyz / clip.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

// Interleaved Gradient Noise (Jimenez 2014).
fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(floor(pixel), vec2<f32>(0.06711056, 0.00583715))));
}

fn gtao_integrate_arc(h1: f32, h2: f32, gamma: f32) -> f32 {
    let cos_g = cos(gamma);
    let sin_g = sin(gamma);
    let a = -cos(2.0 * h1 - gamma) + cos_g + 2.0 * h1 * sin_g;
    let b = -cos(2.0 * h2 - gamma) + cos_g + 2.0 * h2 * sin_g;
    return clamp(0.25 * (a + b), 0.0, 1.0);
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let intensity = u.params.z;
    let ssgi_strength = u.gi_params.x;
    let ssr_strength = u.gi_params.y;
    let roughness = clamp(u.gi_params.z, 0.045, 1.0);
    let metallic = clamp(u.gi_params.w, 0.0, 1.0);
    if intensity <= 0.0 && ssgi_strength <= 0.0 && ssr_strength <= 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let dims = vec2<i32>(textureDimensions(depth_tex));
    let color_dims = vec2<i32>(textureDimensions(scene_color_tex));
    let fdims = vec2<f32>(dims);
    let px = clamp(vec2<i32>(in.uv * fdims), vec2<i32>(0), dims - vec2<i32>(1));
    let d_c = load_depth(px, dims);
    if d_c >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    // Forward axis from near to far plane (invariant to RH/LH view-space Z sign).
    let p_near = reconstruct_world(vec2<f32>(0.5, 0.5), 0.0);
    let p_far = reconstruct_world(vec2<f32>(0.5, 0.5), 1.0);
    let fwd_raw = p_far - p_near;
    let forward = select(
        vec3<f32>(0.0, 0.0, -1.0),
        normalize(fwd_raw),
        dot(fwd_raw, fwd_raw) > 1.0e-10,
    );

    let uv_c = uv_from_px(px, dims);
    let origin = reconstruct_world(uv_c, d_c);

    // Minimum-delta left/right and up/down differences prevent normal bleeding at silhouettes.
    let px_l = px + vec2<i32>(-1, 0);
    let px_r = px + vec2<i32>( 1, 0);
    let px_u = px + vec2<i32>( 0, -1);
    let px_d = px + vec2<i32>( 0,  1);
    let d_l = load_depth(px_l, dims);
    let d_r = load_depth(px_r, dims);
    let d_u = load_depth(px_u, dims);
    let d_d = load_depth(px_d, dims);

    let p_l = reconstruct_world(uv_from_px(px_l, dims), d_l);
    let p_r = reconstruct_world(uv_from_px(px_r, dims), d_r);
    let p_u = reconstruct_world(uv_from_px(px_u, dims), d_u);
    let p_d = reconstruct_world(uv_from_px(px_d, dims), d_d);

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
    let p_eye_ray = reconstruct_world(uv_c, 0.0) - origin;
    let to_eye = select(
        -forward,
        normalize(p_eye_ray),
        dot(p_eye_ray, p_eye_ray) > 1.0e-10,
    );
    if dot(normal, to_eye) < 0.0 {
        normal = -normal;
    }

    // Screen-space tangent basis perpendicular to `to_eye` so we can project `radius_world`
    // cleanly into pixel radius for both perspective and orthographic cameras.
    let cam_right_raw = reconstruct_world(uv_c + vec2<f32>(u.texel_size.x, 0.0), d_c) - origin;
    let cam_up_raw = reconstruct_world(uv_c + vec2<f32>(0.0, u.texel_size.y), d_c) - origin;
    let cam_right = select(
        normalize(cross(select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(to_eye.z) > 0.9), to_eye)),
        normalize(cam_right_raw),
        dot(cam_right_raw, cam_right_raw) > 1.0e-12,
    );
    let cam_up = select(
        cross(to_eye, cam_right),
        normalize(cam_up_raw),
        dot(cam_up_raw, cam_up_raw) > 1.0e-12,
    );

    let radius = max(u.params.x, 1.0e-4);
    let proj_r = project_uv(origin + cam_right * radius);
    let screen_radius = clamp(length((proj_r.xy - uv_c) * fdims), 8.0, 72.0);
    let depth_bias = max(u.params.y, radius * 0.025);

    let center_color = load_linear_color(px, color_dims);
    let noise_phi = ign(in.position.xy);
    let noise_step = ign(in.position.xy + vec2<f32>(17.0, 31.0));

    // --- 1. Horizon-angle GTAO + 1-Bounce Colored Diffuse SSGI ---
    var vis_sum = 0.0;
    var vis_weight = 0.0;
    var ssgi_accum = vec3<f32>(0.0);
    var ssgi_weight = 0.0;

    for (var s = 0; s < SLICE_COUNT; s = s + 1) {
        let phi = (f32(s) + noise_phi) * (PI / f32(SLICE_COUNT));
        let omega = vec2<f32>(cos(phi), sin(phi));
        let slice_world = normalize(cam_right * omega.x + cam_up * omega.y);

        // Project surface normal onto the slice plane spanned by (slice_world, to_eye).
        let ortho_dir = slice_world - to_eye * dot(slice_world, to_eye);
        let ortho_len = length(ortho_dir);
        let slice_t = select(slice_world, ortho_dir / ortho_len, ortho_len > 1.0e-5);
        let plane_n = normalize(cross(slice_t, to_eye));
        let proj_n = normal - plane_n * dot(normal, plane_n);
        let proj_n_len = length(proj_n);
        let proj_n_unit = select(to_eye, proj_n / proj_n_len, proj_n_len > 1.0e-5);

        let cos_gamma = clamp(dot(proj_n_unit, to_eye), -1.0, 1.0);
        let gamma_sign = select(-1.0, 1.0, dot(proj_n_unit, slice_t) >= 0.0);
        let gamma = gamma_sign * acos(cos_gamma);

        // Track minimum horizon angle from view vector (HALF_PI = unoccluded horizon).
        var min_h_pos = HALF_PI;
        var min_h_neg = HALF_PI;

        for (var side = 0; side < 2; side = side + 1) {
            // side 0 marches along +omega (+slice_t -> min_h_pos);
            // side 1 marches along -omega (-slice_t -> min_h_neg).
            let dir_sign = select(-1.0, 1.0, side == 0);
            let dir2d = omega * dir_sign;

            for (var step = 0; step < STEPS_PER_SIDE; step = step + 1) {
                let frac = (f32(step) + 0.30 + 0.70 * noise_step) / f32(STEPS_PER_SIDE);
                // Quadratic radial distribution concentrates samples near crevices.
                let px_off = dir2d * (frac * frac * screen_radius + 1.5);
                let s_px = clamp(
                    vec2<i32>(round(vec2<f32>(px) + px_off)),
                    vec2<i32>(0),
                    dims - vec2<i32>(1),
                );
                if s_px.x == px.x && s_px.y == px.y {
                    continue;
                }
                let occ_depth = load_depth(s_px, dims);
                if occ_depth >= 0.99999 {
                    continue;
                }
                let occ_pos = reconstruct_world(uv_from_px(s_px, dims), occ_depth);
                let delta = occ_pos - origin;
                let dist = length(delta);
                if dist <= depth_bias || dist >= radius * 1.65 {
                    continue;
                }
                let sample_dir = delta / dist;
                let falloff = 1.0 - smoothstep(radius * 0.25, radius * 1.55, dist);
                let h_cos = clamp(dot(sample_dir, to_eye), -1.0, 1.0);
                // Blend horizon elevation angle smoothly toward unoccluded HALF_PI by distance falloff.
                let h_ang = mix(HALF_PI, acos(h_cos), falloff);

                let improved = select(h_ang < min_h_neg, h_ang < min_h_pos, side == 0);
                if side == 0 {
                    min_h_pos = min(min_h_pos, h_ang);
                } else {
                    min_h_neg = min(min_h_neg, h_ang);
                }

                // Gather 1-bounce colored diffuse GI from nearby visible surfaces above the tangent plane.
                if ssgi_strength > 0.0 && improved {
                    let ndotl = max(dot(normal, sample_dir), 0.0);
                    if ndotl > 0.04 {
                        let s_col = load_linear_color(s_px, color_dims);
                        let near_guard = smoothstep(depth_bias, radius * 0.16, dist);
                        let gi_w = ndotl * falloff * near_guard;
                        ssgi_accum = ssgi_accum + s_col * gi_w;
                        ssgi_weight = ssgi_weight + gi_w;
                    }
                }
            }
        }

        // Convert horizon angles to clamped tangent-hemisphere bounds matching `gamma` sign.
        let h1 = gamma + max(-min_h_neg - gamma, -HALF_PI);
        let h2 = gamma + min( min_h_pos - gamma,  HALF_PI);
        let slice_vis = gtao_integrate_arc(h1, h2, gamma);
        vis_sum = vis_sum + slice_vis * proj_n_len;
        vis_weight = vis_weight + proj_n_len;
    }

    let raw_ao = clamp(vis_sum / max(vis_weight, 1.0e-4), 0.0, 1.0);
    let ao = select(1.0, clamp(pow(raw_ao, intensity * 0.85), 0.40, 1.0), intensity > 0.0);

    var gi_out = vec3<f32>(0.0);
    if ssgi_strength > 0.0 {
        let bounce_radiance = ssgi_accum / max(ssgi_weight + 1.5, 1.5);
        // 1-bounce colored indirect diffuse + Jimenez multi-bounce crevice lift.
        let diffuse_bounce = bounce_radiance * center_color * (1.0 - metallic * 0.65) * 0.85;
        let crevice_lift = center_color * (1.0 - raw_ao) * 0.16;
        // Soft studio cyclorama floor bounce on downward-facing surfaces.
        let floor_bounce = max(-normal.z, 0.0) * center_color * vec3<f32>(0.15, 0.145, 0.14) * (0.4 + 0.6 * raw_ao);
        gi_out = gi_out + (diffuse_bounce + crevice_lift + floor_bounce) * ssgi_strength;
    }

    // --- 2. Depth-Locked Binary-Refined Screen-Space Glossy/Metallic Reflections (SSR) ---
    if ssr_strength > 0.0 {
        let refl_dir = normalize(reflect(-to_eye, normal));
        let ndotr = dot(normal, refl_dir);
        let spec_vis = mix(0.28, 1.0, metallic) * (1.0 - roughness * 0.72);
        if ndotr > 0.02 && spec_vis > 0.03 {
            let max_dist = radius * 3.8;
            let step_len = max_dist / f32(SSR_STEPS);
            let thickness = max(radius * 0.12, depth_bias * 2.5);
            let origin_z = dot(origin, forward);

            var prev_t = depth_bias * 1.5 + noise_step * step_len * 0.65;
            var hit_found = false;
            var hit_t = 0.0;
            var hit_uv = vec2<f32>(0.0);
            var hit_conf = 0.0;

            for (var i = 0; i < SSR_STEPS; i = i + 1) {
                let curr_t = prev_t + step_len;
                let ray_pos = origin + refl_dir * curr_t;
                let proj = project_uv(ray_pos);
                if proj.x <= 0.002 || proj.x >= 0.998 || proj.y <= 0.002 || proj.y >= 0.998 || proj.z <= 0.0 || proj.z >= 0.9999 {
                    break;
                }
                let r_px = clamp(vec2<i32>(proj.xy * fdims), vec2<i32>(0), dims - vec2<i32>(1));
                let s_depth = load_depth(r_px, dims);
                if s_depth < 0.99999 {
                    let surf_pos = reconstruct_world(uv_from_px(r_px, dims), s_depth);
                    let ray_z = dot(ray_pos, forward);
                    let surf_z = dot(surf_pos, forward);
                    let dz = ray_z - surf_z;
                    if dz > depth_bias * 0.5 && dz < thickness && surf_z > origin_z - max_dist {
                        // 4-step binary refinement locks onto the exact silhouette/surface hit.
                        var lo = prev_t;
                        var hi = curr_t;
                        for (var b = 0; b < 4; b = b + 1) {
                            let mid = 0.5 * (lo + hi);
                            let mp = origin + refl_dir * mid;
                            let mproj = project_uv(mp);
                            let mpx = clamp(vec2<i32>(mproj.xy * fdims), vec2<i32>(0), dims - vec2<i32>(1));
                            let md = load_depth(mpx, dims);
                            let msurf_z = dot(reconstruct_world(uv_from_px(mpx, dims), md), forward);
                            if dot(mp, forward) > msurf_z {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        let final_pos = origin + refl_dir * hi;
                        let fproj = project_uv(final_pos);
                        hit_uv = fproj.xy;
                        hit_t = hi;
                        hit_conf = 1.0 - smoothstep(thickness * 0.35, thickness, dz);
                        hit_found = true;
                        break;
                    }
                }
                prev_t = curr_t;
            }

            if hit_found {
                let h_px = clamp(vec2<i32>(hit_uv * vec2<f32>(color_dims)), vec2<i32>(0), color_dims - vec2<i32>(1));
                let refl_col = load_linear_color(h_px, color_dims);
                let ndotv = clamp(dot(normal, to_eye), 0.0, 1.0);
                let f0 = mix(vec3<f32>(0.04), clamp(center_color * 1.15, vec3<f32>(0.04), vec3<f32>(1.0)), metallic);
                let m = 1.0 - ndotv;
                let m2 = m * m;
                let fresnel = f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
                let edge_fade_x = smoothstep(0.0, 0.08, hit_uv.x) * smoothstep(0.0, 0.08, 1.0 - hit_uv.x);
                let edge_fade_y = smoothstep(0.0, 0.08, hit_uv.y) * smoothstep(0.0, 0.08, 1.0 - hit_uv.y);
                let dist_fade = 1.0 - smoothstep(max_dist * 0.45, max_dist, hit_t);
                let weight = edge_fade_x * edge_fade_y * dist_fade * hit_conf * spec_vis * ssr_strength;
                gi_out = gi_out + refl_col * fresnel * weight;
            }
        }
    }

    return vec4<f32>(max(gi_out, vec3<f32>(0.0)), ao);
}
"#;

/// Pass 2: separable 5-tap depth-aware bilateral blur on the half-resolution RGBA16F GI+AO buffer.
const BLUR_SHADER: &str = r#"
struct Uniforms {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    params: vec4<f32>,
    texel_size: vec4<f32>,
    gi_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var raw_gi_tex: texture_2d<f32>;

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

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world = u.inv_proj * vec4<f32>(ndc, depth, 1.0);
    let inv_w = select(1.0, 1.0 / world.w, abs(world.w) > 1.0e-7);
    return world.xyz * inv_w;
}

fn blur_1d(in: VsOut, axis: vec2<i32>) -> vec4<f32> {
    let gi_dims = vec2<i32>(textureDimensions(raw_gi_tex));
    let depth_dims = vec2<i32>(textureDimensions(depth_tex));
    let gi_px = clamp(vec2<i32>(in.uv * vec2<f32>(gi_dims)), vec2<i32>(0), gi_dims - vec2<i32>(1));
    let center_uv = (vec2<f32>(gi_px) + vec2<f32>(0.5)) / vec2<f32>(gi_dims);
    let depth_px = clamp(
        vec2<i32>(center_uv * vec2<f32>(depth_dims)),
        vec2<i32>(0),
        depth_dims - vec2<i32>(1),
    );
    let center_depth = load_depth(depth_px, depth_dims);
    if center_depth >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }

    let p_near = reconstruct_world(vec2<f32>(0.5, 0.5), 0.0);
    let p_far = reconstruct_world(vec2<f32>(0.5, 0.5), 1.0);
    let fwd_raw = p_far - p_near;
    let forward = select(
        vec3<f32>(0.0, 0.0, -1.0),
        normalize(fwd_raw),
        dot(fwd_raw, fwd_raw) > 1.0e-10,
    );
    let center_z = dot(reconstruct_world(center_uv, center_depth), forward);

    let inv_two_sigma_s2 = 1.0 / (2.0 * 2.0 * 2.0);
    let edge_sigma = max(u.params.x * 0.20, 1.0e-4);
    let inv_two_sigma_d2 = 1.0 / (2.0 * edge_sigma * edge_sigma);

    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var i = -2; i <= 2; i = i + 1) {
        let s_gi_px = clamp(gi_px + axis * i, vec2<i32>(0), gi_dims - vec2<i32>(1));
        let s_uv = (vec2<f32>(s_gi_px) + vec2<f32>(0.5)) / vec2<f32>(gi_dims);
        let s_depth_px = clamp(
            vec2<i32>(s_uv * vec2<f32>(depth_dims)),
            vec2<i32>(0),
            depth_dims - vec2<i32>(1),
        );
        let s_depth = load_depth(s_depth_px, depth_dims);
        if s_depth >= 0.99999 {
            continue;
        }
        let s_z = dot(reconstruct_world(s_uv, s_depth), forward);
        let dz = s_z - center_z;
        let r2 = f32(i * i);
        let w = exp(-r2 * inv_two_sigma_s2 - dz * dz * inv_two_sigma_d2);
        let sample_val = textureLoad(raw_gi_tex, s_gi_px, 0);
        sum = sum + sample_val * w;
        weight_sum = weight_sum + w;
    }

    if weight_sum <= 1.0e-6 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return sum / weight_sum;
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

/// Pass 3: full-resolution depth-masked composite (`dst.rgb * ao + gi_ssr.rgb`).
const COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var gi_ao_tex: texture_2d<f32>;
@group(0) @binding(1) var gi_ao_sampler: sampler;
@group(0) @binding(2) var depth_tex: texture_depth_2d;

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
    let dims = vec2<i32>(textureDimensions(depth_tex));
    let px = clamp(vec2<i32>(in.uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let depth = textureLoad(depth_tex, px, 0);
    // Never darken or tint the viewport background across half-res silhouettes.
    if depth >= 0.99999 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let gi_ao = textureSampleLevel(gi_ao_tex, gi_ao_sampler, in.uv, 0.0);
    let ao = clamp(gi_ao.a, 0.0, 1.0);
    // Soft-compress linear bounce + SSR and map gently to display-encoded additive delta.
    let lin = max(gi_ao.rgb, vec3<f32>(0.0));
    let compressed = lin / (vec3<f32>(1.0) + lin * 1.4);
    let display_add = pow(compressed, vec3<f32>(1.0 / 2.2)) * 0.42;
    return vec4<f32>(display_add, ao);
}
"#;

const GI_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

struct CachedSceneBinds {
    depth_view: wgpu::TextureView,
    color_view: wgpu::TextureView,
    ssao_bg: wgpu::BindGroup,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
    composite_bg: wgpu::BindGroup,
}

struct SsaoTargets {
    size: [u32; 2],
    _raw_gi: wgpu::Texture,
    raw_gi_view: wgpu::TextureView,
    _blurred_gi: wgpu::Texture,
    blurred_gi_view: wgpu::TextureView,
    scene_binds: Option<CachedSceneBinds>,
}

impl SsaoTargets {
    fn new(device: &wgpu::Device, half_size: [u32; 2]) -> Self {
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
                format: GI_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            (texture, view)
        };
        let (raw_gi, raw_gi_view) = make("ssgi-raw");
        let (blurred_gi, blurred_gi_view) = make("ssgi-blurred");
        Self {
            size: half_size,
            _raw_gi: raw_gi,
            raw_gi_view,
            _blurred_gi: blurred_gi,
            blurred_gi_view,
            scene_binds: None,
        }
    }
}

/// Half-resolution Screen-Space GI & Reflection renderer (GTAO + 1-bounce SSGI
/// + SSR -> separable H+V bilateral blur -> full-resolution depth-masked composite).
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
            label: Some("ssgi-uniforms"),
            size: std::mem::size_of::<SsaoUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ssgi-linear-sampler"),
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
        let color_entry = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };

        let ssao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssgi-bgl"),
            entries: &[uniform_entry, depth_entry, color_entry],
        });

        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssgi-blur-bgl"),
            entries: &[uniform_entry, depth_entry, color_entry],
        });

        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ssgi-composite-bgl"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let ssao_pipeline = make_fullscreen_pipeline(
            device,
            "ssgi-raw",
            SSAO_SHADER,
            "fs",
            &ssao_bgl,
            GI_FORMAT,
            None,
            None,
            1,
        );
        let blur_h_pipeline = make_fullscreen_pipeline(
            device,
            "ssgi-blur-h",
            BLUR_SHADER,
            "fs_h",
            &blur_bgl,
            GI_FORMAT,
            None,
            None,
            1,
        );
        let blur_v_pipeline = make_fullscreen_pipeline(
            device,
            "ssgi-blur-v",
            BLUR_SHADER,
            "fs_v",
            &blur_bgl,
            GI_FORMAT,
            None,
            None,
            1,
        );
        // Hardware composite: dst_new.rgb = src.rgb * 1.0 + dst.rgb * src.a
        // On background pixels src = (0, 0, 0, 1) -> dst_new = dst (untouched).
        let gi_ao_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::SrcAlpha,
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
            "ssgi-composite",
            COMPOSITE_SHADER,
            "fs",
            &composite_bgl,
            target_format,
            Some(gi_ao_blend),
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

    /// Ensure the half-resolution ping-pong GI+AO textures match `width` × `height`.
    pub(crate) fn ensure_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let half = [width.max(1).div_ceil(2), height.max(1).div_ceil(2)];
        if self.targets.as_ref().is_none_or(|t| t.size != half) {
            self.targets = Some(SsaoTargets::new(device, half));
        }
    }

    /// Record the half-resolution GTAO + SSGI + SSR and separable H+V bilateral
    /// blur passes using the resolved opaque lit scene color and single-sampled
    /// depth buffer. Call [`paint_composite`] afterwards before CAD edge/grid overlays.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        depth_view: &wgpu::TextureView,
        scene_color_view: &wgpu::TextureView,
        uniforms: SsaoUniforms,
        width: u32,
        height: u32,
    ) {
        self.ensure_size(device, width, height);
        let Some(targets) = self.targets.as_mut() else {
            return;
        };

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let needs_rebind = targets.scene_binds.as_ref().is_none_or(|cached| {
            cached.depth_view != *depth_view || cached.color_view != *scene_color_view
        });
        if needs_rebind {
            let ssao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssgi-bg"),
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
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(scene_color_view),
                    },
                ],
            });
            let blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssgi-blur-h-bg"),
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
                        resource: wgpu::BindingResource::TextureView(&targets.raw_gi_view),
                    },
                ],
            });
            let blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssgi-blur-v-bg"),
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
                        resource: wgpu::BindingResource::TextureView(&targets.blurred_gi_view),
                    },
                ],
            });
            // Separable blur ping-pongs: raw_gi -> blurred_gi (H) -> raw_gi (V),
            // so the final denoised GI+AO resides in `raw_gi_view`.
            let composite_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ssgi-composite-bg"),
                layout: &self.composite_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&targets.raw_gi_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(depth_view),
                    },
                ],
            });
            targets.scene_binds = Some(CachedSceneBinds {
                depth_view: depth_view.clone(),
                color_view: scene_color_view.clone(),
                ssao_bg,
                blur_h_bg,
                blur_v_bg,
                composite_bg,
            });
        }
        let Some(binds) = targets.scene_binds.as_ref() else {
            return;
        };

        let clear_neutral = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };

        // Pass 1: raw GTAO + 1-bounce SSGI + SSR at half resolution.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssgi-raw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.raw_gi_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_neutral),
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
                label: Some("ssgi-blur-h"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.blurred_gi_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_neutral),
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

        // Pass 2b: vertical depth-aware bilateral blur at half resolution (back into raw_gi_view).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ssgi-blur-v"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.raw_gi_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_neutral),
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

    /// Composite the blurred half-res GTAO + SSGI + SSR onto the active scene
    /// render pass (matching its MSAA sample count and depth attachment without
    /// reading or writing depth).
    pub(crate) fn paint_composite(&self, pass: &mut wgpu::RenderPass<'_>) {
        let Some(targets) = self.targets.as_ref() else {
            return;
        };
        let Some(binds) = targets.scene_binds.as_ref() else {
            return;
        };
        pass.set_pipeline(&self.composite_pipeline);
        pass.set_bind_group(0, &binds.composite_bg, &[]);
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
        assert_eq!(std::mem::size_of::<SsaoUniforms>(), 176);
        assert_eq!(std::mem::align_of::<SsaoUniforms>(), 4);
        assert_eq!(std::mem::size_of::<SsaoUniforms>() % 16, 0);

        let expected = [
            ("proj", std::mem::offset_of!(SsaoUniforms, proj)),
            ("inv_proj", std::mem::offset_of!(SsaoUniforms, inv_proj)),
            ("params", std::mem::offset_of!(SsaoUniforms, params)),
            ("texel_size", std::mem::offset_of!(SsaoUniforms, texel_size)),
            ("gi_params", std::mem::offset_of!(SsaoUniforms, gi_params)),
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
        let persp = ssao_uniforms_from_camera(identity, identity, 4.0, true, 1280, 720)
            .with_material(0.25, 0.85, 1.2);
        assert_eq!(persp.params[0], 4.0);
        assert!(persp.params[1] > 0.0);
        assert_eq!(persp.params[2], 0.85);
        assert_eq!(persp.params[3], 1.0);
        assert_eq!(persp.texel_size, [1.0 / 1280.0, 1.0 / 720.0, 1280.0, 720.0]);
        assert!(persp.gi_params[0] > 0.0 && persp.gi_params[1] > 0.0);
        assert!((persp.gi_params[2] - 0.25).abs() < 1.0e-6);
        assert!((persp.gi_params[3] - 0.85).abs() < 1.0e-6);

        let gi_only = ssao_uniforms_from_camera(identity, identity, 4.0, true, 1280, 720)
            .with_studio_gi(false, true, 0.25, 0.85, 1.0);
        assert_eq!(gi_only.params[2], 0.0);
        assert!(gi_only.gi_params[0] > 0.0 && gi_only.gi_params[1] > 0.0);

        let ao_only = ssao_uniforms_from_camera(identity, identity, 4.0, true, 1280, 720)
            .with_studio_gi(true, false, 0.25, 0.85, 1.0);
        assert_eq!(ao_only.params[2], 0.85);
        assert_eq!(ao_only.gi_params[0], 0.0);
        assert_eq!(ao_only.gi_params[1], 0.0);

        let ortho = ssao_uniforms_from_camera(identity, identity, 0.0, false, 0, 0);
        assert!(ortho.params[0] > 0.0);
        assert_eq!(ortho.params[3], 0.0);
        assert_eq!(ortho.texel_size, [1.0, 1.0, 1.0, 1.0]);
    }
}
