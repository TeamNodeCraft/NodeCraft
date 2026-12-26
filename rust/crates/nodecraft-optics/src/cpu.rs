//! Parallel Rayon CPU spectral optical ray tracer.
//!
//! Produces exact 3D wavelength-colored ray bundles, caustic/lumia screen
//! captures, RMS spot radius, transmission percentage, and paraxial focal
//! length estimates.

use std::f32::consts::PI;
use std::time::Instant;

use rayon::prelude::*;

use crate::bvh::{cross3, dot3, normalize3, sub3};
use crate::{
    LightKind, LightSource, OpticalScreen, OpticalSurfaceKind, OpticsResult, OpticsScene,
    RaySegment, ScreenCapture, WavelengthMode, tonemap_screen_buffer, wavelength_nm_to_rgb,
};

const EPS_OFFSET: f32 = 1.0e-3;
const MAX_MISS_LEN_MM: f32 = 300.0;

/// Trace an [`OpticsScene`] on all CPU cores using Rayon.
#[must_use]
pub fn trace_scene_cpu(scene: &OpticsScene) -> OpticsResult {
    let t0 = Instant::now();
    let max_bounces = scene.max_bounces.clamp(1, 32);

    // Build ray jobs across all light sources.
    let mut jobs: Vec<(usize, u32, u32)> = Vec::new();
    for (li, light) in scene.lights.iter().enumerate() {
        let count = light.ray_count.clamp(1, 200_000);
        for ri in 0..count {
            jobs.push((li, ri, count));
        }
    }
    let total_rays_traced = jobs.len() as u64;
    let preview_stride = if scene.preview_rays == 0 || jobs.is_empty() {
        usize::MAX
    } else {
        (jobs.len() / (scene.preview_rays as usize).max(1)).max(1)
    };

    // Per-thread accumulation via fold/reduce so zero locks are taken in the hot loop.
    struct ThreadAccum {
        rays: Vec<RaySegment>,
        screens: Vec<ScreenAccum>,
        focal_samples: Vec<f32>,
    }
    struct ScreenAccum {
        hdr: Vec<[f32; 3]>,
        hit_count: u64,
        sum_x: f64,
        sum_y: f64,
        sum_x2: f64,
        sum_y2: f64,
        sum_w: f64,
    }
    let make_accum = || ThreadAccum {
        rays: Vec::new(),
        screens: scene
            .screens
            .iter()
            .map(|s| {
                let res = s.resolution.clamp(16, 1024) as usize;
                ScreenAccum {
                    hdr: vec![[0.0; 3]; res * res],
                    hit_count: 0,
                    sum_x: 0.0,
                    sum_y: 0.0,
                    sum_x2: 0.0,
                    sum_y2: 0.0,
                    sum_w: 0.0,
                }
            })
            .collect(),
        focal_samples: Vec::new(),
    };

    let merged = jobs
        .par_iter()
        .enumerate()
        .fold(make_accum, |mut acc, (job_idx, &(light_idx, ray_idx, ray_count))| {
            let light = &scene.lights[light_idx];
            let record_preview = job_idx % preview_stride == 0;
            let mut rng =
                hash_u32((light_idx as u32).wrapping_mul(7919) ^ ray_idx.wrapping_mul(2654435761));
            let (mut origin, mut dir, lambda_nm) =
                sample_light_ray(light, ray_idx, ray_count, &mut rng);
            let rgb = wavelength_nm_to_rgb(lambda_nm);
            let mut throughput = light.intensity.max(0.01);
            let mut current_ior = 1.0f32;
            let mut medium_absorption = 0.0f32;
            let mut bounced_glass = false;

            for _bounce in 0..max_bounces {
                if throughput < 1.0e-3 {
                    break;
                }
                let mesh_hit = scene.bvh.intersect(origin, dir, EPS_OFFSET, 1.0e5);
                let mesh_t = mesh_hit.map_or(f32::INFINITY, |h| h.t);

                // Check screen hits closer than the next mesh hit.
                let mut best_screen: Option<(usize, f32, f32, f32, [f32; 3])> = None;
                for (si, screen) in scene.screens.iter().enumerate() {
                    if let Some((st, sx, sy, hp)) =
                        intersect_screen(origin, dir, screen, EPS_OFFSET, mesh_t)
                    {
                        if best_screen.is_none_or(|b| st < b.1) {
                            best_screen = Some((si, st, sx, sy, hp));
                        }
                    }
                }

                if let Some((si, st, sx, sy, hp)) = best_screen {
                    if medium_absorption > 0.0 {
                        throughput *= (-medium_absorption * st).exp();
                    }
                    if record_preview {
                        acc.rays.push(RaySegment {
                            start_mm: origin,
                            end_mm: hp,
                            wavelength_nm: lambda_nm,
                            color_rgb: rgb,
                            intensity: throughput,
                        });
                    }
                    let sc = &scene.screens[si];
                    let res = sc.resolution.clamp(16, 1024) as usize;
                    let u = ((sx / sc.width_mm) + 0.5).clamp(0.0, 0.999999);
                    let v = ((sy / sc.height_mm) + 0.5).clamp(0.0, 0.999999);
                    let px = (u * res as f32) as usize;
                    let py = ((1.0 - v) * res as f32).clamp(0.0, (res - 1) as f32) as usize;
                    let sa = &mut acc.screens[si];
                    let cell = &mut sa.hdr[py * res + px];
                    cell[0] += rgb[0] * throughput;
                    cell[1] += rgb[1] * throughput;
                    cell[2] += rgb[2] * throughput;
                    sa.hit_count += 1;
                    let w = f64::from(throughput);
                    sa.sum_x += f64::from(sx) * w;
                    sa.sum_y += f64::from(sy) * w;
                    sa.sum_x2 += f64::from(sx * sx) * w;
                    sa.sum_y2 += f64::from(sy * sy) * w;
                    sa.sum_w += w;
                    break;
                }

                let Some(hit) = mesh_hit else {
                    // Estimate focal crossing along the light's optical axis if ray refracted.
                    if bounced_glass {
                        if let Some(f_mm) =
                            axis_crossing_distance(origin, dir, light.origin_mm, light.dir)
                        {
                            if f_mm.is_finite() && f_mm > 1.0 && f_mm < 2000.0 {
                                acc.focal_samples.push(f_mm);
                            }
                        }
                    }
                    if record_preview {
                        let end = [
                            origin[0] + dir[0] * MAX_MISS_LEN_MM,
                            origin[1] + dir[1] * MAX_MISS_LEN_MM,
                            origin[2] + dir[2] * MAX_MISS_LEN_MM,
                        ];
                        acc.rays.push(RaySegment {
                            start_mm: origin,
                            end_mm: end,
                            wavelength_nm: lambda_nm,
                            color_rgb: rgb,
                            intensity: throughput,
                        });
                    }
                    break;
                };

                if medium_absorption > 0.0 {
                    throughput *= (-medium_absorption * hit.t).exp();
                }
                if record_preview {
                    acc.rays.push(RaySegment {
                        start_mm: origin,
                        end_mm: hit.pos,
                        wavelength_nm: lambda_nm,
                        color_rgb: rgb,
                        intensity: throughput,
                    });
                }

                let mat = scene.materials.get(hit.mat_index as usize).copied().unwrap_or_default();

                let mut n = hit.normal;
                if mat.roughness > 1e-4 {
                    n = perturb_normal(n, mat.roughness, &mut rng);
                }

                match mat.kind {
                    k if k == OpticalSurfaceKind::Absorber as u32 => break,
                    k if k == OpticalSurfaceKind::Mirror as u32 => {
                        dir = reflect3(dir, n);
                        origin = offset_pt(hit.pos, hit.geom_normal, EPS_OFFSET);
                        throughput *= mat.reflectivity.clamp(0.0, 1.0);
                    }
                    k if k == OpticalSurfaceKind::Diffuse as u32 => {
                        dir = cosine_hemisphere(n, &mut rng);
                        origin = offset_pt(hit.pos, hit.geom_normal, EPS_OFFSET);
                        throughput *= mat.reflectivity.clamp(0.0, 1.0);
                    }
                    _ => {
                        // Dielectric: Snell + Fresnel + TIR
                        let mat_ior = mat.ior_at_wavelength_nm(lambda_nm);
                        let (n1, n2) =
                            if hit.front_face { (current_ior, mat_ior) } else { (mat_ior, 1.0) };
                        let eta = n1 / n2;
                        let cos_i = (-dot3(dir, n)).clamp(0.0, 1.0);
                        let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
                        let fresnel = if sin2_t >= 1.0 {
                            1.0
                        } else {
                            let cos_t = (1.0 - sin2_t).sqrt();
                            fresnel_unpolarized(n1, n2, cos_i, cos_t)
                        };

                        let u_rand = rand_f32(&mut rng);
                        if sin2_t >= 1.0 || u_rand < fresnel {
                            // Reflect (TIR or Fresnel reflection)
                            dir = reflect3(dir, n);
                            origin = offset_pt(hit.pos, hit.geom_normal, EPS_OFFSET);
                        } else {
                            // Refract across interface
                            let cos_t = (1.0 - sin2_t).sqrt();
                            let refract_dir = normalize3([
                                eta * dir[0] + (eta * cos_i - cos_t) * n[0],
                                eta * dir[1] + (eta * cos_i - cos_t) * n[1],
                                eta * dir[2] + (eta * cos_i - cos_t) * n[2],
                            ]);
                            dir = refract_dir;
                            origin = offset_pt(hit.pos, hit.geom_normal, -EPS_OFFSET);
                            if hit.front_face {
                                current_ior = mat_ior;
                                medium_absorption = mat.absorption.max(0.0);
                            } else {
                                current_ior = 1.0;
                                medium_absorption = 0.0;
                            }
                            bounced_glass = true;
                        }
                    }
                }
            }
            acc
        })
        .reduce(make_accum, |mut a, b| {
            a.rays.extend(b.rays);
            a.focal_samples.extend(b.focal_samples);
            for (sa, sb) in a.screens.iter_mut().zip(b.screens.into_iter()) {
                for (ca, cb) in sa.hdr.iter_mut().zip(sb.hdr.into_iter()) {
                    ca[0] += cb[0];
                    ca[1] += cb[1];
                    ca[2] += cb[2];
                }
                sa.hit_count += sb.hit_count;
                sa.sum_x += sb.sum_x;
                sa.sum_y += sb.sum_y;
                sa.sum_x2 += sb.sum_x2;
                sa.sum_y2 += sb.sum_y2;
                sa.sum_w += sb.sum_w;
            }
            a
        });

    let mut total_screen_hits = 0u64;
    let mut primary_rms_mm = 0.0f32;
    let mut screens_out = Vec::with_capacity(scene.screens.len());
    for (si, (sc, sa)) in scene.screens.iter().zip(merged.screens.iter()).enumerate() {
        let res = sc.resolution.clamp(16, 1024);
        let (rgba, peak) = tonemap_screen_buffer(&sa.hdr, res, res, scene.exposure);
        total_screen_hits += sa.hit_count;
        let (cx, cy, rms) = if sa.sum_w > 1e-12 {
            let mx = sa.sum_x / sa.sum_w;
            let my = sa.sum_y / sa.sum_w;
            let var_x = (sa.sum_x2 / sa.sum_w - mx * mx).max(0.0);
            let var_y = (sa.sum_y2 / sa.sum_w - my * my).max(0.0);
            (mx as f32, my as f32, (var_x + var_y).sqrt() as f32)
        } else {
            (0.0, 0.0, 0.0)
        };
        if si == 0 {
            primary_rms_mm = rms;
        }
        screens_out.push(ScreenCapture {
            screen_id: sc.id.clone(),
            width: res,
            height: res,
            rgba,
            hit_count: sa.hit_count,
            centroid_mm: [cx, cy],
            rms_spot_mm: rms,
            peak_irradiance: peak,
        });
    }

    let transmission_pct = if total_rays_traced > 0 {
        (total_screen_hits as f32 / total_rays_traced as f32) * 100.0
    } else {
        0.0
    };

    let estimated_focal_length_mm = if !merged.focal_samples.is_empty() {
        let mut s = merged.focal_samples;
        s.sort_by(|a, b| a.total_cmp(b));
        Some(s[s.len() / 2])
    } else {
        None
    };

    OpticsResult {
        rays: merged.rays,
        screens: screens_out,
        total_rays_traced,
        total_screen_hits,
        transmission_pct,
        rms_spot_um: primary_rms_mm * 1000.0,
        estimated_focal_length_mm,
        backend: "CPU (Rayon)",
        solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

pub(crate) fn sample_light_ray(
    light: &LightSource,
    ray_idx: u32,
    ray_count: u32,
    rng: &mut u32,
) -> ([f32; 3], [f32; 3], f32) {
    let dir_axis = normalize3(light.dir);
    let right = normalize3(cross3(dir_axis, light.up));
    let up = normalize3(cross3(right, dir_axis));
    let rad = (light.beam_diameter_mm * 0.5).max(0.0);

    let lambda_nm = match light.wavelength_mode {
        WavelengthMode::Mono => light.wavelength_nm.clamp(380.0, 750.0),
        WavelengthMode::Rgb => match ray_idx % 3 {
            0 => 656.3, // Red (Fraunhofer C)
            1 => 587.6, // Green-yellow (d)
            _ => 486.1, // Blue (F)
        },
        WavelengthMode::Spectrum => {
            let t = (ray_idx as f32 + rand_f32(rng)) / (ray_count.max(1) as f32);
            400.0 + t.clamp(0.0, 1.0) * 280.0
        }
    };

    // Stratified golden-angle disk sampling for clean fan/aperture coverage.
    let u = (ray_idx as f32 + 0.5) / (ray_count.max(1) as f32);
    let r_disk = rad * u.sqrt();
    let theta = (ray_idx as f32) * 2.3999632; // golden angle

    match light.kind {
        LightKind::Collimated => {
            let ox = r_disk * theta.cos();
            let oy = r_disk * theta.sin();
            let origin = [
                light.origin_mm[0] + right[0] * ox + up[0] * oy,
                light.origin_mm[1] + right[1] * ox + up[1] * oy,
                light.origin_mm[2] + right[2] * ox + up[2] * oy,
            ];
            let div = light.divergence_deg.to_radians() * 0.5;
            let d = if div > 1e-5 {
                let a = rand_f32(rng) * 2.0 * PI;
                let s = rand_f32(rng).sqrt() * div.sin();
                normalize3([
                    dir_axis[0] + right[0] * s * a.cos() + up[0] * s * a.sin(),
                    dir_axis[1] + right[1] * s * a.cos() + up[1] * s * a.sin(),
                    dir_axis[2] + right[2] * s * a.cos() + up[2] * s * a.sin(),
                ])
            } else {
                dir_axis
            };
            (origin, d, lambda_nm)
        }
        LightKind::Slit => {
            let t = (ray_idx as f32 + 0.5) / (ray_count.max(1) as f32) * 2.0 - 1.0;
            let ox = rad * t;
            let origin = [
                light.origin_mm[0] + right[0] * ox,
                light.origin_mm[1] + right[1] * ox,
                light.origin_mm[2] + right[2] * ox,
            ];
            (origin, dir_axis, lambda_nm)
        }
        LightKind::Point | LightKind::Cone => {
            let half_angle = if light.kind == LightKind::Point {
                (light.divergence_deg.max(30.0) * 0.5).to_radians()
            } else {
                (light.divergence_deg.clamp(1.0, 170.0) * 0.5).to_radians()
            };
            let cos_max = half_angle.cos();
            let cos_t = 1.0 - u * (1.0 - cos_max);
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let d = normalize3([
                dir_axis[0] * cos_t + (right[0] * theta.cos() + up[0] * theta.sin()) * sin_t,
                dir_axis[1] * cos_t + (right[1] * theta.cos() + up[1] * theta.sin()) * sin_t,
                dir_axis[2] * cos_t + (right[2] * theta.cos() + up[2] * theta.sin()) * sin_t,
            ]);
            (light.origin_mm, d, lambda_nm)
        }
    }
}

fn intersect_screen(
    orig: [f32; 3],
    dir: [f32; 3],
    sc: &OpticalScreen,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32, [f32; 3])> {
    let denom = dot3(dir, sc.normal);
    if denom.abs() < 1e-7 {
        return None;
    }
    let t = dot3(sub3(sc.origin_mm, orig), sc.normal) / denom;
    if t < t_min || t > t_max {
        return None;
    }
    let hp = [orig[0] + dir[0] * t, orig[1] + dir[1] * t, orig[2] + dir[2] * t];
    let rel = sub3(hp, sc.origin_mm);
    let sx = dot3(rel, sc.right);
    let sy = dot3(rel, sc.up);
    if sx.abs() <= sc.width_mm * 0.5 && sy.abs() <= sc.height_mm * 0.5 {
        Some((t, sx, sy, hp))
    } else {
        None
    }
}

fn axis_crossing_distance(
    ray_orig: [f32; 3],
    ray_dir: [f32; 3],
    axis_orig: [f32; 3],
    axis_dir: [f32; 3],
) -> Option<f32> {
    let a = normalize3(axis_dir);
    let d = normalize3(ray_dir);
    let w0 = sub3(ray_orig, axis_orig);
    let b = dot3(d, a);
    let denom = 1.0 - b * b;
    if denom < 1e-6 {
        return None;
    }
    let c = dot3(d, w0);
    let e = dot3(a, w0);
    let t_ray = (b * e - c) / denom;
    let t_axis = (e - b * c) / denom;
    if t_ray > 0.0 { Some(t_axis) } else { None }
}

#[inline]
fn fresnel_unpolarized(n1: f32, n2: f32, cos_i: f32, cos_t: f32) -> f32 {
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t).max(1e-7);
    let rp = (n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i).max(1e-7);
    (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
}

#[inline]
fn reflect3(d: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let k = 2.0 * dot3(d, n);
    normalize3([d[0] - k * n[0], d[1] - k * n[1], d[2] - k * n[2]])
}

#[inline]
fn offset_pt(p: [f32; 3], n: [f32; 3], eps: f32) -> [f32; 3] {
    [p[0] + n[0] * eps, p[1] + n[1] * eps, p[2] + n[2] * eps]
}

fn perturb_normal(n: [f32; 3], roughness: f32, rng: &mut u32) -> [f32; 3] {
    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize3(cross3(up, n));
    let b = normalize3(cross3(n, t));
    let a = rand_f32(rng) * 2.0 * PI;
    let r = roughness.clamp(0.0, 1.0) * rand_f32(rng).sqrt();
    normalize3([
        n[0] + (t[0] * a.cos() + b[0] * a.sin()) * r,
        n[1] + (t[1] * a.cos() + b[1] * a.sin()) * r,
        n[2] + (t[2] * a.cos() + b[2] * a.sin()) * r,
    ])
}

fn cosine_hemisphere(n: [f32; 3], rng: &mut u32) -> [f32; 3] {
    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize3(cross3(up, n));
    let b = normalize3(cross3(n, t));
    let u1 = rand_f32(rng);
    let u2 = rand_f32(rng);
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let z = (1.0 - u1).max(0.0).sqrt();
    normalize3([
        t[0] * r * phi.cos() + b[0] * r * phi.sin() + n[0] * z,
        t[1] * r * phi.cos() + b[1] * r * phi.sin() + n[1] * z,
        t[2] * r * phi.cos() + b[2] * r * phi.sin() + n[2] * z,
    ])
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x.max(1)
}

#[inline]
fn rand_f32(state: &mut u32) -> f32 {
    *state = hash_u32(*state);
    (*state as f32) * (1.0 / 4294967296.0)
}
