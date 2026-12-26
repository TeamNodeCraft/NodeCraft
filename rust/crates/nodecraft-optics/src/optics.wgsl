// Pure WGSL GPU Compute Optical Ray Tracer & Lumia Caustics Solver.
// Traverses the exact same 32-byte flat SAH BVH built by `nodecraft_optics::bvh`,
// evaluates Snell + TIR + Fresnel + Cauchy dispersion + Beer-Lambert + roughness,
// and atomically accumulates spectral RGB irradiance into the screen buffer.

struct Vertex {
    pos: vec3<f32>,
    _pad0: f32,
    normal: vec3<f32>,
    _pad1: f32,
};

struct Triangle {
    v0: u32,
    v1: u32,
    v2: u32,
    mat_index: u32,
};

struct BvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct Material {
    ior_d: f32,
    abbe: f32,
    absorption: f32,
    roughness: f32,
    reflectivity: f32,
    kind: u32,
    _pad0: u32,
    _pad1: u32,
};

struct Uniforms {
    light_origin: vec4<f32>,    // xyz = origin, w = beam_diameter
    light_dir: vec4<f32>,       // xyz = dir, w = divergence_rad
    light_up: vec4<f32>,        // xyz = up, w = intensity
    light_params: vec4<u32>,    // x = kind, y = wavelength_mode, z = total_rays, w = max_bounces
    light_wave: vec4<f32>,      // x = wavelength_nm, y = seed, z = node_count, w = 0
    screen_origin: vec4<f32>,   // xyz = origin, w = width_mm
    screen_right: vec4<f32>,    // xyz = right, w = height_mm
    screen_up: vec4<f32>,       // xyz = up, w = resolution (f32)
    screen_normal: vec4<f32>,   // xyz = normal, w = 0
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(3) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
// Fixed-point atomic RGB + hit count per pixel (4 x u32 per pixel: r, g, b, hits)
@group(0) @binding(5) var<storage, read_write> screen_accum: array<atomic<u32>>;

const EPS_OFFSET: f32 = 0.001;
const PI: f32 = 3.14159265359;
const FIXED_SCALE: f32 = 1024.0;

fn hash_u32(v_in: u32) -> u32 {
    var x = v_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return max(x, 1u);
}

fn rand_f32(state: ptr<function, u32>) -> f32 {
    *state = hash_u32(*state);
    return f32(*state) * (1.0 / 4294967296.0);
}

fn wavelength_to_rgb(l: f32) -> vec3<f32> {
    var rgb = vec3<f32>(1.0, 1.0, 1.0);
    if (l >= 380.0 && l < 440.0) {
        rgb = vec3<f32>(-(l - 440.0) / 60.0, 0.0, 1.0);
    } else if (l >= 440.0 && l < 490.0) {
        rgb = vec3<f32>(0.0, (l - 440.0) / 50.0, 1.0);
    } else if (l >= 490.0 && l < 510.0) {
        rgb = vec3<f32>(0.0, 1.0, -(l - 510.0) / 20.0);
    } else if (l >= 510.0 && l < 580.0) {
        rgb = vec3<f32>((l - 510.0) / 70.0, 1.0, 0.0);
    } else if (l >= 580.0 && l < 645.0) {
        rgb = vec3<f32>(1.0, -(l - 645.0) / 65.0, 0.0);
    } else if (l >= 645.0 && l <= 750.0) {
        rgb = vec3<f32>(1.0, 0.0, 0.0);
    }
    var factor = 1.0;
    if (l >= 380.0 && l < 420.0) {
        factor = 0.3 + 0.7 * (l - 380.0) / 40.0;
    } else if (l > 680.0 && l <= 750.0) {
        factor = 0.3 + 0.7 * (750.0 - l) / 70.0;
    }
    return rgb * factor;
}

fn ior_at_lambda(mat: Material, lambda_nm: f32) -> f32 {
    let nd = max(mat.ior_d, 1.0);
    if (mat.abbe <= 1.0) {
        return nd;
    }
    let inv_f2 = 1.0 / (0.48613 * 0.48613);
    let inv_c2 = 1.0 / (0.65627 * 0.65627);
    let inv_d2 = 1.0 / (0.58756 * 0.58756);
    let b = (nd - 1.0) / (mat.abbe * (inv_f2 - inv_c2));
    let a = nd - b * inv_d2;
    let lam = clamp(lambda_nm * 0.001, 0.35, 1.5);
    return max(a + b / (lam * lam), 1.0);
}

fn aabb_hit(lo: vec3<f32>, hi: vec3<f32>, orig: vec3<f32>, inv_dir: vec3<f32>, tmin: f32, tmax: f32) -> bool {
    let t0 = (lo - orig) * inv_dir;
    let t1 = (hi - orig) * inv_dir;
    let near = min(t0, t1);
    let far = max(t0, t1);
    let enter = max(tmin, max(near.x, max(near.y, near.z)));
    let exit = min(tmax, min(far.x, min(far.y, far.z)));
    return exit >= enter;
}

struct Hit {
    t: f32,
    pos: vec3<f32>,
    normal: vec3<f32>,
    geom_normal: vec3<f32>,
    mat_index: u32,
    front_face: bool,
    valid: bool,
};

fn intersect_bvh(orig: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max_in: f32) -> Hit {
    var res: Hit;
    res.valid = false;
    res.t = t_max_in;
    if (u.light_wave.z < 0.5) {
        return res;
    }
    let inv_dir = vec3<f32>(
        select(1e12, 1.0 / dir.x, abs(dir.x) > 1e-12),
        select(1e12, 1.0 / dir.y, abs(dir.y) > 1e-12),
        select(1e12, 1.0 / dir.z, abs(dir.z) > 1e-12),
    );
    var stack: array<u32, 48>;
    var sp: i32 = 0;
    stack[0] = 0u;
    sp = 1;

    var best_t = t_max_in;
    var best_u = 0.0;
    var best_v = 0.0;
    var best_tri = 0u;
    var found = false;

    while (sp > 0) {
        sp = sp - 1;
        let node = bvh_nodes[stack[sp]];
        if (!aabb_hit(node.aabb_min, node.aabb_max, orig, inv_dir, t_min, best_t)) {
            continue;
        }
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end = first + node.tri_count;
            for (var i = first; i < end; i = i + 1u) {
                let tri = triangles[i];
                let p0 = vertices[tri.v0].pos;
                let p1 = vertices[tri.v1].pos;
                let p2 = vertices[tri.v2].pos;
                let e1 = p1 - p0;
                let e2 = p2 - p0;
                let pvec = cross(dir, e2);
                let det = dot(e1, pvec);
                if (abs(det) < 1e-9) {
                    continue;
                }
                let inv_det = 1.0 / det;
                let tvec = orig - p0;
                let bu = dot(tvec, pvec) * inv_det;
                if (bu < 0.0 || bu > 1.0) {
                    continue;
                }
                let qvec = cross(tvec, e1);
                let bv = dot(dir, qvec) * inv_det;
                if (bv < 0.0 || bu + bv > 1.0) {
                    continue;
                }
                let t = dot(e2, qvec) * inv_det;
                if (t >= t_min && t <= best_t) {
                    best_t = t;
                    best_u = bu;
                    best_v = bv;
                    best_tri = i;
                    found = true;
                }
            }
        } else {
            if (sp + 2 <= 48) {
                stack[sp] = node.left_or_first + 1u;
                stack[sp + 1] = node.left_or_first;
                sp = sp + 2;
            }
        }
    }

    if (!found) {
        return res;
    }
    let tri = triangles[best_tri];
    let v0 = vertices[tri.v0];
    let v1 = vertices[tri.v1];
    let v2 = vertices[tri.v2];
    let w = 1.0 - best_u - best_v;
    let gn = normalize(cross(v1.pos - v0.pos, v2.pos - v0.pos));
    var sn = normalize(w * v0.normal + best_u * v1.normal + best_v * v2.normal);
    if (dot(sn, gn) < 0.0) {
        sn = -sn;
    }
    let front = dot(dir, gn) < 0.0;
    res.t = best_t;
    res.pos = orig + dir * best_t;
    res.normal = select(-sn, sn, front);
    res.geom_normal = select(-gn, gn, front);
    res.mat_index = tri.mat_index;
    res.front_face = front;
    res.valid = true;
    return res;
}

fn fresnel_unpolarized(n1: f32, n2: f32, cos_i: f32, cos_t: f32) -> f32 {
    let rs = (n1 * cos_i - n2 * cos_t) / max(n1 * cos_i + n2 * cos_t, 1e-7);
    let rp = (n1 * cos_t - n2 * cos_i) / max(n1 * cos_t + n2 * cos_i, 1e-7);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

fn perturb_normal(n: vec3<f32>, roughness: f32, rng: ptr<function, u32>) -> vec3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.9);
    let t = normalize(cross(up, n));
    let b = normalize(cross(n, t));
    let a = rand_f32(rng) * 2.0 * PI;
    let r = clamp(roughness, 0.0, 1.0) * sqrt(rand_f32(rng));
    return normalize(n + (t * cos(a) + b * sin(a)) * r);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_idx = gid.x;
    let total_rays = u.light_params.z;
    if (ray_idx >= total_rays) {
        return;
    }

    var rng = hash_u32(ray_idx * 2654435761u ^ u32(u.light_wave.y));
    let dir_axis = normalize(u.light_dir.xyz);
    let right = normalize(cross(dir_axis, u.light_up.xyz));
    let up = normalize(cross(right, dir_axis));
    let rad = max(u.light_origin.w * 0.5, 0.0);

    var lambda_nm = u.light_wave.x;
    if (u.light_params.y == 1u) {
        let m = ray_idx % 3u;
        lambda_nm = select(select(486.1, 587.6, m == 1u), 656.3, m == 0u);
    } else if (u.light_params.y == 2u) {
        let t = (f32(ray_idx) + rand_f32(&rng)) / max(f32(total_rays), 1.0);
        lambda_nm = 400.0 + clamp(t, 0.0, 1.0) * 280.0;
    }
    let rgb = wavelength_to_rgb(lambda_nm);

    let frac = (f32(ray_idx) + 0.5) / max(f32(total_rays), 1.0);
    let r_disk = rad * sqrt(frac);
    let theta = f32(ray_idx) * 2.3999632;

    var origin = u.light_origin.xyz;
    var dir = dir_axis;
    if (u.light_params.x == 0u) {
        // Collimated
        origin = origin + right * (r_disk * cos(theta)) + up * (r_disk * sin(theta));
        let div = u.light_dir.w * 0.5;
        if (div > 1e-5) {
            let a = rand_f32(&rng) * 2.0 * PI;
            let s = sqrt(rand_f32(&rng)) * sin(div);
            dir = normalize(dir_axis + right * (s * cos(a)) + up * (s * sin(a)));
        }
    } else if (u.light_params.x == 3u) {
        // Slit
        let t = frac * 2.0 - 1.0;
        origin = origin + right * (rad * t);
    } else {
        // Point or Cone
        let half_ang = clamp(u.light_dir.w * 0.5, 0.01, 1.5);
        let cos_t = 1.0 - frac * (1.0 - cos(half_ang));
        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
        dir = normalize(dir_axis * cos_t + (right * cos(theta) + up * sin(theta)) * sin_t);
    }

    var throughput = max(u.light_up.w, 0.01);
    var current_ior = 1.0;
    var med_abs = 0.0;
    let max_bounces = min(u.light_params.w, 32u);
    let res = u32(u.screen_up.w);

    for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        if (throughput < 0.001) {
            break;
        }
        let hit = intersect_bvh(origin, dir, EPS_OFFSET, 1e5);
        let mesh_t = select(1e5, hit.t, hit.valid);

        // Intersect optical screen plane
        let denom = dot(dir, u.screen_normal.xyz);
        if (abs(denom) > 1e-7) {
            let st = dot(u.screen_origin.xyz - origin, u.screen_normal.xyz) / denom;
            if (st >= EPS_OFFSET && st < mesh_t) {
                let hp = origin + dir * st;
                let rel = hp - u.screen_origin.xyz;
                let sx = dot(rel, u.screen_right.xyz);
                let sy = dot(rel, u.screen_up.xyz);
                if (abs(sx) <= u.screen_origin.w * 0.5 && abs(sy) <= u.screen_right.w * 0.5) {
                    if (med_abs > 0.0) {
                        throughput = throughput * exp(-med_abs * st);
                    }
                    let su = clamp(sx / u.screen_origin.w + 0.5, 0.0, 0.999999);
                    let sv = clamp(sy / u.screen_right.w + 0.5, 0.0, 0.999999);
                    let px = u32(su * f32(res));
                    let py = u32(clamp((1.0 - sv) * f32(res), 0.0, f32(res - 1u)));
                    let base = (py * res + px) * 4u;
                    atomicAdd(&screen_accum[base + 0u], u32(max(rgb.x * throughput * FIXED_SCALE, 0.0)));
                    atomicAdd(&screen_accum[base + 1u], u32(max(rgb.y * throughput * FIXED_SCALE, 0.0)));
                    atomicAdd(&screen_accum[base + 2u], u32(max(rgb.z * throughput * FIXED_SCALE, 0.0)));
                    atomicAdd(&screen_accum[base + 3u], 1u);
                    break;
                }
            }
        }

        if (!hit.valid) {
            break;
        }
        if (med_abs > 0.0) {
            throughput = throughput * exp(-med_abs * hit.t);
        }

        let mat = materials[hit.mat_index];
        var n = hit.normal;
        if (mat.roughness > 0.0001) {
            n = perturb_normal(n, mat.roughness, &rng);
        }

        if (mat.kind == 3u) {
            break;
        } else if (mat.kind == 1u) {
            dir = normalize(reflect(dir, n));
            origin = hit.pos + hit.geom_normal * EPS_OFFSET;
            throughput = throughput * clamp(mat.reflectivity, 0.0, 1.0);
        } else if (mat.kind == 2u) {
            dir = perturb_normal(n, 0.9, &rng);
            origin = hit.pos + hit.geom_normal * EPS_OFFSET;
            throughput = throughput * clamp(mat.reflectivity, 0.0, 1.0);
        } else {
            let mat_ior = ior_at_lambda(mat, lambda_nm);
            let n1 = select(mat_ior, current_ior, hit.front_face);
            let n2 = select(1.0, mat_ior, hit.front_face);
            let eta = n1 / n2;
            let cos_i = clamp(-dot(dir, n), 0.0, 1.0);
            let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
            var fresnel = 1.0;
            if (sin2_t < 1.0) {
                fresnel = fresnel_unpolarized(n1, n2, cos_i, sqrt(1.0 - sin2_t));
            }
            if (sin2_t >= 1.0 || rand_f32(&rng) < fresnel) {
                dir = normalize(reflect(dir, n));
                origin = hit.pos + hit.geom_normal * EPS_OFFSET;
            } else {
                let cos_t = sqrt(1.0 - sin2_t);
                dir = normalize(eta * dir + (eta * cos_i - cos_t) * n);
                origin = hit.pos - hit.geom_normal * EPS_OFFSET;
                if (hit.front_face) {
                    current_ior = mat_ior;
                    med_abs = max(mat.absorption, 0.0);
                } else {
                    current_ior = 1.0;
                    med_abs = 0.0;
                }
            }
        }
    }
}
