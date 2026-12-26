//! Binned-SAH Binary BVH over tessellated B-Rep sidecar meshes with smooth
//! interpolated B-Rep vertex normals.
//!
//! All data structures are `#[repr(C)]` 16-byte aligned (`bytemuck::Pod`) so
//! the exact same BVH buffers power both the Rayon CPU ray tracer and the
//! `wgpu` WGSL compute shader.

use bytemuck::{Pod, Zeroable};

const SAH_BINS: usize = 12;
const LEAF_SIZE: usize = 4;

/// 32-byte GPU/CPU vertex carrying world position and exact B-Rep surface normal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct OpticsVertex {
    pub pos: [f32; 3],
    pub _pad0: f32,
    pub normal: [f32; 3],
    pub _pad1: f32,
}

impl OpticsVertex {
    #[must_use]
    pub const fn new(pos: [f32; 3], normal: [f32; 3]) -> Self {
        Self { pos, _pad0: 0.0, normal, _pad1: 0.0 }
    }
}

/// 16-byte triangle index + material index record.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct OpticsTriangle {
    pub v0: u32,
    pub v1: u32,
    pub v2: u32,
    pub mat_index: u32,
}

/// 32-byte flat binary BVH node (Aila-Laine layout, 2 nodes per cache line).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct OpticsBvhNode {
    pub aabb_min: [f32; 3],
    /// Internal (`tri_count == 0`): left child index (`right = left + 1`).
    /// Leaf (`tri_count > 0`): first triangle index in `triangles`.
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub t: f32,
    pub pos: [f32; 3],
    /// Smooth barycentric-interpolated B-Rep normal (unit length, outward).
    pub normal: [f32; 3],
    /// Geometric face normal (unit length, outward).
    pub geom_normal: [f32; 3],
    pub mat_index: u32,
    pub front_face: bool,
}

#[derive(Clone, Debug, Default)]
pub struct OpticsBvh {
    pub vertices: Vec<OpticsVertex>,
    pub triangles: Vec<OpticsTriangle>,
    pub nodes: Vec<OpticsBvhNode>,
}

impl OpticsBvh {
    /// Build a binned-SAH binary BVH from world-space vertices and triangles.
    #[must_use]
    pub fn build(vertices: Vec<OpticsVertex>, mut triangles: Vec<OpticsTriangle>) -> Self {
        if triangles.is_empty() {
            return Self { vertices, triangles, nodes: Vec::new() };
        }
        let n = triangles.len();
        let mut nodes = Vec::with_capacity(n * 2);
        nodes.push(OpticsBvhNode::default());

        let mut centroids: Vec<[f32; 3]> = triangles
            .iter()
            .map(|tri| {
                let p0 = vertices[tri.v0 as usize].pos;
                let p1 = vertices[tri.v1 as usize].pos;
                let p2 = vertices[tri.v2 as usize].pos;
                [
                    (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                    (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                    (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
                ]
            })
            .collect();

        let (bmin, bmax) = bounds_of_slice(&vertices, &triangles);
        nodes[0] =
            OpticsBvhNode { aabb_min: bmin, left_or_first: 0, aabb_max: bmax, tri_count: n as u32 };
        subdivide(0, &vertices, &mut triangles, &mut centroids, &mut nodes, 0);
        Self { vertices, triangles, nodes }
    }

    /// Intersect a ray `(origin, dir)` in `[t_min, t_max]` against the BVH.
    #[must_use]
    pub fn intersect(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        mut t_max: f32,
    ) -> Option<RayHit> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = [
            if dir[0].abs() > 1e-12 { 1.0 / dir[0] } else { f32::INFINITY.copysign(dir[0]) },
            if dir[1].abs() > 1e-12 { 1.0 / dir[1] } else { f32::INFINITY.copysign(dir[1]) },
            if dir[2].abs() > 1e-12 { 1.0 / dir[2] } else { f32::INFINITY.copysign(dir[2]) },
        ];

        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut best: Option<(f32, f32, f32, u32)> = None; // (t, u, v, tri_idx)

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if !aabb_hit(node.aabb_min, node.aabb_max, origin, inv_dir, t_min, t_max) {
                continue;
            }
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    let tri = &self.triangles[idx];
                    let p0 = self.vertices[tri.v0 as usize].pos;
                    let p1 = self.vertices[tri.v1 as usize].pos;
                    let p2 = self.vertices[tri.v2 as usize].pos;
                    if let Some((t, u, v)) = moller_trumbore(origin, dir, p0, p1, p2, t_min, t_max)
                    {
                        t_max = t;
                        best = Some((t, u, v, idx as u32));
                    }
                }
            } else {
                let left = node.left_or_first;
                let right = left + 1;
                let d_left =
                    aabb_hit_dist(self.nodes[left as usize], origin, inv_dir, t_min, t_max);
                let d_right =
                    aabb_hit_dist(self.nodes[right as usize], origin, inv_dir, t_min, t_max);
                match (d_left, d_right) {
                    (Some(dl), Some(dr)) => {
                        if dl < dr {
                            if sp + 2 <= stack.len() {
                                stack[sp] = right;
                                stack[sp + 1] = left;
                                sp += 2;
                            }
                        } else if sp + 2 <= stack.len() {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = left;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = right;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        let (t, u, v, tri_idx) = best?;
        let tri = &self.triangles[tri_idx as usize];
        let v0 = &self.vertices[tri.v0 as usize];
        let v1 = &self.vertices[tri.v1 as usize];
        let v2 = &self.vertices[tri.v2 as usize];
        let w = 1.0 - u - v;
        let e1 = sub3(v1.pos, v0.pos);
        let e2 = sub3(v2.pos, v0.pos);
        let geom_n = normalize3(cross3(e1, e2));
        let interp_n = normalize3([
            w * v0.normal[0] + u * v1.normal[0] + v * v2.normal[0],
            w * v0.normal[1] + u * v1.normal[1] + v * v2.normal[1],
            w * v0.normal[2] + u * v1.normal[2] + v * v2.normal[2],
        ]);
        // Keep smooth normal in the same hemisphere as the geometric normal.
        let smooth_n = if dot3(interp_n, geom_n) >= 0.0 { interp_n } else { neg3(interp_n) };
        let front_face = dot3(dir, geom_n) < 0.0;
        let normal = if front_face { smooth_n } else { neg3(smooth_n) };
        let geom_normal = if front_face { geom_n } else { neg3(geom_n) };
        let pos = [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t];
        Some(RayHit { t, pos, normal, geom_normal, mat_index: tri.mat_index, front_face })
    }
}

fn subdivide(
    node_idx: usize,
    vertices: &[OpticsVertex],
    triangles: &mut [OpticsTriangle],
    centroids: &mut [[f32; 3]],
    nodes: &mut Vec<OpticsBvhNode>,
    depth: usize,
) {
    let node = nodes[node_idx];
    let first = node.left_or_first as usize;
    let count = node.tri_count as usize;
    if count <= LEAF_SIZE || depth >= 36 {
        return;
    }

    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for c in &centroids[first..first + count] {
        for a in 0..3 {
            cmin[a] = cmin[a].min(c[a]);
            cmax[a] = cmax[a].max(c[a]);
        }
    }

    let mut best_axis = 0usize;
    let mut best_pos = 0.0f32;
    let mut best_cost = f32::INFINITY;

    for axis in 0..3 {
        let extent = cmax[axis] - cmin[axis];
        if extent <= 1e-6 {
            continue;
        }
        let mut bin_min = [[f32::INFINITY; 3]; SAH_BINS];
        let mut bin_max = [[f32::NEG_INFINITY; 3]; SAH_BINS];
        let mut bin_cnt = [0u32; SAH_BINS];
        let scale = SAH_BINS as f32 / extent;

        for i in first..first + count {
            let b = (((centroids[i][axis] - cmin[axis]) * scale) as usize).min(SAH_BINS - 1);
            bin_cnt[b] += 1;
            let tri = &triangles[i];
            for &vi in &[tri.v0, tri.v1, tri.v2] {
                let p = vertices[vi as usize].pos;
                for a in 0..3 {
                    bin_min[b][a] = bin_min[b][a].min(p[a]);
                    bin_max[b][a] = bin_max[b][a].max(p[a]);
                }
            }
        }

        let mut left_area = [0.0f32; SAH_BINS - 1];
        let mut left_cnt = [0u32; SAH_BINS - 1];
        let mut lmin = [f32::INFINITY; 3];
        let mut lmax = [f32::NEG_INFINITY; 3];
        let mut lsum = 0u32;
        for b in 0..SAH_BINS - 1 {
            lsum += bin_cnt[b];
            left_cnt[b] = lsum;
            for a in 0..3 {
                lmin[a] = lmin[a].min(bin_min[b][a]);
                lmax[a] = lmax[a].max(bin_max[b][a]);
            }
            left_area[b] = if lsum > 0 { aabb_area(lmin, lmax) } else { 0.0 };
        }

        let mut rmin = [f32::INFINITY; 3];
        let mut rmax = [f32::NEG_INFINITY; 3];
        let mut rsum = 0u32;
        for b in (1..SAH_BINS).rev() {
            rsum += bin_cnt[b];
            for a in 0..3 {
                rmin[a] = rmin[a].min(bin_min[b][a]);
                rmax[a] = rmax[a].max(bin_max[b][a]);
            }
            let rarea = if rsum > 0 { aabb_area(rmin, rmax) } else { 0.0 };
            let cost = left_cnt[b - 1] as f32 * left_area[b - 1] + rsum as f32 * rarea;
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_pos = cmin[axis] + extent * (b as f32 / SAH_BINS as f32);
            }
        }
    }

    let parent_cost = count as f32 * aabb_area(node.aabb_min, node.aabb_max);
    if best_cost >= parent_cost {
        return;
    }

    // Partition in-place around best_pos on best_axis.
    let mut i = first;
    let mut j = first + count;
    while i < j {
        if centroids[i][best_axis] < best_pos {
            i += 1;
        } else {
            j -= 1;
            triangles.swap(i, j);
            centroids.swap(i, j);
        }
    }
    let left_count = i - first;
    if left_count == 0 || left_count == count {
        return;
    }

    let left_idx = nodes.len();
    let right_idx = left_idx + 1;
    let (lmin, lmax) = bounds_of_slice(vertices, &triangles[first..first + left_count]);
    let (rmin, rmax) = bounds_of_slice(vertices, &triangles[first + left_count..first + count]);
    nodes.push(OpticsBvhNode {
        aabb_min: lmin,
        left_or_first: first as u32,
        aabb_max: lmax,
        tri_count: left_count as u32,
    });
    nodes.push(OpticsBvhNode {
        aabb_min: rmin,
        left_or_first: (first + left_count) as u32,
        aabb_max: rmax,
        tri_count: (count - left_count) as u32,
    });
    nodes[node_idx].left_or_first = left_idx as u32;
    nodes[node_idx].tri_count = 0;

    subdivide(left_idx, vertices, triangles, centroids, nodes, depth + 1);
    subdivide(right_idx, vertices, triangles, centroids, nodes, depth + 1);
}

fn bounds_of_slice(vertices: &[OpticsVertex], tris: &[OpticsTriangle]) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for tri in tris {
        for &vi in &[tri.v0, tri.v1, tri.v2] {
            let p = vertices[vi as usize].pos;
            for a in 0..3 {
                bmin[a] = bmin[a].min(p[a]);
                bmax[a] = bmax[a].max(p[a]);
            }
        }
    }
    (bmin, bmax)
}

#[inline]
fn aabb_area(lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let dx = (hi[0] - lo[0]).max(0.0);
    let dy = (hi[1] - lo[1]).max(0.0);
    let dz = (hi[2] - lo[2]).max(0.0);
    2.0 * (dx * dy + dy * dz + dz * dx)
}

#[inline]
fn aabb_hit(
    lo: [f32; 3],
    hi: [f32; 3],
    orig: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    aabb_hit_dist_raw(lo, hi, orig, inv_dir, t_min, t_max).is_some()
}

#[inline]
fn aabb_hit_dist(
    node: OpticsBvhNode,
    orig: [f32; 3],
    inv_dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<f32> {
    aabb_hit_dist_raw(node.aabb_min, node.aabb_max, orig, inv_dir, t_min, t_max)
}

#[inline]
fn aabb_hit_dist_raw(
    lo: [f32; 3],
    hi: [f32; 3],
    orig: [f32; 3],
    inv_dir: [f32; 3],
    mut tmin: f32,
    mut tmax: f32,
) -> Option<f32> {
    for a in 0..3 {
        let t0 = (lo[a] - orig[a]) * inv_dir[a];
        let t1 = (hi[a] - orig[a]) * inv_dir[a];
        let (near, far) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
        tmin = tmin.max(near);
        tmax = tmax.min(far);
        if tmax < tmin {
            return None;
        }
    }
    Some(tmin)
}

#[inline]
fn moller_trumbore(
    orig: [f32; 3],
    dir: [f32; 3],
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det.abs() < 1e-9 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(orig, p0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t >= t_min && t <= t_max { Some((t, u, v)) } else { None }
}

#[inline]
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub(crate) fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
pub(crate) fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len > 1e-12 { [a[0] / len, a[1] / len, a[2] / len] } else { [0.0, 0.0, 1.0] }
}
