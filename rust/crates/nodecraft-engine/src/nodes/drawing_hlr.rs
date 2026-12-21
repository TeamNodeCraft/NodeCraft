//! Fast, scalable vector Hidden-Line Removal (HLR) over tessellated B-rep
//! display meshes, inspired by SolidCraft's `mesh_lines` architecture.
//!
//! For each realized body's `TessDisplay`:
//! 1. Extracts non-seam, non-smooth B-rep edge polylines (the sharp/crease edges).
//! 2. Welds mesh vertices by position and detects view-dependent silhouette edges
//!    where a front-facing triangle meets a back-facing or edge-on triangle (plus
//!    open boundaries), excluding edges already covered by drawn B-rep edges.
//! 3. Builds a two-level BVH (top-level bodies + per-body projected triangles)
//!    traversed front-to-back with early coverage termination.
//! 4. Computes exact linear triangle half-plane and depth-plane occlusion
//!    intervals `(lo, hi)` for every segment in parallel via `rayon`.
//! 5. Merges collinear projected segments via a sweep-line where visible strokes
//!    always take precedence over coincident hidden strokes.

use std::collections::{BTreeMap, HashMap};

use nodecraft_layers::TessDisplay;
use rayon::prelude::*;

/// Cosine threshold under which a triangle or vertex normal counts as edge-on
/// to the view direction (prevents bogus interior silhouettes on cylindrical or
/// filleted surfaces viewed along their axis).
const EDGE_ON: f64 = 1.0e-3;

/// Maximum occlusion BVH node visits per segment before bailing safely.
const MAX_VISITS_PER_SEGMENT: usize = 50_000;

/// Orthographic camera basis where `right × up = back` and `+back` points
/// toward the viewer (so depth `z = dot(p, back)` grows toward the eye).
#[derive(Clone, Copy, Debug)]
pub(crate) struct OrthoView {
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub back: [f64; 3],
}

impl OrthoView {
    pub(crate) fn from_basis(right: [f64; 3], up: [f64; 3], back: [f64; 3]) -> Self {
        Self { right, up, back }
    }

    #[inline]
    fn project(&self, p: [f64; 3]) -> [f64; 3] {
        [dot3(p, self.right), dot3(p, self.up), dot3(p, self.back)]
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    len3(sub3(a, b))
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn xy(p: [f64; 3]) -> [f64; 2] {
    [p[0], p[1]]
}

#[inline]
fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[derive(Clone, Copy, Debug)]
struct Aabb3 {
    min: [f64; 3],
    max: [f64; 3],
}

impl Aabb3 {
    const EMPTY: Self = Self { min: [f64::INFINITY; 3], max: [f64::NEG_INFINITY; 3] };

    #[inline]
    fn from_points(pts: &[[f64; 3]]) -> Self {
        let mut b = Self::EMPTY;
        for &p in pts {
            b.add(p);
        }
        b
    }

    #[inline]
    fn add(&mut self, p: [f64; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }

    #[inline]
    fn union(&self, other: &Self) -> Self {
        Self {
            min: [
                self.min[0].min(other.min[0]),
                self.min[1].min(other.min[1]),
                self.min[2].min(other.min[2]),
            ],
            max: [
                self.max[0].max(other.max[0]),
                self.max[1].max(other.max[1]),
                self.max[2].max(other.max[2]),
            ],
        }
    }

    #[inline]
    fn overlap_xy(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && other.min[0] <= self.max[0]
            && self.min[1] <= other.max[1]
            && other.min[1] <= self.max[1]
    }

    #[inline]
    fn center(&self) -> [f64; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    #[inline]
    fn size(&self) -> [f64; 3] {
        [self.max[0] - self.min[0], self.max[1] - self.min[1], self.max[2] - self.min[2]]
    }

    #[inline]
    fn diagonal(&self) -> f64 {
        let s = self.size();
        (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()
    }
}

struct BvhNode {
    bounds: Aabb3,
    start: usize,
    end: usize,
    children: Option<(usize, usize)>,
}

struct Bvh {
    nodes: Vec<BvhNode>,
    ids: Vec<usize>,
}

impl Bvh {
    fn new(boxes: &[Aabb3]) -> Self {
        let mut tree = Self { nodes: Vec::new(), ids: (0..boxes.len()).collect() };
        if !boxes.is_empty() {
            tree.build(boxes, 0, boxes.len());
        }
        tree
    }

    fn build(&mut self, boxes: &[Aabb3], start: usize, end: usize) -> usize {
        let mut b = Aabb3::EMPTY;
        for &id in &self.ids[start..end] {
            b = b.union(&boxes[id]);
        }
        let index = self.nodes.len();
        self.nodes.push(BvhNode { bounds: b, start, end, children: None });
        if end - start > 8 {
            let size = b.size();
            let axis = if size[0] > size[1] { 0 } else { 1 };
            let mid = start + (end - start) / 2;
            self.ids[start..end].select_nth_unstable_by(mid - start, |&a, &b_id| {
                let ca = boxes[a].center()[axis];
                let cb = boxes[b_id].center()[axis];
                ca.total_cmp(&cb).then_with(|| a.cmp(&b_id))
            });
            let left = self.build(boxes, start, mid);
            let right = self.build(boxes, mid, end);
            self.nodes[index].children = Some((left, right));
        }
        index
    }
}

struct WeldedEdge {
    vertices: [u32; 2],
    start: usize,
    end: usize,
}

/// View-independent prepared body geometry (welded adjacency + filtered B-rep
/// edges), built once per body and reused across all drawing views.
pub(crate) struct PreparedBody {
    positions: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    tri_face: Vec<u32>,
    drawn_edges: Vec<Vec<[f64; 3]>>,
    drawn_joins: Vec<[u32; 2]>,
    welded_edges: Vec<WeldedEdge>,
    incident: Vec<usize>,
}

/// View-independent prepared scene shared across all views of a drawing sheet.
pub(crate) struct PreparedScene {
    bodies: Vec<PreparedBody>,
    eps: f64,
}

#[inline]
fn quantize3(p: [f64; 3], eps: f64) -> [i64; 3] {
    [(p[0] / eps).round() as i64, (p[1] / eps).round() as i64, (p[2] / eps).round() as i64]
}

/// Weld 3D positions within `eps` by checking the point's own rounding cell and
/// its 26 neighbors so vertices on either side of a cell boundary still meet.
fn weld_positions(positions: &[[f64; 3]], eps: f64) -> Vec<[i64; 3]> {
    let mut first: HashMap<[i64; 3], [f64; 3]> = HashMap::with_capacity(positions.len());
    let mut keys = Vec::with_capacity(positions.len());
    for &p in positions {
        let own = quantize3(p, eps);
        let near = if first.contains_key(&own) {
            Some(own)
        } else {
            let mut found = None;
            'search: for dx in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dz in -1..=1i64 {
                        let cell = [
                            own[0].saturating_add(dx),
                            own[1].saturating_add(dy),
                            own[2].saturating_add(dz),
                        ];
                        if first.get(&cell).is_some_and(|&q| dist3(q, p) <= eps) {
                            found = Some(cell);
                            break 'search;
                        }
                    }
                }
            }
            found
        };
        keys.push(near.unwrap_or_else(|| {
            first.insert(own, p);
            own
        }));
    }
    keys
}

impl PreparedScene {
    /// Prepare all tessellated bodies once for multi-view HLR projection.
    pub(crate) fn new(displays: &[TessDisplay]) -> Self {
        let mut world_bounds = Aabb3::EMPTY;
        for d in displays {
            if !d.plan.faces.is_empty() {
                for face in &d.plan.faces {
                    for p in &face.positions {
                        world_bounds.add([p.x, p.y, p.z]);
                    }
                }
            } else {
                for p in &d.mesh.vertices {
                    world_bounds.add([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                }
            }
        }
        let scale =
            if world_bounds.min[0].is_finite() { world_bounds.diagonal().max(1.0) } else { 1.0 };
        let eps = scale * 1.0e-6;

        let bodies: Vec<PreparedBody> = displays.par_iter().map(|d| prepare_body(d, eps)).collect();

        Self { bodies, eps }
    }

    /// Project the scene into `view` and return `(visible, hidden)` 2D segments
    /// in Y-down canvas/SVG coordinates (`[u, -v]`).
    pub(crate) fn project_view(
        &self,
        view: OrthoView,
    ) -> (Vec<([f64; 2], [f64; 2])>, Vec<([f64; 2], [f64; 2])>) {
        if self.bodies.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let eps = self.eps;
        let depth_eps = (eps * 20.0).max(1.0e-5);

        // 1. Project every body in parallel: vertices, triangle BVH, facing,
        //    drawn B-rep edges, and mesh silhouettes.
        let projected: Vec<ProjectedBody> =
            self.bodies.par_iter().map(|body| project_body(body, view, eps)).collect();

        // 2. Build top-level body BVH sorted front-to-back by `max.z`.
        let body_boxes: Vec<Aabb3> = projected
            .iter()
            .map(|p| p.tri_bvh.nodes.first().map_or(Aabb3::EMPTY, |n| n.bounds))
            .collect();
        let mut body_bvh = Bvh::new(&body_boxes);
        for node in body_bvh.nodes.iter().filter(|n| n.children.is_none()) {
            body_bvh.ids[node.start..node.end].sort_unstable_by(|&a, &b| {
                body_boxes[b].max[2].total_cmp(&body_boxes[a].max[2]).then_with(|| a.cmp(&b))
            });
        }

        // 3. Collect all candidate 3D projected segments across all bodies and
        //    run front-to-back BVH occlusion in parallel chunks.
        let chunks: Vec<&[([f64; 3], [f64; 3])]> =
            projected.iter().flat_map(|p| p.segments.chunks(128)).collect();

        let raw_lines: Vec<Line2> = chunks
            .into_par_iter()
            .flat_map_iter(|chunk| {
                let mut out = Vec::with_capacity(chunk.len());
                for &(a, b) in chunk {
                    let seg_bounds = Aabb3::from_points(&[a, b]);
                    let mut query = OcclusionQuery {
                        projected: &projected,
                        body_bvh: &body_bvh,
                        depth_eps,
                        a,
                        b,
                        bounds: seg_bounds,
                        covered: Coverage::default(),
                        remaining: MAX_VISITS_PER_SEGMENT,
                    };
                    if !body_bvh.nodes.is_empty() {
                        query.visit_body_node(0);
                    }
                    let mut cursor = 0.0;
                    let mut emit = |lo: f64, hi: f64, hidden: bool| {
                        let pa = xy(lerp3(a, b, lo));
                        let pb = xy(lerp3(a, b, hi));
                        if dist2(pa, pb) > eps {
                            out.push(Line2 { a: pa, b: pb, hidden });
                        }
                    };
                    for &(lo, hi) in &query.covered.spans {
                        if lo > cursor {
                            emit(cursor, lo, false);
                        }
                        emit(lo, hi, true);
                        cursor = hi;
                    }
                    if cursor < 1.0 {
                        emit(cursor, 1.0, false);
                    }
                }
                out
            })
            .collect();

        // 4. Merge collinear overlapping segments (visible beats hidden).
        let merged = merge_lines(raw_lines, eps);

        let mut visible = Vec::new();
        let mut hidden = Vec::new();
        for line in merged {
            // Flip V so +up in 3D maps to -Y in SVG/canvas space.
            let seg = ([line.a[0], -line.a[1]], [line.b[0], -line.b[1]]);
            if line.hidden {
                hidden.push(seg);
            } else {
                visible.push(seg);
            }
        }
        (visible, hidden)
    }
}

fn prepare_body(display: &TessDisplay, eps: f64) -> PreparedBody {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut triangles = Vec::new();
    let mut tri_face = Vec::new();

    if !display.plan.faces.is_empty() {
        for face in &display.plan.faces {
            let base = positions.len() as u32;
            positions.extend(face.positions.iter().map(|p| [p.x, p.y, p.z]));
            if face.normals.len() == face.positions.len() {
                normals.extend(face.normals.iter().map(|n| [n.x, n.y, n.z]));
            } else {
                normals.extend(std::iter::repeat_n([0.0, 0.0, 0.0], face.positions.len()));
            }
            for &[i0, i1, i2] in &face.triangles {
                triangles.push([base + i0, base + i1, base + i2]);
                tri_face.push(face.face);
            }
        }
    } else {
        positions.extend(
            display
                .mesh
                .vertices
                .iter()
                .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]),
        );
        normals.resize(positions.len(), [0.0, 0.0, 0.0]);
        for &[i0, i1, i2] in &display.mesh.faces {
            triangles.push([i0, i1, i2]);
            tri_face.push(0);
        }
    }

    // Filter B-rep edges: draw non-seam, non-smooth edges (matching shaded view).
    let edge_count = display.plan.edges.len();
    let mut visibility = Vec::with_capacity(edge_count);
    let mut drawn_edges = Vec::new();
    for i in 0..edge_count {
        let is_seam = display.edge_classes.get(i).is_some_and(|c| c.is_seam())
            || (display.seam_edges.get(i).copied().unwrap_or(false)
                && !display.sharp_edges.get(i).copied().unwrap_or(false));
        let is_smooth = display.edge_classes.get(i).is_some_and(|c| c.is_smooth())
            || display.smooth_edges.get(i).copied().unwrap_or(false);
        let drawn = !is_seam && !is_smooth;
        visibility.push(drawn);
        if drawn && let Some(poly) = display.plan.edges.get(i) {
            drawn_edges.push(poly.iter().map(|p| [p.x, p.y, p.z]).collect());
        }
    }

    // Face pairs whose shared edges are all drawn — prevents silhouettes from
    // duplicating crisp B-rep boundary edges.
    let mut all_drawn: BTreeMap<[u32; 2], bool> = BTreeMap::new();
    for (faces, &drawn) in display.plan.edge_faces.iter().zip(&visibility) {
        if let [a, b] = faces.as_slice()
            && a != b
        {
            *all_drawn.entry([*a.min(b), *a.max(b)]).or_insert(true) &= drawn;
        }
    }
    let drawn_joins: Vec<[u32; 2]> =
        all_drawn.into_iter().filter_map(|(pair, all)| all.then_some(pair)).collect();

    // Weld triangle vertices and build edge-to-triangle adjacency for silhouette detection.
    let welded = weld_positions(&positions, eps);
    struct Side {
        key: [[i64; 3]; 2],
        vertices: [u32; 2],
        triangle: usize,
    }
    let mut sides = Vec::with_capacity(triangles.len() * 3);
    for (tri_idx, &[i0, i1, i2]) in triangles.iter().enumerate() {
        for (ia, ib) in [(i0, i1), (i1, i2), (i2, i0)] {
            let (Some(&ka), Some(&kb)) = (welded.get(ia as usize), welded.get(ib as usize)) else {
                continue;
            };
            if ka == kb {
                continue;
            }
            let (key, vertices) = if ka < kb { ([ka, kb], [ia, ib]) } else { ([kb, ka], [ib, ia]) };
            sides.push(Side { key, vertices, triangle: tri_idx });
        }
    }
    sides.sort_unstable_by(|a, b| a.key.cmp(&b.key).then_with(|| a.triangle.cmp(&b.triangle)));

    let mut welded_edges: Vec<WeldedEdge> = Vec::new();
    let mut incident = Vec::with_capacity(sides.len());
    let mut prev_key = None;
    for side in sides {
        if prev_key != Some(side.key) {
            welded_edges.push(WeldedEdge {
                vertices: side.vertices,
                start: incident.len(),
                end: incident.len(),
            });
            prev_key = Some(side.key);
        }
        incident.push(side.triangle);
        if let Some(edge) = welded_edges.last_mut() {
            edge.end = incident.len();
        }
    }

    PreparedBody {
        positions,
        normals,
        triangles,
        tri_face,
        drawn_edges,
        drawn_joins,
        welded_edges,
        incident,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Facing {
    Front,
    Back,
    EdgeOn,
}

struct ProjectedBody {
    proj_positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    tri_bvh: Bvh,
    segments: Vec<([f64; 3], [f64; 3])>,
}

fn project_body(body: &PreparedBody, view: OrthoView, eps: f64) -> ProjectedBody {
    let proj_positions: Vec<[f64; 3]> = body.positions.iter().map(|&p| view.project(p)).collect();

    let mut tri_boxes = Vec::with_capacity(body.triangles.len());
    let mut facing = Vec::with_capacity(body.triangles.len());

    for &[i0, i1, i2] in &body.triangles {
        let p0 = proj_positions[i0 as usize];
        let p1 = proj_positions[i1 as usize];
        let p2 = proj_positions[i2 as usize];
        tri_boxes.push(Aabb3::from_points(&[p0, p1, p2]));

        let n = cross3(sub3(p1, p0), sub3(p2, p0));
        let n_len = len3(n);
        let vert_edge_on = [i0, i1, i2].iter().all(|&vi| {
            let vn = body.normals[vi as usize];
            let vn_len = len3(vn);
            vn_len > 1.0e-12 && dot3(vn, view.back).abs() <= EDGE_ON * vn_len
        });
        let f = if n_len <= 1.0e-20 || n[2].abs() <= EDGE_ON * n_len || vert_edge_on {
            Facing::EdgeOn
        } else if n[2] > 0.0 {
            Facing::Front
        } else {
            Facing::Back
        };
        facing.push(f);
    }

    let tri_bvh = Bvh::new(&tri_boxes);

    let mut segments = Vec::new();
    let mut push_seg = |a: [f64; 3], b: [f64; 3]| {
        if dist2(xy(a), xy(b)) > eps {
            segments.push((a, b));
        }
    };

    // 1. Drawn B-rep edges.
    for poly in &body.drawn_edges {
        for pair in poly.windows(2) {
            push_seg(view.project(pair[0]), view.project(pair[1]));
        }
    }

    // 2. Curved / mesh silhouette edges (front-facing meets back-facing or edge-on,
    //    or open boundary) that aren't already covered by a drawn B-rep edge.
    for edge in &body.welded_edges {
        let inc = &body.incident[edge.start..edge.end];
        let mut has_front = false;
        let mut has_other = false;
        for &tri_id in inc {
            if facing[tri_id] == Facing::Front {
                has_front = true;
            } else {
                has_other = true;
            }
        }
        let on_drawn_edge = match inc {
            [s, t] => {
                let fa = body.tri_face[*s];
                let fb = body.tri_face[*t];
                fa != fb && body.drawn_joins.binary_search(&[fa.min(fb), fa.max(fb)]).is_ok()
            }
            _ => false,
        };
        if ((has_front && has_other) || inc.len() == 1) && !on_drawn_edge {
            let a = proj_positions[edge.vertices[0] as usize];
            let b = proj_positions[edge.vertices[1] as usize];
            push_seg(a, b);
        }
    }

    ProjectedBody { proj_positions, triangles: body.triangles.clone(), tri_bvh, segments }
}

/// Clip `[lo, hi]` to the half-space where linear `f(t) >= 0`.
#[inline]
fn clip_linear(lo: &mut f64, hi: &mut f64, f0: f64, f1: f64) -> bool {
    if f0 < 0.0 && f1 < 0.0 {
        return false;
    }
    if (f0 < 0.0) != (f1 < 0.0) {
        let at = f0 / (f0 - f1);
        if f0 < 0.0 {
            *lo = lo.max(at);
        } else {
            *hi = hi.min(at);
        }
    }
    *hi > *lo
}

/// Exact parameter interval `(lo, hi)` of segment `a..b` occluded by triangle `t`.
#[inline]
fn occluded_by_triangle(
    a: [f64; 3],
    b: [f64; 3],
    t: [[f64; 3]; 3],
    depth_eps: f64,
) -> Option<(f64, f64)> {
    let [p, q, r] = t;
    let pq = [q[0] - p[0], q[1] - p[1]];
    let pr = [r[0] - p[0], r[1] - p[1]];
    let area = cross2(pq, pr);
    if area.abs() < 1.0e-18 {
        return None;
    }
    let sign = area.signum();
    let (mut lo, mut hi) = (0.0, 1.0);
    for (u, v) in [(p, q), (q, r), (r, p)] {
        let e = [v[0] - u[0], v[1] - u[1]];
        let s0 = cross2(e, [a[0] - u[0], a[1] - u[1]]) * sign;
        let s1 = cross2(e, [b[0] - u[0], b[1] - u[1]]) * sign;
        if !clip_linear(&mut lo, &mut hi, s0, s1) {
            return None;
        }
    }
    let inv_area = 1.0 / area;
    let dz_q = q[2] - p[2];
    let dz_r = r[2] - p[2];
    let depth = |w: [f64; 3]| {
        let wp = [w[0] - p[0], w[1] - p[1]];
        let s = cross2(wp, pr) * inv_area;
        let u = cross2(pq, wp) * inv_area;
        p[2] + s * dz_q + u * dz_r - w[2] - depth_eps
    };
    clip_linear(&mut lo, &mut hi, depth(a), depth(b)).then_some((lo, hi))
}

/// Clip segment `a..b` against the XY rectangle of `box_`.
#[inline]
fn clip_xy_box(a: [f64; 3], b: [f64; 3], box_: &Aabb3) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (0.0, 1.0);
    for (v0, v1) in [
        (a[0] - box_.min[0], b[0] - box_.min[0]),
        (box_.max[0] - a[0], box_.max[0] - b[0]),
        (a[1] - box_.min[1], b[1] - box_.min[1]),
        (box_.max[1] - a[1], box_.max[1] - b[1]),
    ] {
        if !clip_linear(&mut lo, &mut hi, v0, v1) {
            return None;
        }
    }
    Some((lo, hi))
}

#[derive(Default)]
struct Coverage {
    spans: Vec<(f64, f64)>,
}

impl Coverage {
    #[inline]
    fn contains(&self, lo: f64, hi: f64) -> bool {
        self.spans.iter().any(|&(a, b)| a <= lo + 1.0e-9 && b >= hi - 1.0e-9)
    }

    fn add(&mut self, mut lo: f64, mut hi: f64) {
        let first = self.spans.partition_point(|&(_, b)| b + 1.0e-9 < lo);
        let mut end = first;
        while let Some(&(a, b)) = self.spans.get(end) {
            if a > hi + 1.0e-9 {
                break;
            }
            lo = lo.min(a);
            hi = hi.max(b);
            end += 1;
        }
        self.spans.splice(first..end, [(lo, hi)]);
    }
}

struct OcclusionQuery<'a> {
    projected: &'a [ProjectedBody],
    body_bvh: &'a Bvh,
    depth_eps: f64,
    a: [f64; 3],
    b: [f64; 3],
    bounds: Aabb3,
    covered: Coverage,
    remaining: usize,
}

impl OcclusionQuery<'_> {
    #[inline]
    fn relevant(&self, box_: &Aabb3) -> bool {
        if box_.max[2] <= self.a[2].min(self.b[2]) + self.depth_eps
            || !box_.overlap_xy(&self.bounds)
        {
            return false;
        }
        clip_xy_box(self.a, self.b, box_).is_some_and(|(lo, hi)| !self.covered.contains(lo, hi))
    }

    fn visit_body_node(&mut self, node_idx: usize) {
        if self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        let node = &self.body_bvh.nodes[node_idx];
        if !self.relevant(&node.bounds) {
            return;
        }
        if let Some((left, right)) = node.children {
            let dl = self.body_bvh.nodes[left].bounds.max[2];
            let dr = self.body_bvh.nodes[right].bounds.max[2];
            let (near, far) = if dl >= dr { (left, right) } else { (right, left) };
            self.visit_body_node(near);
            if !self.covered.contains(0.0, 1.0) {
                self.visit_body_node(far);
            }
        } else {
            for &body_id in &self.body_bvh.ids[node.start..node.end] {
                if !self.projected[body_id].tri_bvh.nodes.is_empty() {
                    self.visit_tri_node(body_id, 0);
                }
                if self.covered.contains(0.0, 1.0) || self.remaining == 0 {
                    break;
                }
            }
        }
    }

    fn visit_tri_node(&mut self, body_id: usize, node_idx: usize) {
        if self.remaining == 0 {
            return;
        }
        self.remaining -= 1;
        let body = &self.projected[body_id];
        let node = &body.tri_bvh.nodes[node_idx];
        if !self.relevant(&node.bounds) {
            return;
        }
        if let Some((left, right)) = node.children {
            let dl = body.tri_bvh.nodes[left].bounds.max[2];
            let dr = body.tri_bvh.nodes[right].bounds.max[2];
            let (near, far) = if dl >= dr { (left, right) } else { (right, left) };
            self.visit_tri_node(body_id, near);
            if !self.covered.contains(0.0, 1.0) {
                self.visit_tri_node(body_id, far);
            }
        } else {
            for &tri_id in &body.tri_bvh.ids[node.start..node.end] {
                if self.remaining == 0 {
                    break;
                }
                self.remaining -= 1;
                let [i0, i1, i2] = body.triangles[tri_id];
                let pts = [
                    body.proj_positions[i0 as usize],
                    body.proj_positions[i1 as usize],
                    body.proj_positions[i2 as usize],
                ];
                if let Some((lo, hi)) = occluded_by_triangle(self.a, self.b, pts, self.depth_eps) {
                    self.covered.add(lo, hi);
                    if self.covered.contains(0.0, 1.0) {
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Line2 {
    a: [f64; 2],
    b: [f64; 2],
    hidden: bool,
}

/// Merge collinear projected intervals via sweep-line, giving visible strokes
/// precedence over hidden strokes on overlapping stretches.
fn merge_lines(lines: Vec<Line2>, eps: f64) -> Vec<Line2> {
    type Group = ([f64; 2], [f64; 2], Vec<(f64, i32, i32)>);
    let merge_eps = (eps * 10.0).max(1.0e-5);
    let mut groups: BTreeMap<[i64; 3], Group> = BTreeMap::new();

    for line in lines {
        let dx = line.b[0] - line.a[0];
        let dy = line.b[1] - line.a[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len <= merge_eps {
            continue;
        }
        let mut dir = [dx / len, dy / len];
        if (dir[0].abs() > 1.0e-6 && dir[0] < 0.0) || (dir[0].abs() <= 1.0e-6 && dir[1] < 0.0) {
            dir = [-dir[0], -dir[1]];
        }
        let offset = cross2(dir, line.a);
        let key = [
            (dir[0] * 1.0e5).round() as i64,
            (dir[1] * 1.0e5).round() as i64,
            (offset / merge_eps).round() as i64,
        ];
        let (origin, gdir, events) = groups.entry(key).or_insert((line.a, dir, Vec::new()));
        let ta = dot2([line.a[0] - origin[0], line.a[1] - origin[1]], *gdir);
        let tb = dot2([line.b[0] - origin[0], line.b[1] - origin[1]], *gdir);
        let (v, h) = if line.hidden { (0, 1) } else { (1, 0) };
        events.push((ta.min(tb), v, h));
        events.push((ta.max(tb), -v, -h));
    }

    let mut result = Vec::new();
    for (_, (origin, dir, mut events)) in groups {
        events.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut vis_count = 0i32;
        let mut hid_count = 0i32;
        let mut last = 0.0;
        let mut current: Option<Line2> = None;

        for (at, dv, dh) in events {
            if at - last > merge_eps {
                let state = if vis_count > 0 {
                    Some(false)
                } else if hid_count > 0 {
                    Some(true)
                } else {
                    None
                };
                if let Some(is_hidden) = state {
                    let a = [origin[0] + dir[0] * last, origin[1] + dir[1] * last];
                    let b = [origin[0] + dir[0] * at, origin[1] + dir[1] * at];
                    if let Some(cur) = current
                        .as_mut()
                        .filter(|c| c.hidden == is_hidden && dist2(c.b, a) <= merge_eps * 2.0)
                    {
                        cur.b = b;
                    } else {
                        if let Some(cur) = current.take() {
                            result.push(cur);
                        }
                        current = Some(Line2 { a, b, hidden: is_hidden });
                    }
                } else if let Some(cur) = current.take() {
                    result.push(cur);
                }
            }
            vis_count += dv;
            hid_count += dh;
            last = at;
        }
        if let Some(cur) = current {
            result.push(cur);
        }
    }
    result
}
