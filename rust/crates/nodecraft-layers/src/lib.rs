//! Adapters from `scx` tessellation and operations into NodeCraft's protocol
//! meshes and `solidcraft-viewport-gpu` display plans.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use nodecraft_protocol::{BrepEdge, Mesh};
use nodecraft_solidcore::{Brep, with_cx};
use scx_brep::EdgeId;
use scx_brep::op::Scratch;
use scx_mass::{RelAccuracy, volume};
use scx_num::budget::{Budget, Stop};
use scx_num::units::Length;
use scx_num::vector3d::{Point3, Vec3};
use scx_tess::{MeshTolerance as ScxMeshTolerance, SizeField, TessSpec};

/// Test-visible proof that LOD bounds do not tessellate.
pub mod plan_stats {
    use std::cell::Cell;

    thread_local! {
        static CALLS: Cell<u64> = const { Cell::new(0) };
    }

    pub fn reset() {
        CALLS.with(|value| value.set(0));
    }

    #[must_use]
    pub fn calls() -> u64 {
        CALLS.with(Cell::get)
    }

    pub(super) fn note() {
        CALLS.with(|value| value.set(value.get() + 1));
    }
}

/// Native GPU display plan types built directly from `scx-tess`.
pub mod tess {
    use scx_num::vector3d::{Point3, Vec3};

    /// One tessellated B-rep face ready for GPU buffer upload.
    #[derive(Clone, Debug, Default)]
    pub struct FacePlan {
        pub face: u32,
        pub positions: Vec<Point3>,
        pub normals: Vec<Vec3>,
        pub triangles: Vec<[u32; 3]>,
    }

    /// One tessellated B-rep body (faces + edge polylines) ready for GPU upload.
    #[derive(Clone, Debug, Default)]
    pub struct TessPlan {
        pub faces: Vec<FacePlan>,
        pub edges: Vec<Vec<Point3>>,
        pub edge_faces: Vec<Vec<u32>>,
    }

    impl TessPlan {
        #[must_use]
        pub fn vertex_count(&self) -> usize {
            self.faces.iter().map(|face| face.positions.len()).sum()
        }
    }
}

pub use scx_boolean::BooleanOp;
pub use scx_tess::MeshTolerance;

/// How one plan edge is drawn and picked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PlanEdgeClass(u32);

impl PlanEdgeClass {
    pub const NORMAL: Self = Self(0);
    pub const SEAM: Self = Self(1 << 0);
    pub const SMOOTH: Self = Self(1 << 1);

    #[must_use]
    pub const fn from_tess_flags(seam: bool, smooth: bool, sharp: bool) -> Self {
        let mut bits = 0;
        if seam && !sharp {
            bits |= Self::SEAM.0;
        }
        if smooth {
            bits |= Self::SMOOTH.0;
        }
        Self(bits)
    }

    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn is_seam(self) -> bool {
        self.0 & Self::SEAM.0 != 0
    }

    #[must_use]
    pub const fn is_smooth(self) -> bool {
        self.0 & Self::SMOOTH.0 != 0
    }

    #[must_use]
    pub const fn visible(self, show_seam_edges: bool) -> bool {
        !self.is_seam() || show_seam_edges
    }

    #[must_use]
    pub const fn mask(show_seam_edges: bool) -> u32 {
        if show_seam_edges { Self::SEAM.0 } else { 0 }
    }
}

/// A tessellated body in the shape NodeCraft needs: protocol triangle mesh plus
/// the native GPU [`tess::TessPlan`] and per-edge metadata.
#[derive(Debug)]
pub struct TessDisplay {
    pub plan: Arc<tess::TessPlan>,
    pub mesh: Mesh,
    pub edge_polylines: Vec<Vec<[f32; 3]>>,
    pub seam_edges: Vec<bool>,
    pub smooth_edges: Vec<bool>,
    pub sharp_edges: Vec<bool>,
    pub edge_classes: Vec<PlanEdgeClass>,
    pub stats: TessStats,
    pub plan_edge_ids: Vec<Option<String>>,
}

/// One display-only simplification level.
#[derive(Debug)]
pub struct TessLevel {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub error: f64,
}

/// Build display LOD levels directly from a protocol mesh via vertex clustering.
#[must_use]
pub fn simplify_mesh(mesh: &Mesh, targets: &[usize]) -> Vec<TessLevel> {
    if mesh.vertices.is_empty() || mesh.faces.is_empty() || targets.is_empty() {
        return Vec::new();
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in &mesh.vertices {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(p[axis]);
            hi[axis] = hi[axis].max(p[axis]);
        }
    }
    let span =
        [(hi[0] - lo[0]).max(1.0e-6), (hi[1] - lo[1]).max(1.0e-6), (hi[2] - lo[2]).max(1.0e-6)];
    let max_span = span[0].max(span[1]).max(span[2]);
    let full = mesh.faces.len();

    let mut levels = Vec::with_capacity(targets.len());
    for &target in targets {
        if target == 0 || target >= full {
            continue;
        }
        let ratio = (target as f64 / full as f64).clamp(0.02, 0.9);
        let grid = ((mesh.vertices.len() as f64 * ratio).cbrt().ceil() as i32).clamp(4, 256);
        let cell = (max_span / grid as f32).max(1.0e-6);

        let mut cell_to_vert: HashMap<(i32, i32, i32), (u32, [f64; 3], u32)> = HashMap::new();
        let mut remap = vec![0u32; mesh.vertices.len()];
        let mut next_id = 0u32;
        for (idx, p) in mesh.vertices.iter().enumerate() {
            let key = (
                ((p[0] - lo[0]) / cell).floor() as i32,
                ((p[1] - lo[1]) / cell).floor() as i32,
                ((p[2] - lo[2]) / cell).floor() as i32,
            );
            let entry = cell_to_vert.entry(key).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                (id, [0.0; 3], 0)
            });
            entry.1[0] += f64::from(p[0]);
            entry.1[1] += f64::from(p[1]);
            entry.1[2] += f64::from(p[2]);
            entry.2 += 1;
            remap[idx] = entry.0;
        }

        let mut positions = vec![[0.0f32; 3]; next_id as usize];
        for (id, sum, count) in cell_to_vert.into_values() {
            let inv = 1.0 / f64::from(count);
            positions[id as usize] =
                [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32];
        }

        let mut triangles = Vec::with_capacity(target);
        for &[a, b, c] in &mesh.faces {
            let (ra, rb, rc) = (
                remap.get(a as usize).copied().unwrap_or(0),
                remap.get(b as usize).copied().unwrap_or(0),
                remap.get(c as usize).copied().unwrap_or(0),
            );
            if ra != rb && rb != rc && rc != ra {
                triangles.push([ra, rb, rc]);
            }
        }
        if !triangles.is_empty() && triangles.len() < full {
            levels.push(TessLevel { positions, triangles, error: f64::from(cell) * 0.5 });
        }
    }
    levels
}

/// Build display LOD levels from a tessellation.
#[must_use]
pub fn simplify_display(display: &TessDisplay, targets: &[usize]) -> Vec<TessLevel> {
    simplify_mesh(&display.mesh, targets)
}

/// The tessellation's planning report, reduced to what an application logs.
#[derive(Clone, Debug, Default)]
pub struct TessStats {
    pub faces: usize,
    pub triangles: usize,
    pub planar_faces: usize,
    pub structured_faces: usize,
    pub delaunay_faces: usize,
    pub unmeshed_faces: Vec<(usize, String)>,
    pub lenient_faces: usize,
    pub over_tolerance_faces: usize,
    pub unsampled_edges: usize,
    pub capped_edges: usize,
    pub kept_strict_edges: usize,
    pub averaged_poles: usize,
    pub diagnostics: Vec<String>,
}

/// A display plan without evaluating it into a CPU mesh (for GPU display).
#[derive(Clone, Debug)]
pub struct TessPlanData {
    pub plan: Arc<tess::TessPlan>,
    pub plan_edge_ids: Vec<Option<String>>,
    pub edge_polylines: Vec<Vec<[f32; 3]>>,
    pub edge_classes: Vec<PlanEdgeClass>,
    pub stats: TessStats,
}

fn edge_index(id: &str) -> Option<usize> {
    id.strip_prefix("edge:").and_then(|index| index.parse::<usize>().ok())
}

fn brep_extent(brep: &Brep) -> f64 {
    if let Some((lo, hi)) = brep.bounds() {
        let dx = hi[0] - lo[0];
        let dy = hi[1] - lo[1];
        let dz = hi[2] - lo[2];
        (dx * dx + dy * dy + dz * dz).sqrt().max(1.0)
    } else {
        1.0
    }
}

/// Quantize a strictly positive finite float onto a logarithmic grid.
fn quantize_positive_log(value: f64, steps_per_octave: f64) -> f64 {
    if !value.is_finite() || value <= 0.0 {
        return 1.0;
    }
    let exp = (value.log2() * steps_per_octave).round() / steps_per_octave;
    let q = 2.0_f64.powf(exp);
    if q.is_finite() && q > 0.0 { q } else { value }
}

/// Cache-keyable specification for a camera-distance spatial [`SizeField`].
///
/// The camera eye is stored in **body-local** space and quantized to a
/// power-of-two step size so small camera nudges hit plan caches instead of
/// re-tessellating. At each body-local point `p`, the target edge length is
/// `distance(p, eye) * world_per_px_at_unit_depth * target_edge_px`. When that
/// target is strictly below `max_edge_mm`, the field requests
/// `target.max(min_edge_mm)`; otherwise it returns `None` so the coarser base
/// chord governs the far portion of the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpatialFieldSpec {
    eye_bucket: [i64; 3],
    eye_step_bits: u64,
    world_per_px_at_unit_depth_bits: u64,
    target_edge_px_bits: u64,
    min_edge_mm_bits: u64,
    max_edge_mm_bits: u64,
}

impl SpatialFieldSpec {
    /// Build a quantized, cache-stable spatial size field specification.
    ///
    /// Returns `None` if any required input is non-finite or non-positive, or
    /// if `max_edge_mm <= min_edge_mm` after sanitization.
    #[must_use]
    pub fn quantized(
        local_eye: [f64; 3],
        eye_step_mm: f64,
        world_per_px_at_unit_depth: f64,
        target_edge_px: f64,
        min_edge_mm: f64,
        max_edge_mm: f64,
    ) -> Option<Self> {
        if !local_eye.iter().all(|v| v.is_finite())
            || !eye_step_mm.is_finite()
            || eye_step_mm <= 0.0
            || !world_per_px_at_unit_depth.is_finite()
            || world_per_px_at_unit_depth <= 0.0
            || !target_edge_px.is_finite()
            || target_edge_px <= 0.0
            || !min_edge_mm.is_finite()
            || min_edge_mm <= 0.0
            || !max_edge_mm.is_finite()
            || max_edge_mm <= 0.0
        {
            return None;
        }
        // Quantize step size to exact powers of two so small camera moves that
        // slightly shift near_depth keep the exact same bucket grid.
        let step = quantize_positive_log(eye_step_mm.max(1.0e-3), 1.0);
        let bucket = |coord: f64| -> Option<i64> {
            let scaled = (coord / step).round();
            if scaled.is_finite() && scaled >= i64::MIN as f64 && scaled <= i64::MAX as f64 {
                Some(scaled as i64)
            } else {
                None
            }
        };
        let eye_bucket = [bucket(local_eye[0])?, bucket(local_eye[1])?, bucket(local_eye[2])?];
        let wpp = quantize_positive_log(world_per_px_at_unit_depth, 4.0);
        let target_px = quantize_positive_log(target_edge_px, 4.0);
        let min_mm = quantize_positive_log(min_edge_mm, 4.0);
        let max_mm = quantize_positive_log(max_edge_mm, 4.0);
        if max_mm <= min_mm {
            return None;
        }
        Some(Self {
            eye_bucket,
            eye_step_bits: step.to_bits(),
            world_per_px_at_unit_depth_bits: wpp.to_bits(),
            target_edge_px_bits: target_px.to_bits(),
            min_edge_mm_bits: min_mm.to_bits(),
            max_edge_mm_bits: max_mm.to_bits(),
        })
    }

    /// Quantized body-local camera eye position (mm).
    #[must_use]
    pub fn eye(&self) -> [f64; 3] {
        let step = self.eye_step_mm();
        [
            self.eye_bucket[0] as f64 * step,
            self.eye_bucket[1] as f64 * step,
            self.eye_bucket[2] as f64 * step,
        ]
    }

    /// Quantization step used for `eye` (mm).
    #[must_use]
    pub fn eye_step_mm(&self) -> f64 {
        f64::from_bits(self.eye_step_bits)
    }

    /// Physical pixel size in world/local units at unit depth.
    #[must_use]
    pub fn world_per_px_at_unit_depth(&self) -> f64 {
        f64::from_bits(self.world_per_px_at_unit_depth_bits)
    }

    /// Target maximum segment/triangle edge length in physical pixels.
    #[must_use]
    pub fn target_edge_px(&self) -> f64 {
        f64::from_bits(self.target_edge_px_bits)
    }

    /// Lower bound on requested edge length (mm).
    #[must_use]
    pub fn min_edge_mm(&self) -> f64 {
        f64::from_bits(self.min_edge_mm_bits)
    }

    /// Cutoff above which the field returns `None` and lets the base chord govern (mm).
    #[must_use]
    pub fn max_edge_mm(&self) -> f64 {
        f64::from_bits(self.max_edge_mm_bits)
    }

    /// Requested edge length at body-local point `p` (mm), or `None` far away.
    #[must_use]
    pub fn target_edge_at(&self, p: Point3) -> Option<f64> {
        let eye = self.eye();
        let dx = p.x - eye[0];
        let dy = p.y - eye[1];
        let dz = p.z - eye[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        let target = distance * self.world_per_px_at_unit_depth() * self.target_edge_px();
        if !target.is_finite() || target >= self.max_edge_mm() {
            None
        } else {
            Some(target.max(self.min_edge_mm()))
        }
    }

    /// Build the [`SizeField`] consumed by `scx_tess::TessSpec::with_size_field`.
    #[must_use]
    pub fn to_size_field(&self) -> SizeField {
        let spec = *self;
        SizeField::new(move |p| spec.target_edge_at(p).map(Length::from_mm))
    }
}

/// Minimum triangle angle (radians, ~14.3°) for display tessellation of curved
/// faces. Prevents long diagonal sliver triangles along narrow G2 fillet and
/// blend trim boundaries from folding across the rim and causing sawtooth
/// shading pinches, while keeping `PlanarFaces::Compact` for flat faces.
const DISPLAY_MIN_ANGLE: f64 = 0.25;

fn tess_spec_for(
    brep: &Brep,
    tolerance: f64,
    size_field: Option<&SpatialFieldSpec>,
    display_angle: bool,
) -> Result<TessSpec, String> {
    let chord = tolerance.max(1.0e-5);
    let tol = if display_angle {
        ScxMeshTolerance::display(chord)
    } else {
        ScxMeshTolerance::chord(chord)
    };
    let mut spec = scx_tess::spec_for(&tol, brep.inner())
        .map_err(|error| format!("tessellation spec: {error}"))?;
    if display_angle
        && brep.inner().faces().any(|face| {
            matches!(face.surface(), nodecraft_solidcore::scx_surface::Surface::Procedural(_))
        })
    {
        if size_field.is_none() {
            spec = spec.with_faces(nodecraft_solidcore::scx_tess_model::spec::PlanarFaces::Compact);
        }
        spec = spec
            .with_min_angle(DISPLAY_MIN_ANGLE)
            .map_err(|error| format!("tessellation min angle: {error}"))?;
    }
    Ok(match size_field {
        Some(field) => spec.with_size_field(field.to_size_field()),
        None => spec,
    })
}

/// Detect whether an `scx` edge is a seam edge (appears twice in the same face).
fn is_seam_edge(brep: &scx_brep::Brep, edge_id: EdgeId) -> bool {
    let Some(edge) = brep.edge(edge_id) else {
        return false;
    };
    let mut faces: Vec<scx_brep::FaceId> = edge.fins().map(|fin| fin.face).collect();
    if faces.len() < 2 {
        return false;
    }
    faces.sort_unstable();
    faces.windows(2).any(|w| w[0] == w[1])
}

/// Borrowed view over either a proved `scx_tess::Mesh` or a cached
/// `scx_tess::DisplayMesh` so both share one conversion path.
struct ScxMeshView<'a> {
    positions: &'a [Point3],
    triangles: &'a [[u32; 3]],
    normals: &'a [[Vec3; 3]],
    face_of: &'a [scx_tess::FaceIndex],
    edges: &'a [scx_tess::EdgePolyline],
}

impl<'a> ScxMeshView<'a> {
    fn from_mesh(mesh: &'a scx_tess::Mesh) -> Self {
        Self {
            positions: &mesh.positions,
            triangles: &mesh.triangles,
            normals: &mesh.normals,
            face_of: &mesh.face_of,
            edges: &mesh.edges,
        }
    }

    fn from_display(mesh: &'a scx_tess::DisplayMesh) -> Self {
        Self {
            positions: mesh.positions(),
            triangles: mesh.triangles(),
            normals: mesh.normals(),
            face_of: mesh.face_of(),
            edges: mesh.edges(),
        }
    }
}

thread_local! {
    /// Per-worker incremental display tessellation cache (`scx-tess` PR #202/#207):
    /// unchanged planar, cylindrical, and curved faces reuse triangulations across edits.
    static SCX_DISPLAY_CACHE: std::cell::RefCell<scx_tess::DisplayCache> =
        std::cell::RefCell::new(scx_tess::DisplayCache::default());
}

/// Clear the current thread's incremental `scx-tess` display cache.
pub fn clear_display_cache() {
    SCX_DISPLAY_CACHE.with(|cache| {
        *cache.borrow_mut() = scx_tess::DisplayCache::default();
    });
}

/// Convert an `scx_tess` mesh view + body topology into a `solidcore_tess::TessPlan`,
/// edge polylines, edge IDs, and edge classes.
fn build_plan_from_scx(
    brep: &Brep,
    mesh: ScxMeshView<'_>,
    planned: &scx_tess::PlanStats,
) -> (TessPlanData, Mesh) {
    let inner = brep.inner();
    // Map scx FaceId -> contiguous ordinal in live face list.
    let face_ordinals: HashMap<scx_brep::FaceId, u32> =
        inner.faces().enumerate().map(|(ordinal, face)| (face.id(), ordinal as u32)).collect();
    let edge_ordinals: HashMap<EdgeId, usize> =
        inner.edges().enumerate().map(|(ordinal, edge)| (edge.id(), ordinal)).collect();

    // Group triangles by face ordinal for FacePlan construction, preserving
    // shared vertices within each face when position index and corner normal match.
    struct FaceAccum {
        positions: Vec<Point3>,
        normals: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
        vertex_map: HashMap<(u32, [u64; 3]), u32>,
    }
    let mut per_face: BTreeMap<u32, FaceAccum> = BTreeMap::new();
    for (tri_idx, &tri) in mesh.triangles.iter().enumerate() {
        let Some(&face_index) = mesh.face_of.get(tri_idx) else { continue };
        let face_id = scx_tess::face_id(face_index);
        let ordinal = face_ordinals.get(&face_id).copied().unwrap_or(face_index.index() as u32);
        let acc = per_face.entry(ordinal).or_insert_with(|| FaceAccum {
            positions: Vec::new(),
            normals: Vec::new(),
            triangles: Vec::new(),
            vertex_map: HashMap::new(),
        });
        let corner_normals = mesh.normals.get(tri_idx).copied().unwrap_or([Vec3::Z; 3]);
        let mut out_tri = [0u32; 3];
        for k in 0..3 {
            let pos_idx = tri[k];
            let n = corner_normals[k];
            let key = (pos_idx, [n.x.to_bits(), n.y.to_bits(), n.z.to_bits()]);
            let local_idx = *acc.vertex_map.entry(key).or_insert_with(|| {
                let idx = acc.positions.len() as u32;
                let p = mesh.positions.get(pos_idx as usize).copied().unwrap_or(Point3::ORIGIN);
                acc.positions.push(p);
                acc.normals.push(n);
                idx
            });
            out_tri[k] = local_idx;
        }
        acc.triangles.push(out_tri);
    }

    let mut gpu_faces = Vec::with_capacity(per_face.len());
    let mut proto = Mesh::default();
    // scx-tess gives each triangle corner its face's surface normal, split per face, so they
    // are the shading source of truth: consumers must not rebuild them with a crease rule.
    proto.exact_normals = true;
    for (ordinal, acc) in per_face {
        let proto_base = proto.vertices.len() as u32;
        for (p, n) in acc.positions.iter().zip(&acc.normals) {
            proto.vertices.push([p.x as f32, p.y as f32, p.z as f32]);
            proto.normals.push([n.x as f32, n.y as f32, n.z as f32]);
        }
        let group = format!("face:{ordinal}");
        for &[a, b, c] in &acc.triangles {
            proto.faces.push([proto_base + a, proto_base + b, proto_base + c]);
            proto.face_groups.push(group.clone());
        }
        gpu_faces.push(tess::FacePlan {
            face: ordinal,
            positions: acc.positions,
            normals: acc.normals,
            triangles: acc.triangles,
        });
    }

    // Build edges in plan order.
    let mut gpu_edges = Vec::with_capacity(mesh.edges.len());
    let mut gpu_edge_faces = Vec::with_capacity(mesh.edges.len());
    let mut edge_polylines = Vec::with_capacity(mesh.edges.len());
    let mut plan_edge_ids = Vec::with_capacity(mesh.edges.len());
    let mut edge_classes = Vec::with_capacity(mesh.edges.len());

    for edge_poly in mesh.edges {
        let edge_id = scx_tess::edge_id(edge_poly.edge);
        let ordinal = edge_ordinals.get(&edge_id).copied().unwrap_or(edge_poly.edge.index());
        let seam = is_seam_edge(inner, edge_id);
        let class = PlanEdgeClass::from_tess_flags(seam, false, false);

        let mut pts_scx = Vec::with_capacity(edge_poly.points.len());
        let mut pts_f32 = Vec::with_capacity(edge_poly.points.len());
        for &idx in &edge_poly.points {
            if let Some(&p) = mesh.positions.get(idx as usize) {
                pts_scx.push(p);
                pts_f32.push([p.x as f32, p.y as f32, p.z as f32]);
            }
        }

        let adj_faces: Vec<u32> = inner
            .edge(edge_id)
            .map(|e| {
                let mut fs: Vec<u32> =
                    e.fins().filter_map(|fin| face_ordinals.get(&fin.face).copied()).collect();
                fs.sort_unstable();
                fs.dedup();
                fs
            })
            .unwrap_or_default();

        let id_str = format!("edge:{ordinal}");
        if pts_f32.len() >= 2 {
            let base = proto.vertices.len() as u32;
            for &p in &pts_f32 {
                proto.vertices.push(p);
                proto.normals.push([0.0, 0.0, 1.0]);
            }
            let segments: Vec<[u32; 2]> =
                (0..(pts_f32.len() - 1) as u32).map(|i| [base + i, base + i + 1]).collect();
            proto.brep_edges.push(BrepEdge {
                id: id_str.clone(),
                kind: "brep".into(),
                segments,
                class: class.bits(),
            });
        }

        gpu_edges.push(pts_scx);
        gpu_edge_faces.push(adj_faces);
        edge_polylines.push(pts_f32);
        plan_edge_ids.push(Some(id_str));
        edge_classes.push(class);
    }

    let plan =
        Arc::new(tess::TessPlan { faces: gpu_faces, edges: gpu_edges, edge_faces: gpu_edge_faces });

    let unmeshed_faces: Vec<(usize, String)> =
        planned.unmeshed.iter().map(|f| (f.face.index(), f.reason.to_string())).collect();
    if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
        eprintln!(
            "[scx-tess] brep_faces={} meshed_faces={} tris={} unmeshed={unmeshed_faces:?}",
            inner.faces().len(),
            plan.faces.len(),
            mesh.triangles.len(),
        );
    }
    let diagnostics: Vec<String> = unmeshed_faces
        .iter()
        .map(|(face, reason)| format!("face {face} unmeshed: {reason}"))
        .collect();

    let stats = TessStats {
        faces: inner.faces().len(),
        triangles: mesh.triangles.len(),
        planar_faces: planned.planar,
        structured_faces: planned.grid,
        delaunay_faces: planned.curved,
        unmeshed_faces,
        lenient_faces: planned.lenient.len(),
        over_tolerance_faces: planned.over_chord.len(),
        unsampled_edges: planned.unsampled_edges.len(),
        averaged_poles: planned.averaged_poles.len(),
        diagnostics,
        ..TessStats::default()
    };

    let data = TessPlanData { plan, plan_edge_ids, edge_polylines, edge_classes, stats };
    (data, proto)
}

/// Plan an `scx` B-rep for GPU display using sampled display proofs without
/// extra CPU work.
pub fn plan_kernel(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
) -> Result<TessPlanData, String> {
    plan_kernel_with(brep, tolerance, preview_detail, None)
}

/// Plan an `scx` B-rep for GPU display with a coarse base chord plus a
/// camera-distance spatial [`SizeField`].
pub fn plan_kernel_spatial(
    brep: &Brep,
    base_chord: f64,
    field: &SpatialFieldSpec,
) -> Result<TessPlanData, String> {
    plan_kernel_with(brep, base_chord, None, Some(field))
}

/// How many times a display mesh is tried again at twice the chord when the kernel's mesher
/// gives up on a face at the chord asked for.
const COARSER_TRIES: usize = 5;

/// The display mesh of `brep`, as fine as asked for or, where a face cannot be meshed that
/// finely, at the finest coarser chord that draws every face. The mesher leaves such a face
/// out (or refuses the body), so taking its first answer would make the face vanish as the
/// camera comes closer.
fn display_mesh_for(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
    size_field: Option<&SpatialFieldSpec>,
) -> Result<(scx_tess::DisplayMesh, scx_tess::PlanStats), String> {
    plan_stats::note();
    let mut chord = match preview_detail {
        None => tolerance,
        Some(detail) => brep_extent(brep) / (12.0 * 2.0_f64.powi(i32::from(detail.min(8)))),
    };
    let mut best: Option<(scx_tess::DisplayMesh, scx_tess::PlanStats)> = None;
    let mut first_error = None;
    for _ in 0..=COARSER_TRIES {
        let spec = tess_spec_for(brep, chord, size_field, true)?;
        let mut budget = Budget::unlimited();
        let stop = Stop::new();
        let tried = SCX_DISPLAY_CACHE.with(|cache| {
            scx_tess::display_mesh_cached(
                brep.inner(),
                &spec,
                &mut cache.borrow_mut(),
                &mut budget,
                &stop,
            )
        });
        match tried {
            Ok(made) => {
                let left_out = made.1.unmeshed.len();
                if best.as_ref().is_none_or(|(_, kept)| left_out < kept.unmeshed.len()) {
                    best = Some(made);
                }
                if left_out == 0 {
                    break;
                }
            }
            Err(error) => {
                first_error.get_or_insert_with(|| format!("tessellation: {error}"));
            }
        }
        chord *= 2.0;
    }
    best.ok_or_else(|| first_error.unwrap_or_else(|| "tessellation: no mesh".to_owned()))
}

fn plan_kernel_with(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
    size_field: Option<&SpatialFieldSpec>,
) -> Result<TessPlanData, String> {
    let (display_mesh, planned) = display_mesh_for(brep, tolerance, preview_detail, size_field)?;
    let (data, _) = build_plan_from_scx(brep, ScxMeshView::from_display(&display_mesh), &planned);
    Ok(data)
}

/// Tessellate an `scx` B-rep into a display protocol mesh + GPU plan using
/// sampled display proofs.
pub fn tessellate_kernel(brep: &Brep, tolerance: f64) -> Result<TessDisplay, String> {
    tessellate_kernel_with(brep, tolerance, None, None)
}

/// Tessellate an `scx` B-rep at preview density using sampled display proofs.
pub fn tessellate_kernel_preview(brep: &Brep, detail: u8) -> Result<TessDisplay, String> {
    tessellate_kernel_with(brep, 0.05, Some(detail), None)
}

/// Tessellate an `scx` B-rep into a display mesh + GPU plan with a coarse base
/// chord plus a camera-distance spatial [`SizeField`].
pub fn tessellate_kernel_spatial(
    brep: &Brep,
    base_chord: f64,
    field: &SpatialFieldSpec,
) -> Result<TessDisplay, String> {
    tessellate_kernel_with(brep, base_chord, None, Some(field))
}

/// Tessellate an `scx` B-rep with full chord proofs (for export, mass, or
/// geometric checks). Never uses sampled display proofs.
pub fn tessellate_for_export(brep: &Brep, tolerance: f64) -> Result<TessDisplay, String> {
    plan_stats::note();
    let spec = tess_spec_for(brep, tolerance, None, false)?;
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let (mesh, planned) = scx_tess::plan(brep.inner(), &spec, &mut budget, &stop)
        .map_err(|error| format!("export tessellation: {error}"))?;
    Ok(tess_display_from_scx(brep, &mesh, &planned))
}

fn tessellate_kernel_with(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
    size_field: Option<&SpatialFieldSpec>,
) -> Result<TessDisplay, String> {
    let (display_mesh, planned) = display_mesh_for(brep, tolerance, preview_detail, size_field)?;
    Ok(tess_display_from_scx_view(brep, ScxMeshView::from_display(&display_mesh), &planned))
}

fn tess_display_from_scx(
    brep: &Brep,
    mesh: &scx_tess::Mesh,
    planned: &scx_tess::PlanStats,
) -> TessDisplay {
    tess_display_from_scx_view(brep, ScxMeshView::from_mesh(mesh), planned)
}

fn tess_display_from_scx_view(
    brep: &Brep,
    mesh: ScxMeshView<'_>,
    planned: &scx_tess::PlanStats,
) -> TessDisplay {
    let (data, proto) = build_plan_from_scx(brep, mesh, planned);
    let seam_edges = data.edge_classes.iter().map(|c| c.is_seam()).collect();
    let smooth_edges = data.edge_classes.iter().map(|c| c.is_smooth()).collect();
    let sharp_edges = vec![false; data.edge_classes.len()];
    TessDisplay {
        plan: data.plan,
        mesh: proto,
        edge_polylines: data.edge_polylines,
        seam_edges,
        smooth_edges,
        sharp_edges,
        edge_classes: data.edge_classes,
        stats: data.stats,
        plan_edge_ids: data.plan_edge_ids,
    }
}

/// Recover the class of each plan edge from a protocol mesh's B-rep edges.
#[must_use]
pub fn plan_edge_classes_from_brep_edges(
    plan: &tess::TessPlan,
    edge_ids: &[Option<String>],
    edges: &[BrepEdge],
) -> Vec<PlanEdgeClass> {
    let mut by_id = HashMap::new();
    for (index, id) in edge_ids.iter().enumerate() {
        if let Some(id) = id {
            by_id.entry(id.as_str()).or_insert(index);
        }
    }
    let mut classes = vec![PlanEdgeClass::NORMAL; plan.edges.len()];
    for edge in edges {
        let index = by_id.get(edge.id.as_str()).copied().or_else(|| edge_index(&edge.id));
        if let Some(index) = index
            && let Some(slot) = classes.get_mut(index)
        {
            *slot = PlanEdgeClass::from_bits(edge.class);
        }
    }
    classes
}

/// Derive the display mesh from a cached GPU plan without re-planning.
#[must_use]
pub fn evaluate_plan(plan: &Arc<tess::TessPlan>, edge_ids: &[Option<String>]) -> TessDisplay {
    evaluate_plan_with_classes(plan, edge_ids, &[])
}

/// [`evaluate_plan`] carrying the per-edge classes derived at plan time.
#[must_use]
pub fn evaluate_plan_with_classes(
    plan: &Arc<tess::TessPlan>,
    edge_ids: &[Option<String>],
    edge_classes: &[PlanEdgeClass],
) -> TessDisplay {
    let edge_polylines: Vec<Vec<[f32; 3]>> = plan
        .edges
        .iter()
        .map(|polyline| polyline.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect())
        .collect();
    let classes: Vec<PlanEdgeClass> = (0..plan.edges.len())
        .map(|index| edge_classes.get(index).copied().unwrap_or_default())
        .collect();

    let mut mesh = Mesh::default();
    // scx-tess gives each triangle corner its face's surface normal, split per face, so they
    // are the shading source of truth: consumers must not rebuild them with a crease rule.
    mesh.exact_normals = true;
    let mut total_triangles = 0usize;
    for face in &plan.faces {
        let base = mesh.vertices.len() as u32;
        for (p, n) in face.positions.iter().zip(&face.normals) {
            mesh.vertices.push([p.x as f32, p.y as f32, p.z as f32]);
            mesh.normals.push([n.x as f32, n.y as f32, n.z as f32]);
        }
        let group = format!("face:{}", face.face);
        for &[a, b, c] in &face.triangles {
            mesh.faces.push([base + a, base + b, base + c]);
            mesh.face_groups.push(group.clone());
            total_triangles += 1;
        }
    }
    for (idx, poly) in edge_polylines.iter().enumerate() {
        if poly.len() < 2 {
            continue;
        }
        let base = mesh.vertices.len() as u32;
        for &p in poly {
            mesh.vertices.push(p);
            mesh.normals.push([0.0, 0.0, 1.0]);
        }
        let segments: Vec<[u32; 2]> =
            (0..(poly.len() - 1) as u32).map(|i| [base + i, base + i + 1]).collect();
        let id =
            edge_ids.get(idx).and_then(|opt| opt.clone()).unwrap_or_else(|| format!("edge:{idx}"));
        let class = classes.get(idx).copied().unwrap_or_default();
        mesh.brep_edges.push(BrepEdge { id, kind: "brep".into(), segments, class: class.bits() });
    }

    TessDisplay {
        plan: Arc::clone(plan),
        mesh,
        edge_polylines,
        plan_edge_ids: edge_ids.to_vec(),
        seam_edges: classes.iter().map(|class| class.is_seam()).collect(),
        smooth_edges: classes.iter().map(|class| class.is_smooth()).collect(),
        sharp_edges: vec![false; plan.edges.len()],
        edge_classes: classes,
        stats: TessStats {
            faces: plan.faces.len(),
            triangles: total_triangles,
            ..TessStats::default()
        },
    }
}

/// Exact volume of an `scx` B-rep (mm³).
pub fn kernel_volume(brep: &Brep) -> Result<f64, String> {
    let mut scratch = Scratch::new();
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let rel = RelAccuracy::new(1.0e-6).map_err(|error| error.to_string())?;
    let measured = volume(brep.inner(), rel, &mut scratch, &mut budget, &stop)
        .map_err(|error| format!("volume: {error}"))?;
    Ok(measured.value)
}

/// Boolean two `scx` B-reps; returns `Ok(None)` if the result is empty.
pub fn boolean_breps_ops(a: &Brep, b: &Brep, op: BooleanOp) -> Result<Option<Brep>, String> {
    let done = with_cx(|cx| scx_boolean::boolean(a.inner(), b.inner(), op, cx))
        .map_err(|error| format!("boolean: {error}"))?;
    if done.body.faces().len() == 0 {
        return Ok(None);
    }
    Ok(Some(a.carry_changes(done.body, &done.changes, &[b])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use scx_num::frame::Frame;
    use scx_num::units::Length;

    #[test]
    fn plan_and_tessellate_scx_box() {
        let made = with_cx(|cx| scx_make::block(&Frame::WORLD, [Length::from_mm(10.0); 3], cx))
            .expect("box");
        let brep = Brep::new(made.body);

        let display = tessellate_kernel(&brep, 0.05).expect("tessellate");
        assert!(display.mesh.faces.len() >= 12);
        assert_eq!(display.plan.faces.len(), 6);
        assert_eq!(display.plan.edges.len(), 12);

        let vol = kernel_volume(&brep).expect("volume");
        assert!((vol - 1000.0).abs() < 1.0e-3, "{vol}");
    }

    #[test]
    fn display_plan_sampled_produces_valid_faces_edges_and_normals() {
        let made = with_cx(|cx| {
            scx_make::cylinder(&Frame::WORLD, Length::from_mm(10.0), Length::from_mm(40.0), cx)
        })
        .expect("cylinder");
        let brep = Brep::new(made.body);

        let data = plan_kernel(&brep, 0.05, None).expect("display plan");
        assert_eq!(data.plan.faces.len(), 3, "cylinder has 2 caps + 1 wall");
        assert!(!data.plan.edges.is_empty());
        assert_eq!(data.plan.edges.len(), data.edge_classes.len());
        assert_eq!(data.plan.edges.len(), data.plan_edge_ids.len());
        for face in &data.plan.faces {
            assert_eq!(face.positions.len(), face.normals.len());
            assert!(!face.triangles.is_empty());
            for n in &face.normals {
                let len = (n.x * n.x + n.y * n.y + n.z * n.z).sqrt();
                assert!((len - 1.0).abs() < 1.0e-3, "non-unit normal length {len}");
            }
            for &[a, b, c] in &face.triangles {
                assert!((a as usize) < face.positions.len());
                assert!((b as usize) < face.positions.len());
                assert!((c as usize) < face.positions.len());
            }
        }
    }

    #[test]
    fn export_path_uses_proved_plan() {
        let made = with_cx(|cx| {
            scx_make::cylinder(&Frame::WORLD, Length::from_mm(10.0), Length::from_mm(40.0), cx)
        })
        .expect("cylinder");
        let brep = Brep::new(made.body);
        let export = tessellate_for_export(&brep, 0.05).expect("proved export");
        assert_eq!(export.plan.faces.len(), 3);
        assert!(!export.mesh.faces.is_empty());
        assert!(export.stats.unmeshed_faces.is_empty());
    }

    #[test]
    fn spatial_field_spec_quantizes_small_camera_nudges() {
        let base = SpatialFieldSpec::quantized([0.0, -40.0, 10.0], 4.0, 0.0012, 24.0, 1.0, 10.0)
            .expect("spatial field");
        let nudged =
            SpatialFieldSpec::quantized([0.2, -40.4, 10.3], 4.2, 0.00125, 24.5, 1.02, 10.1)
                .expect("nudged spatial field");
        assert_eq!(base, nudged, "small camera nudges must quantize to the same cache key");
        assert!(base.target_edge_at(Point3::new(0.0, 0.0, 10.0)).is_some());
        assert!(base.target_edge_at(Point3::new(0.0, 0.0, 500.0)).is_none());
    }

    fn count_tris_near_and_far(plan: &tess::TessPlan, split_z: f64) -> (usize, usize) {
        let mut near = 0usize;
        let mut far = 0usize;
        for face in &plan.faces {
            for &[a, b, c] in &face.triangles {
                let z = (face.positions[a as usize].z
                    + face.positions[b as usize].z
                    + face.positions[c as usize].z)
                    / 3.0;
                if z < split_z {
                    near += 1;
                } else {
                    far += 1;
                }
            }
        }
        (near, far)
    }

    #[test]
    fn spatial_size_field_refines_near_end_of_long_cylinder_and_box() {
        let cyl = with_cx(|cx| {
            scx_make::cylinder(&Frame::WORLD, Length::from_mm(10.0), Length::from_mm(500.0), cx)
        })
        .expect("long cylinder");
        let cyl_brep = Brep::new(cyl.body);

        let long_box = with_cx(|cx| {
            scx_make::block(
                &Frame::WORLD,
                [Length::from_mm(20.0), Length::from_mm(20.0), Length::from_mm(500.0)],
                cx,
            )
        })
        .expect("long box");
        let box_brep = Brep::new(long_box.body);

        // Camera near z=0 looking down +Z across a 500 mm body.
        let field = SpatialFieldSpec::quantized(
            [0.0, -40.0, 10.0],
            4.0,
            2.0 * (std::f64::consts::FRAC_PI_3 * 0.5).tan() / 800.0,
            64.0,
            1.5,
            12.0,
        )
        .expect("spatial field");

        let cyl_uniform_coarse = plan_kernel(&cyl_brep, 0.8, None).expect("uniform coarse");
        let cyl_spatial = plan_kernel_spatial(&cyl_brep, 0.8, &field).expect("spatial cylinder");
        let (cyl_near, cyl_far) = count_tris_near_and_far(&cyl_spatial.plan, 250.0);
        assert!(
            cyl_near > cyl_far * 2,
            "cylinder near triangles ({cyl_near}) must significantly exceed far triangles ({cyl_far})"
        );
        assert!(
            cyl_spatial.plan.vertex_count() < 10_000,
            "cylinder spatial vertex count exploded: {}",
            cyl_spatial.plan.vertex_count()
        );
        assert!(
            cyl_spatial.plan.vertex_count() > cyl_uniform_coarse.plan.vertex_count(),
            "spatial cylinder should add detail over uniform coarse base"
        );

        let box_spatial = plan_kernel_spatial(&box_brep, 0.8, &field).expect("spatial box");
        let (box_near, box_far) = count_tris_near_and_far(&box_spatial.plan, 250.0);
        assert!(
            box_near > box_far * 2,
            "box near triangles ({box_near}) must significantly exceed far triangles ({box_far})"
        );
        assert!(
            box_spatial.plan.vertex_count() < 10_000,
            "box spatial vertex count exploded: {}",
            box_spatial.plan.vertex_count()
        );
    }

    #[test]
    fn display_plan_keeps_small_holes_circular_at_coarse_chord() {
        // A small R=2.0 mm cylinder (bolt-hole scale) tessellated at a coarse
        // display chord (0.4 mm, typical when the whole model is small on screen)
        // must still get >= 18 segments via `MeshTolerance::display`'s 20° angle
        // bound instead of collapsing into an octagon.
        let cyl = with_cx(|cx| {
            scx_make::cylinder(&Frame::WORLD, Length::from_mm(2.0), Length::from_mm(10.0), cx)
        })
        .expect("small cylinder");
        let brep = Brep::new(cyl.body);
        let planned = plan_kernel(&brep, 0.4, None).expect("display plan");
        let max_edge_segments =
            planned.plan.edges.iter().map(|e| e.len().saturating_sub(1)).max().unwrap_or(0);
        assert!(
            max_edge_segments >= 18,
            "small hole/cylinder at coarse display chord collapsed to {max_edge_segments} segments"
        );
    }
}
