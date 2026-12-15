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
use scx_num::vector3d::{Point3, Vec3};
use scx_tess::{MeshTolerance as ScxMeshTolerance, TessSpec};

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

fn tess_spec_for(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
) -> Result<TessSpec, String> {
    let size = brep_extent(brep);
    let chord = match preview_detail {
        None => tolerance.max(1.0e-5),
        Some(detail) => (size / (12.0 * 2.0_f64.powi(i32::from(detail.min(8))))).max(1.0e-5),
    };
    let tol = ScxMeshTolerance::chord(chord);
    scx_tess::spec_for(&tol, brep.inner()).map_err(|error| format!("tessellation spec: {error}"))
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

/// Convert an `scx_tess::Mesh` + body topology into a `solidcore_tess::TessPlan`,
/// edge polylines, edge IDs, and edge classes.
fn build_plan_from_scx(
    brep: &Brep,
    mesh: &scx_tess::Mesh,
    planned: &scx_tess::PlanStats,
) -> (TessPlanData, Mesh) {
    let inner = brep.inner();
    // Map scx FaceId -> contiguous ordinal in live face list.
    let face_ordinals: HashMap<scx_brep::FaceId, u32> =
        inner.faces().enumerate().map(|(ordinal, face)| (face.id(), ordinal as u32)).collect();
    let edge_ordinals: HashMap<EdgeId, usize> =
        inner.edges().enumerate().map(|(ordinal, edge)| (edge.id(), ordinal)).collect();

    // Group triangles by face ordinal for FacePlan construction.
    struct FaceAccum {
        positions: Vec<Point3>,
        normals: Vec<Vec3>,
        triangles: Vec<[u32; 3]>,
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
        });
        let base = acc.positions.len() as u32;
        let corner_normals = mesh.normals.get(tri_idx).copied().unwrap_or([Vec3::Z; 3]);
        for k in 0..3 {
            let p = mesh.positions.get(tri[k] as usize).copied().unwrap_or(Point3::ORIGIN);
            let n = corner_normals[k];
            acc.positions.push(p);
            acc.normals.push(n);
        }
        acc.triangles.push([base, base + 1, base + 2]);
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

    for edge_poly in &mesh.edges {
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
        averaged_poles: planned.averaged_poles.len(),
        diagnostics,
        ..TessStats::default()
    };

    let data = TessPlanData { plan, plan_edge_ids, edge_polylines, edge_classes, stats };
    (data, proto)
}

/// Plan an `scx` B-rep for GPU display without extra CPU work.
pub fn plan_kernel(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
) -> Result<TessPlanData, String> {
    plan_stats::note();
    let spec = tess_spec_for(brep, tolerance, preview_detail)?;
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let (mesh, planned) = scx_tess::plan(brep.inner(), &spec, &mut budget, &stop)
        .map_err(|error| format!("tessellation plan: {error}"))?;
    let (data, _) = build_plan_from_scx(brep, &mesh, &planned);
    Ok(data)
}

/// Tessellate an `scx` B-rep into a protocol mesh + GPU plan.
pub fn tessellate_kernel(brep: &Brep, tolerance: f64) -> Result<TessDisplay, String> {
    tessellate_kernel_with(brep, tolerance, None)
}

/// Tessellate an `scx` B-rep at preview density.
pub fn tessellate_kernel_preview(brep: &Brep, detail: u8) -> Result<TessDisplay, String> {
    tessellate_kernel_with(brep, 0.05, Some(detail))
}

fn tessellate_kernel_with(
    brep: &Brep,
    tolerance: f64,
    preview_detail: Option<u8>,
) -> Result<TessDisplay, String> {
    plan_stats::note();
    let spec = tess_spec_for(brep, tolerance, preview_detail)?;
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let (mesh, planned) = scx_tess::plan(brep.inner(), &spec, &mut budget, &stop)
        .map_err(|error| format!("tessellation: {error}"))?;
    let (data, proto) = build_plan_from_scx(brep, &mesh, &planned);
    let seam_edges = data.edge_classes.iter().map(|c| c.is_seam()).collect();
    let smooth_edges = data.edge_classes.iter().map(|c| c.is_smooth()).collect();
    let sharp_edges = vec![false; data.edge_classes.len()];
    Ok(TessDisplay {
        plan: data.plan,
        mesh: proto,
        edge_polylines: data.edge_polylines,
        seam_edges,
        smooth_edges,
        sharp_edges,
        edge_classes: data.edge_classes,
        stats: data.stats,
        plan_edge_ids: data.plan_edge_ids,
    })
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
}
