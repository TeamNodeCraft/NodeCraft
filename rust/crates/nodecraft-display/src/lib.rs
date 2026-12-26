//! Display-side plan creation and caching.
//!
//! The exact engine hands out immutable B-reps. This service owns the display
//! plan cache and quality choice; it never evaluates a graph.

pub mod lod;
pub mod service;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

pub use lod::{
    BodyBounds, LOD_LADDER, LodCamera, LodParams, LodView, SPATIAL_MIN_DEPTH_RATIO,
    SPATIAL_MIN_PROJECTED_PX, SPATIAL_TARGET_EDGE_PX, ViewportSize, body_bounds, ladder_index,
    projected_diameter_px, quality_for, spatial_quality_for, world_per_pixel,
};
pub use nodecraft_exact::{Affine3, BodyKey, DisplayTransform, ExactBody, ExactPart, Placement};
pub use nodecraft_layers::SpatialFieldSpec;

/// Shared sRGB fallback colour for bodies and faces without an authored `Look`
/// colour (and for the ignore-look override). Stored in sRGB to match Look,
/// STEP, and face-palette colours so every colour source goes through the same
/// `decode_srgb` pass in the fragment shader (`decode_srgb([0.45, 0.465, 0.485])
/// ≈ [0.171, 0.184, 0.202]`).
pub const DEFAULT_FACE_COLOUR: [f32; 3] = [0.45, 0.465, 0.485];

/// One body's display plan and placement, kept for GPU plan evaluation.
#[derive(Clone, Debug)]
pub struct PlanInstance {
    pub target: String,
    pub plan: Arc<nodecraft_layers::tess::TessPlan>,
    /// sRGB colour by B-rep face index, from the display mesh's face groups.
    pub face_colors: Vec<[f32; 3]>,
    /// Optional per-body PBR material override (`[roughness, metallic]`).
    pub material: Option<[f32; 2]>,
    /// Stable identity of this body *instance*, used to seed face colours.
    ///
    /// This is [`body_instance_id`] of the body's provenance key plus an
    /// ordinal among bodies that share that key, so every copy of a shared
    /// plan gets its own colours and the value survives plan-list reordering.
    pub body: u64,
    /// The body's one composed placement value.
    pub placement: Placement,
    /// Kernel edge id by plan/record edge index, for selection.
    pub edge_ids: std::sync::Arc<[Option<String>]>,
    /// The one display class by plan/record edge index, from the tessellation.
    /// Uploaded once with the plan's edge ribbons; the setting is a mask.
    pub edge_classes: std::sync::Arc<[nodecraft_layers::PlanEdgeClass]>,
    /// Ordered node IDs this body passed through (earliest originating node to latest).
    pub provenance: std::sync::Arc<[String]>,
    /// Per-face creator node ID, indexed by B-rep face index.
    pub face_origins: std::sync::Arc<[Option<String>]>,
}

/// Stable identity of one body instance for face-colour hashing.
///
/// `key` is the exact body's provenance (`source` content key plus body index
/// in that node's Part). `instance` is the ordinal among bodies in the same
/// Part that carry that identical key: copies produced by a pattern keep their
/// source provenance, so the ordinal is what makes each copy's colours
/// different. Both values come from the Part, not from the display list, so the
/// identity survives re-evaluation and reordering.
#[must_use]
pub fn body_instance_id(key: BodyKey, instance: u32) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    fn mix(mut hash: u64, value: u64) -> u64 {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash
    }
    let hash = mix(FNV_OFFSET, key.source);
    let hash = mix(hash, u64::from(key.body));
    mix(hash, u64::from(instance))
}

/// The instance identity for every body in a Part, in body order.
fn part_body_ids(part: &ExactPart) -> Vec<u64> {
    let mut ordinals: HashMap<BodyKey, u32> = HashMap::new();
    part.bodies
        .iter()
        .map(|body| {
            let ordinal = ordinals.entry(body.key).or_default();
            let id = body_instance_id(body.key, *ordinal);
            *ordinal = ordinal.saturating_add(1);
            id
        })
        .collect()
}

/// Map a display mesh's per-face-group colours back to B-rep face indices.
#[must_use]
pub fn face_colors_by_index(mesh: &nodecraft_protocol::Mesh) -> Vec<[f32; 3]> {
    let mut colors = Vec::new();
    for (group, color) in mesh.face_groups.iter().zip(&mesh.face_colors) {
        let Some(index) =
            group.rsplit_once("face:").and_then(|(_, tail)| tail.parse::<usize>().ok())
        else {
            continue;
        };
        if colors.len() <= index {
            colors.resize(index + 1, DEFAULT_FACE_COLOUR);
        }
        colors[index] = *color;
    }
    colors
}

/// Quality requested for one body's display plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DisplayQuality {
    /// Full display plan at the given tolerance.
    Full(f64),
    /// Provisional plan at `solidcore_tess::preview` detail 1–8.
    Preview(u8),
    /// Display plan with a coarse base chord plus a camera-distance spatial
    /// size field that refines only the near portion of the body.
    Spatial { base_chord: f64, field: SpatialFieldSpec },
}

/// Canonical, hashable, ordered cache key distinguishing display, preview,
/// spatial, and proved export plans so an export can never reuse a sampled
/// display mesh even at the same tolerance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum PlanCacheTag {
    Full(u64),
    Preview(u8),
    Spatial { base_chord_bits: u64, field: SpatialFieldSpec },
    Export(u64),
}

impl DisplayQuality {
    fn key(self) -> PlanCacheTag {
        match self {
            Self::Full(tolerance) => PlanCacheTag::Full(tolerance.to_bits()),
            Self::Preview(detail) => PlanCacheTag::Preview(detail),
            Self::Spatial { base_chord, field } => {
                PlanCacheTag::Spatial { base_chord_bits: base_chord.to_bits(), field }
            }
        }
    }

    /// Base chord tolerance carried by this quality, if any (`None` for `Preview`).
    #[must_use]
    pub const fn base_tolerance(self) -> Option<f64> {
        match self {
            Self::Full(tolerance) => Some(tolerance),
            Self::Spatial { base_chord, .. } => Some(base_chord),
            Self::Preview(_) => None,
        }
    }
}

/// The normal viewport tolerance, used whenever no camera/viewport quality is
/// available (headless checks, export fallbacks, the first exact frame).
pub const DEFAULT_TOLERANCE: f64 = nodecraft_mesh::DEFAULT_DISPLAY_TOLERANCE;

/// The shared fallback quality. Callers with a camera use
/// [`lod::quality_for`] per body instead.
#[must_use]
pub const fn default_quality() -> DisplayQuality {
    DisplayQuality::Full(DEFAULT_TOLERANCE)
}

/// One cached body plan plus the data needed to derive its CPU mesh without
/// re-planning.
#[derive(Clone, Debug)]
pub struct CachedBodyPlan {
    pub plan: Arc<nodecraft_layers::tess::TessPlan>,
    /// Kernel edge id by record edge index.
    pub edge_ids: Vec<Option<String>>,
    /// The one class per plan edge, derived once with the plan.
    pub edge_classes: Vec<nodecraft_layers::PlanEdgeClass>,
    pub stats: nodecraft_layers::TessStats,
}

/// Bounded plan-only cache shared by one display worker.
#[derive(Clone, Debug)]
pub struct PlanCache {
    entries: HashMap<(BodyKey, PlanCacheTag), CachedBodyPlan>,
    order: RefCell<VecDeque<(BodyKey, PlanCacheTag)>>,
    limit: usize,
    hits: Cell<u64>,
}

impl Default for PlanCache {
    fn default() -> Self {
        Self::new(1024)
    }
}

impl PlanCache {
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: RefCell::new(VecDeque::new()),
            limit: limit.max(1),
            hits: Cell::new(0),
        }
    }

    fn promote(order: &mut VecDeque<(BodyKey, PlanCacheTag)>, key: (BodyKey, PlanCacheTag)) {
        if let Some(pos) = order.iter().position(|existing| *existing == key) {
            order.remove(pos);
        }
        order.push_back(key);
    }

    fn get_tag(&self, body: BodyKey, tag: PlanCacheTag) -> Option<CachedBodyPlan> {
        let key = (body, tag);
        let cached = self.entries.get(&key).cloned();
        if cached.is_some() {
            self.hits.set(self.hits.get().saturating_add(1));
            Self::promote(&mut self.order.borrow_mut(), key);
        }
        cached
    }

    fn insert_tag(
        &mut self,
        body: BodyKey,
        tag: PlanCacheTag,
        plan: Arc<nodecraft_layers::tess::TessPlan>,
        edge_ids: Vec<Option<String>>,
        edge_classes: Vec<nodecraft_layers::PlanEdgeClass>,
        stats: nodecraft_layers::TessStats,
    ) {
        let key = (body, tag);
        self.entries.insert(key, CachedBodyPlan { plan, edge_ids, edge_classes, stats });
        let order = self.order.get_mut();
        Self::promote(order, key);
        while self.entries.len() > self.limit {
            let Some(oldest) = order.pop_front() else { break };
            self.entries.remove(&oldest);
        }
    }

    #[must_use]
    pub fn get(&self, body: BodyKey, quality: DisplayQuality) -> Option<CachedBodyPlan> {
        self.get_tag(body, quality.key())
    }

    /// Number of successful plan lookups. Small camera moves that stay on the
    /// same LOD rung reuse plans and show up here; a re-tessellation does not.
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits.get()
    }

    pub fn reset_hits(&mut self) {
        self.hits.set(0);
    }

    pub fn insert(
        &mut self,
        body: BodyKey,
        quality: DisplayQuality,
        plan: Arc<nodecraft_layers::tess::TessPlan>,
        edge_ids: Vec<Option<String>>,
        edge_classes: Vec<nodecraft_layers::PlanEdgeClass>,
        stats: nodecraft_layers::TessStats,
    ) {
        self.insert_tag(body, quality.key(), plan, edge_ids, edge_classes, stats);
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Plan one immutable body for display (using sampled display proofs).
pub fn tessellate_body(
    brep: &Arc<nodecraft_solidcore::Brep>,
    quality: DisplayQuality,
) -> Result<nodecraft_layers::TessDisplay, String> {
    match quality {
        DisplayQuality::Full(tolerance) => nodecraft_layers::tessellate_kernel(brep, tolerance),
        DisplayQuality::Preview(detail) => {
            nodecraft_layers::tessellate_kernel_preview(brep, detail)
        }
        DisplayQuality::Spatial { base_chord, field } => {
            nodecraft_layers::tessellate_kernel_spatial(brep, base_chord, &field)
        }
    }
}

/// Export-quality settings. Display quality and export quality are deliberately
/// separate: an export may request a finer plan than the viewport and must not
/// reuse a coarse display plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExportOptions {
    /// Maximum chord tolerance for the export mesh.
    pub tolerance: f64,
    /// Require every triangle edge to be shared by exactly two triangles.
    pub require_closed: bool,
}

/// A mesh prepared for an exporter. The caller writes the format (STL, etc.).
#[derive(Clone, Debug)]
pub struct ExportMesh {
    pub mesh: nodecraft_protocol::Mesh,
    pub stats: Vec<nodecraft_layers::TessStats>,
}

/// Build an export mesh at export tolerance using proved `scx_tess::plan`
/// tessellation. Export plans are cached under a separate export tag so they
/// never reuse sampled display plans even at the same tolerance.
pub fn export_mesh(
    part: &ExactPart,
    options: ExportOptions,
    cache: &mut PlanCache,
) -> Result<ExportMesh, String> {
    let tag = PlanCacheTag::Export(options.tolerance.to_bits());
    let mut meshes = Vec::with_capacity(part.bodies.len());
    let mut stats = Vec::with_capacity(part.bodies.len());
    for body in &part.bodies {
        let mut display = match cache.get_tag(body.key, tag) {
            Some(cached) => nodecraft_layers::evaluate_plan_with_classes(
                &cached.plan,
                &cached.edge_ids,
                &cached.edge_classes,
            ),
            None => {
                let display =
                    nodecraft_layers::tessellate_for_export(&body.brep, options.tolerance)?;
                cache.insert_tag(
                    body.key,
                    tag,
                    display.plan.clone(),
                    display.plan_edge_ids.clone(),
                    display.edge_classes.clone(),
                    display.stats.clone(),
                );
                display
            }
        };
        apply_brep_face_colors(body.brep.as_ref(), &mut display.mesh);
        apply_placement(&mut display.mesh, &body.placement);
        stats.push(display.stats);
        meshes.push(display.mesh);
    }
    let mesh = if meshes.len() == 1 {
        meshes.pop().unwrap_or_default()
    } else {
        nodecraft_mesh::merge_meshes(meshes)
    };
    if mesh.faces.is_empty() {
        return Err("export mesh is empty".into());
    }
    if mesh.vertices.iter().flatten().any(|value| !value.is_finite()) {
        return Err("export mesh has a non-finite vertex".into());
    }
    if options.require_closed {
        // Plan evaluation shares vertices within a face but not across faces;
        // weld by position before checking that every edge has two faces.
        let point = |index: u32| -> Option<[i64; 3]> {
            let p = mesh.vertices.get(index as usize)?;
            Some(p.map(|value| (f64::from(value) * 1.0e6).round() as i64))
        };
        let mut edges = std::collections::HashMap::<[[i64; 3]; 2], usize>::new();
        for face in &mesh.faces {
            let Some(points) = face.map(point).into_iter().collect::<Option<Vec<_>>>() else {
                continue;
            };
            for [a, b] in [[points[0], points[1]], [points[1], points[2]], [points[2], points[0]]] {
                let key = if a <= b { [a, b] } else { [b, a] };
                *edges.entry(key).or_default() += 1;
            }
        }
        if let Some((edge, count)) = edges.into_iter().find(|(_, count)| *count != 2) {
            return Err(format!("export mesh is not closed at edge {edge:?} ({count} faces)"));
        }
    }
    Ok(ExportMesh { mesh, stats })
}

/// Write a Part as STEP through CADIR. The exact format writes the realized B-reps;
/// `format = "faceted"` writes the display mesh as planar triangular faces.
pub fn export_step(
    part: &ExactPart,
    path: &std::path::Path,
    values: &serde_json::Value,
) -> Result<(), String> {
    let breps = part.realized_breps()?;
    if breps.is_empty() {
        return Err("nothing to export".into());
    }
    let path_text = path.to_str().ok_or("export path is not UTF-8")?;
    let options = export_options(values)?;
    if values.get("format").and_then(serde_json::Value::as_str) == Some("faceted") {
        let mut cache = PlanCache::new(8);
        let mesh = export_mesh(
            part,
            ExportOptions { tolerance: 0.05, require_closed: false },
            &mut cache,
        )?;
        nodecraft_step::write_step_faceted(
            path_text,
            &mesh.mesh.vertices,
            &mesh.mesh.faces,
            &options,
        )?;
    } else {
        nodecraft_step::write_breps_exact_with_options(path_text, &breps, &options)?;
    }
    let bytes = std::fs::read(path).map_err(|error| format!("{path_text}: {error}"))?;
    let import = nodecraft_step::read_cad(&bytes, path_text)
        .map_err(|error| format!("exported STEP did not re-import: {error}"))?;
    if import.bodies.is_empty() {
        return Err(format!(
            "exported STEP did not re-import: {}",
            import.warnings.first().cloned().unwrap_or_else(|| "no bodies".into())
        ));
    }
    Ok(())
}

fn export_options(values: &serde_json::Value) -> Result<nodecraft_step::StepExportOptions, String> {
    let unit =
        values.get("unit").and_then(serde_json::Value::as_str).unwrap_or("mm").to_ascii_lowercase();
    if !matches!(unit.as_str(), "" | "mm" | "millimetre" | "millimeter") {
        return Err(format!("STEP export writes millimetres; {unit:?} output is not supported"));
    }
    let color = values
        .get("color")
        .and_then(serde_json::Value::as_str)
        .map(|color| {
            let hex = color.trim_start_matches('#');
            if hex.len() != 6 {
                return Err("color must be #RRGGBB".to_string());
            }
            let component = |range| {
                u8::from_str_radix(&hex[range], 16)
                    .map(|value| f64::from(value) / 255.0)
                    .map_err(|error| error.to_string())
            };
            Ok([component(0..2)?, component(2..4)?, component(4..6)?])
        })
        .transpose()?;
    Ok(nodecraft_step::StepExportOptions {
        product_name: values
            .get("productName")
            .or_else(|| values.get("fileName"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("solid")
            .to_string(),
        part_number: values
            .get("partNumber")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string(),
        revision: values
            .get("revision")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_string(),
        schema: values
            .get("schema")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("ap242")
            .to_string(),
        author: values.get("author").and_then(serde_json::Value::as_str).unwrap_or("").to_string(),
        organization: values
            .get("organization")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("NodeCraft")
            .to_string(),
        color,
        layer: values.get("layer").and_then(serde_json::Value::as_str).map(str::to_string),
    })
}

/// Mesh one standalone B-rep through the display service.
pub fn mesh_brep(
    brep: &std::sync::Arc<nodecraft_solidcore::Brep>,
    quality: DisplayQuality,
    cache: &mut PlanCache,
) -> Result<nodecraft_protocol::Mesh, String> {
    let part = ExactPart {
        bodies: vec![ExactBody {
            key: BodyKey::new(std::sync::Arc::as_ptr(brep) as u64, 0),
            brep: std::sync::Arc::clone(brep),
            placement: Placement::identity(),
            material: None,
            provenance: Vec::new(),
            face_origins: Vec::new(),
        }],
        datums: Vec::new(),
        physics: None,
        optics: None,
    };
    mesh_part(&part, quality, cache).map(|display| display.mesh)
}

/// Build mesh payloads by target id without a protocol `Request`. Used by the
/// session runtime compatibility path.
pub fn protocol_meshes_for_targets(
    targets: &[String],
    exact_parts: &std::collections::BTreeMap<String, ExactPart>,
    quality: DisplayQuality,
    cache: &mut PlanCache,
    binary: bool,
) -> std::collections::BTreeMap<String, nodecraft_protocol::MeshPayload> {
    use base64::Engine as _;
    let mut payloads = std::collections::BTreeMap::new();
    for target in targets {
        let Some(part) = exact_parts.get(target) else { continue };
        let Ok(display) = mesh_part(part, quality, cache) else { continue };
        let mut mesh = display.mesh;
        if binary {
            let encode = |values: &[[f32; 3]]| {
                let mut bytes = Vec::with_capacity(values.len() * 12);
                for value in values {
                    for component in value {
                        bytes.extend_from_slice(&component.to_le_bytes());
                    }
                }
                base64::engine::general_purpose::STANDARD.encode(bytes)
            };
            mesh.vertices_data = Some(encode(&mesh.vertices));
            mesh.normals_data = Some(encode(&mesh.normals));
            mesh.vertices.clear();
            mesh.normals.clear();
        }
        payloads.insert(target.clone(), nodecraft_protocol::MeshPayload { key: None, mesh });
    }
    payloads
}

/// Build the protocol mesh payloads for a set of mesh targets from exact Parts.
/// This is the display-service replacement for the engine's JSON mesh response.
pub fn protocol_meshes(
    request: &nodecraft_protocol::Request,
    exact_parts: &std::collections::BTreeMap<String, ExactPart>,
    quality: DisplayQuality,
    cache: &mut PlanCache,
) -> (std::collections::BTreeMap<String, nodecraft_protocol::MeshPayload>, Vec<String>) {
    use base64::Engine as _;
    let targets = request.mesh_targets.as_deref().unwrap_or(&request.targets);
    let mut payloads = std::collections::BTreeMap::new();
    let mut empty = Vec::new();
    for target in targets {
        if !request.targets.contains(target) {
            continue;
        }
        if request
            .nodes
            .iter()
            .find(|node| &node.id == target)
            .is_some_and(|node| nodecraft_node_contract::overlay_only(&node.node_type))
        {
            empty.push(target.clone());
            continue;
        }
        let Some(part) = exact_parts.get(target) else {
            empty.push(target.clone());
            continue;
        };
        let Ok(display) = mesh_part(part, quality, cache) else {
            empty.push(target.clone());
            continue;
        };
        let mut mesh = display.mesh;
        if request.binary_mesh {
            let encode = |values: &[[f32; 3]]| {
                let mut bytes = Vec::with_capacity(values.len() * 12);
                for value in values {
                    for component in value {
                        bytes.extend_from_slice(&component.to_le_bytes());
                    }
                }
                base64::engine::general_purpose::STANDARD.encode(bytes)
            };
            mesh.vertices_data = Some(encode(&mesh.vertices));
            mesh.normals_data = Some(encode(&mesh.normals));
            mesh.vertices.clear();
            mesh.normals.clear();
        }
        let key = request
            .nodes
            .iter()
            .find(|node| &node.id == target)
            .and_then(|node| node.cache.as_ref()?.key.clone());
        payloads.insert(target.clone(), nodecraft_protocol::MeshPayload { key, mesh });
    }
    (payloads, empty)
}

/// Display output for one exact Part.
#[derive(Clone, Debug, Default)]
pub struct PartDisplay {
    pub mesh: nodecraft_protocol::Mesh,
    /// Whole-body display plans.
    pub plans: Vec<PlanInstance>,
    /// Plans for the faces a fillet/chamfer operation added, when the B-rep
    /// carries blend-face marks. Used for the edit-mode feature ghost.
    pub feature_plans: Vec<PlanInstance>,
    pub stats: Vec<nodecraft_layers::TessStats>,
}

/// Plan-only display data: GPU plans plus a bounds carrier for the plan's
/// edges. No CPU triangle mesh and no world-space edge polylines are built: the
/// edge polylines stay local to each plan and are uploaded once with it.
#[derive(Clone, Debug, Default)]
pub struct PartPlans {
    pub plans: Vec<PlanInstance>,
    pub stats: Vec<nodecraft_layers::TessStats>,
    /// Eight bounds corners, no faces and no brep edges. The viewport uses it
    /// for camera fit/grid radius; the GPU ribbon pass uses the plan's own
    /// local-space edges.
    pub bounds_mesh: nodecraft_protocol::Mesh,
}

/// Apply a body's one composed placement value to a display mesh.
///
/// This is the single mesh placement path: vertices and normals through the
/// cached matrix, with winding flipped once when the chain contains a mirror.
/// It replaces the separate place/mirror/scale mesh helpers.
pub fn apply_placement(mesh: &mut nodecraft_protocol::Mesh, placement: &Placement) {
    if placement.is_identity() {
        return;
    }
    let matrix = *placement.matrix();
    for vertex in &mut mesh.vertices {
        let point =
            matrix.apply_point([f64::from(vertex[0]), f64::from(vertex[1]), f64::from(vertex[2])]);
        *vertex = [point[0] as f32, point[1] as f32, point[2] as f32];
    }
    for normal in &mut mesh.normals {
        let rotated =
            matrix.apply_vector([f64::from(normal[0]), f64::from(normal[1]), f64::from(normal[2])]);
        let length =
            (rotated[0] * rotated[0] + rotated[1] * rotated[1] + rotated[2] * rotated[2]).sqrt();
        if length > 1.0e-12 {
            *normal = [
                (rotated[0] / length) as f32,
                (rotated[1] / length) as f32,
                (rotated[2] / length) as f32,
            ];
        }
    }
    if placement.has_mirror() {
        for face in &mut mesh.faces {
            face.swap(1, 2);
        }
    }
}

fn brep_face_colours(brep: &nodecraft_solidcore::Brep, count: usize) -> Vec<[f32; 3]> {
    let face_colors = brep.face_colors();
    if face_colors.is_empty() {
        return Vec::new();
    }
    let mut colours = vec![DEFAULT_FACE_COLOUR; count];
    for (position, face) in brep.faces().enumerate() {
        if let Some(&color) = face_colors.get(&face.id())
            && let Some(slot) = colours.get_mut(position)
        {
            *slot = color;
        }
    }
    colours
}

/// Plan each body without evaluating the plan into triangles. Edges stay in
/// each plan's local space, ready for one GPU upload and per-body instancing.
pub fn plan_part(
    part: &ExactPart,
    quality: DisplayQuality,
    cache: &mut PlanCache,
) -> Result<PartPlans, String> {
    plan_part_with_qualities(part, quality, &BTreeMap::new(), &[], cache)
}

/// Plan each body at its own display quality. `default` is used for bodies
/// absent from `by_body`; `priority` lists body keys nearest/on-screen first so
/// the planner starts with the bodies the user is looking at.
///
/// Edge polylines are built from the same cached plan as the surface, so both
/// use exactly the body's chosen tolerance at every level.
pub fn plan_part_with_qualities(
    part: &ExactPart,
    default: DisplayQuality,
    by_body: &BTreeMap<BodyKey, DisplayQuality>,
    priority: &[BodyKey],
    cache: &mut PlanCache,
) -> Result<PartPlans, String> {
    let started = std::time::Instant::now();
    let body_count = part.bodies.len();
    let mut planned: Vec<Option<CachedBodyPlan>> = vec![None; part.bodies.len()];
    // Keyed by body and quality: one geometry key is planned once per level and
    // every instance of that body reuses the same plan Arc. A scatter of one
    // shape therefore shares GPU meshes at each level.
    let mut pending: BTreeMap<(BodyKey, PlanCacheTag), (DisplayQuality, Vec<usize>)> =
        BTreeMap::new();
    for (index, body) in part.bodies.iter().enumerate() {
        let quality = by_body.get(&body.key).copied().unwrap_or(default);
        if let Some(cached) = cache.get(body.key, quality) {
            planned[index] = Some(cached);
        } else {
            pending
                .entry((body.key, quality.key()))
                .or_insert_with(|| (quality, Vec::new()))
                .1
                .push(index);
        }
    }
    let rank: HashMap<BodyKey, usize> =
        priority.iter().enumerate().map(|(index, key)| (*key, index)).collect();
    let mut misses: Vec<(DisplayQuality, Vec<usize>)> = pending.values().cloned().collect();
    misses.sort_by_key(|(_, indices)| {
        indices
            .first()
            .and_then(|index| part.bodies.get(*index))
            .and_then(|body| rank.get(&body.key))
            .copied()
            .unwrap_or(usize::MAX)
    });
    let mut plan_threads = 0;
    if !misses.is_empty() {
        // Forest-like Parts have hundreds of independent bodies. Planning them
        // one by one is the remaining serial meshing bottleneck.
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZeroUsize::get)
            .clamp(1, 16)
            .min(misses.len());
        plan_threads = threads;
        let chunk = misses.len().div_ceil(threads);
        let mut results = Vec::with_capacity(misses.len());
        std::thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::new();
            for chunk in misses.chunks(chunk) {
                handles.push(scope.spawn(
                    move || -> Result<Vec<(BodyKey, DisplayQuality, CachedBodyPlan)>, String> {
                        let mut out = Vec::with_capacity(chunk.len());
                        for (quality, indices) in chunk {
                            let Some(index) = indices.first() else { continue };
                            let body = &part.bodies[*index];
                            let data = match *quality {
                                DisplayQuality::Full(tolerance) => nodecraft_layers::plan_kernel(
                                    body.brep.as_ref(),
                                    tolerance,
                                    None,
                                )?,
                                DisplayQuality::Preview(detail) => nodecraft_layers::plan_kernel(
                                    body.brep.as_ref(),
                                    DEFAULT_TOLERANCE,
                                    Some(detail),
                                )?,
                                DisplayQuality::Spatial { base_chord, field } => {
                                    nodecraft_layers::plan_kernel_spatial(
                                        body.brep.as_ref(),
                                        base_chord,
                                        &field,
                                    )?
                                }
                            };
                            out.push((
                                body.key,
                                *quality,
                                CachedBodyPlan {
                                    plan: data.plan,
                                    edge_ids: data.plan_edge_ids,
                                    edge_classes: data.edge_classes,
                                    stats: data.stats,
                                },
                            ));
                        }
                        Ok(out)
                    },
                ));
            }
            for handle in handles {
                let values =
                    handle.join().map_err(|_| "display planning thread panicked".to_owned())??;
                results.extend(values);
            }
            Ok(())
        })?;
        for (key, quality, data) in results {
            cache.insert(
                key,
                quality,
                data.plan.clone(),
                data.edge_ids.clone(),
                data.edge_classes.clone(),
                data.stats.clone(),
            );
            if let Some((_, indices)) = pending.get(&(key, quality.key())) {
                for &index in indices {
                    planned[index] = Some(data.clone());
                }
            }
        }
    }
    let mut plans = Vec::new();
    let mut stats = Vec::new();
    let body_ids = part_body_ids(part);
    // Only the bounds are derived from the edges. The polylines themselves stay
    // in `cached.plan.edges` and are uploaded once per plan by the GPU path.
    let mut edge_min = [f64::INFINITY; 3];
    let mut edge_max = [f64::NEG_INFINITY; 3];
    for (body_index, body) in part.bodies.iter().enumerate() {
        let cached = planned[body_index].take().ok_or("display plan missing after planning")?;
        stats.push(cached.stats.clone());
        let matrix = *body.placement.matrix();
        for polyline in &cached.plan.edges {
            for point in polyline {
                let p = matrix.apply_point([point.x, point.y, point.z]);
                for axis in 0..3 {
                    edge_min[axis] = edge_min[axis].min(p[axis]);
                    edge_max[axis] = edge_max[axis].max(p[axis]);
                }
            }
        }
        let face_colors = brep_face_colours(body.brep.as_ref(), cached.plan.faces.len());
        plans.push(PlanInstance {
            target: String::new(),
            plan: cached.plan,
            face_colors,
            material: body.material,
            body: body_ids[body_index],
            placement: body.placement.clone(),
            edge_ids: std::sync::Arc::from(cached.edge_ids),
            edge_classes: std::sync::Arc::from(cached.edge_classes),
            provenance: std::sync::Arc::from(body.provenance.clone()),
            face_origins: std::sync::Arc::from(body.face_origins.clone()),
        });
    }
    let mut bounds_mesh = nodecraft_protocol::Mesh::default();
    if edge_min[0].is_finite() && edge_max[0].is_finite() {
        let mut corners = Vec::with_capacity(8);
        for corner in 0..8 {
            corners.push([
                if corner & 1 == 0 { edge_min[0] } else { edge_max[0] } as f32,
                if corner & 2 == 0 { edge_min[1] } else { edge_max[1] } as f32,
                if corner & 4 == 0 { edge_min[2] } else { edge_max[2] } as f32,
            ]);
        }
        bounds_mesh.vertices = corners;
    }
    if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
        eprintln!(
            "[pool] plan_part bodies={body_count} misses={} threads={plan_threads} wall_ms={:.2}",
            misses.len(),
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(PartPlans { plans, stats, bounds_mesh })
}

/// Build the display mesh and GPU plans for an exact Part, reusing cached plans.
pub fn mesh_part(
    part: &ExactPart,
    quality: DisplayQuality,
    cache: &mut PlanCache,
) -> Result<PartDisplay, String> {
    mesh_part_impl(part, quality, &BTreeMap::new(), cache, false)
}

/// Build a CPU display mesh and GPU plans with one quality per body.
pub fn mesh_part_with_qualities(
    part: &ExactPart,
    default: DisplayQuality,
    by_body: &BTreeMap<BodyKey, DisplayQuality>,
    _priority: &[BodyKey],
    cache: &mut PlanCache,
) -> Result<PartDisplay, String> {
    mesh_part_impl(part, default, by_body, cache, false)
}

/// Like [`mesh_part`], but also builds plans for marked fillet/chamfer blend
/// faces. That requires cloning the body plan and is only needed for the
/// selected blend edit's ghost overlay.
pub fn mesh_part_with_features(
    part: &ExactPart,
    quality: DisplayQuality,
    cache: &mut PlanCache,
) -> Result<PartDisplay, String> {
    mesh_part_impl(part, quality, &BTreeMap::new(), cache, true)
}

/// [`mesh_part_with_features`] with per-body display quality.
pub fn mesh_part_with_features_and_qualities(
    part: &ExactPart,
    default: DisplayQuality,
    by_body: &BTreeMap<BodyKey, DisplayQuality>,
    _priority: &[BodyKey],
    cache: &mut PlanCache,
) -> Result<PartDisplay, String> {
    mesh_part_impl(part, default, by_body, cache, true)
}

fn mesh_part_impl(
    part: &ExactPart,
    default: DisplayQuality,
    by_body: &BTreeMap<BodyKey, DisplayQuality>,
    cache: &mut PlanCache,
    include_features: bool,
) -> Result<PartDisplay, String> {
    let mut meshes = Vec::new();
    let mut plans = Vec::new();
    let mut feature_plans = Vec::new();
    let mut stats = Vec::new();
    let body_ids = part_body_ids(part);
    for (body_index, body) in part.bodies.iter().enumerate() {
        let quality = by_body.get(&body.key).copied().unwrap_or(default);
        let mut display = match cache.get(body.key, quality) {
            Some(cached) => nodecraft_layers::evaluate_plan_with_classes(
                &cached.plan,
                &cached.edge_ids,
                &cached.edge_classes,
            ),
            None => {
                // `tessellate_body` already evaluated the plan into its display
                // mesh. Do not call `evaluate_plan` a second time on a miss.
                let display = tessellate_body(&body.brep, quality)?;
                cache.insert(
                    body.key,
                    quality,
                    display.plan.clone(),
                    display.plan_edge_ids.clone(),
                    display.edge_classes.clone(),
                    display.stats.clone(),
                );
                display
            }
        };
        apply_brep_face_colors(body.brep.as_ref(), &mut display.mesh);
        apply_placement(&mut display.mesh, &body.placement);
        if include_features
            && let Some(feature) = blend_feature_plan(
                body.brep.as_ref(),
                &display.plan,
                &body.placement,
                body_ids[body_index],
            )
        {
            feature_plans.push(feature);
        }
        stats.push(display.stats);
        plans.push(PlanInstance {
            target: String::new(),
            plan: std::sync::Arc::clone(&display.plan),
            face_colors: face_colors_by_index(&display.mesh),
            material: body.material,
            body: body_ids[body_index],
            placement: body.placement.clone(),
            edge_ids: std::sync::Arc::from(display.plan_edge_ids.clone()),
            edge_classes: std::sync::Arc::from(display.edge_classes.clone()),
            provenance: std::sync::Arc::from(body.provenance.clone()),
            face_origins: std::sync::Arc::from(body.face_origins.clone()),
        });
        meshes.push(display.mesh);
    }
    let mesh = if meshes.len() == 1 {
        meshes.pop().unwrap_or_default()
    } else {
        nodecraft_mesh::merge_meshes(meshes)
    };
    Ok(PartDisplay { mesh, plans, feature_plans, stats })
}

fn blend_feature_plan(
    brep: &nodecraft_solidcore::Brep,
    plan: &std::sync::Arc<nodecraft_layers::tess::TessPlan>,
    placement: &Placement,
    body: u64,
) -> Option<PlanInstance> {
    let marked = brep.blend_marks();
    if marked.is_empty() {
        return None;
    }
    let selected: std::collections::BTreeSet<usize> = brep
        .faces()
        .enumerate()
        .filter_map(|(pos, face)| marked.contains_key(&face.id()).then_some(pos))
        .collect();
    if selected.is_empty() || selected.iter().any(|index| *index >= plan.faces.len()) {
        return None;
    }
    let mut filtered = (**plan).clone();
    filtered.faces = selected.iter().filter_map(|index| plan.faces.get(*index).cloned()).collect();
    // The ghost is a face overlay; its edges stay out of the pickable edge set.
    filtered.edges = Vec::new();
    filtered.edge_faces = Vec::new();
    Some(PlanInstance {
        target: "feature".into(),
        plan: std::sync::Arc::new(filtered),
        face_colors: Vec::new(),
        material: None,
        body,
        placement: placement.clone(),
        edge_ids: std::sync::Arc::from(Vec::new()),
        edge_classes: std::sync::Arc::from(Vec::new()),
        provenance: std::sync::Arc::from(Vec::new()),
        face_origins: std::sync::Arc::from(Vec::new()),
    })
}

fn apply_brep_face_colors(brep: &nodecraft_solidcore::Brep, mesh: &mut nodecraft_protocol::Mesh) {
    let face_colors = brep.face_colors();
    if face_colors.is_empty() {
        mesh.face_colors.clear();
        return;
    }
    let mut by_face = std::collections::BTreeMap::new();
    for (position, face) in brep.faces().enumerate() {
        if let Some(&color) = face_colors.get(&face.id()) {
            by_face.insert(position, color);
        }
    }
    if by_face.is_empty() {
        mesh.face_colors.clear();
        return;
    }
    mesh.face_colors = mesh
        .face_groups
        .iter()
        .map(|group| {
            group
                .rsplit_once("face:")
                .and_then(|(_, tail)| tail.parse::<usize>().ok())
                .and_then(|index| by_face.get(&index).copied())
                .unwrap_or(DEFAULT_FACE_COLOUR)
        })
        .collect();
}

/// Exact B-rep fixtures for the display tests, built through `scx-make` (the
/// same constructors the engine's primitive nodes use). Lengths are mm.
#[cfg(test)]
pub(crate) mod test_support {
    use nodecraft_solidcore::{Brep, with_cx};
    use scx_num::frame::Frame;
    use scx_num::units::Length;
    use scx_num::vector3d::{Point3, Vec3};

    fn frame_at(origin: [f64; 3]) -> Frame {
        Frame::new(Point3::new(origin[0], origin[1], origin[2]), Vec3::Z, Vec3::X)
            .expect("test frame")
    }

    /// Box with its minimum corner at `min` and the given edge lengths.
    pub fn box_brep(min: [f64; 3], size: [f64; 3]) -> Brep {
        let frame = frame_at(min);
        let made =
            with_cx(|cx| scx_make::block(&frame, size.map(Length::from_mm), cx)).expect("box");
        Brep::new(made.body)
    }

    /// Sphere of `radius` centred on the origin.
    pub fn sphere_brep(radius: f64) -> Brep {
        let made = with_cx(|cx| scx_make::sphere(&Frame::WORLD, Length::from_mm(radius), cx))
            .expect("sphere");
        Brep::new(made.body)
    }

    /// Cylinder on +Z with its base centre at `base`.
    pub fn cylinder_brep(base: [f64; 3], radius: f64, height: f64) -> Brep {
        let made = with_cx(|cx| {
            scx_make::cylinder(
                &frame_at(base),
                Length::from_mm(radius),
                Length::from_mm(height),
                cx,
            )
        })
        .expect("cylinder");
        Brep::new(made.body)
    }

    /// Cone on +Z with its base centre at `base`.
    pub fn cone_brep(base: [f64; 3], bottom_radius: f64, top_radius: f64, height: f64) -> Brep {
        let made = with_cx(|cx| {
            scx_make::cone(
                &frame_at(base),
                [Length::from_mm(bottom_radius), Length::from_mm(top_radius)],
                Length::from_mm(height),
                cx,
            )
        })
        .expect("cone");
        Brep::new(made.body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{box_brep, cone_brep, cylinder_brep, sphere_brep};

    fn plan() -> Arc<nodecraft_layers::tess::TessPlan> {
        Arc::new(nodecraft_layers::tess::TessPlan::default())
    }

    #[test]
    fn export_step_writes_exact_breps_without_display_state() {
        let brep = box_brep([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(0, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let path = std::env::temp_dir().join("nodecraft-display-export-test.step");
        export_step(&part, &path, &serde_json::json!({"fileName": "test"})).expect("export");
        assert!(path.metadata().map(|meta| meta.len()).unwrap_or(0) > 0);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn marked_blend_faces_produce_a_feature_only_plan() {
        use nodecraft_solidcore::BlendFaceKind;
        let brep = box_brep([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]);
        let face = brep.faces().next().expect("box has faces").id();
        let brep = brep.with_added_blend_marks([(face, BlendFaceKind::Round)]);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(0, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(8);
        let display = mesh_part_with_features(&part, DisplayQuality::Full(0.35), &mut cache)
            .expect("display");
        assert_eq!(display.feature_plans.len(), 1);
        assert_eq!(display.feature_plans[0].plan.faces.len(), 1);
    }

    #[test]
    fn export_quality_has_its_own_plan_key_and_topology_check() {
        let brep = box_brep([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(0, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let display = mesh_part(&part, DisplayQuality::Full(0.35), &mut cache).expect("display");
        assert_eq!(cache.len(), 1);
        let export =
            export_mesh(&part, ExportOptions { tolerance: 0.2, require_closed: true }, &mut cache)
                .expect("export");
        assert!(!export.mesh.faces.is_empty());
        assert!(cache.len() >= 2, "export tolerance must not reuse the display plan");
        assert_eq!(display.plans.len(), 1);
    }

    #[test]
    fn mesh_part_meshes_an_exact_brep_without_a_graph() {
        let brep = box_brep([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(0, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let display = mesh_part(&part, DisplayQuality::Full(0.35), &mut cache).expect("mesh");
        assert!(!display.mesh.faces.is_empty());
        assert_eq!(display.plans.len(), 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn instances_of_one_body_share_one_plan() {
        let brep = box_brep([-1.0, -1.0, -1.0], [2.0, 2.0, 2.0]);
        let key = BodyKey::new(7, 0);
        let brep = std::sync::Arc::new(brep);
        let part = ExactPart {
            bodies: (0..3)
                .map(|_| ExactBody {
                    key,
                    brep: std::sync::Arc::clone(&brep),
                    placement: Placement::identity(),
                    material: None,
                    provenance: Vec::new(),
                    face_origins: Vec::new(),
                })
                .collect(),
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(16);
        let planned = plan_part(&part, DisplayQuality::Full(0.35), &mut cache).expect("plan");
        assert_eq!(planned.plans.len(), 3);
        assert!(std::sync::Arc::ptr_eq(&planned.plans[0].plan, &planned.plans[1].plan));
        assert!(std::sync::Arc::ptr_eq(&planned.plans[1].plan, &planned.plans[2].plan));
        assert_eq!(planned.plans[0].body, body_instance_id(key, 0));
        assert_eq!(planned.plans[1].body, body_instance_id(key, 1));
        assert_eq!(planned.plans[2].body, body_instance_id(key, 2));
        assert_ne!(
            planned.plans[0].body, planned.plans[1].body,
            "copies of one shared plan need distinct colour identities",
        );
    }

    #[test]
    fn body_instance_identity_is_per_provenance_and_per_copy() {
        let first = BodyKey::new(41, 0);
        let other_body = BodyKey::new(41, 1);
        let other_source = BodyKey::new(42, 0);
        assert_eq!(body_instance_id(first, 0), body_instance_id(first, 0));
        assert_ne!(body_instance_id(first, 0), body_instance_id(first, 1));
        assert_ne!(body_instance_id(first, 0), body_instance_id(other_body, 0));
        assert_ne!(body_instance_id(first, 0), body_instance_id(other_source, 0));
    }

    #[test]
    fn per_body_quality_drives_surface_and_edge_polylines() {
        let brep = Arc::new(sphere_brep(10.0));
        let fine = BodyKey::new(1, 0);
        let coarse = BodyKey::new(2, 0);
        let part = ExactPart {
            bodies: vec![
                ExactBody {
                    key: fine,
                    brep: Arc::clone(&brep),
                    placement: Placement::identity(),
                    material: None,
                    provenance: Vec::new(),
                    face_origins: Vec::new(),
                },
                ExactBody {
                    key: coarse,
                    brep: Arc::clone(&brep),
                    placement: Placement::identity(),
                    material: None,
                    provenance: Vec::new(),
                    face_origins: Vec::new(),
                },
            ],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let by_body = BTreeMap::from([
            (fine, DisplayQuality::Full(0.05)),
            (coarse, DisplayQuality::Full(1.6)),
        ]);
        let mut cache = PlanCache::new(8);
        let planned = plan_part_with_qualities(
            &part,
            default_quality(),
            &by_body,
            &[coarse, fine],
            &mut cache,
        )
        .expect("per-body plan");
        assert_eq!(planned.plans.len(), 2);
        assert_eq!(cache.len(), 2, "one plan per body and level");

        let triangles = |plans: &PartPlans| -> usize {
            plans
                .plans
                .iter()
                .map(|instance| {
                    instance.plan.faces.iter().map(|face| face.triangles.len()).sum::<usize>()
                })
                .sum()
        };
        let fine_only = plan_part(
            &ExactPart {
                bodies: vec![part.bodies[0].clone()],
                datums: Vec::new(),
                physics: None,
                optics: None,
            },
            DisplayQuality::Full(0.05),
            &mut PlanCache::new(2),
        )
        .expect("fine plan");
        let coarse_only = plan_part(
            &ExactPart {
                bodies: vec![part.bodies[1].clone()],
                datums: Vec::new(),
                physics: None,
                optics: None,
            },
            DisplayQuality::Full(1.6),
            &mut PlanCache::new(2),
        )
        .expect("coarse plan");
        assert!(
            triangles(&fine_only) > triangles(&coarse_only),
            "the fine level must carry more triangles than the coarse level",
        );
        assert_eq!(triangles(&planned), triangles(&fine_only) + triangles(&coarse_only));
        // No world-space edge copy is built. The display payload is a bounds
        // carrier only; each plan keeps its local-space polylines for the one
        // GPU ribbon upload.
        assert_eq!(planned.bounds_mesh.vertices.len(), 8, "eight bounds corners");
        assert!(planned.bounds_mesh.brep_edges.is_empty());
        assert!(planned.plans.iter().all(|instance| !instance.plan.edges.is_empty()));
        assert_eq!(planned.plans[0].plan.edges.len(), fine_only.plans[0].plan.edges.len(),);
        assert_eq!(planned.plans[1].plan.edges.len(), coarse_only.plans[0].plan.edges.len(),);
    }

    #[test]
    fn plan_instances_and_meshes_carry_the_tessellation_edge_classes() {
        let brep = cone_brep([0.0, 0.0, -20.0], 20.0, 0.0, 40.0);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(4, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let first = mesh_part(&part, DisplayQuality::Full(0.2), &mut cache).expect("cone");
        let seam_bit = nodecraft_layers::PlanEdgeClass::SEAM.bits();
        assert!(
            first.plans[0].edge_classes.iter().any(|class| class.is_seam()),
            "the plan instance carries the cone's seam class",
        );
        assert!(
            first.mesh.brep_edges.iter().any(|edge| edge.class & seam_bit != 0),
            "the CPU mesh carries the same seam class",
        );
        let second = mesh_part(&part, DisplayQuality::Full(0.2), &mut cache).expect("cached cone");
        assert_eq!(
            second.plans[0].edge_classes.as_ref(),
            first.plans[0].edge_classes.as_ref(),
            "a cache hit keeps the classes without recomputing them",
        );
        assert!(
            second.mesh.brep_edges.iter().any(|edge| edge.class & seam_bit != 0),
            "a cache hit's CPU mesh keeps the seam class",
        );
    }

    #[test]
    fn repeated_quality_reuses_the_cached_plan_and_counts_hits() {
        let brep = cylinder_brep([0.0, 0.0, 0.0], 10.0, 20.0);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(3, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let first = plan_part(&part, DisplayQuality::Full(0.2), &mut cache).expect("first plan");
        let hits_after_first = cache.hits();
        assert_eq!(hits_after_first, 0, "the first plan is a miss");
        let second = plan_part(&part, DisplayQuality::Full(0.2), &mut cache).expect("second plan");
        assert!(cache.hits() > hits_after_first, "the unchanged level must reuse the plan");
        assert_eq!(cache.len(), 1, "one body and one level means one plan");
        assert!(Arc::ptr_eq(&first.plans[0].plan, &second.plans[0].plan));
    }

    #[test]
    fn quality_is_part_of_the_plan_key() {
        let mut cache = PlanCache::new(4);
        let key = BodyKey::new(0, 0);
        cache.insert(
            key,
            DisplayQuality::Full(0.35),
            plan(),
            Vec::new(),
            Vec::new(),
            nodecraft_layers::TessStats::default(),
        );
        assert!(cache.get(key, DisplayQuality::Full(0.35)).is_some());
        assert!(cache.get(key, DisplayQuality::Full(0.2)).is_none());
        assert!(cache.get(key, DisplayQuality::Preview(1)).is_none());
    }

    #[test]
    fn export_mesh_does_not_reuse_sampled_display_plan_at_same_tolerance() {
        let brep = cylinder_brep([0.0, 0.0, 0.0], 10.0, 30.0);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(42, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let _display = mesh_part(&part, DisplayQuality::Full(0.2), &mut cache).expect("display");
        assert_eq!(cache.len(), 1);
        let hits_before = cache.hits();
        let export =
            export_mesh(&part, ExportOptions { tolerance: 0.2, require_closed: true }, &mut cache)
                .expect("export");
        assert!(!export.mesh.faces.is_empty());
        assert_eq!(cache.hits(), hits_before, "export must not reuse a sampled display plan");
        assert_eq!(cache.len(), 2, "export must store under its own cache tag");
        // Repeated export at the same tolerance hits the export entry.
        let _export2 =
            export_mesh(&part, ExportOptions { tolerance: 0.2, require_closed: true }, &mut cache)
                .expect("export 2");
        assert_eq!(cache.hits(), hits_before + 1);
    }

    #[test]
    fn spatial_quality_is_part_of_plan_cache_key_and_plannable() {
        let brep = cylinder_brep([0.0, 0.0, 0.0], 10.0, 500.0);
        let key = BodyKey::new(99, 0);
        let part = ExactPart {
            bodies: vec![ExactBody {
                key,
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: Vec::new(),
                face_origins: Vec::new(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let field = SpatialFieldSpec::quantized([0.0, -40.0, 10.0], 4.0, 0.0014, 24.0, 1.5, 12.0)
            .expect("field");
        let spatial = DisplayQuality::Spatial { base_chord: 0.8, field };
        assert_eq!(spatial.base_tolerance(), Some(0.8));
        assert_eq!(DisplayQuality::Preview(2).base_tolerance(), None);

        let mut cache = PlanCache::new(4);
        let first = plan_part(&part, spatial, &mut cache).expect("spatial plan");
        assert_eq!(cache.len(), 1);
        assert!(cache.get(key, DisplayQuality::Full(0.8)).is_none());
        let second = plan_part(&part, spatial, &mut cache).expect("cached spatial plan");
        assert!(Arc::ptr_eq(&first.plans[0].plan, &second.plans[0].plan));
    }

    #[test]
    fn plan_instance_carries_provenance_and_face_origins() {
        let brep = box_brep([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]);
        let face_count = brep.faces().count();
        let expected_provenance =
            vec!["solid".to_owned(), "translate".to_owned(), "look".to_owned()];
        let expected_origins: Vec<Option<String>> = (0..face_count)
            .map(|idx| Some(if idx == 0 { "fillet".to_owned() } else { "solid".to_owned() }))
            .collect();
        let part = ExactPart {
            bodies: vec![ExactBody {
                key: BodyKey::new(9, 0),
                brep: Arc::new(brep),
                placement: Placement::identity(),
                material: None,
                provenance: expected_provenance.clone(),
                face_origins: expected_origins.clone(),
            }],
            datums: Vec::new(),
            physics: None,
            optics: None,
        };
        let mut cache = PlanCache::new(4);
        let planned = plan_part(&part, DisplayQuality::Full(0.35), &mut cache).expect("plan_part");
        assert_eq!(planned.plans.len(), 1);
        assert_eq!(planned.plans[0].provenance.as_ref(), expected_provenance.as_slice());
        assert_eq!(planned.plans[0].face_origins.as_ref(), expected_origins.as_slice());

        let meshed = mesh_part(&part, DisplayQuality::Full(0.35), &mut cache).expect("mesh_part");
        assert_eq!(meshed.plans.len(), 1);
        assert_eq!(meshed.plans[0].provenance.as_ref(), expected_provenance.as_slice());
        assert_eq!(meshed.plans[0].face_origins.as_ref(), expected_origins.as_slice());
    }

    #[test]
    fn uncoloured_bodies_leave_face_colors_empty_and_partial_bodies_use_srgb_default() {
        let brep = box_brep([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]);
        let face_count = brep.faces().count();
        assert!(
            brep_face_colours(&brep, face_count).is_empty(),
            "bodies without Look colours should leave face_colors empty so GPU falls back to DEFAULT_FACE_COLOUR"
        );
        let first_id = brep.faces().next().expect("face").id();
        let red = [0.9, 0.1, 0.1];
        let brep = brep.with_face_colors(BTreeMap::from([(first_id, red)]));
        let colours = brep_face_colours(&brep, face_count);
        assert_eq!(colours.len(), face_count);
        assert_eq!(colours[0], red);
        assert!(
            colours[1..].iter().all(|&c| c == DEFAULT_FACE_COLOUR),
            "unauthored faces on a partially coloured body must use sRGB DEFAULT_FACE_COLOUR"
        );
    }

    #[test]
    fn plan_cache_promotes_recently_accessed_entries_for_lru_eviction() {
        let brep = Arc::new(box_brep([-5.0, -5.0, -5.0], [10.0, 10.0, 10.0]));
        let quality = DisplayQuality::Full(0.35);
        let tess = tessellate_body(&brep, quality).expect("tessellate");
        let plan = Arc::new(tess.plan);
        let mut cache = PlanCache::new(2);
        let key_a = BodyKey::new(1, 0);
        let key_b = BodyKey::new(2, 0);
        let key_c = BodyKey::new(3, 0);

        cache.insert(key_a, quality, Arc::clone(&plan), Vec::new(), Vec::new(), tess.stats.clone());
        cache.insert(key_b, quality, Arc::clone(&plan), Vec::new(), Vec::new(), tess.stats.clone());
        // Touch A so B becomes least recently used.
        assert!(cache.get(key_a, quality).is_some());
        cache.insert(key_c, quality, Arc::clone(&plan), Vec::new(), Vec::new(), tess.stats);

        assert!(cache.get(key_a, quality).is_some(), "recently accessed A must stay cached");
        assert!(cache.get(key_b, quality).is_none(), "least recently used B must be evicted");
        assert!(cache.get(key_c, quality).is_some(), "newly inserted C must stay cached");
    }
}
