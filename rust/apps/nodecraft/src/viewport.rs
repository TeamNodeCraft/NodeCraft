//! CPU viewport built on SolidCraft's camera, scene and rasterizer.
//!
//! The wgpu path from `solidcraft-viewport-gpu` will replace the rasterizer once the viewport
//! adapter lands. Keeping the camera/scene/raster on SolidCraft types means the
//! switch is local to this module.

use nodecraft_protocol::Mesh as NodeMesh;
use solidcraft_viewport::{Camera, Rgb, Scene, SceneLine, SceneMesh, StandardView};

use crate::adapter::{self, DisplayMesh};
#[cfg(feature = "gpu-viewport")]
use crate::gpu_viewport::GpuViewport;
use crate::hover::HoverMap;
use crate::viewer_gizmo::{self, Gizmo, GizmoState};
use crate::viewport_grid::{GridKind, grid_lines};
use solidcore_record::Vec3;
use solidcraft_geom::prelude::*;

/// The shared world origin used by both the XY construction grid and the
/// Home/ISO framing. Keeping one constant makes the view centre and the grid
/// origin the same point by construction.
const VIEW_ORIGIN: solidcore_record::Vec3 = solidcore_record::Vec3::ZERO;

/// Shared sRGB fallback colour from `nodecraft-display` so every colour source
/// (plan table, CPU mesh, LOD mesh, and unauthored faces) uses one constant.
pub(crate) use nodecraft_display::DEFAULT_FACE_COLOUR;

/// The plan path's enablement and override colour. Face-colours deliberately
/// does not appear in the enable decision: it is a table fill on the same plan
/// renderer, not a reason to fall back to the CPU object mesh (which plan-only
/// evaluation leaves without triangles).
fn plan_draw_state(
    plans_empty: bool,
    _face_colours: bool,
    ignore_look: bool,
) -> (bool, Option<[f32; 3]>) {
    (!plans_empty, ignore_look.then_some(DEFAULT_FACE_COLOUR))
}

fn lens_shift_for_visible(full: egui::Rect, visible: egui::Rect) -> [f32; 2] {
    [
        2.0 * (visible.center().x - full.center().x) / full.width().max(1.0),
        -2.0 * (visible.center().y - full.center().y) / full.height().max(1.0),
    ]
}

fn parse_standard_view(name: &str) -> Option<StandardView> {
    match name.trim().to_ascii_lowercase().as_str() {
        "iso" | "isometric" | "home" => Some(StandardView::Iso),
        "front" => Some(StandardView::Front),
        "back" => Some(StandardView::Back),
        "left" => Some(StandardView::Left),
        "right" => Some(StandardView::Right),
        "top" => Some(StandardView::Top),
        "bottom" => Some(StandardView::Bottom),
        _ => None,
    }
}

fn apply_standard_orientation_to(camera: &mut Camera, view: StandardView) {
    let (yaw, pitch) = view.angles();
    // SolidCraft's yaw sign is opposite the Swift viewer's projection convention.
    // Iso is the view that exposes the mirror; front/back are unchanged by yaw 0/pi.
    camera.yaw = if matches!(view, StandardView::Iso) { -yaw } else { yaw };
    camera.pitch = pitch;
    camera.roll = 0.0;
}

#[cfg(feature = "gpu-viewport")]
fn fit_camera_to_bounds(
    camera: &mut Camera,
    bounds: &solidcraft_geom::Aabb3,
    aspect: f64,
    margin: f64,
) {
    let min = bounds.min;
    let max = bounds.max;
    let valid = [min.x, min.y, min.z, max.x, max.y, max.z].iter().all(|v| v.is_finite())
        && min.x <= max.x
        && min.y <= max.y
        && min.z <= max.z;
    if !valid {
        camera.distance = camera.distance.max(1.0);
        return;
    }
    let center = Vec3::new((min.x + max.x) * 0.5, (min.y + max.y) * 0.5, (min.z + max.z) * 0.5);
    camera.target = center;
    let (right, up, _) = camera.basis();
    let back = camera.back();
    let safe_aspect = aspect.max(1.0e-3);
    let mut required = 1.0_f64;
    if camera.fov > 0.0 {
        let tan_y = (camera.fov * 0.5).tan().max(1.0e-4);
        let tan_x = tan_y * safe_aspect;
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let offset = Vec3::new(x, y, z) - center;
                    let half_x = offset.dot(right).abs();
                    let half_y = offset.dot(up).abs();
                    let depth = offset.dot(back);
                    required = required
                        .max(half_y * margin / tan_y + depth)
                        .max(half_x * margin / tan_x + depth);
                }
            }
        }
    } else {
        let ortho_scale = if camera.distance > 1.0e-6 {
            (camera.half_height() / camera.distance).max(1.0e-4)
        } else {
            0.4
        };
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for x in [min.x, max.x] {
            for y in [min.y, max.y] {
                for z in [min.z, max.z] {
                    let offset = Vec3::new(x, y, z) - center;
                    max_x = max_x.max(offset.dot(right).abs());
                    max_y = max_y.max(offset.dot(up).abs());
                }
            }
        }
        required = required
            .max(max_y * margin / ortho_scale)
            .max(max_x * margin / (ortho_scale * safe_aspect));
    }
    camera.distance = required.max(1.0);
}

fn center_distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Rendering style for B-rep edges in the 3D viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum EdgeStyle {
    #[default]
    Auto,
    Dark,
    Light,
    Subtle,
}

/// World axis perpendicular to the interactive section / clipping plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ClipAxis {
    X,
    Y,
    #[default]
    Z,
}

/// Real-time GPU surface inspection mode for the 3D viewport.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SurfaceAnalysisMode {
    #[default]
    None,
    Zebra,
    Curvature,
    DraftAngle,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ViewSettings {
    /// Draw the shaded solid with alpha blending.
    pub translucent: bool,
    /// Cast soft directional shadows from the key light.
    #[serde(default = "default_shadows")]
    pub shadows: bool,
    /// Screen-space ambient occlusion, 1-bounce SSGI, and screen-space reflections.
    #[serde(default = "default_ssao")]
    pub ssao: bool,
    /// Progressive path-traced Studio Global Illumination when camera & geometry settle.
    #[serde(default = "default_studio_gi")]
    pub studio_gi: bool,
    /// Opacity of the transform edit ghost layer, 0 = fully transparent,
    /// 1 = fully opaque.
    pub ghost_opacity: f32,
    /// Ignore face colours authored by Look nodes for display only.
    pub ignore_look_colors: bool,
    pub edges: bool,
    /// Draw the XY ground grid, including the axis lines drawn with it.
    pub grid: bool,
    pub triangles: bool,
    /// Draw one normal per display face.
    pub normals: bool,
    /// Tint each display face from a stable palette.
    pub face_colours: bool,
    /// Zebra-stripe reflection analysis for checking surface continuity (legacy flag,
    /// kept in sync with [`Self::surface_analysis`]).
    pub zebra: bool,
    /// Real-time GPU surface inspection mode (Zebra stripes, Curvature map, Draft angle).
    #[serde(default)]
    pub surface_analysis: SurfaceAnalysisMode,
    /// Stripe density for Zebra surface analysis (`6..=32`).
    #[serde(default = "default_zebra_stripes")]
    pub zebra_stripes: f32,
    /// Minimum draft-angle threshold in degrees for Draft Angle analysis (`0.5..=10.0`).
    #[serde(default = "default_draft_angle_deg")]
    pub draft_angle_deg: f32,
    /// Sensitivity multiplier for Signed Mean Curvature analysis (`10..=500`).
    #[serde(default = "default_curvature_scale")]
    pub curvature_scale: f32,
    /// PBR material roughness.
    pub roughness: f32,
    /// PBR material metallic fraction.
    pub metallic: f32,
    /// When true, the viewport Roughness/Metallic sliders override per-body Look
    /// material settings across the whole scene.
    #[serde(default)]
    pub override_material: bool,
    /// CAD-style mouse navigation: middle drag orbits, Shift+middle pans.
    pub cad_mouse: bool,
    /// Multiplier for pan interaction speed.
    pub pan_speed: f32,
    /// Multiplier for orbit interaction speed.
    pub orbit_speed: f32,
    /// Display tessellation error budget in logical (on-screen) pixels.
    /// Per-body screen-space LOD chooses each body's tolerance from this; the
    /// display crate converts it to physical pixels once at `pixels_per_point`.
    #[serde(default = "default_display_error_px")]
    pub display_error_px: f64,
    /// Standard B-rep edge width in screen pixels. Ghost and highlight edges
    /// derive their widths from this one value. The GPU edge ribbon reads it
    /// from a uniform, so changing it never rebuilds a plan or re-uploads an
    /// edge. The viewport size is physical pixels, so this is one device pixel
    /// at any HiDPI scale, exactly as the previous fixed width was.
    #[serde(default = "default_edge_width_px")]
    pub edge_width_px: f32,
    /// Draw seam edges (a seam between two pieces of one smooth surface, such
    /// as a cone's wall line or a sphere's meridian). Off by default, matching
    /// SolidCore's shaded display. This is a uniform mask: toggling it never
    /// rebuilds a plan or re-uploads an edge.
    #[serde(default)]
    pub show_seam_edges: bool,
    /// Direct key/fill/rim light intensity multiplier.
    #[serde(default = "default_light_intensity")]
    pub direct_intensity: f32,
    /// Ambient / image-based lighting (IBL) intensity multiplier.
    #[serde(default = "default_light_intensity")]
    pub ambient_intensity: f32,
    /// Style preset for B-rep edges.
    #[serde(default)]
    pub edge_style: EdgeStyle,
    /// Enable the interactive section / clipping plane.
    #[serde(default)]
    pub clip_enabled: bool,
    /// Normal axis of the section / clipping plane.
    #[serde(default)]
    pub clip_axis: ClipAxis,
    /// Normalized position along the clipped axis bounds (0..=1).
    #[serde(default = "default_clip_position")]
    pub clip_position: f32,
    /// Flip which half-space is removed by the section plane.
    #[serde(default)]
    pub clip_flip: bool,
    /// Fill the cross-section opening with a solid cap.
    #[serde(default = "default_clip_cap")]
    pub clip_cap: bool,
}

/// Default stripe density for Zebra surface analysis.
#[must_use]
pub fn default_zebra_stripes() -> f32 {
    14.0
}

/// Default draft-angle threshold in degrees for Draft Angle surface analysis.
#[must_use]
pub fn default_draft_angle_deg() -> f32 {
    2.0
}

#[must_use]
pub fn default_curvature_scale() -> f32 {
    120.0
}

/// Default multiplier for direct and ambient/IBL lighting intensity.
#[must_use]
pub fn default_light_intensity() -> f32 {
    1.0
}

/// Default normalized section / clipping plane position along the active axis.
#[must_use]
pub fn default_clip_position() -> f32 {
    0.5
}

/// Section / clipping planes render a solid cap by default.
#[must_use]
pub fn default_clip_cap() -> bool {
    true
}

/// Soft directional shadows are enabled by default in the 3D viewer.
#[must_use]
pub fn default_shadows() -> bool {
    true
}

/// Screen-space ambient occlusion is enabled by default in the 3D viewer.
#[must_use]
pub fn default_ssao() -> bool {
    true
}

/// Progressive Studio Global Illumination is enabled by default in the 3D viewer.
#[must_use]
pub fn default_studio_gi() -> bool {
    true
}

/// Independent per-request overrides for offscreen scratch 3D captures.
///
/// Every unset field resolves from [`ViewSettings::default()`] (clean shaded
/// studio view, opaque, no section cut, no grid) so user toggles in the live
/// viewport (X-ray, section plane, edges, shadows, projection) never leak into
/// automated/MCP offscreen captures.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OffscreenViewOverrides {
    pub translucent: Option<bool>,
    pub shadows: Option<bool>,
    pub ssao: Option<bool>,
    pub edges: Option<bool>,
    pub triangles: Option<bool>,
    pub zebra: Option<bool>,
    pub clip_enabled: Option<bool>,
    pub clip_axis: Option<ClipAxis>,
    pub clip_position: Option<f32>,
    pub clip_flip: Option<bool>,
    pub clip_cap: Option<bool>,
    pub direct_intensity: Option<f32>,
    pub ambient_intensity: Option<f32>,
    pub projection: Option<String>,
}

impl OffscreenViewOverrides {
    /// Build a standalone [`ViewSettings`] for the scratch offscreen pass.
    #[must_use]
    pub fn resolve(&self, grid: bool) -> ViewSettings {
        let mut view = ViewSettings { grid, ..ViewSettings::default() };
        if let Some(v) = self.translucent {
            view.translucent = v;
        }
        if let Some(v) = self.shadows {
            view.shadows = v;
        }
        if let Some(v) = self.ssao {
            view.ssao = v;
        }
        if let Some(v) = self.edges {
            view.edges = v;
        }
        if let Some(v) = self.triangles {
            view.triangles = v;
        }
        if let Some(v) = self.zebra {
            view.zebra = v;
            view.surface_analysis =
                if v { SurfaceAnalysisMode::Zebra } else { SurfaceAnalysisMode::None };
        }
        if let Some(v) = self.clip_enabled {
            view.clip_enabled = v;
        }
        if let Some(v) = self.clip_axis {
            view.clip_axis = v;
        }
        if let Some(v) = self.clip_position {
            view.clip_position = v.clamp(0.0, 1.0);
        }
        if let Some(v) = self.clip_flip {
            view.clip_flip = v;
        }
        if let Some(v) = self.clip_cap {
            view.clip_cap = v;
        }
        if let Some(v) = self.direct_intensity {
            view.direct_intensity = v.clamp(0.0, 3.0);
        }
        if let Some(v) = self.ambient_intensity {
            view.ambient_intensity = v.clamp(0.0, 3.0);
        }
        view
    }
}

/// Default screen-space display error budget, in logical (on-screen) pixels.
#[must_use]
pub fn default_display_error_px() -> f64 {
    nodecraft_display::LodParams::DEFAULT_ERROR_PX
}

/// The standard B-rep edge width in screen pixels. 1.0 is the width the
/// viewport drew before the setting existed.
#[must_use]
pub fn default_edge_width_px() -> f32 {
    1.0
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            translucent: false,
            shadows: default_shadows(),
            ssao: default_ssao(),
            studio_gi: default_studio_gi(),
            ghost_opacity: 0.45,
            ignore_look_colors: false,
            edges: true,
            grid: true,
            triangles: false,
            normals: false,
            face_colours: false,
            zebra: false,
            surface_analysis: SurfaceAnalysisMode::None,
            zebra_stripes: default_zebra_stripes(),
            draft_angle_deg: default_draft_angle_deg(),
            curvature_scale: default_curvature_scale(),
            roughness: 0.42,
            metallic: 0.0,
            override_material: false,
            cad_mouse: true,
            pan_speed: 1.0,
            orbit_speed: 1.0,
            display_error_px: default_display_error_px(),
            edge_width_px: default_edge_width_px(),
            show_seam_edges: false,
            direct_intensity: default_light_intensity(),
            ambient_intensity: default_light_intensity(),
            edge_style: EdgeStyle::Auto,
            clip_enabled: false,
            clip_axis: ClipAxis::Z,
            clip_position: default_clip_position(),
            clip_flip: false,
            clip_cap: default_clip_cap(),
        }
    }
}

/// The one grid visibility decision shared by the CPU scene and the GPU
/// grid/axis passes. Display-only: toggling it never asks the engine to
/// re-evaluate or re-tessellate.
pub(crate) fn draws_grid(view: &ViewSettings) -> bool {
    view.grid
}

impl ViewSettings {
    /// Single shared source of truth for the active surface analysis mode,
    /// honoring the legacy `zebra` flag when `surface_analysis` is `None`.
    #[must_use]
    pub const fn effective_surface_analysis(self) -> SurfaceAnalysisMode {
        match self.surface_analysis {
            SurfaceAnalysisMode::None if self.zebra => SurfaceAnalysisMode::Zebra,
            mode => mode,
        }
    }

    /// Uniform encoding `(analysis_mode, analysis_param)` uploaded to the GPU
    /// PBR fragment shader (`0 = None`, `1 = Zebra`, `2 = Curvature`, `3 = DraftAngle`).
    #[must_use]
    pub fn surface_analysis_uniforms(self) -> (u32, f32) {
        match self.effective_surface_analysis() {
            SurfaceAnalysisMode::None => (0, 0.0),
            SurfaceAnalysisMode::Zebra => (1, self.zebra_stripes.clamp(6.0, 32.0)),
            SurfaceAnalysisMode::Curvature => (2, self.curvature_scale.clamp(10.0, 500.0)),
            SurfaceAnalysisMode::DraftAngle => (3, self.draft_angle_deg.clamp(0.5, 10.0)),
        }
    }

    fn any_extra(self) -> bool {
        self.translucent
            || !self.shadows
            || !self.ssao
            || !self.studio_gi
            || !self.edges
            || !self.grid
            || self.triangles
            || self.normals
            || self.face_colours
            || self.effective_surface_analysis() != SurfaceAnalysisMode::None
            || self.ignore_look_colors
            || self.override_material
            || self.show_seam_edges
            || self.edge_style != EdgeStyle::Auto
            || self.clip_enabled
            || (self.ghost_opacity - 0.45).abs() > f32::EPSILON
            || (self.direct_intensity - default_light_intensity()).abs() > f32::EPSILON
            || (self.ambient_intensity - default_light_intensity()).abs() > f32::EPSILON
            || (self.display_error_px - default_display_error_px()).abs() > f64::EPSILON
            || (self.edge_width_px - default_edge_width_px()).abs() > f32::EPSILON
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SelectionMode {
    #[default]
    Object,
    Face,
    Edge,
}

/// What kind of 3D element was picked for provenance reverse-lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProvenancePickKind {
    Object,
    Face,
    Edge,
}

impl ProvenancePickKind {
    #[must_use]
    pub fn badge_label(self) -> &'static str {
        match self {
            Self::Object => "Object",
            Self::Face => "Face",
            Self::Edge => "Edge",
        }
    }
}

/// Result of a normal-navigation 3D reverse-lookup pick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvenancePick {
    pub kind: ProvenancePickKind,
    /// Specific feature/owner node for the picked face, edge, or body.
    pub primary_node: String,
    /// Ordered provenance path from earliest originating node to latest node.
    pub trail: Vec<String>,
}

/// Maximum pointer travel in logical pixels for a right-click release to be
/// treated as a stationary context-menu click rather than a camera pan/orbit drag.
pub(crate) const RIGHT_CLICK_MAX_DRAG_PX: f32 = 4.0;

/// Tracks a secondary-button press across frames so only genuinely stationary
/// right-clicks (`max_distance_px < RIGHT_CLICK_MAX_DRAG_PX`) open the
/// provenance context menu, never a camera pan/orbit drag.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SecondaryClickTracker {
    press_origin: Option<egui::Pos2>,
    max_distance_px: f32,
    blocked: bool,
}

impl SecondaryClickTracker {
    pub(crate) fn on_press(&mut self, pos: egui::Pos2, blocked: bool) {
        self.press_origin = Some(pos);
        self.max_distance_px = 0.0;
        self.blocked = blocked;
    }

    pub(crate) fn on_move(&mut self, pos: egui::Pos2) {
        if let Some(origin) = self.press_origin {
            self.max_distance_px = self.max_distance_px.max(pos.distance(origin));
        }
    }

    pub(crate) fn on_release(&mut self, release_pos: egui::Pos2) -> Option<egui::Pos2> {
        let origin = self.press_origin.take()?;
        let distance = self.max_distance_px.max(release_pos.distance(origin));
        let blocked = self.blocked;
        self.max_distance_px = 0.0;
        self.blocked = false;
        if !blocked && distance < RIGHT_CLICK_MAX_DRAG_PX { Some(release_pos) } else { None }
    }

    pub(crate) fn cancel(&mut self) {
        self.press_origin = None;
        self.max_distance_px = 0.0;
        self.blocked = false;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ProvenanceClickAction {
    LeftClick,
    RightClick(egui::Pos2),
}

/// Lightweight node metadata supplied by `app.rs` so the 3D viewport's
/// right-click provenance menu can render a split `[label | ›]` row and an
/// inline quick-controls flyout for each node in the trail.
#[derive(Clone, Debug)]
pub struct ProvenanceNodeInfo {
    pub label: String,
    pub node_type: String,
    pub suppressed: bool,
    pub values: serde_json::Value,
    /// `(out_port, target_node_id)` pairs for outgoing wires from this node.
    /// Used by `parameters` nodes in the provenance quick menu to show only
    /// the parameter keys that feed the picked part's provenance trail.
    pub outgoing_ports: Vec<(String, String)>,
}

struct ProvenanceGitEdge {
    from_row: usize,
    from_lane: usize,
    to_row: usize,
    to_lane: usize,
}

struct ProvenanceGitGraph {
    row_lane: Vec<usize>,
    edges: Vec<ProvenanceGitEdge>,
    lane_count: usize,
}

/// Build a compact git-log style lane layout for the displayed provenance trail
/// (`rows[0]` = latest/downstream at top -> `rows[n-1]` = earliest/upstream at bottom).
fn build_provenance_git_graph(
    rows: &[&String],
    nodes: &std::collections::HashMap<String, ProvenanceNodeInfo>,
) -> ProvenanceGitGraph {
    let n = rows.len();
    if n == 0 {
        return ProvenanceGitGraph { row_lane: Vec::new(), edges: Vec::new(), lane_count: 1 };
    }
    let row_of: std::collections::HashMap<&str, usize> =
        rows.iter().enumerate().map(|(i, id)| (id.as_str(), i)).collect();

    // For each row `i` (downstream), collect its direct upstream parents `p > i`
    // that appear later in the displayed provenance list.
    let mut parents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u_idx, u_id) in rows.iter().enumerate() {
        if let Some(info) = nodes.get(*u_id) {
            for (_, target) in &info.outgoing_ports {
                if let Some(&d_idx) = row_of.get(target.as_str())
                    && u_idx > d_idx
                    && !parents[d_idx].contains(&u_idx)
                {
                    parents[d_idx].push(u_idx);
                }
            }
        }
    }
    for ps in &mut parents {
        ps.sort_unstable();
    }

    // Classic git-log lane assignment: active lanes track which future row they lead to.
    let mut active: Vec<Option<usize>> = Vec::new();
    let mut row_lane = vec![0usize; n];
    let mut edges = Vec::new();
    let mut max_lane = 0usize;

    for i in 0..n {
        let lane = if let Some(pos) = active.iter().position(|slot| *slot == Some(i)) {
            // Clear any duplicate lanes converging into row `i`.
            for slot in &mut active {
                if *slot == Some(i) {
                    *slot = None;
                }
            }
            pos
        } else if let Some(free) = active.iter().position(Option::is_none) {
            free
        } else {
            active.push(None);
            active.len() - 1
        };
        row_lane[i] = lane;
        max_lane = max_lane.max(lane);

        if parents[i].is_empty() {
            // Fallback linear connection if no explicit graph edge was present in `nodes`.
            if nodes.is_empty() && i + 1 < n {
                active[lane] = Some(i + 1);
                edges.push(ProvenanceGitEdge {
                    from_row: i,
                    from_lane: lane,
                    to_row: i + 1,
                    to_lane: lane,
                });
            }
            continue;
        }

        // First upstream parent continues straight down `lane`; additional parents
        // fork cleanly into their own branch lanes.
        let mut parent_lanes = Vec::with_capacity(parents[i].len());
        for (k, &p) in parents[i].iter().enumerate() {
            let p_lane = if k == 0 {
                active[lane] = Some(p);
                lane
            } else if let Some(existing) = active.iter().position(|slot| *slot == Some(p)) {
                existing
            } else if let Some(free) = active.iter().position(Option::is_none) {
                active[free] = Some(p);
                free
            } else {
                active.push(Some(p));
                active.len() - 1
            };
            max_lane = max_lane.max(p_lane);
            parent_lanes.push((p, p_lane));
        }
        for (p, p_lane) in parent_lanes {
            edges.push(ProvenanceGitEdge {
                from_row: i,
                from_lane: lane,
                to_row: p,
                to_lane: p_lane,
            });
        }
    }

    ProvenanceGitGraph { row_lane, edges, lane_count: (max_lane + 1).clamp(1, 5) }
}

/// Return the subset of parameter keys on a `parameters` node that feed
/// (directly or via upstream Math/List nodes) into `trail`. Falls back to all
/// keys if no outgoing wire matches `trail`.
fn related_parameter_keys(info: &ProvenanceNodeInfo, trail: &[String]) -> Vec<String> {
    let all = nodecraft_engine::data_eval::parameters_output_ports(&info.values);
    if trail.is_empty() || info.outgoing_ports.is_empty() {
        return all;
    }
    let trail_set: std::collections::HashSet<&str> = trail.iter().map(String::as_str).collect();
    let related: Vec<String> = all
        .iter()
        .filter(|key| {
            info.outgoing_ports
                .iter()
                .any(|(out_port, target)| out_port == *key && trail_set.contains(target.as_str()))
        })
        .cloned()
        .collect();
    if related.is_empty() { all } else { related }
}

/// Live edit emitted from a provenance row's quick-controls flyout.
#[derive(Clone, Debug, PartialEq)]
pub enum ProvenanceQuickAction {
    SetValue { node_id: String, field: String, value: serde_json::Value },
    ToggleSuppressed { node_id: String },
}

/// Short settle window after the most recent camera orbit/pan/zoom delta so
/// 60 Hz trackpad events on 120 Hz displays do not flicker 3D hover selection
/// on intermediate frames.
const CAMERA_NAV_SETTLE: std::time::Duration = std::time::Duration::from_millis(120);

fn step_camera_nav_active(
    last_nav_at: &mut Option<std::time::Instant>,
    nav_now_active: bool,
    now: std::time::Instant,
) -> bool {
    if nav_now_active {
        *last_nav_at = Some(now);
        return true;
    }
    if let Some(last) = *last_nav_at {
        if now.saturating_duration_since(last) < CAMERA_NAV_SETTLE {
            return true;
        }
        *last_nav_at = None;
    }
    false
}

/// Expand a provenance menu row's hit-test rectangle vertically by half the
/// vertical `item_spacing` on both sides so adjacent rows meet edge-to-edge
/// with no dead gap between them, while keeping the visual row rectangle
/// untouched.
fn provenance_row_hit_rect(row_rect: egui::Rect, item_spacing_y: f32) -> egui::Rect {
    let half_gap = (item_spacing_y * 0.5).max(0.0);
    egui::Rect::from_min_max(
        egui::pos2(row_rect.min.x, row_rect.min.y - half_gap),
        egui::pos2(row_rect.max.x, row_rect.max.y + half_gap),
    )
}

#[derive(Clone, Debug, PartialEq)]
struct ProvenanceMenuState {
    pos: egui::Pos2,
    pick: ProvenancePick,
    hovered_node: Option<String>,
    /// `(node_id, row_top_y)` of the currently open quick-controls chevron flyout.
    open_submenu: Option<(String, f32)>,
    /// When set, the quick-controls flyout is fading out before closing.
    submenu_closing_since: Option<std::time::Instant>,
    just_opened: bool,
}

/// Parse the body index from a display face/edge id (`"body:2:edge:5"` -> `2`, `"edge:5"` -> `0`).
pub(crate) fn parse_body_index(id: &str) -> usize {
    id.strip_prefix("body:")
        .and_then(|rest| rest.split_once(':'))
        .and_then(|(body, _)| body.parse().ok())
        .unwrap_or(0)
}

/// Parse `(body_index, face_index)` from a display face id (`"body:1:face:3"` or `"face:3"`).
pub(crate) fn parse_face_body_and_index(id: &str) -> Option<(usize, usize)> {
    if let Some(rest) = id.strip_prefix("body:") {
        let (body, rest) = rest.split_once(':')?;
        let face = rest.strip_prefix("face:")?;
        Some((body.parse().ok()?, face.parse().ok()?))
    } else {
        let face = id.strip_prefix("face:")?;
        Some((0, face.parse().ok()?))
    }
}

/// Resolve a provenance pick for a face hit on `plans[body_idx]` at `face_idx`.
pub(crate) fn resolve_face_provenance(
    plans: &[nodecraft_display::PlanInstance],
    body_idx: usize,
    face_idx: usize,
) -> Option<ProvenancePick> {
    let instance = plans.get(body_idx)?;
    let mut trail: Vec<String> = instance.provenance.iter().cloned().collect();
    if let Some(origin) = instance.face_origins.get(face_idx).and_then(|o| o.as_ref()) {
        if !trail.iter().any(|n| n == origin) {
            trail.push(origin.clone());
        }
        return Some(ProvenancePick {
            kind: ProvenancePickKind::Face,
            primary_node: origin.clone(),
            trail,
        });
    }
    let primary_node = trail.last()?.clone();
    Some(ProvenancePick { kind: ProvenancePickKind::Object, primary_node, trail })
}

/// Resolve a provenance pick for an edge hit (`"edge:N"` or `"body:B:edge:N"`).
pub(crate) fn resolve_edge_provenance(
    plans: &[nodecraft_display::PlanInstance],
    edge_id: &str,
) -> Option<ProvenancePick> {
    let body_idx = parse_body_index(edge_id);
    let instance = plans.get(body_idx)?;
    let trail: Vec<String> = instance.provenance.iter().cloned().collect();
    let primary_node = trail.last()?.clone();
    Some(ProvenancePick { kind: ProvenancePickKind::Edge, primary_node, trail })
}

fn distance_to_segment(point: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let length_sq = ab.length_sq();
    if length_sq <= f32::EPSILON {
        return point.distance(a);
    }
    let t = ((point - a).dot(ab) / length_sq).clamp(0.0, 1.0);
    point.distance(a + ab * t)
}

fn raycast_face(
    mesh: &solidcraft_geom::Mesh,
    face_ids: &[String],
    origin: solidcore_record::Vec3,
    direction: solidcore_record::Vec3,
) -> Option<String> {
    use solidcore_record::Vec3;
    let mut best = f64::INFINITY;
    let mut best_face = None;
    for (index, triangle) in mesh.triangles.iter().enumerate() {
        let (Some(a), Some(b), Some(c)) = (
            mesh.positions.get(triangle[0] as usize),
            mesh.positions.get(triangle[1] as usize),
            mesh.positions.get(triangle[2] as usize),
        ) else {
            continue;
        };
        let (a, b, c) = (*a, *b, *c);
        let edge1: Vec3 = b - a;
        let edge2: Vec3 = c - a;
        let h = direction.cross(edge2);
        let det = edge1.dot(h);
        if det.abs() < 1.0e-12 {
            continue;
        }
        let inv = 1.0 / det;
        let s = origin - a;
        let u = inv * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(edge1);
        let v = inv * direction.dot(q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = inv * edge2.dot(q);
        if t > 1.0e-9 && t < best {
            let face = mesh.tri_face.get(index).copied().unwrap_or(u32::MAX) as usize;
            if let Some(id) = face_ids.get(face) {
                best = t;
                best_face = Some(id.clone());
            }
        }
    }
    best_face
}

#[derive(Clone, Debug)]
pub struct EdgePick {
    pub id: String,
    pub center: [f64; 3],
}

const ASYNC_DISPLAY_TRIANGLES: usize = 100_000;

#[cfg(feature = "gpu-viewport")]
type PreparedObject = crate::gpu_viewport::PreparedObject;
#[cfg(not(feature = "gpu-viewport"))]
type PreparedObject = ();

struct DisplayPrep {
    tx: std::sync::mpsc::Sender<(u64, u64, NodeMesh, ViewSettings)>,
    rx: std::sync::mpsc::Receiver<(u64, u64, DisplayMesh, Option<PreparedObject>)>,
}

impl Default for DisplayPrep {
    fn default() -> Self {
        let (tx, requests) = std::sync::mpsc::channel::<(u64, u64, NodeMesh, ViewSettings)>();
        let (results, rx) =
            std::sync::mpsc::channel::<(u64, u64, DisplayMesh, Option<PreparedObject>)>();
        std::thread::Builder::new()
            .name("nodecraft-display-prep".into())
            .spawn(move || {
                while let Ok((generation, snapshot, mesh, view)) = requests.recv() {
                    let mut display = adapter::display_mesh(&mesh);
                    if view.ignore_look_colors {
                        display.face_colors.clear();
                    }
                    #[cfg(feature = "gpu-viewport")]
                    let prepared = Some(crate::gpu_viewport::prepare_object(&display, &view));
                    #[cfg(not(feature = "gpu-viewport"))]
                    let prepared = None;
                    if results.send((generation, snapshot, display, prepared)).is_err() {
                        break;
                    }
                }
            })
            .ok();
        Self { tx, rx }
    }
}

fn ghost_plan_colour() -> [f32; 3] {
    let colour = crate::theme::get().ghost;
    [f32::from(colour[0]) / 255.0, f32::from(colour[1]) / 255.0, f32::from(colour[2]) / 255.0]
}

#[derive(Clone, Copy, Debug)]
pub struct ViewSnapshot {
    pub camera: Camera,
    pub lens_shift: [f32; 2],
    pub camera_fit: bool,
    pub quality_detail: Option<u8>,
    pub full: [f32; 2],
    pub visible: [f32; 2],
}

enum PendingFit {
    None,
    Iso,
    KeepOrientation,
}

#[derive(Clone, Copy, PartialEq)]
struct GpuPickInputs {
    physical: [f32; 2],
    pick_key: u64,
    ghost_matrix: Option<[[f32; 4]; 4]>,
    preview_transform: Option<[[f32; 4]; 4]>,
    lens_shift: [f32; 2],
    camera: Camera,
}

pub struct Viewport {
    pub camera: Camera,
    chrome_visible: bool,
    display: Option<DisplayMesh>,
    /// Index 0 is the full display mesh; >0 selects a coarser display LOD.
    lod_index: usize,
    /// Display plans from the current evaluation, kept for GPU tessellation.
    pub(crate) plans: Vec<nodecraft_display::PlanInstance>,
    /// The plan set is staged in the GPU layer: display updates ride with it
    /// and become visible in the same activation.
    plan_set_staged: bool,
    /// Exact snapshot the current/staged plan set came from. Edge/object
    /// payloads are tagged with it so a pair can only activate together.
    plans_snapshot: u64,
    /// Snapshot of the display geometry currently on the GPU.
    displayed_snapshot: u64,
    /// Target whose display mesh is currently shown. Staged targets switch only
    /// when the plan set activates.
    displayed_target: Option<String>,
    /// Planner defects from the current display tessellation.
    tessellation_diagnostics: Vec<String>,
    /// Whether the camera has been fitted to a display mesh. Before that, the
    /// target radius is unknown and the quality tier must stay at its initial
    /// coarse value.
    camera_fit: bool,
    /// Background display-mesh preparation (normal splitting, edges).
    display_prep: DisplayPrep,
    display_generation: u64,
    pending_display: bool,
    display_prep_started: Option<std::time::Instant>,
    fit_when_display_ready: PendingFit,
    /// Background LOD generation for the current source mesh.
    lod_rx: Option<std::sync::mpsc::Receiver<(u64, Vec<adapter::DisplayLod>)>>,
    lod_generation: u64,
    lod_attempted: bool,
    /// Original protocol mesh for the current display, used to rebuild when a
    /// display-only option such as Ignore Look colours changes.
    source_mesh: Option<NodeMesh>,
    view: ViewSettings,
    /// NDC projection offset used to place the pivot at the visible viewport
    /// centre while leaving `camera.target` at the model centre.
    lens_shift: [f32; 2],
    /// The navigation mode latched at the start of a trackpad gesture: `true`
    /// for orbit, `false` for pan. A Shift release or missed modifier event
    /// must not switch a gesture from orbiting to panning halfway through.
    trackpad_orbit: Option<bool>,
    texture: Option<egui::TextureHandle>,
    dirty: bool,
    last_size: [usize; 2],
    /// Right-hand chrome inset used when a floating panel covers the viewport.
    pub chrome_right_inset: f32,
    pub inspector_rect: Option<egui::Rect>,
    /// Smoothly animated offsets (relative to `viewport.right_top()`) for the
    /// triad and the three on-screen buttons so dodging the Inspector glides
    /// instead of snapping, while hit-testing and painting share one position.
    navigator_chrome_offsets: Option<[egui::Vec2; 4]>,
    navigator_chrome_last_tick: Option<std::time::Instant>,
    last_full: Option<egui::Rect>,
    last_visible: Option<egui::Rect>,
    pending_view_restore: Option<ViewSnapshot>,
    last_gpu_pick_inputs: Option<GpuPickInputs>,
    /// An edge click waiting for its own GPU pick result, with the pick scene
    /// generation it was requested against.
    pending_gpu_pick: Option<(u64, egui::Pos2, u64)>,
    /// A face pick used only to answer "did this edge click miss the body?".
    pending_face_empty: Option<(u64, egui::Pos2, u64)>,
    /// The latest hover request. A result from an older request must not move
    /// the hover back to a stale pointer.
    latest_hover_pick: Option<u64>,
    /// Whether a normal-navigation hover GPU pick is currently in flight
    /// `(request_id, pick_key)`, so we never pile up redundant GPU readbacks or
    /// drop results while moving.
    hover_pick_in_flight: Option<(u64, u64)>,
    selection_mode: SelectionMode,
    face_picks: Vec<String>,
    edge_picks: Vec<EdgePick>,
    /// Picking is disabled while the viewport still shows a different target than
    /// the selection session's input geometry.
    edge_picking_enabled: bool,
    /// Last quality tier selected, used for threshold hysteresis.
    quality_detail: Option<u8>,
    /// A click in a topology mode landed on empty space.
    selection_miss: bool,
    /// Rectangles owned by viewport chrome (compass, home, projection and display
    /// settings) that must swallow pointer input before sketch overlays see it.
    chrome_blockers: Vec<egui::Rect>,
    /// The Axes navigator's drag state across frames (including a pending
    /// cursor warp at the window edge).
    navigator_drag: crate::view_navigator::Drag,
    /// The pointer gesture currently in flight and whether viewport chrome
    /// owned it from its press. Every viewport consumer of the pointer reads
    /// this one decision instead of re-testing the hover position.
    chrome_pointer: Option<ChromePointer>,
    /// Timestamp of the most recent camera orbit/pan/zoom navigation input so
    /// 3D hover/selection stays disabled across inter-frame trackpad gaps until
    /// rotation settles.
    last_camera_nav_at: Option<std::time::Instant>,
    /// True while a 2D sketch node is actively being edited via `SketchGui`.
    /// Suppresses 3D viewport picking, hover, and provenance menus while keeping
    /// all camera navigation working.
    sketch_editing: bool,
    /// True while editing a sketch whose own evaluated wireframe/curves must
    /// be hidden so only `SketchGui`'s live overlay renders.
    hide_sketch_wires: bool,
    hovered_edge: Option<String>,
    hovered_face: Option<String>,
    /// Primary provenance node currently hovered in normal navigation.
    hovered_provenance_node: Option<String>,
    /// Pending left-click provenance pick to be consumed by `app.rs`.
    pending_provenance_pick: Option<ProvenancePick>,
    /// Set when a clean left-click in normal navigation misses all geometry.
    pending_provenance_miss: bool,
    /// In-flight GPU pick for a normal-navigation left-click or right-click.
    pending_provenance_click: Option<(u64, egui::Pos2, u64, ProvenanceClickAction)>,
    /// Tracks right-button press/drag distance so only stationary clicks open
    /// the provenance context menu.
    secondary_click: SecondaryClickTracker,
    /// Human-readable labels for node IDs displayed in the provenance menu.
    node_labels: std::collections::HashMap<String, String>,
    /// Per-node metadata and current values for provenance quick-controls flyouts.
    provenance_nodes: std::collections::HashMap<String, ProvenanceNodeInfo>,
    /// Active right-click provenance context menu, if open.
    provenance_menu: Option<ProvenanceMenuState>,
    /// Last rendered rect of the provenance menu for click-outside & blocking.
    provenance_menu_rect: Option<egui::Rect>,
    /// Last rendered rect of the provenance quick-controls flyout.
    provenance_submenu_rect: Option<egui::Rect>,
    /// Node ID clicked in the provenance menu, to be consumed by `app.rs`.
    pending_provenance_menu_action: Option<String>,
    /// Quick-control edits emitted from the provenance flyout, to be consumed by `app.rs`.
    pending_provenance_quick_actions: Vec<ProvenanceQuickAction>,
    selected_edges: std::collections::BTreeSet<String>,
    /// Faces committed on the active feature node. They are the same reference
    /// ids the node stores, so the highlight and the picked value cannot
    /// disagree after a re-evaluation.
    selected_faces: std::collections::BTreeSet<String>,
    /// Whole-body indices (0-based into `self.plans`) currently selected in the
    /// 3D viewport (e.g. from the BOM viewer). Rendered with depth-tested PBR
    /// accent tinting and full-body selected B-rep edge ribbons.
    selected_bodies: std::collections::BTreeSet<usize>,
    dock_rect: Option<egui::Rect>,
    transform_gizmo: Option<Gizmo>,
    gizmo_state: GizmoState,
    datum_handle: Option<viewer_gizmo::DatumHandle>,
    datum_handle_state: viewer_gizmo::DatumHandleState,
    gizmo_update: Option<viewer_gizmo::GizmoUpdate>,
    /// The comparison layer is a feature-input ghost rather than an exact
    /// material difference; draw it more faintly.
    comparison_ghost: bool,
    /// Display-only drag preview applied to the GPU instances and scene edges
    /// until the kernel result for the edited values arrives.
    preview_transform: Option<[[f32; 4]; 4]>,
    /// Alpha for the drag-preview instances. 1.0 is the normal opaque drag
    /// preview; lower values put the preview in the ghost layer.
    preview_alpha: f32,
    /// What the display currently being staged does to the preview when its
    /// plan set and edges activate. Overlays staged in the same display update
    /// use the same decision.
    display_retires_preview: bool,
    /// Construction axes and planes from the latest exact evaluation, rendered
    /// as 3D viewport guides.
    datums: Vec<nodecraft_exact::Datum>,
    /// 3D verification / motion-collision witness points (mm) rendered as red
    /// markers and connecting segments in the viewport.
    witness_points: Vec<[f64; 3]>,
    /// 3D trajectory trail (mm) for a tracked physics body (`simcheck` / `/physics/run`).
    trail_points: Vec<[f64; 3]>,
    /// Optional target marker (mm) for `simcheck` goal verification.
    trail_target: Option<([f64; 3], bool)>,
    /// 3D spectral ray bundle segments from an active `optical_sim`.
    optics_rays: Vec<nodecraft_optics::RaySegment>,
    /// 3D optical sensor / lumia projection screen frames.
    optics_screens: Vec<crate::optics_sim::OpticsScreenFrame>,
    /// World-space 3D curves/polylines for the currently selected curve/sketch
    /// nodes in the NodeEditor, overlaid in the 3D viewport.
    selected_curves: Vec<Vec<[f64; 3]>>,
    /// True when a plane/axis datum node is double-clicked (edit target),
    /// enabling the on-screen arrow-head widget at the centre normal/axis tip.
    datum_widget_active: bool,
    /// Current standalone edit-ghost transform, retained so display-setting
    /// changes can update the ghost renderer without re-evaluating.
    edit_ghost_transform: Option<[[f32; 4]; 4]>,
    /// Branch B-rep edges for the transparent edit ghost, painted as a 2D
    /// overlay after the ghost faces.
    edit_ghost_edges: Vec<adapter::DisplayEdge>,
    /// B-rep plans for the edit-input body, used for exact edge picking.
    edit_ghost_plans: Vec<nodecraft_display::PlanInstance>,
    /// Display plans for the feature-input ghost (comparison fallback).
    feature_ghost_plans: Vec<nodecraft_display::PlanInstance>,
    /// Theme ghost colour last uploaded to the GPU ghost renderer.
    edit_ghost_color: [u8; 4],
    edit_ghost_alpha: f32,
    #[cfg(feature = "gpu-viewport")]
    gpu: Option<GpuViewport>,
}

/// The 18-point Home icon under the compass, right-aligned with its box.
fn navigator_home_icon_rect(outer: egui::Rect) -> egui::Rect {
    egui::Rect::from_min_size(
        egui::pos2(outer.right() - 18.0, outer.bottom() + 10.0),
        egui::vec2(18.0, 18.0),
    )
}

/// The Home button's 30-point round hit area around its icon.
fn navigator_home_rect(outer: egui::Rect) -> egui::Rect {
    egui::Rect::from_center_size(navigator_home_icon_rect(outer).center(), egui::vec2(30.0, 30.0))
}

/// The projection toggle's 18-point icon, anchored on the Home button.
fn navigator_projection_icon_rect(outer: egui::Rect) -> egui::Rect {
    let home_icon = navigator_home_icon_rect(outer);
    egui::Rect::from_min_size(
        egui::pos2(
            home_icon.right() - home_icon.width(),
            navigator_home_rect(outer).bottom() + 10.0,
        ),
        home_icon.size(),
    )
}

/// The projection toggle's 30-point hit area.
fn navigator_projection_rect(outer: egui::Rect) -> egui::Rect {
    egui::Rect::from_center_size(
        navigator_projection_icon_rect(outer).center(),
        egui::vec2(30.0, 30.0),
    )
}

/// The display-settings cog's 18-point icon, anchored on the projection button.
fn navigator_view_icon_rect(outer: egui::Rect) -> egui::Rect {
    let projection_icon = navigator_projection_icon_rect(outer);
    let projection = navigator_projection_rect(outer);
    egui::Rect::from_min_size(
        egui::pos2(projection_icon.right() - projection_icon.width(), projection.bottom() + 10.0),
        projection_icon.size(),
    )
}

/// The display-settings cog's 30-point hit area.
fn navigator_view_rect(outer: egui::Rect) -> egui::Rect {
    egui::Rect::from_center_size(navigator_view_icon_rect(outer).center(), egui::vec2(30.0, 30.0))
}

/// Every floating control in the viewport's top-right chrome. Drawing and hit
/// testing both go through this one layout: the compass box, the Home button,
/// the projection toggle and the display-settings cog.
#[derive(Clone, Copy, Debug, PartialEq)]
struct NavigatorChrome {
    layout: crate::view_navigator::Layout,
    home: egui::Rect,
    projection: egui::Rect,
    display: egui::Rect,
}

impl NavigatorChrome {
    fn at(viewport: egui::Rect, right_inset: f32) -> Self {
        Self::at_avoiding(viewport, right_inset, None)
    }

    /// Lay out the top-right triad and on-screen controls (`Home`, `Projection`,
    /// `Display`), progressively dodging a tall Inspector panel:
    /// 1. Normal: triad in top-right, controls stacked vertically below it.
    /// 2. Inspector hits the vertical controls: move the controls into a
    ///    horizontal row at the top, left of the triad.
    /// 3. Inspector goes higher still and hits the triad: shift the triad (and
    ///    the top row of controls) to the left of the Inspector.
    fn at_avoiding(viewport: egui::Rect, right_inset: f32, inspector: Option<egui::Rect>) -> Self {
        const PAD: f32 = 12.0;
        let base_layout = crate::view_navigator::layout(viewport, right_inset);
        let base_home = navigator_home_rect(base_layout.outer);
        let base_projection = navigator_projection_rect(base_layout.outer);
        let base_display = navigator_view_rect(base_layout.outer);

        let Some(insp) = inspector else {
            return Self {
                layout: base_layout,
                home: base_home,
                projection: base_projection,
                display: base_display,
            };
        };

        let hits_triad = insp.right() > base_layout.outer.left() - PAD
            && insp.top() < base_layout.outer.bottom() + PAD;
        let hits_controls =
            insp.right() > base_display.left() - PAD && insp.top() < base_display.bottom() + PAD;

        if !hits_triad && !hits_controls {
            return Self {
                layout: base_layout,
                home: base_home,
                projection: base_projection,
                display: base_display,
            };
        }

        let layout = if hits_triad {
            let shifted_inset = (viewport.right() - insp.left() + PAD).max(right_inset);
            let shifted = crate::view_navigator::layout(viewport, shifted_inset);
            // Once the triad clears the Inspector to the left, there is open
            // vertical space below it again — put the buttons back in their
            // right-aligned vertical column under the triad.
            return Self {
                layout: shifted,
                home: navigator_home_rect(shifted.outer),
                projection: navigator_projection_rect(shifted.outer),
                display: navigator_view_rect(shifted.outer),
            };
        } else {
            base_layout
        };

        // Top horizontal row to the left of the triad: Home | Projection | Display.
        let btn = egui::vec2(30.0, 30.0);
        let step = 36.0;
        let row_y = layout.outer.top() + 18.0;
        let right_x = layout.outer.left() - 12.0 - 15.0;
        let display = egui::Rect::from_center_size(egui::pos2(right_x, row_y), btn);
        let projection = egui::Rect::from_center_size(egui::pos2(right_x - step, row_y), btn);
        let home = egui::Rect::from_center_size(egui::pos2(right_x - step * 2.0, row_y), btn);

        Self { layout, home, projection, display }
    }

    fn offsets_from(self, anchor: egui::Pos2) -> [egui::Vec2; 4] {
        [
            self.layout.centre - anchor,
            self.home.center() - anchor,
            self.projection.center() - anchor,
            self.display.center() - anchor,
        ]
    }

    fn with_offsets(self, anchor: egui::Pos2, offsets: [egui::Vec2; 4]) -> Self {
        let triad_centre = anchor + offsets[0];
        let triad_delta = triad_centre - self.layout.centre;
        let mut layout = self.layout;
        layout.centre = triad_centre;
        layout.outer = layout.outer.translate(triad_delta);
        Self {
            layout,
            home: egui::Rect::from_center_size(anchor + offsets[1], self.home.size()),
            projection: egui::Rect::from_center_size(anchor + offsets[2], self.projection.size()),
            display: egui::Rect::from_center_size(anchor + offsets[3], self.display.size()),
        }
    }

    fn rects(self) -> [egui::Rect; 4] {
        [self.layout.outer, self.home, self.projection, self.display]
    }

    fn contains(self, pointer: egui::Pos2) -> bool {
        self.rects().iter().any(|rect| rect.contains(pointer))
    }
}

/// Which button began the current pointer gesture, where it began, and whether
/// the viewport's chrome owns it. The ownership decision is made once, from
/// the press position, and held for the rest of the press, drag and release
/// frame. Drawing, picking, selection and camera navigation all read it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ChromePointer {
    button: egui::PointerButton,
    origin: egui::Pos2,
    owned: bool,
}

/// The projection toggle shows the projection in use: perspective lattice when
/// perspective is active, square lattice when orthographic.
fn projection_icon(perspective: bool) -> (&'static [u8], &'static str) {
    if perspective {
        (
            include_bytes!("../../../../vendor/iconify-design/viewport/perspective.svg"),
            "bytes://nodecraft-perspective.svg",
        )
    } else {
        (
            include_bytes!("../../../../vendor/iconify-design/viewport/orthographic.svg"),
            "bytes://nodecraft-orthographic.svg",
        )
    }
}

/// A labelled diagnostic row for the Debug window. The viewport reads live
/// values into these; the window owns presentation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DebugRow {
    pub label: &'static str,
    pub value: String,
}

impl DebugRow {
    fn new(label: &'static str, value: String) -> Self {
        Self { label, value }
    }
}

fn debug_vec3(value: solidcore_record::Vec3) -> String {
    format!("{:.3} {:.3} {:.3}", value.x, value.y, value.z)
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            chrome_visible: true,
            display: None,
            plans: Vec::new(),
            plan_set_staged: false,
            plans_snapshot: 0,
            displayed_snapshot: 0,
            displayed_target: None,
            tessellation_diagnostics: Vec::new(),
            camera_fit: false,
            display_prep: DisplayPrep::default(),
            display_generation: 0,
            pending_display: false,
            display_prep_started: None,
            fit_when_display_ready: PendingFit::None,
            lod_index: 0,
            lod_rx: None,
            lod_generation: 0,
            lod_attempted: false,
            source_mesh: None,
            view: ViewSettings::default(),
            lens_shift: [0.0, 0.0],
            trackpad_orbit: None,
            texture: None,
            dirty: true,
            last_size: [0, 0],
            chrome_right_inset: 0.0,
            inspector_rect: None,
            navigator_chrome_offsets: None,
            navigator_chrome_last_tick: None,
            last_full: None,
            last_visible: None,
            pending_view_restore: None,
            last_gpu_pick_inputs: None,
            pending_gpu_pick: None,
            pending_face_empty: None,
            latest_hover_pick: None,
            hover_pick_in_flight: None,
            selection_mode: SelectionMode::Object,
            face_picks: Vec::new(),
            edge_picks: Vec::new(),
            edge_picking_enabled: false,
            quality_detail: None,
            selection_miss: false,
            chrome_blockers: Vec::new(),
            navigator_drag: crate::view_navigator::Drag::default(),
            chrome_pointer: None,
            last_camera_nav_at: None,
            sketch_editing: false,
            hide_sketch_wires: false,
            hovered_edge: None,
            hovered_face: None,
            hovered_provenance_node: None,
            pending_provenance_pick: None,
            pending_provenance_miss: false,
            pending_provenance_click: None,
            secondary_click: SecondaryClickTracker::default(),
            node_labels: std::collections::HashMap::new(),
            provenance_nodes: std::collections::HashMap::new(),
            provenance_menu: None,
            provenance_menu_rect: None,
            provenance_submenu_rect: None,
            pending_provenance_menu_action: None,
            pending_provenance_quick_actions: Vec::new(),
            selected_edges: std::collections::BTreeSet::new(),
            selected_faces: std::collections::BTreeSet::new(),
            selected_bodies: std::collections::BTreeSet::new(),
            dock_rect: None,
            transform_gizmo: None,
            gizmo_state: GizmoState::default(),
            datum_handle: None,
            datum_handle_state: viewer_gizmo::DatumHandleState::default(),
            gizmo_update: None,
            comparison_ghost: false,
            preview_transform: None,
            preview_alpha: 1.0,
            display_retires_preview: true,
            datums: Vec::new(),
            witness_points: Vec::new(),
            trail_points: Vec::new(),
            trail_target: None,
            optics_rays: Vec::new(),
            optics_screens: Vec::new(),
            selected_curves: Vec::new(),
            datum_widget_active: false,
            edit_ghost_transform: None,
            edit_ghost_edges: Vec::new(),
            edit_ghost_plans: Vec::new(),
            feature_ghost_plans: Vec::new(),
            edit_ghost_color: [0; 4],
            edit_ghost_alpha: 0.45,
            #[cfg(feature = "gpu-viewport")]
            gpu: None,
        }
    }
}

impl Viewport {
    #[cfg(feature = "gpu-viewport")]
    pub fn install_gpu(&mut self, render_state: &egui_wgpu::RenderState) {
        self.gpu = GpuViewport::install(render_state);
    }

    #[cfg(not(feature = "gpu-viewport"))]
    pub fn install_gpu(&mut self, _render_state: &egui_wgpu::RenderState) {}

    pub fn gpu_active(&self) -> bool {
        #[cfg(feature = "gpu-viewport")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            false
        }
    }

    /// Tell the GPU callback whether pass scopes should be recorded. Off is a
    /// plain bool it checks before touching the profiler slot.
    pub fn set_gpu_profiler_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_gpu_profiler_enabled(enabled);
        }
        #[cfg(not(feature = "gpu-viewport"))]
        let _ = enabled;
    }

    /// Cumulative uploaded object bytes from the existing GPU debug snapshot.
    /// The profiler differences consecutive samples; off never calls this.
    pub fn gpu_object_bytes(&self) -> Option<u64> {
        #[cfg(feature = "gpu-viewport")]
        {
            self.gpu.as_ref()?.debug_info().map(|info| info.object_bytes)
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            None
        }
    }

    pub fn set_theme(&mut self, theme: &crate::theme::Theme) {
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_background(theme.viewport_background);
        }
        self.dirty = true;
    }

    pub fn chrome_visible(&self) -> bool {
        self.chrome_visible
    }

    pub fn set_chrome_visible(&mut self, visible: bool) {
        self.chrome_visible = visible;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_chrome_visible(visible);
        }
        self.dirty = true;
    }

    pub fn camera_snapshot(&self) -> Camera {
        self.camera.clone()
    }

    pub fn restore_camera(&mut self, camera: Camera) {
        self.camera = camera;
        self.dirty = true;
    }

    /// Provisional display detail for the current camera: `None` means the full
    /// plan, `Some(detail)` asks the tessellation worker for a bounded preview
    /// plan. Small bodies clamp back to full quality in the worker.
    ///
    /// The GPU path now gets a per-body screen-space level from
    /// [`Self::lod_view`], so this CPU-mesh tier is retained only for the CPU
    /// LOD path and its tests. Follow-up: remove it with that path.
    #[allow(dead_code)]
    #[must_use]
    pub fn quality_detail(&mut self) -> Option<u8> {
        let Some(display) = self.display.as_ref() else {
            return Some(1);
        };
        if !self.camera_fit {
            return Some(1);
        }
        let ratio = self.camera.distance / display.radius.max(1.0e-9);
        let raw = if ratio < 0.75 {
            8
        } else if ratio < 1.25 {
            6
        } else if ratio < 2.5 {
            4
        } else if ratio < 4.0 {
            2
        } else {
            1
        };
        let Some(current) = self.quality_detail else {
            self.quality_detail = Some(raw);
            return Some(raw);
        };
        if raw == current {
            return Some(current);
        }
        // Hysteresis: require the camera to cross the tier boundary by 10%
        // before switching, so a threshold cannot oscillate every frame.
        const TIERS: [u8; 5] = [8, 6, 4, 2, 1];
        const BOUNDS: [f64; 4] = [0.75, 1.25, 2.5, 4.0];
        let Some(current_index) = TIERS.iter().position(|tier| *tier == current) else {
            self.quality_detail = Some(raw);
            return Some(raw);
        };
        let Some(raw_index) = TIERS.iter().position(|tier| *tier == raw) else {
            return Some(current);
        };
        let accepted = if raw_index < current_index {
            BOUNDS
                .get(current_index.saturating_sub(1))
                .is_some_and(|boundary| ratio < boundary * 0.9)
        } else {
            BOUNDS.get(current_index).is_some_and(|boundary| ratio > boundary * 1.1)
        };
        if accepted {
            self.quality_detail = Some(raw);
            Some(raw)
        } else {
            Some(current)
        }
    }

    pub fn set_tessellation_diagnostics(&mut self, diagnostics: Vec<String>) {
        if self.plan_set_staged {
            #[cfg(feature = "gpu-viewport")]
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.stage_diagnostics(diagnostics);
                return;
            }
        }
        self.tessellation_diagnostics = diagnostics;
    }

    pub fn plan_ready(&self) -> bool {
        #[cfg(feature = "gpu-viewport")]
        {
            self.gpu.as_ref().is_some_and(|gpu| gpu.plan_ready())
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            true
        }
    }

    pub fn plan_pending(&self) -> bool {
        #[cfg(feature = "gpu-viewport")]
        {
            self.plan_ready() && self.plan_debug_struct().is_some_and(|debug| debug.pending)
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            false
        }
    }

    pub fn view_plans_hash(&self) -> u64 {
        #[cfg(feature = "gpu-viewport")]
        {
            crate::plan_math::plan_identity_hash(&self.plans)
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            0
        }
    }

    #[cfg(feature = "gpu-viewport")]
    fn plan_debug_struct(&self) -> Option<crate::gpu_plan::PlanDebug> {
        self.gpu.as_ref().and_then(|gpu| gpu.plan_debug())
    }

    pub fn plan_debug(&self) -> Option<serde_json::Value> {
        #[cfg(feature = "gpu-viewport")]
        {
            self.plan_debug_struct().and_then(|debug| serde_json::to_value(debug).ok())
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            None
        }
    }

    pub fn plans(&self) -> &[nodecraft_display::PlanInstance] {
        &self.plans
    }

    pub fn set_animation_overrides(
        &mut self,
        overrides: std::collections::HashMap<u64, [[f32; 4]; 4]>,
    ) {
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_animation_overrides(overrides);
        }
        #[cfg(not(feature = "gpu-viewport"))]
        let _ = overrides;
        self.dirty = true;
    }

    pub fn set_witness_points(&mut self, points: Vec<[f64; 3]>) {
        self.witness_points = points;
    }

    pub fn set_trail(&mut self, points: Vec<[f64; 3]>, target: Option<([f64; 3], bool)>) {
        self.trail_points = points;
        self.trail_target = target;
    }

    pub fn set_optics_overlay(
        &mut self,
        rays: Vec<nodecraft_optics::RaySegment>,
        screens: Vec<crate::optics_sim::OpticsScreenFrame>,
    ) {
        self.optics_rays = rays;
        self.optics_screens = screens;
    }

    pub fn set_plans(&mut self, plans: Vec<nodecraft_display::PlanInstance>) {
        self.plans = plans;
        self.plan_set_staged = self.refresh_plan_state();
    }

    /// Hand one display frame to the viewport. The plan set and the display it
    /// belongs to are one unit: when the plans need staging, the edge mesh,
    /// picking display, diagnostics and target are staged with them and become
    /// visible in the same GPU activation. `retire_preview` is part of that
    /// pair: an authoritative display at the edited placement retires the drag
    /// preview only when it activates, while a live drag keeps it. Returns
    /// whether the display is staged.
    pub fn set_display(
        &mut self,
        plans: Vec<nodecraft_display::PlanInstance>,
        mesh: Option<&NodeMesh>,
        diagnostics: Vec<String>,
        target: &str,
        snapshot: u64,
        retire_preview: bool,
    ) -> bool {
        self.sync_activated_display();
        self.display_retires_preview = retire_preview;
        self.plans = plans;
        self.plans_snapshot = snapshot;
        let staged = self.refresh_plan_state();
        if staged {
            #[cfg(feature = "gpu-viewport")]
            {
                let display = mesh.map(|mesh| self.display_mesh_for_view(mesh));
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.stage_display(
                        display,
                        mesh.cloned(),
                        Some(diagnostics),
                        Some(target.to_owned()),
                        snapshot,
                        retire_preview,
                    );
                }
                self.plan_set_staged = true;
                // Any older async display prep belongs to a superseded
                // snapshot; its result will be rejected by the snapshot check.
                self.pending_display = false;
                self.dirty = true;
                return true;
            }
        }
        self.plan_set_staged = false;
        self.displayed_snapshot = snapshot;
        self.displayed_target = Some(target.to_owned());
        self.tessellation_diagnostics = diagnostics;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.commit_immediate_snapshot(snapshot);
        }
        // Plan triangles and this display are one commit. Never let an async
        // display-prep worker leave the new plan chunks visible with the old
        // edge mesh: plan-path displays commit synchronously. The >=100k-face
        // async path remains for CPU fallback displays with no plan set.
        self.update_mesh_with(mesh, self.plans.is_empty(), retire_preview);
        false
    }

    pub fn displayed_target(&self) -> Option<&str> {
        self.displayed_target.as_deref()
    }

    pub fn displayed_snapshot(&self) -> u64 {
        self.displayed_snapshot
    }

    /// Toggle sketch-edit mode on the viewport. While `editing` is true, 3D
    /// picking, hover highlighting, and provenance menus are suppressed while
    /// camera navigation remains active. When `hide_scene_wires` is also true,
    /// evaluated sketch curves/wireframes are suppressed so only `SketchGui`'s
    /// live overlay renders.
    pub fn set_sketch_editing(&mut self, editing: bool, hide_scene_wires: bool) {
        let next_hide = editing && hide_scene_wires;
        if self.hide_sketch_wires != next_hide {
            self.hide_sketch_wires = next_hide;
            self.dirty = true;
        }
        let entered = editing && !self.sketch_editing;
        self.sketch_editing = editing;
        if editing {
            self.hovered_edge = None;
            self.hovered_face = None;
            self.hovered_provenance_node = None;
            self.latest_hover_pick = None;
            self.hover_pick_in_flight = None;
            self.pending_provenance_click = None;
            self.pending_provenance_pick = None;
            self.pending_provenance_miss = false;
            self.provenance_menu = None;
            self.provenance_menu_rect = None;
            self.provenance_submenu_rect = None;
            if entered {
                self.secondary_click.cancel();
            }
        }
    }

    /// Diagnostic entry point: copy a display the GPU already activated into
    /// the CPU mirror before reporting state.
    pub fn refresh_display_mirror(&mut self) {
        self.sync_activated_display();
    }

    /// Copy the display payload the GPU layer activated during a paint callback
    /// into this CPU mirror. The GPU display, edges and picking already switched
    /// together; this only keeps the viewport's CPU-side copy in step.
    fn sync_activated_display(&mut self) {
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut()
            && let Some(active) = gpu.take_activated_display()
        {
            self.display = active.display.map(|display| (*display).clone());
            self.source_mesh = active.source_mesh;
            if let Some(diagnostics) = active.diagnostics {
                self.tessellation_diagnostics = diagnostics;
            }
            if let Some(target) = active.target {
                self.displayed_target = Some(target);
            }
            // A retirement is the one activation change the CPU mirror cannot
            // know on its own. A kept preview is already the app's current
            // value (or newer), so never roll a live drag back to the copy the
            // pair captured when it was staged.
            if active.preview.is_none() {
                self.preview_transform = None;
                self.preview_alpha = 1.0;
            }
            self.displayed_snapshot = active.snapshot;
            self.plan_set_staged = false;
            self.dirty = true;
        }
    }

    /// Re-evaluate the plan draw state after the display mesh (and therefore
    /// its face colours) becomes available. Returns whether the GPU layer
    /// staged the set for a later activation.
    fn refresh_plan_state(&mut self) -> bool {
        // The plan shader looks colours up in the shared table; only the
        // ignore-look override replaces every face at once. Face-colours is a
        // table fill, so it must not disable the plan path: that fallback used
        // the CPU display mesh, which plan-only evaluation has not built since
        // 7fe0c772a.
        let (enabled, colour) = plan_draw_state(
            self.plans.is_empty(),
            self.view.face_colours,
            self.view.ignore_look_colors,
        );
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            return gpu.set_plans(self.plans.clone(), enabled, colour, self.plans_snapshot)
                == crate::gpu_plan::PlanSetState::Staged;
        }
        #[cfg(not(feature = "gpu-viewport"))]
        let _ = (enabled, colour);
        false
    }

    /// Drop every display resource owned by the current document: plans, GPU
    /// plan chunks, meshes and ghosts. Session/tab changes must go through this
    /// so a closed project cannot keep resident plan meshes.
    pub fn clear_document_display(&mut self) {
        self.set_plans(Vec::new());
        self.set_mesh(None);
        self.clear_edit_ghost();
        self.plan_set_staged = false;
        self.plans_snapshot = 0;
        self.displayed_snapshot = 0;
        self.displayed_target = None;
        self.tessellation_diagnostics.clear();
        self.hovered_provenance_node = None;
        self.pending_provenance_pick = None;
        self.pending_provenance_click = None;
        self.provenance_menu = None;
        self.provenance_menu_rect = None;
        self.provenance_submenu_rect = None;
        self.pending_provenance_menu_action = None;
        self.pending_provenance_quick_actions.clear();
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.clear_plan_document();
            gpu.clear_ghost();
        }
    }

    pub fn set_mesh(&mut self, mesh: Option<&NodeMesh>) {
        self.update_mesh(mesh, true);
        self.fit();
    }

    /// Update the mesh without recentering the camera. Used while a transform
    /// gizmo is being dragged so the viewport follows the edit instead of
    /// snapping back to a fitted view on every evaluation result.
    pub fn set_mesh_preserving_camera(&mut self, mesh: Option<&NodeMesh>) {
        // A caller that wants the preview retired does so explicitly through
        // the display unit; this path keeps a live drag preview in step.
        self.update_mesh(mesh, false);
    }

    /// Display `ghost` as a faint feature-input layer under `base`. This is not
    /// an exact material difference; it is the selected feature's upstream body.
    pub fn set_feature_ghost_mesh(&mut self, base: &NodeMesh, ghost: &NodeMesh) {
        self.sync_activated_display();
        self.comparison_ghost = true;
        if self.selection_mode != SelectionMode::Object {
            self.selected_edges.clear();
            self.hovered_edge = None;
        }
        let empty = NodeMesh::default();
        self.reset_lods();
        let display = crate::adapter::display_mesh_with_difference(base, &empty, ghost);
        #[cfg(feature = "gpu-viewport")]
        if self.plan_set_staged {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.stage_display(
                    Some(display),
                    None,
                    None,
                    None,
                    self.plans_snapshot,
                    self.display_retires_preview,
                );
                gpu.set_ghost_matrix(None);
                gpu.set_ghost_plans(
                    self.feature_ghost_plans.clone(),
                    self.view.ghost_opacity,
                    Some(ghost_plan_colour()),
                    !self.feature_ghost_plans.is_empty(),
                );
            }
            self.dirty = true;
            return;
        }
        self.display = Some(display);
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(self.view, self.display.as_ref());
            gpu.set_mesh(self.display.as_ref(), self.display_retires_preview);
            gpu.set_ghost_matrix(None);
            gpu.set_ghost_plans(
                self.feature_ghost_plans.clone(),
                self.view.ghost_opacity,
                Some(ghost_plan_colour()),
                !self.feature_ghost_plans.is_empty(),
            );
        }
        self.dirty = true;
    }

    pub fn set_selection_comparison_mesh(
        &mut self,
        base: &NodeMesh,
        selection_source: &NodeMesh,
        added: &NodeMesh,
        removed: &NodeMesh,
    ) {
        self.sync_activated_display();
        self.comparison_ghost = false;
        self.selected_edges.clear();
        self.hovered_edge = None;
        let mut display = crate::adapter::display_mesh_with_difference(base, added, removed);
        // The selection display is originalIn -> difference overlay -> originalIn.edges.
        // Replace the result body's edge set so no generated edge can be drawn or picked.
        display.edges = crate::adapter::display_mesh(selection_source).edges;
        display.selection_edges = None;
        self.reset_lods();
        #[cfg(feature = "gpu-viewport")]
        if self.plan_set_staged {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.stage_display(
                    Some(display),
                    None,
                    None,
                    None,
                    self.plans_snapshot,
                    self.display_retires_preview,
                );
            }
            self.dirty = true;
            return;
        }
        self.display = Some(display);
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(self.view, self.display.as_ref());
            gpu.set_mesh(self.display.as_ref(), self.display_retires_preview);
        }
        self.dirty = true;
    }

    fn update_mesh(&mut self, mesh: Option<&NodeMesh>, retire_preview: bool) {
        self.update_mesh_with(mesh, true, retire_preview);
    }

    fn update_mesh_with(
        &mut self,
        mesh: Option<&NodeMesh>,
        allow_async: bool,
        retire_preview: bool,
    ) {
        self.sync_activated_display();
        if self.plan_set_staged {
            #[cfg(feature = "gpu-viewport")]
            {
                let display = mesh.map(|mesh| self.display_mesh_for_view(mesh));
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.stage_display(
                        display,
                        mesh.cloned(),
                        None,
                        None,
                        self.plans_snapshot,
                        retire_preview,
                    );
                }
                self.dirty = true;
                return;
            }
        }
        self.comparison_ghost = false;
        // Edge ids belong to the previous display target. Keeping the highlight
        // across a new evaluation makes unrelated edges look selected on the next
        // node/document, but a camera-preserving preview refresh in Object mode
        // keeps the active provenance edge highlight intact.
        if retire_preview || self.selection_mode != SelectionMode::Object {
            self.selected_edges.clear();
            self.hovered_edge = None;
        }
        // A new display mesh is authoritative: it already sits at the edited
        // placement, so the drag preview has done its job. Keep an edit ghost
        // while its transform is still live; the main evaluation must not blank
        // the ghost's faces between preview frames.
        let keep_edit_ghost = self.edit_ghost_transform.is_some();
        if retire_preview {
            self.preview_transform = None;
            self.preview_alpha = 1.0;
        }
        if !keep_edit_ghost {
            self.edit_ghost_transform = None;
            self.edit_ghost_edges.clear();
            self.edit_ghost_plans.clear();
            #[cfg(feature = "gpu-viewport")]
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.clear_ghost_edges();
            }
            self.feature_ghost_plans.clear();
            self.edit_ghost_color = [0; 4];
        }
        self.source_mesh = mesh.cloned();
        self.reset_lods();
        if let Some(mesh) = mesh {
            if allow_async && mesh.faces.len() >= ASYNC_DISPLAY_TRIANGLES {
                // Conversion and normal splitting run on the display-prep
                // worker; the old display stays visible until the new one is
                // ready.
                self.pending_display = true;
                self.display_prep_started = Some(std::time::Instant::now());
                if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                    eprintln!("[viewport] async display prep faces={}", mesh.faces.len());
                }
                let generation = self.display_generation;
                let _ = self.display_prep.tx.send((
                    generation,
                    self.plans_snapshot,
                    mesh.clone(),
                    self.view,
                ));
                self.dirty = true;
                #[cfg(feature = "gpu-viewport")]
                if let Some(gpu) = self.gpu.as_mut() {
                    if !keep_edit_ghost {
                        gpu.clear_ghost();
                    }
                }
                return;
            }
            self.display = Some(self.display_mesh_for_view(mesh));
        } else {
            self.display = None;
        }
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(self.view, self.display.as_ref());
            gpu.set_mesh(self.display.as_ref(), retire_preview);
            if !keep_edit_ghost {
                gpu.clear_ghost();
            }
        }
    }

    fn poll_display_prep(&mut self) {
        let Some((generation, snapshot, display, prepared)) = self.display_prep.rx.try_recv().ok()
        else {
            return;
        };
        if generation != self.display_generation || !self.pending_display {
            return;
        }
        // An async prep belongs to one object state. If a newer snapshot has
        // since replaced the plans, this display must not attach to it.
        if snapshot != self.plans_snapshot {
            self.pending_display = false;
            return;
        }
        self.pending_display = false;
        if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
            eprintln!(
                "[viewport] display prep done {}ms",
                self.display_prep_started.take().map_or(0, |started| started.elapsed().as_millis())
            );
        }
        self.sync_activated_display();
        let staged = self.refresh_plan_state();
        #[cfg(feature = "gpu-viewport")]
        if staged {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.stage_display(
                    Some(display),
                    self.source_mesh.clone(),
                    None,
                    None,
                    self.plans_snapshot,
                    true,
                );
            }
            self.plan_set_staged = true;
            self.dirty = true;
            return;
        }
        self.plan_set_staged = false;
        self.display = Some(display);
        self.preview_transform = None;
        self.preview_alpha = 1.0;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(self.view, self.display.as_ref());
            gpu.set_prepared_mesh(self.display.as_ref(), prepared, true);
        }
        match std::mem::replace(&mut self.fit_when_display_ready, PendingFit::None) {
            PendingFit::None => {}
            PendingFit::Iso => self.fit(),
            PendingFit::KeepOrientation => self.fit_preserving_orientation(),
        }
        self.dirty = true;
    }

    fn display_mesh_for_view(&self, mesh: &NodeMesh) -> DisplayMesh {
        let mut display = adapter::display_mesh(mesh);
        if self.view.ignore_look_colors {
            display.face_colors.clear();
        }
        // The merged display mesh's `body:N` index is the plan-list index. Give
        // the CPU colour path the same stable identity the plan table uses.
        if !self.plans.is_empty() {
            display.body_ids = self.plans.iter().map(|plan| plan.body).collect();
        }
        display
    }

    fn reset_lods(&mut self) {
        self.lod_index = 0;
        self.lod_rx = None;
        self.lod_generation = self.lod_generation.wrapping_add(1);
        self.lod_attempted = false;
        self.display_generation = self.display_generation.wrapping_add(1);
        self.pending_display = false;
        self.fit_when_display_ready = PendingFit::None;
    }

    fn poll_lods(&mut self) {
        let Some(receiver) = self.lod_rx.as_ref() else {
            return;
        };
        let result = receiver.try_recv();
        let Ok((generation, lods)) = result else {
            return;
        };
        self.lod_rx = None;
        self.lod_attempted = true;
        if generation != self.lod_generation {
            return;
        }
        if let Some(display) = self.display.as_mut() {
            display.lods = lods;
            self.dirty = true;
        }
    }

    fn request_lods(&mut self) {
        if self.lod_rx.is_some() || self.lod_attempted {
            return;
        }
        let Some(source) = self.source_mesh.clone() else {
            return;
        };
        self.lod_attempted = true;
        let generation = self.lod_generation;
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("nodecraft-display-lod".into())
            .spawn(move || {
                let lods = adapter::generate_lods(&source);
                let _ = sender.send((generation, lods));
            })
            .ok();
        self.lod_rx = Some(receiver);
    }

    fn update_display_lod(&mut self) {
        self.poll_lods();
        let lod = {
            let Some(display) = self.display.as_ref() else {
                self.lod_index = 0;
                return;
            };
            if display.lods.is_empty()
                || !display.face_colors.is_empty()
                || self.view.face_colours
                || self.view.triangles
                || self.view.normals
                || self.view.effective_surface_analysis() != SurfaceAnalysisMode::None
            {
                0
            } else {
                let ratio = self.camera.distance / display.radius.max(1.0e-9);
                // Fit uses distance = 3 * radius, so keep the full mesh at fit
                // and simplify only when zooming out beyond it.
                match ratio {
                    ratio if ratio < 3.2 => 0,
                    ratio if ratio < 4.5 => 1,
                    ratio if ratio < 7.0 => 2,
                    _ => 3,
                }
                .min(display.lods.len())
            }
        };
        // Generate levels lazily on the first zoom-out. The full mesh is shown
        // until they arrive.
        if lod > 0 && self.display.as_ref().is_some_and(|display| display.lods.is_empty()) {
            self.request_lods();
        }
        if lod == self.lod_index {
            return;
        }
        let Some(display) = self.display.as_ref() else { return };
        self.lod_index = lod;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_lod_mesh(display.render_mesh(lod));
        }
        self.dirty = true;
    }

    pub fn set_view(&mut self, view: ViewSettings) {
        if self.view == view {
            return;
        }
        let ghost_changed = self.view.ghost_opacity != view.ghost_opacity;
        let look_bypass_changed = self.view.ignore_look_colors != view.ignore_look_colors;
        self.view = view;
        if look_bypass_changed && let Some(source) = self.source_mesh.clone() {
            self.reset_lods();
            self.display = Some(self.display_mesh_for_view(&source));
            #[cfg(feature = "gpu-viewport")]
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.set_view(self.view, self.display.as_ref());
                gpu.set_mesh(self.display.as_ref(), true);
            }
        }
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(view, self.display.as_ref());
            if ghost_changed {
                self.edit_ghost_alpha = view.ghost_opacity;
                // The GPU plan ghost carries its alpha on the instances, not in
                // a uniform; rebuild its chunks when the slider moves.
                if self.edit_ghost_transform.is_some() && !self.edit_ghost_plans.is_empty() {
                    gpu.set_ghost_plans(
                        self.edit_ghost_plans.clone(),
                        view.ghost_opacity,
                        Some(ghost_plan_colour()),
                        true,
                    );
                } else if !self.feature_ghost_plans.is_empty() {
                    gpu.set_ghost_plans(
                        self.feature_ghost_plans.clone(),
                        view.ghost_opacity,
                        Some(ghost_plan_colour()),
                        true,
                    );
                }
            }
            if ghost_changed && self.preview_transform.is_some() {
                // A live ghost-transparency slider must update the current
                // preview instances, not wait for the next evaluation.
                gpu.set_preview_transform(self.preview_transform, view.ghost_opacity);
            }
        }
        if ghost_changed {
            self.preview_alpha = view.ghost_opacity;
        }
        // Face-colour and translucency modes switch the plan renderer off/on.
        self.plan_set_staged = self.refresh_plan_state();
        self.dirty = true;
    }

    pub fn view(&self) -> ViewSettings {
        self.view
    }

    /// Camera and viewport inputs for per-body screen-space LOD.
    ///
    /// `None` until the camera has been fitted and a display with a known full
    /// viewport rect is installed. The full rect (not the visible sub-rect) is
    /// the camera's aspect.
    #[must_use]
    pub fn lod_view(&self, pixels_per_point: f32) -> Option<nodecraft_display::LodView> {
        if !self.camera_fit || self.display.is_none() {
            return None;
        }
        let full = self.last_full?;
        Some(nodecraft_display::LodView {
            eye: self.camera.eye().into(),
            fov_y: self.camera.fov,
            ortho_height: self.camera.half_height() * 2.0,
            viewport: [full.width() as f64, full.height() as f64],
            pixels_per_point: pixels_per_point as f64,
            error_px: self.view.display_error_px,
        })
    }

    pub fn selection_mode(&self) -> SelectionMode {
        self.selection_mode
    }

    pub fn take_face_picks(&mut self) -> Vec<String> {
        std::mem::take(&mut self.face_picks)
    }

    pub fn take_edge_picks(&mut self) -> Vec<EdgePick> {
        std::mem::take(&mut self.edge_picks)
    }

    /// Primary node currently hovered in normal navigation, for subtle preview
    /// highlighting in the node canvas.
    #[must_use]
    pub fn hovered_provenance_node(&self) -> Option<&str> {
        self.hovered_provenance_node.as_deref()
    }

    /// Persist the 3D edge/face picked during normal-navigation provenance lookup
    /// so it stays highlighted in the viewport while its node is selected in the
    /// node editor.
    fn set_provenance_selection(&mut self, edge: Option<String>, face: Option<String>) {
        if self.selection_mode != SelectionMode::Object {
            return;
        }
        self.selected_edges.clear();
        if let Some(id) = edge {
            self.selected_edges.insert(id);
        }
        self.selected_faces.clear();
        if let Some(id) = face {
            self.selected_faces.insert(id);
        }
        self.dirty = true;
    }

    /// Clear any 3D edge/face/body selection set by normal-navigation clicks.
    pub fn clear_provenance_selection(&mut self) {
        if self.selection_mode != SelectionMode::Object {
            return;
        }
        if !self.selected_edges.is_empty()
            || !self.selected_faces.is_empty()
            || !self.selected_bodies.is_empty()
        {
            self.selected_edges.clear();
            self.selected_faces.clear();
            self.selected_bodies.clear();
            self.dirty = true;
        }
    }

    /// Consume the latest clean left-click reverse-lookup pick in normal navigation.
    pub fn take_provenance_pick(&mut self) -> Option<ProvenancePick> {
        self.pending_provenance_pick.take()
    }

    /// Consume whether a clean left-click in normal navigation hit empty space.
    pub fn take_provenance_miss(&mut self) -> bool {
        std::mem::take(&mut self.pending_provenance_miss)
    }

    /// Supply human-readable node labels for the right-click provenance menu.
    pub fn set_node_labels(&mut self, labels: std::collections::HashMap<String, String>) {
        self.node_labels = labels;
    }

    /// Supply per-node metadata and current values so provenance menu rows can
    /// expose quick controls on their `[›]` chevron flyout.
    pub fn set_provenance_nodes(
        &mut self,
        nodes: std::collections::HashMap<String, ProvenanceNodeInfo>,
    ) {
        self.provenance_nodes = nodes;
    }

    /// Consume any quick-control edits emitted from the provenance flyout.
    pub fn take_provenance_quick_actions(&mut self) -> Vec<ProvenanceQuickAction> {
        std::mem::take(&mut self.pending_provenance_quick_actions)
    }

    fn provenance_popup_contains(&self, pos: egui::Pos2) -> bool {
        self.provenance_menu_rect.is_some_and(|r| r.contains(pos))
            || self.provenance_submenu_rect.is_some_and(|r| r.contains(pos))
    }

    /// Node ID currently hovered inside the open right-click provenance menu,
    /// so `app.rs` can live-highlight that node in the node editor.
    #[must_use]
    pub fn hovered_provenance_menu_node(&self) -> Option<&str> {
        self.provenance_menu.as_ref().and_then(|menu| menu.hovered_node.as_deref())
    }

    /// Consume the node ID clicked in the right-click provenance menu.
    pub fn take_provenance_menu_action(&mut self) -> Option<String> {
        self.pending_provenance_menu_action.take()
    }

    /// Close the right-click provenance context menu if open.
    pub fn close_provenance_menu(&mut self) {
        self.provenance_menu = None;
        self.provenance_menu_rect = None;
        self.provenance_submenu_rect = None;
    }

    /// Whether the right-click provenance context menu is currently open.
    #[must_use]
    pub fn provenance_menu_open(&self) -> bool {
        self.provenance_menu.is_some()
    }

    /// Active provenance pick for the currently open right-click menu.
    #[must_use]
    pub fn provenance_menu_pick(&self) -> Option<&ProvenancePick> {
        self.provenance_menu.as_ref().map(|menu| &menu.pick)
    }

    pub fn set_selection_mode(&mut self, mode: SelectionMode) {
        if mode != self.selection_mode {
            self.selected_edges.clear();
            self.selected_faces.clear();
            self.selected_bodies.clear();
            self.hovered_edge = None;
            self.hovered_face = None;
            self.hovered_provenance_node = None;
            self.pending_gpu_pick = None;
            self.pending_face_empty = None;
            self.pending_provenance_click = None;
            self.latest_hover_pick = None;
            self.hover_pick_in_flight = None;
            self.close_provenance_menu();
        }
        self.selection_mode = mode;
    }

    /// Highlight the feature node's committed face references. The ids come
    /// from the node's `faces` value, not from a second pick model, so the
    /// selected highlight survives re-evaluation unchanged.
    pub fn set_selected_faces(&mut self, ids: impl IntoIterator<Item = String>) {
        let ids: std::collections::BTreeSet<String> = ids.into_iter().collect();
        if ids != self.selected_faces {
            self.selected_faces = ids;
            self.dirty = true;
        }
    }

    /// Select whole bodies by 0-based plan index in the 3D viewport.
    pub fn set_selected_bodies(&mut self, bodies: impl IntoIterator<Item = usize>) {
        let bodies: std::collections::BTreeSet<usize> = bodies.into_iter().collect();
        if bodies != self.selected_bodies {
            self.selected_bodies = bodies;
            self.dirty = true;
        }
    }

    /// Clear any whole-body 3D viewport selection.
    pub fn clear_selected_bodies(&mut self) {
        if !self.selected_bodies.is_empty() {
            self.selected_bodies.clear();
            self.dirty = true;
        }
    }

    #[cfg(test)]
    pub fn selected_faces(&self) -> &std::collections::BTreeSet<String> {
        &self.selected_faces
    }

    pub fn clear_edge_selection(&mut self) {
        self.selected_edges.clear();
        self.hovered_edge = None;
    }

    pub fn edge_picking_enabled(&self) -> bool {
        self.edge_picking_enabled
    }

    pub fn take_selection_miss(&mut self) -> bool {
        std::mem::take(&mut self.selection_miss)
    }

    /// Rects of interactive viewport chrome, for overlays that read raw pointer
    /// input instead of egui widget responses.
    pub fn interaction_blockers(&self) -> &[egui::Rect] {
        &self.chrome_blockers
    }

    pub fn set_edge_picking_enabled(&mut self, enabled: bool) {
        self.edge_picking_enabled = enabled;
        if !enabled {
            self.edge_picks.clear();
        }
    }

    /// Highlight the exact display-edge ids stored on the node. These are the
    /// same ids the blend resolver validates, so the highlight and the
    /// treatment cannot disagree about which edge was picked.
    pub fn select_edges_by_ids(&mut self, ids: &[String]) {
        let Some(display) = self.display.as_ref() else {
            self.selected_edges.clear();
            return;
        };
        let ghost_edges =
            self.edit_ghost_edges.iter().filter(|edge| !edge.id.starts_with("preview-edge:"));
        let available: std::collections::HashSet<&str> = if self.picking_input_ghost_only() {
            ghost_edges.map(|edge| edge.id.as_str()).collect()
        } else {
            self.topology_edges(display)
                .iter()
                .chain(ghost_edges)
                .map(|edge| edge.id.as_str())
                .collect()
        };
        self.selected_edges =
            ids.iter().filter(|id| available.contains(id.as_str())).cloned().collect();
    }

    pub fn select_edges_by_centers(&mut self, centers: &[[f64; 3]]) {
        let Some(display) = self.display.as_ref() else {
            self.selected_edges.clear();
            return;
        };
        let source: &[crate::adapter::DisplayEdge] = if self.picking_input_ghost_only() {
            &self.edit_ghost_edges
        } else {
            self.topology_edges(display)
        };
        let selected: Vec<String> = centers
            .iter()
            .filter_map(|center| {
                source
                    .iter()
                    .min_by(|a, b| {
                        center_distance(&a.midpoint, center)
                            .total_cmp(&center_distance(&b.midpoint, center))
                    })
                    .filter(|edge| center_distance(&edge.midpoint, center) <= 1.0e-4)
                    .map(|edge| edge.id.clone())
            })
            .collect();
        self.selected_edges = selected.into_iter().collect();
    }

    /// While a feature's input body is shown as the edit ghost, topology
    /// picking belongs to that body only. The downstream breakpoint remains
    /// visible underneath, but its edges are not valid feature selections.
    fn picking_input_ghost_only(&self) -> bool {
        self.edit_ghost_transform.is_some() && !self.edit_ghost_edges.is_empty()
    }

    fn topology_edges<'a>(&'a self, display: &'a DisplayMesh) -> &'a [crate::adapter::DisplayEdge] {
        display.selection_edges.as_deref().unwrap_or(display.edges.as_slice())
    }

    /// Face ids in display-triangle order, derived from the display target's
    /// `TessPlan` faces. This keeps face picking on the exact B-rep face ids
    /// instead of relying on the display mesh's group strings.
    fn plan_face_ids(&self) -> Option<Vec<String>> {
        let display = self.display.as_ref()?;
        let multiple = self.plans.len() > 1;
        let mut ids = Vec::new();
        for (body, instance) in self.plans.iter().enumerate() {
            for face in &instance.plan.faces {
                let triangles = face
                    .triangles
                    .iter()
                    .filter(|triangle| {
                        triangle.iter().all(|index| (*index as usize) < face.positions.len())
                    })
                    .count();
                let id = if multiple {
                    format!("body:{body}:face:{}", face.face)
                } else {
                    format!("face:{}", face.face)
                };
                ids.extend(std::iter::repeat_n(id, triangles));
            }
        }
        (ids.len() == display.mesh.triangles.len()).then_some(ids)
    }

    pub fn edge_ids(&self) -> std::collections::HashSet<String> {
        if self.picking_input_ghost_only() {
            return self
                .edit_ghost_edges
                .iter()
                .filter(|edge| !edge.id.starts_with("preview-edge:"))
                .map(|edge| edge.id.clone())
                .collect();
        }
        self.display
            .as_ref()
            .map(|display| {
                self.topology_edges(display).iter().map(|edge| edge.id.clone()).collect()
            })
            .unwrap_or_default()
    }

    fn display_bounds(&self) -> Option<(solidcore_record::Vec3, f64)> {
        #[cfg(feature = "gpu-viewport")]
        if self.plan_set_staged
            && let Some((radius, center)) =
                self.gpu.as_ref().and_then(crate::gpu_viewport::GpuViewport::pending_display_bounds)
        {
            return Some((center, radius));
        }
        self.display
            .as_ref()
            .filter(|display| display.has_geometry())
            .map(|display| (display.center, display.radius))
    }

    fn apply_standard_orientation(&mut self, view: StandardView) {
        apply_standard_orientation_to(&mut self.camera, view);
    }

    fn frame_bounds(&mut self, center: solidcore_record::Vec3, radius: f64) {
        self.camera.target = center;
        self.camera.distance = (radius * 3.0).max(1.0);
        self.lens_shift = [0.0, 0.0];
        self.camera_fit = true;
        self.dirty = true;
    }

    pub fn fit(&mut self) {
        if self.pending_display {
            self.fit_when_display_ready = PendingFit::Iso;
            return;
        }
        let Some((center, radius)) = self.display_bounds() else {
            self.camera = Camera::default();
            self.dirty = true;
            return;
        };
        self.apply_standard_orientation(StandardView::Iso);
        self.frame_bounds(center, radius);
    }

    /// Frame the active model bounds without changing camera orientation.
    fn fit_preserving_orientation(&mut self) {
        if self.pending_display {
            self.fit_when_display_ready = PendingFit::KeepOrientation;
            return;
        }
        let Some((center, radius)) = self.display_bounds() else {
            return;
        };
        self.frame_bounds(center, radius);
    }

    /// Fit distance for a bounding radius and viewport aspect ratio.
    fn fit_distance(&self, radius: f64, aspect: f64) -> f64 {
        let tan_half = if self.camera.fov > 0.0 { (self.camera.fov * 0.5).tan() } else { 0.4 };
        let vertical = radius / (tan_half * 0.9);
        let horizontal = radius / (tan_half * aspect.max(1.0e-3) * 0.9);
        vertical.max(horizontal).max(1.0)
    }

    /// Home/ISO framing: put the shared world origin at the centre of the
    /// unobstructed 3D viewport and frame the whole model around it. The orbit
    /// pivot stays at the origin; composition uses the projection lens shift.
    fn frame_origin(&mut self, radius: f64, aspect: f64, lens_shift: [f32; 2]) {
        self.apply_standard_orientation(StandardView::Iso);
        self.camera.target = VIEW_ORIGIN;
        self.camera.distance = self.fit_distance(radius, aspect);
        self.lens_shift = lens_shift;
        self.dirty = true;
    }

    pub fn fit_origin(&mut self, full: egui::Rect, visible: egui::Rect) {
        let Some(display) = self.display.as_ref().filter(|display| display.has_geometry()) else {
            self.camera = Camera::default();
            self.dirty = true;
            return;
        };
        let visible = visible.intersect(full);
        if visible.width() <= 1.0 || visible.height() <= 1.0 {
            let radius = (display.center.dist(VIEW_ORIGIN) + display.radius).max(1.0);
            self.frame_origin(radius, f64::from(full.width() / full.height().max(1.0)), [0.0, 0.0]);
            return;
        }
        let radius = (display.center.dist(VIEW_ORIGIN) + display.radius).max(1.0);
        let aspect = f64::from(visible.width() / visible.height().max(1.0));
        let lens = lens_shift_for_visible(full, visible);
        self.frame_origin(radius, aspect, lens);
    }

    /// Camera and view-matrix rows for the Debug window's Camera tab.
    ///
    /// These read the live camera and cost nothing until the window asks for
    /// them; the viewport no longer paints a diagnostics overlay.
    pub fn camera_debug_rows(&self) -> Vec<DebugRow> {
        let camera = &self.camera;
        let (right, up, back) = camera.basis();
        let target = camera.target;
        let eye = camera.eye();
        let mut rows = vec![
            DebugRow::new("Yaw", format!("{:.2}°", camera.yaw.to_degrees())),
            DebugRow::new("Pitch", format!("{:.2}°", camera.pitch.to_degrees())),
            DebugRow::new("Roll", format!("{:.2}°", camera.roll.to_degrees())),
            DebugRow::new("FOV", format!("{:.3}", camera.fov)),
            DebugRow::new("Distance", format!("{:.3}", camera.distance)),
            DebugRow::new("Half height", format!("{:.3}", camera.half_height())),
            DebugRow::new("Target", debug_vec3(target)),
            DebugRow::new("Eye", debug_vec3(eye)),
            DebugRow::new("Right", debug_vec3(right)),
            DebugRow::new("Up", debug_vec3(up)),
            DebugRow::new("Back", debug_vec3(back)),
            DebugRow::new(
                "Lens shift",
                format!("{:.4} {:.4}", self.lens_shift[0], self.lens_shift[1]),
            ),
        ];
        for (index, row) in camera.view().0.iter().enumerate() {
            rows.push(DebugRow::new(
                "View row",
                format!("{index}: {:.3} {:.3} {:.3} {:.3}", row[0], row[1], row[2], row[3]),
            ));
        }
        rows
    }

    /// GPU/frame rows for the Debug window's GPU tab.
    ///
    /// `frame_ms` is the profiler's existing CPU frame series; this method never
    /// starts a query or measures a frame itself.
    pub fn gpu_debug_rows(&self, frame_ms: f32) -> Vec<DebugRow> {
        let fps = if frame_ms > 0.0 { 1000.0 / frame_ms } else { 0.0 };
        let mut rows = Vec::new();
        if let Some(full) = self.last_full {
            rows.push(DebugRow::new(
                "Viewport",
                format!("{}×{}", full.width().round() as i32, full.height().round() as i32),
            ));
        }
        rows.push(DebugRow::new("Frame", format!("{frame_ms:.1} ms  {fps:.0} fps")));
        #[cfg(feature = "gpu-viewport")]
        {
            if let Some(gpu) = self.gpu.as_ref().and_then(|gpu| gpu.debug_info()) {
                rows.push(DebugRow::new(
                    "Adapter",
                    format!("{} ({}, {})", gpu.adapter, gpu.backend, gpu.device_type),
                ));
                rows.push(DebugRow::new(
                    "Object",
                    format!(
                        "{} tris  {} chunks  {:.1} MB",
                        gpu.triangles,
                        gpu.chunks,
                        gpu.object_bytes as f64 / (1024.0 * 1024.0)
                    ),
                ));
                rows.push(DebugRow::new(
                    "MSAA",
                    format!("{}x", crate::gpu_viewport::msaa_samples()),
                ));
            } else {
                rows.push(DebugRow::new("GPU", "viewport not initialized".to_owned()));
            }
        }
        #[cfg(not(feature = "gpu-viewport"))]
        rows.push(DebugRow::new("GPU", "viewport feature off".to_owned()));
        rows.push(DebugRow::new(
            "Tessellation warnings",
            self.tessellation_diagnostics.len().to_string(),
        ));
        for diagnostic in self.tessellation_diagnostics.iter().take(6) {
            rows.push(DebugRow::new("Warning", diagnostic.clone()));
        }
        rows
    }

    /// NDC offset used to compose the camera into the visible viewport.
    pub fn lens_shift(&self) -> [f32; 2] {
        self.lens_shift
    }

    #[must_use]
    pub fn view_snapshot(&self) -> Option<ViewSnapshot> {
        // Before the first frame after a restore, keep the original framing
        // rects rather than the stale live rects.
        if let Some(pending) = self.pending_view_restore {
            return Some(pending);
        }
        let full = self.last_full?;
        let visible = self.last_visible?;
        Some(ViewSnapshot {
            camera: self.camera,
            lens_shift: self.lens_shift,
            camera_fit: self.camera_fit,
            quality_detail: self.quality_detail,
            full: [full.width(), full.height()],
            visible: [visible.width(), visible.height()],
        })
    }

    pub fn restore_view(&mut self, snapshot: ViewSnapshot) {
        self.camera = snapshot.camera;
        self.lens_shift = snapshot.lens_shift;
        self.camera_fit = snapshot.camera_fit;
        self.quality_detail = snapshot.quality_detail;
        self.pending_view_restore = Some(snapshot);
        self.dirty = true;
    }

    fn apply_pending_view_restore(&mut self, full: egui::Rect, visible: egui::Rect) {
        let Some(snapshot) = self.pending_view_restore.take() else { return };
        let old_aspect =
            if snapshot.visible[1] > 1.0 { snapshot.visible[0] / snapshot.visible[1] } else { 1.0 };
        let new_aspect = visible.width() / visible.height().max(1.0);
        if new_aspect < old_aspect && new_aspect > 1.0e-6 {
            self.camera.distance *= f64::from(old_aspect / new_aspect);
            self.dirty = true;
        }
        if snapshot.lens_shift != [0.0, 0.0] {
            self.lens_shift = lens_shift_for_visible(full, visible);
        }
    }

    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn home(&mut self) {
        if let (Some(full), Some(visible)) = (self.last_full, self.last_visible) {
            self.fit_origin(full, visible);
        }
    }

    pub fn set_standard_view(&mut self, view: StandardView) {
        self.apply_standard_orientation(view);
        self.dirty = true;
    }

    pub fn set_named_view(&mut self, name: &str) -> bool {
        let Some(view) = parse_standard_view(name) else {
            return false;
        };
        self.set_standard_view(view);
        self.fit_preserving_orientation();
        true
    }

    /// Render the active 3D scene into an offscreen scratch target and save it
    /// as a PNG without mutating or inheriting from the live camera, UI, or
    /// viewport style toggles.
    pub fn capture_offscreen(
        &self,
        path: &std::path::Path,
        view: Option<&str>,
        width: u32,
        height: u32,
        grid: bool,
        zoom: f32,
        overrides: &OffscreenViewOverrides,
    ) -> Result<(u32, u32), String> {
        #[cfg(feature = "gpu-viewport")]
        {
            let Some(gpu) = self.gpu.as_ref() else {
                return Err("GPU viewport is not initialized".to_owned());
            };
            let mut scratch = if view.is_some() { Camera::default() } else { self.camera.clone() };
            if let Some(name) = view {
                let Some(standard) = parse_standard_view(name) else {
                    return Err(format!("unknown view '{name}'"));
                };
                apply_standard_orientation_to(&mut scratch, standard);
            }
            if let Some(proj) = overrides.projection.as_deref() {
                match proj.to_ascii_lowercase().as_str() {
                    "ortho" | "orthographic" => scratch.fov = 0.0,
                    "perspective" => scratch.fov = std::f64::consts::PI * 32.0 / 180.0,
                    other => return Err(format!("unknown projection '{other}'")),
                }
            }
            let aspect = f64::from(width.max(1)) / f64::from(height.max(1));
            fit_camera_to_bounds(&mut scratch, gpu.bounds(), aspect, 1.25);
            let scratch_view = overrides.resolve(grid);
            gpu.capture_offscreen(&crate::gpu_viewport::OffscreenCaptureRequest {
                path: path.to_path_buf(),
                camera: scratch,
                width: width.max(1),
                height: height.max(1),
                zoom,
                view: scratch_view,
            })
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            let _ = (path, view, width, height, grid, zoom, overrides);
            Err("offscreen capture requires the gpu-viewport feature".to_owned())
        }
    }

    /// Switch projection while keeping the pivot, orientation and apparent
    /// half-height at the target fixed. Industrial CAD toggles projection
    /// without recomposing the view.
    pub fn toggle_projection(&mut self) {
        const FOV: f64 = std::f64::consts::PI * 32.0 / 180.0;
        const ORTHO_HALF_HEIGHT: f64 = 0.4;
        if self.camera.fov > 0.0 {
            let perspective_half = self.camera.distance * (self.camera.fov * 0.5).tan();
            self.camera.distance = perspective_half / ORTHO_HALF_HEIGHT;
            self.camera.fov = 0.0;
        } else {
            let ortho_half = self.camera.distance * ORTHO_HALF_HEIGHT;
            self.camera.distance = ortho_half / (FOV * 0.5).tan();
            self.camera.fov = FOV;
        }
        self.dirty = true;
    }

    pub fn set_transform_gizmo(&mut self, gizmo: Option<Gizmo>) {
        if self.transform_gizmo.as_ref().map(|current| current.node_id.as_str())
            != gizmo.as_ref().map(|next| next.node_id.as_str())
        {
            self.gizmo_state.reset();
            // A selection change mid-drag must not leave the previewed geometry
            // displaced after the triad disappears.
            self.set_preview_transform(None, 1.0);
        }
        self.transform_gizmo = gizmo;
    }

    pub fn display_radius(&self) -> Option<f64> {
        self.display.as_ref().map(|d| d.radius)
    }

    pub fn set_datum_handle(&mut self, handle: Option<viewer_gizmo::DatumHandle>) {
        let same_target = self
            .datum_handle
            .as_ref()
            .map(|current| (current.node_id.as_str(), current.field.as_str()))
            == handle.as_ref().map(|next| (next.node_id.as_str(), next.field.as_str()));
        if !same_target {
            self.datum_handle_state.reset();
        }
        self.datum_handle = handle;
    }

    pub fn take_gizmo_update(&mut self) -> Option<viewer_gizmo::GizmoUpdate> {
        self.gizmo_update.take()
    }

    /// Move the display geometry by `transform` without re-uploading the merged
    /// mesh: the object renderer updates the instances of the bodies in `scope`
    /// and the scene edge lines are rebuilt at the previewed placement.
    /// Show a standalone edit ghost over a dimmed breakpoint mesh. The branch is
    /// uploaded to its own object renderer, so it is never part of the scene.
    pub fn set_edit_ghost_plans(&mut self, plans: Vec<nodecraft_display::PlanInstance>) {
        self.edit_ghost_plans = plans;
        self.apply_ghost_plan_edges();
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            let enabled = self.edit_ghost_transform.is_some() && !self.edit_ghost_plans.is_empty();
            gpu.set_ghost_plans(
                self.edit_ghost_plans.clone(),
                self.edit_ghost_alpha,
                Some(ghost_plan_colour()),
                enabled,
            );
        }
    }

    /// Plan instances for the comparison fallback ghost, owned by the display
    /// service and evaluated by the GPU mesher.
    /// Whether the transform ghost has GPU plans ready to draw.
    pub fn has_edit_ghost_plans(&self) -> bool {
        !self.edit_ghost_plans.is_empty()
    }

    pub fn set_feature_ghost_plans(&mut self, plans: Vec<nodecraft_display::PlanInstance>) {
        self.feature_ghost_plans = plans;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_ghost_plans(
                self.feature_ghost_plans.clone(),
                self.view.ghost_opacity,
                Some(ghost_plan_colour()),
                !self.feature_ghost_plans.is_empty(),
            );
        }
    }

    /// Prefer the input body's B-rep plan edges over display-mesh edges for the
    /// feature's pickable ghost. Plan edges are the exact body's edge polylines
    /// and carry body-scoped ids, independent of the displayed result/LOD.
    fn polyline_midpoint(points: &[Vec3]) -> Vec3 {
        let length: f64 = points.windows(2).map(|pair| (pair[1] - pair[0]).len()).sum();
        if length <= 1.0e-18 {
            return points.first().copied().unwrap_or(Vec3::ZERO);
        }
        let mut walked = 0.0;
        for pair in points.windows(2) {
            let segment = (pair[1] - pair[0]).len();
            if walked + segment >= length * 0.5 {
                let t = ((length * 0.5) - walked) / segment.max(1.0e-18);
                return pair[0] + (pair[1] - pair[0]) * t;
            }
            walked += segment;
        }
        points.last().copied().unwrap_or(Vec3::ZERO)
    }

    fn apply_ghost_plan_edges(&mut self) {
        if self.edit_ghost_plans.is_empty() {
            return;
        }
        let multiple_bodies = self.edit_ghost_plans.len() > 1;
        let mut edges = Vec::new();
        for (body, instance) in self.edit_ghost_plans.iter().enumerate() {
            let matrix = crate::plan_math::instance_matrix(&instance.placement);
            for (index, polyline) in instance.plan.edges.iter().enumerate() {
                let points: Vec<Vec3> = polyline
                    .iter()
                    .map(|point| {
                        let x = f64::from(matrix[0][0]) * point.x
                            + f64::from(matrix[1][0]) * point.y
                            + f64::from(matrix[2][0]) * point.z
                            + f64::from(matrix[3][0]);
                        let y = f64::from(matrix[0][1]) * point.x
                            + f64::from(matrix[1][1]) * point.y
                            + f64::from(matrix[2][1]) * point.z
                            + f64::from(matrix[3][1]);
                        let z = f64::from(matrix[0][2]) * point.x
                            + f64::from(matrix[1][2]) * point.y
                            + f64::from(matrix[2][2]) * point.z
                            + f64::from(matrix[3][2]);
                        Vec3::new(x, y, z)
                    })
                    .collect();
                if points.len() < 2 {
                    continue;
                }
                let midpoint = Self::polyline_midpoint(&points);
                let id = instance
                    .edge_ids
                    .get(index)
                    .and_then(Clone::clone)
                    .map(|id| if multiple_bodies { format!("body:{body}:{id}") } else { id })
                    .unwrap_or_else(|| {
                        if multiple_bodies {
                            format!("preview-edge:body:{body}:{index}")
                        } else {
                            format!("preview-edge:{index}")
                        }
                    });
                edges.push(crate::adapter::DisplayEdge {
                    id,
                    points,
                    midpoint: [midpoint.x, midpoint.y, midpoint.z],
                    class: instance.edge_classes.get(index).copied().unwrap_or_default(),
                });
            }
        }
        if !edges.is_empty() {
            self.edit_ghost_edges = edges;
        }
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_ghost_edges(&self.edit_ghost_edges);
            gpu.set_ghost_edge_matrix(self.edit_ghost_transform);
        }
    }

    pub fn set_edit_ghost(
        &mut self,
        base: &NodeMesh,
        branch: &NodeMesh,
        transform: [[f32; 4]; 4],
        alpha: f32,
    ) {
        let started = std::time::Instant::now();
        // With resident plans, the breakpoint is already on the GPU. Rebuilding
        // the merged 1,000-body mesh on the UI thread just to dim it costs
        // seconds; keep the plan chunks and only install the ghost overlay.
        if !self.plans.is_empty() && self.gpu_active() {
            self.comparison_ghost = false;
            self.preview_transform = None;
            self.preview_alpha = 1.0;
            self.edit_ghost_transform = Some(transform);
            if self.edit_ghost_plans.is_empty() {
                self.edit_ghost_edges = self.display_mesh_for_view(branch).edges;
            } else {
                self.apply_ghost_plan_edges();
            }
            self.edit_ghost_alpha = alpha;
            #[cfg(feature = "gpu-viewport")]
            if let Some(gpu) = self.gpu.as_mut() {
                let use_plan_ghost = !self.edit_ghost_plans.is_empty();
                gpu.set_ghost_matrix(Some(transform));
                gpu.set_ghost_plans(
                    self.edit_ghost_plans.clone(),
                    alpha,
                    Some(ghost_plan_colour()),
                    use_plan_ghost,
                );
                gpu.set_ghost_edges(&self.edit_ghost_edges);
                gpu.set_ghost_edge_matrix(Some(transform));
            }
            if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
                eprintln!("[viewport] plan-base edit ghost {}ms", started.elapsed().as_millis());
            }
            self.dirty = true;
            return;
        }
        let base_source = base.clone();
        let base = self.display_mesh_for_view(base);
        self.comparison_ghost = false;
        self.preview_transform = None;
        self.preview_alpha = 1.0;
        self.reset_lods();
        self.display = Some(base);
        // Keep the dimmed breakpoint source so display-only options such as
        // Ignore Look colours can rebuild the base while ghost mode is active.
        self.source_mesh = Some(base_source);
        self.edit_ghost_transform = Some(transform);
        // GPU plans carry the exact branch edges; only build a CPU branch
        // display when plans have not arrived yet.
        if self.edit_ghost_plans.is_empty() {
            self.edit_ghost_edges = self.display_mesh_for_view(branch).edges;
        } else {
            self.apply_ghost_plan_edges();
        }
        self.edit_ghost_alpha = alpha;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_view(self.view, self.display.as_ref());
            gpu.set_mesh(self.display.as_ref(), false);
            let use_plan_ghost = !self.edit_ghost_plans.is_empty();
            gpu.set_ghost_matrix(Some(transform));
            gpu.set_ghost_plans(
                self.edit_ghost_plans.clone(),
                alpha,
                Some(ghost_plan_colour()),
                use_plan_ghost,
            );
            gpu.set_ghost_edges(&self.edit_ghost_edges);
            gpu.set_ghost_edge_matrix(Some(transform));
        }
        if std::env::var_os("NODECRAFT_TIMELINE").is_some() {
            eprintln!("[viewport] cpu edit ghost {}ms", started.elapsed().as_millis());
        }
        self.dirty = true;
    }

    pub fn update_ghost_transform(&mut self, transform: Option<[[f32; 4]; 4]>, alpha: f32) {
        let was_enabled = self.edit_ghost_transform.is_some();
        let alpha_changed = (self.edit_ghost_alpha - alpha).abs() > f32::EPSILON;
        self.edit_ghost_transform = transform;
        self.edit_ghost_alpha = alpha;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            // Matrix changes are a uniform; only a set/alpha/enabled change
            // requires rebuilding the ghost chunks.
            gpu.set_ghost_matrix(transform);
            gpu.set_ghost_edge_matrix(transform);
            if alpha_changed || was_enabled != transform.is_some() {
                gpu.set_ghost_plans(
                    self.edit_ghost_plans.clone(),
                    alpha,
                    Some(ghost_plan_colour()),
                    transform.is_some() && !self.edit_ghost_plans.is_empty(),
                );
            }
        }
        self.dirty = true;
    }

    pub fn clear_edit_ghost(&mut self) {
        self.edit_ghost_transform = None;
        self.edit_ghost_edges.clear();
        self.edit_ghost_plans.clear();
        self.edit_ghost_color = [0; 4];
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.clear_ghost();
        }
    }

    /// Show `transform` on the whole drawn body with `alpha`. The preview is
    /// one value: the object instances, plan uniform and scene projection all
    /// read it, so they cannot disagree during a drag.
    pub fn set_preview_transform(&mut self, transform: Option<[[f32; 4]; 4]>, alpha: f32) {
        let cpu_matches = self.preview_transform == transform && self.preview_alpha == alpha;
        // A staged activation can retire the unit's preview before this CPU
        // mirror syncs. Requiring both to match keeps an apparently unchanged
        // preview from being dropped just because the mirror is stale.
        #[cfg(feature = "gpu-viewport")]
        let gpu_matches = self.gpu.as_ref().is_none_or(|gpu| gpu.preview_matches(transform, alpha));
        #[cfg(not(feature = "gpu-viewport"))]
        let gpu_matches = true;
        if cpu_matches && gpu_matches {
            return;
        }
        self.preview_transform = transform;
        self.preview_alpha = alpha;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_preview_transform(transform, alpha);
        }
        self.dirty = true;
    }

    /// The top-right chrome's one hit test: the compass box, Home, the
    /// projection toggle and the display cog. `axis_gizmo` draws from the same
    /// [`NavigatorChrome`] value.
    fn step_navigator_chrome(&mut self, ctx: &egui::Context, viewport: egui::Rect) {
        let target =
            NavigatorChrome::at_avoiding(viewport, self.chrome_right_inset, self.inspector_rect);
        let anchor = viewport.right_top();
        let goal = target.offsets_from(anchor);
        let now = std::time::Instant::now();
        let Some(mut current) = self.navigator_chrome_offsets else {
            self.navigator_chrome_offsets = Some(goal);
            self.navigator_chrome_last_tick = Some(now);
            return;
        };
        let dt = self
            .navigator_chrome_last_tick
            .map_or(1.0 / 60.0, |prev| now.saturating_duration_since(prev).as_secs_f32())
            .clamp(0.0, 0.1);
        self.navigator_chrome_last_tick = Some(now);
        let alpha = 1.0 - (-dt * 18.0).exp();
        let mut animating = false;
        for i in 0..4 {
            let delta = goal[i] - current[i];
            if delta.length() < 0.5 {
                current[i] = goal[i];
            } else {
                current[i] += delta * alpha;
                animating = true;
            }
        }
        self.navigator_chrome_offsets = Some(current);
        if animating {
            ctx.request_repaint();
        }
    }

    fn navigator_chrome(&self, viewport: egui::Rect) -> NavigatorChrome {
        let target =
            NavigatorChrome::at_avoiding(viewport, self.chrome_right_inset, self.inspector_rect);
        match self.navigator_chrome_offsets {
            Some(offsets) => target.with_offsets(viewport.right_top(), offsets),
            None => target,
        }
    }

    /// Whether `pointer` is in the view navigator's chrome, which takes the
    /// press before viewport picking or navigation sees it.
    pub(crate) fn navigator_pointer_blocked(
        &self,
        viewport: egui::Rect,
        pointer: egui::Pos2,
    ) -> bool {
        self.chrome_visible && self.navigator_chrome(viewport).contains(pointer)
    }

    /// Whether `point` is over a triad handle. The triad's drawing and this
    /// hit test both go through [`viewer_gizmo`]'s `Proj` and `shapes`.
    fn transform_gizmo_contains_point(&self, rect: egui::Rect, point: egui::Pos2) -> bool {
        let Some(display) = self.display.as_ref() else { return false };
        let Some(gizmo) = self.transform_gizmo.as_ref() else { return false };
        viewer_gizmo::contains_pointer(
            gizmo,
            &self.camera,
            rect,
            self.lens_shift,
            display.radius,
            point,
        )
    }

    /// Whether `point` is over the active 1D datum handle. Uses the same
    /// [`viewer_gizmo`] projection and hit-test helper as drawing.
    fn datum_handle_contains_point(&self, rect: egui::Rect, point: egui::Pos2) -> bool {
        let Some(handle) = self.datum_handle.as_ref() else { return false };
        let radius = self.display.as_ref().map_or(50.0, |d| d.radius.max(10.0));
        viewer_gizmo::datum_handle_contains_pointer(
            handle,
            &self.camera,
            rect,
            self.lens_shift,
            radius,
            point,
        )
    }

    /// Whether viewport chrome owns `point`: the triad, datum handle, or the navigator block.
    fn chrome_contains_point(&self, rect: egui::Rect, point: egui::Pos2) -> bool {
        self.transform_gizmo_contains_point(rect, point)
            || self.datum_handle_contains_point(rect, point)
            || (self.chrome_visible && self.navigator_chrome(rect).contains(point))
    }

    fn chrome_contains_pointer(&self, ui: &egui::Ui, rect: egui::Rect) -> bool {
        ui.ctx()
            .pointer_hover_pos()
            .is_some_and(|pointer| self.chrome_contains_point(rect, pointer))
    }

    /// Decide once, from the press position, whether viewport chrome owns the
    /// pointer gesture, and hold that decision until the button is released.
    ///
    /// Picking, selection misses and camera navigation all read
    /// [`Self::pointer_owned_by_chrome`] instead of re-testing the current
    /// hover position. A pointer that starts on a handle and ends over the
    /// model (or vice versa) therefore cannot hand the click to the viewport.
    fn update_chrome_pointer(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        overlay: egui::Rect,
        blockers: &[egui::Rect],
    ) {
        let (press, release, pointer_gone, focused, buttons_down) = ui.input(|input| {
            let mut press = None;
            let mut release = None;
            let mut gone = false;
            for event in &input.events {
                match event {
                    egui::Event::PointerButton { pos, button, pressed: true, .. }
                        if press.is_none() =>
                    {
                        press = Some((*button, *pos))
                    }
                    egui::Event::PointerButton { button, pressed: false, .. } => {
                        release = Some(*button)
                    }
                    egui::Event::PointerGone => gone = true,
                    _ => {}
                }
            }
            (
                press,
                release,
                gone,
                input.focused,
                [
                    input.pointer.button_down(egui::PointerButton::Primary),
                    input.pointer.button_down(egui::PointerButton::Middle),
                    input.pointer.button_down(egui::PointerButton::Secondary),
                ],
            )
        });
        let is_down = |button: egui::PointerButton| match button {
            egui::PointerButton::Primary => buttons_down[0],
            egui::PointerButton::Middle => buttons_down[1],
            egui::PointerButton::Secondary => buttons_down[2],
            _ => false,
        };
        if let Some(gesture) = self.chrome_pointer {
            let released = release == Some(gesture.button);
            // Hold through the release frame so the click's consumers see the
            // same decision as the press frame; drop it on the next frame or
            // when the gesture is lost.
            if pointer_gone || !focused || (!is_down(gesture.button) && !released) {
                self.chrome_pointer = None;
            }
        }
        if let Some((button, origin)) = press {
            let blocked = overlay.contains(origin)
                || blockers.iter().any(|blocker| blocker.contains(origin))
                || self.chrome_contains_point(rect, origin)
                || self.provenance_popup_contains(origin);
            self.chrome_pointer = Some(ChromePointer { button, origin, owned: blocked });
        }
    }

    /// Whether the pointer gesture in flight began on viewport chrome (or an
    /// overlay). Held for the whole press/drag/release.
    pub(crate) fn pointer_owned_by_chrome(&self) -> bool {
        self.chrome_pointer.is_some_and(|gesture| gesture.owned)
    }

    /// The held press position and ownership, for tests and diagnostics.
    #[cfg(test)]
    fn chrome_pointer(&self) -> Option<(egui::PointerButton, egui::Pos2, bool)> {
        self.chrome_pointer.map(|gesture| (gesture.button, gesture.origin, gesture.owned))
    }

    fn merge_gizmo_update(&mut self, update: viewer_gizmo::GizmoUpdate) {
        match self.gizmo_update.as_mut() {
            Some(pending) => {
                pending.changes.extend(update.changes);
                pending.started |= update.started;
                pending.dragging |= update.dragging;
                pending.ended |= update.ended;
                if update.focus.is_some() {
                    pending.focus = update.focus;
                }
            }
            None => self.gizmo_update = Some(update),
        }
    }

    fn draw_transform_gizmo(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let Some(gizmo) = self.transform_gizmo.as_mut() else { return };
        let radius = self.display.as_ref().map_or(50.0, |d| d.radius.max(10.0));
        let update = viewer_gizmo::show(
            ui,
            rect,
            &self.camera,
            self.lens_shift,
            radius,
            gizmo,
            &mut self.gizmo_state,
        );
        self.merge_gizmo_update(update);
    }

    fn draw_datum_handle(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let Some(handle) = self.datum_handle.as_mut() else { return };
        let radius = self.display.as_ref().map_or(50.0, |d| d.radius.max(10.0));
        let update = viewer_gizmo::show_datum_handle(
            ui,
            rect,
            &self.camera,
            self.lens_shift,
            radius,
            handle,
            &mut self.datum_handle_state,
        );
        self.merge_gizmo_update(update);
    }

    /// Draw the viewport while blocking navigation gestures over every floating
    /// panel, not just the node editor.
    fn sync_edit_ghost_theme(&mut self) {
        let color = crate::theme::get().ghost;
        if self.edit_ghost_color == color {
            return;
        }
        self.edit_ghost_color = color;
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut()
            && self.edit_ghost_transform.is_some()
        {
            gpu.set_ghost_plans(
                self.edit_ghost_plans.clone(),
                self.edit_ghost_alpha,
                Some(ghost_plan_colour()),
                !self.edit_ghost_plans.is_empty(),
            );
        }
        self.dirty = true;
    }

    pub fn show_with_backdrop_blockers(
        &mut self,
        ui: &mut egui::Ui,
        overlay: egui::Rect,
        blockers: &[egui::Rect],
        backdrop_rect: egui::Rect,
    ) {
        self.sync_activated_display();
        self.poll_display_prep();
        let available = ui.available_size();
        let width = available.x.max(32.0) as usize;
        let height = available.y.max(32.0) as usize;
        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        let visible = egui::Rect::from_min_max(
            egui::pos2(overlay.max.x.clamp(rect.min.x, rect.max.x), rect.min.y),
            rect.max,
        );
        self.last_full = Some(rect);
        self.last_visible = Some(visible);
        self.apply_pending_view_restore(rect, visible);
        self.chrome_blockers.clear();
        self.step_navigator_chrome(ui.ctx(), rect);
        // One decision for the whole gesture: did the press land on viewport
        // chrome or an overlay? Picking, selection and camera navigation read
        // this, not the current hover position.
        self.update_chrome_pointer(ui, rect, overlay, blockers);
        let chrome_owned = self.pointer_owned_by_chrome();
        let secondary_click = self.update_secondary_click(ui, rect, overlay, blockers);

        let modifiers = ui.ctx().input(|input| input.modifiers);
        let middle = response.dragged_by(egui::PointerButton::Middle);
        let secondary = response.dragged_by(egui::PointerButton::Secondary);
        let orbit_drag = self.view.cad_mouse && middle && modifiers.shift;
        let pan_drag = if self.view.cad_mouse {
            (middle && !modifiers.shift) || secondary
        } else {
            middle || secondary
        };
        let now_nav = std::time::Instant::now();
        let active_mouse_nav = (orbit_drag || pan_drag) && !chrome_owned;
        if active_mouse_nav {
            let delta = response.drag_delta();
            if orbit_drag {
                self.camera.orbit(
                    f64::from(delta.x) * f64::from(self.view.orbit_speed),
                    f64::from(delta.y) * f64::from(self.view.orbit_speed),
                );
            } else {
                self.camera.pan(
                    f64::from(delta.x) * f64::from(self.view.pan_speed),
                    f64::from(delta.y) * f64::from(self.view.pan_speed),
                    f64::from(rect.height()),
                );
            }
            self.dirty = true;
        }
        let gesture = nodecraft_node_canvas::gesture::TrackpadGesture::read(ui.ctx());
        let pointer_over_overlay = gesture.pointer.is_some_and(|pointer| {
            let mut blocked = blockers.to_vec();
            blocked.push(overlay);
            HoverMap::new(rect, &blocked, Some(pointer)).over_blocker()
        });
        // Viewport chrome owns pointer buttons, not navigation gestures. A
        // press that starts on the triad or navigator (and its drag/release)
        // must not pick the model behind it, but a trackpad pan/orbit, pinch
        // or wheel over those controls is still a viewport camera gesture.
        // Only real overlay panels own gestures as well; the two rules stay
        // separate instead of reusing one over-broad flag.
        let pointer_button_blocked = self.sketch_editing
            || pointer_over_overlay
            || chrome_owned
            || self.chrome_contains_pointer(ui, rect);
        let navigation_blocked = pointer_over_overlay;
        let active_gesture_nav =
            response.hovered() && !navigation_blocked && gesture.has_navigation();
        if active_gesture_nav {
            if (gesture.zoom - 1.0).abs() > f32::EPSILON {
                // egui's zoom_delta grows when pinching out; camera distance shrinks.
                self.camera.zoom_at(f64::from(1.0 / gesture.zoom), None);
            } else if gesture.wheel != egui::Vec2::ZERO {
                // Mouse wheel: convert lines/pages to points via TrackpadGesture
                // (matching SolidCraft's navigation.rs).
                self.camera.zoom_at(1.0 / f64::from(gesture.wheel_zoom_factor()), None);
            } else if gesture.pan != egui::Vec2::ZERO {
                // Latch the mode for the whole gesture. macOS scroll momentum can
                // keep delivering pan deltas after the Shift key-up; using the
                // current modifier per frame would turn the last part of an orbit
                // into a pivot-moving pan.
                let orbit = *self.trackpad_orbit.get_or_insert(gesture.shift);
                if orbit {
                    self.camera.orbit(
                        f64::from(gesture.pan.x) * f64::from(self.view.orbit_speed),
                        f64::from(gesture.pan.y) * f64::from(self.view.orbit_speed),
                    );
                } else {
                    self.camera.pan(
                        f64::from(gesture.pan.x) * f64::from(self.view.pan_speed),
                        f64::from(gesture.pan.y) * f64::from(self.view.pan_speed),
                        f64::from(rect.height()),
                    );
                }
            }
            if gesture.pan == egui::Vec2::ZERO {
                self.trackpad_orbit = None;
            }
            self.dirty = true;
        }
        if !gesture.has_navigation() {
            self.trackpad_orbit = None;
        }
        let nav_now_active = active_mouse_nav
            || active_gesture_nav
            || (!chrome_owned
                && ui.ctx().input(|input| {
                    input.pointer.middle_down()
                        || (input.pointer.secondary_down()
                            && self.secondary_click.max_distance_px >= RIGHT_CLICK_MAX_DRAG_PX)
                }));
        let camera_navigating =
            step_camera_nav_active(&mut self.last_camera_nav_at, nav_now_active, now_nav);
        if camera_navigating {
            // Disable 3D hover/selection immediately before GPU upload so rotating
            // never flashes stale or inter-frame hover highlights.
            self.hovered_edge = None;
            self.hovered_face = None;
            self.hovered_provenance_node = None;
            self.latest_hover_pick = None;
            self.hover_pick_in_flight = None;
            if !nav_now_active
                && let Some(last) = self.last_camera_nav_at
                && let Some(remaining) =
                    CAMERA_NAV_SETTLE.checked_sub(now_nav.saturating_duration_since(last))
            {
                ui.ctx().request_repaint_after(remaining);
            }
        }

        self.update_display_lod();
        if self.plan_pending() {
            // A staged plan swap needs another frame to prepare the next plan.
            ui.ctx().request_repaint();
        }
        self.sync_edit_ghost_theme();
        let size = [width.min(1400), height.min(1000)];
        if !self.gpu_active() && (self.dirty || self.texture.is_none() || self.last_size != size) {
            if self.display.is_some() {
                self.render_texture(ui.ctx(), size);
            }
            self.last_size = size;
            self.dirty = false;
        }

        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_edge_selection(&self.selected_edges, self.hovered_edge.as_deref());
            gpu.set_selected_bodies(&self.selected_bodies);
            let pixels_per_point = ui.ctx().pixels_per_point();
            let bounds = *gpu.bounds();
            let frame = gpu.frame(
                &self.camera,
                self.lens_shift,
                rect.width(),
                rect.height(),
                pixels_per_point,
                &bounds,
                {
                    let x = (backdrop_rect.min.x - rect.min.x) / rect.width().max(1.0);
                    let y = (backdrop_rect.min.y - rect.min.y) / rect.height().max(1.0);
                    let w = backdrop_rect.width() / rect.width().max(1.0);
                    let h = backdrop_rect.height() / rect.height().max(1.0);
                    // Clip the blur source to the glass panels: no outside geometry
                    // can bleed into them before it enters the panel.
                    [x, y, w, h]
                },
                {
                    let theme = crate::theme::get();
                    let panel_w_px = (backdrop_rect.width() * pixels_per_point).round().max(2.0);
                    let panel_h_px = (backdrop_rect.height() * pixels_per_point).round().max(2.0);
                    [
                        theme.backdrop_blur.clamp(0.0, 128.0),
                        pixels_per_point.max(1.0),
                        panel_w_px,
                        panel_h_px,
                    ]
                },
            );
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(rect, frame));
            if let Some(delay) = gpu.gi_repaint_delay() {
                if delay.is_zero() {
                    ui.ctx().request_repaint();
                } else {
                    ui.ctx().request_repaint_after(delay);
                }
            }
            if self.chrome_visible {
                self.axis_gizmo(ui, rect);
                // Top selection dock intentionally disabled for the inspector-driven
                // selection experiment. Keep `selection_dock` for a future opt-in.
                self.handle_selection_and_provenance(
                    ui,
                    rect,
                    response.clicked(),
                    if self.sketch_editing { None } else { secondary_click },
                    pointer_button_blocked,
                    camera_navigating,
                );
                self.draw_face_selection(ui, rect);
                self.draw_face_hover(ui, rect);
                self.draw_comparison_overlay(ui, rect);
                self.draw_datum_overlay(ui, rect);
                if !self.hide_sketch_wires {
                    self.draw_selected_curves_overlay(ui, rect);
                }
                // The feature-input edge field is a quiet guide; selected edges
                // are part of the GPU ribbon pass.
                if !self.gpu_active() {
                    self.draw_edit_ghost_edges(ui, rect);
                }
                self.draw_comparison_edges(ui, rect);
                self.draw_transform_gizmo(ui, rect);
                self.draw_datum_handle(ui, rect);
                self.draw_provenance_menu(ui, rect);
            }
            return;
        }

        if let Some(texture) = &self.texture {
            ui.painter().image(
                texture.id(),
                rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
        } else {
            ui.painter().text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Open a NodeCraft document to evaluate a mesh",
                egui::FontId::proportional(16.0),
                ui.visuals().weak_text_color(),
            );
        }
        if self.chrome_visible {
            self.axis_gizmo(ui, rect);
            // Top selection dock intentionally disabled; see inspector edit action.
            self.handle_selection_and_provenance(
                ui,
                rect,
                response.clicked(),
                if self.sketch_editing { None } else { secondary_click },
                pointer_button_blocked,
                camera_navigating,
            );
            self.draw_face_selection(ui, rect);
            self.draw_face_hover(ui, rect);
            self.draw_comparison_overlay(ui, rect);
            self.draw_datum_overlay(ui, rect);
            if !self.hide_sketch_wires {
                self.draw_selected_curves_overlay(ui, rect);
            }
            self.draw_edge_highlights(ui, rect);
            self.draw_comparison_edges(ui, rect);
            self.draw_transform_gizmo(ui, rect);
            self.draw_datum_handle(ui, rect);
            self.draw_provenance_menu(ui, rect);
        }
    }

    fn update_secondary_click(
        &mut self,
        ui: &egui::Ui,
        rect: egui::Rect,
        overlay: egui::Rect,
        blockers: &[egui::Rect],
    ) -> Option<egui::Pos2> {
        let (press, release, move_pos, pointer_gone, focused, secondary_down) = ui.input(|input| {
            let mut press = None;
            let mut release = None;
            let mut gone = false;
            for event in &input.events {
                match event {
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Secondary,
                        pressed: true,
                        ..
                    } => {
                        press = Some(*pos);
                    }
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Secondary,
                        pressed: false,
                        ..
                    } => {
                        release = Some(*pos);
                    }
                    egui::Event::PointerGone => gone = true,
                    _ => {}
                }
            }
            (
                press,
                release,
                input.pointer.interact_pos(),
                gone,
                input.focused,
                input.pointer.button_down(egui::PointerButton::Secondary),
            )
        });
        if let Some(pos) = press {
            let blocked = !rect.contains(pos)
                || overlay.contains(pos)
                || blockers.iter().any(|blocker| blocker.contains(pos))
                || self.chrome_contains_point(rect, pos)
                || self.provenance_popup_contains(pos);
            self.secondary_click.on_press(pos, blocked);
        }
        if secondary_down && let Some(pos) = move_pos {
            self.secondary_click.on_move(pos);
        }
        if let Some(pos) = release {
            return self.secondary_click.on_release(pos);
        }
        if pointer_gone || !focused {
            self.secondary_click.cancel();
        }
        None
    }

    fn handle_selection_and_provenance(
        &mut self,
        ui: &mut egui::Ui,
        viewport: egui::Rect,
        clicked: bool,
        secondary_click: Option<egui::Pos2>,
        blocked: bool,
        navigating: bool,
    ) {
        if self.sketch_editing {
            self.hovered_edge = None;
            self.hovered_face = None;
            self.hovered_provenance_node = None;
            self.latest_hover_pick = None;
            self.hover_pick_in_flight = None;
            self.pending_provenance_click = None;
            return;
        }
        match self.selection_mode {
            SelectionMode::Face => {
                self.hovered_edge = None;
                self.hovered_provenance_node = None;
                self.pick_face(ui, viewport, clicked && !navigating, blocked || navigating);
            }
            SelectionMode::Edge => {
                self.hovered_face = None;
                self.hovered_provenance_node = None;
                self.update_edge_selection(
                    ui,
                    viewport,
                    clicked && !navigating,
                    blocked || navigating,
                );
            }
            SelectionMode::Object => {
                self.update_provenance_pick(
                    ui,
                    viewport,
                    clicked,
                    secondary_click,
                    blocked,
                    navigating,
                );
            }
        }
    }

    fn open_provenance_menu(&mut self, pos: egui::Pos2, pick: ProvenancePick) {
        self.provenance_menu = Some(ProvenanceMenuState {
            pos,
            pick,
            hovered_node: None,
            open_submenu: None,
            submenu_closing_since: None,
            just_opened: true,
        });
        self.provenance_menu_rect = None;
        self.provenance_submenu_rect = None;
    }

    /// Normal-navigation hover highlighting, left-click reverse-lookup, and
    /// right-click provenance context menu trigger.
    fn update_provenance_pick(
        &mut self,
        ui: &mut egui::Ui,
        viewport: egui::Rect,
        clicked: bool,
        secondary_click: Option<egui::Pos2>,
        blocked: bool,
        navigating: bool,
    ) {
        let pointer = ui.ctx().pointer_hover_pos();
        let any_button_down = ui.ctx().input(|input| input.pointer.any_down());
        let pointer_valid = pointer.is_some_and(|pos| {
            viewport.contains(pos)
                && !self.dock_rect.is_some_and(|dock| dock.contains(pos))
                && !self.provenance_popup_contains(pos)
        });

        let left_click =
            clicked && !blocked && !navigating && pointer_valid && self.provenance_menu.is_none();
        let right_click = secondary_click.filter(|pos| {
            viewport.contains(*pos)
                && !self.dock_rect.is_some_and(|dock| dock.contains(*pos))
                && !self.provenance_popup_contains(*pos)
        });

        let allow_hover = !blocked
            && !navigating
            && !any_button_down
            && self.provenance_menu.is_none()
            && pointer_valid
            && !self.plans.is_empty();

        if !allow_hover {
            self.hover_pick_in_flight = None;
            if navigating {
                self.latest_hover_pick = None;
            }
        }

        if !allow_hover
            && !left_click
            && right_click.is_none()
            && self.pending_provenance_click.is_none()
        {
            // Keep the active 3D face/edge highlight visible while a stationary
            // primary or secondary click is pressed (before release) or while
            // the provenance menu is open, so clicking never flashes blank frames.
            let primary_click_in_progress = ui.ctx().input(|input| input.pointer.primary_down())
                && !navigating
                && !blocked
                && pointer_valid;
            let right_click_in_progress = self.secondary_click.press_origin.is_some()
                && !self.secondary_click.blocked
                && self.secondary_click.max_distance_px < RIGHT_CLICK_MAX_DRAG_PX;
            if self.provenance_menu.is_none()
                && !primary_click_in_progress
                && !right_click_in_progress
            {
                let changed = self.hovered_edge.take().is_some()
                    || self.hovered_face.take().is_some()
                    || self.hovered_provenance_node.take().is_some();
                if changed {
                    ui.ctx().request_repaint();
                }
            }
            return;
        }

        #[cfg(feature = "gpu-viewport")]
        if self.gpu_active() {
            use crate::gpu_pick::{
                PickKind, PickOutcome, accept_pick, decode_face_pick, is_face_pick, resolve_face_id,
            };
            const PROVENANCE_EDGE_RADIUS_PX: f32 = 4.5;
            let ppp = ui.ctx().pixels_per_point();
            let physical_at =
                |pos: egui::Pos2| [(pos.x - viewport.min.x) * ppp, (pos.y - viewport.min.y) * ppp];
            let (key, ghost_matrix) = self
                .gpu
                .as_ref()
                .map_or((0, None), |gpu| (gpu.pick_key(), gpu.ghost_edge_matrix()));

            if self.hover_pick_in_flight.is_some_and(|(_, inflight_key)| inflight_key != key) {
                self.hover_pick_in_flight = None;
            }

            let mut next_click = self.pending_provenance_click;
            let mut pending_id = next_click.map(|(id, _, _, _)| id);

            if let Some(gpu) = self.gpu.as_mut() {
                if let Some((_, pending_pos, pending_key, action)) = next_click
                    && pending_key != key
                {
                    let id = gpu.request_ghost_pick(
                        physical_at(pending_pos),
                        PROVENANCE_EDGE_RADIUS_PX * ppp,
                        true,
                        PickKind::EdgeOrFace,
                    );
                    next_click = Some((id, pending_pos, key, action));
                    pending_id = Some(id);
                }

                if let Some(pos) = right_click {
                    let id = gpu.request_ghost_pick(
                        physical_at(pos),
                        PROVENANCE_EDGE_RADIUS_PX * ppp,
                        true,
                        PickKind::EdgeOrFace,
                    );
                    next_click = Some((id, pos, key, ProvenanceClickAction::RightClick(pos)));
                    pending_id = Some(id);
                    self.latest_hover_pick = None;
                    self.hover_pick_in_flight = None;
                } else if left_click && let Some(pos) = pointer {
                    let id = gpu.request_ghost_pick(
                        physical_at(pos),
                        PROVENANCE_EDGE_RADIUS_PX * ppp,
                        true,
                        PickKind::EdgeOrFace,
                    );
                    next_click = Some((id, pos, key, ProvenanceClickAction::LeftClick));
                    pending_id = Some(id);
                    self.latest_hover_pick = None;
                    self.hover_pick_in_flight = None;
                } else if allow_hover
                    && next_click.is_none()
                    && let Some(pos) = pointer
                {
                    let physical = physical_at(pos);
                    let inputs = GpuPickInputs {
                        physical,
                        pick_key: key,
                        ghost_matrix,
                        preview_transform: self.preview_transform,
                        lens_shift: self.lens_shift,
                        camera: self.camera,
                    };
                    let moved = self.last_gpu_pick_inputs != Some(inputs);
                    if self.hover_pick_in_flight.is_none()
                        && (moved || self.latest_hover_pick.is_none())
                    {
                        self.last_gpu_pick_inputs = Some(inputs);
                        let id = gpu.request_ghost_pick(
                            physical,
                            PROVENANCE_EDGE_RADIUS_PX * ppp,
                            false,
                            PickKind::EdgeOrFace,
                        );
                        self.latest_hover_pick = Some(id);
                        self.hover_pick_in_flight = Some((id, key));
                    }
                }

                if let Some(result) = gpu.take_pick_result() {
                    let pick_data = gpu.pick_data();
                    match accept_pick(&result, key, pending_id) {
                        PickOutcome::Hover(index) => {
                            if self.hover_pick_in_flight.is_some_and(|(id, _)| id == result.id) {
                                self.hover_pick_in_flight = None;
                            }
                            if next_click.is_none()
                                && self.latest_hover_pick.is_none_or(|latest| result.id >= latest)
                                && allow_hover
                            {
                                let (next_edge, next_face, next_node) = if index == 0 {
                                    (None, None, None)
                                } else if is_face_pick(index) {
                                    let face_id = resolve_face_id(index);
                                    let node = decode_face_pick(index)
                                        .and_then(|(body, face)| {
                                            resolve_face_provenance(&self.plans, body, face)
                                        })
                                        .map(|pick| pick.primary_node);
                                    (None, face_id, node)
                                } else {
                                    let edge_id =
                                        crate::gpu_viewport::resolve_pick(&pick_data, index)
                                            .map(|(id, _)| id);
                                    let node = edge_id
                                        .as_deref()
                                        .and_then(|id| resolve_edge_provenance(&self.plans, id))
                                        .map(|pick| pick.primary_node);
                                    (edge_id, None, node)
                                };
                                if next_edge != self.hovered_edge
                                    || next_face != self.hovered_face
                                    || next_node != self.hovered_provenance_node
                                {
                                    self.hovered_edge = next_edge;
                                    self.hovered_face = next_face;
                                    self.hovered_provenance_node = next_node;
                                    ui.ctx().request_repaint();
                                }
                                // If the pointer already moved while this pick was in flight,
                                // immediately queue the next hover pick for the latest position.
                                if let Some(pos) = pointer {
                                    let physical = physical_at(pos);
                                    let inputs = GpuPickInputs {
                                        physical,
                                        pick_key: key,
                                        ghost_matrix,
                                        preview_transform: self.preview_transform,
                                        lens_shift: self.lens_shift,
                                        camera: self.camera,
                                    };
                                    if self.last_gpu_pick_inputs != Some(inputs) {
                                        self.last_gpu_pick_inputs = Some(inputs);
                                        let id = gpu.request_ghost_pick(
                                            physical,
                                            PROVENANCE_EDGE_RADIUS_PX * ppp,
                                            false,
                                            PickKind::EdgeOrFace,
                                        );
                                        self.latest_hover_pick = Some(id);
                                        self.hover_pick_in_flight = Some((id, key));
                                    }
                                }
                            }
                        }
                        PickOutcome::Commit(index) => {
                            let action = next_click.map(|(_, _, _, a)| a);
                            next_click = None;
                            let (picked_edge, picked_face, resolved) = if index == 0 {
                                (None, None, None)
                            } else if is_face_pick(index) {
                                let face_id = resolve_face_id(index);
                                let pick = decode_face_pick(index).and_then(|(body, face)| {
                                    resolve_face_provenance(&self.plans, body, face)
                                });
                                (None, face_id, pick)
                            } else {
                                let edge_id = crate::gpu_viewport::resolve_pick(&pick_data, index)
                                    .map(|(id, _)| id);
                                let pick = edge_id
                                    .as_deref()
                                    .and_then(|id| resolve_edge_provenance(&self.plans, id));
                                (edge_id, None, pick)
                            };
                            match (action, resolved) {
                                (Some(ProvenanceClickAction::LeftClick), Some(pick)) => {
                                    self.set_provenance_selection(picked_edge, picked_face);
                                    self.pending_provenance_pick = Some(pick);
                                    ui.ctx().request_repaint();
                                }
                                (Some(ProvenanceClickAction::LeftClick), None) => {
                                    self.clear_provenance_selection();
                                    self.pending_provenance_miss = true;
                                    ui.ctx().request_repaint();
                                }
                                (Some(ProvenanceClickAction::RightClick(pos)), Some(pick)) => {
                                    // Keep the right-clicked 3D face/edge highlighted while the menu is open.
                                    self.hovered_edge = picked_edge;
                                    self.hovered_face = picked_face;
                                    self.hovered_provenance_node = Some(pick.primary_node.clone());
                                    self.open_provenance_menu(pos, pick);
                                    ui.ctx().request_repaint();
                                }
                                (Some(ProvenanceClickAction::RightClick(_)), None) => {
                                    self.close_provenance_menu();
                                    ui.ctx().request_repaint();
                                }
                                _ => {}
                            }
                        }
                        PickOutcome::StaleCommit => {
                            if let Some((_, pending_pos, _, action)) = next_click {
                                let id = gpu.request_ghost_pick(
                                    physical_at(pending_pos),
                                    PROVENANCE_EDGE_RADIUS_PX * ppp,
                                    true,
                                    PickKind::EdgeOrFace,
                                );
                                next_click = Some((id, pending_pos, key, action));
                            }
                        }
                        PickOutcome::Ignore => {
                            if self.hover_pick_in_flight.is_some_and(|(id, _)| id == result.id) {
                                self.hover_pick_in_flight = None;
                            }
                        }
                    }
                }
            }

            self.pending_provenance_click = next_click;
            if self.pending_provenance_click.is_some()
                || self.gpu.as_ref().is_some_and(|gpu| gpu.pick_pending())
            {
                ui.ctx().request_repaint();
            }
            return;
        }

        // CPU fallback (headless tests or builds without gpu-viewport).
        let target_pos = right_click.or(pointer);
        let Some(pos) = target_pos else { return };
        let Some(display) = self.display.as_ref() else { return };
        let width = f64::from(viewport.width()).max(1.0);
        let height = f64::from(viewport.height()).max(1.0);
        let x = f64::from(pos.x - viewport.min.x) - f64::from(self.lens_shift[0]) * width * 0.5;
        let y = f64::from(pos.y - viewport.min.y) + f64::from(self.lens_shift[1]) * height * 0.5;
        let (origin, direction) = self.camera.ray(x, y, width, height);
        let plan_ids = self.plan_face_ids();
        let face_ids = plan_ids.as_deref().unwrap_or(display.face_ids.as_slice());
        let hit_face = raycast_face(&display.mesh, face_ids, origin, direction);
        let hit_pick = hit_face
            .as_deref()
            .and_then(parse_face_body_and_index)
            .and_then(|(body, face)| resolve_face_provenance(&self.plans, body, face));
        if allow_hover {
            let next_node = hit_pick.as_ref().map(|p| p.primary_node.clone());
            if hit_face != self.hovered_face || next_node != self.hovered_provenance_node {
                self.hovered_edge = None;
                self.hovered_face = hit_face.clone();
                self.hovered_provenance_node = next_node;
                ui.ctx().request_repaint();
            }
        }
        if let Some(pos) = right_click {
            if let Some(pick) = hit_pick {
                self.hovered_edge = None;
                self.hovered_face = hit_face;
                self.hovered_provenance_node = Some(pick.primary_node.clone());
                self.open_provenance_menu(pos, pick);
            } else {
                self.close_provenance_menu();
            }
            ui.ctx().request_repaint();
        } else if left_click {
            if let Some(pick) = hit_pick {
                self.set_provenance_selection(None, hit_face);
                self.pending_provenance_pick = Some(pick);
            } else {
                self.clear_provenance_selection();
                self.pending_provenance_miss = true;
            }
            ui.ctx().request_repaint();
        }
    }

    fn draw_provenance_menu(&mut self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(mut menu) = self.provenance_menu.take() else {
            self.provenance_menu_rect = None;
            self.provenance_submenu_rect = None;
            return;
        };

        let escape_pressed = ui.ctx().input(|input| input.key_pressed(egui::Key::Escape));
        if escape_pressed {
            self.provenance_menu_rect = None;
            self.provenance_submenu_rect = None;
            return;
        }

        let theme = crate::theme::get();
        let chevron_width = 22.0_f32;
        let has_any_split = menu.pick.trail.iter().any(|id| self.provenance_nodes.contains_key(id));
        let rows: Vec<&String> = menu.pick.trail.iter().rev().collect();
        let git_graph = build_provenance_git_graph(&rows, &self.provenance_nodes);
        const GIT_LANE_STEP: f32 = 9.0;
        let pipe_extra_w = (git_graph.lane_count.saturating_sub(1) as f32) * GIT_LANE_STEP;
        let max_label_w = menu
            .pick
            .trail
            .iter()
            .map(|node_id| {
                let label = self
                    .provenance_nodes
                    .get(node_id)
                    .map(|info| info.label.as_str())
                    .or_else(|| self.node_labels.get(node_id).map(String::as_str))
                    .unwrap_or(node_id.as_str());
                ui.painter()
                    .layout_no_wrap(
                        label.to_owned(),
                        egui::FontId::proportional(12.5),
                        egui::Color32::WHITE,
                    )
                    .size()
                    .x
            })
            .fold(0.0_f32, f32::max);
        let extra_w = if has_any_split {
            34.0 + pipe_extra_w + chevron_width + 6.0
        } else {
            34.0 + pipe_extra_w
        };
        let menu_width = (max_label_w + extra_w).clamp(150.0, 260.0);
        let sub_width = 212.0_f32;
        let est_height = 44.0 + (menu.pick.trail.len().max(1) as f32) * 28.0;
        let pos = egui::pos2(
            menu.pos.x.clamp(
                viewport.min.x + 8.0,
                (viewport.max.x - menu_width - 20.0).max(viewport.min.x + 8.0),
            ),
            menu.pos.y.clamp(
                viewport.min.y + 8.0,
                (viewport.max.y - est_height - 8.0).max(viewport.min.y + 8.0),
            ),
        );
        // Single source of truth for flyout side: when there isn't room on the
        // right, flip both the `[‹ |]` chevron and the flyout to the left edge
        // so the user slides straight from the chevron into the quick controls.
        let submenu_on_left = pos.x + menu_width + 18.0 + sub_width + 8.0 > viewport.max.x;

        let mut hovered_node: Option<String> = None;
        let mut clicked_node: Option<String> = None;
        let mut hovered_chevron: Option<(String, f32)> = None;
        let mut hovered_label_only: Option<String> = None;

        let frame = egui::Frame::popup(ui.style())
            .fill(egui::Color32::from_rgb(theme.popup[0], theme.popup[1], theme.popup[2]))
            .stroke(egui::Stroke::new(1.0, theme.color(theme.border)))
            .corner_radius(egui::CornerRadius::same(8))
            .inner_margin(egui::Margin::symmetric(6, 6))
            .shadow(egui::epaint::Shadow {
                offset: [0, 6],
                blur: 18,
                spread: 0,
                color: egui::Color32::from_black_alpha(96),
            });

        let area_response = egui::Area::new(egui::Id::new("viewport-provenance-menu"))
            .order(egui::Order::Foreground)
            .fixed_pos(pos)
            .interactable(true)
            .show(ui.ctx(), |ui| {
                frame.show(ui, |ui| {
                    ui.set_width(menu_width);

                    // Header row with picked kind badge.
                    ui.horizontal(|ui| {
                        let badge_bg = theme.with_alpha(theme.accent, 38);
                        let badge_fg = theme.color(theme.accent);
                        egui::Frame::NONE
                            .fill(badge_bg)
                            .corner_radius(egui::CornerRadius::same(4))
                            .inner_margin(egui::Margin::symmetric(6, 2))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(menu.pick.kind.badge_label())
                                        .size(10.5)
                                        .strong()
                                        .color(badge_fg),
                                );
                            });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new("Provenance")
                                    .size(11.0)
                                    .color(theme.color(theme.muted)),
                            );
                        });
                    });

                    let (sep_rect, _) =
                        ui.allocate_exact_size(egui::vec2(menu_width, 9.0), egui::Sense::hover());
                    let sep_y = sep_rect.center().y;
                    ui.painter().line_segment(
                        [egui::pos2(sep_rect.min.x, sep_y), egui::pos2(sep_rect.max.x, sep_y)],
                        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                    );

                    // Reverse evaluation order: latest at top -> earliest at bottom.
                    // Collect row geometry so we can paint the git-pipe rails across
                    // rows cleanly at the exact same position and spacing as the dots.
                    struct RowPaintMeta {
                        row_y: f32,
                        base_x: f32,
                        is_primary: bool,
                        is_highlighted: bool,
                        is_data: bool,
                    }
                    let mut row_metas: Vec<RowPaintMeta> = Vec::with_capacity(rows.len());

                    for (row_idx, node_id) in rows.iter().enumerate() {
                        let info = self.provenance_nodes.get(*node_id);
                        let label = info
                            .map(|n| n.label.as_str())
                            .or_else(|| self.node_labels.get(*node_id).map(String::as_str))
                            .unwrap_or(node_id.as_str());
                        let is_primary = *node_id == &menu.pick.primary_node;
                        let is_data = info
                            .is_some_and(|n| nodecraft_node_contract::is_data_node(&n.node_type));
                        let split = info.is_some();
                        let submenu_active =
                            menu.open_submenu.as_ref().is_some_and(|(id, _)| id == *node_id);

                        let (row_rect, _) = ui.allocate_exact_size(
                            egui::vec2(menu_width, 26.0),
                            egui::Sense::hover(),
                        );
                        // Expand hit-testing vertically by half the vertical item spacing so
                        // adjacent rows meet seamlessly with zero dead gap (preventing hover
                        // preview fallback to the main node when moving between items), while
                        // keeping `row_rect` unchanged for visual layout and highlight pills.
                        let hit_rect =
                            provenance_row_hit_rect(row_rect, ui.spacing().item_spacing.y);
                        let (label_rect, chevron_rect) = if split {
                            if submenu_on_left {
                                (
                                    egui::Rect::from_min_max(
                                        egui::pos2(row_rect.left() + chevron_width, row_rect.top()),
                                        row_rect.max,
                                    ),
                                    Some(egui::Rect::from_min_max(
                                        row_rect.min,
                                        egui::pos2(
                                            row_rect.left() + chevron_width,
                                            row_rect.bottom(),
                                        ),
                                    )),
                                )
                            } else {
                                (
                                    egui::Rect::from_min_max(
                                        row_rect.min,
                                        egui::pos2(
                                            row_rect.right() - chevron_width,
                                            row_rect.bottom(),
                                        ),
                                    ),
                                    Some(egui::Rect::from_min_max(
                                        egui::pos2(
                                            row_rect.right() - chevron_width,
                                            row_rect.top(),
                                        ),
                                        row_rect.max,
                                    )),
                                )
                            }
                        } else {
                            (row_rect, None)
                        };
                        let label_hit_rect = egui::Rect::from_min_max(
                            egui::pos2(label_rect.min.x, hit_rect.min.y),
                            egui::pos2(label_rect.max.x, hit_rect.max.y),
                        );
                        let chevron_hit_rect = chevron_rect.map(|rect| {
                            egui::Rect::from_min_max(
                                egui::pos2(rect.min.x, hit_rect.min.y),
                                egui::pos2(rect.max.x, hit_rect.max.y),
                            )
                        });
                        let label_resp = ui.interact(
                            label_hit_rect,
                            egui::Id::new(("provenance-row-label", *node_id)),
                            egui::Sense::click(),
                        );
                        let chevron_resp = chevron_hit_rect.map(|rect| {
                            ui.interact(
                                rect,
                                egui::Id::new(("provenance-row-chevron", *node_id)),
                                egui::Sense::click(),
                            )
                        });
                        let chevron_hovered = chevron_resp.as_ref().is_some_and(|r| r.hovered());
                        let row_hovered = label_resp.hovered() || chevron_hovered;

                        if row_hovered || submenu_active {
                            if row_hovered {
                                hovered_node = Some((*node_id).clone());
                                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            let fill = if submenu_active {
                                theme.with_alpha(theme.accent, 52)
                            } else {
                                theme.with_alpha(theme.accent, 36)
                            };
                            ui.painter().rect_filled(row_rect, egui::CornerRadius::same(5), fill);
                        }
                        if chevron_hovered || chevron_resp.as_ref().is_some_and(|r| r.clicked()) {
                            hovered_chevron = Some(((*node_id).clone(), row_rect.top()));
                        } else if label_resp.hovered() {
                            hovered_label_only = Some((*node_id).clone());
                        }

                        row_metas.push(RowPaintMeta {
                            row_y: row_rect.center().y,
                            base_x: label_rect.min.x + 10.0,
                            is_primary,
                            is_highlighted: is_primary || row_hovered || submenu_active,
                            is_data,
                        });
                        let _ = row_idx;

                        let text_color = if is_primary || row_hovered || submenu_active {
                            theme.color(theme.text)
                        } else {
                            theme.color(theme.muted)
                        };
                        ui.painter().text(
                            egui::pos2(label_rect.min.x + 22.0 + pipe_extra_w, row_rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            label,
                            egui::FontId::proportional(12.0),
                            text_color,
                        );

                        if let Some(chev_rect) = chevron_rect {
                            let sep_x =
                                if submenu_on_left { chev_rect.right() } else { chev_rect.left() };
                            ui.painter().line_segment(
                                [
                                    egui::pos2(sep_x, row_rect.top() + 5.0),
                                    egui::pos2(sep_x, row_rect.bottom() - 5.0),
                                ],
                                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 170)),
                            );
                            let chev_color = if chevron_hovered || submenu_active {
                                theme.color(theme.text)
                            } else {
                                theme.color(theme.muted)
                            };
                            ui.painter().text(
                                chev_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                if submenu_on_left { "‹" } else { "›" },
                                egui::FontId::proportional(16.0),
                                chev_color,
                            );
                        }

                        if label_resp.clicked() {
                            clicked_node = Some((*node_id).clone());
                        }
                    }

                    // Paint git-pipe rails behind the dots, then crisp node dots on top.
                    let rail_color = |lane: usize| -> egui::Color32 {
                        match lane % 3 {
                            0 => theme.with_alpha(theme.accent, 165),
                            1 => theme.with_alpha(theme.muted, 170),
                            _ => theme.with_alpha(theme.accent, 115),
                        }
                    };
                    for edge in &git_graph.edges {
                        let (Some(a), Some(b)) =
                            (row_metas.get(edge.from_row), row_metas.get(edge.to_row))
                        else {
                            continue;
                        };
                        let x0 = a.base_x + (edge.from_lane as f32) * GIT_LANE_STEP;
                        let x1 = b.base_x + (edge.to_lane as f32) * GIT_LANE_STEP;
                        let y0 = a.row_y;
                        let y1 = b.row_y;
                        let stroke =
                            egui::Stroke::new(1.4, rail_color(edge.from_lane.max(edge.to_lane)));
                        if edge.from_lane == edge.to_lane {
                            ui.painter()
                                .line_segment([egui::pos2(x0, y0), egui::pos2(x1, y1)], stroke);
                        } else {
                            // Smooth git-branch fork / merge curve: curves into the
                            // branch lane over one row, then runs straight vertically.
                            let bend_y = (y0 + 26.0).min(y1);
                            let mid_y = 0.5 * (y0 + bend_y);
                            ui.painter().add(egui::epaint::CubicBezierShape::from_points_stroke(
                                [
                                    egui::pos2(x0, y0),
                                    egui::pos2(x0, mid_y),
                                    egui::pos2(x1, mid_y),
                                    egui::pos2(x1, bend_y),
                                ],
                                false,
                                egui::Color32::TRANSPARENT,
                                stroke,
                            ));
                            if bend_y < y1 - 0.5 {
                                ui.painter().line_segment(
                                    [egui::pos2(x1, bend_y), egui::pos2(x1, y1)],
                                    stroke,
                                );
                            }
                        }
                    }
                    for (idx, meta) in row_metas.iter().enumerate() {
                        let lane = git_graph.row_lane.get(idx).copied().unwrap_or(0);
                        let center =
                            egui::pos2(meta.base_x + (lane as f32) * GIT_LANE_STEP, meta.row_y);
                        let dot_color = if meta.is_data {
                            egui::Color32::from_rgb(245, 158, 11)
                        } else if meta.is_primary {
                            theme.color(theme.accent)
                        } else if meta.is_highlighted {
                            theme.color(theme.text)
                        } else {
                            theme.with_alpha(theme.muted, 195)
                        };
                        let r = if meta.is_primary { 3.5 } else { 2.4 };
                        // Subtle dark knockout ring so the dot separates crisply from the rail.
                        ui.painter().circle_filled(center, r + 1.2, theme.color(theme.popup));
                        ui.painter().circle_filled(center, r, dot_color);
                    }
                });
            });

        let menu_rect = area_response.response.rect;
        self.chrome_blockers.push(menu_rect);

        const SUBMENU_FADE_OUT_SECS: f32 = 0.14;
        let chevron_was_hovered = hovered_chevron.is_some();
        let any_popup_open = egui::Popup::is_any_open(ui.ctx());
        let pointer_now = ui.ctx().pointer_hover_pos();
        let dragging_now = ui.ctx().input(|input| input.pointer.any_down());
        let in_prev_submenu = pointer_now.is_some_and(|p| {
            self.provenance_submenu_rect.is_some_and(|sub| {
                sub.contains(p)
                    || (sub.left() >= menu_rect.right()
                        && p.y >= sub.top() - 6.0
                        && p.y <= sub.bottom() + 6.0
                        && p.x >= menu_rect.right() - chevron_width - 8.0
                        && p.x <= sub.right() + 4.0)
                    || (sub.right() <= menu_rect.left()
                        && p.y >= sub.top() - 6.0
                        && p.y <= sub.bottom() + 6.0
                        && p.x >= sub.left() - 4.0
                        && p.x <= menu_rect.left() + chevron_width + 8.0)
            })
        });
        if let Some((node_id, row_top)) = hovered_chevron {
            menu.open_submenu = Some((node_id, row_top));
            menu.submenu_closing_since = None;
        } else if in_prev_submenu || dragging_now || any_popup_open {
            menu.submenu_closing_since = None;
        } else if hovered_label_only.is_some() && menu.open_submenu.is_some() {
            menu.submenu_closing_since.get_or_insert_with(std::time::Instant::now);
        }

        let submenu_opacity = if let Some(started) = menu.submenu_closing_since {
            let t = (started.elapsed().as_secs_f32() / SUBMENU_FADE_OUT_SECS).clamp(0.0, 1.0);
            if t >= 1.0 {
                menu.open_submenu = None;
                menu.submenu_closing_since = None;
                0.0
            } else {
                ui.ctx().request_repaint();
                (1.0 - t) * (1.0 - t)
            }
        } else {
            1.0
        };

        // Render the quick-controls flyout beside the active chevron row.
        let mut submenu_rect: Option<egui::Rect> = None;
        let mut submenu_hovered = false;
        if let Some((sub_node_id, row_top)) = menu.open_submenu.clone()
            && submenu_opacity > 0.01
            && let Some(info) = self.provenance_nodes.get(&sub_node_id).cloned()
        {
            let is_parameters = nodecraft_node_contract::is_parameters_node(&info.node_type);
            let param_keys = if is_parameters {
                related_parameter_keys(&info, &menu.pick.trail)
            } else {
                Vec::new()
            };
            let total_param_count = if is_parameters {
                nodecraft_engine::data_eval::parameters_output_ports(&info.values).len()
            } else {
                0
            };
            let quick_fields = if is_parameters {
                Vec::new()
            } else {
                nodecraft_node_contract::quick_fields_for(&info.node_type, &info.values)
            };
            let row_count =
                if is_parameters { param_keys.len().max(1) } else { quick_fields.len().max(1) };
            let est_sub_h = 46.0 + (row_count as f32) * 28.0;
            let sub_x = if submenu_on_left {
                (menu_rect.left() - sub_width - 6.0).max(viewport.min.x + 8.0)
            } else {
                menu_rect.right() + 6.0
            };
            let sub_y = (row_top - 6.0).clamp(
                viewport.min.y + 8.0,
                (viewport.max.y - est_sub_h - 8.0).max(viewport.min.y + 8.0),
            );

            let sub_area = egui::Area::new(egui::Id::new("viewport-provenance-submenu"))
                .order(egui::Order::Foreground)
                .fixed_pos(egui::pos2(sub_x, sub_y))
                .interactable(true)
                .show(ui.ctx(), |ui| {
                    ui.multiply_opacity(submenu_opacity);
                    frame.show(ui, |ui| {
                        ui.set_width(sub_width);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(&info.label)
                                    .size(11.5)
                                    .strong()
                                    .color(theme.color(theme.text)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if is_parameters && total_param_count > 0 {
                                        let badge = if param_keys.len() < total_param_count {
                                            format!("{}/{}", param_keys.len(), total_param_count)
                                        } else {
                                            format!("{}", param_keys.len())
                                        };
                                        ui.label(
                                            egui::RichText::new(badge)
                                                .size(10.5)
                                                .color(theme.color(theme.muted)),
                                        );
                                    } else if nodecraft_node_contract::supports_suppress(
                                        &info.node_type,
                                    ) {
                                        let sup_label =
                                            if info.suppressed { "Unsuppress" } else { "Suppress" };
                                        let sup_btn = egui::Button::new(
                                            egui::RichText::new(sup_label).size(10.5).color(
                                                if info.suppressed {
                                                    theme.color(theme.accent)
                                                } else {
                                                    theme.color(theme.muted)
                                                },
                                            ),
                                        )
                                        .fill(if info.suppressed {
                                            theme.with_alpha(theme.accent, 36)
                                        } else {
                                            theme.with_alpha(theme.control, 180)
                                        })
                                        .corner_radius(egui::CornerRadius::same(4));
                                        if ui.add(sup_btn).clicked() {
                                            // Suppressing a node can shift body indices in `plans`;
                                            // clear the old 3D face/edge index so the highlight
                                            // never jumps onto a different body.
                                            self.hovered_edge = None;
                                            self.hovered_face = None;
                                            self.selected_edges.clear();
                                            self.selected_faces.clear();
                                            self.pending_provenance_quick_actions.push(
                                                ProvenanceQuickAction::ToggleSuppressed {
                                                    node_id: sub_node_id.clone(),
                                                },
                                            );
                                        }
                                    }
                                },
                            );
                        });

                        let (sep_rect, _) = ui.allocate_exact_size(
                            egui::vec2(sub_width, 9.0),
                            egui::Sense::hover(),
                        );
                        let sep_y = sep_rect.center().y;
                        ui.painter().line_segment(
                            [
                                egui::pos2(sep_rect.min.x, sep_y),
                                egui::pos2(sep_rect.max.x, sep_y),
                            ],
                            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                        );

                        if is_parameters {
                            let mut entries = info
                                .values
                                .get("entries")
                                .and_then(serde_json::Value::as_object)
                                .cloned()
                                .unwrap_or_else(
                                    nodecraft_engine::data_eval::default_parameters_entries,
                                );
                            let meta = info.values.get("meta").and_then(serde_json::Value::as_object);
                            let mut entries_dirty = false;
                            if param_keys.is_empty() {
                                ui.label(
                                    egui::RichText::new("No related parameters")
                                        .size(11.0)
                                        .color(theme.color(theme.muted)),
                                );
                            } else {
                                for key in &param_keys {
                                    let Some(val) = entries.get_mut(key) else {
                                        continue;
                                    };
                                    let key_meta = meta
                                        .and_then(|m| m.get(key))
                                        .and_then(serde_json::Value::as_object);
                                    let is_int = key_meta
                                        .and_then(|m| m.get("kind"))
                                        .and_then(serde_json::Value::as_str)
                                        == Some("int");
                                    let min_bound = key_meta
                                        .and_then(|m| m.get("min"))
                                        .and_then(serde_json::Value::as_f64);
                                    let max_bound = key_meta
                                        .and_then(|m| m.get("max"))
                                        .and_then(serde_json::Value::as_f64);
                                    ui.horizontal(|ui| {
                                        ui.set_min_height(24.0);
                                        ui.label(
                                            egui::RichText::new(key)
                                                .size(11.5)
                                                .color(theme.color(theme.muted)),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| match val {
                                                serde_json::Value::Number(num) => {
                                                    let mut v = num.as_f64().unwrap_or(0.0);
                                                    let lo = min_bound.unwrap_or(-1.0e6);
                                                    let hi = max_bound.unwrap_or(1.0e6);
                                                    let speed = if is_int { 1.0 } else { 0.5 };
                                                    let decimals = if is_int { 0 } else { 2 };
                                                    let mut drag = egui::DragValue::new(&mut v)
                                                        .range(lo..=hi)
                                                        .speed(speed);
                                                    if is_int {
                                                        drag = drag.max_decimals(0);
                                                    }
                                                    let mut resp =
                                                        ui.add_sized([88.0, 20.0], drag);
                                                    crate::widgets::locked_number_drag(
                                                        ui,
                                                        &mut resp,
                                                        &mut v,
                                                        speed,
                                                        decimals,
                                                        Some(lo),
                                                        Some(hi),
                                                    );
                                                    if resp.changed() {
                                                        let clamped = v.clamp(lo, hi);
                                                        if is_int {
                                                            *val = serde_json::json!(
                                                                clamped.round() as i64
                                                            );
                                                        } else {
                                                            *val = serde_json::json!(clamped);
                                                        }
                                                        entries_dirty = true;
                                                    }
                                                }
                                                serde_json::Value::Bool(b) => {
                                                    if crate::widgets::switch(ui, b).changed() {
                                                        entries_dirty = true;
                                                    }
                                                }
                                                serde_json::Value::String(s) => {
                                                    if ui
                                                        .add_sized(
                                                            [96.0, 20.0],
                                                            egui::TextEdit::singleline(s),
                                                        )
                                                        .changed()
                                                    {
                                                        entries_dirty = true;
                                                    }
                                                }
                                                serde_json::Value::Array(items) => {
                                                    ui.label(
                                                        egui::RichText::new(format!(
                                                            "[{} items]",
                                                            items.len()
                                                        ))
                                                        .size(11.0)
                                                        .color(theme.color(theme.muted)),
                                                    );
                                                }
                                                _ => {
                                                    ui.label(
                                                        egui::RichText::new(val.to_string())
                                                            .size(11.0)
                                                            .color(theme.color(theme.muted)),
                                                    );
                                                }
                                            },
                                        );
                                    });
                                }
                            }
                            if entries_dirty {
                                self.pending_provenance_quick_actions.push(
                                    ProvenanceQuickAction::SetValue {
                                        node_id: sub_node_id.clone(),
                                        field: "entries".to_owned(),
                                        value: serde_json::Value::Object(entries),
                                    },
                                );
                            }
                        } else if quick_fields.is_empty() {
                            ui.label(
                                egui::RichText::new("No quick parameters")
                                    .size(11.0)
                                    .color(theme.color(theme.muted)),
                            );
                        } else {
                            for spec in quick_fields {
                                ui.horizontal(|ui| {
                                    ui.set_min_height(24.0);
                                    ui.label(
                                        egui::RichText::new(spec.label)
                                            .size(11.5)
                                            .color(theme.color(theme.muted)),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| match spec.kind {
                                            nodecraft_node_contract::FieldKind::Number {
                                                min,
                                                max,
                                                step,
                                                kind,
                                            } => {
                                                let mut value =
                                                    nodecraft_node_contract::resolve_number(
                                                        &info.node_type,
                                                        &info.values,
                                                        spec.key,
                                                    )
                                                    .unwrap_or(0.0);
                                                let lo = min.unwrap_or(-1.0e6);
                                                let hi = max.unwrap_or(1.0e6);
                                                let suffix = match kind {
                                                    nodecraft_node_contract::NumberKind::Length => {
                                                        " mm"
                                                    }
                                                    nodecraft_node_contract::NumberKind::Angle => {
                                                        "°"
                                                    }
                                                    nodecraft_node_contract::NumberKind::Unitless => {
                                                        ""
                                                    }
                                                };
                                                let speed = (step * 0.25).max(0.05);
                                                let drag = egui::DragValue::new(&mut value)
                                                    .range(lo..=hi)
                                                    .speed(speed)
                                                    .suffix(suffix);
                                                let mut resp = ui.add_sized([88.0, 20.0], drag);
                                                crate::widgets::locked_number_drag(
                                                    ui,
                                                    &mut resp,
                                                    &mut value,
                                                    speed,
                                                    2,
                                                    Some(lo),
                                                    Some(hi),
                                                );
                                                if resp.changed() {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(value),
                                                        },
                                                    );
                                                }
                                            }
                                            nodecraft_node_contract::FieldKind::Switch => {
                                                let mut checked =
                                                    nodecraft_node_contract::resolve_bool(
                                                        &info.node_type,
                                                        &info.values,
                                                        spec.key,
                                                    )
                                                    .unwrap_or(false);
                                                if crate::widgets::switch(ui, &mut checked)
                                                    .changed()
                                                {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(checked),
                                                        },
                                                    );
                                                }
                                            }
                                            nodecraft_node_contract::FieldKind::Choice(options) => {
                                                let current =
                                                    nodecraft_node_contract::resolve_choice(
                                                        &info.node_type,
                                                        &info.values,
                                                        spec.key,
                                                    )
                                                    .map(std::borrow::Cow::into_owned)
                                                    .unwrap_or_default();
                                                let current_label = options
                                                    .iter()
                                                    .find(|(k, _)| *k == current)
                                                    .map(|(_, l)| *l)
                                                    .unwrap_or(current.as_str());
                                                crate::widgets::choice_dropdown(
                                                    ui,
                                                    (
                                                        "provenance-quick-choice",
                                                        &sub_node_id,
                                                        spec.key,
                                                    ),
                                                    current_label,
                                                    102.0,
                                                    options.len(),
                                                    |ui| {
                                                        for (opt_key, opt_label) in options {
                                                            if ui
                                                                .selectable_label(
                                                                    *opt_key == current,
                                                                    *opt_label,
                                                                )
                                                                .clicked()
                                                            {
                                                                self.pending_provenance_quick_actions
                                                                    .push(
                                                                        ProvenanceQuickAction::SetValue {
                                                                            node_id: sub_node_id
                                                                                .clone(),
                                                                            field: spec
                                                                                .key
                                                                                .to_owned(),
                                                                            value: serde_json::json!(
                                                                                opt_key
                                                                            ),
                                                                        },
                                                                    );
                                                            }
                                                        }
                                                    },
                                                );
                                            }
                                            nodecraft_node_contract::FieldKind::Vec2 {
                                                step,
                                                ..
                                            } => {
                                                let mut v = nodecraft_node_contract::resolve_vec2(
                                                    &info.node_type,
                                                    &info.values,
                                                    spec.key,
                                                )
                                                .unwrap_or([0.0, 0.0]);
                                                let mut dirty = false;
                                                for i in (0..2).rev() {
                                                    if ui
                                                        .add(
                                                            egui::DragValue::new(&mut v[i])
                                                                .speed(step)
                                                                .max_decimals(2),
                                                        )
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                                if dirty {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(v),
                                                        },
                                                    );
                                                }
                                            }
                                            nodecraft_node_contract::FieldKind::Vec3 {
                                                step,
                                                ..
                                            } => {
                                                let mut v = nodecraft_node_contract::resolve_vec3(
                                                    &info.node_type,
                                                    &info.values,
                                                    spec.key,
                                                )
                                                .unwrap_or([0.0, 0.0, 0.0]);
                                                let mut dirty = false;
                                                for i in (0..3).rev() {
                                                    if ui
                                                        .add(
                                                            egui::DragValue::new(&mut v[i])
                                                                .speed(step)
                                                                .max_decimals(2),
                                                        )
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                                if dirty {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(v),
                                                        },
                                                    );
                                                }
                                            }
                                            nodecraft_node_contract::FieldKind::Quat { step } => {
                                                let q = nodecraft_node_contract::resolve_quat(
                                                    &info.node_type,
                                                    &info.values,
                                                    spec.key,
                                                )
                                                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                                                let mut euler =
                                                    nodecraft_node_contract::quat_to_euler_deg(q);
                                                let mut dirty = false;
                                                for i in (0..3).rev() {
                                                    if ui
                                                        .add(
                                                            egui::DragValue::new(&mut euler[i])
                                                                .speed(step)
                                                                .suffix("°")
                                                                .max_decimals(1),
                                                        )
                                                        .changed()
                                                    {
                                                        dirty = true;
                                                    }
                                                }
                                                if dirty {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(
                                                                nodecraft_node_contract::euler_deg_to_quat(
                                                                    euler
                                                                )
                                                            ),
                                                        },
                                                    );
                                                }
                                            }
                                            nodecraft_node_contract::FieldKind::Text => {
                                                let mut text =
                                                    nodecraft_node_contract::resolve_text(
                                                        &info.node_type,
                                                        &info.values,
                                                        spec.key,
                                                    )
                                                    .map(std::borrow::Cow::into_owned)
                                                    .unwrap_or_default();
                                                if ui
                                                    .add_sized(
                                                        [96.0, 20.0],
                                                        egui::TextEdit::singleline(&mut text),
                                                    )
                                                    .changed()
                                                {
                                                    self.pending_provenance_quick_actions.push(
                                                        ProvenanceQuickAction::SetValue {
                                                            node_id: sub_node_id.clone(),
                                                            field: spec.key.to_owned(),
                                                            value: serde_json::json!(text),
                                                        },
                                                    );
                                                }
                                            }
                                        },
                                    );
                                });
                            }
                        }
                    });
                });
            let rect = sub_area.response.rect;
            submenu_rect = Some(rect);
            self.chrome_blockers.push(rect);
            if ui.ctx().pointer_hover_pos().is_some_and(|p| rect.contains(p)) {
                submenu_hovered = true;
                hovered_node = Some(sub_node_id);
            }
        }

        if let Some(node_id) = clicked_node {
            self.set_provenance_selection(self.hovered_edge.clone(), self.hovered_face.clone());
            self.pending_provenance_menu_action = Some(node_id);
            self.provenance_menu_rect = None;
            self.provenance_submenu_rect = None;
            ui.ctx().request_repaint();
            return;
        }

        let any_popup_open = egui::Popup::is_any_open(ui.ctx());
        let clicked_outside = !menu.just_opened
            && !any_popup_open
            && ui.ctx().input(|input| {
                input.events.iter().any(|event| {
                    matches!(
                        event,
                        egui::Event::PointerButton { pos, pressed: true, .. }
                            if !menu_rect.contains(*pos)
                                && !submenu_rect.is_some_and(|r| r.contains(*pos))
                    )
                })
            });
        if clicked_outside {
            self.provenance_menu_rect = None;
            self.provenance_submenu_rect = None;
            ui.ctx().request_repaint();
            return;
        }

        // Hide the quick-controls flyout with a smooth fade when the pointer
        // moves away from the `[›]` chevron, the flyout itself, and the bridge
        // between them (unless a control drag or ComboBox popup is active).
        if menu.open_submenu.is_some() && !chevron_was_hovered && !any_popup_open {
            let in_submenu_or_bridge = pointer_now.is_some_and(|p| {
                submenu_rect.is_some_and(|sub| {
                    sub.contains(p)
                        || (sub.left() >= menu_rect.right()
                            && p.y >= sub.top() - 6.0
                            && p.y <= sub.bottom() + 6.0
                            && p.x >= menu_rect.right() - chevron_width - 8.0
                            && p.x <= sub.right() + 4.0)
                        || (sub.right() <= menu_rect.left()
                            && p.y >= sub.top() - 6.0
                            && p.y <= sub.bottom() + 6.0
                            && p.x >= sub.left() - 4.0
                            && p.x <= menu_rect.left() + chevron_width + 8.0)
                })
            });
            if !dragging_now && !in_submenu_or_bridge {
                menu.submenu_closing_since.get_or_insert_with(std::time::Instant::now);
                ui.ctx().request_repaint();
            } else if in_submenu_or_bridge || dragging_now {
                menu.submenu_closing_since = None;
            }
        }

        menu.just_opened = false;
        let effective_hover = hovered_node.or_else(|| {
            if submenu_hovered {
                menu.open_submenu.as_ref().map(|(id, _)| id.clone())
            } else {
                None
            }
        });
        if menu.hovered_node != effective_hover {
            menu.hovered_node = effective_hover;
            ui.ctx().request_repaint();
        }
        self.provenance_menu_rect = Some(menu_rect);
        self.provenance_submenu_rect = submenu_rect;
        self.provenance_menu = Some(menu);
    }

    /// Update the hovered edge and toggle the selected edge on click.
    fn update_edge_selection(
        &mut self,
        ui: &mut egui::Ui,
        viewport: egui::Rect,
        clicked: bool,
        blocked: bool,
    ) {
        let pointer = ui.ctx().pointer_hover_pos();
        if blocked
            || self.dock_rect.is_some_and(|dock| pointer.is_some_and(|pos| dock.contains(pos)))
            || !pointer.is_some_and(|pos| viewport.contains(pos))
            || self.selection_mode != SelectionMode::Edge
        {
            if self.hovered_edge.take().is_some() {
                ui.ctx().request_repaint();
            }
            return;
        }
        let Some(pointer) = pointer else { return };
        #[cfg(feature = "gpu-viewport")]
        if self.gpu_active() && self.edge_picking_enabled {
            use crate::gpu_pick::{
                EdgeClickAction, PickKind, PickOutcome, accept_pick, edge_click_action,
                resolve_face_id,
            };
            let ppp = ui.ctx().pixels_per_point();
            let physical = [(pointer.x - viewport.min.x) * ppp, (pointer.y - viewport.min.y) * ppp];
            let physical_at = |pointer: egui::Pos2| {
                [(pointer.x - viewport.min.x) * ppp, (pointer.y - viewport.min.y) * ppp]
            };
            let (key, ghost_matrix) = self
                .gpu
                .as_ref()
                .map_or((0, None), |gpu| (gpu.pick_key(), gpu.ghost_edge_matrix()));
            let inputs = GpuPickInputs {
                physical,
                pick_key: key,
                ghost_matrix,
                preview_transform: self.preview_transform,
                lens_shift: self.lens_shift,
                camera: self.camera,
            };
            let moved = self.last_gpu_pick_inputs != Some(inputs);
            self.last_gpu_pick_inputs = Some(inputs);
            let mut next_click = self.pending_gpu_pick;
            let mut next_empty = self.pending_face_empty;
            let mut pending_click = next_click.map(|(id, _, _)| id);
            let mut pending_empty = next_empty.map(|(id, _, _)| id);
            let mut outcome = PickOutcome::Ignore;
            if let Some(gpu) = self.gpu.as_mut() {
                // A display/ghost change bumps the pick key and drops the old
                // request. Re-ask for the still-wanted click at its own pointer
                // so it can resolve from the current scene.
                if let Some((_, pending_pointer, pending_key)) = next_click
                    && pending_key != key
                {
                    let physical = physical_at(pending_pointer);
                    let id = gpu.request_ghost_pick(physical, 7.0 * ppp, true, PickKind::Edges);
                    next_click = Some((id, pending_pointer, key));
                    pending_click = Some(id);
                }
                if let Some((_, pending_pointer, pending_key)) = next_empty
                    && pending_key != key
                {
                    let physical = physical_at(pending_pointer);
                    let id = gpu.request_ghost_pick(
                        physical,
                        crate::gpu_pick::FACE_PICK_RADIUS_PX * ppp,
                        true,
                        PickKind::Faces,
                    );
                    next_empty = Some((id, pending_pointer, key));
                    pending_empty = Some(id);
                }
                if clicked {
                    let id = gpu.request_ghost_pick(physical, 7.0 * ppp, true, PickKind::Edges);
                    next_click = Some((id, pointer, key));
                    pending_click = Some(id);
                    // A new click supersedes an unfinished empty check.
                    next_empty = None;
                    pending_empty = None;
                    self.latest_hover_pick = None;
                    self.hover_pick_in_flight = None;
                } else if self.pending_gpu_pick.is_none()
                    && self.pending_face_empty.is_none()
                    && (moved || self.latest_hover_pick.is_none())
                {
                    let id = gpu.request_ghost_pick(physical, 7.0 * ppp, false, PickKind::Edges);
                    self.latest_hover_pick = Some(id);
                }
                if let Some(result) = gpu.take_pick_result() {
                    if pending_empty == Some(result.id) && result.commit {
                        // The edge pick found nothing; item 2's face pass says
                        // whether the click was on the body at all.
                        next_empty = None;
                        if resolve_face_id(result.index).is_none() {
                            self.selection_miss = true;
                        }
                        ui.ctx().request_repaint();
                    } else {
                        let click_pointer = next_click.map_or(pointer, |(_, pointer, _)| pointer);
                        outcome = accept_pick(&result, key, pending_click);
                        match outcome {
                            PickOutcome::Hover(index) => {
                                if self.pending_gpu_pick.is_none()
                                    && self.pending_face_empty.is_none()
                                    && Some(result.id) == self.latest_hover_pick
                                {
                                    let id =
                                        crate::gpu_viewport::resolve_pick(&gpu.pick_data(), index)
                                            .map(|(id, _)| id);
                                    if id != self.hovered_edge {
                                        self.hovered_edge = id;
                                        ui.ctx().request_repaint();
                                    }
                                }
                            }
                            PickOutcome::Commit(index) => {
                                next_click = None;
                                match edge_click_action(outcome, index) {
                                    EdgeClickAction::Apply(index) => {
                                        if let Some((edge_id, center)) =
                                            crate::gpu_viewport::resolve_pick(
                                                &gpu.pick_data(),
                                                index,
                                            )
                                        {
                                            if !self.selected_edges.remove(&edge_id) {
                                                self.selected_edges.insert(edge_id.clone());
                                            }
                                            self.edge_picks.push(EdgePick { id: edge_id, center });
                                            ui.ctx().request_repaint();
                                        }
                                    }
                                    EdgeClickAction::CheckBody => {
                                        // Item 2's face pass answers whether the
                                        // click was on the body at all.
                                        let physical = physical_at(click_pointer);
                                        let id = gpu.request_ghost_pick(
                                            physical,
                                            crate::gpu_pick::FACE_PICK_RADIUS_PX * ppp,
                                            true,
                                            PickKind::Faces,
                                        );
                                        next_empty = Some((id, click_pointer, key));
                                    }
                                    EdgeClickAction::Retry | EdgeClickAction::Ignore => {}
                                }
                            }
                            PickOutcome::StaleCommit => {
                                // The pick scene changed under the click. Ask
                                // again for the current scene; the click still
                                // resolves from its own GPU pass.
                                let physical = physical_at(click_pointer);
                                let id = gpu.request_ghost_pick(
                                    physical,
                                    7.0 * ppp,
                                    true,
                                    PickKind::Edges,
                                );
                                next_click = Some((id, click_pointer, key));
                            }
                            PickOutcome::Ignore => {}
                        }
                    }
                }
            }
            self.pending_gpu_pick = next_click;
            self.pending_face_empty = next_empty;
            if std::env::var_os("NODECRAFT_TIMELINE").is_some()
                && matches!(outcome, PickOutcome::Hover(_) | PickOutcome::Commit(_))
            {
                eprintln!("[pick] edge={:?}", self.hovered_edge);
            }
            if self.pending_gpu_pick.is_some()
                || self.pending_face_empty.is_some()
                || self.gpu.as_ref().is_some_and(|gpu| gpu.pick_pending())
            {
                ui.ctx().request_repaint();
            }
            return;
        }
        #[cfg(not(feature = "gpu-viewport"))]
        {
            self.pending_gpu_pick = None;
            self.pending_face_empty = None;
            let nearest = self.nearest_edge(pointer, viewport, 7.0);
            let nearest_id = nearest.as_ref().map(|(id, _)| id.clone());
            if nearest_id != self.hovered_edge {
                self.hovered_edge = nearest_id;
                ui.ctx().request_repaint();
            }
            if clicked {
                let Some((edge_id, center)) = nearest else {
                    if !self.pointer_hits_body(pointer, viewport) {
                        self.selection_miss = true;
                        ui.ctx().request_repaint();
                    }
                    return;
                };
                if !self.selected_edges.remove(&edge_id) {
                    self.selected_edges.insert(edge_id.clone());
                }
                self.edge_picks.push(EdgePick { id: edge_id, center });
                ui.ctx().request_repaint();
            }
        }
    }

    #[cfg(not(feature = "gpu-viewport"))]
    fn apply_edge_click(
        &mut self,
        nearest: Option<(String, [f64; 3])>,
        pointer: egui::Pos2,
        viewport: egui::Rect,
        ui: &mut egui::Ui,
    ) {
        let Some((edge_id, center)) = nearest else {
            if !self.pointer_hits_body(pointer, viewport) {
                self.selection_miss = true;
                ui.ctx().request_repaint();
            }
            return;
        };
        if !self.selected_edges.remove(&edge_id) {
            self.selected_edges.insert(edge_id.clone());
        }
        self.edge_picks.push(EdgePick { id: edge_id, center });
        ui.ctx().request_repaint();
    }

    #[cfg(not(feature = "gpu-viewport"))]
    fn nearest_edge(
        &self,
        pointer: egui::Pos2,
        viewport: egui::Rect,
        threshold: f32,
    ) -> Option<(String, [f64; 3])> {
        if !self.edge_picking_enabled {
            return None;
        }
        let display = self.display.as_ref()?;
        let mut best = threshold * threshold;
        let mut nearest = None;
        if !self.picking_input_ghost_only() {
            for edge in &display.edges {
                // Preview treatment edges have no exact BRep id and cannot be used as
                // feature selections.
                if edge.id.starts_with("preview-edge:") {
                    continue;
                }
                let points: Vec<egui::Pos2> = edge
                    .points
                    .iter()
                    .filter_map(|point| self.project_to_viewport(*point, viewport))
                    .collect();
                for pair in points.windows(2) {
                    let distance = distance_to_segment(pointer, pair[0], pair[1]);
                    if distance <= best {
                        best = distance;
                        nearest = Some((edge.id.clone(), edge.midpoint));
                    }
                }
            }
        }
        // While editing a feature, the pickable layer is the transparent input
        // ghost, not the downstream breakpoint base. Its ids/centres are in the
        // feature's own frame, so they can be stored without inverse mapping.
        if self.edit_ghost_transform.is_some() {
            for edge in &self.edit_ghost_edges {
                if edge.id.starts_with("preview-edge:") {
                    continue;
                }
                let points: Vec<egui::Pos2> = edge
                    .points
                    .iter()
                    .filter_map(|point| self.project_to_viewport_ghost(*point, viewport))
                    .collect();
                for pair in points.windows(2) {
                    let distance = distance_to_segment(pointer, pair[0], pair[1]);
                    if distance <= best {
                        best = distance;
                        nearest = Some((edge.id.clone(), edge.midpoint));
                    }
                }
            }
        }
        nearest
    }

    /// Project an overlay point through the same camera and preview transform
    /// as the shaded solid, so mesh-derived overlays cannot drift from it.
    fn project_to_viewport(
        &self,
        point: solidcore_record::Vec3,
        viewport: egui::Rect,
    ) -> Option<egui::Pos2> {
        let display = self.display.as_ref()?;
        let width = f64::from(viewport.width()).max(1.0);
        let height = f64::from(viewport.height()).max(1.0);
        let point = self.preview_transform.map_or(point, |matrix| {
            let m = matrix.map(|column| column.map(f64::from));
            solidcore_record::Vec3::new(
                m[0][0] * point.x + m[1][0] * point.y + m[2][0] * point.z + m[3][0],
                m[0][1] * point.x + m[1][1] * point.y + m[2][1] * point.z + m[3][1],
                m[0][2] * point.x + m[1][2] * point.y + m[2][2] * point.z + m[3][2],
            )
        });
        let (x, y, _) = self.camera.to_screen(point, width, height, display.radius)?;
        Some(egui::pos2(
            viewport.min.x + x as f32 + self.lens_shift[0] * viewport.width() * 0.5,
            viewport.min.y + y as f32 - self.lens_shift[1] * viewport.height() * 0.5,
        ))
    }

    /// Paint every display triangle whose face id matches in a single batched
    /// `egui::Mesh` (projecting each vertex once per face). Hover and committed
    /// selection use this one projection/fill path, so a selected face cannot
    /// highlight at a different place than the face under the pointer.
    fn draw_face_ids(
        &self,
        ui: &mut egui::Ui,
        viewport: egui::Rect,
        colour: egui::Color32,
        matches: impl Fn(&str) -> bool,
    ) {
        let painter = ui.painter().with_clip_rect(viewport);
        let mut mesh = egui::Mesh::default();
        if !self.plans.is_empty() {
            let multiple = self.plans.len() > 1;
            let mut projected: Vec<Option<u32>> = Vec::new();
            for (body_idx, instance) in self.plans.iter().enumerate() {
                let matrix = instance.placement.matrix();
                for face in &instance.plan.faces {
                    let id = if multiple {
                        format!("body:{body_idx}:face:{}", face.face)
                    } else {
                        format!("face:{}", face.face)
                    };
                    if !matches(&id) {
                        continue;
                    }
                    projected.clear();
                    projected.reserve(face.positions.len());
                    for p in &face.positions {
                        let w = matrix.apply_point([p.x, p.y, p.z]);
                        let world = solidcore_record::Vec3::new(w[0], w[1], w[2]);
                        let slot = self.project_to_viewport(world, viewport).map(|point| {
                            let idx = mesh.vertices.len() as u32;
                            mesh.colored_vertex(point, colour);
                            idx
                        });
                        projected.push(slot);
                    }
                    mesh.indices.reserve(face.triangles.len() * 3);
                    for triangle in &face.triangles {
                        if let (Some(a), Some(b), Some(c)) = (
                            projected.get(triangle[0] as usize).copied().flatten(),
                            projected.get(triangle[1] as usize).copied().flatten(),
                            projected.get(triangle[2] as usize).copied().flatten(),
                        ) {
                            mesh.add_triangle(a, b, c);
                        }
                    }
                }
            }
            if !mesh.is_empty() {
                painter.add(egui::Shape::mesh(mesh));
            }
            return;
        }
        let Some(display) = self.display.as_ref() else { return };
        for (index, triangle) in display.mesh.triangles.iter().enumerate() {
            let face = display.mesh.tri_face.get(index).copied().unwrap_or(u32::MAX) as usize;
            let Some(id) = display.face_ids.get(face).map(String::as_str) else {
                continue;
            };
            if !matches(id) {
                continue;
            }
            let Some(p0) = display
                .mesh
                .positions
                .get(triangle[0] as usize)
                .and_then(|p| self.project_to_viewport(*p, viewport))
            else {
                continue;
            };
            let Some(p1) = display
                .mesh
                .positions
                .get(triangle[1] as usize)
                .and_then(|p| self.project_to_viewport(*p, viewport))
            else {
                continue;
            };
            let Some(p2) = display
                .mesh
                .positions
                .get(triangle[2] as usize)
                .and_then(|p| self.project_to_viewport(*p, viewport))
            else {
                continue;
            };
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(p0, colour);
            mesh.colored_vertex(p1, colour);
            mesh.colored_vertex(p2, colour);
            mesh.add_triangle(base, base + 1, base + 2);
        }
        if !mesh.is_empty() {
            painter.add(egui::Shape::mesh(mesh));
        }
    }

    fn draw_face_selection(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        if self.selected_faces.is_empty() {
            return;
        }
        let theme = crate::theme::get();
        let colour = egui::Color32::from_rgba_unmultiplied(
            theme.accent[0],
            theme.accent[1],
            theme.accent[2],
            150,
        );
        self.draw_face_ids(ui, viewport, colour, |id| self.selected_faces.contains(id));
    }

    fn draw_face_hover(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(hovered) = self.hovered_face.as_deref() else { return };
        let theme = crate::theme::get();
        let colour = egui::Color32::from_rgba_unmultiplied(
            theme.highlight[0],
            theme.highlight[1],
            theme.highlight[2],
            90,
        );
        self.draw_face_ids(ui, viewport, colour, |id| id == hovered);
    }

    pub fn set_datums(&mut self, datums: Vec<nodecraft_exact::Datum>, widget_active: bool) {
        self.datums = datums;
        self.datum_widget_active = widget_active;
    }

    pub fn set_selected_curves(&mut self, curves: Vec<Vec<[f64; 3]>>) {
        self.selected_curves = curves;
    }

    /// Draw world-space 3D curves (splines, sketches, helixes, projected curves)
    /// for nodes selected in the NodeEditor using the same camera projection as
    /// datum overlays.
    fn draw_selected_curves_overlay(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        if self.hide_sketch_wires || self.selected_curves.is_empty() {
            return;
        }
        let painter = ui.painter().with_clip_rect(viewport);
        let halo_stroke =
            egui::Stroke::new(4.5, egui::Color32::from_rgba_unmultiplied(12, 16, 24, 180));
        let core_stroke = egui::Stroke::new(2.4, egui::Color32::from_rgb(59, 155, 255));
        let dot_fill = egui::Color32::from_rgb(120, 198, 255);
        let dot_ring =
            egui::Stroke::new(1.2, egui::Color32::from_rgba_unmultiplied(12, 16, 24, 220));

        for curve in &self.selected_curves {
            let mut run: Vec<egui::Pos2> = Vec::with_capacity(curve.len());
            for &pt in curve {
                if let Some(screen) = self.project_world_datum(pt, viewport) {
                    run.push(screen);
                } else if run.len() >= 2 {
                    painter.add(egui::Shape::line(run.clone(), halo_stroke));
                    painter.add(egui::Shape::line(std::mem::take(&mut run), core_stroke));
                } else {
                    run.clear();
                }
            }
            if run.len() >= 2 {
                painter.add(egui::Shape::line(run.clone(), halo_stroke));
                painter.add(egui::Shape::line(run, core_stroke));
            }
            if let Some(&first) = curve.first()
                && let Some(p) = self.project_world_datum(first, viewport)
            {
                painter.circle(p, 3.5, dot_fill, dot_ring);
            }
            if let Some(&last) = curve.last()
                && curve.len() > 1
                && let Some(p) = self.project_world_datum(last, viewport)
            {
                painter.circle(p, 3.5, dot_fill, dot_ring);
            }
        }
    }

    fn project_world_datum(&self, point: [f64; 3], viewport: egui::Rect) -> Option<egui::Pos2> {
        let radius = self.display.as_ref().map_or(50.0, |d| d.radius.max(10.0));
        let width = f64::from(viewport.width()).max(1.0);
        let height = f64::from(viewport.height()).max(1.0);
        let v = solidcore_record::Vec3::new(point[0], point[1], point[2]);
        let (x, y, _) = self.camera.to_screen(v, width, height, radius)?;
        Some(egui::pos2(
            viewport.min.x + x as f32 + self.lens_shift[0] * viewport.width() * 0.5,
            viewport.min.y + y as f32 - self.lens_shift[1] * viewport.height() * 0.5,
        ))
    }

    /// Draw construction axes and planes in the 3D viewport using the same
    /// camera projection as solid overlays.
    fn draw_datum_overlay(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        if self.datums.is_empty()
            && self.witness_points.is_empty()
            && self.trail_points.is_empty()
            && self.trail_target.is_none()
            && self.optics_rays.is_empty()
            && self.optics_screens.is_empty()
        {
            return;
        }
        let painter = ui.painter().with_clip_rect(viewport);
        if !self.optics_screens.is_empty() {
            let border = egui::Color32::from_rgba_unmultiplied(125, 211, 252, 210);
            let fill = egui::Color32::from_rgba_unmultiplied(15, 23, 42, 95);
            for sc in &self.optics_screens {
                let pts: Vec<egui::Pos2> = sc
                    .corners_mm
                    .iter()
                    .filter_map(|&p| self.project_world_datum(p, viewport))
                    .collect();
                if pts.len() == 4 {
                    painter.add(egui::Shape::convex_polygon(
                        pts.clone(),
                        fill,
                        egui::Stroke::new(1.5, border),
                    ));
                }
                if let Some(c) = self.project_world_datum(sc.origin_mm, viewport) {
                    painter.circle_stroke(c, 3.5, egui::Stroke::new(1.0, border));
                }
            }
        }
        if !self.optics_rays.is_empty() {
            for seg in &self.optics_rays {
                let a = [
                    f64::from(seg.start_mm[0]),
                    f64::from(seg.start_mm[1]),
                    f64::from(seg.start_mm[2]),
                ];
                let b =
                    [f64::from(seg.end_mm[0]), f64::from(seg.end_mm[1]), f64::from(seg.end_mm[2])];
                if let (Some(pa), Some(pb)) =
                    (self.project_world_datum(a, viewport), self.project_world_datum(b, viewport))
                {
                    let r = (seg.color_rgb[0].clamp(0.0, 1.0) * 255.0) as u8;
                    let g = (seg.color_rgb[1].clamp(0.0, 1.0) * 255.0) as u8;
                    let bl = (seg.color_rgb[2].clamp(0.0, 1.0) * 255.0) as u8;
                    let alpha = (seg.intensity.clamp(0.15, 1.0) * 190.0) as u8;
                    let col = egui::Color32::from_rgba_unmultiplied(r, g, bl, alpha);
                    painter.line_segment([pa, pb], egui::Stroke::new(1.25, col));
                }
            }
        }
        if self.trail_points.len() >= 2 {
            let trail_color = match self.trail_target {
                Some((_, true)) => egui::Color32::from_rgb(74, 222, 128),
                Some((_, false)) => egui::Color32::from_rgb(251, 146, 60),
                None => egui::Color32::from_rgb(56, 189, 248),
            };
            let projected: Vec<egui::Pos2> = self
                .trail_points
                .iter()
                .filter_map(|&p| self.project_world_datum(p, viewport))
                .collect();
            for win in projected.windows(2) {
                painter.line_segment([win[0], win[1]], egui::Stroke::new(2.0, trail_color));
            }
            if let Some(&end) = projected.last() {
                painter.circle_filled(end, 4.0, trail_color);
            }
        }
        if let Some((target_mm, passed)) = self.trail_target
            && let Some(pt) = self.project_world_datum(target_mm, viewport)
        {
            let ring_color = if passed {
                egui::Color32::from_rgb(74, 222, 128)
            } else {
                egui::Color32::from_rgb(248, 113, 113)
            };
            painter.circle_stroke(pt, 9.0, egui::Stroke::new(2.0, ring_color));
            painter.line_segment(
                [egui::pos2(pt.x - 6.0, pt.y), egui::pos2(pt.x + 6.0, pt.y)],
                egui::Stroke::new(1.5, ring_color),
            );
            painter.line_segment(
                [egui::pos2(pt.x, pt.y - 6.0), egui::pos2(pt.x, pt.y + 6.0)],
                egui::Stroke::new(1.5, ring_color),
            );
        }
        if !self.witness_points.is_empty() {
            let red = egui::Color32::from_rgb(239, 68, 68);
            let projected: Vec<egui::Pos2> = self
                .witness_points
                .iter()
                .filter_map(|&p| self.project_world_datum(p, viewport))
                .collect();
            if projected.len() >= 2 {
                painter.line_segment([projected[0], projected[1]], egui::Stroke::new(2.5, red));
            }
            for pt in projected {
                painter.circle(pt, 5.5, red, egui::Stroke::new(1.5, egui::Color32::WHITE));
            }
        }
        if self.datums.is_empty() {
            return;
        }
        let extent = self.display.as_ref().map_or(30.0, |d| (d.radius * 0.9).clamp(12.0, 200.0));
        let axis_color = egui::Color32::from_rgb(245, 166, 35);
        let plane_fill = egui::Color32::from_rgba_unmultiplied(245, 166, 35, 36);
        let draw_arrowhead = |a: egui::Pos2, b: egui::Pos2| {
            let delta = b - a;
            let len = delta.length();
            if len > 12.0 {
                let u = delta / len;
                let perp = egui::vec2(-u.y, u.x);
                let tip = b;
                let base = tip - u * 9.0;
                painter.add(egui::Shape::convex_polygon(
                    vec![tip, base + perp * 4.5, base - perp * 4.5],
                    axis_color,
                    egui::Stroke::NONE,
                ));
            }
        };

        for datum in &self.datums {
            match *datum {
                nodecraft_exact::Datum::Axis(axis) => {
                    let p0 = [
                        axis.origin[0] - axis.dir[0] * extent,
                        axis.origin[1] - axis.dir[1] * extent,
                        axis.origin[2] - axis.dir[2] * extent,
                    ];
                    let p1 = [
                        axis.origin[0] + axis.dir[0] * extent,
                        axis.origin[1] + axis.dir[1] * extent,
                        axis.origin[2] + axis.dir[2] * extent,
                    ];
                    if let (Some(a), Some(b)) = (
                        self.project_world_datum(p0, viewport),
                        self.project_world_datum(p1, viewport),
                    ) {
                        painter.line_segment([a, b], egui::Stroke::new(2.0, axis_color));
                        if self.datum_widget_active {
                            draw_arrowhead(a, b);
                        }
                    }
                    if let Some(o) = self.project_world_datum(axis.origin, viewport) {
                        painter.circle_filled(o, 4.0, axis_color);
                    }
                }
                nodecraft_exact::Datum::Plane(plane) => {
                    let half = extent * 0.65;
                    let corner = |sx: f64, sy: f64| {
                        [
                            plane.origin[0] + plane.x[0] * sx * half + plane.y[0] * sy * half,
                            plane.origin[1] + plane.x[1] * sx * half + plane.y[1] * sy * half,
                            plane.origin[2] + plane.x[2] * sx * half + plane.y[2] * sy * half,
                        ]
                    };
                    let corners = [
                        corner(-1.0, -1.0),
                        corner(1.0, -1.0),
                        corner(1.0, 1.0),
                        corner(-1.0, 1.0),
                    ];
                    let projected: Vec<egui::Pos2> = corners
                        .iter()
                        .filter_map(|&c| self.project_world_datum(c, viewport))
                        .collect();
                    if projected.len() == 4 {
                        painter.add(egui::Shape::convex_polygon(
                            projected,
                            plane_fill,
                            egui::Stroke::NONE,
                        ));
                    }
                    // Draw crisp RGB local coordinate triad (X red, Y green, Z blue)
                    // at the plane/frame origin so datum orientation is immediately legible.
                    let triad_len = extent * 0.42;
                    if let Some(o) = self.project_world_datum(plane.origin, viewport) {
                        for (axis_vec, color) in [
                            (plane.x, egui::Color32::from_rgb(239, 68, 68)),
                            (plane.y, egui::Color32::from_rgb(34, 197, 94)),
                            (plane.normal, egui::Color32::from_rgb(59, 130, 246)),
                        ] {
                            let tip_world = [
                                plane.origin[0] + axis_vec[0] * triad_len,
                                plane.origin[1] + axis_vec[1] * triad_len,
                                plane.origin[2] + axis_vec[2] * triad_len,
                            ];
                            if let Some(tip) = self.project_world_datum(tip_world, viewport) {
                                painter.line_segment([o, tip], egui::Stroke::new(1.75, color));
                            }
                        }
                        painter.circle_filled(o, 3.0, egui::Color32::WHITE);
                    }
                }
            }
        }
    }

    fn draw_comparison_overlay(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(display) = self.display.as_ref() else { return };
        let Some(comparison) = &display.comparison else { return };
        let theme = crate::theme::get();
        let painter = ui.painter().with_clip_rect(viewport);
        let draw_layer =
            |triangles: &[([solidcore_record::Vec3; 3], [solidcore_record::Vec3; 3])],
             color: egui::Color32| {
                if triangles.is_empty() {
                    return;
                }
                let mut mesh = egui::Mesh::default();
                mesh.vertices.reserve(triangles.len() * 3);
                mesh.indices.reserve(triangles.len() * 3);
                for (points, _) in triangles {
                    let (Some(p0), Some(p1), Some(p2)) = (
                        self.project_to_viewport(points[0], viewport),
                        self.project_to_viewport(points[1], viewport),
                        self.project_to_viewport(points[2], viewport),
                    ) else {
                        continue;
                    };
                    let base = mesh.vertices.len() as u32;
                    mesh.colored_vertex(p0, color);
                    mesh.colored_vertex(p1, color);
                    mesh.colored_vertex(p2, color);
                    mesh.add_triangle(base, base + 1, base + 2);
                }
                if !mesh.is_empty() {
                    painter.add(egui::Shape::mesh(mesh));
                }
            };
        // Display-only comparison layer. It is painted above the shaded result,
        // never enters the display mesh, and therefore never feeds face/edge/vertex
        // picking. 50% alpha keeps the result readable underneath.
        let overlay_alpha = if self.comparison_ghost { 14 } else { 38 };
        let add = theme.preview_add;
        draw_layer(
            &comparison.added,
            egui::Color32::from_rgba_unmultiplied(add[0], add[1], add[2], overlay_alpha),
        );
        let cut = theme.preview_cut;
        draw_layer(
            &comparison.removed,
            egui::Color32::from_rgba_unmultiplied(cut[0], cut[1], cut[2], overlay_alpha),
        );
    }

    fn draw_comparison_edges(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(display) = self.display.as_ref() else { return };
        let Some(comparison) = &display.comparison else { return };
        if comparison.edges.is_empty() {
            return;
        }
        let theme = crate::theme::get();
        let cut = theme.preview_cut;
        let painter = ui.painter().with_clip_rect(viewport);
        let edge_colour = egui::Color32::from_rgba_unmultiplied(
            cut[0],
            cut[1],
            cut[2],
            if self.comparison_ghost { 90 } else { 128 },
        );
        for edge in &comparison.edges {
            let points: Vec<egui::Pos2> = edge
                .points
                .iter()
                .filter_map(|point| self.project_to_viewport(*point, viewport))
                .collect();
            for pair in points.windows(2) {
                if pair[0].distance_sq(pair[1]) <= 1.0e-6 {
                    continue;
                }
                painter.line_segment([pair[0], pair[1]], egui::Stroke::new(2.0, edge_colour));
            }
        }
    }

    /// Project a point in the edit ghost's branch frame into the viewport.
    fn project_to_viewport_ghost(
        &self,
        point: solidcore_record::Vec3,
        viewport: egui::Rect,
    ) -> Option<egui::Pos2> {
        let matrix = self.edit_ghost_transform?;
        let x = f64::from(matrix[0][0]) * point.x
            + f64::from(matrix[1][0]) * point.y
            + f64::from(matrix[2][0]) * point.z
            + f64::from(matrix[3][0]);
        let y = f64::from(matrix[0][1]) * point.x
            + f64::from(matrix[1][1]) * point.y
            + f64::from(matrix[2][1]) * point.z
            + f64::from(matrix[3][1]);
        let z = f64::from(matrix[0][2]) * point.x
            + f64::from(matrix[1][2]) * point.y
            + f64::from(matrix[2][2]) * point.z
            + f64::from(matrix[3][2]);
        self.project_to_viewport(solidcore_record::Vec3::new(x, y, z), viewport)
    }

    fn draw_edit_ghost_edges(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(matrix) = self.edit_ghost_transform else { return };
        if self.edit_ghost_edges.is_empty() {
            return;
        }
        let painter = ui.painter().with_clip_rect(viewport);
        let [r, g, b, a] = crate::theme::get().ghost_edge;
        // Edge selection is a quiet guide until an edge is picked; selected
        // edges are drawn opaque by `draw_edge_highlights`.
        let colour = egui::Color32::from_rgba_unmultiplied(r, g, b, a / 3);
        for edge in &self.edit_ghost_edges {
            let projected: Vec<egui::Pos2> = edge
                .points
                .iter()
                .filter_map(|point| {
                    let x = f64::from(matrix[0][0]) * point.x
                        + f64::from(matrix[1][0]) * point.y
                        + f64::from(matrix[2][0]) * point.z
                        + f64::from(matrix[3][0]);
                    let y = f64::from(matrix[0][1]) * point.x
                        + f64::from(matrix[1][1]) * point.y
                        + f64::from(matrix[2][1]) * point.z
                        + f64::from(matrix[3][1]);
                    let z = f64::from(matrix[0][2]) * point.x
                        + f64::from(matrix[1][2]) * point.y
                        + f64::from(matrix[2][2]) * point.z
                        + f64::from(matrix[3][2]);
                    self.project_to_viewport(solidcore_record::Vec3::new(x, y, z), viewport)
                })
                .collect();
            for pair in projected.windows(2) {
                painter.line_segment([pair[0], pair[1]], egui::Stroke::new(1.6, colour));
            }
        }
    }

    /// Draw body-scoped edge ids over the rendered viewport.
    fn draw_edge_highlights(&self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let Some(display) = self.display.as_ref() else { return };
        let theme = crate::theme::get();
        let painter = ui.painter().with_clip_rect(viewport);
        let draw = |id: &str, colour: egui::Color32, width: f32| {
            let (edge, ghost) = match display.edges.iter().find(|edge| edge.id == id) {
                Some(edge) => (edge, false),
                None => {
                    let Some(edge) = self.edit_ghost_edges.iter().find(|edge| edge.id == id) else {
                        return;
                    };
                    (edge, true)
                }
            };
            let points: Vec<egui::Pos2> = if ghost {
                edge.points
                    .iter()
                    .filter_map(|point| self.project_to_viewport_ghost(*point, viewport))
                    .collect()
            } else {
                edge.points
                    .iter()
                    .filter_map(|point| self.project_to_viewport(*point, viewport))
                    .collect()
            };
            for pair in points.windows(2) {
                if pair[0].distance_sq(pair[1]) <= 1.0e-6 {
                    continue;
                }
                painter.line_segment([pair[0], pair[1]], egui::Stroke::new(width, colour));
            }
        };
        let selected_colour =
            egui::Color32::from_rgb(theme.accent[0], theme.accent[1], theme.accent[2]);
        for id in &self.selected_edges {
            draw(id, selected_colour, 3.0);
        }
        if matches!(self.selection_mode, SelectionMode::Edge | SelectionMode::Object)
            && let Some(id) = &self.hovered_edge
            && !self.selected_edges.contains(id)
        {
            draw(id, theme.color(theme.highlight), 2.5);
        }
    }

    /// CPU fallback for builds with no GPU viewport at all.
    #[cfg(not(feature = "gpu-viewport"))]
    fn pointer_hits_body(&self, pointer: egui::Pos2, viewport: egui::Rect) -> bool {
        let Some(display) = self.display.as_ref() else { return false };
        let width = f64::from(viewport.width()).max(1.0);
        let height = f64::from(viewport.height()).max(1.0);
        let x = f64::from(pointer.x - viewport.min.x) - f64::from(self.lens_shift[0]) * width * 0.5;
        let y =
            f64::from(pointer.y - viewport.min.y) + f64::from(self.lens_shift[1]) * height * 0.5;
        let (origin, direction) = self.camera.ray(x, y, width, height);
        raycast_face(&display.mesh, display.face_ids.as_slice(), origin, direction).is_some()
    }

    fn pick_face(&mut self, ui: &mut egui::Ui, viewport: egui::Rect, clicked: bool, blocked: bool) {
        if blocked || self.selection_mode != SelectionMode::Face {
            if self.hovered_face.take().is_some() {
                ui.ctx().request_repaint();
            }
            return;
        }
        let Some(pointer) = ui.ctx().pointer_hover_pos() else {
            self.hovered_face = None;
            return;
        };
        if !viewport.contains(pointer) || self.dock_rect.is_some_and(|dock| dock.contains(pointer))
        {
            self.hovered_face = None;
            return;
        }
        #[cfg(feature = "gpu-viewport")]
        if self.gpu_active() && self.edge_picking_enabled {
            use crate::gpu_pick::{PickKind, PickOutcome, accept_pick, resolve_face_id};
            let ppp = ui.ctx().pixels_per_point();
            let physical = [(pointer.x - viewport.min.x) * ppp, (pointer.y - viewport.min.y) * ppp];
            let key = self.gpu.as_ref().map_or(0, |gpu| gpu.pick_key());
            let physical_at = |pointer: egui::Pos2| {
                [(pointer.x - viewport.min.x) * ppp, (pointer.y - viewport.min.y) * ppp]
            };
            let mut pending_click = self.pending_gpu_pick.map(|(id, _, _)| id);
            if let Some(gpu) = self.gpu.as_mut() {
                // A scene change drops the old request. Re-ask for an
                // in-flight click so it still resolves from a GPU pass.
                if let Some((_, pending_pointer, pending_key)) = self.pending_gpu_pick
                    && pending_key != key
                {
                    let id = gpu.request_ghost_pick(
                        physical_at(pending_pointer),
                        crate::gpu_pick::FACE_PICK_RADIUS_PX * ppp,
                        true,
                        PickKind::Faces,
                    );
                    self.pending_gpu_pick = Some((id, pending_pointer, key));
                    pending_click = Some(id);
                }
                if clicked {
                    let id = gpu.request_ghost_pick(
                        physical,
                        crate::gpu_pick::FACE_PICK_RADIUS_PX * ppp,
                        true,
                        PickKind::Faces,
                    );
                    self.pending_gpu_pick = Some((id, pointer, key));
                    self.pending_face_empty = None;
                    self.latest_hover_pick = None;
                    self.hover_pick_in_flight = None;
                    pending_click = Some(id);
                } else if self.pending_gpu_pick.is_none() {
                    let id = gpu.request_ghost_pick(
                        physical,
                        crate::gpu_pick::FACE_PICK_RADIUS_PX * ppp,
                        false,
                        PickKind::Faces,
                    );
                    self.latest_hover_pick = Some(id);
                }
                if let Some(result) = gpu.take_pick_result() {
                    match accept_pick(&result, key, pending_click) {
                        PickOutcome::Hover(index) => {
                            if self.pending_gpu_pick.is_none()
                                && Some(result.id) == self.latest_hover_pick
                            {
                                let hovered = resolve_face_id(index);
                                if hovered != self.hovered_face {
                                    self.hovered_face = hovered;
                                    ui.ctx().request_repaint();
                                }
                            }
                        }
                        PickOutcome::Commit(index) => {
                            self.pending_gpu_pick = None;
                            match resolve_face_id(index) {
                                Some(face) => self.face_picks.push(face),
                                None => self.selection_miss = true,
                            }
                            ui.ctx().request_repaint();
                        }
                        PickOutcome::StaleCommit => {
                            // The pick scene changed under the click. The click
                            // resolves only from its own GPU pass; there is no
                            // CPU fallback to substitute.
                            self.pending_gpu_pick = None;
                        }
                        PickOutcome::Ignore => {}
                    }
                }
            }
            if self.pending_gpu_pick.is_some()
                || self.gpu.as_ref().is_some_and(|gpu| gpu.pick_pending())
            {
                ui.ctx().request_repaint();
            }
            return;
        }
        #[cfg(not(feature = "gpu-viewport"))]
        self.pick_face_cpu(ui, viewport, pointer, clicked);
        #[cfg(feature = "gpu-viewport")]
        if !self.gpu_active() && self.edge_picking_enabled {
            // A build with the GPU viewport can still run without an adapter
            // (headless tests, driver fallback). Picking then uses the same CPU
            // raycast as a build compiled without the feature.
            self.pick_face_cpu(ui, viewport, pointer, clicked);
        }
    }

    fn pick_face_cpu(
        &mut self,
        ui: &mut egui::Ui,
        viewport: egui::Rect,
        pointer: egui::Pos2,
        clicked: bool,
    ) {
        let Some(display) = self.display.as_ref() else { return };
        let width = f64::from(viewport.width()).max(1.0);
        let height = f64::from(viewport.height()).max(1.0);
        let x = f64::from(pointer.x - viewport.min.x) - f64::from(self.lens_shift[0]) * width * 0.5;
        let y =
            f64::from(pointer.y - viewport.min.y) + f64::from(self.lens_shift[1]) * height * 0.5;
        let (origin, direction) = self.camera.ray(x, y, width, height);
        let plan_ids = self.plan_face_ids();
        let face_ids = plan_ids.as_deref().unwrap_or(display.face_ids.as_slice());
        let hovered = raycast_face(&display.mesh, face_ids, origin, direction);
        if hovered != self.hovered_face {
            self.hovered_face = hovered.clone();
            ui.ctx().request_repaint();
        }
        if clicked {
            let Some(face) = hovered else {
                self.selection_miss = true;
                ui.ctx().request_repaint();
                return;
            };
            self.face_picks.push(face);
            ui.ctx().request_repaint();
        }
    }

    /// SolidCraft's Axes view navigator in the viewport's top-right corner:
    /// six signed world axes and a drag anywhere on the navigator to orbit.
    /// Clicking a tip looks along that axis. NodeCraft's Home button sits
    /// under the compass, above the projection and display controls.
    ///
    /// Adapted from SolidCraft's view compass and `view.navigate` (synced with
    /// c2ffd48e, MIT OR Apache-2.0). NodeCraft keeps its own placement,
    /// camera, lens shift, theme and viewport chrome below the compass.
    fn axis_gizmo(&mut self, ui: &mut egui::Ui, viewport: egui::Rect) {
        let theme = crate::theme::get();
        let chrome = self.navigator_chrome(viewport);
        let layout = chrome.layout;

        // A drag anywhere in the navigator's reserved box orbits; a stationary
        // press on a tip is the tip's click in `show`.
        let may_start = ui.is_enabled() && ui.rect_contains_pointer(layout.outer);
        let mut drag = self.navigator_drag;
        let orbit = crate::view_navigator::orbit(ui, &mut drag, may_start, |p| {
            crate::view_navigator::contains(&layout, p)
        });
        self.navigator_drag = drag;
        if let Some(step) = orbit.step
            && (step.dx != 0.0 || step.dy != 0.0)
        {
            self.camera.orbit(step.dx, step.dy);
            self.dirty = true;
            ui.ctx().request_repaint();
        }

        let hover = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| ui.is_enabled() && ui.rect_contains_pointer(layout.outer));
        let compass = crate::view_navigator::Compass {
            clip: viewport,
            centre: layout.centre,
            axes: crate::view_navigator::view_axes(&self.camera),
            hover,
            orbiting: orbit.orbiting,
        };
        // The compass returns a tip or Home; its drag came from `orbit` above.
        match crate::view_navigator::show(ui, &compass) {
            Some(crate::view_navigator::ViewAction::Snap { direction, .. }) => {
                // NodeCraft has no in-flight camera glide, so the current
                // camera is the "from" a rapid second click starts from.
                self.camera = crate::view_navigator::snap(&self.camera, direction);
                self.dirty = true;
                ui.ctx().request_repaint();
            }
            None => {}
        }

        let painter = ui.painter().with_clip_rect(viewport);
        let icon_size = 18.0;

        // Home / isometric button directly under the compass, as before the
        // navigator port. Its right edge shares the compass box's right edge
        // and its 30-point hit area carries only a hover highlight.
        let home_rect = chrome.home;
        let icon_rect =
            egui::Rect::from_center_size(home_rect.center(), egui::Vec2::splat(icon_size));
        let home = ui
            .interact(home_rect, egui::Id::new("viewport-axis-home"), egui::Sense::click())
            .on_hover_text("Home / isometric view");
        if home.hovered() {
            painter.circle_filled(icon_rect.center(), 14.0, theme.with_alpha(theme.highlight, 26));
            painter.circle_stroke(
                icon_rect.center(),
                14.0,
                egui::Stroke::new(1.0, theme.with_alpha(theme.muted, 100)),
            );
        }
        if home.hovered() || home.clicked() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if home.clicked() {
            self.home();
            ui.ctx().request_repaint();
        }
        let icon_colour = if home.hovered() {
            crate::theme::Theme::hex(theme.icon_hover)
        } else {
            crate::theme::Theme::hex(theme.icon)
        };
        let svg = std::str::from_utf8(include_bytes!("../../../../vendor/fluent/home.svg"))
            .unwrap_or_default()
            .replace("#d8d8dc", &icon_colour);
        let image = egui::Image::from_bytes("bytes://nodecraft-home.svg", svg.into_bytes())
            .fit_to_exact_size(egui::Vec2::splat(icon_size));
        ui.put(icon_rect, image);

        // Projection toggle directly below the Home button.
        let perspective_rect = chrome.projection;
        let perspective_icon =
            egui::Rect::from_center_size(perspective_rect.center(), egui::Vec2::splat(icon_size));
        let perspective = ui
            .interact(
                perspective_rect,
                egui::Id::new("viewport-perspective-toggle"),
                egui::Sense::click(),
            )
            .on_hover_text(if self.camera.fov > 0.0 {
                "Switch to orthographic"
            } else {
                "Switch to perspective"
            });
        if perspective.hovered() {
            painter.circle_filled(
                perspective_icon.center(),
                14.0,
                theme.with_alpha(theme.highlight, 26),
            );
            painter.circle_stroke(
                perspective_icon.center(),
                14.0,
                egui::Stroke::new(1.0, theme.with_alpha(theme.muted, 100)),
            );
        }
        if perspective.hovered() || perspective.clicked() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if perspective.clicked() {
            self.toggle_projection();
            ui.ctx().request_repaint();
        }
        let perspective_colour = if self.camera.fov > 0.0 {
            crate::theme::Theme::hex(theme.accent)
        } else if perspective.hovered() {
            crate::theme::Theme::hex(theme.icon_hover)
        } else {
            crate::theme::Theme::hex(theme.icon)
        };
        let (icon_source, icon_uri) = projection_icon(self.camera.fov > 0.0);
        let svg = std::str::from_utf8(icon_source)
            .unwrap_or_default()
            .replace("#d8d8dc", &perspective_colour);
        let image = egui::Image::from_bytes(icon_uri, svg.into_bytes())
            .fit_to_exact_size(egui::Vec2::splat(icon_size));
        ui.put(perspective_icon, image);

        // Display-mode list below the projection toggle.
        let view_rect = chrome.display;
        let view_icon =
            egui::Rect::from_center_size(view_rect.center(), egui::Vec2::splat(icon_size));
        let view = ui
            .interact(view_rect, egui::Id::new("viewport-view-modes"), egui::Sense::click())
            .on_hover_text("Display modes");
        if view.hovered() {
            painter.circle_filled(view_icon.center(), 14.0, theme.with_alpha(theme.highlight, 26));
            painter.circle_stroke(
                view_icon.center(),
                14.0,
                egui::Stroke::new(1.0, theme.with_alpha(theme.muted, 100)),
            );
        }
        if view.hovered() || view.clicked() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let view_colour = if view.hovered() {
            crate::theme::Theme::hex(theme.icon_hover)
        } else if self.view.any_extra() {
            crate::theme::Theme::hex(theme.accent)
        } else {
            crate::theme::Theme::hex(theme.icon)
        };
        let svg = std::str::from_utf8(include_bytes!("../../../../vendor/fluent/settings.svg"))
            .unwrap_or_default()
            .replace("#d8d8dc", &view_colour);
        let image = egui::Image::from_bytes("bytes://nodecraft-view-modes.svg", svg.into_bytes())
            .fit_to_exact_size(egui::Vec2::splat(icon_size));
        ui.put(view_icon, image);
        self.show_view_settings_menu(ui, &view);
        self.chrome_blockers = chrome.rects().to_vec();

        // One drag state owns the cursor: hide it only while the press has
        // passed the drag threshold; a release or a lost drag shows it again.
        if self.navigator_drag.moving {
            ui.ctx().set_cursor_icon(egui::CursorIcon::None);
        } else if orbit.restored {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Default);
        }
    }

    fn settings_popup() -> f32 {
        300.0
    }

    /// Toggle rows reserve this much for their checkmark; section headers and
    /// slider labels use the same inset so the popup has one alignment column.
    const SETTINGS_LABEL_INSET: f32 = 28.0;
    /// Slider handle radius is derived from the allocated slider thickness
    /// (`max(body text height, interact_size.y)`), so `add_sized` cannot shrink
    /// it. Give these viewport sliders a smaller body text style and interaction
    /// height while the slider is added, then restore the menu style.
    const SETTINGS_SLIDER_HEIGHT: f32 = 18.0;
    const SETTINGS_SLIDER_FONT_SIZE: f32 = 11.0;

    fn settings_section(ui: &mut egui::Ui, title: &str) {
        let theme = crate::theme::get();
        ui.add_space(Self::SETTINGS_LABEL_INSET);
        ui.label(
            egui::RichText::new(title.to_uppercase())
                .size(9.0)
                .strong()
                .color(theme.with_alpha(theme.muted, 190)),
        );
        ui.add_space(1.0);
    }

    fn settings_slider(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut f32,
        range: std::ops::RangeInclusive<f32>,
        decimals: usize,
    ) -> bool {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.add_space(Self::SETTINGS_LABEL_INSET);
            ui.label(egui::RichText::new(label).size(12.0));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_sized(
                    [34.0, 18.0],
                    egui::Label::new(
                        egui::RichText::new(format!("{value:.decimals$}")).size(11.0).monospace(),
                    ),
                );
                ui.spacing_mut().slider_width = 118.0;
                let previous_style = (**ui.style()).clone();
                ui.style_mut().text_styles.insert(
                    egui::TextStyle::Body,
                    egui::FontId::proportional(Self::SETTINGS_SLIDER_FONT_SIZE),
                );
                ui.spacing_mut().interact_size.y = Self::SETTINGS_SLIDER_HEIGHT;
                changed = ui.add(egui::Slider::new(value, range).show_value(false)).changed();
                *ui.style_mut() = previous_style;
            });
        });
        changed
    }

    fn settings_segmented<T: Copy + PartialEq>(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut T,
        options: &[(T, &str)],
    ) -> bool {
        let theme = crate::theme::get();
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.add_space(Self::SETTINGS_LABEL_INSET);
            let control_width = if label.is_empty() {
                (ui.available_width() - 4.0).max(160.0)
            } else {
                ui.label(egui::RichText::new(label).size(12.0));
                160.0
            };
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                const GAP: f32 = 3.0;
                const HEIGHT: f32 = 20.0;
                let count = options.len().max(1) as f32;
                let pill_width = (control_width - GAP * (count - 1.0)) / count;
                ui.spacing_mut().item_spacing.x = GAP;
                for &(option, text) in options.iter().rev() {
                    let selected = *value == option;
                    let (rect, response) = ui
                        .allocate_exact_size(egui::vec2(pill_width, HEIGHT), egui::Sense::click());
                    if response.hovered() || response.clicked() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    let fill = if selected {
                        theme.color(theme.accent)
                    } else if response.hovered() {
                        theme.with_alpha(theme.accent, 140)
                    } else {
                        theme.color(theme.control)
                    };
                    let text_colour = if selected || response.hovered() {
                        egui::Color32::WHITE
                    } else {
                        theme.color(theme.text)
                    };
                    ui.painter().rect_filled(rect, egui::CornerRadius::same(4), fill);
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        text,
                        egui::FontId::proportional(10.5),
                        text_colour,
                    );
                    if response.clicked() && !selected {
                        *value = option;
                        changed = true;
                    }
                }
            });
        });
        changed
    }

    /// Shared display-settings popup, used by the viewport cog and the top bar.
    pub fn show_view_settings_menu(&mut self, _ui: &mut egui::Ui, response: &egui::Response) {
        let mut edited = self.view;
        let mut changed = false;
        egui::Popup::menu(response)
            // Anchor the right edge to the viewport settings button instead of
            // letting a wide menu grow leftward under egui's default BOTTOM_START.
            .align(egui::RectAlign::BOTTOM_END)
            // Match the viewport panel inset so the popup sits inside the 3D
            // viewport area rather than tight against the settings button.
            .gap(12.0)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .style(crate::theme::menu_style)
            .show(|ui| {
                // A fixed column avoids popup auto-resize jitter while a slider
                // drag changes its formatted value text.
                let width = Self::settings_popup();
                ui.set_min_width(width);
                ui.set_max_width(width);
                ui.set_width(width);
                ui.spacing_mut().item_spacing = egui::vec2(8.0, 4.0);

                Self::settings_section(ui, "Display");
                changed |= crate::theme::menu_toggle(ui, &mut edited.shadows, "Shadows");
                changed |= crate::theme::menu_toggle(ui, &mut edited.ssao, "Ambient occlusion");
                changed |= crate::theme::menu_toggle(ui, &mut edited.studio_gi, "Studio GI");
                changed |= crate::theme::menu_toggle(ui, &mut edited.translucent, "Translucent");
                changed |= crate::theme::menu_toggle(ui, &mut edited.edges, "Edges");
                if edited.edges {
                    changed |= Self::settings_segmented(
                        ui,
                        "Edge style",
                        &mut edited.edge_style,
                        &[
                            (EdgeStyle::Auto, "Auto"),
                            (EdgeStyle::Dark, "Dark"),
                            (EdgeStyle::Light, "Light"),
                            (EdgeStyle::Subtle, "Subtle"),
                        ],
                    );
                    changed |= Self::settings_slider(
                        ui,
                        "Edge width",
                        &mut edited.edge_width_px,
                        0.5..=3.0,
                        1,
                    );
                }
                // Temporary tick row: to be replaced by the icon grid toggle (user-approved).
                changed |= crate::theme::menu_toggle(ui, &mut edited.grid, "XY grid");
                changed |= crate::theme::menu_toggle(ui, &mut edited.triangles, "Triangles");
                changed |= crate::theme::menu_toggle(ui, &mut edited.normals, "Face normals");
                changed |= crate::theme::menu_toggle(ui, &mut edited.face_colours, "Face colours");
                changed |= crate::theme::menu_toggle(
                    ui,
                    &mut edited.ignore_look_colors,
                    "Ignore Look colours",
                );
                changed |= Self::settings_slider(
                    ui,
                    "Ghost opacity",
                    &mut edited.ghost_opacity,
                    0.0..=1.0,
                    2,
                );

                Self::settings_section(ui, "Surface Analysis");
                let mut analysis_mode = edited.effective_surface_analysis();
                if Self::settings_segmented(
                    ui,
                    "",
                    &mut analysis_mode,
                    &[
                        (SurfaceAnalysisMode::None, "Off"),
                        (SurfaceAnalysisMode::Zebra, "Zebra"),
                        (SurfaceAnalysisMode::Curvature, "Curvature"),
                        (SurfaceAnalysisMode::DraftAngle, "Draft"),
                    ],
                ) {
                    edited.surface_analysis = analysis_mode;
                    edited.zebra = matches!(analysis_mode, SurfaceAnalysisMode::Zebra);
                    changed = true;
                }
                match analysis_mode {
                    SurfaceAnalysisMode::Zebra => {
                        changed |= Self::settings_slider(
                            ui,
                            "Stripe density",
                            &mut edited.zebra_stripes,
                            6.0..=32.0,
                            0,
                        );
                    }
                    SurfaceAnalysisMode::DraftAngle => {
                        changed |= Self::settings_slider(
                            ui,
                            "Draft angle (°)",
                            &mut edited.draft_angle_deg,
                            0.5..=10.0,
                            1,
                        );
                    }
                    SurfaceAnalysisMode::Curvature => {
                        changed |= Self::settings_slider(
                            ui,
                            "Sensitivity",
                            &mut edited.curvature_scale,
                            10.0..=500.0,
                            0,
                        );
                    }
                    SurfaceAnalysisMode::None => {}
                }

                Self::settings_section(ui, "Lighting");
                changed |= Self::settings_slider(
                    ui,
                    "Direct light",
                    &mut edited.direct_intensity,
                    0.0..=2.0,
                    2,
                );
                changed |= Self::settings_slider(
                    ui,
                    "Ambient / IBL",
                    &mut edited.ambient_intensity,
                    0.0..=2.0,
                    2,
                );

                Self::settings_section(ui, "Material");
                changed |= crate::theme::menu_toggle(
                    ui,
                    &mut edited.override_material,
                    "Override Look material",
                );
                changed |=
                    Self::settings_slider(ui, "Roughness", &mut edited.roughness, 0.045..=1.0, 2);
                changed |=
                    Self::settings_slider(ui, "Metallic", &mut edited.metallic, 0.0..=1.0, 2);

                Self::settings_section(ui, "Section");
                changed |= crate::theme::menu_toggle(ui, &mut edited.clip_enabled, "Section cut");
                if edited.clip_enabled {
                    changed |= Self::settings_segmented(
                        ui,
                        "Axis",
                        &mut edited.clip_axis,
                        &[(ClipAxis::X, "X"), (ClipAxis::Y, "Y"), (ClipAxis::Z, "Z")],
                    );
                    changed |= Self::settings_slider(
                        ui,
                        "Position",
                        &mut edited.clip_position,
                        0.0..=1.0,
                        2,
                    );
                    changed |= crate::theme::menu_toggle(ui, &mut edited.clip_flip, "Flip");
                    changed |= crate::theme::menu_toggle(ui, &mut edited.clip_cap, "Solid cap");
                }
                ui.add_space(6.0);
            });
        if changed {
            self.set_view(edited);
        }
    }

    pub fn backdrop_view(&self) -> Option<(egui::TextureId, egui::Rect)> {
        #[cfg(feature = "gpu-viewport")]
        if let Some(gpu) = &self.gpu {
            let uv = egui::Rect::from_min_max(
                egui::pos2(
                    crate::gpu_backdrop::INNER_UV_MIN[0],
                    crate::gpu_backdrop::INNER_UV_MIN[1],
                ),
                egui::pos2(
                    crate::gpu_backdrop::INNER_UV_MAX[0],
                    crate::gpu_backdrop::INNER_UV_MAX[1],
                ),
            );
            return Some((gpu.backdrop_texture_id(), uv));
        }
        None
    }

    pub fn backdrop_view_for(
        &self,
        rect: egui::Rect,
        backdrop: egui::Rect,
    ) -> Option<(egui::TextureId, egui::Rect)> {
        let (texture, full) = self.backdrop_view()?;
        let width = backdrop.width().max(1.0);
        let height = backdrop.height().max(1.0);
        let u0 = ((rect.min.x - backdrop.min.x) / width).clamp(0.0, 1.0);
        let v0 = ((rect.min.y - backdrop.min.y) / height).clamp(0.0, 1.0);
        let u1 = ((rect.max.x - backdrop.min.x) / width).clamp(0.0, 1.0);
        let v1 = ((rect.max.y - backdrop.min.y) / height).clamp(0.0, 1.0);
        Some((
            texture,
            egui::Rect::from_min_max(
                egui::pos2(full.min.x + full.width() * u0, full.min.y + full.height() * v0),
                egui::pos2(full.min.x + full.width() * u1, full.min.y + full.height() * v1),
            ),
        ))
    }

    fn render_texture(&mut self, ctx: &egui::Context, [width, height]: [usize; 2]) {
        let Some(display) = &self.display else {
            self.texture = None;
            return;
        };

        let mut scene = scene_for(display, &self.camera, self.lod_index, &self.view);
        if self.hide_sketch_wires {
            scene.lines.clear();
        }
        let canvas = solidcraft_viewport::render(&scene, &self.camera, width, height);
        let image = egui::ColorImage::from_rgba_unmultiplied([canvas.w, canvas.h], &canvas.rgba);
        self.texture =
            Some(ctx.load_texture("nodecraft-viewport", image, egui::TextureOptions::LINEAR));
    }
}

fn add_grid(
    scene: &mut Scene,
    radius: f64,
    center: solidcore_record::Vec3,
    perspective: bool,
    ortho_fade: f32,
) {
    let theme = crate::theme::get();
    for line in grid_lines(radius) {
        let base_alpha = if perspective { line.alpha } else { ortho_fade };
        let (colour, alpha, width) = match line.kind {
            GridKind::Minor => (theme.grid_minor, 0.08 * base_alpha, 1.0),
            GridKind::Major => (theme.grid_major, 0.24 * base_alpha, 1.2),
            GridKind::AxisX => (theme.axis_x, 0.9 * base_alpha, 2.2),
            GridKind::AxisY => (theme.axis_y, 0.9 * base_alpha, 2.2),
            GridKind::AxisZ => (theme.axis_z, 0.9 * base_alpha, 2.2),
        };
        scene.grid.push(SceneLine {
            points: vec![
                solidcore_record::Vec3::new(
                    center.x + line.start[0] as f64,
                    center.y + line.start[1] as f64,
                    center.z + line.start[2] as f64,
                ),
                solidcore_record::Vec3::new(
                    center.x + line.end[0] as f64,
                    center.y + line.end[1] as f64,
                    center.z + line.end[2] as f64,
                ),
            ],
            color: Rgb(colour[0], colour[1], colour[2]),
            alpha,
            width,
            on_top: false,
        });
    }
}

fn scene_for(
    display: &DisplayMesh,
    camera: &Camera,
    lod_index: usize,
    view: &ViewSettings,
) -> Scene {
    let mut scene = Scene::default();
    // Keep model depth precision; do not push the far plane out for the grid.
    scene.radius = display.radius;
    // Match the sharp GPU viewport background and mesh colours so the blurred
    // backdrop is the same content, only defocused.
    let theme = crate::theme::get();
    let background = Rgb(
        theme.viewport_background[0],
        theme.viewport_background[1],
        theme.viewport_background[2],
    );
    scene.background = Some((background, background));
    let ortho_fade = if camera.fov > 0.0 {
        1.0
    } else {
        let angle = camera.back().z.abs() as f32;
        let t = ((angle - 0.04) / 0.18).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    if draws_grid(view) {
        add_grid(&mut scene, display.radius, VIEW_ORIGIN, camera.fov > 0.0, ortho_fade);
    }
    scene.meshes.push(SceneMesh::solid(
        std::sync::Arc::new(display.render_mesh(lod_index).clone()),
        Rgb(151, 162, 176),
    ));
    for (index, edge) in display.mesh.edges.iter().enumerate() {
        let seam = display.mesh.seams.get(index).copied().unwrap_or(false);
        if seam && !view.show_seam_edges {
            continue;
        }
        scene.lines.push(SceneLine {
            points: edge.clone(),
            color: Rgb(30, 35, 40),
            alpha: 0.95,
            width: 1.0,
            on_top: false,
        });
    }
    scene
}

#[cfg(test)]
mod tests {
    use super::*;

    struct AxisFrame {
        cursor: egui::CursorIcon,
        commands: Vec<egui::ViewportCommand>,
    }

    fn run_axis_frame_focused(
        ctx: &egui::Context,
        rect: egui::Rect,
        viewport: &mut Viewport,
        events: Vec<egui::Event>,
        focused: bool,
    ) -> AxisFrame {
        let mut output = ctx.run_ui(
            egui::RawInput { screen_rect: Some(rect), events, focused, ..Default::default() },
            |ui| viewport.axis_gizmo(ui, rect),
        );
        let cursor = output.platform_output.cursor_icon;
        let commands = output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|viewport| viewport.commands.clone())
            .unwrap_or_default();
        output.textures_delta.clear();
        AxisFrame { cursor, commands }
    }

    fn run_axis_frame(
        ctx: &egui::Context,
        rect: egui::Rect,
        viewport: &mut Viewport,
        events: Vec<egui::Event>,
    ) -> AxisFrame {
        run_axis_frame_focused(ctx, rect, viewport, events, true)
    }

    fn navigator_press(at: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    fn cursor_warps(frame: &AxisFrame) -> Vec<egui::Pos2> {
        frame
            .commands
            .iter()
            .filter_map(|command| match command {
                egui::ViewportCommand::CursorPosition(at) => Some(*at),
                _ => None,
            })
            .collect()
    }

    fn navigator_drag_target(viewport: &Viewport, rect: egui::Rect) -> egui::Pos2 {
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        layout.centre + egui::vec2(35.0, 35.0)
    }

    fn test_quad_mesh() -> NodeMesh {
        NodeMesh {
            vertices: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2], [0, 2, 3]],
            ..Default::default()
        }
    }

    fn test_gizmo() -> Gizmo {
        Gizmo {
            node_id: "move".into(),
            pivot: [0.0, 0.0, 0.0],
            x: 0.0,
            y: 0.0,
            z: 0.0,
            rx: 0.0,
            ry: 0.0,
            rz: 0.0,
            world_to_local: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            local_axes: false,
        }
    }

    /// A viewport with a display and a triad, so the full show path runs the
    /// same picking and chrome geometry as the app.
    fn framed_viewport() -> Viewport {
        let mut viewport = Viewport::default();
        viewport.set_mesh(Some(&test_quad_mesh()));
        viewport.set_transform_gizmo(Some(test_gizmo()));
        viewport
    }

    fn test_rect() -> egui::Rect {
        egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0))
    }

    fn pointer_button(at: egui::Pos2, button: egui::PointerButton, pressed: bool) -> egui::Event {
        egui::Event::PointerButton { pos: at, button, pressed, modifiers: Default::default() }
    }

    fn run_viewport_frame(
        ctx: &egui::Context,
        rect: egui::Rect,
        viewport: &mut Viewport,
        events: Vec<egui::Event>,
    ) {
        run_viewport_frame_blocked(ctx, rect, viewport, egui::Rect::NOTHING, &[], events);
    }

    fn run_viewport_frame_blocked(
        ctx: &egui::Context,
        rect: egui::Rect,
        viewport: &mut Viewport,
        overlay: egui::Rect,
        blockers: &[egui::Rect],
        events: Vec<egui::Event>,
    ) {
        let mut output = ctx.run_ui(
            egui::RawInput { screen_rect: Some(rect), events, focused: true, ..Default::default() },
            |ui| {
                viewport.show_with_backdrop_blockers(ui, overlay, blockers, rect);
            },
        );
        output.textures_delta.clear();
    }

    fn drag_from(
        ctx: &egui::Context,
        rect: egui::Rect,
        viewport: &mut Viewport,
        start: egui::Pos2,
        end: egui::Pos2,
    ) {
        let middle = egui::PointerButton::Middle;
        run_viewport_frame(ctx, rect, viewport, vec![egui::Event::PointerMoved(start)]);
        run_viewport_frame(ctx, rect, viewport, vec![pointer_button(start, middle, true)]);
        run_viewport_frame(
            ctx,
            rect,
            viewport,
            vec![egui::Event::PointerMoved(start.lerp(end, 0.5))],
        );
        run_viewport_frame(ctx, rect, viewport, vec![egui::Event::PointerMoved(end)]);
        run_viewport_frame(ctx, rect, viewport, vec![pointer_button(end, middle, false)]);
    }

    /// The navigation gestures winit/egui deliver without a pointer button:
    /// two-finger pan, two-finger orbit (shift-pan), pinch and mouse wheel.
    #[derive(Clone, Copy, Debug)]
    enum ViewGesture {
        Pan,
        Orbit,
        Pinch,
        Wheel,
    }

    impl ViewGesture {
        fn name(self) -> &'static str {
            match self {
                Self::Pan => "two-finger pan",
                Self::Orbit => "two-finger orbit",
                Self::Pinch => "pinch",
                Self::Wheel => "wheel",
            }
        }

        fn events(self) -> Vec<egui::Event> {
            let drag = |unit, delta, phase| egui::Event::MouseWheel {
                unit,
                delta,
                phase,
                modifiers: Default::default(),
            };
            match self {
                Self::Pan => vec![
                    drag(egui::MouseWheelUnit::Point, egui::Vec2::ZERO, egui::TouchPhase::Start),
                    drag(
                        egui::MouseWheelUnit::Point,
                        egui::vec2(12.0, -6.0),
                        egui::TouchPhase::Move,
                    ),
                    drag(egui::MouseWheelUnit::Point, egui::Vec2::ZERO, egui::TouchPhase::End),
                ],
                Self::Orbit => vec![
                    egui::Event::ModifiersChanged(egui::Modifiers {
                        shift: true,
                        ..Default::default()
                    }),
                    drag(egui::MouseWheelUnit::Point, egui::Vec2::ZERO, egui::TouchPhase::Start),
                    drag(egui::MouseWheelUnit::Point, egui::vec2(9.0, 4.0), egui::TouchPhase::Move),
                    drag(egui::MouseWheelUnit::Point, egui::Vec2::ZERO, egui::TouchPhase::End),
                ],
                Self::Pinch => vec![egui::Event::Zoom(1.25)],
                Self::Wheel => vec![drag(
                    egui::MouseWheelUnit::Line,
                    egui::vec2(0.0, -2.0),
                    egui::TouchPhase::Move,
                )],
            }
        }
    }

    /// Run one navigation gesture with the pointer resting at `at`, after the
    /// two settling frames the app gets from moving the pointer there. Returns
    /// the camera before and after, so a test can prove the gesture was live
    /// without assuming the fitted starting camera.
    fn gesture_camera(rect: egui::Rect, at: egui::Pos2, gesture: ViewGesture) -> (Camera, Camera) {
        gesture_camera_blocked(rect, at, gesture, egui::Rect::NOTHING, &[])
    }

    fn gesture_camera_blocked(
        rect: egui::Rect,
        at: egui::Pos2,
        gesture: ViewGesture,
        overlay: egui::Rect,
        blockers: &[egui::Rect],
    ) -> (Camera, Camera) {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let mut viewport = framed_viewport();
        run_viewport_frame_blocked(
            &ctx,
            rect,
            &mut viewport,
            overlay,
            blockers,
            vec![egui::Event::PointerMoved(at)],
        );
        run_viewport_frame_blocked(&ctx, rect, &mut viewport, overlay, blockers, Vec::new());
        let before = viewport.camera;
        run_viewport_frame_blocked(&ctx, rect, &mut viewport, overlay, blockers, gesture.events());
        (before, viewport.camera)
    }

    fn gesture_controls(rect: egui::Rect, viewport: &Viewport) -> Vec<(&'static str, egui::Pos2)> {
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        vec![
            ("gizmo centre ball", rect.center()),
            ("compass", chrome.layout.centre),
            ("navigator drag box", navigator_drag_target(viewport, rect)),
            ("Home", chrome.home.center()),
            ("projection toggle", chrome.projection.center()),
            ("display cog", chrome.display.center()),
        ]
    }

    #[test]
    fn every_navigator_control_blocks_viewport_picking() {
        let viewport = Viewport::default();
        let rect = test_rect();
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        for point in [
            chrome.layout.centre,
            chrome.layout.outer.min,
            chrome.home.center(),
            chrome.projection.center(),
            chrome.display.center(),
        ] {
            assert!(
                viewport.navigator_pointer_blocked(rect, point),
                "the navigator's drawn control at {point:?} must own the press",
            );
        }
        assert!(!viewport.navigator_pointer_blocked(rect, egui::pos2(20.0, 20.0)));
    }

    #[test]
    fn drawing_and_hit_testing_share_one_navigator_chrome_layout() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = Viewport::default();
        run_axis_frame(&ctx, rect, &mut viewport, Vec::new());
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        assert_eq!(
            viewport.interaction_blockers(),
            chrome.rects(),
            "the blockers must be exactly the rects axis_gizmo draws",
        );
        for point in [chrome.home.center(), chrome.projection.center(), chrome.display.center()] {
            assert!(
                viewport.navigator_pointer_blocked(rect, point),
                "the drawn control at {point:?} must also block picking",
            );
        }
    }

    #[test]
    fn a_middle_drag_starting_on_viewport_chrome_never_orbits_the_camera() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = framed_viewport();
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        let controls = [
            ("gizmo centre ball", rect.center()),
            ("navigator tip", chrome.layout.centre),
            ("navigator box", navigator_drag_target(&viewport, rect)),
            ("Home", chrome.home.center()),
            ("projection toggle", chrome.projection.center()),
            ("display cog", chrome.display.center()),
        ];
        for (name, start) in controls {
            let before = viewport.camera;
            drag_from(&ctx, rect, &mut viewport, start, rect.min + egui::vec2(40.0, 40.0));
            assert_eq!(
                viewport.camera, before,
                "a camera drag that starts on {name} must not orbit or pan the viewport",
            );
        }
    }

    #[test]
    fn chrome_ownership_is_taken_at_the_press_and_held_to_the_release() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = framed_viewport();
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        let controls = [
            ("gizmo centre ball", rect.center()),
            ("navigator tip", chrome.layout.centre),
            ("navigator box", navigator_drag_target(&viewport, rect)),
            ("Home", chrome.home.center()),
            ("projection toggle", chrome.projection.center()),
            ("display cog", chrome.display.center()),
        ];
        let primary = egui::PointerButton::Primary;
        for (name, start) in controls {
            run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(start, primary, true)],
            );
            assert_eq!(
                viewport.chrome_pointer(),
                Some((primary, start, true)),
                "the press on {name} is owned by chrome",
            );
            let elsewhere = rect.min + egui::vec2(40.0, 40.0);
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![egui::Event::PointerMoved(elsewhere)],
            );
            assert!(
                viewport.pointer_owned_by_chrome(),
                "{name}: ownership must survive moving the pointer into the viewport",
            );
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(elsewhere, primary, false)],
            );
            assert!(
                viewport.pointer_owned_by_chrome(),
                "{name}: the release frame still sees chrome ownership",
            );
            run_viewport_frame(&ctx, rect, &mut viewport, Vec::new());
            assert!(!viewport.pointer_owned_by_chrome(), "{name}: the next gesture is free");
        }

        // A press in the viewport is still a viewport gesture, even if the
        // pointer later moves over chrome.
        let start = rect.min + egui::vec2(80.0, 80.0);
        run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
        run_viewport_frame(&ctx, rect, &mut viewport, vec![pointer_button(start, primary, true)]);
        assert_eq!(viewport.chrome_pointer(), Some((primary, start, false)));
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::PointerMoved(rect.center())],
        );
        assert!(!viewport.pointer_owned_by_chrome());
    }

    #[cfg(not(feature = "gpu-viewport"))]
    #[test]
    fn primary_clicks_on_viewport_chrome_never_pick_or_clear_selection() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = framed_viewport();
        viewport.set_selection_mode(SelectionMode::Face);
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        let primary = egui::PointerButton::Primary;
        let gizmo_point = rect.center();
        // Clear of the triad's 110 px arrows, rings and ball, but still on the
        // body, so this point is a normal viewport click.
        let viewport_point = rect.center() + egui::vec2(0.0, 120.0);
        let controls = [
            ("gizmo centre ball", gizmo_point),
            ("navigator tip", chrome.layout.centre),
            ("navigator box", navigator_drag_target(&viewport, rect)),
            ("Home", chrome.home.center()),
            ("projection toggle", chrome.projection.center()),
            ("display cog", chrome.display.center()),
        ];
        let click = |ctx: &egui::Context, viewport: &mut Viewport, at: egui::Pos2| {
            run_viewport_frame(ctx, rect, viewport, vec![egui::Event::PointerMoved(at)]);
            run_viewport_frame(ctx, rect, viewport, vec![pointer_button(at, primary, true)]);
            run_viewport_frame(ctx, rect, viewport, vec![pointer_button(at, primary, false)]);
        };
        for (name, point) in controls {
            viewport.take_face_picks();
            viewport.take_selection_miss();
            click(&ctx, &mut viewport, point);
            assert!(
                viewport.take_face_picks().is_empty(),
                "{name}: a click on chrome must not pick a face",
            );
            assert!(
                !viewport.take_selection_miss(),
                "{name}: a click on chrome must not clear the selection or edit target",
            );
        }

        // The click threshold is wider than each control's hit test, so a
        // short drag can start on a control and end just outside it (or the
        // reverse) while egui still calls it a click. The press owner must
        // hold, and the release over a control must not pick either.
        let short = [
            (
                "gizmo ball edge",
                gizmo_point + egui::vec2(-8.0, 0.0),
                gizmo_point + egui::vec2(-13.0, 0.0),
            ),
            (
                "navigator box edge",
                chrome.layout.outer.min + egui::vec2(1.0, 1.0),
                chrome.layout.outer.min - egui::vec2(2.0, 2.0),
            ),
            (
                "Home edge",
                chrome.home.center() + egui::vec2(14.0, 0.0),
                chrome.home.center() + egui::vec2(19.0, 0.0),
            ),
            (
                "projection edge",
                chrome.projection.center() + egui::vec2(14.0, 0.0),
                chrome.projection.center() + egui::vec2(19.0, 0.0),
            ),
            (
                "display edge",
                chrome.display.center() + egui::vec2(14.0, 0.0),
                chrome.display.center() + egui::vec2(19.0, 0.0),
            ),
            (
                "Home edge from viewport",
                chrome.home.center() - egui::vec2(19.0, 0.0),
                chrome.home.center() - egui::vec2(14.0, 0.0),
            ),
            (
                "projection edge from viewport",
                chrome.projection.center() - egui::vec2(19.0, 0.0),
                chrome.projection.center() - egui::vec2(14.0, 0.0),
            ),
            (
                "display edge from viewport",
                chrome.display.center() - egui::vec2(19.0, 0.0),
                chrome.display.center() - egui::vec2(14.0, 0.0),
            ),
        ];
        for (name, press, release) in short {
            viewport.take_face_picks();
            viewport.take_selection_miss();
            run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(press)]);
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(press, primary, true)],
            );
            run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(release)]);
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(release, primary, false)],
            );
            assert!(
                viewport.take_face_picks().is_empty(),
                "{name}: a short drag across the control edge must not pick a face",
            );
            assert!(
                !viewport.take_selection_miss(),
                "{name}: a short drag across the control edge must not clear the selection",
            );
        }

        // Press on chrome, release in the viewport: the gesture still belongs
        // to the chrome, so no pick is requested at the release point.
        for (name, point) in
            [("Home", chrome.home.center()), ("projection toggle", chrome.projection.center())]
        {
            viewport.take_face_picks();
            viewport.take_selection_miss();
            run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(point)]);
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(point, primary, true)],
            );
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![egui::Event::PointerMoved(viewport_point)],
            );
            run_viewport_frame(
                &ctx,
                rect,
                &mut viewport,
                vec![pointer_button(viewport_point, primary, false)],
            );
            assert!(
                viewport.take_face_picks().is_empty(),
                "{name}: a press on chrome must not pick when released over the model",
            );
            assert!(!viewport.take_selection_miss());
        }

        // Press in the viewport, release on chrome: the release is over a
        // control, so it must not be treated as a viewport click either.
        viewport.take_face_picks();
        viewport.take_selection_miss();
        let point = chrome.projection.center();
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::PointerMoved(viewport_point)],
        );
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![pointer_button(viewport_point, primary, true)],
        );
        run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(point)]);
        run_viewport_frame(&ctx, rect, &mut viewport, vec![pointer_button(point, primary, false)]);
        assert!(viewport.take_face_picks().is_empty());
        assert!(!viewport.take_selection_miss());

        // A plain click elsewhere still picks normally.
        viewport.take_face_picks();
        viewport.take_selection_miss();
        click(&ctx, &mut viewport, viewport_point);
        assert!(
            !viewport.take_face_picks().is_empty(),
            "a click in the viewport must still pick the model",
        );
    }

    #[test]
    fn a_camera_drag_that_starts_in_the_viewport_still_orbits() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = framed_viewport();
        let before = viewport.camera;
        let start = rect.min + egui::vec2(80.0, 80.0);
        drag_from(&ctx, rect, &mut viewport, start, rect.center());
        assert_ne!(
            viewport.camera, before,
            "a drag that starts in the viewport keeps navigating even if it ends on chrome",
        );
    }

    #[test]
    fn middle_drag_pans_and_shift_middle_drag_orbits() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = test_rect();
        let mut viewport = framed_viewport();
        let start = rect.min + egui::vec2(120.0, 120.0);
        let end = start + egui::vec2(60.0, -40.0);

        // Bare MMB drag pans (moves target, keeps orientation).
        let before_pan = viewport.camera;
        drag_from(&ctx, rect, &mut viewport, start, end);
        assert_ne!(viewport.camera.target, before_pan.target, "MMB drag should pan");
        assert_eq!(
            (viewport.camera.yaw, viewport.camera.pitch),
            (before_pan.yaw, before_pan.pitch),
            "MMB drag should not orbit"
        );

        // Shift + MMB drag orbits (changes orientation, keeps target).
        let before_orbit = viewport.camera;
        let shift = egui::Modifiers { shift: true, ..Default::default() };
        let middle = egui::PointerButton::Middle;
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::ModifiersChanged(shift), egui::Event::PointerMoved(start)],
        );
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::ModifiersChanged(shift), pointer_button(start, middle, true)],
        );
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![
                egui::Event::ModifiersChanged(shift),
                egui::Event::PointerMoved(start.lerp(end, 0.5)),
            ],
        );
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::ModifiersChanged(shift), egui::Event::PointerMoved(end)],
        );
        run_viewport_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::ModifiersChanged(shift), pointer_button(end, middle, false)],
        );
        assert_ne!(
            (viewport.camera.yaw, viewport.camera.pitch),
            (before_orbit.yaw, before_orbit.pitch),
            "Shift+MMB drag should orbit"
        );
        assert_eq!(viewport.camera.target, before_orbit.target, "Shift+MMB drag should not pan");
    }

    #[test]
    fn navigation_gestures_over_viewport_chrome_move_the_camera_like_empty_viewport() {
        let rect = test_rect();
        let viewport = Viewport::default();
        let controls = gesture_controls(rect, &viewport);
        let empty = rect.min + egui::vec2(20.0, 20.0);
        for gesture in
            [ViewGesture::Pan, ViewGesture::Orbit, ViewGesture::Pinch, ViewGesture::Wheel]
        {
            let (empty_before, expected) = gesture_camera(rect, empty, gesture);
            assert_ne!(
                expected,
                empty_before,
                "{} over empty viewport must move the camera",
                gesture.name(),
            );
            for (name, at) in &controls {
                let (control_before, actual) = gesture_camera(rect, *at, gesture);
                assert_eq!(
                    control_before, empty_before,
                    "each run must start from the same fitted camera",
                );
                assert_eq!(
                    actual,
                    expected,
                    "a {} over {} must navigate the viewport exactly like empty space",
                    gesture.name(),
                    name,
                );
            }
        }
    }

    #[test]
    fn navigation_gestures_over_overlay_panels_still_do_not_move_the_camera() {
        let rect = test_rect();
        let overlay = egui::Rect::from_min_max(egui::pos2(300.0, rect.min.y), rect.max);
        let panel = egui::Rect::from_min_max(egui::pos2(600.0, 350.0), egui::pos2(780.0, 580.0));
        let at = panel.center();
        for gesture in
            [ViewGesture::Pan, ViewGesture::Orbit, ViewGesture::Pinch, ViewGesture::Wheel]
        {
            let (open_before, open) = gesture_camera(rect, at, gesture);
            assert_ne!(
                open,
                open_before,
                "{}: the same point off the panel must be a live viewport gesture",
                gesture.name(),
            );
            let (blocked_before, blocked) =
                gesture_camera_blocked(rect, at, gesture, overlay, &[panel]);
            assert_eq!(
                blocked,
                blocked_before,
                "a {} over an overlay panel must not move the camera",
                gesture.name(),
            );
        }
    }

    #[test]
    fn wheel_and_pinch_over_the_navigator_do_not_act_on_the_navigator() {
        let rect = test_rect();
        let viewport = Viewport::default();
        let chrome = NavigatorChrome::at(rect, viewport.chrome_right_inset);
        let controls = [
            ("compass", chrome.layout.centre),
            ("navigator drag box", navigator_drag_target(&viewport, rect)),
            ("Home", chrome.home.center()),
            ("projection toggle", chrome.projection.center()),
            ("display cog", chrome.display.center()),
        ];
        for gesture in [ViewGesture::Pinch, ViewGesture::Wheel] {
            for (name, at) in controls {
                let ctx = egui::Context::default();
                egui_extras::install_image_loaders(&ctx);
                let mut viewport = framed_viewport();
                viewport.camera.yaw = 0.4;
                viewport.camera.pitch = 0.2;
                let before = viewport.camera;
                let before_view = viewport.view;
                let before_drag = viewport.navigator_drag;
                run_viewport_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(at)]);
                run_viewport_frame(&ctx, rect, &mut viewport, Vec::new());
                run_viewport_frame(&ctx, rect, &mut viewport, gesture.events());
                assert_eq!(
                    viewport.navigator_drag,
                    before_drag,
                    "a {} over {} must not start or turn the navigator",
                    gesture.name(),
                    name,
                );
                assert_eq!(
                    viewport.view,
                    before_view,
                    "a {} over {} must not change the display settings",
                    gesture.name(),
                    name,
                );
                assert_eq!(
                    viewport.camera.target,
                    before.target,
                    "a {} over {} must not snap or orbit the view",
                    gesture.name(),
                    name,
                );
                assert_eq!(viewport.camera.yaw, before.yaw);
                assert_eq!(viewport.camera.pitch, before.pitch);
                assert_eq!(viewport.camera.fov, before.fov);
                assert_ne!(
                    viewport.camera.distance,
                    before.distance,
                    "the viewport still receives the {} over {}",
                    gesture.name(),
                    name,
                );
            }
        }
    }

    #[test]
    fn the_viewport_no_longer_paints_debug_text_overlays() {
        // The Debug window is the only place the camera/GPU diagnostics appear.
        // This guards against the old painter-only overlay coming back.
        let source = include_str!("viewport.rs");
        // Build the names so this test does not match its own literals.
        let layer = ["viewport", "-debug", "-overlay"].concat();
        let draw = ["draw", "_debug", "_overlays"].concat();
        let lines = ["gpu", "_info", "_lines"].concat();
        assert!(!source.contains(&layer));
        assert!(!source.contains(&draw));
        assert!(!source.contains(&lines));
    }

    #[test]
    fn debug_rows_read_the_live_camera_and_existing_gpu_snapshot() {
        let viewport = Viewport::default();
        let camera = viewport.camera_debug_rows();
        assert!(camera.iter().any(|row| row.label == "Yaw"));
        assert_eq!(camera.iter().filter(|row| row.label == "View row").count(), 4);
        let gpu = viewport.gpu_debug_rows(16.7);
        assert!(gpu.iter().any(|row| row.label == "Frame" && row.value.contains("16.7 ms")));
        assert!(gpu.iter().any(|row| row.label == "Tessellation warnings"));
    }

    #[test]
    fn home_frames_the_shared_world_origin() {
        let mut viewport = Viewport::default();
        viewport.camera.target = solidcore_record::Vec3::new(40.0, -25.0, 12.0);
        viewport.camera.distance = 500.0;
        viewport.lens_shift = [0.25, -0.15];
        let full = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1200.0, 800.0));
        let visible = egui::Rect::from_min_max(egui::pos2(400.0, 0.0), full.max);
        let expected = lens_shift_for_visible(full, visible);
        viewport.frame_origin(30.0, f64::from(visible.width() / visible.height()), expected);
        assert_eq!(viewport.camera.target, VIEW_ORIGIN);
        assert_eq!(viewport.lens_shift, expected);
        assert!(expected[0] > 0.0, "visible origin should shift right of full centre");
        let (yaw, pitch) = StandardView::Iso.angles();
        assert_eq!(viewport.camera.yaw, -yaw);
        assert_eq!(viewport.camera.pitch, pitch);
        assert!(viewport.camera.distance > 0.0);
    }

    #[test]
    fn navigator_hit_area_blocks_viewport_picking() {
        let viewport = Viewport::default();
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        assert_eq!(layout.outer.width(), crate::view_navigator::AXIS_VIEW_SIZE);
        assert!(viewport.navigator_pointer_blocked(rect, layout.centre));
        assert!(
            viewport.navigator_pointer_blocked(rect, navigator_home_rect(layout.outer).center())
        );
        assert!(viewport.navigator_pointer_blocked(rect, layout.outer.min));
        assert!(viewport.navigator_pointer_blocked(rect, layout.outer.max));
        assert!(!viewport.navigator_pointer_blocked(rect, layout.outer.min - egui::vec2(1.0, 0.0)));
        assert!(!viewport.navigator_pointer_blocked(rect, egui::pos2(20.0, 20.0)));

        let mut hidden = Viewport::default();
        hidden.set_chrome_visible(false);
        assert!(!hidden.navigator_pointer_blocked(rect, layout.centre));
    }

    #[test]
    fn axis_gizmo_click_uses_the_ported_compass_and_records_its_blockers() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        viewport.last_full = Some(rect);
        viewport.last_visible = Some(rect);
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        let axes = crate::view_navigator::view_axes(&viewport.camera);
        let x_tip = crate::view_navigator::tips(&axes, layout.centre)
            .into_iter()
            .find(|tip| tip.0 == "x")
            .expect("x tip")
            .2;

        let hover =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(x_tip)]);
        assert_eq!(hover.cursor, egui::CursorIcon::PointingHand);
        let press = run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(x_tip, true)]);
        let release =
            run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(x_tip, false)]);
        assert_ne!(press.cursor, egui::CursorIcon::None);
        assert_ne!(release.cursor, egui::CursorIcon::None);
        assert!(cursor_warps(&release).is_empty(), "a plain tip click never warps the pointer");
        assert!(!viewport.navigator_drag.moving);
        assert!(
            viewport.camera.back().dist(solidcore_record::Vec3::X) < 1e-5,
            "the X tip looks from +X: {:?}",
            viewport.camera.back()
        );
        let blockers = viewport.interaction_blockers();
        assert!(blockers.contains(&layout.outer), "the whole navigator box blocks picking");
        let home_rect = navigator_home_rect(layout.outer);
        assert!(blockers.contains(&home_rect), "the Home button blocks picking");

        // Home returns to the isometric framing through our camera path.
        let hover = run_axis_frame(
            &ctx,
            rect,
            &mut viewport,
            vec![egui::Event::PointerMoved(home_rect.center())],
        );
        assert_eq!(hover.cursor, egui::CursorIcon::PointingHand);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(home_rect.center(), true)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(home_rect.center(), false)]);
        assert_eq!(viewport.camera.yaw, Camera::default().yaw);
        assert_eq!(viewport.camera.pitch, Camera::default().pitch);
        assert!(!viewport.navigator_drag.moving);
    }

    fn expected_home_rect(outer: egui::Rect) -> egui::Rect {
        let icon = egui::Rect::from_min_size(
            egui::pos2(outer.right() - 18.0, outer.bottom() + 10.0),
            egui::vec2(18.0, 18.0),
        );
        egui::Rect::from_center_size(icon.center(), egui::vec2(30.0, 30.0))
    }

    fn expected_perspective_rect(home: egui::Rect, outer: egui::Rect) -> egui::Rect {
        let icon = egui::Rect::from_min_size(
            egui::pos2(outer.right() - 18.0, home.bottom() + 10.0),
            egui::vec2(18.0, 18.0),
        );
        egui::Rect::from_center_size(icon.center(), egui::vec2(30.0, 30.0))
    }

    #[test]
    fn home_button_sits_under_the_navigator_and_above_the_projection_toggle() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        run_axis_frame(&ctx, rect, &mut viewport, Vec::new());
        let blockers = viewport.interaction_blockers();
        assert_eq!(blockers.len(), 4, "compass, Home, projection and display: {blockers:?}");
        let home = blockers[1];
        let perspective = blockers[2];
        assert_eq!(home, expected_home_rect(layout.outer));
        assert_eq!(perspective, expected_perspective_rect(home, layout.outer));
        let icon = egui::Rect::from_center_size(home.center(), egui::vec2(18.0, 18.0));
        assert_eq!(
            icon.right(),
            layout.outer.right(),
            "the icon shares the compass box's right edge"
        );
        assert_eq!(icon.top(), layout.outer.bottom() + 10.0, "10 points below the compass box");
        let perspective_icon =
            egui::Rect::from_center_size(perspective.center(), egui::vec2(18.0, 18.0));
        assert_eq!(
            perspective_icon.top(),
            home.bottom() + 10.0,
            "the projection icon follows Home's 30-point rect by 10 points"
        );
    }

    #[test]
    fn clicking_the_home_button_frames_the_isometric_view() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        viewport.last_full = Some(rect);
        viewport.last_visible = Some(rect);
        viewport.camera.yaw = 0.7;
        viewport.camera.pitch = 0.2;
        viewport.camera.distance = 900.0;
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        let home = expected_home_rect(layout.outer);
        run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(home.center())]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(home.center(), true)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(home.center(), false)]);
        assert_eq!(viewport.camera.yaw, Camera::default().yaw);
        assert_eq!(viewport.camera.pitch, Camera::default().pitch);
        assert_eq!(viewport.camera.distance, Camera::default().distance);
    }

    #[test]
    fn the_home_button_blocks_viewport_picking() {
        let viewport = Viewport::default();
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        let home = expected_home_rect(layout.outer);
        assert!(viewport.navigator_pointer_blocked(rect, home.center()));
    }

    #[test]
    fn the_compass_no_longer_owns_a_home_click() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        viewport.last_full = Some(rect);
        viewport.last_visible = Some(rect);
        viewport.camera.yaw = 0.7;
        viewport.camera.pitch = 0.2;
        viewport.camera.distance = 900.0;
        let before = viewport.camera;
        let layout = crate::view_navigator::layout(rect, viewport.chrome_right_inset);
        let old_chip = layout.centre + egui::vec2(-37.0, -37.0);
        run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(old_chip)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(old_chip, true)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(old_chip, false)]);
        assert_eq!(viewport.camera, before, "the compass has no Home hit area");
    }

    #[test]
    fn navigator_hover_shows_the_grab_cursor_over_its_box() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        let at = navigator_drag_target(&viewport, rect);
        let frame = run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(at)]);
        assert_eq!(frame.cursor, egui::CursorIcon::Grab);
    }

    #[test]
    fn navigator_drag_hides_the_pointer_and_release_warp_restores_it() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        let start = navigator_drag_target(&viewport, rect);
        let moved = start + egui::vec2(45.0, 8.0);
        let press = |at, pressed| navigator_press(at, pressed);

        let hover =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
        assert_eq!(hover.cursor, egui::CursorIcon::Grab);
        let pressed = run_axis_frame(&ctx, rect, &mut viewport, vec![press(start, true)]);
        assert_ne!(pressed.cursor, egui::CursorIcon::None, "a press alone shows the pointer");
        assert!(!viewport.navigator_drag.moving, "the threshold has not been passed");

        let dragging =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(moved)]);
        assert_eq!(dragging.cursor, egui::CursorIcon::None, "the orbit drag hides the pointer");
        assert!(viewport.navigator_drag.moving);
        assert_eq!(viewport.navigator_drag.start, Some(start));

        let held = run_axis_frame(&ctx, rect, &mut viewport, Vec::new());
        assert_eq!(held.cursor, egui::CursorIcon::None, "hidden on every frame of the drag");

        let released = run_axis_frame(&ctx, rect, &mut viewport, vec![press(moved, false)]);
        assert_ne!(released.cursor, egui::CursorIcon::None, "release shows the pointer again");
        assert!(!viewport.navigator_drag.moving);
        assert!(viewport.navigator_drag.at.is_none());
        assert_eq!(cursor_warps(&released), vec![start], "release warps to where the drag began");

        let after = run_axis_frame(&ctx, rect, &mut viewport, Vec::new());
        assert_ne!(after.cursor, egui::CursorIcon::None);
        assert!(cursor_warps(&after).is_empty());
    }

    #[test]
    fn a_lost_or_unfocused_drag_shows_the_pointer_again() {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut viewport = Viewport::default();
        let start = navigator_drag_target(&viewport, rect);
        let moved = start + egui::vec2(45.0, 8.0);

        // The pointer is lost mid-drag.
        run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(start, true)]);
        let dragging =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(moved)]);
        assert_eq!(dragging.cursor, egui::CursorIcon::None);
        let gone = run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerGone]);
        assert_ne!(gone.cursor, egui::CursorIcon::None, "a lost drag shows the pointer");
        assert!(!viewport.navigator_drag.moving);
        assert!(viewport.navigator_drag.at.is_none());
        assert!(viewport.navigator_drag.start.is_none());

        // The window loses focus mid-drag.
        run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(start, true)]);
        let dragging =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(moved)]);
        assert_eq!(dragging.cursor, egui::CursorIcon::None);
        let unfocused = run_axis_frame_focused(&ctx, rect, &mut viewport, Vec::new(), false);
        assert_ne!(unfocused.cursor, egui::CursorIcon::None, "focus loss shows the pointer");
        assert!(!viewport.navigator_drag.moving);
        assert!(viewport.navigator_drag.at.is_none());

        // A drag state reset is the same one-state path: hiding follows it.
        run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(start)]);
        run_axis_frame(&ctx, rect, &mut viewport, vec![navigator_press(start, true)]);
        let dragging =
            run_axis_frame(&ctx, rect, &mut viewport, vec![egui::Event::PointerMoved(moved)]);
        assert_eq!(dragging.cursor, egui::CursorIcon::None);
        viewport.navigator_drag = crate::view_navigator::Drag::default();
        let reset = run_axis_frame(&ctx, rect, &mut viewport, Vec::new());
        assert_ne!(reset.cursor, egui::CursorIcon::None, "a reset drag shows the pointer");
    }

    #[test]
    fn projection_toggle_swaps_between_lattice_icons() {
        let (perspective, perspective_uri) = projection_icon(true);
        let (orthographic, orthographic_uri) = projection_icon(false);
        assert_ne!(perspective, orthographic);
        assert_ne!(perspective_uri, orthographic_uri);
        assert!(std::str::from_utf8(perspective).unwrap().contains("M5.854 4H18.146"));
        assert!(std::str::from_utf8(orthographic).unwrap().contains("M3 3H21V21H3Z"));
    }

    #[test]
    fn projection_toggle_preserves_target_rotation_and_half_height() {
        let mut viewport = Viewport::default();
        viewport.camera.target = solidcore_record::Vec3::new(12.0, -4.0, 7.0);
        viewport.camera.yaw = 0.4;
        viewport.camera.pitch = 0.3;
        viewport.camera.roll = 0.2;
        viewport.camera.distance = 100.0;
        viewport.camera.fov = 0.0;
        let target = viewport.camera.target;
        let before = viewport.camera.half_height();
        viewport.toggle_projection();
        assert!(viewport.camera.fov > 0.0);
        assert_eq!(viewport.camera.target, target);
        assert_eq!(viewport.camera.yaw, 0.4);
        assert_eq!(viewport.camera.pitch, 0.3);
        assert_eq!(viewport.camera.roll, 0.2);
        assert!((viewport.camera.half_height() - before).abs() < 1e-9);

        let perspective_half = viewport.camera.half_height();
        viewport.toggle_projection();
        assert_eq!(viewport.camera.fov, 0.0);
        assert_eq!(viewport.camera.target, target);
        assert!((viewport.camera.half_height() - perspective_half).abs() < 1e-9);
    }

    #[test]
    fn zebra_is_an_active_display_override() {
        let mut view = ViewSettings::default();
        assert!(!view.any_extra());
        view.zebra = true;
        assert!(view.any_extra());
        assert_eq!(view.effective_surface_analysis(), SurfaceAnalysisMode::Zebra);
    }

    #[test]
    fn surface_analysis_modes_and_uniform_encoding() {
        let mut view = ViewSettings::default();
        assert_eq!(view.surface_analysis, SurfaceAnalysisMode::None);
        assert_eq!(view.zebra_stripes, 14.0);
        assert_eq!(view.draft_angle_deg, 2.0);
        assert_eq!(view.surface_analysis_uniforms(), (0, 0.0));
        assert!(!view.any_extra());

        view.surface_analysis = SurfaceAnalysisMode::Zebra;
        view.zebra_stripes = 22.0;
        assert!(view.any_extra());
        assert_eq!(view.surface_analysis_uniforms(), (1, 22.0));

        view.surface_analysis = SurfaceAnalysisMode::Curvature;
        assert!(view.any_extra());
        assert_eq!(view.surface_analysis_uniforms(), (2, 120.0));
        view.curvature_scale = 250.0;
        assert_eq!(view.surface_analysis_uniforms(), (2, 250.0));

        view.surface_analysis = SurfaceAnalysisMode::DraftAngle;
        view.draft_angle_deg = 3.5;
        assert!(view.any_extra());
        assert_eq!(view.surface_analysis_uniforms(), (3, 3.5));

        // Legacy serialized settings without the new fields keep their defaults.
        let legacy: ViewSettings =
            serde_json::from_str(r#"{"edges":true}"#).expect("legacy settings parse");
        assert_eq!(legacy.surface_analysis, SurfaceAnalysisMode::None);
        assert_eq!(legacy.zebra_stripes, 14.0);
        assert_eq!(legacy.draft_angle_deg, 2.0);
    }

    #[test]
    fn grid_defaults_on_and_old_settings_keep_it_on() {
        assert!(ViewSettings::default().grid);
        // Settings saved before the field existed must load with the grid on.
        let legacy: ViewSettings =
            serde_json::from_str(r#"{"edges":false}"#).expect("legacy settings parse");
        assert!(legacy.grid);
        let explicit: ViewSettings =
            serde_json::from_str(r#"{"grid":false}"#).expect("grid setting parses");
        assert!(!explicit.grid);
        assert!(explicit.any_extra(), "grid off is an active display override");
    }

    #[test]
    fn grid_visibility_is_one_shared_decision() {
        let mut view = ViewSettings::default();
        assert!(draws_grid(&view));
        view.grid = false;
        assert!(!draws_grid(&view), "the GPU grid and axis passes must stay off");
    }

    #[test]
    fn grid_off_produces_no_cpu_grid_lines() {
        let display = crate::adapter::DisplayMesh {
            mesh: std::sync::Arc::new(solidcraft_geom::Mesh::default()),
            lods: Vec::new(),
            face_ids: Vec::new(),
            exact_normals: false,
            face_colors: Vec::new(),
            body_ids: Vec::new(),
            edges: Vec::new(),
            comparison: None,
            selection_edges: None,
            radius: 10.0,
            center: Vec3::ZERO,
        };
        let camera = Camera::default();
        let mut view = ViewSettings::default();
        assert!(!scene_for(&display, &camera, 0, &view).grid.is_empty());
        view.grid = false;
        assert!(scene_for(&display, &camera, 0, &view).grid.is_empty());
    }

    #[test]
    fn toggling_grid_only_repaints_the_viewport() {
        let mut viewport = Viewport::default();
        viewport.dirty = false;
        let mut view = viewport.view();
        view.grid = false;
        viewport.set_view(view);
        assert!(viewport.dirty, "the grid toggle must repaint the viewport");
        assert!(!viewport.plan_set_staged, "the grid toggle must not restage the plan set");
    }

    #[test]
    fn changing_the_display_mesh_clears_edge_highlights() {
        let mut viewport = Viewport::default();
        viewport.selected_edges.insert("edge:0".into());
        viewport.hovered_edge = Some("edge:1".into());
        viewport.set_mesh(Some(&NodeMesh::default()));
        assert!(viewport.selected_edges.is_empty());
        assert!(viewport.hovered_edge.is_none());
    }

    #[test]
    fn overlays_follow_the_preview_transform_and_retire_it_with_new_meshes() {
        let mut viewport = Viewport::default();
        viewport.set_mesh(Some(&NodeMesh::default()));
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let point = solidcore_record::Vec3::new(1.0, 0.5, 0.0);
        let shift = solidcore_record::Vec3::new(4.0, 0.0, 0.0);
        let shifted =
            viewport.project_to_viewport(point + shift, rect).expect("shifted point projects");
        let mut preview = [[0.0f32; 4]; 4];
        for (axis, column) in preview.iter_mut().enumerate() {
            column[axis] = 1.0;
        }
        preview[3][0] = shift.x as f32;
        viewport.preview_transform = Some(preview);
        let previewed =
            viewport.project_to_viewport(point, rect).expect("previewed point projects");
        // Drawing a previewed point must equal drawing the moved point, so mesh
        // overlays cannot drift away from the shaded solid during a drag.
        assert!((previewed - shifted).length() < 1.0e-3, "{previewed:?} {shifted:?}");
        // The kernel result is authoritative and retires the preview.
        viewport.set_mesh(Some(&NodeMesh::default()));
        assert!(viewport.preview_transform.is_none());
    }

    #[test]
    fn edge_pick_distance_is_screen_space() {
        let a = egui::pos2(0.0, 0.0);
        let b = egui::pos2(20.0, 0.0);
        assert!(distance_to_segment(egui::pos2(10.0, 3.0), a, b) - 3.0 < 1.0e-6);
        assert!(distance_to_segment(egui::pos2(-5.0, 0.0), a, b) - 5.0 < 1.0e-6);
        assert!(distance_to_segment(egui::pos2(25.0, 0.0), a, b) - 5.0 < 1.0e-6);
    }

    #[cfg(not(feature = "gpu-viewport"))]
    #[test]
    fn face_pick_returns_the_solidcore_face_group() {
        let mesh = solidcraft_geom::Mesh {
            positions: vec![
                solidcore_record::Vec3::new(-1.0, -1.0, 0.0),
                solidcore_record::Vec3::new(1.0, -1.0, 0.0),
                solidcore_record::Vec3::new(1.0, 1.0, 0.0),
            ],
            normals: vec![solidcore_record::Vec3::Z; 3],
            triangles: vec![[0, 1, 2]],
            tri_face: vec![0],
            edges: Vec::new(),
            display_only_edges: false,
            seams: Vec::new(),
            smooth_edges: Vec::new(),
            sharp_edges: Vec::new(),
            edge_faces: Vec::new(),
        };
        let picked = raycast_face(
            &mesh,
            &["body:0:face:9".to_owned()],
            solidcore_record::Vec3::new(0.0, 0.0, 5.0),
            solidcore_record::Vec3::new(0.0, 0.0, -1.0),
        );
        assert_eq!(picked.as_deref(), Some("body:0:face:9"));
    }

    #[test]
    fn fitting_an_empty_display_mesh_does_not_zoom_to_unit_radius() {
        let mut viewport = Viewport::default();
        viewport.set_mesh(Some(&NodeMesh::default()));
        assert_eq!(
            viewport.camera.distance,
            Camera::default().distance,
            "an empty mesh has no 3D bounds and must not fit to radius 1.0 (distance 3.0)",
        );
    }

    #[test]
    fn mesh_update_can_preserve_the_camera() {
        let mut viewport = Viewport::default();
        viewport.camera.target = solidcore_record::Vec3::new(12.0, -4.0, 3.0);
        viewport.camera.distance = 73.0;
        viewport.camera.yaw = 0.6;
        viewport.camera.pitch = 0.3;
        let before = (
            viewport.camera.target,
            viewport.camera.distance,
            viewport.camera.yaw,
            viewport.camera.pitch,
        );
        viewport.set_mesh_preserving_camera(Some(&NodeMesh::default()));
        let after = (
            viewport.camera.target,
            viewport.camera.distance,
            viewport.camera.yaw,
            viewport.camera.pitch,
        );
        assert_eq!(before, after);
    }

    /// Face-colours used to disable the plan path and fall back to the CPU
    /// object mesh. Plan-only evaluation leaves that mesh with edges but no
    /// triangles, so the fallback renders a wireframe. Face-colours is now a
    /// table fill and must keep the plan renderer enabled.
    #[test]
    fn face_colours_do_not_disable_the_plan_path() {
        let (enabled, colour) = plan_draw_state(false, true, false);
        assert!(enabled, "face-colours mode must keep drawing the plan set");
        assert_eq!(colour, None);
        assert!(!plan_draw_state(true, true, false).0, "no plans, no plan draw");
        assert_eq!(
            plan_draw_state(false, false, true).1,
            Some(DEFAULT_FACE_COLOUR),
            "ignore-look still replaces every face with the override",
        );
    }

    #[test]
    fn clearing_a_document_evicts_plan_state() {
        let mut viewport = Viewport::default();
        viewport.plans = vec![nodecraft_display::PlanInstance {
            target: "old-project".into(),
            plan: std::sync::Arc::new(nodecraft_layers::tess::TessPlan::default()),
            face_colors: Vec::new(),
            material: None,
            body: 0,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: std::sync::Arc::from(Vec::new()),
            edge_classes: std::sync::Arc::from(Vec::new()),
            provenance: Default::default(),
            face_origins: Default::default(),
        }];
        viewport.set_feature_ghost_plans(vec![nodecraft_display::PlanInstance {
            target: "old-ghost".into(),
            plan: std::sync::Arc::new(nodecraft_layers::tess::TessPlan::default()),
            face_colors: Vec::new(),
            material: None,
            body: 0,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: std::sync::Arc::from(Vec::new()),
            edge_classes: std::sync::Arc::from(Vec::new()),
            provenance: Default::default(),
            face_origins: Default::default(),
        }]);
        viewport.clear_document_display();
        assert!(viewport.plans.is_empty(), "closed project kept its plans");
        assert!(viewport.feature_ghost_plans.is_empty(), "closed project kept ghost plans");
        assert!(viewport.display.is_none(), "closed project kept its display mesh");
    }

    #[cfg(not(feature = "gpu-viewport"))]
    #[test]
    fn face_picking_uses_plan_brep_face_ids() {
        let mut face = nodecraft_layers::tess::FacePlan::default();
        face.face = 7;
        face.positions = vec![
            nodecraft_solidcore::scx_num::vector3d::Point3::new(0.0, 0.0, 0.0),
            nodecraft_solidcore::scx_num::vector3d::Point3::new(1.0, 0.0, 0.0),
            nodecraft_solidcore::scx_num::vector3d::Point3::new(0.0, 1.0, 0.0),
        ];
        face.triangles = vec![[0, 1, 2]];
        let mut plan = nodecraft_layers::tess::TessPlan::default();
        plan.faces = vec![face];
        let display = crate::adapter::DisplayMesh {
            mesh: std::sync::Arc::new(solidcraft_geom::Mesh {
                positions: vec![
                    solidcore_record::Vec3::ZERO,
                    solidcore_record::Vec3::X,
                    solidcore_record::Vec3::Y,
                ],
                normals: vec![solidcore_record::Vec3::Z; 3],
                triangles: vec![[0, 1, 2]],
                tri_face: vec![0],
                edges: Vec::new(),
                display_only_edges: false,
                seams: Vec::new(),
                smooth_edges: Vec::new(),
                sharp_edges: Vec::new(),
                edge_faces: Vec::new(),
            }),
            lods: Vec::new(),
            face_ids: vec!["display-only".into()],
            exact_normals: false,
            face_colors: Vec::new(),
            body_ids: Vec::new(),
            edges: Vec::new(),
            comparison: None,
            selection_edges: None,
            radius: 1.0,
            center: solidcore_record::Vec3::ZERO,
        };
        let mut viewport = Viewport::default();
        viewport.display = Some(display);
        viewport.plans = vec![nodecraft_display::PlanInstance {
            target: "input".into(),
            plan: std::sync::Arc::new(plan),
            face_colors: Vec::new(),
            material: None,
            body: 0,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: std::sync::Arc::from(Vec::new()),
            edge_classes: std::sync::Arc::from(Vec::new()),
            provenance: Default::default(),
            face_origins: Default::default(),
        }];
        assert_eq!(viewport.plan_face_ids().expect("ids"), vec!["face:7"]);
    }

    #[test]
    fn edit_ghost_plan_edges_are_body_scoped_brep_edges() {
        use nodecraft_solidcore::scx_num::vector3d::Point3;
        let mut first = nodecraft_layers::tess::TessPlan::default();
        first.edges = vec![vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)]];
        let mut second = nodecraft_layers::tess::TessPlan::default();
        second.edges = vec![vec![Point3::new(0.0, 1.0, 0.0), Point3::new(1.0, 1.0, 0.0)]];
        let plan = |plan| nodecraft_display::PlanInstance {
            target: "input".into(),
            plan: std::sync::Arc::new(plan),
            face_colors: Vec::new(),
            material: None,
            body: 0,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: std::sync::Arc::from(vec![Some("edge:0".to_owned())]),
            edge_classes: std::sync::Arc::from(Vec::new()),
            provenance: Default::default(),
            face_origins: Default::default(),
        };
        let mut viewport = Viewport::default();
        viewport.set_edit_ghost_plans(vec![plan(first), plan(second)]);
        assert_eq!(viewport.edit_ghost_edges.len(), 2);
        assert_eq!(viewport.edit_ghost_edges[0].id, "body:0:edge:0");
        assert_eq!(viewport.edit_ghost_edges[1].id, "body:1:edge:0");
    }

    #[test]
    fn feature_edge_picking_ignores_the_downstream_display_edges() {
        let display = crate::adapter::DisplayMesh {
            mesh: std::sync::Arc::new(solidcraft_geom::Mesh::default()),
            lods: Vec::new(),
            face_ids: Vec::new(),
            exact_normals: false,
            face_colors: Vec::new(),
            body_ids: Vec::new(),
            edges: vec![crate::adapter::DisplayEdge {
                id: "edge:downstream".into(),
                points: vec![solidcore_record::Vec3::ZERO, solidcore_record::Vec3::X],
                midpoint: [0.5, 0.0, 0.0],
                class: nodecraft_layers::PlanEdgeClass::NORMAL,
            }],
            comparison: None,
            selection_edges: None,
            radius: 1.0,
            center: solidcore_record::Vec3::ZERO,
        };
        let mut viewport = Viewport::default();
        viewport.display = Some(display);
        viewport.edit_ghost_transform = Some([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        viewport.edit_ghost_edges = vec![crate::adapter::DisplayEdge {
            id: "body:0:edge:0".into(),
            points: vec![solidcore_record::Vec3::ZERO, solidcore_record::Vec3::Y],
            midpoint: [0.0, 0.5, 0.0],
            class: nodecraft_layers::PlanEdgeClass::NORMAL,
        }];
        let ids = viewport.edge_ids();
        assert_eq!(ids.len(), 1);
        assert!(ids.contains("body:0:edge:0"));
        assert!(!ids.contains("edge:downstream"));
    }

    #[test]
    fn quality_detail_uses_threshold_hysteresis() {
        let display = crate::adapter::DisplayMesh {
            mesh: std::sync::Arc::new(solidcraft_geom::Mesh::default()),
            lods: Vec::new(),
            face_ids: Vec::new(),
            exact_normals: false,
            face_colors: Vec::new(),
            body_ids: Vec::new(),
            edges: Vec::new(),
            comparison: None,
            selection_edges: None,
            radius: 10.0,
            center: solidcore_record::Vec3::ZERO,
        };
        let mut viewport = Viewport::default();
        viewport.display = Some(display);
        viewport.camera_fit = true;
        viewport.camera.distance = 45.0; // ratio 4.5 -> tier 1
        assert_eq!(viewport.quality_detail(), Some(1));
        viewport.camera.distance = 39.0; // ratio 3.9 is inside the deadband
        assert_eq!(viewport.quality_detail(), Some(1));
        viewport.camera.distance = 35.0; // ratio 3.5 crosses the 4.0 boundary
        assert_eq!(viewport.quality_detail(), Some(2));
    }

    fn view_snapshot(dist: f64, visible: [f32; 2], lens: [f32; 2]) -> ViewSnapshot {
        ViewSnapshot {
            camera: Camera { distance: dist, ..Camera::default() },
            lens_shift: lens,
            camera_fit: true,
            quality_detail: Some(2),
            full: visible,
            visible,
        }
    }

    #[test]
    fn view_snapshot_keeps_the_pending_restore_rects() {
        let mut viewport = Viewport::default();
        let snapshot = view_snapshot(10.0, [800.0, 400.0], [0.0, 0.0]);
        viewport.restore_view(snapshot);
        let saved = viewport.view_snapshot().expect("snapshot");
        assert_eq!(saved.visible, [800.0, 400.0]);
    }

    #[test]
    fn restoring_at_the_same_size_keeps_the_camera() {
        let mut viewport = Viewport::default();
        viewport.restore_view(view_snapshot(10.0, [800.0, 600.0], [0.0, 0.0]));
        let full = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        viewport.apply_pending_view_restore(full, full);
        assert_eq!(viewport.camera.distance, 10.0);
        assert_eq!(viewport.quality_detail, Some(2));
    }

    #[test]
    fn restoring_narrower_zooms_out_by_the_aspect_ratio() {
        let mut viewport = Viewport::default();
        viewport.restore_view(view_snapshot(10.0, [800.0, 400.0], [0.0, 0.0]));
        let full = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(600.0, 600.0));
        viewport.apply_pending_view_restore(full, full);
        assert!((viewport.camera.distance - 20.0).abs() < 1.0e-9);
    }

    #[test]
    fn restoring_wider_keeps_the_distance() {
        let mut viewport = Viewport::default();
        viewport.restore_view(view_snapshot(10.0, [600.0, 600.0], [0.0, 0.0]));
        let full = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1200.0, 600.0));
        viewport.apply_pending_view_restore(full, full);
        assert_eq!(viewport.camera.distance, 10.0);
    }

    #[test]
    fn restoring_lens_shift_recentres_on_the_new_visible_rect() {
        let mut viewport = Viewport::default();
        viewport.restore_view(view_snapshot(10.0, [800.0, 600.0], [0.25, -0.1]));
        let full = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 700.0));
        let visible = egui::Rect::from_min_max(egui::pos2(200.0, 0.0), egui::pos2(1000.0, 700.0));
        viewport.apply_pending_view_restore(full, visible);
        assert_eq!(viewport.lens_shift, lens_shift_for_visible(full, visible));
    }

    #[test]
    fn edge_width_defaults_to_the_old_standard_width() {
        assert_eq!(ViewSettings::default().edge_width_px, 1.0);
        assert_eq!(default_edge_width_px(), 1.0);
    }

    #[test]
    fn old_settings_without_edge_width_get_the_default() {
        let view: ViewSettings =
            serde_json::from_value(serde_json::json!({})).expect("old settings");
        assert_eq!(view.edge_width_px, default_edge_width_px());
        assert!(
            !view.any_extra(),
            "the default edge width must not switch on an extra display path",
        );
    }

    #[test]
    fn old_settings_without_show_seam_edges_default_off() {
        let view: ViewSettings =
            serde_json::from_value(serde_json::json!({})).expect("old settings");
        assert!(!view.show_seam_edges);
        assert!(!view.any_extra(), "the default must not look like a custom view");
        let explicit: ViewSettings =
            serde_json::from_str(r#"{"show_seam_edges":true}"#).expect("seam setting parses");
        assert!(explicit.show_seam_edges);
        assert!(explicit.any_extra(), "showing seams is an active display override");
    }

    #[test]
    fn old_settings_without_lighting_section_or_edge_style_get_defaults() {
        let view: ViewSettings =
            serde_json::from_value(serde_json::json!({})).expect("old settings");
        assert_eq!(view.direct_intensity, 1.0);
        assert_eq!(view.ambient_intensity, 1.0);
        assert_eq!(view.edge_style, EdgeStyle::Auto);
        assert!(!view.clip_enabled);
        assert_eq!(view.clip_axis, ClipAxis::Z);
        assert_eq!(view.clip_position, 0.5);
        assert!(!view.clip_flip);
        assert!(view.clip_cap);
        assert!(!view.any_extra());
    }

    #[test]
    fn view_settings_any_extra_tracks_new_controls() {
        assert!(!ViewSettings::default().any_extra());

        let mut view = ViewSettings::default();
        view.edge_style = EdgeStyle::Light;
        assert!(view.any_extra());

        let mut view = ViewSettings::default();
        view.direct_intensity = 1.25;
        assert!(view.any_extra());

        let mut view = ViewSettings::default();
        view.ambient_intensity = 0.5;
        assert!(view.any_extra());

        let mut view = ViewSettings::default();
        view.clip_enabled = true;
        assert!(view.any_extra());
    }

    #[test]
    fn set_named_view_orients_camera_distinctly_without_resetting_to_iso() {
        let mut viewport = Viewport::default();
        viewport.set_mesh(Some(&test_quad_mesh()));
        assert!(viewport.set_named_view("iso"));
        let iso = (viewport.camera.yaw, viewport.camera.pitch);
        let fitted_distance = viewport.camera.distance;

        viewport.camera.distance = fitted_distance * 2.5;
        viewport.camera.roll = 0.25;
        assert!(viewport.set_named_view("top"));
        let top = (viewport.camera.yaw, viewport.camera.pitch);
        assert_eq!(viewport.camera.roll, 0.0);
        assert_eq!(viewport.camera.distance, fitted_distance);

        assert!(viewport.set_named_view("front"));
        let front = (viewport.camera.yaw, viewport.camera.pitch);
        assert_ne!(top, iso, "top view must not reset back to isometric");
        assert_ne!(top, front, "top view must differ from front view");
        assert_ne!(front, iso, "front view must differ from isometric");
        assert!(!viewport.set_named_view("unknown-view"));

        // With no geometry, set_named_view still applies orientation instead of
        // resetting to Camera::default().
        let mut empty = Viewport::default();
        assert!(empty.set_named_view("top"));
        assert_eq!((empty.camera.yaw, empty.camera.pitch), top);
        assert!(empty.set_named_view("front"));
        assert_eq!((empty.camera.yaw, empty.camera.pitch), front);
    }

    fn provenance_plan(
        provenance: &[&str],
        face_origins: &[Option<&str>],
    ) -> nodecraft_display::PlanInstance {
        nodecraft_display::PlanInstance {
            target: "out".into(),
            plan: std::sync::Arc::new(nodecraft_layers::tess::TessPlan::default()),
            face_colors: Vec::new(),
            material: None,
            body: 0,
            placement: nodecraft_display::Placement::identity(),
            edge_ids: std::sync::Arc::from(Vec::new()),
            edge_classes: std::sync::Arc::from(Vec::new()),
            provenance: std::sync::Arc::from(
                provenance.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
            ),
            face_origins: std::sync::Arc::from(
                face_origins.iter().map(|o| o.map(|s| s.to_owned())).collect::<Vec<_>>(),
            ),
        }
    }

    #[test]
    fn provenance_secondary_click_drag_threshold() {
        let mut tracker = SecondaryClickTracker::default();

        // Stationary click (0 px) -> emits release position.
        tracker.on_press(egui::pos2(100.0, 100.0), false);
        assert_eq!(tracker.on_release(egui::pos2(100.0, 100.0)), Some(egui::pos2(100.0, 100.0)));

        // Small jitter (< 4 px) -> still a clean click.
        tracker.on_press(egui::pos2(100.0, 100.0), false);
        tracker.on_move(egui::pos2(102.0, 102.0)); // ~2.83 px < 4.0 px
        assert_eq!(tracker.on_release(egui::pos2(102.0, 102.0)), Some(egui::pos2(102.0, 102.0)));

        // Exact threshold (>= 4 px) -> treated as camera drag, never opens menu.
        tracker.on_press(egui::pos2(100.0, 100.0), false);
        tracker.on_move(egui::pos2(104.0, 100.0));
        assert_eq!(tracker.on_release(egui::pos2(104.0, 100.0)), None);

        // Drag out and return to origin -> max travel >= 4 px, still treated as drag!
        tracker.on_press(egui::pos2(100.0, 100.0), false);
        tracker.on_move(egui::pos2(140.0, 100.0));
        tracker.on_move(egui::pos2(100.5, 100.0));
        assert_eq!(tracker.on_release(egui::pos2(100.5, 100.0)), None);

        // Blocked press (e.g. over overlay/chrome) -> never emits click.
        tracker.on_press(egui::pos2(100.0, 100.0), true);
        assert_eq!(tracker.on_release(egui::pos2(100.0, 100.0)), None);
    }

    #[test]
    fn provenance_resolution_for_face_object_and_edge() {
        let body0 = provenance_plan(
            &["box_1", "fillet_1", "translate_1", "output_1"],
            &[Some("box_1"), Some("fillet_1"), None],
        );
        let body1 = provenance_plan(&["cyl_1", "output_1"], &[None]);
        let plans = vec![body0, body1];

        // Face with explicit origin -> ProvenancePickKind::Face, primary = face creator.
        let fillet_face = resolve_face_provenance(&plans, 0, 1).expect("fillet face");
        assert_eq!(fillet_face.kind, ProvenancePickKind::Face);
        assert_eq!(fillet_face.primary_node, "fillet_1");
        assert_eq!(fillet_face.trail, vec!["box_1", "fillet_1", "translate_1", "output_1"]);

        // Face without specific origin -> ProvenancePickKind::Object, primary = latest body node.
        let untagged_face = resolve_face_provenance(&plans, 0, 2).expect("object fallback");
        assert_eq!(untagged_face.kind, ProvenancePickKind::Object);
        assert_eq!(untagged_face.primary_node, "output_1");
        assert_eq!(untagged_face.trail, vec!["box_1", "fillet_1", "translate_1", "output_1"]);

        // Multi-body face id parsing + resolution.
        let (b, f) = parse_face_body_and_index("body:1:face:0").expect("multi-body face");
        let body1_pick = resolve_face_provenance(&plans, b, f).expect("body 1 pick");
        assert_eq!(body1_pick.kind, ProvenancePickKind::Object);
        assert_eq!(body1_pick.primary_node, "output_1");
        assert_eq!(body1_pick.trail, vec!["cyl_1", "output_1"]);

        // Edge pick resolution for single and multi-body edge ids.
        let edge0 = resolve_edge_provenance(&plans, "edge:3").expect("edge 0");
        assert_eq!(edge0.kind, ProvenancePickKind::Edge);
        assert_eq!(edge0.primary_node, "output_1");
        assert_eq!(edge0.trail, vec!["box_1", "fillet_1", "translate_1", "output_1"]);

        let edge1 = resolve_edge_provenance(&plans, "body:1:edge:0").expect("edge 1");
        assert_eq!(edge1.kind, ProvenancePickKind::Edge);
        assert_eq!(edge1.primary_node, "output_1");
        assert_eq!(edge1.trail, vec!["cyl_1", "output_1"]);

        // Body with empty provenance returns None.
        let empty = vec![provenance_plan(&[], &[])];
        assert!(resolve_face_provenance(&empty, 0, 0).is_none());
        assert!(resolve_edge_provenance(&empty, "edge:0").is_none());
    }

    #[test]
    fn provenance_menu_state_transitions_and_selection_mode_reset() {
        let mut viewport = Viewport::default();
        viewport.set_node_labels(std::collections::HashMap::from([
            ("sketch_1".into(), "Base Sketch".into()),
            ("extrude_1".into(), "Main Extrude".into()),
            ("output_1".into(), "Combine / Output".into()),
        ]));

        let pick = ProvenancePick {
            kind: ProvenancePickKind::Face,
            primary_node: "extrude_1".into(),
            trail: vec!["sketch_1".into(), "extrude_1".into(), "output_1".into()],
        };
        viewport.open_provenance_menu(egui::pos2(240.0, 180.0), pick.clone());
        assert!(viewport.provenance_menu_open());
        assert_eq!(viewport.hovered_provenance_menu_node(), None);

        // Render menu in a headless egui context and verify it stays open and
        // registers a chrome blocker rect.
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        // Frame 1 lays out the Area; Frame 2 registers its interactive layer rects.
        for _ in 0..2 {
            let mut output = ctx.run_ui(
                egui::RawInput { screen_rect: Some(rect), focused: true, ..Default::default() },
                |ui| {
                    viewport.draw_provenance_menu(ui, rect);
                },
            );
            output.textures_delta.clear();
        }
        assert!(viewport.provenance_menu_open());
        assert!(!viewport.chrome_blockers.is_empty());

        // Hovering over the first row (reverse evaluation order -> "output_1" at top)
        // updates `hovered_provenance_menu_node`.
        let menu_rect = viewport.provenance_menu_rect.expect("menu rect");
        let first_row_pos = egui::pos2(menu_rect.center().x, menu_rect.min.y + 54.0);
        let mut hover_output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                focused: true,
                events: vec![egui::Event::PointerMoved(first_row_pos)],
                ..Default::default()
            },
            |ui| {
                viewport.draw_provenance_menu(ui, rect);
            },
        );
        hover_output.textures_delta.clear();
        assert_eq!(viewport.hovered_provenance_menu_node(), Some("output_1"));

        // Clicking that row emits the chosen node ID and closes the menu.
        let mut click_output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                focused: true,
                events: vec![
                    egui::Event::PointerMoved(first_row_pos),
                    egui::Event::PointerButton {
                        pos: first_row_pos,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                    egui::Event::PointerButton {
                        pos: first_row_pos,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| {
                viewport.draw_provenance_menu(ui, rect);
            },
        );
        click_output.textures_delta.clear();
        assert!(!viewport.provenance_menu_open());
        assert_eq!(viewport.take_provenance_menu_action().as_deref(), Some("output_1"));
        assert_eq!(viewport.take_provenance_menu_action(), None);

        // Switching into Face/Edge selection mode clears provenance menu & hover.
        viewport.open_provenance_menu(egui::pos2(240.0, 180.0), pick.clone());
        viewport.hovered_provenance_node = Some("extrude_1".into());
        viewport.set_selection_mode(SelectionMode::Face);
        assert!(!viewport.provenance_menu_open());
        assert_eq!(viewport.hovered_provenance_node(), None);

        // Left-click pick consumption is one-shot.
        viewport.pending_provenance_pick = Some(pick.clone());
        assert_eq!(viewport.take_provenance_pick(), Some(pick));
        assert_eq!(viewport.take_provenance_pick(), None);
    }

    #[test]
    fn provenance_selection_persists_in_object_mode_and_clears_explicitly() {
        let mut viewport = Viewport::default();
        assert_eq!(viewport.selection_mode(), SelectionMode::Object);

        viewport.set_provenance_selection(Some("edge:3".into()), None);
        assert!(viewport.selected_edges.contains("edge:3"));
        assert!(viewport.selected_faces.is_empty());

        // Refreshing a feature ghost when the corresponding node is selected in
        // the node editor must not wipe the picked 3D edge highlight.
        let mesh = NodeMesh::default();
        viewport.set_feature_ghost_mesh(&mesh, &mesh);
        assert!(viewport.selected_edges.contains("edge:3"));

        // Selecting a face replaces the edge highlight.
        viewport.set_provenance_selection(None, Some("body:0:face:2".into()));
        assert!(viewport.selected_edges.is_empty());
        assert!(viewport.selected_faces.contains("body:0:face:2"));

        // Explicit clear (e.g. clicking free space or deselecting in node editor) clears both.
        viewport.clear_provenance_selection();
        assert!(viewport.selected_edges.is_empty());
        assert!(viewport.selected_faces.is_empty());
    }

    #[test]
    fn navigator_chrome_dodges_tall_inspector_in_two_stages() {
        let vp = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1000.0, 700.0));
        let normal = NavigatorChrome::at_avoiding(vp, 0.0, None);

        // Short inspector well below controls: layout stays unchanged.
        let short_insp =
            egui::Rect::from_min_max(egui::pos2(700.0, 420.0), egui::pos2(988.0, 688.0));
        assert_eq!(NavigatorChrome::at_avoiding(vp, 0.0, Some(short_insp)), normal);

        // Stage 1: inspector reaches the vertical controls -> controls move to top row
        // left of the triad, while the triad stays in the top-right corner.
        let mid_insp = egui::Rect::from_min_max(
            egui::pos2(700.0, normal.display.bottom() - 4.0),
            egui::pos2(988.0, 688.0),
        );
        let stage1 = NavigatorChrome::at_avoiding(vp, 0.0, Some(mid_insp));
        assert_eq!(stage1.layout.outer, normal.layout.outer);
        assert_eq!(stage1.home.center().y, stage1.projection.center().y);
        assert_eq!(stage1.projection.center().y, stage1.display.center().y);
        assert!(stage1.display.right() < stage1.layout.outer.left());

        // Stage 2: inspector reaches the triad -> triad shifts left of inspector and
        // the buttons return to their vertical column on the right below the triad.
        let tall_insp = egui::Rect::from_min_max(
            egui::pos2(700.0, normal.layout.outer.bottom() - 4.0),
            egui::pos2(988.0, 688.0),
        );
        let stage2 = NavigatorChrome::at_avoiding(vp, 0.0, Some(tall_insp));
        assert!(stage2.layout.outer.right() <= tall_insp.left());
        assert_eq!(stage2.home.center().x, stage2.projection.center().x);
        assert_eq!(stage2.projection.center().x, stage2.display.center().x);
        assert!(stage2.home.top() > stage2.layout.outer.bottom());
        assert!(stage2.display.right() <= tall_insp.left());
    }

    #[test]
    fn related_parameter_keys_filters_to_picked_part_trail() {
        let info = ProvenanceNodeInfo {
            label: "Parameters".into(),
            node_type: "parameters".into(),
            suppressed: false,
            values: serde_json::json!({
                "entries": {
                    "core_r": 18.5,
                    "booster_h": 220.0,
                    "interstage_h": 36.0,
                    "stage2_h": 64.0,
                    "fin_count": 4
                }
            }),
            outgoing_ports: vec![
                ("core_r".into(), "interstage_r".into()),
                ("interstage_h".into(), "interstage_cyl".into()),
                ("booster_h".into(), "interstage_z".into()),
                ("stage2_h".into(), "stage2_cyl".into()),
                ("fin_count".into(), "fin_pattern".into()),
            ],
        };
        let trail = vec![
            "rocket_params".to_owned(),
            "interstage_r".to_owned(),
            "interstage_cyl".to_owned(),
            "interstage_z".to_owned(),
            "interstage_place".to_owned(),
            "rocket_assembly".to_owned(),
        ];
        let related = related_parameter_keys(&info, &trail);
        assert_eq!(related, vec!["booster_h", "core_r", "interstage_h"]);
    }

    #[test]
    fn provenance_row_hit_rects_have_no_vertical_gap_between_adjacent_items() {
        let gap = 4.0;
        let row_a = egui::Rect::from_min_size(egui::pos2(10.0, 40.0), egui::vec2(220.0, 26.0));
        let row_b =
            egui::Rect::from_min_size(egui::pos2(10.0, row_a.max.y + gap), egui::vec2(220.0, 26.0));
        let hit_a = provenance_row_hit_rect(row_a, gap);
        let hit_b = provenance_row_hit_rect(row_b, gap);
        assert_eq!(hit_a.min.x, row_a.min.x);
        assert_eq!(hit_a.max.x, row_a.max.x);
        assert_eq!(hit_a.max.y, hit_b.min.y);
        // Every point in the visual gap between row_a and row_b hits one of the two rows.
        for step in 0..=8 {
            let y = row_a.max.y + gap * (step as f32 / 8.0);
            let p = egui::pos2(100.0, y);
            assert!(
                hit_a.contains(p) || hit_b.contains(p),
                "pointer at y={y} fell into a dead gap between provenance rows"
            );
        }
    }

    #[test]
    fn camera_navigation_suppresses_selection_across_inter_frame_gaps() {
        let mut last_nav = None;
        let t0 = std::time::Instant::now();
        assert!(!step_camera_nav_active(&mut last_nav, false, t0));
        // Frame 0: orbit delta arrives -> navigation active immediately.
        assert!(step_camera_nav_active(&mut last_nav, true, t0));
        // Frame 1 (16 ms later, no delta on 120 Hz intermediate frame) -> still suppressed.
        let t1 = t0 + std::time::Duration::from_millis(16);
        assert!(step_camera_nav_active(&mut last_nav, false, t1));
        // Once rotation stops past the settle window -> selection cleanly re-enables.
        let t2 = t0 + CAMERA_NAV_SETTLE + std::time::Duration::from_millis(5);
        assert!(!step_camera_nav_active(&mut last_nav, false, t2));
        assert!(last_nav.is_none());
    }

    #[test]
    fn sketch_editing_suppresses_picking_and_wires_while_preserving_camera_nav() {
        let ctx = egui::Context::default();
        let rect = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(800.0, 600.0));
        let overlay = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(100.0, 600.0));
        let mut viewport = Viewport::default();
        viewport.update_mesh(Some(&test_quad_mesh()), false);
        viewport.plans = vec![provenance_plan(&["extrude_1"], &[Some("extrude_1")])];
        viewport.hovered_edge = Some("edge:1".into());
        viewport.hovered_face = Some("body:0:face:0".into());
        viewport.hovered_provenance_node = Some("extrude_1".into());
        viewport.selected_curves = vec![vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]];
        viewport.open_provenance_menu(
            egui::pos2(400.0, 300.0),
            ProvenancePick {
                kind: ProvenancePickKind::Face,
                primary_node: "extrude_1".into(),
                trail: vec!["extrude_1".into()],
            },
        );

        viewport.set_sketch_editing(true, true);
        assert!(viewport.hovered_edge.is_none());
        assert!(viewport.hovered_face.is_none());
        assert!(viewport.hovered_provenance_node().is_none());
        assert!(!viewport.provenance_menu_open());

        // Primary click inside the 3D viewport must not trigger picking or miss/clear.
        let click_pos = egui::pos2(450.0, 300.0);
        for events in [
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            vec![egui::Event::PointerButton {
                pos: click_pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        ] {
            let mut out = ctx.run_ui(
                egui::RawInput { screen_rect: Some(rect), events, ..Default::default() },
                |ui| viewport.show_with_backdrop_blockers(ui, overlay, &[], overlay),
            );
            out.textures_delta.clear();
        }
        assert_eq!(viewport.take_provenance_pick(), None);
        assert!(!viewport.take_provenance_miss());
        assert!(viewport.hovered_edge.is_none());
        assert!(viewport.hovered_face.is_none());
        assert!(viewport.hovered_provenance_node().is_none());

        // Secondary click must not open the provenance menu during sketch editing.
        for events in [
            vec![egui::Event::PointerButton {
                pos: click_pos,
                button: egui::PointerButton::Secondary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            }],
            vec![egui::Event::PointerButton {
                pos: click_pos,
                button: egui::PointerButton::Secondary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        ] {
            let mut out = ctx.run_ui(
                egui::RawInput { screen_rect: Some(rect), events, ..Default::default() },
                |ui| viewport.show_with_backdrop_blockers(ui, overlay, &[], overlay),
            );
            out.textures_delta.clear();
        }
        assert!(!viewport.provenance_menu_open());

        // Middle-button drag (camera pan) must still move the camera.
        let target_before = viewport.camera.target;
        let drag_start = egui::pos2(450.0, 300.0);
        let drag_end = egui::pos2(550.0, 340.0);
        for events in [
            vec![
                egui::Event::PointerMoved(drag_start),
                egui::Event::PointerButton {
                    pos: drag_start,
                    button: egui::PointerButton::Middle,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            vec![egui::Event::PointerMoved(drag_end)],
            vec![egui::Event::PointerButton {
                pos: drag_end,
                button: egui::PointerButton::Middle,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        ] {
            let mut out = ctx.run_ui(
                egui::RawInput { screen_rect: Some(rect), events, ..Default::default() },
                |ui| viewport.show_with_backdrop_blockers(ui, overlay, &[], overlay),
            );
            out.textures_delta.clear();
        }
        assert_ne!(
            [
                viewport.camera.target.x.to_bits(),
                viewport.camera.target.y.to_bits(),
                viewport.camera.target.z.to_bits(),
            ],
            [target_before.x.to_bits(), target_before.y.to_bits(), target_before.z.to_bits()],
            "middle-drag camera pan must still work during sketch editing"
        );

        // Mouse wheel zoom must still move the camera distance.
        let distance_before = viewport.camera.distance;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                events: vec![
                    egui::Event::PointerMoved(click_pos),
                    egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: egui::vec2(0.0, 60.0),
                        phase: egui::TouchPhase::Move,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ui| viewport.show_with_backdrop_blockers(ui, overlay, &[], overlay),
        );
        out.textures_delta.clear();
        assert!(
            (viewport.camera.distance - distance_before).abs() > 1.0e-6,
            "mouse wheel zoom must still work during sketch editing"
        );
    }
}
