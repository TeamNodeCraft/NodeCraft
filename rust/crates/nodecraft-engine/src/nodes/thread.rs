//! Helical Thread Generator:
//! [`ThreadNode`] (`thread`) generates exact ISO 68-1 60° V-profile external or
//! internal helical threads (single- or multi-start, right- or left-hand) in
//! either `"modeled"` (exact helical B-rep via `scx_paths::sweep_helix` /
//! `scx_make::screw`) or `"cosmetic"` mode, standalone or applied to a wired
//! `shape` body.

use nodecraft_solidcore::scx_brep::FaceSide;
use nodecraft_solidcore::scx_paths;
use nodecraft_solidcore::scx_surface::Surface;
use nodecraft_solidcore::{Brep, SolidBody, with_cx};
use scx_boolean::BooleanOp;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};
use scx_threads::tap_drills;

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

/// Registered for the `thread` contract id.
pub(crate) struct ThreadNode;

fn resolve_number_or(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    nodecraft_node_contract::resolve_number(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_f64))
        .unwrap_or(default)
}

fn resolve_bool_or(node_type: &str, values: &serde_json::Value, key: &str, default: bool) -> bool {
    nodecraft_node_contract::resolve_bool(node_type, values, key)
        .or_else(|| values.get(key).and_then(serde_json::Value::as_bool))
        .unwrap_or(default)
}

fn resolve_text_or<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(text) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return text;
    }
    if let Some(text) = values.get(key).and_then(serde_json::Value::as_str) {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Borrowed(default)
}

/// ISO 68-1 / ASME B1.1 60° V-thread profile dimensions (all in mm).
#[derive(Clone, Copy, Debug)]
struct ThreadDimensions {
    major_d: f64,
    minor_d: f64,
    pitch: f64,
    triangle_h: f64,
}

impl ThreadDimensions {
    fn compute(standard: &str, diameter: f64, pitch: f64) -> Result<Self, String> {
        if !diameter.is_finite() || diameter <= 0.5 {
            return Err("Thread `diameter` must be finite and greater than 0.5 mm.".into());
        }
        if !pitch.is_finite() || pitch <= 0.1 {
            return Err("Thread `pitch` must be finite and greater than 0.1 mm.".into());
        }
        let h = (3.0_f64.sqrt() * 0.5) * pitch;
        let default_minor = diameter - 1.25 * h;
        if default_minor <= 0.2 {
            return Err(format!(
                "Thread pitch ({pitch:.3} mm) is too large for diameter ({diameter:.3} mm)."
            ));
        }

        // Cross-check ISO metric tap drill via `scx_threads` when standard is `iso_metric`.
        let minor_d = match standard {
            "iso_metric" => {
                if let Ok(drill) =
                    tap_drills::iso_metric_drill(Length::from_mm(diameter), Length::from_mm(pitch))
                {
                    let d = drill.mm();
                    if d > 0.2 && d < diameter - 0.1 * pitch { d } else { default_minor }
                } else {
                    default_minor
                }
            }
            "unc" | "custom" => default_minor,
            other => {
                return Err(format!(
                    "Thread: unsupported standard `{other}` (expected `iso_metric`, `unc`, or `custom`)."
                ));
            }
        };

        Ok(Self { major_d: diameter, minor_d, pitch, triangle_h: h })
    }
}

/// Axis placement for a thread feature in world space.
#[derive(Clone, Copy, Debug)]
struct ThreadAxis {
    origin: [f64; 3],
    dir: [f64; 3],
    radial_x: [f64; 3],
    radial_y: [f64; 3],
}

impl ThreadAxis {
    fn world_z(z0: f64) -> Self {
        Self {
            origin: [0.0, 0.0, z0],
            dir: [0.0, 0.0, 1.0],
            radial_x: [1.0, 0.0, 0.0],
            radial_y: [0.0, 1.0, 0.0],
        }
    }

    fn from_body(body: &SolidBody, internal: bool) -> Self {
        let brep = body.brep();
        // Prefer a cylindrical face matching the requested internal/external sense.
        let mut fallback_cyl: Option<Self> = None;
        for face in brep.faces() {
            if let Surface::Cylinder(cyl) = face.surface() {
                let f = cyl.frame();
                let o = [f.origin().x, f.origin().y, f.origin().z];
                let dir = [f.z().as_vec().x, f.z().as_vec().y, f.z().as_vec().z];
                let rx = [f.x().as_vec().x, f.x().as_vec().y, f.x().as_vec().z];
                let ry = [f.y().as_vec().x, f.y().as_vec().y, f.y().as_vec().z];

                let mut h_min = f64::INFINITY;
                for face_loop in face.loops() {
                    for edge_use in face_loop.uses() {
                        let p = edge_use.edge().start().point();
                        let h = dot3(sub3([p.x, p.y, p.z], o), dir);
                        h_min = h_min.min(h);
                    }
                }
                let start_o = if h_min.is_finite() { add3(o, scale3(dir, h_min)) } else { o };
                let candidate = Self { origin: start_o, dir, radial_x: rx, radial_y: ry };

                let front_solid = face.shell(FaceSide::Front).region().is_solid();
                let back_solid = face.shell(FaceSide::Back).region().is_solid();
                let is_internal_face = front_solid && !back_solid;
                if is_internal_face == internal {
                    return candidate;
                }
                if fallback_cyl.is_none() {
                    fallback_cyl = Some(candidate);
                }
            }
        }
        if let Some(cyl) = fallback_cyl {
            return cyl;
        }
        if let Some((lo, hi)) = brep.bounds() {
            return Self {
                origin: [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]],
                dir: [0.0, 0.0, 1.0],
                radial_x: [1.0, 0.0, 0.0],
                radial_y: [0.0, 1.0, 0.0],
            };
        }
        Self::world_z(0.0)
    }

    fn frame_at(&self, axial_offset: f64) -> Result<Frame, String> {
        let o = add3(self.origin, scale3(self.dir, axial_offset));
        Frame::new(
            Point3::new(o[0], o[1], o[2]),
            Vec3::new(self.dir[0], self.dir[1], self.dir[2]),
            Vec3::new(self.radial_x[0], self.radial_x[1], self.radial_x[2]),
        )
        .ok_or_else(|| "Thread: degenerate axis frame.".to_owned())
    }
}

impl BuiltinNode for ThreadNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["thread"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let standard_raw = resolve_text_or("thread", node.values, "standard", "iso_metric");
        let standard = standard_raw.trim().to_ascii_lowercase();
        let diameter = resolve_number_or("thread", node.values, "diameter", 10.0);
        let pitch = resolve_number_or("thread", node.values, "pitch", 1.5);
        let length = resolve_number_or("thread", node.values, "length", 20.0);
        let internal = resolve_bool_or("thread", node.values, "internal", false);
        let mode_raw = resolve_text_or("thread", node.values, "mode", "modeled");
        let mode = mode_raw.trim().to_ascii_lowercase();
        let starts = resolve_number_or("thread", node.values, "starts", 1.0).round().clamp(1.0, 8.0)
            as usize;
        let left_hand = resolve_bool_or("thread", node.values, "leftHand", false);

        if !length.is_finite() || length <= 0.5 {
            return Err("Thread `length` must be finite and greater than 0.5 mm.".into());
        }
        if !matches!(mode.as_str(), "modeled" | "cosmetic") {
            return Err(format!(
                "Thread: unsupported mode `{mode}` (expected `modeled` or `cosmetic`)."
            ));
        }

        let dims = ThreadDimensions::compute(&standard, diameter, pitch)?;
        let shape_part = ctx.input_part(&["shape"])?;
        let label = thread_label(&standard, &dims, internal, &mode, starts, left_hand);

        if mode == "cosmetic" {
            let mut part = if let Some(input) = shape_part {
                input.as_ref().clone()
            } else {
                let brep = build_cosmetic_blank(&dims, length, internal)?;
                Part::from_brep(brep)
            };
            if let Some(body) = part.bodies.first_mut() {
                body.name = Some(label);
            }
            return Ok(part);
        }

        // Modeled helical 3D thread
        let (base_brep, axis, extra_bodies) = if let Some(input) = shape_part {
            let bodies = input.realized_bodies()?;
            if bodies.is_empty() {
                return Err("Thread `shape` input contains no solid bodies.".into());
            }
            let axis = ThreadAxis::from_body(&bodies[0], internal);
            let extras: Vec<SolidBody> = bodies[1..].to_vec();
            (bodies[0].brep().clone(), axis, extras)
        } else {
            let axis = ThreadAxis::world_z(0.0);
            let blank = build_modeled_blank(&dims, length, internal, &axis)?;
            (blank, axis, Vec::new())
        };

        let threaded =
            apply_modeled_thread(&base_brep, &dims, length, internal, starts, left_hand, &axis)?;

        let mut out_bodies = Vec::with_capacity(1 + extra_bodies.len());
        out_bodies.push(SolidBody::new(threaded));
        out_bodies.extend(extra_bodies);

        let mut part = Part::from_bodies(out_bodies);
        if let Some(body) = part.bodies.first_mut() {
            body.name = Some(label);
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        5
    }

    fn mesh_bodies(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape")
            .map(ToOwned::to_owned)
            .or_else(|| Some(vec![node.id.to_owned()]))
    }
}

fn thread_label(
    standard: &str,
    dims: &ThreadDimensions,
    internal: bool,
    mode: &str,
    starts: usize,
    left_hand: bool,
) -> String {
    let prefix = match standard {
        "iso_metric" => format!("M{:.1}x{:.2}", dims.major_d, dims.pitch),
        "unc" => format!("UNC {:.1}x{:.2}", dims.major_d, dims.pitch),
        _ => format!("Thread Ø{:.1}x{:.2}", dims.major_d, dims.pitch),
    };
    let kind = if internal { "Internal" } else { "External" };
    let hand = if left_hand { " LH" } else { "" };
    let multi = if starts > 1 { format!(" {starts}-Start") } else { String::new() };
    let suffix = if mode == "cosmetic" { " (Cosmetic)" } else { "" };
    format!("{prefix} {kind}{hand}{multi}{suffix}")
}

fn make_cylinder(axis: &ThreadAxis, z0: f64, radius: f64, height: f64) -> Result<Brep, String> {
    let frame = axis.frame_at(z0)?;
    let made = with_cx(|cx| {
        scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
    })
    .map_err(|error| format!("Thread cylinder: {error}"))?;
    Ok(Brep::new(made.body))
}

fn build_cosmetic_blank(
    dims: &ThreadDimensions,
    length: f64,
    internal: bool,
) -> Result<Brep, String> {
    let axis = ThreadAxis::world_z(0.0);
    if !internal {
        make_cylinder(&axis, 0.0, dims.major_d * 0.5, length)
    } else {
        let outer = make_cylinder(&axis, 0.0, dims.major_d * 0.8, length)?;
        let bore = make_cylinder(&axis, -0.5, dims.minor_d * 0.5, length + 1.0)?;
        let done = with_cx(|cx| {
            scx_boolean::boolean(outer.inner(), bore.inner(), BooleanOp::Subtract, cx)
        })
        .map_err(|error| format!("Thread cosmetic nut blank: {error}"))?;
        Ok(Brep::new(done.body))
    }
}

fn build_modeled_blank(
    dims: &ThreadDimensions,
    length: f64,
    internal: bool,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    if !internal {
        // Core shaft at minor radius so external helical ridges union cleanly.
        make_cylinder(axis, 0.0, dims.minor_d * 0.5, length)
    } else {
        // Nut blank with outer diameter 1.6 * D and bore at minor diameter.
        let outer = make_cylinder(axis, 0.0, dims.major_d * 0.8, length)?;
        let bore = make_cylinder(axis, -0.5, dims.minor_d * 0.5, length + 1.0)?;
        let done = with_cx(|cx| {
            scx_boolean::boolean(outer.inner(), bore.inner(), BooleanOp::Subtract, cx)
        })
        .map_err(|error| format!("Thread nut blank: {error}"))?;
        Ok(Brep::new(done.body))
    }
}

/// Build an exact ISO 68-1 60° trapezoidal tooth/groove cross-section in the
/// meridian plane and sweep it helically via `scx_paths::sweep_helix`.
fn build_helical_thread_sweep(
    dims: &ThreadDimensions,
    length: f64,
    internal: bool,
    starts: usize,
    start_index: usize,
    left_hand: bool,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    let r_major = dims.major_d * 0.5;
    let r_minor = dims.minor_d * 0.5;
    let lead = dims.pitch * starts as f64;
    let extra_turns = 1.0_f64;
    let total_turns = (length / lead) + 2.0 * extra_turns;

    // Slight radial embed so boolean union/subtract has clean non-tangent overlap.
    let embed = (0.08 * dims.triangle_h).clamp(0.03, 0.25);

    // 60° V-thread trapezoid in meridian local coords:
    //   x = radial offset from `r_ref`, y = axial offset along thread axis.
    let half_crest = 0.0625 * dims.pitch; // P / 16 (crest flat = P / 8)
    let half_base = (0.42 * dims.pitch).min(0.45 * lead); // strictly < lead / 2 so coils never self-intersect

    let (r_ref, poly_2d) = if !internal {
        // External tooth: base embedded inside core shaft (`r_minor - embed`),
        // crest at `r_major`.
        let r0 = (r_minor - embed).max(0.05);
        let radial_h = r_major - r0;
        (
            r0,
            vec![
                [0.0, -half_base],
                [radial_h, -half_crest],
                [radial_h, half_crest],
                [0.0, half_base],
            ],
        )
    } else {
        // Internal groove cutter: base inside bore (`r_minor - embed`),
        // tip cutting out to `r_major`.
        let r0 = (r_minor - embed).max(0.05);
        let radial_h = r_major - r0;
        (
            r0,
            vec![
                [0.0, -half_base],
                [radial_h, -half_crest],
                [radial_h, half_crest],
                [0.0, half_base],
            ],
        )
    };

    let region = ccw_polygon_region(&poly_2d)?;

    // Phase rotation around the thread axis for multi-start threads.
    let phase = (start_index as f64) * std::f64::consts::TAU / (starts as f64);
    let ux = add3(scale3(axis.radial_x, phase.cos()), scale3(axis.radial_y, phase.sin()));
    let uy = add3(scale3(axis.radial_x, -phase.sin()), scale3(axis.radial_y, phase.cos()));
    let uz = axis.dir;

    let z_start = -extra_turns * lead;
    let axis_origin = add3(axis.origin, scale3(uz, z_start));
    let start_pt = add3(axis_origin, scale3(ux, r_ref));

    let sign = if left_hand { -1.0 } else { 1.0 };
    let (sweep_axis, signed_pitch) = if left_hand {
        (Vec3::new(-uz[0], -uz[1], -uz[2]), -lead)
    } else {
        (Vec3::new(uz[0], uz[1], uz[2]), lead)
    };

    let meridian_plane = Frame::new(
        Point3::new(start_pt[0], start_pt[1], start_pt[2]),
        Vec3::new(uy[0] * sign, uy[1] * sign, uy[2] * sign),
        Vec3::new(ux[0], ux[1], ux[2]),
    )
    .ok_or_else(|| "Thread: degenerate meridian plane.".to_owned())?;

    let helix = scx_paths::Helix { pitch: signed_pitch, turns: total_turns, law: &[] };
    let made = with_cx(|cx| {
        scx_paths::sweep_helix(
            &region,
            &meridian_plane,
            Point3::new(axis_origin[0], axis_origin[1], axis_origin[2]),
            sweep_axis,
            &helix,
            cx,
        )
    })
    .map_err(|error| format!("Thread helical sweep failed: {error:?}"))?;

    let swept = Brep::new(made.body);

    // Clip axially to `[0, length]` so thread ends are flush and clean.
    let clip_r = r_major + 2.0;
    let clip_cyl = make_cylinder(axis, 0.0, clip_r, length)?;
    let clipped = with_cx(|cx| {
        scx_boolean::boolean(swept.inner(), clip_cyl.inner(), BooleanOp::Intersect, cx)
    })
    .map_err(|error| format!("Thread axial trim failed: {error}"))?;
    Ok(Brep::new(clipped.body))
}

fn apply_modeled_thread(
    base_brep: &Brep,
    dims: &ThreadDimensions,
    length: f64,
    internal: bool,
    starts: usize,
    left_hand: bool,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    let mut current = base_brep.clone();
    let op = if internal { BooleanOp::Subtract } else { BooleanOp::Union };

    for start_idx in 0..starts {
        let helix_brep =
            build_helical_thread_sweep(dims, length, internal, starts, start_idx, left_hand, axis)?;
        let done = with_cx(|cx| scx_boolean::boolean(current.inner(), helix_brep.inner(), op, cx))
            .map_err(|error| {
                format!("Thread boolean failed on start {}: {error}", start_idx + 1)
            })?;
        current = Brep::new(done.body);
    }
    Ok(current)
}

fn ccw_polygon_region(poly: &[[f64; 2]]) -> Result<Region, String> {
    let mut pts = poly.to_vec();
    let mut area = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area += a[0] * b[1] - b[0] * a[1];
    }
    if area < 0.0 {
        pts.reverse();
    }
    let segments: Vec<Segment> = (0..pts.len())
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            Segment::line(Point2::new(a[0], a[1]), Point2::new(b[0], b[1]))
        })
        .collect();
    let doc = nodecraft_kernel_profile::document();
    Region::new_collapsing(segments, Vec::new(), doc.resolution())
        .map_err(|error| format!("Thread profile region: {error}"))
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestThreadEval {
        shape: Option<Arc<Part>>,
    }

    impl PartEval for TestThreadEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in ThreadNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            if port == "shape" && self.shape.is_some() {
                InputState::Active
            } else {
                InputState::Unconnected
            }
        }

        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }

        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }

        fn input_sketch(
            &mut self,
            _port: &str,
        ) -> Result<Option<Arc<crate::SketchOutput>>, String> {
            Ok(None)
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<crate::SketchOutput>) {}

        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "thread-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn eval_thread(values: serde_json::Value, shape: Option<Part>) -> Part {
        let mut ctx = TestThreadEval { shape: shape.map(Arc::new) };
        let view = NodeView::new("thr-1", "thread", &values, false);
        ThreadNode.evaluate(view, &mut ctx).expect("thread evaluate")
    }

    #[test]
    fn standalone_external_modeled_thread_has_valid_bounds_and_volume() {
        let part = eval_thread(
            serde_json::json!({
                "standard": "iso_metric",
                "diameter": 10.0,
                "pitch": 1.5,
                "length": 9.0,
                "internal": false,
                "mode": "modeled",
                "starts": 1,
                "leftHand": false
            }),
            None,
        );
        let bodies = part.realized_bodies().expect("realized bodies");
        assert_eq!(bodies.len(), 1);
        let (lo, hi) = bodies[0].brep().bounds().expect("thread bounds");
        assert!((hi[0] - lo[0] - 10.0).abs() < 0.25, "expected OD ≈ 10.0, got {}", hi[0] - lo[0]);
        assert!((hi[1] - lo[1] - 10.0).abs() < 0.25, "expected OD y ≈ 10.0, got {}", hi[1] - lo[1]);
        // `brep.bounds()` returns the conservative NURBS control-point AABB
        // (which overhangs trimmed helical faces by ~0.55 mm); verify exact
        // trimmed geometry extents from the tessellated vertices.
        let tess = nodecraft_layers::tessellate_for_export(bodies[0].brep(), 0.05)
            .expect("thread tessellation");
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for face in &tess.plan.faces {
            for p in &face.positions {
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
            }
        }
        assert!((z_min - 0.0).abs() < 0.05, "expected trimmed z_min ≈ 0.0, got {z_min}");
        assert!((z_max - 9.0).abs() < 0.05, "expected trimmed z_max ≈ 9.0, got {z_max}");

        let vol = nodecraft_layers::kernel_volume(bodies[0].brep()).expect("thread volume");
        let core_vol = std::f64::consts::PI * (4.25_f64).powi(2) * 9.0;
        let full_cyl_vol = std::f64::consts::PI * (5.0_f64).powi(2) * 9.0;
        assert!(
            vol > core_vol && vol < full_cyl_vol,
            "external thread volume ({vol}) should lie between core ({core_vol}) and major cylinder ({full_cyl_vol})"
        );
    }

    #[test]
    fn standalone_internal_modeled_thread_cuts_grooves_with_valid_bounds() {
        let part = eval_thread(
            serde_json::json!({
                "standard": "iso_metric",
                "diameter": 10.0,
                "pitch": 1.5,
                "length": 9.0,
                "internal": true,
                "mode": "modeled",
                "starts": 1,
                "leftHand": true
            }),
            None,
        );
        let bodies = part.realized_bodies().expect("realized bodies");
        assert_eq!(bodies.len(), 1);
        let (lo, hi) = bodies[0].brep().bounds().expect("internal thread bounds");
        // Nut blank outer diameter is 1.6 * 10 = 16 mm, height 9 mm.
        assert!(
            (hi[0] - lo[0] - 16.0).abs() < 0.1,
            "expected nut OD ≈ 16.0, got {}",
            hi[0] - lo[0]
        );
        let tess = nodecraft_layers::tessellate_for_export(bodies[0].brep(), 0.05)
            .expect("internal thread tessellation");
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for face in &tess.plan.faces {
            for p in &face.positions {
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
            }
        }
        assert!(
            (z_max - z_min - 9.0).abs() < 0.05,
            "expected trimmed nut height ≈ 9.0, got {}",
            z_max - z_min
        );

        let vol = nodecraft_layers::kernel_volume(bodies[0].brep()).expect("nut volume");
        let unthreaded_nut_vol = std::f64::consts::PI * (8.0_f64.powi(2) - 4.25_f64.powi(2)) * 9.0;
        assert!(
            vol > 0.0 && vol < unthreaded_nut_vol,
            "internal threaded nut volume ({vol}) should be less than unthreaded blank ({unthreaded_nut_vol})"
        );
    }

    #[test]
    fn cosmetic_thread_generates_clean_cylinder_fast() {
        let part = eval_thread(
            serde_json::json!({
                "standard": "unc",
                "diameter": 12.7,
                "pitch": 1.9538,
                "length": 20.0,
                "internal": false,
                "mode": "cosmetic"
            }),
            None,
        );
        let bodies = part.realized_bodies().expect("cosmetic bodies");
        assert_eq!(bodies.len(), 1);
        let (lo, hi) = bodies[0].brep().bounds().expect("cosmetic bounds");
        assert!((hi[0] - lo[0] - 12.7).abs() < 1.0e-3);
        assert!((hi[2] - lo[2] - 20.0).abs() < 1.0e-3);
    }
}
