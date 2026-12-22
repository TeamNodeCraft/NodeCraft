//! Open-sheet surface generators:
//! - [`SurfaceExtrudeNode`] (`"surface_extrude"`): extrude an open or closed 2D/3D curve into an uncapped B-rep sheet.
//! - [`SurfaceRevolveNode`] (`"surface_revolve"`): revolve an open or closed 2D/3D curve around an axis into an uncapped B-rep sheet.
//! - [`SurfaceSweepNode`] (`"surface_sweep"`): sweep an open or closed profile curve along a path curve into an uncapped B-rep sheet.

use std::f64::consts::TAU;

use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_nurbs_surface::{Net, fit};
use nodecraft_solidcore::scx_planar::{Polycurve, Segment};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_profile::Seg2;

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::CurveKind;
use crate::{Part, RequestIndex, SketchOutput};

const EXTRUDE_BODY_NAME: &str = "Surface Extrude";
const REVOLVE_BODY_NAME: &str = "Surface Revolve";
const SWEEP_BODY_NAME: &str = "Surface Sweep";

// ---------------------------------------------------------------------------
// 1. SurfaceExtrudeNode ("surface_extrude")
// ---------------------------------------------------------------------------

/// Registered for the `surface_extrude` contract id.
pub(crate) struct SurfaceExtrudeNode;

impl BuiltinNode for SurfaceExtrudeNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_extrude"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile =
            input_curve_sketch(ctx, &["profile", "shape", "curve"])?.ok_or_else(|| {
                format!(
                    "Surface Extrude {}: requires a connected profile curve or sketch.",
                    node.id
                )
            })?;

        let distance = read_number("surface_extrude", node.values, "distance", 30.0);
        if !distance.is_finite() || distance.abs() <= 1.0e-6 {
            return Err("Surface Extrude: distance must be finite and non-zero.".into());
        }
        let symmetric = read_bool("surface_extrude", node.values, "symmetric", false);
        let dir = parse_extrude_direction(node.values, &profile)?;

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = extrude_surface_sheet(kernel, &profile, dir, distance, symmetric)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Surface Extrude task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(EXTRUDE_BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming_any(node.id, &["profile", "shape", "curve"])
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

// ---------------------------------------------------------------------------
// 2. SurfaceRevolveNode ("surface_revolve")
// ---------------------------------------------------------------------------

/// Registered for the `surface_revolve` contract id.
pub(crate) struct SurfaceRevolveNode;

impl BuiltinNode for SurfaceRevolveNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_revolve"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile =
            input_curve_sketch(ctx, &["profile", "shape", "curve"])?.ok_or_else(|| {
                format!(
                    "Surface Revolve {}: requires a connected profile curve or sketch.",
                    node.id
                )
            })?;

        let angle_deg = read_number("surface_revolve", node.values, "angle", 360.0);
        if !angle_deg.is_finite() || angle_deg.abs() <= 1.0e-6 {
            return Err("Surface Revolve: angle must be finite and non-zero.".into());
        }
        if angle_deg.abs() > 360.0 + 1.0e-6 {
            return Err("Surface Revolve: angle must be between -360 and 360 degrees.".into());
        }

        let (axis_dir, origin) =
            if let Some(ax) = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis) {
                let d = normalize3(ax.dir)
                    .ok_or_else(|| "Surface Revolve: datum axis direction is zero.".to_owned())?;
                (d, ax.origin)
            } else {
                let axis_name = read_text("surface_revolve", node.values, "axis", "y");
                let d = parse_axis_dir(&axis_name)?;
                let origin = [
                    read_number("surface_revolve", node.values, "originX", 0.0),
                    read_number("surface_revolve", node.values, "originY", 0.0),
                    read_number("surface_revolve", node.values, "originZ", 0.0),
                ];
                (d, origin)
            };

        if !origin.iter().all(|v| v.is_finite()) {
            return Err("Surface Revolve: axis origin coordinates must be finite.".into());
        }

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = revolve_surface_sheet(kernel, &profile, origin, axis_dir, angle_deg)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Surface Revolve task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(REVOLVE_BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming_any(node.id, &["profile", "shape", "curve"])
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

// ---------------------------------------------------------------------------
// 3. SurfaceSweepNode ("surface_sweep")
// ---------------------------------------------------------------------------

/// Registered for the `surface_sweep` contract id.
pub(crate) struct SurfaceSweepNode;

impl BuiltinNode for SurfaceSweepNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["surface_sweep"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let profile = input_curve_sketch(ctx, &["profile", "shape"])?.ok_or_else(|| {
            format!("Surface Sweep {}: requires a connected profile curve or sketch.", node.id)
        })?;
        let path = input_curve_sketch(ctx, &["path"])?.ok_or_else(|| {
            format!("Surface Sweep {}: requires a connected path curve or sketch.", node.id)
        })?;

        let twist_deg = read_number("surface_sweep", node.values, "twist", 0.0);
        let scale = if node.values.get("scale").is_some() {
            read_number("surface_sweep", node.values, "scale", 1.0)
        } else {
            read_number("surface_sweep", node.values, "endScale", 1.0)
        };
        if !twist_deg.is_finite() {
            return Err("Surface Sweep: twist must be finite.".into());
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err("Surface Sweep: scale must be positive and finite.".into());
        }

        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let brep = sweep_surface_sheet(kernel, &profile, &path, twist_deg, scale)?;
            Ok(TaskResult::from(NodeOutput::Shape(SolidBody::new(brep))))
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Surface Sweep task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(SWEEP_BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["profile", "shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

// ---------------------------------------------------------------------------
// Shared parameter & input helpers
// ---------------------------------------------------------------------------

fn input_curve_sketch(
    ctx: &mut dyn PartEval,
    ports: &[&str],
) -> Result<Option<std::sync::Arc<SketchOutput>>, String> {
    for &port in ports {
        if let Some(sketch) = ctx.input_sketch(port)? {
            return Ok(Some(sketch));
        }
    }
    if let Some(part) = ctx.input_part(ports)?
        && let Some(first) = part.sketches.first()
    {
        return Ok(Some(std::sync::Arc::new(first.realized())));
    }
    Ok(None)
}

fn read_number(node_type: &str, values: &serde_json::Value, key: &str, default: f64) -> f64 {
    if let Some(v) = nodecraft_node_contract::resolve_number(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok())))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_bool(node_type: &str, values: &serde_json::Value, key: &str, default: bool) -> bool {
    if let Some(v) = nodecraft_node_contract::resolve_bool(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(|v| v.as_bool().or_else(|| v.as_f64().map(|n| n >= 0.5)))
        .unwrap_or(default)
}

fn read_text<'a>(
    node_type: &str,
    values: &'a serde_json::Value,
    key: &str,
    default: &'a str,
) -> std::borrow::Cow<'a, str> {
    if let Some(v) = nodecraft_node_contract::resolve_text(node_type, values, key) {
        return v;
    }
    values
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(std::borrow::Cow::Borrowed)
        .unwrap_or(std::borrow::Cow::Borrowed(default))
}

fn parse_axis_dir(axis: &str) -> Result<[f64; 3], String> {
    match axis.trim().to_ascii_lowercase().as_str() {
        "x" => Ok([1.0, 0.0, 0.0]),
        "y" => Ok([0.0, 1.0, 0.0]),
        "z" => Ok([0.0, 0.0, 1.0]),
        other => Err(format!(
            "Surface Revolve: unsupported axis {other:?}; expected \"x\", \"y\", or \"z\"."
        )),
    }
}

fn parse_extrude_direction(
    values: &serde_json::Value,
    profile: &SketchOutput,
) -> Result<[f64; 3], String> {
    // 1. Explicit `direction` field: `[dx, dy, dz]` array or `"x"|"y"|"z"|"normal"` string.
    if let Some(dir_val) = values.get("direction") {
        if let Some(arr) = dir_val.as_array()
            && arr.len() >= 3
            && let (Some(x), Some(y), Some(z)) = (arr[0].as_f64(), arr[1].as_f64(), arr[2].as_f64())
        {
            return normalize3([x, y, z])
                .ok_or_else(|| "Surface Extrude: direction vector must be non-zero.".to_owned());
        }
        if let Some(s) = dir_val.as_str() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "x" => Ok([1.0, 0.0, 0.0]),
                "y" => Ok([0.0, 1.0, 0.0]),
                "z" => Ok([0.0, 0.0, 1.0]),
                "normal" => Ok(sketch_plane_normal(profile)),
                other => Err(format!(
                    "Surface Extrude: unsupported direction {other:?}; expected \"x\", \"y\", \"z\", \"normal\", or [dx, dy, dz]."
                )),
            };
        }
    }

    // 2. Explicit `dx`, `dy`, `dz` numeric fields.
    let has_d =
        values.get("dx").is_some() || values.get("dy").is_some() || values.get("dz").is_some();
    if has_d {
        let dx = read_number("surface_extrude", values, "dx", 0.0);
        let dy = read_number("surface_extrude", values, "dy", 0.0);
        let dz = read_number("surface_extrude", values, "dz", 0.0);
        if let Some(n) = normalize3([dx, dy, dz]) {
            return Ok(n);
        }
    }

    // 3. Default to the sketch plane's normal (world +Z for XY sketches).
    Ok(sketch_plane_normal(profile))
}

fn sketch_plane_axes(sketch: &SketchOutput) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let origin = sketch.offset;
    let x = normalize3([sketch.rotation[0][0], sketch.rotation[1][0], sketch.rotation[2][0]])
        .unwrap_or([1.0, 0.0, 0.0]);
    let y = normalize3([sketch.rotation[0][1], sketch.rotation[1][1], sketch.rotation[2][1]])
        .unwrap_or([0.0, 1.0, 0.0]);
    let z = normalize3(cross3(x, y)).unwrap_or([0.0, 0.0, 1.0]);
    (origin, x, y, z)
}

fn sketch_plane_normal(sketch: &SketchOutput) -> [f64; 3] {
    sketch_plane_axes(sketch).3
}

// ---------------------------------------------------------------------------
// Geometry & sheet construction
// ---------------------------------------------------------------------------

fn extrude_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    dir: [f64; 3],
    distance: f64,
    symmetric: bool,
) -> Result<Brep, String> {
    let (start_d, end_d) =
        if symmetric { (-0.5 * distance, 0.5 * distance) } else { (0.0, distance) };

    // Fast exact analytic path: planar 2D sketch extruded along its plane normal.
    if profile.path_3d.is_none() {
        let (origin, x_ax, _y_ax, z_ax) = sketch_plane_axes(profile);
        let alignment = dot3(dir, z_ax);
        if alignment.abs() > 1.0 - 1.0e-6
            && let Some(poly) = sketch_to_polycurve(profile)
        {
            let sign = if alignment >= 0.0 { 1.0 } else { -1.0 };
            let span =
                scx_make::Span::new(Length::from_mm(start_d * sign), Length::from_mm(end_d * sign));
            if let Some(frame) = Frame::new(
                Point3::new(origin[0], origin[1], origin[2]),
                Vec3::new(z_ax[0], z_ax[1], z_ax[2]),
                Vec3::new(x_ax[0], x_ax[1], x_ax[2]),
            ) && let Ok(made) =
                kernel.with_cx(|cx| scx_make::extrude_sheet(&poly, &frame, span, cx))
            {
                return Ok(Brep::new(made.body));
            }
        }
    }

    // General exact NURBS ruled-sheet path (handles 3D curves, splines, and oblique directions).
    let raw = extract_world_polyline(profile)?;
    let is_closed = raw.len() >= 3 && dist3(raw[0], *raw.last().unwrap()) < 1.0e-5;
    let u_samples = raw.len().clamp(4, 64);
    let curve_pts = resample_polyline(&raw, u_samples, is_closed);
    let u_count = curve_pts.len();

    let mut grid = Vec::with_capacity(u_count * 2);
    for p in &curve_pts {
        let p0 = add3(*p, scale3(dir, start_d));
        let p1 = add3(*p, scale3(dir, end_d));
        grid.push(p0);
        grid.push(p1);
    }

    build_nurbs_sheet(kernel, u_count, 2, grid, (u_count - 1).min(3), 1)
}

fn revolve_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    origin: [f64; 3],
    axis_dir: [f64; 3],
    angle_deg: f64,
) -> Result<Brep, String> {
    // Fast exact analytic path: planar 2D sketch whose plane contains the revolution axis.
    if profile.path_3d.is_none() {
        let (o_s, x_s, y_s, n_s) = sketch_plane_axes(profile);
        let delta = sub3(o_s, origin);
        if dot3(axis_dir, n_s).abs() < 1.0e-6 && dot3(delta, n_s).abs() < 1.0e-6 {
            let x_r = cross3(axis_dir, n_s);
            let y_r = axis_dir;
            if let Some(rev_frame) = Frame::new(
                Point3::new(origin[0], origin[1], origin[2]),
                Vec3::new(n_s[0], n_s[1], n_s[2]),
                Vec3::new(x_r[0], x_r[1], x_r[2]),
            ) {
                let tx = dot3(delta, x_r);
                let ty = dot3(delta, y_r);
                let r00 = dot3(x_s, x_r);
                let r01 = dot3(y_s, x_r);
                let r10 = dot3(x_s, y_r);
                let r11 = dot3(y_s, y_r);
                let rot = r10.atan2(r00);
                if let Some(poly) =
                    sketch_to_transformed_polycurve(profile, tx, ty, r00, r01, r10, r11, rot)
                {
                    let turn = if angle_deg.abs() >= 360.0 - 1.0e-6 {
                        scx_make::Turn::Full
                    } else {
                        let rad = angle_deg.to_radians();
                        if rad > 0.0 {
                            scx_make::Turn::Partial { from: 0.0, to: rad }
                        } else {
                            scx_make::Turn::Partial { from: rad, to: 0.0 }
                        }
                    };
                    if let Ok(made) = kernel
                        .with_cx(|cx| scx_make::revolve_open(&poly, &[], &rev_frame, turn, cx))
                    {
                        return Ok(Brep::new(made.body));
                    }
                }
            }
        }
    }

    // General exact NURBS sheet revolution (supports 3D curves, splines, and arbitrary axis placement).
    let raw = extract_world_polyline(profile)?;
    let is_closed = raw.len() >= 3 && dist3(raw[0], *raw.last().unwrap()) < 1.0e-5;
    let u_samples = raw.len().clamp(4, 48);
    let curve_pts = resample_polyline(&raw, u_samples, is_closed);
    let u_count = curve_pts.len();

    let is_full = angle_deg.abs() >= 360.0 - 1.0e-6;
    let total_rad = if is_full {
        // Tiny slit keeps clamped NURBS seam strictly orientable and non-self-intersecting.
        angle_deg.signum() * TAU * 0.995
    } else {
        angle_deg.to_radians()
    };
    let v_count = ((angle_deg.abs() / 15.0).ceil() as usize).clamp(8, 48) + 1;

    let mut grid = Vec::with_capacity(u_count * v_count);
    for p in &curve_pts {
        for j in 0..v_count {
            let t = (j as f64) / ((v_count - 1) as f64);
            let theta = total_rad * t;
            grid.push(rotate_around_axis(*p, origin, axis_dir, theta));
        }
    }

    build_nurbs_sheet(kernel, u_count, v_count, grid, (u_count - 1).min(3), (v_count - 1).min(3))
}

fn sweep_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    path: &SketchOutput,
    twist_deg: f64,
    end_scale: f64,
) -> Result<Brep, String> {
    let raw_profile = extract_world_polyline(profile)?;
    let raw_path = extract_world_polyline(path)?;

    let prof_closed =
        raw_profile.len() >= 3 && dist3(raw_profile[0], *raw_profile.last().unwrap()) < 1.0e-5;
    let u_samples = raw_profile.len().clamp(6, 48);
    let prof_pts = resample_polyline(&raw_profile, u_samples, prof_closed);
    let u_count = prof_pts.len();

    let v_samples = raw_path.len().clamp(8, 64);
    let path_pts = resample_polyline(&raw_path, v_samples, false);
    let v_count = path_pts.len();

    // Compute rotation-minimizing (Bishop / parallel-transport) frames along the path.
    let frames = compute_rmf_frames(&path_pts)?;

    // Express profile in local 2D/3D coordinates relative to the profile's own frame,
    // then map onto each station frame along the path with interpolated twist & scale.
    let (prof_origin, prof_x, prof_y, prof_z) = if profile.path_3d.is_none() {
        let (o, x, y, z) = sketch_plane_axes(profile);
        (o, x, y, z)
    } else {
        // For a 3D profile curve, anchor relative to the start of the path using frame[0].
        (path_pts[0], frames[0].normal, frames[0].binormal, frames[0].tangent)
    };

    let local_prof: Vec<[f64; 3]> = prof_pts
        .iter()
        .map(|&p| {
            let rel = sub3(p, prof_origin);
            [dot3(rel, prof_x), dot3(rel, prof_y), dot3(rel, prof_z)]
        })
        .collect();

    let twist_rad = twist_deg.to_radians();
    let mut grid = Vec::with_capacity(u_count * v_count);
    for &lp in &local_prof {
        for (j, st) in frames.iter().enumerate() {
            let s = (j as f64) / ((v_count - 1) as f64);
            let scale = 1.0 + (end_scale - 1.0) * s;
            let angle = twist_rad * s;
            let ca = angle.cos();
            let sa = angle.sin();
            let lx = (lp[0] * ca - lp[1] * sa) * scale;
            let ly = (lp[0] * sa + lp[1] * ca) * scale;
            let lz = lp[2] * scale;

            let world = add3(
                st.pos,
                add3(add3(scale3(st.normal, lx), scale3(st.binormal, ly)), scale3(st.tangent, lz)),
            );
            grid.push(world);
        }
    }

    build_nurbs_sheet(kernel, u_count, v_count, grid, (u_count - 1).min(3), (v_count - 1).min(3))
}

#[derive(Clone, Copy)]
struct StationFrame {
    pos: [f64; 3],
    tangent: [f64; 3],
    normal: [f64; 3],
    binormal: [f64; 3],
}

fn compute_rmf_frames(path: &[[f64; 3]]) -> Result<Vec<StationFrame>, String> {
    let n = path.len();
    if n < 2 {
        return Err("Surface Sweep: path must have at least 2 distinct points.".into());
    }

    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let raw_t = if i == 0 {
            sub3(path[1], path[0])
        } else if i + 1 == n {
            sub3(path[n - 1], path[n - 2])
        } else {
            sub3(path[i + 1], path[i - 1])
        };
        let t = normalize3(raw_t)
            .ok_or_else(|| "Surface Sweep: degenerate zero-length path segment.".to_owned())?;
        tangents.push(t);
    }

    // Choose initial normal perpendicular to tangents[0].
    let t0 = tangents[0];
    let up = if t0[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let mut normal = normalize3(cross3(up, t0))
        .ok_or_else(|| "Surface Sweep: failed to construct initial frame.".to_owned())?;
    let mut binormal = normalize3(cross3(t0, normal))
        .ok_or_else(|| "Surface Sweep: failed to construct initial binormal.".to_owned())?;

    let mut frames = Vec::with_capacity(n);
    frames.push(StationFrame { pos: path[0], tangent: t0, normal, binormal });

    // Double-reflection parallel transport (Wang et al. 2008) for smooth twist-free frames.
    for i in 0..(n - 1) {
        let t_prev = tangents[i];
        let t_curr = tangents[i + 1];
        let v1 = sub3(path[i + 1], path[i]);
        let c1 = dot3(v1, v1);
        if c1 > 1.0e-18 {
            let r_l = sub3(normal, scale3(v1, 2.0 * dot3(v1, normal) / c1));
            let t_l = sub3(t_prev, scale3(v1, 2.0 * dot3(v1, t_prev) / c1));
            let v2 = sub3(t_curr, t_l);
            let c2 = dot3(v2, v2);
            if c2 > 1.0e-18 {
                normal = sub3(r_l, scale3(v2, 2.0 * dot3(v2, r_l) / c2));
            } else {
                normal = r_l;
            }
            // Re-orthonormalize against t_curr.
            normal = sub3(normal, scale3(t_curr, dot3(normal, t_curr)));
            if let Some(n_unit) = normalize3(normal) {
                normal = n_unit;
            }
            binormal = normalize3(cross3(t_curr, normal)).unwrap_or(binormal);
        }
        frames.push(StationFrame { pos: path[i + 1], tangent: t_curr, normal, binormal });
    }

    Ok(frames)
}

fn build_nurbs_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    u_count: usize,
    v_count: usize,
    points: Vec<[f64; 3]>,
    deg_u: usize,
    deg_v: usize,
) -> Result<Brep, String> {
    let net = Net::new(u_count, v_count, points).map_err(|e| format!("Surface sheet net: {e}"))?;
    let u_params = uniform_params(u_count);
    let v_params = uniform_params(v_count);
    let surface = fit::interpolate(&net, &u_params, &v_params, (deg_u, deg_v))
        .map_err(|e| format!("Surface sheet NURBS fit: {e}"))?;
    let made = kernel
        .with_cx(|cx| scx_make::nurbs_sheet(surface, None, cx))
        .map_err(|e| format!("Surface sheet B-rep: {e}"))?;
    Ok(Brep::new(made.body))
}

fn sketch_to_polycurve(sketch: &SketchOutput) -> Option<Polycurve> {
    sketch_to_transformed_polycurve(sketch, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
}

#[allow(clippy::too_many_arguments)]
fn sketch_to_transformed_polycurve(
    sketch: &SketchOutput,
    tx: f64,
    ty: f64,
    r00: f64,
    r01: f64,
    r10: f64,
    r11: f64,
    rot_angle: f64,
) -> Option<Polycurve> {
    let doc = nodecraft_kernel_profile::document();
    let res = doc.resolution();
    let map_pt = |x: f64, y: f64| Point2::new(tx + r00 * x + r01 * y, ty + r10 * x + r11 * y);

    let mut segs: Vec<Segment> = Vec::new();
    for curve in &sketch.sketch.curves {
        if curve.construction || curve.centerline {
            continue;
        }
        match &curve.kind {
            CurveKind::Line { a, b } => {
                let pa = sketch.sketch.point(*a)?;
                let pb = sketch.sketch.point(*b)?;
                let seg2 = Seg2::Line { a: map_pt(pa.x, pa.y), b: map_pt(pb.x, pb.y) };
                segs.push(Segment::from_loose(&seg2, res).ok()?);
            }
            CurveKind::Arc { c, a, b } => {
                let pc = sketch.sketch.point(*c)?;
                let pa = sketch.sketch.point(*a)?;
                let pb = sketch.sketch.point(*b)?;
                let radius = ((pa.x - pc.x).powi(2) + (pa.y - pc.y).powi(2)).sqrt();
                let start = (pa.y - pc.y).atan2(pa.x - pc.x);
                let end = (pb.y - pc.y).atan2(pb.x - pc.x);
                let mut sweep = end - start;
                if sweep <= 0.0 {
                    sweep += TAU;
                }
                let seg2 = Seg2::Arc {
                    centre: map_pt(pc.x, pc.y),
                    radius,
                    start: start + rot_angle,
                    sweep,
                };
                segs.push(Segment::from_loose(&seg2, res).ok()?);
            }
            _ => return None,
        }
    }

    if segs.is_empty() {
        return None;
    }
    Polycurve::new(segs, res).ok()
}

fn extract_world_polyline(sketch: &SketchOutput) -> Result<Vec<[f64; 3]>, String> {
    if let Some(pts) = sketch.path_3d_world() {
        let cleaned = dedup_polyline(pts);
        if cleaned.len() >= 2 {
            return Ok(cleaned);
        }
    }

    let mut pieces: Vec<Vec<[f64; 3]>> = Vec::new();
    for (idx, curve) in sketch.sketch.curves.iter().enumerate() {
        if curve.construction || curve.centerline {
            continue;
        }
        let raw = sketch.sketch.polyline(idx);
        if raw.len() < 2 {
            continue;
        }
        let world: Vec<[f64; 3]> = raw.into_iter().map(|p| sketch.point(p.x, p.y)).collect();
        pieces.push(world);
    }

    if pieces.is_empty() {
        return Err("curve input contains no geometry.".into());
    }

    let mut chained = pieces.remove(0);
    while !pieces.is_empty() {
        let tail = *chained.last().expect("non-empty");
        let head = chained[0];
        let mut best_idx = 0;
        let mut best_dist = f64::INFINITY;
        let mut best_mode = 0u8;
        for (i, piece) in pieces.iter().enumerate() {
            let p_start = piece[0];
            let p_end = *piece.last().expect("non-empty");
            for (d, mode) in [
                (dist3(tail, p_start), 0u8),
                (dist3(tail, p_end), 1u8),
                (dist3(head, p_start), 2u8),
                (dist3(head, p_end), 3u8),
            ] {
                if d < best_dist {
                    best_dist = d;
                    best_idx = i;
                    best_mode = mode;
                }
            }
        }
        let mut next = pieces.remove(best_idx);
        match best_mode {
            0 => chained.extend_from_slice(&next[1..]),
            1 => {
                next.reverse();
                chained.extend_from_slice(&next[1..]);
            }
            2 => {
                next.reverse();
                next.pop();
                next.extend(chained);
                chained = next;
            }
            _ => {
                next.pop();
                next.extend(chained);
                chained = next;
            }
        }
    }

    let cleaned = dedup_polyline(chained);
    if cleaned.len() < 2 {
        return Err("curve input has fewer than 2 distinct points.".into());
    }
    Ok(cleaned)
}

fn dedup_polyline(pts: Vec<[f64; 3]>) -> Vec<[f64; 3]> {
    let mut out: Vec<[f64; 3]> = Vec::with_capacity(pts.len());
    for p in pts {
        if out.last().map_or(true, |prev| dist3(*prev, p) > 1.0e-7) {
            out.push(p);
        }
    }
    out
}

fn resample_polyline(pts: &[[f64; 3]], count: usize, closed_slit: bool) -> Vec<[f64; 3]> {
    let mut cum_s = Vec::with_capacity(pts.len());
    cum_s.push(0.0);
    let mut total = 0.0;
    for pair in pts.windows(2) {
        total += dist3(pair[0], pair[1]);
        cum_s.push(total);
    }
    if total <= 1.0e-12 || count <= 1 {
        return pts.to_vec();
    }
    // If closed, stop at 0.995 of arc length so clamped NURBS sheet has an unambiguous open seam.
    let end_frac = if closed_slit { 0.995 } else { 1.0 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = ((i as f64) / ((count - 1) as f64)) * end_frac;
        let target = t * total;
        let idx = match cum_s
            .binary_search_by(|s| s.partial_cmp(&target).unwrap_or(std::cmp::Ordering::Equal))
        {
            Ok(k) => {
                out.push(pts[k]);
                continue;
            }
            Err(k) => k.saturating_sub(1).min(pts.len() - 2),
        };
        let s0 = cum_s[idx];
        let s1 = cum_s[idx + 1];
        let alpha = ((target - s0) / (s1 - s0).max(1.0e-12)).clamp(0.0, 1.0);
        let a = pts[idx];
        let b = pts[idx + 1];
        out.push([
            a[0] + (b[0] - a[0]) * alpha,
            a[1] + (b[1] - a[1]) * alpha,
            a[2] + (b[2] - a[2]) * alpha,
        ]);
    }
    out
}

fn rotate_around_axis(p: [f64; 3], origin: [f64; 3], axis: [f64; 3], theta: f64) -> [f64; 3] {
    let v = sub3(p, origin);
    let c = theta.cos();
    let s = theta.sin();
    let k_cross_v = cross3(axis, v);
    let k_dot_v = dot3(axis, v);
    let rot = add3(add3(scale3(v, c), scale3(k_cross_v, s)), scale3(axis, k_dot_v * (1.0 - c)));
    add3(origin, rot)
}

fn uniform_params(count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![0.0];
    }
    let denom = (count - 1) as f64;
    (0..count).map(|i| (i as f64) / denom).collect()
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot3(v, v).sqrt();
    if !len.is_finite() || len <= 1.0e-12 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestSurfaceSweepEval {
        profile: Option<Arc<SketchOutput>>,
        path: Option<Arc<SketchOutput>>,
    }

    impl PartEval for TestSurfaceSweepEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(None)
        }
        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }
        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("unused")
        }
        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "profile" | "shape" | "curve" if self.profile.is_some() => InputState::Active,
                "path" if self.path.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
        }
        fn union_run(&mut self, _node: NodeView<'_>) -> Option<UnionRun> {
            None
        }
        fn input_parts(&mut self, _port: &str) -> Vec<Result<Arc<Part>, String>> {
            Vec::new()
        }
        fn input_sketch(&mut self, port: &str) -> Result<Option<Arc<SketchOutput>>, String> {
            match port {
                "profile" | "shape" | "curve" => Ok(self.profile.clone()),
                "path" => Ok(self.path.clone()),
                _ => Ok(None),
            }
        }
        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }
        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }
        fn publish_sketch(&mut self, _node: NodeView<'_>, _sketch: Arc<SketchOutput>) {}
        fn cached_brep(
            &mut self,
            _node: NodeView<'_>,
        ) -> Result<Arc<nodecraft_solidcore::Brep>, String> {
            Err("unused".into())
        }
        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "surface-sweep-test", 0).map(TaskResult::from)
        }
        fn warn(&mut self, _warnings: Vec<String>) {}
        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}
        fn record_error(&mut self, _message: String) {}
    }

    fn open_line_sketch(x0: f64, y0: f64, x1: f64, y1: f64) -> Arc<SketchOutput> {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(x0, y0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(x1, y1), None).expect("b");
        sketch.add_line_pts(a, b, None).expect("ab");
        Arc::new(SketchOutput::new(sketch))
    }

    fn open_arc_3d(radius: f64) -> Arc<SketchOutput> {
        let pts = (0..=16)
            .map(|i| {
                let t = (i as f64) / 16.0;
                let ang = t * std::f64::consts::FRAC_PI_2;
                [radius * ang.cos(), radius * ang.sin(), 0.0]
            })
            .collect();
        Arc::new(SketchOutput::from_spline_3d(pts, None))
    }

    #[test]
    fn surface_extrude_builds_open_sheet_without_caps() {
        let mut ctx = TestSurfaceSweepEval {
            profile: Some(open_line_sketch(0.0, 0.0, 40.0, 0.0)),
            path: None,
        };
        let values = serde_json::json!({
            "distance": 25.0,
            "symmetric": false,
            "dx": 0.0,
            "dy": 0.0,
            "dz": 1.0
        });
        let view = NodeView::new("se-1", "surface_extrude", &values, false);
        let part = SurfaceExtrudeNode.evaluate(view, &mut ctx).expect("surface extrude");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert_eq!(brep.faces().count(), 1, "open line extrude must be a single uncapped sheet");
        assert!(
            !nodecraft_solidcore::is_manifold_solid(brep.inner()),
            "surface extrude must produce an open sheet, not a closed solid"
        );
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[0] - 0.0).abs() < 1.0e-3 && (hi[0] - 40.0).abs() < 1.0e-3);
        assert!((lo[2] - 0.0).abs() < 1.0e-3 && (hi[2] - 25.0).abs() < 1.0e-3);
    }

    #[test]
    fn surface_revolve_builds_open_sheet_without_caps() {
        // Open slanted profile offset from Y-axis -> open conical frustum sheet.
        let mut ctx = TestSurfaceSweepEval {
            profile: Some(open_line_sketch(10.0, 0.0, 20.0, 30.0)),
            path: None,
        };
        let values = serde_json::json!({
            "angle": 180.0,
            "axis": "y"
        });
        let view = NodeView::new("sr-1", "surface_revolve", &values, false);
        let part = SurfaceRevolveNode.evaluate(view, &mut ctx).expect("surface revolve");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        assert!(
            !nodecraft_solidcore::is_manifold_solid(brep.inner()),
            "surface revolve must produce an open sheet, not a closed solid"
        );
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!((lo[1] - 0.0).abs() < 1.0e-2 && (hi[1] - 30.0).abs() < 1.0e-2);
    }

    #[test]
    fn surface_sweep_builds_open_sheet_with_twist_and_scale() {
        let profile = open_line_sketch(-10.0, 0.0, 10.0, 0.0);
        let path = open_arc_3d(30.0);
        let mut ctx = TestSurfaceSweepEval { profile: Some(profile), path: Some(path) };
        let values = serde_json::json!({
            "twist": 45.0,
            "scale": 1.5
        });
        let view = NodeView::new("ss-1", "surface_sweep", &values, false);
        let part = SurfaceSweepNode.evaluate(view, &mut ctx).expect("surface sweep");

        assert_eq!(part.bodies.len(), 1);
        let brep = part.bodies[0].body.brep();
        assert!(brep.faces().count() >= 1);
        assert!(
            !nodecraft_solidcore::is_manifold_solid(brep.inner()),
            "surface sweep must produce an open sheet, not a closed solid"
        );
        let (lo, hi) = brep.bounds().expect("bounds");
        assert!(hi[0] - lo[0] > 10.0 && hi[1] - lo[1] > 10.0);
    }
}
