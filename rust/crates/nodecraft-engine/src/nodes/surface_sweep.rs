//! Open-sheet surface generators:
//! - [`SurfaceExtrudeNode`] (`"surface_extrude"`): extrude an open or closed 2D/3D curve into an uncapped B-rep sheet.
//! - [`SurfaceRevolveNode`] (`"surface_revolve"`): revolve an open or closed 2D/3D curve around an axis into an uncapped B-rep sheet.
//! - [`SurfaceSweepNode`] (`"surface_sweep"`): sweep an open or closed profile curve along a path curve into an uncapped B-rep sheet.

use std::f64::consts::TAU;

use nodecraft_exact::Affine3;
use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::budget::Budget;
use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector3d::Vec3;
use nodecraft_solidcore::scx_paths;
use nodecraft_solidcore::{Brep, SolidBody};

use super::{BuiltinNode, NodeView, PartEval, sweep};
use crate::exact_curves::{CurveChain, point3};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, SketchOutput};

/// How far a curve that is not in one plane with its axis turns between two sections of its
/// surface. The surface is cubic between them: at this step it strays from the true circle by
/// less than a millionth of the radius.
const REVOLVE_STEP_DEGREES: f64 = 7.5;
/// The fewest steps of such a surface, for the cubic to have the sections it needs.
const MIN_REVOLVE_STEPS: f64 = 3.0;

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

/// The open sheet through `sections`, copies of one chain in order: straight between two of
/// them, cubic through more. A closed chain makes a tube with no slit.
///
/// The sections go to the kernel as already matched. Its plain sheet loft starts each closed
/// section where it lies nearest the one before, which twists copies set to one side.
fn sheet_through(
    kernel: &mut crate::kernel_pool::Kernel,
    sections: &[CurveChain],
) -> Result<Brep, String> {
    let sides: Vec<_> = sections.iter().map(CurveChain::sides).collect();
    kernel
        .with_cx(|cx| {
            let ends = [scx_make::loft::LoftEnd::Free; 2];
            scx_make::loft::loft_sheet_with_ends(&sides, ends, cx)
        })
        .map(|made| Brep::new(made.body))
        .map_err(|error| format!("surface sheet: {error}"))
}

fn extrude_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    dir: [f64; 3],
    distance: f64,
    symmetric: bool,
) -> Result<Brep, String> {
    let chain = profile.exact_path("Surface Extrude profile")?;
    let (from, to) = if symmetric { (-0.5 * distance, 0.5 * distance) } else { (0.0, distance) };

    // A curve across the direction sweeps planes and cylinders where it has lines and arcs.
    let up = Vec3::new(dir[0], dir[1], dir[2]);
    let hint = if up.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    if let Some(frame) = chain.start().and_then(|start| Frame::new(start, up, hint))
        && let Some((poly, joins)) = chain.in_plane(&frame)
    {
        let span =
            scx_make::Span::new(Length::from_mm(from.min(to)), Length::from_mm(from.max(to)));
        if let Ok(made) =
            kernel.with_cx(|cx| scx_make::extrude_sheet_joined(&poly, &joins, &frame, span, cx))
        {
            return Ok(Brep::new(made.body));
        }
    }

    let moved = |by: f64| {
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        chain.transformed(&Affine3::from_linear_translation(identity, scale3(dir, by)))
    };
    sheet_through(kernel, &[moved(from)?, moved(to)?])
}

fn revolve_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    origin: [f64; 3],
    axis_dir: [f64; 3],
    angle_deg: f64,
) -> Result<Brep, String> {
    let chain = profile.exact_path("Surface Revolve profile")?;
    let full = angle_deg.abs() >= 360.0 - 1.0e-6;
    let angle = if full { angle_deg.signum() * TAU } else { angle_deg.to_radians() };

    // A curve in one plane with the axis turns to cylinders, cones, spheres and tori where it
    // has lines and arcs. The plane is the one through the axis and its farthest point.
    let axis = Vec3::new(axis_dir[0], axis_dir[1], axis_dir[2]);
    let centre = point3(origin);
    let out = chain
        .polyline()
        .into_iter()
        .map(|p| {
            let from_centre = point3(p) - centre;
            from_centre - axis * from_centre.dot(axis)
        })
        .max_by(|a, b| a.length().total_cmp(&b.length()))
        .ok_or("Surface Revolve: the profile has no points.")?;
    if let Some(frame) = Frame::new(centre, out.cross(axis), out)
        && let Some((poly, joins)) = chain.in_plane(&frame)
    {
        let turn = if full {
            scx_make::Turn::Full
        } else {
            scx_make::Turn::Partial { from: angle.min(0.0), to: angle.max(0.0) }
        };
        if let Ok(made) =
            kernel.with_cx(|cx| scx_make::revolve_open(&poly, &joins, &frame, turn, cx))
        {
            return Ok(Brep::new(made.body));
        }
    }

    let steps = (angle_deg.abs() / REVOLVE_STEP_DEGREES).ceil().max(MIN_REVOLVE_STEPS);
    let sections = (0..=steps as usize)
        .map(|step| chain.transformed(&turn_about(origin, axis_dir, angle * step as f64 / steps)))
        .collect::<Result<Vec<_>, _>>()?;
    sheet_through(kernel, &sections)
}

/// The turn by `angle` about the axis through `origin` along the unit vector `axis`.
fn turn_about(origin: [f64; 3], axis: [f64; 3], angle: f64) -> Affine3 {
    let still = rotate_around_axis([0.0; 3], origin, axis, angle);
    let column = |unit: [f64; 3]| sub3(rotate_around_axis(unit, origin, axis, angle), still);
    let (x, y, z) = (column([1.0, 0.0, 0.0]), column([0.0, 1.0, 0.0]), column([0.0, 0.0, 1.0]));
    placed_axes(x, y, z, still)
}

/// The map that takes the world axes to `x`, `y`, `z` and the origin to `at`.
fn placed_axes(x: [f64; 3], y: [f64; 3], z: [f64; 3], at: [f64; 3]) -> Affine3 {
    Affine3::from_linear_translation(
        [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]],
        at,
    )
}

/// Whether a sweep is refused because the profile reaches past the centre of a bend. A solid
/// would cross itself there; a sheet may still be wanted, so it is made through sections.
fn is_tight_bend(error: &scx_paths::PathSweepCause) -> bool {
    matches!(
        error,
        scx_paths::PathSweepCause::Make(scx_make::MakeError::Refused(
            scx_make::Refusal::TightArc { .. }
        ))
    )
}

fn sweep_surface_sheet(
    kernel: &mut crate::kernel_pool::Kernel,
    profile: &SketchOutput,
    path: &SketchOutput,
    twist_deg: f64,
    end_scale: f64,
) -> Result<Brep, String> {
    let chain = profile.exact_path("Surface Sweep profile")?;

    // A flat profile takes the solid Sweep's route: walls by kind along lines and arcs, mitred
    // at the path's corners.
    let (origin, x, _, z) = sketch_plane_axes(profile);
    if profile.path_3d.is_none()
        && let Some(own) = Frame::new(point3(origin), Vec3::from_array(z), Vec3::from_array(x))
        && let Some((poly, joins)) = chain.in_plane(&own)
    {
        let point_path = sweep::sketch_to_point_path(path)?;
        let start = sweep::point_path_start_frame(&point_path)?;
        let frame = scx_make::PathFrame::Shaped(scx_make::Shape {
            orientation: scx_make::Orientation::Perpendicular,
            twist: twist_deg.to_radians(),
            end_scale,
        });
        let mut budget = Budget::unlimited();
        let made = kernel.with_cx(|cx| {
            scx_paths::sweep_point_path_open_joined(
                &poly,
                &joins,
                &start,
                &point_path,
                &frame,
                cx,
                &mut budget,
            )
        });
        match made {
            Ok(made) => return Ok(Brep::new(made.body)),
            Err(error) if sweep::takes_station_sweep(&error) || is_tight_bend(&error) => {}
            Err(error) => return Err(format!("Surface Sweep: {error:?}")),
        }
    }

    let raw_path = path.world_path()?;
    let path_pts = resample_polyline(&raw_path, raw_path.len().clamp(8, 64));

    // Compute rotation-minimizing (Bishop / parallel-transport) frames along the path.
    let frames = compute_rmf_frames(&path_pts)?;

    // The profile is held in its own sketch axes, or a 3D curve where it lies at the path's
    // start, and carried to each station with the twist and scale reached there.
    let (origin, x, y, z) = if profile.path_3d.is_none() {
        sketch_plane_axes(profile)
    } else {
        (path_pts[0], frames[0].normal, frames[0].binormal, frames[0].tangent)
    };
    let to_profile_axes = placed_axes(x, y, z, origin).inverse();

    let last = (frames.len() - 1) as f64;
    let sections = frames
        .iter()
        .enumerate()
        .map(|(j, station)| {
            let along = j as f64 / last;
            let scale = 1.0 + (end_scale - 1.0) * along;
            let (sin, cos) = (twist_deg.to_radians() * along).sin_cos();
            let turned = placed_axes(
                [cos * scale, sin * scale, 0.0],
                [-sin * scale, cos * scale, 0.0],
                [0.0, 0.0, scale],
                [0.0; 3],
            );
            let there = placed_axes(station.normal, station.binormal, station.tangent, station.pos);
            chain.transformed(&there.compose(turned).compose(to_profile_axes))
        })
        .collect::<Result<Vec<_>, _>>()?;
    sheet_through(kernel, &sections)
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

/// `count` points evenly spaced along the polyline `pts`.
fn resample_polyline(pts: &[[f64; 3]], count: usize) -> Vec<[f64; 3]> {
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
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let t = (i as f64) / ((count - 1) as f64);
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

    use crate::nodes::testing::{area, body, circle, close, run, spline, square, volume};
    use std::f64::consts::PI;

    /// `profile` through one of the three nodes: its sheet, and the solid that Boundary Patch
    /// makes by closing every rim, which only a sheet without a slit allows.
    fn sheet_and_solid(
        node_type: &str,
        values: serde_json::Value,
        profile: &Arc<Part>,
    ) -> [Brep; 2] {
        let sheet = Arc::new(run(node_type, values, &[("profile", profile)]).part.expect("sheet"));
        let solid = run("patch", serde_json::json!({}), &[("profile", &sheet)]);
        [body(&sheet), body(&solid.part.expect("closed"))]
    }

    /// A circle extrudes to a true cylinder with a rim at each end and no slit, square to its
    /// plane or leaning.
    #[test]
    fn an_extruded_circle_is_a_tube() {
        let values = serde_json::json!({"distance": 10.0});
        let [tube, solid] = sheet_and_solid("surface_extrude", values, &circle(5.0, 0.0));
        assert_eq!(tube.faces().count(), 1);
        assert_eq!(crate::nodes::open_rims(&tube).len(), 2);
        close(area(&tube), 100.0 * PI, 1.0e-6);
        close(volume(&solid), 250.0 * PI, 1.0e-6);

        let leaning = serde_json::json!({"distance": 10.0, "dx": 0.6, "dy": 0.0, "dz": 0.8});
        let [tube, solid] = sheet_and_solid("surface_extrude", leaning, &circle(5.0, 0.0));
        assert_eq!(crate::nodes::open_rims(&tube).len(), 2);
        close(volume(&solid), 200.0 * PI, 1.0e-3);
    }

    #[test]
    fn an_extruded_square_is_four_walls() {
        let values = serde_json::json!({"distance": 10.0, "symmetric": true});
        let [walls, solid] = sheet_and_solid("surface_extrude", values, &square(10.0, 0.0));
        assert_eq!(walls.faces().count(), 4);
        close(area(&walls), 400.0, 1.0e-9);
        close(volume(&solid), 1000.0, 1.0e-6);
    }

    /// A circle turned once about an axis in its plane is a whole torus, open nowhere.
    #[test]
    fn a_circle_turned_once_is_a_torus() {
        let values = serde_json::json!({"axis": "y", "originX": 20.0});
        let made = run("surface_revolve", values, &[("profile", &circle(5.0, 0.0))]);
        let torus = body(&made.part.expect("torus"));
        assert!(crate::nodes::open_rims(&torus).is_empty());
        close(area(&torus), 4.0 * PI * PI * 20.0 * 5.0, 1.0e-3);
    }

    /// A line askew to the axis turns to a waisted tube, r² = 100 + (z - 5)², with no slit.
    #[test]
    fn a_line_askew_to_the_axis_turns_to_a_closed_tube() {
        let line = spline(&[[10.0, -5.0, 0.0], [10.0, 5.0, 10.0]]);
        let values = serde_json::json!({"axis": "z"});
        let [tube, solid] = sheet_and_solid("surface_revolve", values, &line);
        assert_eq!(crate::nodes::open_rims(&tube).len(), 2);
        let expected = PI * (1000.0 + 250.0 / 3.0);
        close(volume(&solid), expected, 2.0e-6 * expected);
    }

    /// A circle carried along a path is a tube with no slit, of volume π·r² times the length
    /// of the path once closed: round a bend, and mitred at a corner.
    #[test]
    fn a_swept_circle_is_a_tube_along_bends_and_corners() {
        let corner =
            crate::nodes::testing::polygon(&[[0.0, 0.0], [20.0, 0.0], [20.0, 15.0]], false, 0.0);
        let bend = Arc::new(Part::from_sketch(open_arc_3d(30.0)));
        for (path, length) in [(corner, 35.0), (bend, 15.0 * PI)] {
            let profile = circle(2.0, 0.0);
            let wires = [("profile", &profile), ("path", &path)];
            let made = run("surface_sweep", serde_json::json!({}), &wires);
            let tube = Arc::new(made.part.expect("tube"));
            assert_eq!(crate::nodes::open_rims(&body(&tube)).len(), 2);
            let solid = run("patch", serde_json::json!({}), &[("profile", &tube)]);
            let expected = 4.0 * PI * length;
            close(volume(&body(&solid.part.expect("closed"))), expected, 1.0e-3 * expected);
        }
    }
}
