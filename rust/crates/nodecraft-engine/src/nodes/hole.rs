//! Hole: drill simple, counterbored, or countersunk holes into solid bodies.
//!
//! Placement priority:
//! 1. Connected `points` sketch (circle centers, or non-origin free points if no circles).
//! 2. Connected `plane` datum (starts at `plane.origin + u*x + v*y`, drills along `-plane.normal`).
//! 3. Connected `axis` datum (starts at `axis.origin`, drills along `axis.dir`).
//! 4. Picked planar `faces` on `shape` (drills at each face's geometric centroid along `-face.normal`).
//! 5. Fallback: top of the target body's bounding box at `(x, y, z_max)` drilling along `-Z`.
//!
//! When `pattern` is `"bolt_circle"` (and no `points` sketch is wired), the resolved
//! frame expands into `boltCount` holes evenly spaced on a circle of radius `boltRadius`
//! starting at `startAngle` in the plane's local `(u, v)` frame.
//!
//! Every hole variant (simple, blind with drill tip, counterbore, countersink)
//! builds one exact analytic revolved tool solid via `scx_make::revolve` and
//! subtracts all cutters in one `scx_ops::subtract_all` call.

use nodecraft_solidcore::scx_num::frame::Frame;
use nodecraft_solidcore::scx_num::vector2d::Point2;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::{Brep, SolidBody, scx_make};
use scx_threads::{metric, tap_drills, unified};

use super::plane::surface_point_and_normal;
use super::{BuiltinNode, NodeView, PartEval};
use crate::face_ref::{parse_face_references, resolve_face_references};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, RequestIndex, contract_bool, contract_number, contract_text, contract_vec2};

/// Registered for the `hole` contract id.
pub(crate) struct Hole;

#[derive(Clone, Debug)]
struct HoleSpec {
    kind: HoleKind,
    diameter: f64,
    through_all: bool,
    depth: f64,
    cb_diameter: f64,
    cb_depth: f64,
    cs_angle_deg: f64,
    flip: bool,
    bolt_circle: bool,
    bolt_count: usize,
    bolt_radius: f64,
    start_angle_deg: f64,
    offset_x: f64,
    offset_y: f64,
    custom_angles_deg: Vec<f64>,
    thread_spec: Option<ThreadHoleSpec>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoleKind {
    Simple,
    Counterbore,
    Countersink,
    Tapped,
}

/// Exact thread & tap-drill specification computed from [`scx_threads`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ThreadHoleSpec {
    pub designation: String,
    pub major_diameter_mm: f64,
    pub pitch_mm: f64,
    pub tap_drill_mm: f64,
    pub tpi: Option<f64>,
}

const MM_PER_INCH: f64 = 25.4;

/// Look up exact ISO metric / UNC / UNF / pipe thread dimensions and tap-drill
/// diameter (mm) directly from [`scx_threads`].
pub(crate) fn lookup_thread_spec(designation: &str) -> Result<ThreadHoleSpec, String> {
    let trimmed = designation.trim();
    if trimmed.is_empty() {
        return Err("Hole: thread designation must not be empty.".into());
    }

    if let Ok(thread) = tap_drills::Thread::from_designation(trimmed) {
        let basic = thread
            .basic()
            .map_err(|e| format!("Hole: thread {trimmed:?} basic dimensions failed: {e}"))?;
        let to_mm = |m: tap_drills::Measured| match m {
            tap_drills::Measured::Millimetres(l) => l.mm(),
            tap_drills::Measured::Inches(i) => i.inches() * MM_PER_INCH,
        };
        let preferred_class = if thread.classes().contains(&tap_drills::Class::Iso) {
            tap_drills::Class::Iso
        } else if thread.classes().contains(&tap_drills::Class::B1And2B) {
            tap_drills::Class::B1And2B
        } else {
            thread.classes().into_iter().next().unwrap_or(tap_drills::Class::Iso)
        };
        let drills = thread
            .drills(preferred_class)
            .map_err(|e| format!("Hole: tap drill lookup for {trimmed:?} failed: {e}"))?;
        let drill = drills
            .first()
            .ok_or_else(|| format!("Hole: no tap drill available for {trimmed:?}"))?;
        return Ok(ThreadHoleSpec {
            designation: thread.designation(),
            major_diameter_mm: to_mm(basic.major),
            pitch_mm: to_mm(basic.pitch),
            tap_drill_mm: drill.diameter_mm.mm(),
            tpi: basic.tpi,
        });
    }

    if let Ok(m) = metric::Thread::from_designation(trimmed) {
        let drill = tap_drills::iso_metric_drill(m.diameter(), m.pitch())
            .map_err(|e| format!("Hole: ISO metric tap drill for {trimmed:?} failed: {e}"))?;
        return Ok(ThreadHoleSpec {
            designation: m.designation(),
            major_diameter_mm: m.diameter().mm(),
            pitch_mm: m.pitch().mm(),
            tap_drill_mm: drill.mm(),
            tpi: None,
        });
    }

    if let Ok(u) = unified::Thread::from_designation(trimmed) {
        let tap_drill_mm = if let Some(hb) =
            tap_drills::Thread::new(tap_drills::Series::Handbook, tap_drills::Of::Unified(u))
        {
            let class = if hb.classes().contains(&tap_drills::Class::B1And2B) {
                tap_drills::Class::B1And2B
            } else {
                hb.classes().into_iter().next().unwrap_or(tap_drills::Class::B3)
            };
            hb.drills(class).ok().and_then(|d| d.into_iter().next()).map(|d| d.diameter_mm.mm())
        } else {
            None
        };
        let tap_drill_mm = match tap_drill_mm {
            Some(d) => d,
            None => {
                let basic = unified::basic(u.diameter(), u.tpi())
                    .map_err(|e| format!("Hole: unified thread {trimmed:?} failed: {e}"))?;
                basic.minor_internal.inches() * MM_PER_INCH
            }
        };
        return Ok(ThreadHoleSpec {
            designation: u.designation(),
            major_diameter_mm: u.diameter().inches() * MM_PER_INCH,
            pitch_mm: MM_PER_INCH / u.tpi(),
            tap_drill_mm,
            tpi: Some(u.tpi()),
        });
    }

    Err(format!("Hole: unrecognized thread designation {trimmed:?}"))
}

#[derive(Clone, Copy, Debug)]
struct HolePlacement {
    origin: [f64; 3],
    dir: [f64; 3],
}

impl HoleSpec {
    fn from_values(values: &serde_json::Value) -> Result<Self, String> {
        let hole_type = contract_text("hole", values, "holeType").to_ascii_lowercase();
        let kind = match hole_type.as_str() {
            "simple" => HoleKind::Simple,
            "counterbore" => HoleKind::Counterbore,
            "countersink" => HoleKind::Countersink,
            "tapped" | "threaded" => HoleKind::Tapped,
            other => {
                return Err(format!(
                    "Hole: unsupported holeType {other:?}; expected simple, counterbore, countersink, or tapped"
                ));
            }
        };
        let thread_spec = values
            .get("threadSize")
            .or_else(|| values.get("thread"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(lookup_thread_spec)
            .transpose()?;
        let diameter = if let Some(ref ts) = thread_spec {
            ts.tap_drill_mm
        } else {
            contract_number("hole", values, "diameter")
        };
        let through_all = contract_bool("hole", values, "throughAll");
        let depth = contract_number("hole", values, "depth");
        let cb_diameter = if matches!(kind, HoleKind::Counterbore | HoleKind::Countersink) {
            contract_number("hole", values, "cbDiameter")
        } else {
            diameter
        };
        let cb_depth = if kind == HoleKind::Counterbore {
            contract_number("hole", values, "cbDepth")
        } else {
            0.0
        };
        let cs_angle_deg = if kind == HoleKind::Countersink {
            contract_number("hole", values, "csAngle")
        } else {
            90.0
        };
        let flip = contract_bool("hole", values, "flip");
        let pattern = contract_text("hole", values, "pattern").to_ascii_lowercase();
        let bolt_circle = pattern == "bolt_circle";
        let bolt_count =
            contract_number("hole", values, "boltCount").round().clamp(1.0, 128.0) as usize;
        let bolt_radius = contract_number("hole", values, "boltRadius").max(0.0);
        let start_angle_deg = contract_number("hole", values, "startAngle");
        let [offset_x, offset_y] = contract_vec2("hole", values, "offset");
        let custom_angles_deg = values
            .get("angles")
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|v| {
                        v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
                    })
                    .filter(|v| v.is_finite())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        if !diameter.is_finite() || diameter <= 1.0e-4 {
            return Err("Hole: diameter must be positive.".into());
        }
        if !through_all && (!depth.is_finite() || depth <= 1.0e-4) {
            return Err("Hole: depth must be positive for blind holes.".into());
        }
        if matches!(kind, HoleKind::Counterbore | HoleKind::Countersink)
            && (!cb_diameter.is_finite() || cb_diameter <= diameter + 1.0e-4)
        {
            return Err("Hole: head diameter must be larger than bore diameter.".into());
        }
        if kind == HoleKind::Counterbore && (!cb_depth.is_finite() || cb_depth <= 1.0e-4) {
            return Err("Hole: counterbore head depth must be positive.".into());
        }
        if kind == HoleKind::Countersink
            && (!cs_angle_deg.is_finite() || cs_angle_deg <= 10.0 || cs_angle_deg >= 175.0)
        {
            return Err("Hole: countersink angle must be between 10° and 175°.".into());
        }

        Ok(Self {
            kind,
            diameter,
            through_all,
            depth,
            cb_diameter,
            cb_depth,
            cs_angle_deg,
            flip,
            bolt_circle,
            bolt_count,
            bolt_radius,
            start_angle_deg,
            offset_x,
            offset_y,
            custom_angles_deg,
            thread_spec,
        })
    }
}

impl BuiltinNode for Hole {
    fn node_types(&self) -> &'static [&'static str] {
        &["hole"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Hole has no shape input".into());
        };
        let spec = HoleSpec::from_values(node.values)?;
        let input_plane = ctx.input_part(&["plane"])?.as_deref().and_then(Part::datum_plane);
        let input_axis = ctx.input_part(&["axis"])?.as_deref().and_then(Part::datum_axis);
        let input_points = ctx.input_part(&["points"])?;
        let sketch_points = match input_points.as_deref() {
            Some(part) => Some(extract_sketch_points(part)?),
            None => None,
        };
        let references = parse_face_references(node.values)?;

        let solids = source.realized_bodies()?;
        let body_faces: Vec<usize> =
            solids.iter().map(|solid| solid.brep().faces().count()).collect();
        let face_selections =
            if input_plane.is_none() && input_axis.is_none() && !references.is_empty() {
                resolve_face_references(&references, &body_faces)?
            } else {
                vec![Vec::new(); solids.len()]
            };

        let mut bodies = Vec::with_capacity(solids.len());
        for (index, (body, selected_faces)) in solids.into_iter().zip(face_selections).enumerate() {
            let source_inst = source.bodies.get(index);
            let placements = resolve_placements(
                &body,
                input_plane,
                input_axis,
                sketch_points.as_deref(),
                &selected_faces,
                &spec,
            )?;
            if placements.is_empty() {
                if let Some(inst) = source_inst {
                    bodies.push(inst.clone());
                } else {
                    bodies.push(crate::BodyInstance {
                        body,
                        placement: nodecraft_exact::Placement::identity(),
                        realized: Default::default(),
                        source: None,
                        source_body: 0,
                        name: None,
                        color: None,
                        material: None,
                        provenance: Vec::new(),
                        face_origins: Vec::new(),
                    });
                }
                continue;
            }
            let spec_clone = spec.clone();
            let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
                let drilled = drill_body(kernel, &body, &placements, &spec_clone)?;
                Ok(TaskResult::from(NodeOutput::Shape(drilled)))
            }))?;
            if !result.warnings.is_empty() {
                ctx.warn(result.warnings);
            }
            let drilled = result
                .output
                .into_shape()
                .ok_or_else(|| "Hole task returned no shape".to_owned())?;
            // Drilled geometry has baked upstream placement and new topology;
            // clear `source` so `stamp_sources` mints a fresh BodyKey for this
            // Hole node instead of aliasing the upstream solid's GPU plan key.
            let face_count = drilled.brep().faces().count();
            let face_origins = source_inst
                .map(|b| crate::inherited_face_origins(&b.face_origins, face_count, node.id))
                .unwrap_or_default();
            bodies.push(crate::BodyInstance {
                body: drilled,
                placement: nodecraft_exact::Placement::identity(),
                realized: Default::default(),
                source: None,
                source_body: 0,
                name: source_inst.and_then(|b| b.name.clone()),
                color: source_inst.and_then(|b| b.color),
                material: source_inst.and_then(|b| b.material),
                provenance: source_inst.map(|b| b.provenance.clone()).unwrap_or_default(),
                face_origins,
            });
        }
        Ok(Part {
            bodies,
            sketches: source.sketches.clone(),
            datums: source.datums.clone(),
            physics: None,
            optics: None,
        })
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

struct SketchPointGroup {
    transformed: bool,
    local_uv: Vec<[f64; 2]>,
    plane_matrix: nodecraft_exact::Affine3,
    normal: [f64; 3],
}

fn extract_sketch_points(part: &Part) -> Result<Vec<SketchPointGroup>, String> {
    let mut groups = Vec::new();
    for inst in &part.sketches {
        let realized = inst.realized();
        let sketch = &realized.sketch;
        let matrix = realized.matrix();
        let rot = matrix.linear();
        let offset = matrix.translation();
        let is_identity = rot.iter().enumerate().all(|(r, row)| {
            row.iter()
                .enumerate()
                .all(|(c, &v)| (v - if r == c { 1.0 } else { 0.0 }).abs() <= 1.0e-9)
        }) && offset.iter().all(|&v| v.abs() <= 1.0e-9);

        let x = crate::matrix_column(&rot, 0);
        let y = crate::matrix_column(&rot, 1);
        let z = crate::matrix_column(&rot, 2);
        let raw_normal =
            [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        let n_len = crate::dot3(raw_normal, raw_normal).sqrt();
        let normal = if n_len > 1.0e-12 && n_len.is_finite() {
            crate::unit3(raw_normal, n_len)
        } else {
            let z_len = crate::dot3(z, z).sqrt();
            if z_len > 1.0e-12 && z_len.is_finite() {
                crate::unit3(z, z_len)
            } else {
                [0.0, 0.0, 1.0]
            }
        };

        let mut uv_points: Vec<[f64; 2]> = Vec::new();
        for curve in &sketch.curves {
            if let crate::sketch::CurveKind::Circle { c, .. } = curve.kind {
                if let Some(pos) = sketch.point(c) {
                    uv_points.push([pos.x, pos.y]);
                }
            }
        }
        if uv_points.is_empty() {
            let mut used = std::collections::HashSet::new();
            for curve in &sketch.curves {
                for pid in curve.kind.point_ids() {
                    used.insert(pid);
                }
            }
            for (idx, pt) in sketch.points.iter().enumerate() {
                if !used.contains(&idx) && pt.id != "origin" {
                    uv_points.push([pt.pos.x, pt.pos.y]);
                }
            }
        }
        if !uv_points.is_empty() {
            groups.push(SketchPointGroup {
                transformed: !is_identity,
                local_uv: uv_points,
                plane_matrix: matrix,
                normal,
            });
        }
    }
    if groups.is_empty() {
        return Err("Hole: points sketch contains no circle centers or free points.".into());
    }
    Ok(groups)
}

fn push_unique_placement(placements: &mut Vec<HolePlacement>, candidate: HolePlacement) {
    let duplicate = placements.iter().any(|existing| {
        let dx = existing.origin[0] - candidate.origin[0];
        let dy = existing.origin[1] - candidate.origin[1];
        let dz = existing.origin[2] - candidate.origin[2];
        dx * dx + dy * dy + dz * dz < 1.0e-12
    });
    if !duplicate {
        placements.push(candidate);
    }
}

fn expand_on_plane(
    plane: nodecraft_exact::DatumPlane,
    sign: f64,
    spec: &HoleSpec,
) -> Vec<HolePlacement> {
    let dir = [-plane.normal[0] * sign, -plane.normal[1] * sign, -plane.normal[2] * sign];
    let base = [
        plane.origin[0] + plane.x[0] * spec.offset_x + plane.y[0] * spec.offset_y,
        plane.origin[1] + plane.x[1] * spec.offset_x + plane.y[1] * spec.offset_y,
        plane.origin[2] + plane.x[2] * spec.offset_x + plane.y[2] * spec.offset_y,
    ];
    if !spec.custom_angles_deg.is_empty() && spec.bolt_radius > 1.0e-6 {
        return spec
            .custom_angles_deg
            .iter()
            .map(|&deg| {
                let rad = (spec.start_angle_deg + deg).to_radians();
                let (s, c) = rad.sin_cos();
                let u = spec.bolt_radius * c;
                let v = spec.bolt_radius * s;
                HolePlacement {
                    origin: [
                        base[0] + plane.x[0] * u + plane.y[0] * v,
                        base[1] + plane.x[1] * u + plane.y[1] * v,
                        base[2] + plane.x[2] * u + plane.y[2] * v,
                    ],
                    dir,
                }
            })
            .collect();
    }
    if spec.bolt_circle && spec.bolt_count >= 1 && spec.bolt_radius > 1.0e-6 {
        let step = 360.0 / spec.bolt_count as f64;
        return (0..spec.bolt_count)
            .map(|i| {
                let rad = (spec.start_angle_deg + step * i as f64).to_radians();
                let (s, c) = rad.sin_cos();
                let u = spec.bolt_radius * c;
                let v = spec.bolt_radius * s;
                HolePlacement {
                    origin: [
                        base[0] + plane.x[0] * u + plane.y[0] * v,
                        base[1] + plane.x[1] * u + plane.y[1] * v,
                        base[2] + plane.x[2] * u + plane.y[2] * v,
                    ],
                    dir,
                }
            })
            .collect();
    }
    vec![HolePlacement { origin: base, dir }]
}

fn resolve_target_planes(
    body: &SolidBody,
    input_plane: Option<nodecraft_exact::DatumPlane>,
    input_axis: Option<nodecraft_exact::DatumAxis>,
    selected_faces: &[usize],
    spec: &HoleSpec,
) -> Result<Vec<(nodecraft_exact::DatumPlane, f64)>, String> {
    let sign = if spec.flip { -1.0 } else { 1.0 };

    if let Some(plane) = input_plane {
        return Ok(vec![(plane, sign)]);
    }

    if let Some(axis) = input_axis {
        let normal = [-axis.dir[0], -axis.dir[1], -axis.dir[2]];
        let plane = nodecraft_exact::DatumPlane::from_normal_and_x(axis.origin, normal, None)
            .ok_or_else(|| "Hole: degenerate axis direction.".to_owned())?;
        return Ok(vec![(plane, sign)]);
    }

    if !selected_faces.is_empty() {
        let faces: Vec<_> = body.brep().faces().collect();
        let mut planes = Vec::with_capacity(selected_faces.len());
        for &face_index in selected_faces {
            let face = *faces
                .get(face_index)
                .ok_or_else(|| format!("Hole: face {face_index} does not exist"))?;
            let (point, normal, x_hint) = surface_point_and_normal(face, None, 0.0, 0.0)?;
            let plane = nodecraft_exact::DatumPlane::from_normal_and_x(point, normal, x_hint)
                .ok_or_else(|| format!("Hole: degenerate frame on face {face_index}"))?;
            planes.push((plane, sign));
        }
        return Ok(planes);
    }

    // Fallback: start at the top (or bottom if flipped) of the body bounding box.
    let (min, max) = body_bounds(body);
    let cx = 0.5 * (min[0] + max[0]);
    let cy = 0.5 * (min[1] + max[1]);
    let (oz, normal) =
        if spec.flip { (min[2], [0.0, 0.0, -1.0]) } else { (max[2], [0.0, 0.0, 1.0]) };
    Ok(vec![(
        nodecraft_exact::DatumPlane {
            origin: [cx, cy, oz],
            x: [1.0, 0.0, 0.0],
            y: [0.0, 1.0, 0.0],
            normal,
        },
        1.0,
    )])
}

fn resolve_placements(
    body: &SolidBody,
    input_plane: Option<nodecraft_exact::DatumPlane>,
    input_axis: Option<nodecraft_exact::DatumAxis>,
    sketch_points: Option<&[SketchPointGroup]>,
    selected_faces: &[usize],
    spec: &HoleSpec,
) -> Result<Vec<HolePlacement>, String> {
    let sign = if spec.flip { -1.0 } else { 1.0 };

    if let Some(groups) = sketch_points {
        let mut placements = Vec::new();
        let fallback_planes =
            if input_plane.is_some() || input_axis.is_some() || !selected_faces.is_empty() {
                Some(resolve_target_planes(body, input_plane, input_axis, selected_faces, spec)?)
            } else {
                None
            };
        for group in groups {
            if let Some(planes) = &fallback_planes {
                for &(plane, plane_sign) in planes {
                    let dir = [
                        -plane.normal[0] * plane_sign,
                        -plane.normal[1] * plane_sign,
                        -plane.normal[2] * plane_sign,
                    ];
                    for &[u, v] in &group.local_uv {
                        let origin = [
                            plane.origin[0] + plane.x[0] * u + plane.y[0] * v,
                            plane.origin[1] + plane.x[1] * u + plane.y[1] * v,
                            plane.origin[2] + plane.x[2] * u + plane.y[2] * v,
                        ];
                        push_unique_placement(&mut placements, HolePlacement { origin, dir });
                    }
                }
            } else if group.transformed {
                let dir =
                    [-group.normal[0] * sign, -group.normal[1] * sign, -group.normal[2] * sign];
                for &[u, v] in &group.local_uv {
                    let origin = group.plane_matrix.apply_point([u, v, 0.0]);
                    push_unique_placement(&mut placements, HolePlacement { origin, dir });
                }
            } else {
                // Default XY sketch with no datum plane or face: project onto the body's top/bottom bbox plane.
                let planes = resolve_target_planes(body, None, None, &[], spec)?;
                for (plane, plane_sign) in planes {
                    let dir = [
                        -plane.normal[0] * plane_sign,
                        -plane.normal[1] * plane_sign,
                        -plane.normal[2] * plane_sign,
                    ];
                    for &[u, v] in &group.local_uv {
                        let origin = [
                            plane.origin[0] + plane.x[0] * u + plane.y[0] * v,
                            plane.origin[1] + plane.x[1] * u + plane.y[1] * v,
                            plane.origin[2] + plane.x[2] * u + plane.y[2] * v,
                        ];
                        push_unique_placement(&mut placements, HolePlacement { origin, dir });
                    }
                }
            }
        }
        return Ok(placements);
    }

    let planes = resolve_target_planes(body, input_plane, input_axis, selected_faces, spec)?;
    let mut placements = Vec::new();
    for (plane, plane_sign) in planes {
        for p in expand_on_plane(plane, plane_sign, spec) {
            push_unique_placement(&mut placements, p);
        }
    }
    Ok(placements)
}

fn body_bounds(body: &SolidBody) -> ([f64; 3], [f64; 3]) {
    body.brep().bounds().unwrap_or(([0.0; 3], [0.0; 3]))
}

fn through_depth_for_body(body: &SolidBody, placement: HolePlacement) -> f64 {
    let (min, max) = body_bounds(body);
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
    // Project all 8 bbox corners along placement.dir from placement.origin.
    let mut max_proj: f64 = 0.0;
    for &x in &[min[0], max[0]] {
        for &y in &[min[1], max[1]] {
            for &z in &[min[2], max[2]] {
                let proj = (x - placement.origin[0]) * placement.dir[0]
                    + (y - placement.origin[1]) * placement.dir[1]
                    + (z - placement.origin[2]) * placement.dir[2];
                max_proj = max_proj.max(proj);
            }
        }
    }
    max_proj.max(diag * 0.25) + 2.0
}

fn drill_body(
    kernel: &mut crate::kernel_pool::Kernel,
    body: &SolidBody,
    placements: &[HolePlacement],
    spec: &HoleSpec,
) -> Result<SolidBody, String> {
    body.prove().map_err(|error| format!("Hole: {error}"))?;
    let mut cutters = Vec::with_capacity(placements.len());
    for &placement in placements {
        let cut_depth =
            if spec.through_all { through_depth_for_body(body, placement) } else { spec.depth };
        cutters.push(build_hole_cutter(kernel, placement, spec, cut_depth)?);
    }
    let drilled = crate::scx_ops::subtract_all(kernel, body, &cutters)
        .map_err(|error| format!("Hole: {error}"))?
        .ok_or_else(|| "Hole removed the entire solid body".to_owned())?;
    super::feature::in_part_colour(&drilled, std::slice::from_ref(body))
}

fn build_hole_cutter(
    kernel: &mut crate::kernel_pool::Kernel,
    placement: HolePlacement,
    spec: &HoleSpec,
    cut_depth: f64,
) -> Result<SolidBody, String> {
    let dir = Vec3::new(placement.dir[0], placement.dir[1], placement.dir[2]);
    let dir_len = dir.length();
    if !dir_len.is_finite() || dir_len <= 1.0e-12 {
        return Err("Hole: degenerate drill direction.".into());
    }
    let axis_dir = dir * (1.0 / dir_len);
    let helper = if axis_dir.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let n_s = axis_dir.cross(helper);
    let n_s = n_s * (1.0 / n_s.length());
    let x_r = axis_dir.cross(n_s);
    // `scx_make::revolve` revolves the 2D XY region about `rev_frame`'s +Y axis.
    let rev_frame = Frame::new(
        Point3::new(placement.origin[0], placement.origin[1], placement.origin[2]),
        n_s,
        x_r,
    )
    .ok_or_else(|| "Hole: degenerate revolution frame.".to_owned())?;

    let overshoot = (spec.diameter * 0.25).clamp(0.5, 2.0);
    let d_top = -overshoot;
    let r_bore = spec.diameter * 0.5;
    let d_bot = cut_depth;

    let mut profile: Vec<(f64, f64)> = Vec::with_capacity(8);
    profile.push((0.0, d_top));

    match spec.kind {
        HoleKind::Simple | HoleKind::Tapped => {
            profile.push((r_bore, d_top));
        }
        HoleKind::Counterbore => {
            let r_cb = spec.cb_diameter * 0.5;
            let cb_depth = spec.cb_depth.min(d_bot - 1.0e-3);
            if cb_depth <= 1.0e-4 {
                return Err("Hole: counterbore depth must be smaller than hole depth.".into());
            }
            profile.push((r_cb, d_top));
            profile.push((r_cb, cb_depth));
            profile.push((r_bore, cb_depth));
        }
        HoleKind::Countersink => {
            let r_cb = spec.cb_diameter * 0.5;
            let tan_half = (spec.cs_angle_deg * 0.5).to_radians().tan();
            let cs_depth = (r_cb - r_bore) / tan_half;
            if cs_depth >= d_bot - 1.0e-3 {
                return Err("Hole: countersink bevel is deeper than the hole depth.".into());
            }
            let r_top = r_cb + overshoot * tan_half;
            profile.push((r_top, d_top));
            profile.push((r_bore, cs_depth));
        }
    }

    profile.push((r_bore, d_bot));
    profile.push((0.0, d_bot));

    // Ensure CCW winding in 2D (signed area > 0).
    let mut area2 = 0.0;
    for i in 0..profile.len() {
        let (x0, y0) = profile[i];
        let (x1, y1) = profile[(i + 1) % profile.len()];
        area2 += x0 * y1 - x1 * y0;
    }
    if area2 < 0.0 {
        profile.reverse();
    }

    let mut segs = Vec::with_capacity(profile.len());
    for i in 0..profile.len() {
        let (x0, y0) = profile[i];
        let (x1, y1) = profile[(i + 1) % profile.len()];
        segs.push(scx_profile::Seg2::Line { a: Point2::new(x0, y0), b: Point2::new(x1, y1) });
    }
    let region = scx_profile::Region2 { outer: scx_profile::Loop2 { segs }, holes: Vec::new() };
    let scx_region = crate::record_region_to_scx(&region)?;
    let made = kernel
        .with_cx(|cx| scx_make::revolve(&scx_region, &rev_frame, scx_make::Turn::Full, cx))
        .map_err(|error| format!("Hole: failed to build cutter solid: {error}"))?;
    Ok(SolidBody::new(Brep::new(made.body)))
}

#[cfg(test)]
mod tests {
    use nodecraft_protocol::Request;

    fn eval_box_hole(values: serde_json::Value) -> crate::EngineOutput {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["hole"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "solid", "values": {"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 10.0}, "cache": {"key": "box"}},
                {"id": "hole", "type": "hole", "values": values, "cache": {"key": "hole"}}
            ],
            "connections": [
                {"from": "box", "to": "hole", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("hole request");
        crate::evaluate_exact(req, crate::EngineCache::new(), None)
    }

    #[test]
    fn simple_through_hole_cuts_cylindrical_bore() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "simple",
            "diameter": 6.0,
            "throughAll": true
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        assert_eq!(part.bodies.len(), 1);
        // Box (6 faces) + 1 cylindrical bore wall = 7 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 7);
    }

    #[test]
    fn blind_hole_with_drill_tip_adds_wall_and_cone() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "simple",
            "diameter": 6.0,
            "throughAll": false,
            "depth": 5.0,
            "tipAngle": 118.0
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        // Box (6) + cylindrical wall (1) + conical drill tip (1) = 8 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 8);
    }

    #[test]
    fn counterbore_hole_adds_recess_step_and_bore() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "counterbore",
            "diameter": 4.0,
            "cbDiameter": 8.0,
            "cbDepth": 3.0,
            "throughAll": true
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        // Box (6) + cb cylinder (1) + annular shelf (1) + main bore (1) = 9 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 9);
    }

    #[test]
    fn countersink_hole_adds_bevel_cone_and_bore() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "countersink",
            "diameter": 4.0,
            "cbDiameter": 8.0,
            "csAngle": 90.0,
            "throughAll": true
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        // Box (6) + countersink cone (1) + main bore (1) = 8 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 8);
    }

    #[test]
    fn hole_drills_on_wired_datum_plane() {
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["hole"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "solid", "values": {"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 10.0}, "cache": {"key": "box"}},
                {"id": "pl", "type": "plane", "values": {"mode": "offset", "plane": "yz", "offset": 10.0}, "cache": {"key": "pl"}},
                {"id": "hole", "type": "hole", "values": {"holeType": "counterbore", "diameter": 4.0, "cbDiameter": 7.0, "cbDepth": 2.5, "throughAll": true}, "cache": {"key": "hole"}}
            ],
            "connections": [
                {"from": "box", "to": "hole", "in": "shape", "out": "shape"},
                {"from": "pl", "to": "hole", "in": "plane", "out": "plane"}
            ]
        }))
        .expect("plane hole request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        assert_eq!(part.bodies[0].brep.faces().count(), 9);
    }

    #[test]
    fn hole_drills_on_picked_planar_face() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "counterbore",
            "diameter": 4.0,
            "cbDiameter": 7.0,
            "cbDepth": 2.0,
            "throughAll": true,
            "faces": [{"id": "face:4"}]
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        assert_eq!(part.bodies[0].brep.faces().count(), 9);
    }

    #[test]
    fn hole_rejects_head_smaller_than_bore() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "counterbore",
            "diameter": 8.0,
            "cbDiameter": 6.0,
            "cbDepth": 2.0,
            "throughAll": true
        }));
        assert!(out.response.node_errors.contains_key("hole"));
    }

    #[test]
    fn points_sketch_circle_centers_drill_multiple_holes() {
        let mut sketch = crate::sketch::Sketch::new();
        for (x, y) in [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0)] {
            let c = sketch.add_point(crate::sketch::Vec2::new(x, y), None).expect("center");
            sketch.add_curve(crate::sketch::CurveKind::Circle { c, r: 2.0 }, None).expect("circle");
        }
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["hole"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "solid", "values": {"primitiveType": "box", "length": 24.0, "width": 24.0, "height": 8.0}, "cache": {"key": "box"}},
                {"id": "pts", "type": "sketch", "values": {"sketch": serde_json::to_value(&sketch).unwrap()}, "cache": {"key": "pts"}},
                {"id": "hole", "type": "hole", "values": {"holeType": "simple", "diameter": 3.0, "throughAll": true}, "cache": {"key": "hole"}}
            ],
            "connections": [
                {"from": "box", "to": "hole", "in": "shape", "out": "shape"},
                {"from": "pts", "to": "hole", "in": "points", "out": "sketch"}
            ]
        }))
        .expect("points sketch hole request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        // Box (6 faces) + 3 cylindrical bores = 9 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 9);
    }

    #[test]
    fn points_sketch_free_points_drill_when_no_circles() {
        let mut sketch = crate::sketch::Sketch::new();
        sketch.add_point(crate::sketch::Vec2::new(-6.0, 0.0), None).expect("p1");
        sketch.add_point(crate::sketch::Vec2::new(6.0, 0.0), None).expect("p2");
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1,
            "targets": ["hole"],
            "meshTargets": [],
            "nodes": [
                {"id": "box", "type": "solid", "values": {"primitiveType": "box", "length": 24.0, "width": 16.0, "height": 6.0}, "cache": {"key": "box"}},
                {"id": "pts", "type": "sketch", "values": {"sketch": serde_json::to_value(&sketch).unwrap()}, "cache": {"key": "pts"}},
                {"id": "hole", "type": "hole", "values": {"holeType": "simple", "diameter": 3.0, "throughAll": true}, "cache": {"key": "hole"}}
            ],
            "connections": [
                {"from": "box", "to": "hole", "in": "shape", "out": "shape"},
                {"from": "pts", "to": "hole", "in": "points", "out": "sketch"}
            ]
        }))
        .expect("free points hole request");
        let out = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("hole part");
        // Box (6 faces) + 2 cylindrical bores = 8 faces.
        assert_eq!(part.bodies[0].brep.faces().count(), 8);
    }

    #[test]
    fn hole_mints_distinct_body_key_and_suppression_restores_undrilled_rotated_body() {
        let make_req = |suppressed: bool, hole_key: &str| -> Request {
            serde_json::from_value(serde_json::json!({
                "requestId": 1,
                "targets": ["hole"],
                "meshTargets": [],
                "nodes": [
                    {"id": "box", "type": "solid", "values": {"primitiveType": "box", "length": 20.0, "width": 10.0, "height": 6.0}, "cache": {"key": "box_v1"}},
                    {"id": "rot", "type": "translate", "values": {"rz": -35.0}, "cache": {"key": "rot_v1"}},
                    {"id": "hole", "type": "hole", "suppressed": suppressed, "values": {"holeType": "simple", "diameter": 4.0, "throughAll": true}, "cache": {"key": hole_key}}
                ],
                "connections": [
                    {"from": "box", "to": "rot", "in": "shape", "out": "shape"},
                    {"from": "rot", "to": "hole", "in": "shape", "out": "shape"}
                ]
            }))
            .expect("rotated hole request")
        };

        let active =
            crate::evaluate_exact(make_req(false, "hole_v1"), crate::EngineCache::new(), None);
        assert!(
            active.response.node_errors.is_empty(),
            "errors: {:?}",
            active.response.node_errors
        );
        let upstream = active.exact_parts.get("rot").expect("upstream rotated part");
        let drilled = active.exact_parts.get("hole").expect("drilled part");
        assert_eq!(upstream.bodies[0].brep.faces().count(), 6);
        assert_eq!(drilled.bodies[0].brep.faces().count(), 7);
        assert_ne!(
            drilled.bodies[0].key.source, upstream.bodies[0].key.source,
            "Hole must mint its own source key instead of aliasing the upstream solid's GPU BodyKey"
        );

        let suppressed =
            crate::evaluate_exact(make_req(true, "hole_v1"), crate::EngineCache::new(), None);
        assert!(
            suppressed.response.node_errors.is_empty(),
            "errors: {:?}",
            suppressed.response.node_errors
        );
        let passthrough = suppressed.exact_parts.get("hole").expect("suppressed hole part");
        assert_eq!(
            passthrough.bodies[0].brep.faces().count(),
            6,
            "suppressed Hole must return the undrilled upstream solid"
        );
        assert_eq!(
            passthrough.bodies[0].key.source, upstream.bodies[0].key.source,
            "suppressed Hole must preserve upstream source identity"
        );
        assert_eq!(
            passthrough.bodies[0].placement, upstream.bodies[0].placement,
            "suppressed Hole must preserve upstream rotation without double-applying it"
        );
    }

    #[test]
    fn scx_threads_lookup_computes_exact_metric_unc_and_unf_tap_drills() {
        let m6 = super::lookup_thread_spec("M6").expect("M6");
        assert!((m6.major_diameter_mm - 6.0).abs() < 1.0e-9);
        assert!((m6.pitch_mm - 1.0).abs() < 1.0e-9);
        assert!((m6.tap_drill_mm - 5.0).abs() < 1.0e-9);

        // ISO 2306: M8 coarse pitch 1.25 rounds to 1.2 (banker's rounding) -> 8.0 - 1.2 = 6.8 mm.
        let m8 = super::lookup_thread_spec("M8").expect("M8");
        assert!((m8.pitch_mm - 1.25).abs() < 1.0e-9);
        assert!((m8.tap_drill_mm - 6.8).abs() < 1.0e-9);

        let m8_fine = super::lookup_thread_spec("M8x1").expect("M8x1");
        assert!((m8_fine.pitch_mm - 1.0).abs() < 1.0e-9);
        assert!((m8_fine.tap_drill_mm - 7.0).abs() < 1.0e-9);

        // ISO 2306 Table 3: 1/4-20 UNC -> 5.10 mm tap drill.
        let unc = super::lookup_thread_spec("1/4-20 UNC").expect("1/4-20 UNC");
        assert_eq!(unc.tpi, Some(20.0));
        assert!((unc.tap_drill_mm - 5.10).abs() < 1.0e-9);

        // ISO 2306 Table 4: #10-32 UNF -> 4.10 mm tap drill.
        let unf = super::lookup_thread_spec("#10-32 UNF").expect("#10-32 UNF");
        assert_eq!(unf.tpi, Some(32.0));
        assert!((unf.tap_drill_mm - 4.10).abs() < 1.0e-9);
    }

    #[test]
    fn tapped_hole_drills_exact_scx_threads_tap_drill_diameter() {
        let out = eval_box_hole(serde_json::json!({
            "holeType": "tapped",
            "threadSize": "M8",
            "throughAll": true
        }));
        assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
        let part = out.exact_parts.get("hole").expect("tapped hole part");
        assert_eq!(part.bodies[0].brep.faces().count(), 7);
        let vol = nodecraft_layers::kernel_volume(&part.bodies[0].brep).expect("volume");
        let expected_vol = 20.0 * 20.0 * 10.0 - std::f64::consts::PI * 3.4_f64.powi(2) * 10.0;
        assert!(
            (vol - expected_vol).abs() < 1.0,
            "expected M8 tap drill (6.8 mm) remaining volume ≈ {expected_vol}, got {vol}"
        );
    }
}
