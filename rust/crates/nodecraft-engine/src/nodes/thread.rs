//! Helical Thread Generator:
//! [`ThreadNode`] (`thread`) generates exact ISO 68-1 60° V-profile external or
//! internal helical threads (single- or multi-start, right- or left-hand) in
//! either `"modeled"` (exact helical B-rep via `scx_paths::sweep_helix` /
//! `scx_make::screw`) or `"cosmetic"` mode, standalone or applied to a wired
//! `shape` body.
//!
//! A modeled thread on a wired body is made in two steps, so its form never
//! depends on the blank it started from:
//!
//! 1. The rod or hole is brought to the thread's *crest* cylinder (the major
//!    diameter of an external thread, the minor of an internal one) over the
//!    threaded length.
//! 2. The helical groove between the crest and the root is cut out of it.
//!
//! A rod must lie between the minor and the major diameter. So must a hole,
//! except that a smaller hole is opened to the minor diameter, as drilling it for
//! the tap would, with a warning. Any other blank is an error.

use nodecraft_solidcore::scx_surface::Surface;
use nodecraft_solidcore::{Brep, SolidBody, scx_bodyq, scx_mass, scx_paths, with_cx};
use scx_boolean::BooleanOp;
use scx_num::budget::Budget;
use scx_num::frame::Frame;
use scx_num::units::Length;
use scx_num::vector2d::Point2;
use scx_num::vector3d::{Point3, Vec3};
use scx_planar::{Region, Segment};
use scx_threads::catalogue::Groove;
use scx_threads::{Side, catalogue, custom};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{BodyInstance, Part, RequestIndex};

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

/// The basic 60° V-thread form both ISO 68-1 and ASME B1.1 share (all in mm).
#[derive(Clone, Copy, Debug)]
struct ThreadDimensions {
    major_d: f64,
    minor_d: f64,
    pitch: f64,
    internal: bool,
    /// The groove cut into the crest cylinder, from the kernel's thread tables.
    groove: Groove,
}

impl ThreadDimensions {
    fn compute(standard: &str, diameter: f64, pitch: f64, internal: bool) -> Result<Self, String> {
        if !diameter.is_finite() || diameter <= 0.5 {
            return Err("Thread `diameter` must be finite and greater than 0.5 mm.".into());
        }
        if !pitch.is_finite() || pitch <= 0.1 {
            return Err("Thread `pitch` must be finite and greater than 0.1 mm.".into());
        }
        if !matches!(standard, "iso_metric" | "unc" | "custom") {
            return Err(format!(
                "Thread: unsupported standard `{standard}` (expected `iso_metric`, `unc`, or `custom`)."
            ));
        }
        let side = if internal { Side::Internal } else { Side::External };
        let groove = custom::Profile::v(60.0)
            .and_then(|form| {
                custom::Thread::of_mm(form, Length::from_mm(diameter), Length::from_mm(pitch))
            })
            .and_then(|thread| catalogue::Thread::from(thread).groove(side))
            .map_err(|error| format!("Thread: Ø{diameter:.3} x {pitch:.3} mm: {error}"))?;
        let (crest_d, root_d) = (2.0 * groove.crest_r.mm(), 2.0 * groove.root_r.mm());
        let minor_d = crest_d.min(root_d);
        if minor_d <= 0.2 {
            return Err(format!(
                "Thread pitch ({pitch:.3} mm) is too large for diameter ({diameter:.3} mm)."
            ));
        }
        Ok(Self { major_d: crest_d.max(root_d), minor_d, pitch, internal, groove })
    }

    fn blank_kind(&self) -> &'static str {
        if self.internal { "hole" } else { "rod" }
    }

    /// The diameter the blank is brought to before the groove is cut.
    fn crest_d(&self) -> f64 {
        2.0 * self.groove.crest_r.mm()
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

    fn of(frame: &Frame) -> Self {
        let (o, x, y, z) =
            (frame.origin(), frame.x().as_vec(), frame.y().as_vec(), frame.z().as_vec());
        Self {
            origin: [o.x, o.y, o.z],
            dir: [z.x, z.y, z.z],
            radial_x: [x.x, x.y, x.z],
            radial_y: [y.x, y.y, y.z],
        }
    }

    /// The meridian half-plane at `angle` about the axis, `axial` along it: `x` is
    /// the radius and `y` the height.
    fn meridian(&self, axial: f64, angle: f64) -> Result<Frame, String> {
        let (sin, cos) = angle.sin_cos();
        let o = add3(self.origin, scale3(self.dir, axial));
        let x = add3(scale3(self.radial_x, cos), scale3(self.radial_y, sin));
        let normal = sub3(scale3(self.radial_x, sin), scale3(self.radial_y, cos));
        Frame::new(
            Point3::new(o[0], o[1], o[2]),
            Vec3::new(normal[0], normal[1], normal[2]),
            Vec3::new(x[0], x[1], x[2]),
        )
        .ok_or_else(|| "Thread: degenerate axis frame.".to_owned())
    }

    /// Distance along the axis of `point` from the origin, and off the axis.
    fn locate(&self, point: [f64; 3]) -> (f64, f64) {
        let from = sub3(point, self.origin);
        let height = dot3(from, self.dir);
        let off = sub3(from, scale3(self.dir, height));
        (height, dot3(off, off).sqrt())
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

/// Two places closer than this are one (the document's zone tolerance).
fn coincidence() -> f64 {
    nodecraft_kernel_profile::document().resolution().zone().mm()
}

/// A round wall of a body: the cylindrical faces of one side, axis and radius
/// that meet along the axis (a kernel or a STEP file may split a rod's wall).
#[derive(Clone, Copy, Debug)]
struct RoundWall {
    axis: ThreadAxis,
    radius: f64,
    /// Where the wall starts and ends along `axis`.
    span: [f64; 2],
    area: f64,
    /// The Look colour of its first face.
    color: Option<[f32; 3]>,
}

impl RoundWall {
    /// Every rod (`internal` false) or hole wall of `brep`, in face order. Only a
    /// wall wrapping more than half a turn is one: a fillet or a slot end holds no
    /// mating thread.
    fn all(brep: &Brep, internal: bool) -> Vec<Self> {
        let mut walls: Vec<Self> = Vec::new();
        for face in brep.faces() {
            let Surface::Cylinder(cylinder) = face.surface() else { continue };
            let tolerance = Length::from_mm(coincidence());
            let Ok(found) = scx_bodyq::cylinder_extent(brep.inner(), face.id(), tolerance) else {
                continue; // material on both sides or neither: no rod or hole
            };
            if found.cylinder.material_toward_axis == internal {
                continue;
            }
            let Some(area) = face_area(face) else { continue };
            let mut wall = Self {
                axis: ThreadAxis::of(cylinder.frame()),
                radius: cylinder.radius().mm(),
                span: found.range.map(Length::mm),
                area,
                color: brep.face_colors().get(&face.id()).copied(),
            };
            while let Some(at) = walls.iter().position(|other| other.meets(&wall)) {
                wall = walls.remove(at).joined(&wall);
            }
            walls.push(wall);
        }
        walls.retain(|wall| wall.wrap() > 0.5 + WRAP_SLACK);
        walls
    }

    fn diameter(&self) -> f64 {
        2.0 * self.radius
    }

    fn length(&self) -> f64 {
        self.span[1] - self.span[0]
    }

    /// The part of its full cylinder the wall covers: 1 unless a flat, a keyway, a
    /// cross hole or a slanted end interrupts it.
    fn wrap(&self) -> f64 {
        self.area / (std::f64::consts::TAU * self.radius * self.length())
    }

    /// `other`'s span along this wall's axis, when both are on one cylinder.
    fn span_of(&self, other: &Self) -> Option<[f64; 2]> {
        let ends = other
            .span
            .map(|h| self.axis.locate(add3(other.axis.origin, scale3(other.axis.dir, h))));
        let same = (self.radius - other.radius).abs() <= coincidence()
            && ends.iter().all(|&(_, off)| off <= coincidence());
        same.then(|| [ends[0].0.min(ends[1].0), ends[0].0.max(ends[1].0)])
    }

    fn meets(&self, other: &Self) -> bool {
        self.span_of(other).is_some_and(|[from, to]| {
            from <= self.span[1] + coincidence() && to >= self.span[0] - coincidence()
        })
    }

    fn joined(self, other: &Self) -> Self {
        let [from, to] = self.span_of(other).unwrap_or(self.span);
        Self {
            span: [self.span[0].min(from), self.span[1].max(to)],
            area: self.area + other.area,
            ..self
        }
    }

    /// The one of `walls` the thread belongs on: one whose diameter fits the thread,
    /// else a hole that can be opened to it, the nearest to the crest diameter first.
    /// An error states what is there instead.
    fn for_thread(walls: &[Self], dims: &ThreadDimensions) -> Result<Self, String> {
        let (minor, major) = (dims.minor_d, dims.major_d);
        let kind = dims.blank_kind();
        let limits = if dims.internal {
            format!(
                "an internal thread needs a hole no larger than its Ø{major:.3} mm major \
                 diameter, at best its Ø{minor:.3} mm minor diameter"
            )
        } else {
            format!(
                "an external thread needs a rod between its Ø{minor:.3} mm minor and \
                 Ø{major:.3} mm major diameters"
            )
        };
        let slack = 2.0 * coincidence();
        // 0: in the thread's range, 1: a hole to open, 2: too small or too large.
        let rank = |wall: &Self| {
            let d = wall.diameter();
            if d > major + slack {
                2
            } else if d >= minor - slack {
                0
            } else if dims.internal {
                1
            } else {
                2
            }
        };
        let off = |wall: &Self| (wall.diameter() - dims.crest_d()).abs();
        let wall = *walls
            .iter()
            .min_by(|a, b| rank(a).cmp(&rank(b)).then(off(a).total_cmp(&off(b))))
            .ok_or_else(|| {
                format!("Thread: the wired body has no round {kind} to thread; {limits}.")
            })?;
        if rank(&wall) == 2 {
            let d = wall.diameter();
            let (how, which, limit) =
                if d > major { ("larger", "major", major) } else { ("smaller", "minor", minor) };
            return Err(format!(
                "Thread: the Ø{d:.3} mm {kind} is {how} than the thread's Ø{limit:.3} mm \
                 {which} diameter; {limits}."
            ));
        }
        Ok(wall)
    }
}

/// How near a [`RoundWall::wrap`] is told from a half or a whole turn: far above what
/// the area is measured to, far below any flat or cross hole worth modelling.
const WRAP_SLACK: f64 = 1.0e-6;

fn face_area(face: nodecraft_solidcore::scx_brep::Face<'_>) -> Option<f64> {
    let accuracy = scx_mass::RelAccuracy::new(1.0e-9).ok()?;
    let measured = with_cx(|cx| {
        scx_mass::face_area(face, accuracy, cx.scratch, &mut Budget::unlimited(), cx.stop)
    });
    measured.ok().map(|area| area.value)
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

        let dims = ThreadDimensions::compute(&standard, diameter, pitch, internal)?;
        let shape_part = ctx.input_part(&["shape"])?;
        let label = thread_label(&standard, &dims, &mode, starts, left_hand);

        let Some(input) = shape_part else {
            let axis = ThreadAxis::world_z(0.0);
            let blank = build_crest_blank(&dims, length, &axis)?;
            let made = if mode == "cosmetic" {
                blank
            } else {
                cut_grooves(blank, &dims, [0.0, length], starts, left_hand, &axis)?
            };
            let mut part = Part::from_brep(made);
            if let Some(body) = part.bodies.first_mut() {
                body.name = Some(label);
            }
            return Ok(part);
        };

        let Some(source) = input.bodies.first() else {
            return Err("Thread `shape` input contains no solid bodies.".into());
        };
        if input.bodies.len() > 1 {
            ctx.warn(vec![format!(
                "Thread: only the first of the {} wired bodies is threaded; the others pass \
                 through unchanged. Select one body per Thread node to thread more.",
                input.bodies.len()
            )]);
        }

        if mode == "cosmetic" {
            let mut part = input.as_ref().clone();
            // The callout is all a cosmetic thread adds, so it joins the body's name.
            part.bodies[0].name = Some(match &source.name {
                Some(name) => format!("{name}, {label}"),
                None => label,
            });
            return Ok(part);
        }

        let blank = input.realized_bodies()?.swap_remove(0);
        let (threaded, warnings) = thread_blank(blank.brep(), &dims, length, starts, left_hand)?;
        ctx.warn(warnings);
        let faces = threaded.faces().count();
        let mut bodies = input.bodies.clone();
        bodies[0] = BodyInstance {
            body: SolidBody::new(threaded),
            placement: nodecraft_exact::Placement::identity(),
            realized: Default::default(),
            source: None,
            source_body: 0,
            name: source.name.clone().or(Some(label)),
            color: source.color,
            material: source.material,
            provenance: source.provenance.clone(),
            face_origins: crate::inherited_face_origins(&source.face_origins, faces, node.id),
        };
        Ok(Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None })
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
    mode: &str,
    starts: usize,
    left_hand: bool,
) -> String {
    let prefix = match standard {
        "iso_metric" => format!("M{:.1}x{:.2}", dims.major_d, dims.pitch),
        "unc" => format!("UNC {:.1}x{:.2}", dims.major_d, dims.pitch),
        _ => format!("Thread Ø{:.1}x{:.2}", dims.major_d, dims.pitch),
    };
    let kind = if dims.internal { "Internal" } else { "External" };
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

/// The ring between radii `inner` and `outer` over `span`.
fn make_ring(axis: &ThreadAxis, inner: f64, outer: f64, span: [f64; 2]) -> Result<Brep, String> {
    let [from, to] = span;
    let region = ccw_polygon_region(&[[inner, from], [outer, from], [outer, to], [inner, to]])?;
    let plane = axis.meridian(0.0, 0.0)?;
    let made = with_cx(|cx| scx_make::revolve(&region, &plane, scx_make::Turn::Full, cx))
        .map_err(|error| format!("Thread ring: {error}"))?;
    Ok(Brep::new(made.body))
}

/// A standalone thread before its groove is cut: a rod at the major diameter, or a
/// nut 1.6 times it across with a bore at the minor.
fn build_crest_blank(
    dims: &ThreadDimensions,
    length: f64,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    if dims.internal {
        make_ring(axis, dims.minor_d * 0.5, dims.major_d * 0.8, [0.0, length])
    } else {
        make_cylinder(axis, 0.0, dims.major_d * 0.5, length)
    }
}

fn combine(a: &Brep, b: &Brep, op: BooleanOp, what: &str) -> Result<Brep, String> {
    nodecraft_layers::boolean_breps_ops(a, b, op)
        .map_err(|error| format!("Thread {what} failed: {error}"))?
        .ok_or_else(|| format!("Thread {what} left no material."))
}

/// Thread the rod or hole of `blank` that fits `dims`: bring it to the crest
/// diameter over the threaded length, then cut the groove. The length is held to
/// the wall it is cut in, so nothing past either end of it is touched.
fn thread_blank(
    blank: &Brep,
    dims: &ThreadDimensions,
    length: f64,
    starts: usize,
    left_hand: bool,
) -> Result<(Brep, Vec<String>), String> {
    let walls = RoundWall::all(blank, dims.internal);
    let wall = RoundWall::for_thread(&walls, dims)?;
    let kind = dims.blank_kind();
    let mut warnings = Vec::new();
    let alike = walls.iter().filter(|w| (w.radius - wall.radius).abs() <= coincidence()).count();
    if alike > 1 {
        warnings.push(format!(
            "Thread: the body has {alike} Ø{:.3} mm {kind}s; only the first is threaded.",
            wall.diameter()
        ));
    }
    if length > wall.length() + coincidence() {
        warnings.push(format!(
            "Thread: the length of {length:.3} mm is more than the Ø{:.3} mm {kind} has; \
             it is threaded over its whole {:.3} mm.",
            wall.diameter(),
            wall.length()
        ));
    }
    let span = [wall.span[0], wall.span[0] + length.min(wall.length())];
    let (crest, radius) = (dims.crest_d() * 0.5, wall.radius);
    let short = if dims.internal { radius - crest } else { crest - radius };
    let at_crest = if short > coincidence() {
        if wall.wrap() < 1.0 - WRAP_SLACK {
            return Err(format!(
                "Thread: the Ø{:.3} mm {kind} is interrupted by a flat, a keyway, a cross hole \
                 or a slanted end, and bringing it to the thread's Ø{:.3} mm crest would fill \
                 that in; make it Ø{:.3} mm.",
                wall.diameter(),
                dims.crest_d(),
                dims.crest_d()
            ));
        }
        let ring = make_ring(&wall.axis, radius.min(crest), radius.max(crest), span)?;
        combine(blank, &ring, BooleanOp::Union, "crest ring")?
    } else if short < -coincidence() {
        warnings.push(format!(
            "Thread: the Ø{:.3} mm hole is smaller than the thread's Ø{:.3} mm minor diameter; \
             it is opened to that over the threaded length.",
            wall.diameter(),
            dims.minor_d
        ));
        let bore = make_cylinder(&wall.axis, span[0], crest, span[1] - span[0])?;
        combine(blank, &bore, BooleanOp::Subtract, "bore")?
    } else {
        blank.clone()
    };
    let mut threaded = cut_grooves(at_crest, dims, span, starts, left_hand, &wall.axis)?;
    // The faces the thread made stand where the wall was, so they keep its colour.
    if let Some(color) = wall.color {
        let mut colors = threaded.face_colors().clone();
        for face in threaded.faces().filter(|face| blank.face(face.id()).is_none()) {
            colors.insert(face.id(), color);
        }
        threaded = threaded.with_face_colors(colors);
    }
    Ok((threaded, warnings))
}

/// Cut one helical groove per start into the crest cylinder of `body` over `span`.
fn cut_grooves(
    mut body: Brep,
    dims: &ThreadDimensions,
    span: [f64; 2],
    starts: usize,
    left_hand: bool,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    for start in 0..starts {
        let groove = build_groove(dims, span, starts, start, left_hand, axis)?;
        let what = format!("cut of start {}", start + 1);
        body = combine(&body, &groove, BooleanOp::Subtract, &what)?;
    }
    Ok(body)
}

/// One start's groove over `span`: the kernel's section of it, whose flanks run on a
/// little past the crest into air, on an exact helix (`scx_paths::sweep_helix`).
fn build_groove(
    dims: &ThreadDimensions,
    span: [f64; 2],
    starts: usize,
    start: usize,
    left_hand: bool,
    axis: &ThreadAxis,
) -> Result<Brep, String> {
    let lead = dims.pitch * starts as f64;
    let length = span[1] - span[0];
    let (section, _) = dims.groove.section(dims.groove.crest_r);
    let region = ccw_polygon_region(&section)?;

    // A tooth of either side is centred on the start plane at angle zero, so an
    // external groove, which lies between teeth, is half a pitch on. The sweep runs a
    // whole turn past both ends, where the section is clear of the span.
    let phase = if dims.internal { 0.0 } else { dims.pitch * 0.5 };
    let angle = start as f64 * std::f64::consts::TAU / starts as f64;
    let plane = axis.meridian(span[0] + phase - lead, angle)?;
    let turns = length / lead + 2.0;

    let sign = if left_hand { -1.0 } else { 1.0 };
    let up = scale3(axis.dir, sign);
    let helix = scx_paths::Helix { pitch: sign * lead, turns, law: &[] };
    let made = with_cx(|cx| {
        scx_paths::sweep_helix(
            &region,
            &plane,
            plane.origin(),
            Vec3::new(up[0], up[1], up[2]),
            &helix,
            cx,
        )
    })
    .map_err(|error| format!("Thread helical sweep failed: {error:?}"))?;

    let clear = dims.major_d * 0.5 + dims.pitch;
    let can = make_cylinder(axis, span[0], clear, length)?;
    combine(&Brep::new(made.body), &can, BooleanOp::Intersect, "end trim")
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
        warnings: Vec<String>,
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

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn try_thread(
        values: serde_json::Value,
        shape: Option<Part>,
    ) -> Result<(Part, Vec<String>), String> {
        let mut ctx = TestThreadEval { shape: shape.map(Arc::new), warnings: Vec::new() };
        let view = NodeView::new("thr-1", "thread", &values, false);
        ThreadNode.evaluate(view, &mut ctx).map(|part| (part, ctx.warnings))
    }

    fn eval_thread(values: serde_json::Value, shape: Option<Part>) -> Part {
        try_thread(values, shape).expect("thread evaluate").0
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

    const MAJOR: f64 = 10.0;
    const PITCH: f64 = 1.5;
    /// ISO 68-1 basic minor diameter of M10x1.5, `D - 5H/4` with `H = P sqrt(3) / 2`.
    const MINOR: f64 = 8.376_202_367_904_178;
    /// The walls are exact screw surfaces, so a volume is off only by its
    /// quadrature, which `kernel_volume` asks to 1e-6 of the value.
    const VOLUME_REL: f64 = 2.0e-6;

    fn m10(length: f64) -> serde_json::Value {
        serde_json::json!({
            "standard": "iso_metric", "diameter": MAJOR, "pitch": PITCH, "length": length,
        })
    }

    fn m10_with(length: f64, extra: serde_json::Value) -> serde_json::Value {
        let mut values = m10(length);
        for (key, value) in extra.as_object().expect("object") {
            values[key] = value.clone();
        }
        values
    }

    fn m10_internal(length: f64) -> serde_json::Value {
        m10_with(length, serde_json::json!({"internal": true}))
    }

    fn disc(diameter: f64, length: f64) -> f64 {
        std::f64::consts::PI * 0.25 * diameter * diameter * length
    }

    /// Volume inside the basic 60° profile over `length`, by Pappus. At radius `r`
    /// the tooth is `P/8 + 2 (R - r) tan 30°` wide, and at any height a turn about
    /// the axis passes one whole pitch, so it fills that width over `P` of the
    /// circle whatever the length, the hand or the number of starts. An internal
    /// thread takes out exactly this volume.
    fn profile_volume(length: f64) -> f64 {
        let slope = 2.0 * 30.0_f64.to_radians().tan();
        let moment =
            |r: f64| (PITCH / 8.0 + slope * MAJOR * 0.5) * r * r / 2.0 - slope * r * r * r / 3.0;
        disc(MINOR, length)
            + std::f64::consts::TAU / PITCH * length * (moment(MAJOR * 0.5) - moment(MINOR * 0.5))
    }

    fn upright(x: f64, z: f64) -> Frame {
        Frame::new(Point3::new(x, 0.0, z), Vec3::Z, Vec3::X).expect("frame")
    }

    /// A cylinder about Z from height `z`.
    fn cylinder(z: f64, diameter: f64, height: f64) -> Brep {
        cylinder_on(&upright(0.0, z), diameter, height)
    }

    fn cylinder_on(frame: &Frame, diameter: f64, height: f64) -> Brep {
        let made = with_cx(|cx| {
            scx_make::cylinder(frame, Length::from_mm(diameter * 0.5), Length::from_mm(height), cx)
        })
        .expect("cylinder");
        Brep::new(made.body)
    }

    /// A box of `size`, its low corner at `low`.
    fn block(low: [f64; 3], size: [f64; 3]) -> Brep {
        let frame =
            Frame::new(Point3::new(low[0], low[1], low[2]), Vec3::Z, Vec3::X).expect("frame");
        let made =
            with_cx(|cx| scx_make::block(&frame, size.map(Length::from_mm), cx)).expect("block");
        Brep::new(made.body)
    }

    fn union(a: &Brep, b: &Brep) -> Brep {
        combine(a, b, BooleanOp::Union, "test union").expect("union")
    }

    fn subtract(a: &Brep, b: &Brep) -> Brep {
        combine(a, b, BooleanOp::Subtract, "test cut").expect("cut")
    }

    fn volume(brep: &Brep) -> f64 {
        nodecraft_layers::kernel_volume(brep).expect("volume")
    }

    #[track_caller]
    fn assert_volume(brep: &Brep, want: f64) {
        let got = volume(brep);
        assert!((got - want).abs() <= VOLUME_REL * want, "volume {got}, want {want}");
    }

    fn thread_brep(values: serde_json::Value, blank: Brep) -> (Brep, Vec<String>) {
        let (part, warnings) = try_thread(values, Some(Part::from_brep(blank))).expect("thread");
        let bodies = part.realized_bodies().expect("realized bodies");
        assert_eq!(bodies.len(), 1);
        assert_one_closed_solid(bodies[0].brep());
        (bodies[0].brep().clone(), warnings)
    }

    #[track_caller]
    fn refusal(values: serde_json::Value, blank: Brep) -> String {
        try_thread(values, Some(Part::from_brep(blank)))
            .map(|(_, warnings)| warnings)
            .expect_err("must be refused")
    }

    #[track_caller]
    fn assert_one_closed_solid(brep: &Brep) {
        use nodecraft_solidcore::scx_check::{Class, Scope, check};
        assert_eq!(brep.regions().filter(|region| region.is_solid()).count(), 1, "one lump");
        let found = with_cx(|cx| check(brep.inner(), cx, Scope::Import)).expect("check");
        assert_eq!(found.class, Class::Solid);
        SolidBody::new(brep.clone()).prove().expect("exportable");
        assert!(found.list.is_empty(), "{:?}", found.list);
    }

    /// The exact helical flanks.
    fn screw_faces(brep: &Brep) -> usize {
        brep.faces().filter(|face| matches!(face.surface(), Surface::Procedural(_))).count()
    }

    /// Certified box, no wider than the body by more than about 1e-5.
    #[track_caller]
    fn assert_box(brep: &Brep, low: [f64; 3], high: [f64; 3]) {
        let found = with_cx(|cx| scx_bodyq::tight_body_box(brep.inner(), cx)).expect("box");
        let (lo, hi) = (found.min(), found.max());
        for (got, want) in [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z].iter().zip(low.iter().chain(&high))
        {
            assert!((got - want).abs() < 1.0e-4, "box {lo:?} {hi:?}, want {low:?} {high:?}");
        }
    }

    /// Whether the point at `radius`, `degrees` about Z and height `z` is in material.
    fn is_solid_at(brep: &Brep, radius: f64, degrees: f64, z: f64) -> bool {
        use nodecraft_solidcore::scx_bodyq::PointClass;
        let (sin, cos) = degrees.to_radians().sin_cos();
        let at = Point3::new(radius * cos, radius * sin, z);
        let found = scx_bodyq::classify_point(
            brep.inner(),
            at,
            &mut Budget::unlimited(),
            &nodecraft_solidcore::scx_num::budget::Stop::new(),
        )
        .expect("classified");
        match found {
            PointClass::In(id) => brep.region(id).expect("region").is_solid(),
            other => panic!("on the boundary: {other:?}"),
        }
    }

    /// The reported graph: a cylinder of the thread's own major diameter into a Thread.
    #[test]
    fn a_graph_threads_a_major_diameter_cylinder_and_reports_one_it_cannot() {
        let run = |radius: f64| {
            let request: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
                "requestId": 1, "targets": ["thread"], "meshTargets": [], "binaryMesh": false,
                "nodes": [
                    {"id": "rod", "type": "primitive",
                     "values": {"primitiveType": "cylinder", "radius": radius, "height": 5.0}},
                    {"id": "thread", "type": "thread", "values": m10(20.0)}
                ],
                "connections": [
                    {"from": "rod", "to": "thread", "in": "shape", "out": "shape"}
                ]
            }))
            .expect("request");
            crate::evaluate_exact(request, crate::EngineCache::new(), None)
        };
        let made = run(5.0);
        assert!(made.response.node_errors.is_empty(), "{:?}", made.response.node_errors);
        let bodies = made.exact_parts["thread"].realized_breps().expect("bodies");
        assert_volume(&bodies[0], profile_volume(5.0));
        let warnings = &made.response.node_warnings["thread"];
        assert!(warnings.iter().any(|w| w.contains("20.000 mm")), "{warnings:?}");

        let refused = run(6.0);
        let error = &refused.response.node_errors["thread"];
        assert!(error.contains("Ø12.000") && error.contains("Ø10.000"), "{error}");
    }

    #[test]
    fn external_thread_is_the_same_from_every_blank_in_range() {
        let length = 7.0;
        for diameter in [MAJOR, 9.2, MINOR] {
            let (body, warnings) = thread_brep(m10(length), cylinder(0.0, diameter, length));
            assert!(warnings.is_empty(), "{warnings:?}");
            let got = volume(&body);
            assert!(got > disc(MINOR, length) && got < disc(MAJOR, length), "{diameter}: {got}");
            assert_volume(&body, profile_volume(length));
            assert_eq!(screw_faces(&body), 2, "one flank each side of the groove");
            assert_box(&body, [-5.0, -5.0, 0.0], [5.0, 5.0, length]);
        }
    }

    #[test]
    fn internal_thread_is_the_same_from_every_hole_up_to_the_major_diameter() {
        let height = 5.0;
        let want = 20.0 * 20.0 * height - profile_volume(height);
        for diameter in [MAJOR, 8.5, MINOR, 6.0] {
            let plate = block([-10.0, -10.0, 0.0], [20.0, 20.0, height]);
            let drilled = subtract(&plate, &cylinder(-1.0, diameter, height + 2.0));
            let (body, warnings) = thread_brep(m10_internal(height), drilled);
            assert_volume(&body, want);
            assert_eq!(screw_faces(&body), 2);
            assert_box(&body, [-10.0, -10.0, 0.0], [10.0, 10.0, height]);
            // A hole under the minor diameter is opened to it, and says so.
            let opened = warnings.iter().any(|w| w.contains("Ø6.000") && w.contains("Ø8.376"));
            assert_eq!(opened, diameter < MINOR, "{warnings:?}");
            assert_eq!(warnings.len(), usize::from(opened), "{warnings:?}");
        }
    }

    #[test]
    fn thread_follows_a_tilted_translated_rod() {
        let dir = Vec3::new(2.0, -1.0, 2.0) * (1.0 / 3.0);
        let base = Point3::new(30.0, -12.0, 7.0);
        let frame = Frame::new(base, dir, Vec3::Y).expect("frame");
        let (body, _) = thread_brep(m10(6.0), cylinder_on(&frame, MAJOR, 15.0));
        assert_volume(&body, profile_volume(6.0) + disc(MAJOR, 9.0));
        // The thread starts at the rod's base: cut there, plain rod from 6 on.
        let slab = |from: f64, height: f64| {
            let at = Frame::new(base + dir * from, dir, Vec3::Y).expect("frame");
            combine(&body, &cylinder_on(&at, 30.0, height), BooleanOp::Intersect, "slab")
                .expect("slab")
        };
        assert_volume(&slab(-1.0, 7.0), profile_volume(6.0));
        assert_volume(&slab(6.0, 10.0), disc(MAJOR, 9.0));
    }

    #[test]
    fn a_placed_rod_is_threaded_where_it_stands() {
        let mut part = Part::from_brep(cylinder(0.0, MAJOR, 6.0));
        part.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [100.0, 20.0, -5.0],
            rotation: [0.0; 3],
        });
        let (threaded, _) = try_thread(m10(6.0), Some(part)).expect("thread");
        let bodies = threaded.realized_bodies().expect("bodies");
        assert_volume(bodies[0].brep(), profile_volume(6.0));
        assert_box(bodies[0].brep(), [95.0, 15.0, -5.0], [105.0, 25.0, 1.0]);
    }

    #[test]
    fn a_thread_longer_than_the_shank_leaves_the_bolt_head_alone() {
        let head = cylinder(5.0, 16.0, 6.0);
        for shank in [MAJOR, MINOR] {
            let bolt = union(&head, &cylinder(0.0, shank, 5.0));
            let (body, warnings) = thread_brep(m10(50.0), bolt);
            assert_volume(&body, disc(16.0, 6.0) + profile_volume(5.0));
            assert_box(&body, [-8.0, -8.0, 0.0], [8.0, 8.0, 11.0]);
            assert!(
                warnings.iter().any(|w| w.contains("50.000") && w.contains("5.000 mm.")),
                "{warnings:?}"
            );
        }
    }

    #[test]
    fn a_short_thread_leaves_the_rest_of_the_blank_at_its_own_diameter() {
        let (rod, warnings) = thread_brep(m10(4.0), cylinder(0.0, MINOR, 10.0));
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_volume(&rod, profile_volume(4.0) + disc(MINOR, 6.0));

        let plate = block([-10.0, -10.0, 0.0], [20.0, 20.0, 10.0]);
        let drilled = subtract(&plate, &cylinder(-1.0, MAJOR, 12.0));
        let (nut, _) = thread_brep(m10_internal(4.0), drilled);
        assert_volume(&nut, 400.0 * 10.0 - profile_volume(4.0) - disc(MAJOR, 6.0));
    }

    #[test]
    fn the_wall_that_fits_the_thread_is_chosen() {
        // A stepped, hollow shaft: Ø20 and Ø14 journals before the Ø10 one, a Ø4 bore.
        let journals = union(&cylinder(0.0, 20.0, 5.0), &cylinder(5.0, 14.0, 5.0));
        let shaft = union(&journals, &cylinder(10.0, MAJOR, 5.0));
        let shaft = subtract(&shaft, &cylinder(-1.0, 4.0, 17.0));
        let (body, _) = thread_brep(m10(5.0), shaft);
        let plain = disc(20.0, 5.0) + disc(14.0, 5.0) - disc(4.0, 15.0);
        assert_volume(&body, plain + profile_volume(5.0));

        // Two holes: the Ø8.5 one takes the thread wherever it stands in the face
        // order, and only one of two that both fit does, with a warning.
        for (first, second) in [(4.0, 8.5), (8.5, 4.0), (8.5, 8.5)] {
            let plate = block([-10.0, -10.0, 0.0], [40.0, 20.0, 5.0]);
            let one = subtract(&plate, &cylinder(-1.0, first, 7.0));
            let two = subtract(&one, &cylinder_on(&upright(20.0, -1.0), second, 7.0));
            let (body, warnings) = thread_brep(m10_internal(5.0), two);
            let plain = if first == second { 8.5 } else { 4.0 };
            assert_volume(&body, 40.0 * 20.0 * 5.0 - disc(plain, 5.0) - profile_volume(5.0));
            assert_eq!(warnings.len(), usize::from(first == second), "{warnings:?}");
            assert!(warnings.iter().all(|w| w.contains("2 Ø8.500 mm holes")), "{warnings:?}");
        }
    }

    #[test]
    fn a_wall_split_along_or_round_the_rod_is_one_wall() {
        // Halves of a rod about its axis, and two lengths of it, each face on a frame
        // of its own (the second one's axis points down).
        let down = Frame::new(Point3::new(0.0, 0.0, 6.0), -Vec3::Z, Vec3::X).expect("frame");
        let lower = cylinder(0.0, MAJOR, 3.0);
        let upper = cylinder_on(&down, MAJOR, 3.0);
        let [a, b] = [&lower, &upper].map(|brep| RoundWall::all(brep, false)[0]);
        assert!(a.meets(&b) && b.meets(&a));
        let whole = a.joined(&b);
        assert!((whole.length() - 6.0).abs() < 1.0e-9 && (whole.wrap() - 1.0).abs() < 1.0e-6);

        let apart = cylinder(3.1, MAJOR, 3.0);
        assert!(!a.meets(&RoundWall::all(&apart, false)[0]));
    }

    #[test]
    fn a_blank_built_up_to_the_crest_keeps_its_bore() {
        let tube = subtract(&cylinder(0.0, 8.8, 5.0), &cylinder(-1.0, 4.0, 7.0));
        let (body, _) = thread_brep(m10(5.0), tube);
        assert_volume(&body, profile_volume(5.0) - disc(4.0, 5.0));
    }

    #[test]
    fn a_flat_survives_on_a_full_size_rod_and_is_never_filled_on_a_smaller_one() {
        let flat = block([3.0, -10.0, -1.0], [10.0, 20.0, 7.0]);
        let (body, _) = thread_brep(m10(5.0), subtract(&cylinder(0.0, MAJOR, 5.0), &flat));
        assert_box(&body, [-5.0, -5.0, 0.0], [3.0, 5.0, 5.0]);
        assert!(volume(&body) < profile_volume(5.0) && screw_faces(&body) >= 2);

        let small = refusal(m10(5.0), subtract(&cylinder(0.0, 9.0, 5.0), &flat));
        assert!(small.contains("Ø9.000") && small.contains("Ø10.000"), "{small}");
        assert!(small.contains("flat"), "{small}");
    }

    #[test]
    fn a_blank_the_thread_cannot_be_cut_in_is_refused_with_both_diameters() {
        let small = refusal(m10(20.0), cylinder(0.0, 8.2, 20.0));
        assert!(small.contains("Ø8.200 mm rod is smaller"), "{small}");
        assert!(small.contains("Ø8.376 mm minor"), "{small}");

        let large = refusal(m10(20.0), cylinder(0.0, 12.0, 20.0));
        assert!(large.contains("Ø12.000 mm rod is larger"), "{large}");
        assert!(large.contains("Ø10.000 mm major"), "{large}");

        let plate = block([-10.0, -10.0, 0.0], [20.0, 20.0, 9.0]);
        let hole = refusal(m10_internal(9.0), subtract(&plate, &cylinder(-1.0, 11.0, 11.0)));
        assert!(hole.contains("Ø11.000 mm hole is larger"), "{hole}");
        assert!(hole.contains("Ø10.000 mm major"), "{hole}");

        // A rod has no hole, a plate no rod, and a corner round is not one.
        let no_hole = refusal(m10_internal(9.0), cylinder(0.0, MAJOR, 20.0));
        assert!(no_hole.contains("no round hole"), "{no_hole}");
        let half =
            subtract(&cylinder(0.0, MAJOR, 9.0), &block([0.0, -9.0, -1.0], [9.0, 18.0, 11.0]));
        for blank in [plate, half] {
            let no_rod = refusal(m10(9.0), blank);
            assert!(no_rod.contains("no round rod"), "{no_rod}");
        }
    }

    #[test]
    fn hand_and_starts_shape_the_thread() {
        // A tooth is centred on the start plane at angle zero, so mid-depth, a quarter
        // turn on, the tooth stands a quarter lead higher on a right-hand thread and as
        // much lower on a left-hand one; half a pitch off a tooth is a groove.
        let radius = 0.25 * (MAJOR + MINOR);
        for (starts, left_hand) in [(1_u32, false), (1, true), (3, false), (3, true)] {
            let extra = serde_json::json!({"starts": starts, "leftHand": left_hand});
            let (body, _) = thread_brep(m10_with(9.0, extra), cylinder(0.0, MAJOR, 9.0));
            assert_volume(&body, profile_volume(9.0));
            assert_eq!(screw_faces(&body), 2 * starts as usize);
            let lead = PITCH * f64::from(starts) * if left_hand { -1.0 } else { 1.0 };
            for degrees in [0.0, 90.0, 180.0, 270.0] {
                let tooth = 3.0 * PITCH + lead * degrees / 360.0;
                assert!(is_solid_at(&body, radius, degrees, tooth), "{starts} {left_hand}");
                assert!(!is_solid_at(&body, radius, degrees, tooth + 0.5 * PITCH));
            }
        }
    }

    #[test]
    fn standalone_threads_have_the_profile_volume_and_mate() {
        let solid = |values| {
            let part = eval_thread(values, None);
            let bodies = part.realized_bodies().expect("bodies");
            assert_eq!(bodies.len(), 1);
            assert_one_closed_solid(bodies[0].brep());
            assert!(part.bodies[0].name.as_deref().is_some_and(|n| n.starts_with("M10.0x1.50")));
            bodies[0].brep().clone()
        };
        let screw = solid(m10(5.0));
        assert_volume(&screw, profile_volume(5.0));
        let nut = solid(m10_internal(5.0));
        assert_volume(&nut, disc(16.0, 5.0) - profile_volume(5.0));
        // Both teeth are on the one basic profile, so the nut's is the screw's groove.
        let radius = 0.25 * (MAJOR + MINOR);
        for z in [1.5, 2.25, 3.0, 3.75] {
            assert_ne!(is_solid_at(&screw, radius, 0.0, z), is_solid_at(&nut, radius, 0.0, z));
        }
    }

    #[test]
    fn the_wired_body_keeps_its_identity_and_the_others_pass_through_with_a_warning() {
        let red = [0.8, 0.1, 0.1];
        let rod = cylinder(0.0, MAJOR, 6.0).with_uniform_color(red);
        let other = cylinder_on(&upright(40.0, 0.0), MAJOR, 6.0);
        let mut part = Part::from_bodies([SolidBody::new(rod), SolidBody::new(other)]);
        let source = &mut part.bodies[0];
        source.name = Some("Drive shaft".to_owned());
        source.color = Some([0.8, 0.1, 0.1]);
        source.material = Some([0.3, 1.0]);
        source.provenance = vec!["rod-1".to_owned()];
        part.bodies[1].name = Some("Spare".to_owned());

        let (out, warnings) = try_thread(m10(6.0), Some(part.clone())).expect("thread");
        assert!(warnings.iter().any(|w| w.contains("first of the 2")), "{warnings:?}");
        assert_eq!(out.bodies.len(), 2);
        let threaded = &out.bodies[0];
        assert_eq!(threaded.name.as_deref(), Some("Drive shaft"));
        assert_eq!(threaded.color, part.bodies[0].color);
        assert_eq!(threaded.material, part.bodies[0].material);
        assert_eq!(threaded.provenance, part.bodies[0].provenance);
        let painted = threaded.body.brep();
        assert!(painted.faces().all(|face| painted.face_colors().get(&face.id()) == Some(&red)));
        assert_volume(painted, profile_volume(6.0));
        assert_eq!(out.bodies[1].name.as_deref(), Some("Spare"));
        assert_volume(out.bodies[1].body.brep(), disc(MAJOR, 6.0));

        // Cosmetic: the same body, its callout beside its own name.
        let cosmetic = m10_with(6.0, serde_json::json!({"mode": "cosmetic"}));
        let (out, warnings) = try_thread(cosmetic, Some(part)).expect("cosmetic");
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let name = out.bodies[0].name.as_deref().expect("name");
        assert_eq!(name, "Drive shaft, M10.0x1.50 External (Cosmetic)");
        assert_volume(out.bodies[0].body.brep(), disc(MAJOR, 6.0));
    }
}
