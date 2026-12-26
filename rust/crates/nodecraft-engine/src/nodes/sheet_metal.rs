//! Sheet Metal: base plate extrusion, bent edge flanges with K-factor bend
//! allowance, and unfolded 2D flat pattern generation with DXF export.
//!
//! Bend allowance follows the standard neutral-axis arc length formula:
//! `BA = (π / 180) * |bendAngle| * (bendRadius + kFactor * thickness)`.
//!
//! A flange is one extruded cross-section (the bend's sector and the straight plate beyond
//! it) joined to the plate's own side. A flat pattern is one skin of the wired solid laid out
//! through its bends at the neutral depth; [`flat_pattern`] is the only place it is worked
//! out, so the report, the published sketch and the blank cannot disagree.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use nodecraft_solidcore::scx_curve::{Curve, Curve2};
use nodecraft_solidcore::scx_make;
use nodecraft_solidcore::scx_num::frame::{Frame, Sense};
use nodecraft_solidcore::scx_num::motion2::Rigid2;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector2d::{Point2, Vec2 as Dir2};
use nodecraft_solidcore::scx_num::vector3d::Vec3;
use nodecraft_solidcore::scx_nurbs::Approach;
use nodecraft_solidcore::scx_planar::{Region, Segment};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_boolean::BooleanOp;
use scx_brep::{Edge, EdgeId, EdgeShape, Face, FaceId, FaceSide, Use, UseGeom};
use scx_dxf::{FileModel, Units, Version, WriteOptions, WrittenDxf, write_dxf};
use scx_planar::{Loop2, PlanarPath, Seg2};
use scx_sheetmetal::{BendRule, BodyFlat, FlatEdge, PIECE_GAP, flatten, flatten_faces};
use scx_surface::Surface;

use super::{BuiltinNode, NodeView, PartEval};
use crate::data_eval::DataValue;
use crate::node_task::{ExactNodeTask, TaskResult};
use crate::sketch::{Sketch, Vec2};
use crate::{
    BodyInstance, Part, RequestIndex, SketchInstance, SketchOutput, contract_number, contract_text,
};

/// Summary report of a sheet-metal evaluation, including bend allowance and
/// unfolded flat-pattern dimensions / 2D loops for data-port consumers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SheetMetalReport {
    pub mode: String,
    pub bend_allowance: f64,
    pub flat_width: Option<f64>,
    pub flat_height: Option<f64>,
    pub flat_loops: Vec<Vec<[f64; 2]>>,
}

impl SheetMetalReport {
    /// Convert computed sheet-metal metrics into typed data-port outputs
    /// (`"bendAllowance"` and `"flat"`).
    #[must_use]
    pub(crate) fn data_outputs(&self) -> HashMap<String, DataValue> {
        let mut out = HashMap::new();
        out.insert("bendAllowance".to_owned(), DataValue::Number(self.bend_allowance));
        if let (Some(w), Some(h)) = (self.flat_width, self.flat_height) {
            out.insert(
                "flat".to_owned(),
                DataValue::List(vec![DataValue::Number(w), DataValue::Number(h)]),
            );
        }
        out
    }
}

/// Compute sheet-metal bend allowance (mm):
/// `BA = (π / 180) * |bendAngle| * (bendRadius + kFactor * thickness)`.
///
/// Validates the K-factor through [`scx_sheetmetal::BendRule`] when in `[0, 1]`.
#[must_use]
pub(crate) fn compute_bend_allowance(
    bend_angle_deg: f64,
    bend_radius: f64,
    k_factor: f64,
    thickness: f64,
) -> f64 {
    let k = BendRule::new(k_factor).map_or(k_factor, BendRule::k);
    (PI / 180.0) * bend_angle_deg.abs() * (bend_radius + k * thickness)
}

/// Export closed 2D flat-pattern loops using [`scx_dxf::write_dxf`] (R2000,
/// layer `FLAT_PATTERN`, millimetre units `$INSUNITS = 4`).
pub(crate) fn flat_pattern_to_dxf_scx(loops: &[Vec<[f64; 2]>]) -> Result<WrittenDxf, String> {
    let mut built_loops: Vec<Loop2> = Vec::with_capacity(loops.len());
    for poly in loops {
        if poly.len() < 2 {
            continue;
        }
        let mut segs = Vec::with_capacity(poly.len());
        for idx in 0..poly.len() {
            let a = poly[idx];
            let b = poly[(idx + 1) % poly.len()];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy <= 1.0e-18 {
                continue;
            }
            segs.push(Seg2::Line { a: Point2::new(a[0], a[1]), b: Point2::new(b[0], b[1]) });
        }
        if !segs.is_empty() {
            built_loops.push(Loop2 { segs });
        }
    }
    let paths: Vec<PlanarPath<'_>> = built_loops.iter().map(PlanarPath::Closed).collect();
    let options = WriteOptions {
        version: Version::R2000,
        layer: "FLAT_PATTERN",
        file: FileModel::Complete,
        units: Units::from_code(4),
        ..WriteOptions::default()
    };
    write_dxf(&paths, &options).map_err(|error| format!("Sheet Metal DXF export failed: {error}"))
}

/// Export closed 2D flat-pattern loops to an ASCII DXF string (`LWPOLYLINE`
/// entities on layer `FLAT_PATTERN`).
#[must_use]
pub(crate) fn flat_pattern_to_dxf(loops: &[Vec<[f64; 2]>]) -> String {
    let mut dxf = String::new();
    dxf.push_str("0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n");
    dxf.push_str("0\nSECTION\n2\nENTITIES\n");
    for poly in loops {
        if poly.len() < 2 {
            continue;
        }
        dxf.push_str("0\nLWPOLYLINE\n8\nFLAT_PATTERN\n");
        dxf.push_str(&format!("90\n{}\n70\n1\n", poly.len()));
        for pt in poly {
            dxf.push_str(&format!("10\n{:.6}\n20\n{:.6}\n", pt[0], pt[1]));
        }
    }
    dxf.push_str("0\nENDSEC\n0\nEOF\n");
    dxf
}

/// Largest distance (mm) of a flat outline's polyline from the curve it follows.
const FLAT_DEVELOP_TARGET: f64 = 1.0e-3;

/// Angle (radians) within which two faces are parallel, or run smoothly into each other.
const SMOOTH_ANGLE: f64 = 1.0e-4;

/// The four plate sides `edgeIndex` selects: outward direction and name.
const SIDES: [(Vec3, &str); 4] = [
    (Vec3::new(1.0, 0.0, 0.0), "+X"),
    (Vec3::new(-1.0, 0.0, 0.0), "-X"),
    (Vec3::new(0.0, 1.0, 0.0), "+Y"),
    (Vec3::new(0.0, -1.0, 0.0), "-Y"),
];

/// The node's fields, read and checked once for every mode and for the report.
#[derive(Clone, Debug)]
struct Settings {
    mode: String,
    thickness: f64,
    bend_radius: f64,
    k_factor: f64,
    flange_length: f64,
    bend_angle: f64,
    side: usize,
}

impl Settings {
    fn read(values: &serde_json::Value) -> Result<Self, String> {
        let settings = Self {
            mode: contract_text("sheetmetal", values, "mode").into_owned(),
            thickness: contract_number("sheetmetal", values, "thickness"),
            bend_radius: contract_number("sheetmetal", values, "bendRadius"),
            k_factor: contract_number("sheetmetal", values, "kFactor"),
            flange_length: contract_number("sheetmetal", values, "flangeLength"),
            bend_angle: contract_number("sheetmetal", values, "bendAngle"),
            side: edge_slot(contract_number("sheetmetal", values, "edgeIndex")),
        };
        if !settings.thickness.is_finite() || settings.thickness <= 1.0e-4 {
            return Err("Sheet Metal: thickness must be positive and finite.".into());
        }
        if !settings.bend_radius.is_finite() || settings.bend_radius < 0.0 {
            return Err("Sheet Metal: bendRadius must be non-negative and finite.".into());
        }
        if !(0.0..=1.0).contains(&settings.k_factor) {
            return Err("Sheet Metal: kFactor must be between 0 and 1.".into());
        }
        if !settings.flange_length.is_finite() || settings.flange_length <= 1.0e-4 {
            return Err("Sheet Metal: flangeLength must be positive and finite.".into());
        }
        if !settings.bend_angle.is_finite() {
            return Err("Sheet Metal: bendAngle must be finite.".into());
        }
        Ok(settings)
    }

    fn bend_allowance(&self) -> f64 {
        compute_bend_allowance(self.bend_angle, self.bend_radius, self.k_factor, self.thickness)
    }

    /// Whether the fields describe a bend sheet can take, before any plate is looked at.
    fn check_bend(&self) -> Result<(), String> {
        if self.bend_angle == 0.0 || self.bend_angle.abs() > 180.0 {
            return Err(format!(
                "Sheet Metal: bendAngle must be between -180° (down) and 180° (up) and not 0° to bend a flange, got {}°.",
                self.bend_angle
            ));
        }
        if self.bend_angle.abs() >= 180.0 && self.bend_radius <= zone() {
            return Err(
                "Sheet Metal: a flange folded back by 180° needs a bendRadius above 0, or it lies in the plate."
                    .into(),
            );
        }
        Ok(())
    }
}

/// Analyze sheet-metal parameters and optional base geometry / profile to
/// produce a [`SheetMetalReport`] (used for data outputs and flat-pattern DXF).
pub(crate) fn analyze_sheet_metal(
    values: &serde_json::Value,
    shape: Option<&Part>,
    profile: Option<&SketchOutput>,
) -> Result<SheetMetalReport, String> {
    let settings = Settings::read(values)?;
    if settings.mode != "flat" {
        return Ok(SheetMetalReport {
            bend_allowance: settings.bend_allowance(),
            mode: settings.mode,
            flat_width: None,
            flat_height: None,
            flat_loops: Vec::new(),
        });
    }
    let solids = flat_input(shape, profile, settings.thickness, &mut |task| {
        crate::node_task::execute_exact_warned(task, "sheetmetal", 0)
    })?;
    flat_pattern(&settings, &solids)?.report(&settings)
}

/// Registered for the `sheetmetal` contract id.
pub(crate) struct SheetMetalNode;

impl BuiltinNode for SheetMetalNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["sheetmetal"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let settings = Settings::read(node.values)?;
        match settings.mode.as_str() {
            "base" => evaluate_base(&settings, ctx),
            "flange" => evaluate_flange(node, &settings, ctx),
            "flat" => evaluate_flat(node, &settings, ctx),
            other => Err(format!(
                "Sheet Metal: unsupported mode {other:?}; expected \"base\", \"flange\", or \"flat\"."
            )),
        }
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        _part: &Part,
        ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        let shape = ctx.input_part(&["shape"])?;
        let profile = ctx.input_sketch("profile")?;
        let report = analyze_sheet_metal(node.values, shape.as_deref(), profile.as_deref())?;
        Ok(report.data_outputs().into_iter().collect())
    }

    fn export_terminal(&self) -> bool {
        true
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        6
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape")
            .map(<[String]>::to_vec)
            .or_else(|| Some(vec![node.id.to_owned()]))
    }
}

fn edge_slot(raw: f64) -> usize {
    if !raw.is_finite() || raw <= 0.0 { 0 } else { (raw.round() as usize) % 4 }
}

fn evaluate_base(settings: &Settings, ctx: &mut dyn PartEval) -> Result<Part, String> {
    let Some(profile) = ctx.input_sketch("profile")? else {
        return Err("Sheet Metal (base): requires a connected profile sketch.".into());
    };
    let plates =
        extrude_plates(&profile, settings.thickness, &mut |task| ctx.execute_warned(task))?;
    let mut part = Part::from_bodies(plates);
    for inst in &mut part.bodies {
        inst.name = Some("Sheet Metal Base".to_owned());
    }
    Ok(part)
}

/// One plate of `thickness` per closed profile of `profile`.
fn extrude_plates(
    profile: &SketchOutput,
    thickness: f64,
    run: &mut dyn FnMut(ExactNodeTask) -> Result<TaskResult, String>,
) -> Result<Vec<SolidBody>, String> {
    let outputs = if profile.profiles.len() <= 1 {
        vec![profile.clone()]
    } else {
        profile
            .profiles
            .iter()
            .map(|sub_profile| {
                let mut single = profile.clone();
                single.profiles = vec![sub_profile.clone()];
                single
            })
            .collect()
    };
    outputs
        .into_iter()
        .map(|output| {
            run(ExactNodeTask::ExtrudeSketch { output: Arc::new(output), span: [0.0, thickness] })?
                .output
                .into_shape()
                .ok_or_else(|| "Sheet Metal: sketch extrude returned no shape".to_owned())
        })
        .collect()
}

fn evaluate_flange(
    node: NodeView<'_>,
    settings: &Settings,
    ctx: &mut dyn PartEval,
) -> Result<Part, String> {
    let Some(source) = ctx.input_part(&["shape"])? else {
        return Err("Sheet Metal (flange): requires a connected shape input.".into());
    };
    let solids = source.realized_bodies()?;
    if solids.is_empty() {
        return Err("Sheet Metal (flange): shape input has no solid geometry.".into());
    }
    let flanged = flange_bodies(&solids, settings)?;
    ctx.warn(
        unbent_warning(&left_unbent(&flanged), &source.bodies, solids.len()).into_iter().collect(),
    );
    let bodies = flanged
        .into_iter()
        .zip(&source.bodies)
        .map(|(flanged, inst)| match flanged {
            Err(_) => inst.clone(),
            Ok(body) => {
                // Face ids survive the union, so a face of the plate keeps its maker and every
                // face the flange brought is this node's.
                let made: HashMap<FaceId, &Option<String>> = inst
                    .body
                    .brep()
                    .faces()
                    .map(|face| face.id())
                    .zip(&inst.face_origins)
                    .collect();
                let face_origins = body
                    .brep()
                    .faces()
                    .map(|face| match made.get(&face.id()) {
                        Some(origin) => (*origin).clone(),
                        None => Some(node.id.to_owned()),
                    })
                    .collect();
                derived_body(body, inst, inst.name.clone(), face_origins)
            }
        })
        .collect();
    Ok(Part {
        bodies,
        sketches: source.sketches.clone(),
        datums: source.datums.clone(),
        physics: None,
        optics: None,
    })
}

/// New geometry made from `inst`, keeping its colour, material and provenance. Its placement is
/// baked in, and `source` stays empty so the engine mints a key for the new shape.
fn derived_body(
    body: SolidBody,
    inst: &BodyInstance,
    name: Option<String>,
    face_origins: Vec<Option<String>>,
) -> BodyInstance {
    BodyInstance {
        body,
        placement: nodecraft_exact::Placement::identity(),
        realized: Default::default(),
        source: None,
        source_body: 0,
        name,
        color: inst.color,
        material: inst.material,
        provenance: inst.provenance.clone(),
        face_origins,
    }
}

fn evaluate_flat(
    node: NodeView<'_>,
    settings: &Settings,
    ctx: &mut dyn PartEval,
) -> Result<Part, String> {
    let shape = ctx.input_part(&["shape"])?;
    let profile = ctx.input_sketch("profile")?;
    let solids =
        flat_input(shape.as_deref(), profile.as_deref(), settings.thickness, &mut |task| {
            ctx.execute_warned(task)
        })?;
    let pattern = flat_pattern(settings, &solids)?;
    let sketch = Arc::new(SketchOutput::new(pattern.sketch()?));
    ctx.publish_sketch(node, sketch.clone());

    let blanks = pattern
        .blanks
        .iter()
        .map(|blank| blank.solid(settings.thickness))
        .collect::<Result<Vec<_>, _>>()?;
    let name = || Some("Sheet Metal Flat Pattern".to_owned());
    // One blank per wired body, in order; a profile's plates have no body to take after.
    let wired = shape.as_deref().map_or(&[][..], |part| &part.bodies);
    ctx.warn(unbent_warning(&pattern.unbent, wired, blanks.len()).into_iter().collect());
    let mut part = if wired.len() == blanks.len() {
        let bodies = blanks
            .into_iter()
            .zip(wired)
            .map(|(blank, inst)| derived_body(blank, inst, name(), Vec::new()))
            .collect();
        Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None }
    } else {
        let mut part = Part::from_bodies(blanks);
        for inst in &mut part.bodies {
            inst.name = name();
        }
        part
    };
    part.sketches
        .push(SketchInstance { placement: nodecraft_exact::Placement::identity(), output: sketch });
    Ok(part)
}

/// The solids a flat pattern is taken from: the wired shape, or plates of the wired profile.
fn flat_input(
    shape: Option<&Part>,
    profile: Option<&SketchOutput>,
    thickness: f64,
    run: &mut dyn FnMut(ExactNodeTask) -> Result<TaskResult, String>,
) -> Result<Vec<SolidBody>, String> {
    if let Some(part) = shape {
        let solids = part.realized_bodies()?;
        if !solids.is_empty() {
            return Ok(solids);
        }
    }
    match profile {
        Some(profile) => extrude_plates(profile, thickness, run),
        None => {
            Err("Sheet Metal (flat): requires either a connected shape or profile sketch input."
                .into())
        }
    }
}

// ---------------------------------------------------------------------------
// Reading faces
// ---------------------------------------------------------------------------

/// The distance (mm) within which the kernel takes two places as one.
fn zone() -> f64 {
    nodecraft_solidcore::default_document().resolution().zone().mm()
}

/// A length for a message, without the last digits of rounding.
fn mm(value: f64) -> String {
    format!("{} mm", (value * 1.0e3).round() / 1.0e3)
}

fn same_direction(a: Vec3, b: Vec3) -> bool {
    a.dot(b) > 0.0 && a.cross(b).length() <= SMOOTH_ANGLE
}

/// 1 where the natural normal of `face` points out of the solid, -1 where it points into it;
/// `None` for a face that is not between a solid and the outside.
fn outward_sense(face: Face<'_>) -> Option<f64> {
    let solid = |side| face.shell(side).region().is_solid();
    match (solid(FaceSide::Front), solid(FaceSide::Back)) {
        (false, true) => Some(1.0),
        (true, false) => Some(-1.0),
        _ => None,
    }
}

/// The outward normal of a flat face; `None` for any other.
fn plane_outward(face: Face<'_>) -> Option<Vec3> {
    match face.surface() {
        Surface::Plane(plane) => Some(plane.frame().z().as_vec() * outward_sense(face)?),
        _ => None,
    }
}

/// The outward normal of a face where it runs along the middle of one of its edges.
fn outward_along(edge_use: Use<'_>) -> Option<Vec3> {
    let UseGeom::Pcurve { curve, interval } = edge_use.geom() else {
        return None;
    };
    let uv = curve.point(0.5 * (interval.min() + interval.max()));
    let normal = edge_use.face().surface().normal(uv, [Approach::Above; 2])?;
    Some(normal.as_vec() * outward_sense(edge_use.face())?)
}

/// The two faces an edge joins, by their uses of it; `None` for a seam, a rim or a collapsed
/// edge.
fn joined_faces(edge: Edge<'_>) -> Option<[Use<'_>; 2]> {
    let mut uses = edge.uses();
    let (a, b) = (uses.next()?, uses.next()?);
    let two = uses.next().is_none() && a.face().id() != b.face().id();
    (two && matches!(edge.shape(), EdgeShape::Curve { .. })).then_some([a, b])
}

fn face_area(face: Face<'_>) -> Result<f64, String> {
    use nodecraft_solidcore::scx_mass::{RelAccuracy, face_area};
    let accuracy = RelAccuracy::new(1.0e-6).map_err(|error| error.to_string())?;
    let mut scratch = scx_brep::op::Scratch::new();
    let mut budget = nodecraft_solidcore::scx_num::budget::Budget::unlimited();
    let stop = nodecraft_solidcore::session::cancel::current_stop();
    face_area(face, accuracy, &mut scratch, &mut budget, &stop)
        .map(|area| area.value)
        .map_err(|error| format!("a face could not be measured: {error}"))
}

/// `spans` sorted, those that touch or overlap within `gap` made one.
fn merged_spans(mut spans: Vec<[f64; 2]>, gap: f64) -> Vec<[f64; 2]> {
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let mut merged: Vec<[f64; 2]> = Vec::with_capacity(spans.len());
    for [from, to] in spans {
        match merged.last_mut() {
            Some(last) if from <= last[1] + gap => last[1] = last[1].max(to),
            _ => merged.push([from, to]),
        }
    }
    merged
}

// ---------------------------------------------------------------------------
// Flange
// ---------------------------------------------------------------------------

/// The flat plate of a part that lies parallel to the XY plane: its upper and lower faces.
struct Plate {
    tops: Vec<FaceId>,
    bottoms: Vec<FaceId>,
    floor: f64,
    thickness: f64,
}

/// Where a flange grows from: the plane `out · p = at` of the plate's side, and the straight
/// stretches of it, measured along `out × Z`.
struct PlateSide {
    out: Vec3,
    at: f64,
    floor: f64,
    thickness: f64,
    stretches: Vec<[f64; 2]>,
}

/// A line of a plate face's rim: how far out its two ends lie, where they lie along the side,
/// and whether the face beyond it is a square-cut side or the inside of a bend.
struct RimLine {
    out: [f64; 2],
    along: [f64; 2],
    square: bool,
    bent: bool,
}

impl Plate {
    /// The largest flat plate `thickness` thick lying parallel to the XY plane, or why there is
    /// none.
    fn lying(brep: &scx_brep::Brep, thickness: f64) -> Result<Self, String> {
        let mut levels = [Vec::new(), Vec::new()];
        for face in brep.faces() {
            let Surface::Plane(plane) = face.surface() else {
                continue;
            };
            let origin = plane.frame().origin();
            let Some(normal) = plane_outward(face) else {
                continue;
            };
            for (level, up) in levels.iter_mut().zip([Vec3::Z, -Vec3::Z]) {
                if same_direction(normal, up) {
                    level.push((origin.z, face_area(face)?, face.id()));
                }
            }
        }
        let [ups, downs] = levels;
        let at = |level: &[(f64, f64, FaceId)], z: f64| -> Vec<(f64, FaceId)> {
            let same = level.iter().filter(|(height, ..)| (height - z).abs() <= zone());
            same.map(|&(_, area, id)| (area, id)).collect()
        };
        let mut best: Option<(f64, Self)> = None;
        for &(top, ..) in &ups {
            let Some(&(floor, ..)) =
                downs.iter().find(|(z, ..)| (top - z - thickness).abs() <= zone())
            else {
                continue;
            };
            let tops = at(&ups, top);
            let area = tops.iter().map(|(area, _)| area).sum::<f64>();
            if best.as_ref().is_none_or(|(most, _)| area > *most) {
                best = Some((
                    area,
                    Self {
                        tops: tops.into_iter().map(|(_, id)| id).collect(),
                        bottoms: at(&downs, floor).into_iter().map(|(_, id)| id).collect(),
                        floor,
                        thickness: top - floor,
                    },
                ));
            }
        }
        if let Some((_, plate)) = best {
            return Ok(plate);
        }
        let widest = ups.iter().max_by(|a, b| a.1.total_cmp(&b.1));
        let measured = widest.and_then(|&(top, ..)| {
            downs.iter().map(|(z, ..)| top - z).filter(|gap| *gap > 0.0).min_by(f64::total_cmp)
        });
        Err(format!(
            "it has no flat plate {} thick lying parallel to the XY plane{}",
            mm(thickness),
            measured.map_or_else(String::new, |gap| format!("; it measures {} there", mm(gap))),
        ))
    }

    /// The rim of the plate's faces `of`, seen toward `out`: how far out it reaches, and its
    /// straight edges.
    fn rim(&self, brep: &scx_brep::Brep, of: &[FaceId], out: Vec3) -> (f64, Vec<RimLine>) {
        // A curved edge is only asked how far out it reaches; a side it bulges past is refused.
        const SAMPLES: u32 = 64;
        let along = out.cross(Vec3::Z);
        let mut reach = f64::NEG_INFINITY;
        let mut lines = Vec::new();
        for edge in of.iter().filter_map(|&id| brep.face(id)).flat_map(|f| f.uses()) {
            let edge = edge.edge();
            let EdgeShape::Curve { curve, interval } = edge.shape() else {
                continue;
            };
            let across = edge.uses().find(|u| !of.contains(&u.face().id()));
            let (lo, hi) = (interval.min(), interval.max());
            let point =
                |i: u32| curve.point(lo + (hi - lo) * f64::from(i) / f64::from(SAMPLES)).to_vec();
            for i in 0..=SAMPLES {
                reach = reach.max(point(i).dot(out));
            }
            if let (Curve::Line(_), Some(across)) = (curve, across) {
                let (a, b) = (point(0), point(SAMPLES));
                let ends = [a.dot(along), b.dot(along)];
                let normal = outward_along(across);
                lines.push(RimLine {
                    out: [a.dot(out), b.dot(out)],
                    along: [ends[0].min(ends[1]), ends[0].max(ends[1])],
                    square: normal.is_some_and(|n| same_direction(n, out)),
                    // The inside of a bend curves inward, or with no radius leans back at once.
                    bent: curved_outward(across.face()) == Some(false)
                        || normal.is_some_and(|n| n.dot(out) < -SMOOTH_ANGLE),
                });
            }
        }
        (reach, lines)
    }

    /// The straight, square-cut side of the plate facing `side`.
    fn side(&self, brep: &scx_brep::Brep, side: usize) -> Result<PlateSide, String> {
        let (out, name) = SIDES[side];
        let (at, tops) = self.rim(brep, &self.tops, out);
        let (_, bottoms) = self.rim(brep, &self.bottoms, out);
        let at_side = |lines: Vec<RimLine>| -> Vec<RimLine> {
            lines.into_iter().filter(|l| l.out.iter().all(|x| (x - at).abs() <= zone())).collect()
        };
        let (tops, bottoms) = (at_side(tops), at_side(bottoms));
        if tops.is_empty() {
            return Err(format!(
                "Sheet Metal: the plate's {name} side is not a straight edge facing {name}, so there is no bend line."
            ));
        }
        let square = |lines: &[RimLine]| {
            merged_spans(lines.iter().filter(|l| l.square).map(|l| l.along).collect(), zone())
        };
        let (stretches, below) = (square(&tops), square(&bottoms));
        if stretches.is_empty() && tops.iter().chain(&bottoms).any(|line| line.bent) {
            return Err(format!(
                "Sheet Metal: the plate's {name} side already has a bend; choose another edgeIndex."
            ));
        }
        let matching = stretches.len() == below.len()
            && stretches
                .iter()
                .zip(&below)
                .all(|(a, b)| (a[0] - b[0]).abs() <= zone() && (a[1] - b[1]).abs() <= zone());
        if stretches.is_empty() || !matching {
            return Err(format!(
                "Sheet Metal: the plate's {name} side is not cut square through its thickness; add the flange before chamfers, fillets and side cuts."
            ));
        }
        Ok(PlateSide { out, at, floor: self.floor, thickness: self.thickness, stretches })
    }
}

/// Each solid with the described flange bent onto its plate, or why it was left as it was: of
/// several plates, those that reach furthest toward the chosen side are bent.
fn flange_bodies(
    solids: &[SolidBody],
    settings: &Settings,
) -> Result<Vec<Result<SolidBody, String>>, String> {
    settings.check_bend()?;
    let (out, name) = SIDES[settings.side];
    let plates: Vec<Result<(Plate, f64), String>> = solids
        .iter()
        .map(|solid| {
            let plate = Plate::lying(solid.brep(), settings.thickness)?;
            let (reach, _) = plate.rim(solid.brep(), &plate.tops, out);
            Ok((plate, reach))
        })
        .collect();
    let furthest =
        plates.iter().flatten().map(|(_, reach)| *reach).fold(f64::NEG_INFINITY, f64::max);
    if furthest == f64::NEG_INFINITY {
        let reason = plates.into_iter().find_map(Result::err);
        return Err(format!(
            "Sheet Metal: the wired part cannot take a flange: {}.",
            reason.unwrap_or_else(|| "it has no solid geometry".to_owned())
        ));
    }
    solids
        .iter()
        .zip(plates)
        .map(|(solid, plate)| match plate {
            Ok((plate, reach)) if reach >= furthest - zone() => {
                let side = plate.side(solid.brep(), settings.side)?;
                let mut bent = solid.clone();
                for &stretch in &side.stretches {
                    let flange = SolidBody::new(flange_solid(&side, stretch, settings)?);
                    bent = join_flange(&bent, &flange)?;
                }
                // The faces the flange brought take the plate's paint.
                let mut colours = bent.brep().face_colors().clone();
                if let Some(&colour) = plate.tops.first().and_then(|face| colours.get(face)) {
                    for face in bent.brep().faces() {
                        colours.entry(face.id()).or_insert(colour);
                    }
                    bent = SolidBody::new(bent.brep().with_face_colors(colours));
                }
                Ok(Ok(bent))
            }
            Ok((_, reach)) => Ok(Err(format!(
                "its {name} side lies {} further in than the one bent",
                mm(furthest - reach)
            ))),
            Err(reason) => Ok(Err(reason)),
        })
        .collect()
}

/// The bodies [`flange_bodies`] left as they were, by their place among the wired bodies, and
/// why.
fn left_unbent(flanged: &[Result<SolidBody, String>]) -> Vec<(usize, String)> {
    let reasons = flanged.iter().enumerate();
    reasons.filter_map(|(index, body)| Some((index, body.as_ref().err()?.clone()))).collect()
}

/// One warning naming every body of `bodies` that was left unbent, of `count` in all.
fn unbent_warning(
    unbent: &[(usize, String)],
    bodies: &[BodyInstance],
    count: usize,
) -> Option<String> {
    let named = unbent.iter().map(|(index, reason)| {
        // Numbered as well as named: plates of one profile share a name.
        let name = bodies.get(*index).and_then(|inst| inst.name.as_deref()).map(str::trim);
        let name = name.filter(|name| !name.is_empty());
        let name = name.map_or_else(String::new, |name| format!(" {name:?}"));
        format!("Body {}{name} ({reason})", index + 1)
    });
    let named = named.collect::<Vec<_>>().join(", ");
    let unbent = unbent.len();
    (unbent > 0)
        .then(|| format!("Sheet Metal: {unbent} of {count} bodies left without a flange: {named}."))
}

/// The bend and the straight flange beyond it over one stretch of a plate's side, as one
/// extruded cross-section: the sector between two concentric arcs, tangent to both faces of
/// the plate, then `flangeLength` of flat sheet. A negative angle is the same section mirrored
/// through the middle of the plate, so the inside of the bend is on the plate's lower face.
fn flange_solid(
    side: &PlateSide,
    [from, to]: [f64; 2],
    settings: &Settings,
) -> Result<Brep, String> {
    let failed = |error: String| format!("Sheet Metal: the bend was not made: {error}");
    let (t, r, length) = (side.thickness, settings.bend_radius, settings.flange_length);
    // The section's x runs out of the plate, and its y from the face on the outside of the bend
    // toward the one on the inside.
    let centre = Point2::new(0.0, r + t);
    let (sin, cos) = settings.bend_angle.abs().to_radians().sin_cos();
    let at = |radius: f64, beyond: f64| {
        centre + Dir2::new(radius * sin + beyond * cos, beyond * sin - radius * cos)
    };
    let (floor, top) = (Point2::new(0.0, 0.0), Point2::new(0.0, t));
    let mut section = vec![
        Segment::arc(centre, floor, at(r + t, 0.0), Sense::Forward),
        Segment::line(at(r + t, 0.0), at(r + t, length)),
        Segment::line(at(r + t, length), at(r, length)),
    ];
    if r > zone() {
        section.push(Segment::line(at(r, length), at(r, 0.0)));
        section.push(Segment::arc(centre, at(r, 0.0), top, Sense::Reversed));
    } else {
        section.push(Segment::line(at(r, length), top));
    }
    section.push(Segment::line(top, floor));

    let resolution = nodecraft_solidcore::default_document().resolution();
    let region = Region::new_collapsing(section, Vec::new(), resolution)
        .map_err(|error| failed(error.to_string()))?;
    let (inward, outside) = match settings.bend_angle < 0.0 {
        true => (-Vec3::Z, side.floor + t),
        false => (Vec3::Z, side.floor),
    };
    let along = side.out.cross(inward);
    let start = (from * inward.z).min(to * inward.z);
    let origin = (side.out * side.at + Vec3::Z * outside + along * start).to_point();
    let frame = Frame::new(origin, along, side.out)
        .ok_or_else(|| failed("degenerate bend line".to_owned()))?;
    let span = scx_make::Span::new(Length::from_mm(0.0), Length::from_mm(to - from));
    nodecraft_solidcore::with_cx(|cx| scx_make::extrude(&region, &frame, span, cx))
        .map(|made| Brep::new(made.body))
        .map_err(|error| failed(error.to_string()))
}

/// `body` and `flange` as one solid. They may only meet at the plate's side: a flange that runs
/// into the part would lose volume in the union, and is refused.
fn join_flange(body: &SolidBody, flange: &SolidBody) -> Result<SolidBody, String> {
    let failed = |error: String| format!("Sheet Metal: the flange did not join the plate: {error}");
    let done = nodecraft_solidcore::with_cx(|cx| {
        scx_boolean::boolean(body.brep(), flange.brep(), BooleanOp::Union, cx)
    })
    .map_err(|error| failed(error.to_string()))?;
    let joined = SolidBody::new(body.brep().carry_changes(done.body, &done.changes, &[]));
    let solids = |body: &SolidBody| body.brep().regions().filter(|r| r.is_solid()).count();
    if solids(&joined) != solids(body) {
        return Err(failed("the union left separate solids".to_owned()));
    }
    let volume = |body: &SolidBody| body.volume().map_err(|error| failed(error.to_string()));
    let (apart, together) = (volume(body)? + volume(flange)?, volume(&joined)?);
    // Each volume is measured to one part in a million.
    if (apart - together).abs() > 1.0e-6 * (apart + together) {
        return Err(
            "Sheet Metal: the flange runs into the part; shorten it, or change bendAngle or bendRadius."
                .into(),
        );
    }
    Ok(joined)
}

// ---------------------------------------------------------------------------
// Flat pattern
// ---------------------------------------------------------------------------

/// One piece of a flat outline, in the direction the outline runs.
#[derive(Clone, Copy, Debug)]
enum Trace {
    Line { start: Point2, end: Point2 },
    Arc { centre: Point2, start: Point2, end: Point2, sense: Sense },
    Circle { centre: Point2, radius: f64, sense: Sense },
}

impl Trace {
    fn start(self) -> Point2 {
        match self {
            Self::Line { start, .. } | Self::Arc { start, .. } => start,
            Self::Circle { centre, radius, .. } => centre + Dir2::new(radius, 0.0),
        }
    }

    fn end(self) -> Point2 {
        match self {
            Self::Line { end, .. } | Self::Arc { end, .. } => end,
            Self::Circle { .. } => self.start(),
        }
    }

    fn reversed(self) -> Self {
        match self {
            Self::Line { start, end } => Self::Line { start: end, end: start },
            Self::Arc { centre, start, end, sense } => {
                Self::Arc { centre, start: end, end: start, sense: sense.reversed() }
            }
            Self::Circle { centre, radius, sense } => {
                Self::Circle { centre, radius, sense: sense.reversed() }
            }
        }
    }

    /// Reflected in the x axis where `mirror` says so, then moved by `by`.
    fn placed(self, mirror: bool, by: &Rigid2) -> Self {
        let point = |p: Point2| by.point(if mirror { Point2::new(p.x, -p.y) } else { p });
        let turn = |sense: Sense| if mirror { sense.reversed() } else { sense };
        match self {
            Self::Line { start, end } => Self::Line { start: point(start), end: point(end) },
            Self::Arc { centre, start, end, sense } => Self::Arc {
                centre: point(centre),
                start: point(start),
                end: point(end),
                sense: turn(sense),
            },
            Self::Circle { centre, radius, sense } => {
                Self::Circle { centre: point(centre), radius, sense: turn(sense) }
            }
        }
    }

    fn segment(self) -> Segment {
        match self {
            Self::Line { start, end } => Segment::line(start, end),
            Self::Arc { centre, start, end, sense } => Segment::arc(centre, start, end, sense),
            Self::Circle { centre, radius, sense } => Segment::circle(centre, radius, sense),
        }
    }

    /// Append the piece's points up to its end, which starts the next piece. The points where a
    /// curve turns back along x or y are among them, so their bounds are the outline's.
    fn push_points(self, points: &mut Vec<[f64; 2]>) {
        const STEP: f64 = PI / 16.0;
        push_point_dedup(points, self.start());
        let (centre, radius, sense) = match self {
            Self::Line { .. } => return,
            Self::Arc { centre, start, sense, .. } => (centre, (start - centre).length(), sense),
            Self::Circle { centre, radius, sense } => (centre, radius, sense),
        };
        let from = (self.start() - centre).angle();
        let turn = match self {
            Self::Circle { .. } => TAU,
            _ => (sense.sign() * ((self.end() - centre).angle() - from)).rem_euclid(TAU),
        };
        // The multiples of STEP strictly inside the turn: they hold every quarter point.
        let first = (sense.sign() * from / STEP).floor() as i64 + 1;
        for angle in (first..).map(|i| i as f64 * STEP) {
            if angle - sense.sign() * from >= turn - 1.0e-9 {
                break;
            }
            let (sin, cos) = (sense.sign() * angle).sin_cos();
            push_point_dedup(points, centre + Dir2::new(radius * cos, radius * sin));
        }
    }
}

fn push_point_dedup(pts: &mut Vec<[f64; 2]>, p: Point2) {
    if let Some(&prev) = pts.last() {
        let dx = p.x - prev[0];
        let dy = p.y - prev[1];
        if dx * dx + dy * dy <= 1.0e-14 {
            return;
        }
    }
    pts.push([p.x, p.y]);
}

/// The closed polyline of an outline, its first point not repeated.
fn polyline(outline: &[Trace]) -> Vec<[f64; 2]> {
    let mut points = Vec::new();
    for trace in outline {
        trace.push_points(&mut points);
    }
    if let (Some(&first), Some(&last)) = (points.first(), points.last())
        && points.len() > 1
        && (first[0] - last[0]).hypot(first[1] - last[1]) <= 1.0e-7
    {
        points.pop();
    }
    points
}

fn signed_area(points: &[[f64; 2]]) -> f64 {
    let next = points.iter().cycle().skip(1);
    points.iter().zip(next).map(|(a, b)| 0.5 * (a[0] * b[1] - b[0] * a[1])).sum()
}

fn loops_bounds(loops: &[Vec<[f64; 2]>]) -> Option<([f64; 2], [f64; 2])> {
    let mut points = loops.iter().flatten();
    let first = *points.next()?;
    Some(points.fold((first, first), |(lo, hi), p| {
        ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])])
    }))
}

/// One flat blank: its outline, then its holes.
struct Blank {
    outlines: Vec<Vec<Trace>>,
    region: Region,
    colour: Option<[f32; 3]>,
}

impl Blank {
    fn new(mut outlines: Vec<Vec<Trace>>, colour: Option<[f32; 3]>) -> Result<Self, String> {
        let area = |outline: &[Trace]| signed_area(&polyline(outline));
        outlines.sort_by(|a, b| area(b).abs().total_cmp(&area(a).abs()));
        for (index, outline) in outlines.iter_mut().enumerate() {
            if (area(outline) > 0.0) != (index == 0) {
                *outline = outline.iter().rev().map(|trace| trace.reversed()).collect();
            }
        }
        let mut segments =
            outlines.iter().map(|outline| outline.iter().map(|t| t.segment()).collect());
        let outer = segments.next().ok_or("Sheet Metal (flat): the part has no outline.")?;
        let resolution = nodecraft_solidcore::default_document().resolution();
        let region =
            Region::new_collapsing(outer, segments.collect(), resolution).map_err(|error| {
                format!("Sheet Metal (flat): the flat pattern runs over itself: {error}")
            })?;
        Ok(Self { outlines, region, colour })
    }

    fn loops(&self) -> Vec<Vec<[f64; 2]>> {
        self.outlines.iter().map(|outline| polyline(outline)).collect()
    }

    fn solid(&self, thickness: f64) -> Result<SolidBody, String> {
        let span = scx_make::Span::new(Length::from_mm(0.0), Length::from_mm(thickness));
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::extrude(&self.region, &Frame::WORLD, span, cx)
        })
        .map_err(|error| format!("Sheet Metal (flat): the blank was not made: {error}"))?;
        let brep = Brep::new(made.body);
        Ok(SolidBody::new(match self.colour {
            Some(colour) => brep.with_uniform_color(colour),
            None => brep,
        }))
    }
}

/// The flat pattern of a part: one blank per body, the length its bends take up in it, and the
/// bare plates the described flange was not added to ([`left_unbent`]).
struct FlatPattern {
    blanks: Vec<Blank>,
    bend_allowance: f64,
    unbent: Vec<(usize, String)>,
}

impl FlatPattern {
    fn report(&self, settings: &Settings) -> Result<SheetMetalReport, String> {
        let flat_loops: Vec<_> = self.blanks.iter().flat_map(Blank::loops).collect();
        let (lo, hi) =
            loops_bounds(&flat_loops).ok_or("Sheet Metal (flat): the part has no outline.")?;
        Ok(SheetMetalReport {
            mode: settings.mode.clone(),
            bend_allowance: self.bend_allowance,
            flat_width: Some(hi[0] - lo[0]),
            flat_height: Some(hi[1] - lo[1]),
            flat_loops,
        })
    }

    fn sketch(&self) -> Result<Sketch, String> {
        let failed = |error| format!("Sheet Metal (flat): sketch: {error}");
        let point = |p: Point2| Vec2::new(p.x, p.y);
        let mut sketch = Sketch::new();
        for outline in self.blanks.iter().flat_map(|blank| &blank.outlines) {
            if let [Trace::Circle { centre, radius, .. }] = outline[..] {
                sketch.add_circle(point(centre), radius, None, None).map_err(failed)?;
                continue;
            }
            let ids = outline
                .iter()
                .map(|trace| sketch.add_point(point(trace.start()), None))
                .collect::<Result<Vec<_>, _>>()
                .map_err(failed)?;
            for (i, &trace) in outline.iter().enumerate() {
                let (a, b) = (ids[i], ids[(i + 1) % ids.len()]);
                match trace {
                    Trace::Arc { centre, start, end, sense } => {
                        // A sketch arc runs counter-clockwise from its first point.
                        let (start, end, a, b) = match sense {
                            Sense::Forward => (start, end, a, b),
                            Sense::Reversed => (end, start, b, a),
                        };
                        let reuse = [None, Some(a), Some(b)];
                        sketch.add_arc(point(centre), point(start), point(end), reuse, None)
                    }
                    _ => sketch.add_line_pts(a, b, None),
                }
                .map_err(failed)?;
            }
        }
        Ok(sketch)
    }
}

/// The flat pattern of `solids`: the one computation behind the report, the published sketch
/// and the blank.
///
/// Which flat pattern is meant is read from the wired geometry, not from the fields: a part
/// with a bend is unfolded as it is, whatever the bend fields say, and one with no bend in any
/// body is a bare plate, whose flat pattern includes the flange the fields describe (so it is
/// the pattern of the same plate after a "flange" node with the same fields).
fn flat_pattern(settings: &Settings, solids: &[SolidBody]) -> Result<FlatPattern, String> {
    let unfold_all = |solids: &[SolidBody]| -> Result<Vec<Unfolded>, String> {
        solids.iter().map(|solid| unfold(solid.brep(), settings)).collect()
    };
    let mut unfolded = unfold_all(solids)?;
    let mut bend_allowance = unfolded.iter().map(|part| part.bend_allowance).sum();
    let mut unbent = Vec::new();
    if solids.iter().any(|solid| solid.brep().is_solid()) && unfolded.iter().all(|part| !part.bent)
    {
        let flanged = flange_bodies(solids, settings)?;
        unbent = left_unbent(&flanged);
        let flanged: Vec<SolidBody> = flanged
            .into_iter()
            .zip(solids)
            .map(|(flanged, plate)| flanged.unwrap_or_else(|_| plate.clone()))
            .collect();
        unfolded = unfold_all(&flanged)?;
        bend_allowance = settings.bend_allowance();
    }

    // Blanks stay where their plates lie; one that would cover another is laid beside it.
    let mut blanks: Vec<Blank> = Vec::with_capacity(unfolded.len());
    let mut covered: Option<([f64; 2], [f64; 2])> = None;
    for part in unfolded {
        let mut outlines = part.outlines;
        let bounds = |outlines: &[Vec<Trace>]| {
            loops_bounds(&outlines.iter().map(|outline| polyline(outline)).collect::<Vec<_>>())
                .ok_or("Sheet Metal (flat): the part has no outline.")
        };
        let (mut lo, mut hi) = bounds(&outlines)?;
        if let Some((clo, chi)) = covered {
            if (0..2).all(|axis| lo[axis] < chi[axis] && clo[axis] < hi[axis]) {
                let beside = Dir2::new(chi[0] + PIECE_GAP - lo[0], 0.0);
                let shift = Rigid2::IDENTITY.shifted(beside);
                for trace in outlines.iter_mut().flatten() {
                    *trace = trace.placed(false, &shift);
                }
                (lo, hi) = bounds(&outlines)?;
            }
            for axis in 0..2 {
                lo[axis] = lo[axis].min(clo[axis]);
                hi[axis] = hi[axis].max(chi[axis]);
            }
        }
        covered = Some((lo, hi));
        blanks.push(Blank::new(outlines, part.colour)?);
    }
    Ok(FlatPattern { blanks, bend_allowance, unbent })
}

/// A body laid flat, before its outline is checked.
struct Unfolded {
    outlines: Vec<Vec<Trace>>,
    bent: bool,
    bend_allowance: f64,
    colour: Option<[f32; 3]>,
}

/// One edge of a face laid flat, in the direction its loop runs seen from outside the sheet.
struct FlatUse {
    edge: EdgeId,
    path: Vec<Trace>,
}

impl FlatUse {
    fn ends(&self) -> Option<[Point2; 2]> {
        Some([self.path.first()?.start(), self.path.last()?.end()])
    }
}

/// The loops of one face laid flat, seen from outside the sheet.
type FlatLoops = Vec<Vec<FlatUse>>;

/// A use of an edge: face, loop and place in the loop, as [`FlatLoops`] numbers them.
type UseAt = (usize, usize, usize);

fn unfold(brep: &Brep, settings: &Settings) -> Result<Unfolded, String> {
    let rule = BendRule::new(settings.k_factor)
        .map_err(|error| format!("Sheet Metal: invalid K-factor {}: {error}", settings.k_factor))?;
    let refused = |error| format!("Sheet Metal (flat): the part cannot be unfolded: {error}");
    let colour = |face: FaceId| brep.face_colors().get(&face).copied();

    // A surface has no far side to find: every face is laid out, as deep as its K-factor says
    // behind it. The kernel places the faces against each other and proves the edges meet.
    if !brep.is_solid() {
        let faces: Vec<FaceId> = brep.faces().map(|face| face.id()).collect();
        let root = *faces.first().ok_or("Sheet Metal: B-rep has no faces to flatten.")?;
        let depth = -rule.k() * settings.thickness;
        let laid = flatten_faces(brep, &faces, depth, FLAT_DEVELOP_TARGET)
            .map_err(|error| refused(error.to_string()))?;
        let mut loops = Vec::with_capacity(laid.len());
        for flat in &laid {
            loops.push(flat_loops(brep, flat)?);
        }
        let joints = brep.edges().filter_map(joined_faces_id).collect();
        let bent = laid.iter().any(|flat| !matches!(flat.laid.surface, Surface::Plane(_)));
        return Ok(Unfolded {
            outlines: outlines(&loops, &joints)?,
            bent,
            bend_allowance: strips(&laid, &loops),
            colour: colour(root),
        });
    }

    let skin = Skin::of(brep, settings.thickness, rule.k())?;
    let mut laid = Vec::with_capacity(skin.faces.len());
    for face in &skin.faces {
        let mut flat = flatten(brep, face.id, face.depth, FLAT_DEVELOP_TARGET)
            .map_err(|error| refused(error.to_string()))?;
        if face.sense < 0.0 {
            flat.flat = flat.flat.mirrored();
            flat.laid.mirrored = true;
        }
        laid.push(flat);
    }
    let mut loops = Vec::with_capacity(laid.len());
    for flat in &laid {
        loops.push(flat_loops(brep, flat)?);
    }
    let root = skin.root(brep);
    let motions = lay_out(&loops, &skin.joints, root)?;
    for ((loops, flat), motion) in loops.iter_mut().zip(&mut laid).zip(motions) {
        for trace in loops.iter_mut().flatten().flat_map(|flat_use| &mut flat_use.path) {
            *trace = trace.placed(false, &motion);
        }
        flat.laid.placement = motion;
    }
    let (mirror, home) = skin.home(brep, root);
    let mut outlines = outlines(&loops, &skin.joints)?;
    for trace in outlines.iter_mut().flatten() {
        *trace = trace.placed(mirror, &home);
    }
    Ok(Unfolded {
        outlines,
        bent: laid.iter().any(|flat| matches!(flat.laid.surface, Surface::Cylinder(_))),
        bend_allowance: strips(&laid, &loops),
        colour: colour(skin.faces[root].id),
    })
}

fn joined_faces_id(edge: Edge<'_>) -> Option<EdgeId> {
    joined_faces(edge).map(|_| edge.id())
}

/// A face of a sheet's skin: `sense` is [`outward_sense`], `depth` how far along the face's
/// natural normal its neutral surface lies.
struct SkinFace {
    id: FaceId,
    sense: f64,
    depth: f64,
    area: f64,
}

/// One side of a constant-thickness sheet: the faces that run smoothly into one another from
/// end to end of the part, through every bend, and the edges they join at.
struct Skin {
    faces: Vec<SkinFace>,
    joints: BTreeSet<EdgeId>,
}

impl Skin {
    /// The skin of the solid `brep`, proved to be the side of one sheet `thickness` thick.
    ///
    /// Faces are gathered into runs that join smoothly. The largest run that is a sheet's side
    /// is the skin: every face of it has its opposite face `thickness` behind it, and every
    /// face left over is a wall between the two sides. A run stops at a sharp corner, so a bend
    /// with no inside radius is followed round its outside.
    fn of(brep: &Brep, thickness: f64, k: f64) -> Result<Self, String> {
        let faces: Vec<Face<'_>> = brep.faces().collect();
        let index: HashMap<FaceId, usize> =
            faces.iter().enumerate().map(|(i, face)| (face.id(), i)).collect();
        let areas = faces
            .iter()
            .map(|&face| face_area(face))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| format!("Sheet Metal (flat): {error}."))?;
        let mut touching = vec![BTreeSet::new(); faces.len()];
        let mut smooth = vec![BTreeSet::new(); faces.len()];
        let mut slanted = vec![BTreeSet::new(); faces.len()];
        let mut joints = BTreeSet::new();
        for edge in brep.edges() {
            let Some([a, b]) = joined_faces(edge) else {
                continue;
            };
            let (i, j) = (index[&a.face().id()], index[&b.face().id()]);
            touching[i].insert(j);
            touching[j].insert(i);
            let (Some(na), Some(nb)) = (outward_along(a), outward_along(b)) else {
                continue;
            };
            if same_direction(na, nb) {
                smooth[i].insert(j);
                smooth[j].insert(i);
                joints.insert(edge.id());
            } else if na.dot(nb).abs() > SMOOTH_ANGLE {
                slanted[i].insert(j);
                slanted[j].insert(i);
            }
        }

        let mut runs: Vec<BTreeSet<usize>> = Vec::new();
        let mut gathered = vec![false; faces.len()];
        for start in 0..faces.len() {
            if gathered[start] {
                continue;
            }
            let mut run = BTreeSet::from([start]);
            let mut queue = VecDeque::from([start]);
            while let Some(at) = queue.pop_front() {
                gathered[at] = true;
                queue.extend(smooth[at].iter().copied().filter(|&next| run.insert(next)));
            }
            runs.push(run);
        }
        let area = |run: &BTreeSet<usize>| run.iter().map(|&i| areas[i]).sum::<f64>();
        runs.sort_by(|a, b| area(b).total_cmp(&area(a)));

        let mut refusal = None;
        for run in &runs {
            let slants =
                run.iter().any(|&i| plane_outward(faces[i]).is_some() && !slanted[i].is_empty());
            match sheet_side(&faces, run, &touching, thickness) {
                Ok(()) if slants => {
                    refusal = Some("a side or a hole is not cut square through it".to_owned());
                    break;
                }
                Ok(()) => {
                    let faces = run
                        .iter()
                        .map(|&i| {
                            let (face, sense) = (faces[i], outward_sense(faces[i]).unwrap_or(1.0));
                            // The K-factor is measured from the inside of the bend.
                            let deep = match curved_outward(face) {
                                Some(true) => (1.0 - k) * thickness,
                                _ => k * thickness,
                            };
                            SkinFace { id: face.id(), sense, depth: -sense * deep, area: areas[i] }
                        })
                        .collect();
                    return Ok(Self { faces, joints });
                }
                Err(error) => refusal = refusal.or(Some(error)),
            }
        }
        Err(format!(
            "Sheet Metal (flat): the wired part is not one sheet {} thick: {}.",
            mm(thickness),
            refusal.unwrap_or_else(|| "it has no faces".to_owned())
        ))
    }

    /// The face the others are laid out from: the largest flat one parallel to the XY plane,
    /// else the largest flat one.
    fn root(&self, brep: &Brep) -> usize {
        let rank = |face: &SkinFace| {
            let level =
                brep.face(face.id).and_then(plane_outward).map(|n| n.cross(Vec3::Z).length());
            (level.is_some(), level.is_some_and(|tilt| tilt <= SMOOTH_ANGLE))
        };
        let better =
            |a: &SkinFace, b: &SkinFace| rank(a).cmp(&rank(b)).then(a.area.total_cmp(&b.area));
        let best = self.faces.iter().enumerate().max_by(|(_, a), (_, b)| better(a, b));
        best.map_or(0, |(index, _)| index)
    }

    /// Where the root goes: a face parallel to the XY plane stays where it is in the part, seen
    /// from above (so mirrored where it faces down); any other keeps its own axes.
    fn home(&self, brep: &Brep, root: usize) -> (bool, Rigid2) {
        let root = &self.faces[root];
        let plane = brep.face(root.id).and_then(|face| match face.surface() {
            Surface::Plane(plane) => Some(*plane.frame()),
            _ => None,
        });
        let Some(frame) = plane else {
            return (false, Rigid2::IDENTITY);
        };
        let (z, origin, x) = (frame.z().as_vec(), frame.origin(), frame.x().as_vec());
        if z.cross(Vec3::Z).length() > SMOOTH_ANGLE {
            return (false, Rigid2::IDENTITY);
        }
        let home = Rigid2::onto(
            Point2::ORIGIN,
            Dir2::new(1.0, 0.0),
            Point2::new(origin.x, origin.y),
            Dir2::new(x.x, x.y),
        );
        (z.z * root.sense < 0.0, home.unwrap_or(Rigid2::IDENTITY))
    }
}

/// Whether a cylinder face is the outside of its bend; `None` for any other face.
fn curved_outward(face: Face<'_>) -> Option<bool> {
    match face.surface() {
        Surface::Cylinder(c) => Some(c.sense().sign() * outward_sense(face)? > 0.0),
        _ => None,
    }
}

/// How far behind `face` the parallel face `other` lies, when it looks the other way.
fn thickness_between(face: Face<'_>, other: Face<'_>) -> Option<f64> {
    match (face.surface(), other.surface()) {
        (Surface::Plane(a), Surface::Plane(b)) => {
            let (na, nb) = (plane_outward(face)?, plane_outward(other)?);
            same_direction(na, -nb).then(|| (a.frame().origin() - b.frame().origin()).dot(na))
        }
        (Surface::Cylinder(a), Surface::Cylinder(b)) => {
            let (axis, other_axis) = (a.frame().z().as_vec(), b.frame().z().as_vec());
            let between = b.frame().origin() - a.frame().origin();
            let coaxial = axis.cross(other_axis).length() <= SMOOTH_ANGLE
                && between.cross(axis).length() <= zone();
            let (out, other_out) = (curved_outward(face)?, curved_outward(other)?);
            let wall = a.radius().mm() - b.radius().mm();
            (coaxial && out != other_out).then_some(if out { wall } else { -wall })
        }
        _ => None,
    }
}

/// Whether the smooth run `run` is one whole side of a sheet `thickness` thick; the error says
/// what is not sheet.
fn sheet_side(
    faces: &[Face<'_>],
    run: &BTreeSet<usize>,
    touching: &[BTreeSet<usize>],
    thickness: f64,
) -> Result<(), String> {
    let mut opposite = BTreeSet::new();
    for &i in run {
        let sharp_inside = match faces[i].surface() {
            Surface::Plane(_) => false,
            Surface::Cylinder(c) => {
                curved_outward(faces[i]) == Some(true)
                    && (c.radius().mm() - thickness).abs() <= zone()
            }
            _ => {
                return Err("a face that is neither flat nor cylindrical cannot be unfolded".into());
            }
        };
        let behind: Vec<(usize, f64)> = (0..faces.len())
            .filter(|j| !run.contains(j))
            .filter_map(|j| Some((j, thickness_between(faces[i], faces[j])?)))
            .filter(|(_, gap)| *gap > 0.0)
            .collect();
        let across = |gap: f64| (gap - thickness).abs() <= zone();
        opposite.extend(behind.iter().filter(|(_, gap)| across(*gap)).map(|(j, _)| *j));
        if !sharp_inside && !behind.iter().any(|(_, gap)| across(*gap)) {
            let nearest = behind.iter().map(|(_, gap)| *gap).min_by(f64::total_cmp);
            return Err(nearest.map_or_else(
                || "a face has no parallel face behind it".to_owned(),
                |gap| format!("it measures {}", mm(gap)),
            ));
        }
    }
    let wall =
        |i: usize| [run, &opposite].iter().all(|side| touching[i].iter().any(|j| side.contains(j)));
    if (0..faces.len()).all(|i| run.contains(&i) || opposite.contains(&i) || wall(i)) {
        Ok(())
    } else {
        Err("some faces are neither a side of the sheet nor cut straight through it (a boss, a pocket, a chamfer, or sharp bends both ways); unfold before adding them".into())
    }
}

/// The loops of a face laid flat, seen from outside the sheet, so that two faces run an edge
/// they share in opposite directions.
fn flat_loops(brep: &Brep, flat: &BodyFlat) -> Result<FlatLoops, String> {
    let missed = "Sheet Metal (flat): a face of the part was not laid out whole.";
    let face = brep.face(flat.face).ok_or(missed)?;
    let edges = |flat: &BodyFlat| flat.flat.loops.iter().map(Vec::len).collect::<Vec<_>>();
    if face.loops().map(|lp| lp.uses().count()).collect::<Vec<_>>() != edges(flat) {
        return Err(missed.into());
    }
    face.loops()
        .zip(&flat.flat.loops)
        .map(|(lp, edges)| {
            let mut uses = lp
                .uses()
                .zip(edges)
                .map(|(edge_use, laid)| {
                    // A circle on a plane is kept whole; the kernel lays it as a spline.
                    let circle = match (face.surface(), edge_use.geom()) {
                        (
                            Surface::Plane(_),
                            UseGeom::Pcurve { curve: Curve2::Circle(circle), interval },
                        ) => Some((circle, interval)),
                        _ => None,
                    };
                    let mut path = match circle {
                        Some((circle, interval)) => {
                            let centre = circle.frame().origin();
                            let sense = circle.sense();
                            let along = if interval.max() - interval.min() >= TAU - 1.0e-9 {
                                Trace::Circle { centre, radius: circle.radius().mm(), sense }
                            } else {
                                let [start, end] =
                                    [interval.min(), interval.max()].map(|t| circle.point(t));
                                Trace::Arc { centre, start, end, sense }
                            };
                            let along = match edge_use.sense() {
                                Sense::Forward => along,
                                Sense::Reversed => along.reversed(),
                            };
                            vec![along.placed(flat.laid.mirrored, &flat.laid.placement)]
                        }
                        None => traces(laid)?,
                    };
                    if flat.laid.mirrored {
                        path = path.iter().rev().map(|trace| trace.reversed()).collect();
                    }
                    Ok(FlatUse { edge: edge_use.edge().id(), path })
                })
                .collect::<Result<Vec<_>, String>>()?;
            if flat.laid.mirrored {
                uses.reverse();
            }
            Ok(uses)
        })
        .collect()
}

/// A flat edge as lines and arcs; a free curve as lines within [`FLAT_DEVELOP_TARGET`] of it.
fn traces(edge: &FlatEdge) -> Result<Vec<Trace>, String> {
    let points = match edge {
        FlatEdge::Line { start, end, .. } => vec![*start, *end],
        FlatEdge::Arc { centre, start, end, sense, .. } => {
            return Ok(vec![Trace::Arc {
                centre: *centre,
                start: *start,
                end: *end,
                sense: *sense,
            }]);
        }
        FlatEdge::Curve { curve, .. } => {
            let domain = curve.domain();
            sampled(domain.min(), domain.max(), |t| {
                curve.point(t, Approach::Above).ok().map(Point2::from_array)
            })?
        }
        FlatEdge::Spans { spans, .. } => {
            let mut points: Vec<Point2> = Vec::new();
            for span in spans {
                points.pop();
                points.extend(sampled(span.t[0], span.t[1], |t| Some(span.point(t)))?);
            }
            points
        }
    };
    let lines = points.windows(2).filter(|w| w[0].distance(w[1]) > 1.0e-9);
    Ok(lines.map(|w| Trace::Line { start: w[0], end: w[1] }).collect())
}

/// Points along a curve, close enough that its chords stay within [`FLAT_DEVELOP_TARGET`].
fn sampled(lo: f64, hi: f64, point: impl Fn(f64) -> Option<Point2>) -> Result<Vec<Point2>, String> {
    const MOST: u32 = 4096;
    let failed = || "Sheet Metal (flat): an edge of the part could not be followed.".to_owned();
    let at = |i: u32, of: u32| point(lo + (hi - lo) * f64::from(i) / f64::from(of));
    let mut steps = 8;
    while steps <= MOST {
        // Every other point is the middle of a chord: how far the chords stand off the curve.
        let fine = (0..=2 * steps).map(|i| at(i, 2 * steps)).collect::<Option<Vec<_>>>();
        let fine = fine.ok_or_else(failed)?;
        let off = |w: &[Point2]| w[1].distance(w[0].midpoint(w[2]));
        let worst = fine.windows(3).step_by(2).map(off).fold(0.0, f64::max);
        if worst <= FLAT_DEVELOP_TARGET {
            return Ok(fine.into_iter().step_by(2).collect());
        }
        steps *= 2;
    }
    Err(failed())
}

/// Every place each shared edge is used.
fn mates(loops: &[FlatLoops], joints: &BTreeSet<EdgeId>) -> HashMap<UseAt, UseAt> {
    let mut places: HashMap<EdgeId, Vec<UseAt>> = HashMap::new();
    for (f, face) in loops.iter().enumerate() {
        for (l, uses) in face.iter().enumerate() {
            for (p, flat_use) in uses.iter().enumerate() {
                if joints.contains(&flat_use.edge) {
                    places.entry(flat_use.edge).or_default().push((f, l, p));
                }
            }
        }
    }
    let pairs = places.into_values().filter_map(|at| <[UseAt; 2]>::try_from(at).ok());
    pairs.flat_map(|[a, b]| [(a, b), (b, a)]).collect()
}

/// The motion that lays each face against its neighbours, from `root` outward.
fn lay_out(
    loops: &[FlatLoops],
    joints: &BTreeSet<EdgeId>,
    root: usize,
) -> Result<Vec<Rigid2>, String> {
    let mates = mates(loops, joints);
    let ends = |(f, l, p): UseAt| loops[f][l][p].ends();
    let closed = || {
        "Sheet Metal (flat): the part's bends close on themselves; cut a seam to unfold it."
            .to_owned()
    };
    let mut motions: Vec<Option<Rigid2>> = vec![None; loops.len()];
    motions[root] = Some(Rigid2::IDENTITY);
    let mut queue = VecDeque::from([root]);
    let mut placed = HashSet::new();
    while let Some(f) = queue.pop_front() {
        let Some(motion) = motions[f] else {
            continue;
        };
        for (l, uses) in loops[f].iter().enumerate() {
            for p in 0..uses.len() {
                let Some(&mate) = mates.get(&(f, l, p)) else {
                    continue;
                };
                if !placed.insert(uses[p].edge) {
                    continue;
                }
                let (Some([a0, a1]), Some([b0, b1])) = (ends((f, l, p)), ends(mate)) else {
                    return Err(closed());
                };
                let (a0, a1) = (motion.point(a0), motion.point(a1));
                match motions[mate.0] {
                    None => {
                        let onto = Rigid2::onto(b0, b1 - b0, a1, a0 - a1).ok_or_else(closed)?;
                        if onto.point(b1).distance(a0) > zone() {
                            return Err("Sheet Metal (flat): the part's faces do not meet edge to edge when unfolded.".into());
                        }
                        motions[mate.0] = Some(onto);
                        queue.push_back(mate.0);
                    }
                    Some(other) => {
                        let apart = other.point(b0).distance(a1).max(other.point(b1).distance(a0));
                        if apart > zone() {
                            return Err(closed());
                        }
                    }
                }
            }
        }
    }
    motions.into_iter().collect::<Option<Vec<_>>>().ok_or_else(closed)
}

/// The rim of faces laid out edge to edge: every edge no two of them share, walked into closed
/// loops, with a line that carries straight on over a bend made one.
fn outlines(loops: &[FlatLoops], joints: &BTreeSet<EdgeId>) -> Result<Vec<Vec<Trace>>, String> {
    let mates = mates(loops, joints);
    let next = |(f, l, p): UseAt| (f, l, (p + 1) % loops[f][l].len());
    let total: usize = loops.iter().flatten().map(Vec::len).sum();
    let mut walked = HashSet::new();
    let mut outlines = Vec::new();
    for (f, face) in loops.iter().enumerate() {
        for (l, uses) in face.iter().enumerate() {
            for start in (0..uses.len()).map(|p| (f, l, p)) {
                if mates.contains_key(&start) || walked.contains(&start) {
                    continue;
                }
                let mut path = Vec::new();
                let mut at = start;
                for _ in 0..=2 * total {
                    if let Some(mate) = mates.get(&at) {
                        at = next(*mate);
                        continue;
                    }
                    if !walked.insert(at) {
                        break;
                    }
                    path.extend(loops[at.0][at.1][at.2].path.iter().copied());
                    at = next(at);
                }
                if at != start {
                    return Err("Sheet Metal (flat): the part's outline does not close.".into());
                }
                outlines.push(straightened(path));
            }
        }
    }
    Ok(outlines)
}

/// `outline` with every line that carries straight on from the one before made part of it.
fn straightened(outline: Vec<Trace>) -> Vec<Trace> {
    let joined = |a: Trace, b: Trace| match (a, b) {
        (Trace::Line { start, end: middle }, Trace::Line { end, .. }) => {
            let (whole, half) = (end - start, middle - start);
            let straight = whole.dot(half) > 0.0
                && whole.dot(end - middle) > 0.0
                && whole.cross(half).abs() <= 1.0e-9 * whole.length();
            straight.then_some(Trace::Line { start, end })
        }
        _ => None,
    };
    let mut out: Vec<Trace> = Vec::with_capacity(outline.len());
    for trace in outline {
        match out.last().and_then(|&last| joined(last, trace)) {
            Some(whole) => *out.last_mut().expect("a last piece") = whole,
            None => out.push(trace),
        }
    }
    if out.len() > 2
        && let Some(whole) = joined(out[out.len() - 1], out[0])
    {
        out.pop();
        out[0] = whole;
    }
    out
}

/// The length the bends take up in the flat pattern, so that it is the straight lengths and
/// this: each cylinder's strip measured across its bend lines, strips in line counted once
/// (one bend cut into pieces by a slot is one bend).
fn strips(laid: &[BodyFlat], loops: &[FlatLoops]) -> f64 {
    let mut lines: Vec<(Dir2, Vec<[f64; 2]>)> = Vec::new();
    for (flat, loops) in laid.iter().zip(loops) {
        if !matches!(flat.laid.surface, Surface::Cylinder(_)) {
            continue;
        }
        let across = flat.laid.placement.vector(Dir2::new(1.0, 0.0));
        let reach = loops
            .iter()
            .flatten()
            .filter_map(FlatUse::ends)
            .flatten()
            .map(|p| p.to_vec().dot(across))
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| [lo.min(x), hi.max(x)]);
        match lines.iter_mut().find(|(way, _)| way.cross(across).abs() <= SMOOTH_ANGLE) {
            Some((way, spans)) if way.dot(across) > 0.0 => spans.push(reach),
            Some((_, spans)) => spans.push([-reach[1], -reach[0]]),
            None => lines.push((across, vec![reach])),
        }
    }
    let spans = lines.into_iter().flat_map(|(_, spans)| merged_spans(spans, -zone()));
    spans.map(|[lo, hi]| hi - lo).sum()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_solidcore::scx_num::vector3d::Point3;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestSheetMetalEval {
        shape: Option<Arc<Part>>,
        profile: Option<Arc<SketchOutput>>,
        published_sketch: Option<Arc<SketchOutput>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestSheetMetalEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"shape") { Ok(self.shape.clone()) } else { Ok(None) }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in SheetMetalNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "shape" if self.shape.is_some() => InputState::Active,
                "profile" if self.profile.is_some() => InputState::Active,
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
            if port == "profile" { Ok(self.profile.clone()) } else { Ok(None) }
        }

        fn input_sections(&mut self, _port: &str) -> Vec<InputSection> {
            Vec::new()
        }

        fn input_profile(&mut self, _ports: &[&str]) -> Result<ProfileInput, String> {
            Err("unused".into())
        }

        fn publish_sketch(&mut self, _node: NodeView<'_>, sketch: Arc<SketchOutput>) {
            self.published_sketch = Some(sketch);
        }

        fn cached_brep(&mut self, _node: NodeView<'_>) -> Result<Arc<Brep>, String> {
            Err("unused".into())
        }

        fn execute_warned(&mut self, task: ExactNodeTask) -> Result<TaskResult, String> {
            crate::node_task::execute_exact(task, "sheetmetal-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn rect_sketch(w: f64, h: f64) -> SketchOutput {
        let mut s = Sketch::new();
        let a = s.add_point(Vec2::new(0.0, 0.0), None).expect("a");
        let b = s.add_point(Vec2::new(w, 0.0), None).expect("b");
        let c = s.add_point(Vec2::new(w, h), None).expect("c");
        let d = s.add_point(Vec2::new(0.0, h), None).expect("d");
        s.add_line_pts(a, b, None).expect("ab");
        s.add_line_pts(b, c, None).expect("bc");
        s.add_line_pts(c, d, None).expect("cd");
        s.add_line_pts(d, a, None).expect("da");
        SketchOutput::new(s)
    }

    fn part_volume(part: &Part) -> f64 {
        part.realized_bodies()
            .expect("realized bodies")
            .iter()
            .map(|b| nodecraft_layers::kernel_volume(b.brep()).expect("volume"))
            .sum()
    }

    fn bodies_bounds(bodies: &[SolidBody]) -> Option<([f64; 3], [f64; 3])> {
        bodies.iter().filter_map(|body| body.brep().bounds()).reduce(|(lo, hi), (l, h)| {
            (std::array::from_fn(|i| lo[i].min(l[i])), std::array::from_fn(|i| hi[i].max(h[i])))
        })
    }

    #[test]
    fn bend_allowance_formula_matches_neutral_axis_arc_length() {
        // BA = (pi/180) * 90 * (2.0 + 0.40 * 2.0) = (pi/2) * 2.8
        let ba = compute_bend_allowance(90.0, 2.0, 0.40, 2.0);
        let expected = (PI / 2.0) * 2.8;
        assert!((ba - expected).abs() < 1.0e-12, "ba={ba}, expected={expected}");

        // Negative bend angle uses absolute magnitude.
        let ba_neg = compute_bend_allowance(-90.0, 2.0, 0.40, 2.0);
        assert!((ba_neg - expected).abs() < 1.0e-12);
    }

    #[test]
    fn base_mode_extrudes_profile_by_thickness() {
        let profile = Arc::new(rect_sketch(60.0, 40.0));
        let mut ctx = TestSheetMetalEval {
            shape: None,
            profile: Some(profile),
            published_sketch: None,
            warnings: Vec::new(),
        };
        let values = serde_json::json!({
            "mode": "base",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let view = NodeView::new("sm-base", "sheetmetal", &values, false);
        let part = SheetMetalNode.evaluate(view, &mut ctx).expect("base evaluate");
        assert_eq!(part.bodies.len(), 1);
        let vol = part_volume(&part);
        assert!((vol - 4_800.0).abs() < 5.0, "60x40x2 = 4800, got {vol}");
    }

    #[test]
    fn flange_mode_adds_bent_flange_and_increases_height_and_volume() {
        let base = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [60.0, 40.0, 2.0]));
        let base_vol = part_volume(&base);

        let mut ctx = TestSheetMetalEval {
            shape: Some(Arc::new(base)),
            profile: None,
            published_sketch: None,
            warnings: Vec::new(),
        };
        let values = serde_json::json!({
            "mode": "flange",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let view = NodeView::new("sm-flange", "sheetmetal", &values, false);
        let flanged = SheetMetalNode.evaluate(view, &mut ctx).expect("flange evaluate");
        assert!(!flanged.bodies.is_empty());

        let flanged_vol = part_volume(&flanged);
        assert!(
            flanged_vol > base_vol + 1_500.0,
            "expected flange to add significant volume: base={base_vol}, flanged={flanged_vol}"
        );
        let solids = flanged.realized_bodies().expect("solids");
        let (_, hi) = bodies_bounds(&solids).expect("bounds");
        assert!(hi[2] > 20.0, "90° upward flange should raise Z max above 20 mm, got {}", hi[2]);
    }

    #[test]
    fn flat_mode_unfolds_footprint_with_bend_allowance_and_publishes_sketch() {
        let base = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [60.0, 40.0, 2.0]));
        let values = serde_json::json!({
            "mode": "flat",
            "thickness": 2.0,
            "bendRadius": 2.0,
            "kFactor": 0.40,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let ba = compute_bend_allowance(90.0, 2.0, 0.40, 2.0);
        let expected_w = 60.0 + 25.0 + ba;
        let expected_h = 40.0;

        let report = analyze_sheet_metal(&values, Some(&base), None).expect("flat report");
        assert!((report.bend_allowance - ba).abs() < 1.0e-9);
        assert!((report.flat_width.expect("width") - expected_w).abs() < 1.0e-3);
        assert!((report.flat_height.expect("height") - expected_h).abs() < 1.0e-3);
        let data = report.data_outputs();
        assert_eq!(data.get("bendAllowance"), Some(&DataValue::Number(ba)));
        assert_eq!(
            data.get("flat"),
            Some(&DataValue::List(vec![
                DataValue::Number(report.flat_width.unwrap()),
                DataValue::Number(report.flat_height.unwrap()),
            ]))
        );

        let mut ctx = TestSheetMetalEval {
            shape: Some(Arc::new(base)),
            profile: None,
            published_sketch: None,
            warnings: Vec::new(),
        };
        let view = NodeView::new("sm-flat", "sheetmetal", &values, false);
        let flat_part = SheetMetalNode.evaluate(view, &mut ctx).expect("flat evaluate");
        assert_eq!(flat_part.bodies.len(), 1);
        assert_eq!(flat_part.sketches.len(), 1);
        assert!(ctx.published_sketch.is_some());

        let solids = flat_part.realized_bodies().expect("flat solids");
        let (lo, hi) = bodies_bounds(&solids).expect("flat bounds");
        assert!(((hi[0] - lo[0]) - expected_w).abs() < 1.0e-4);
        assert!(((hi[1] - lo[1]) - expected_h).abs() < 1.0e-4);
    }

    #[test]
    fn flat_pattern_dxf_export_contains_header_polyline_and_eof() {
        let loops = vec![vec![[0.0, 0.0], [89.398224, 0.0], [89.398224, 40.0], [0.0, 40.0]]];
        let dxf = flat_pattern_to_dxf(&loops);
        assert!(dxf.contains("SECTION\n2\nHEADER"));
        assert!(dxf.contains("SECTION\n2\nENTITIES"));
        assert!(dxf.contains("LWPOLYLINE\n8\nFLAT_PATTERN"));
        assert!(dxf.contains("89.398224"));
        assert!(dxf.ends_with("0\nEOF\n"));
    }

    #[test]
    fn scx_sheetmetal_flattens_cylindrical_sheet_with_k_factor_and_writes_scx_dxf() {
        // A tube rolled from 2 mm sheet round an inside radius of 18: K is measured from the
        // inside, as at every other bend.
        let (inside, height, thickness, k_factor) = (18.0, 30.0, 2.0, 0.40);
        let outer = Part::from_brep(rod([0.0; 3], Vec3::Z, inside + thickness, height));
        let part = cut(&outer, rod([0.0, 0.0, -1.0], Vec3::Z, inside, height + 2.0));

        let values = serde_json::json!({
            "mode": "flat",
            "thickness": thickness,
            "bendRadius": 2.0,
            "kFactor": k_factor,
            "flangeLength": 25.0,
            "bendAngle": 90.0,
            "edgeIndex": 0.0
        });
        let report = analyze_sheet_metal(&values, Some(&part), None).expect("scx flat report");
        let expected_circumference = 2.0 * PI * (inside + k_factor * thickness);
        let w = report.flat_width.expect("flat width");
        let h = report.flat_height.expect("flat height");
        assert!(
            (w - expected_circumference).abs() < 1.0e-2,
            "expected neutral circumference ≈ {expected_circumference}, got {w}"
        );
        assert!((h - height).abs() < 1.0e-2, "expected height ≈ {height}, got {h}");
        assert!(!report.flat_loops.is_empty());

        let written = flat_pattern_to_dxf_scx(&report.flat_loops).expect("scx_dxf write");
        assert_eq!(written.counts.polylines, 1);
        assert!(written.text.contains("AC1015"));
        assert!(written.text.contains("FLAT_PATTERN"));
        assert!(written.text.contains("LWPOLYLINE"));
        assert!(written.text.contains("$INSUNITS"));
    }

    /// How closely a bounding box is read: the kernel grows each side by its resolution.
    const BOX: f64 = 1.0e-4;

    /// The defaults every case below starts from: a 90° bend of inside radius 2 in 2 mm sheet.
    fn settings(mode: &str, overrides: serde_json::Value) -> serde_json::Value {
        let mut values = serde_json::json!({
            "mode": mode, "thickness": 2.0, "bendRadius": 2.0, "kFactor": 0.40,
            "flangeLength": 25.0, "bendAngle": 90.0, "edgeIndex": 0.0
        });
        for (key, value) in overrides.as_object().expect("object") {
            values[key] = value.clone();
        }
        values
    }

    fn run(
        values: &serde_json::Value,
        shape: Option<&Part>,
        profile: Option<SketchOutput>,
    ) -> Result<(Part, Option<Arc<SketchOutput>>), String> {
        run_warned(values, shape, profile).map(|(part, sketch, _)| (part, sketch))
    }

    fn run_warned(
        values: &serde_json::Value,
        shape: Option<&Part>,
        profile: Option<SketchOutput>,
    ) -> Result<(Part, Option<Arc<SketchOutput>>, Vec<String>), String> {
        let mut ctx = TestSheetMetalEval {
            shape: shape.cloned().map(Arc::new),
            profile: profile.map(Arc::new),
            published_sketch: None,
            warnings: Vec::new(),
        };
        let part =
            SheetMetalNode.evaluate(NodeView::new("sm", "sheetmetal", values, false), &mut ctx)?;
        Ok((part, ctx.published_sketch, ctx.warnings))
    }

    fn plate() -> Part {
        Part::from_brep(crate::scx_test_box([0.0; 3], [60.0, 40.0, 2.0]))
    }

    fn flange(base: &Part, overrides: serde_json::Value) -> Result<Part, String> {
        run(&settings("flange", overrides), Some(base), None).map(|(part, _)| part)
    }

    fn only_body(part: &Part) -> SolidBody {
        let mut bodies = part.realized_bodies().expect("bodies");
        assert_eq!(bodies.len(), 1, "expected one body");
        let body = bodies.remove(0);
        body.prove().expect("a valid closed solid");
        assert_eq!(body.brep().regions().filter(|r| r.is_solid()).count(), 1, "one solid region");
        body
    }

    fn cut(part: &Part, tool: Brep) -> Part {
        let body = only_body(part);
        let done = nodecraft_layers::boolean_breps_ops(body.brep(), &tool, BooleanOp::Subtract)
            .expect("cut")
            .expect("something left");
        Part::from_brep(done)
    }

    fn rod(origin: [f64; 3], axis: Vec3, radius: f64, length: f64) -> Brep {
        let hint = if axis == Vec3::X { Vec3::Y } else { Vec3::X };
        let frame = Frame::new(Point3::from_array(origin), axis, hint).expect("rod frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(length), cx)
        });
        Brep::new(made.expect("rod").body)
    }

    /// `part` with its -X side cut away at 30° from upright.
    fn slanted(part: &Part) -> Part {
        let mut tool =
            Part::from_brep(crate::scx_test_box([-20.0, -5.0, -20.0], [20.0, 80.0, 40.0]));
        tool.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [5.0, 0.0, 0.0],
            rotation: [0.0, 30.0, 0.0],
        });
        cut(part, only_body(&tool).brep().clone())
    }

    fn cylinder_radii(body: &SolidBody) -> Vec<f64> {
        let mut radii: Vec<f64> = body
            .brep()
            .faces()
            .filter_map(|face| match face.surface() {
                Surface::Cylinder(c) => Some(c.radius().mm()),
                _ => None,
            })
            .collect();
        radii.sort_by(f64::total_cmp);
        radii
    }

    fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: expected {expected}, got {actual}"
        );
    }

    /// Volume of the bend and the flange plate a flange adds: the sector between the two
    /// concentric cylinders, and the straight plate beyond it.
    fn added_volume(angle_deg: f64, radius: f64, width: f64) -> f64 {
        let (t, length) = (2.0, 25.0);
        let sector = angle_deg.to_radians() / 2.0 * ((radius + t).powi(2) - radius.powi(2));
        (sector + length * t) * width
    }

    struct FlatCase {
        width: f64,
        height: f64,
        allowance: f64,
        volume: f64,
        lo: [f64; 3],
        sketch: Arc<SketchOutput>,
        part: Part,
    }

    /// Unfold `part`, checking that the report, its data ports, the published sketch and the
    /// blank all describe one outline.
    fn unfold(part: &Part, overrides: serde_json::Value) -> Result<FlatCase, String> {
        let values = settings("flat", overrides);
        let report = analyze_sheet_metal(&values, Some(part), None);
        let (flat, sketch) = match run(&values, Some(part), None) {
            Ok(done) => done,
            Err(error) => {
                assert_eq!(report.expect_err("the report refuses too"), error);
                return Err(error);
            }
        };
        let (report, sketch) = (report?, sketch.expect("published sketch"));
        let (width, height) = (report.flat_width.expect("w"), report.flat_height.expect("h"));
        assert_eq!(
            report.data_outputs().get("flat"),
            Some(&DataValue::List(vec![DataValue::Number(width), DataValue::Number(height)]))
        );
        assert_eq!(
            report.data_outputs().get("bendAllowance"),
            Some(&DataValue::Number(report.bend_allowance))
        );
        let body = only_body(&flat);
        let (lo, hi) = body.brep().bounds().expect("blank bounds");
        close(hi[0] - lo[0], width, BOX, "blank against report width");
        close(hi[1] - lo[1], height, BOX, "blank against report height");
        close(hi[2] - lo[2], 2.0, BOX, "blank thickness");
        let volume = part_volume(&flat);
        assert_eq!(sketch.profiles.len(), 1, "one closed outline");
        close(sketch.profiles[0].area * 2.0, volume, volume * 1.0e-3, "sketch against blank");
        Ok(FlatCase {
            width,
            height,
            allowance: report.bend_allowance,
            volume,
            lo,
            sketch,
            part: flat,
        })
    }

    fn circles(sketch: &SketchOutput) -> Vec<[f64; 3]> {
        sketch
            .sketch
            .curves
            .iter()
            .filter_map(|curve| match curve.kind {
                crate::sketch::CurveKind::Circle { c, r } => {
                    let centre = sketch.sketch.point(c).expect("centre");
                    Some([centre.x, centre.y, r])
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn flange_is_one_solid_with_a_concentric_tangent_bend() {
        let part = flange(&plate(), serde_json::json!({})).expect("flange");
        let body = only_body(&part);
        // 4800 + 2000 + (π/4)(4² − 2²)·40 = 7176.991
        let expected = 4_800.0 + 2_000.0 + PI / 4.0 * (16.0 - 4.0) * 40.0;
        close(part_volume(&part), expected, 1.0e-3, "volume");
        assert_eq!(cylinder_radii(&body), vec![2.0, 4.0]);
        let axes: Vec<_> = body
            .brep()
            .faces()
            .filter_map(|face| match face.surface() {
                Surface::Cylinder(c) => Some(c.frame().origin()),
                _ => None,
            })
            .collect();
        for axis in &axes {
            close(axis.x, 60.0, 1.0e-9, "bend axis x");
            close(axis.z, 4.0, 1.0e-9, "bend axis z");
        }
        let (lo, hi) = body.brep().bounds().expect("bounds");
        for (got, want) in lo.iter().chain(&hi).zip([0.0, 0.0, 0.0, 64.0, 40.0, 29.0]) {
            close(*got, want, BOX, "bounds");
        }
        // Plate top, bottom and far end; flange inside, outside and tip; two bend skins; and
        // each long side at most as three faces: no internal wall is left behind.
        assert!(body.brep().faces().count() <= 14, "{} faces", body.brep().faces().count());
    }

    #[test]
    fn flange_follows_each_edge_index() {
        for (edge, width, lo, hi) in [
            (0.0, 40.0, [0.0, 0.0], [64.0, 40.0]),
            (1.0, 40.0, [-4.0, 0.0], [60.0, 40.0]),
            (2.0, 60.0, [0.0, 0.0], [60.0, 44.0]),
            (3.0, 60.0, [0.0, -4.0], [60.0, 40.0]),
        ] {
            let part = flange(&plate(), serde_json::json!({ "edgeIndex": edge })).expect("flange");
            let body = only_body(&part);
            assert_eq!(cylinder_radii(&body), vec![2.0, 4.0], "edge {edge}");
            close(part_volume(&part), 4_800.0 + added_volume(90.0, 2.0, width), 1.0e-3, "volume");
            let (blo, bhi) = body.brep().bounds().expect("bounds");
            for axis in 0..2 {
                close(blo[axis], lo[axis], BOX, "low bound");
                close(bhi[axis], hi[axis], BOX, "high bound");
            }
            close(bhi[2], 29.0, BOX, "height");
        }
    }

    #[test]
    fn flange_makes_any_angle_up_to_a_folded_back_hem() {
        for angle in [15.0_f64, 45.0, 90.0, 135.0, 180.0] {
            let part = flange(&plate(), serde_json::json!({ "bendAngle": angle })).expect("flange");
            let body = only_body(&part);
            assert_eq!(cylinder_radii(&body), vec![2.0, 4.0], "{angle}°");
            close(part_volume(&part), 4_800.0 + added_volume(angle, 2.0, 40.0), 1.0e-3, "volume");
            let (sin, cos) = angle.to_radians().sin_cos();
            // The highest point is the tip's inner or outer corner, or a hem's outer skin.
            let tip = |r: f64| 4.0 - r * cos + 25.0 * sin;
            let (_, hi) = body.brep().bounds().expect("bounds");
            close(hi[2], tip(2.0).max(tip(4.0)), BOX, "height");
            let flat = unfold(&part, serde_json::json!({})).expect("unfold");
            close(flat.width, 85.0 + angle.to_radians() * 2.8, 1.0e-6, "flat length");
        }
    }

    #[test]
    fn flange_with_no_inside_radius_keeps_a_sharp_inner_corner() {
        let part = flange(&plate(), serde_json::json!({ "bendRadius": 0.0 })).expect("flange");
        let body = only_body(&part);
        assert_eq!(cylinder_radii(&body), vec![2.0]);
        close(part_volume(&part), 4_800.0 + added_volume(90.0, 0.0, 40.0), 1.0e-3, "volume");
        let flat = unfold(&part, serde_json::json!({ "bendRadius": 0.0 })).expect("unfold");
        // 85 + (π/2)(0 + 0.4·2)
        close(flat.width, 85.0 + PI / 2.0 * 0.8, 1.0e-6, "flat length");
        let bare = unfold(&plate(), serde_json::json!({ "bendRadius": 0.0 })).expect("bare");
        close(bare.width, flat.width, 1.0e-6, "bare plate against flanged part");
    }

    #[test]
    fn flat_length_is_the_same_from_the_plate_and_from_the_flanged_part() {
        // 60 + 25 + (π/2)(2 + 0.4·2) = 89.398
        let length = 85.0 + PI / 2.0 * 2.8;
        let sides = [(0.0, false), (1.0, false), (2.0, true), (3.0, true)];
        for ((edge, across), angle) in
            sides.into_iter().flat_map(|side| [90.0, -90.0].map(|angle| (side, angle)))
        {
            let overrides = serde_json::json!({ "edgeIndex": edge, "bendAngle": angle });
            let flanged = flange(&plate(), overrides.clone()).expect("flange");
            for part in [flanged, plate()] {
                let flat = unfold(&part, overrides.clone()).expect("unfold");
                let (long, short, straight, held) = if across {
                    (flat.height, flat.width, 65.0, 60.0)
                } else {
                    (flat.width, flat.height, 85.0, 40.0)
                };
                close(long, straight + PI / 2.0 * 2.8, 1.0e-6, "flat length");
                close(short, held, 1.0e-6, "flat width");
                close(flat.allowance, PI / 2.0 * 2.8, 1.0e-9, "allowance");
                close(flat.volume, long * short * 2.0, 1.0e-3, "blank volume");
                assert_eq!(flat.sketch.sketch.curves.len(), 4, "a rectangle");
                // The plate stays where it was; the blank grows past the chosen side.
                let grown = long - (straight - 25.0);
                let low = match edge as usize {
                    1 => [-grown, 0.0],
                    3 => [0.0, -grown],
                    _ => [0.0, 0.0],
                };
                close(flat.lo[0], low[0], BOX, "blank x");
                close(flat.lo[1], low[1], BOX, "blank y");
            }
        }
        close(length, 89.398, 1.0e-3, "the worked example");
    }

    #[test]
    fn flat_length_comes_from_the_part_not_from_the_node_fields() {
        let bend =
            serde_json::json!({ "bendAngle": 45.0, "bendRadius": 3.0, "flangeLength": 10.0 });
        let part = flange(&plate(), bend).expect("flange");
        // The unfolding node still says 90°, radius 2, length 25.
        let flat = unfold(&part, serde_json::json!({})).expect("unfold");
        let allowance = PI / 4.0 * (3.0 + 0.8);
        close(flat.width, 70.0 + allowance, 1.0e-6, "flat length");
        close(flat.allowance, allowance, 1.0e-9, "allowance");
    }

    #[test]
    fn flat_keeps_holes_and_cut_outs() {
        let drilled = cut(&plate(), rod([20.0, 15.0, -1.0], Vec3::Z, 5.0, 4.0));
        let notched = cut(&drilled, crate::scx_test_box([0.0, 30.0, -1.0], [12.0, 20.0, 4.0]));
        let flanged = flange(&notched, serde_json::json!({})).expect("flange");
        close(
            part_volume(&flanged),
            4_800.0 - PI * 25.0 * 2.0 - 12.0 * 10.0 * 2.0 + added_volume(90.0, 2.0, 40.0),
            1.0e-3,
            "flanged volume",
        );
        // A second hole through the upright flange: 10 mm above where the flange turns straight.
        let through = cut(&flanged, rod([58.0, 25.0, 14.0], Vec3::X, 3.0, 10.0));
        let area = (85.0 + PI / 2.0 * 2.8) * 40.0 - PI * 25.0 - 120.0;
        for (part, holes) in [(&notched, 1), (&flanged, 1), (&through, 2)] {
            let flat = unfold(part, serde_json::json!({})).expect("unfold");
            let blank = if holes == 2 { area - PI * 9.0 } else { area };
            close(flat.volume, blank * 2.0, 1.0e-3, "blank volume");
            let mut found = circles(&flat.sketch);
            found.sort_by(|a, b| a[0].total_cmp(&b[0]));
            assert_eq!(found.len(), holes, "{found:?}");
            let expected = [[20.0, 15.0, 5.0], [70.0 + PI / 2.0 * 2.8, 25.0, 3.0]];
            for (got, want) in found.iter().zip(expected) {
                for (g, w) in got.iter().zip(want) {
                    close(*g, w, 1.0e-6, "hole");
                }
            }
            // Outline: a rectangle with one corner stepped out.
            assert_eq!(flat.sketch.sketch.curves.len(), 6 + holes);
        }
    }

    #[test]
    fn chained_flanges_unfold_as_one_blank() {
        let allowance = PI / 2.0 * 2.8;
        let one = flange(&plate(), serde_json::json!({})).expect("+X");
        let channel = flange(&one, serde_json::json!({ "edgeIndex": 1.0 })).expect("-X");
        only_body(&channel);
        close(part_volume(&channel), 4_800.0 + 2.0 * added_volume(90.0, 2.0, 40.0), 1.0e-3, "U");
        let flat = unfold(&channel, serde_json::json!({})).expect("unfold U");
        close(flat.width, 110.0 + 2.0 * allowance, 1.0e-6, "U flat length");
        close(flat.allowance, 2.0 * allowance, 1.0e-9, "both bends");
        close(flat.lo[0], -25.0 - allowance, BOX, "the plate stays in place");

        let pan = [2.0, 3.0].into_iter().fold(channel, |part, edge| {
            flange(&part, serde_json::json!({ "edgeIndex": edge })).expect("pan side")
        });
        only_body(&pan);
        let volume =
            4_800.0 + 2.0 * added_volume(90.0, 2.0, 40.0) + 2.0 * added_volume(90.0, 2.0, 60.0);
        close(part_volume(&pan), volume, 1.0e-3, "pan");
        let flat = unfold(&pan, serde_json::json!({})).expect("unfold pan");
        close(flat.width, 110.0 + 2.0 * allowance, 1.0e-6, "pan width");
        close(flat.height, 90.0 + 2.0 * allowance, 1.0e-6, "pan height");
        // A cross: the corners between the flanges are open.
        let area = 2_400.0 + 2.0 * (25.0 + allowance) * (40.0 + 60.0);
        close(flat.volume, area * 2.0, 1.0e-3, "pan blank");
        assert_eq!(flat.sketch.sketch.curves.len(), 12);
    }

    /// One bend up and one down: each neutral line is measured from its own inside, which is
    /// one skin at the first bend and the other skin at the second.
    #[test]
    fn a_step_bent_up_and_down_unfolds_to_the_same_length_as_a_channel() {
        let mut up = flange(&plate(), serde_json::json!({})).expect("up");
        up.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [0.0, 40.0, 2.0],
            rotation: [180.0, 0.0, 0.0],
        });
        let step = flange(&up, serde_json::json!({ "edgeIndex": 1.0 })).expect("down");
        let (lo, hi) = only_body(&step).brep().bounds().expect("bounds");
        close(lo[2], -27.0, BOX, "one flange hangs");
        close(hi[2], 29.0, BOX, "the other stands");
        let flat = unfold(&step, serde_json::json!({})).expect("unfold");
        close(flat.width, 110.0 + PI * 2.8, 1.0e-6, "flat length");
        close(flat.height, 40.0, 1.0e-6, "flat width");
    }

    #[test]
    fn a_placed_part_unfolds_in_any_orientation() {
        let mut part = flange(&plate(), serde_json::json!({})).expect("flange");
        part.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [7.0, -3.0, 11.0],
            rotation: [35.0, 20.0, 50.0],
        });
        let flat = unfold(&part, serde_json::json!({})).expect("unfold");
        let (long, short) = (flat.width.max(flat.height), flat.width.min(flat.height));
        close(long, 85.0 + PI / 2.0 * 2.8, 1.0e-6, "flat length");
        close(short, 40.0, 1.0e-6, "flat width");
    }

    #[test]
    fn flange_refuses_what_it_cannot_bend() {
        let refuse = |part: &Part, overrides: serde_json::Value, needle: &str| {
            let error = flange(part, overrides.clone()).expect_err("must refuse");
            assert!(error.contains(needle), "{overrides}: {error}");
        };
        let disc = Part::from_brep(rod([0.0; 3], Vec3::Z, 30.0, 2.0));
        refuse(&disc, serde_json::json!({}), "straight");
        for angle in [0.0, 181.0, -181.0, 300.0] {
            refuse(&plate(), serde_json::json!({ "bendAngle": angle }), "bendAngle");
        }
        // With no inside radius a 180° fold would lie in the plate itself.
        for angle in [180.0, -180.0] {
            let folded = serde_json::json!({ "bendAngle": angle, "bendRadius": 0.0 });
            refuse(&plate(), folded, "bendRadius");
        }
        // The wired plate is not the thickness the node says.
        refuse(&plate(), serde_json::json!({ "thickness": 1.5 }), "2 mm");
        let block = Part::from_brep(crate::scx_test_box([0.0; 3], [60.0, 40.0, 20.0]));
        refuse(&block, serde_json::json!({}), "20 mm");
        let one = flange(&plate(), serde_json::json!({})).expect("first flange");
        refuse(&one, serde_json::json!({}), "already");
        let sharp = flange(&plate(), serde_json::json!({ "bendRadius": 0.0 })).expect("sharp");
        refuse(&sharp, serde_json::json!({}), "already");
        let mut hanging = one.clone();
        hanging.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [0.0; 3],
            rotation: [180.0, 0.0, 0.0],
        });
        refuse(&hanging, serde_json::json!({}), "already");
        refuse(&slanted(&plate()), serde_json::json!({ "edgeIndex": 1.0 }), "square");
        // A plate turned in its plane has corners, not edges, facing X and Y.
        let mut turned = plate();
        turned.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [0.0; 3],
            rotation: [0.0, 0.0, 30.0],
        });
        refuse(&turned, serde_json::json!({}), "straight");
        let mut upright = plate();
        upright.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [0.0; 3],
            rotation: [90.0, 0.0, 0.0],
        });
        refuse(&upright, serde_json::json!({}), "XY");
        // Two flanges leaning in over one corner of the plate run into each other, above it or
        // below it.
        for angle in [135.0, -135.0] {
            let lean = serde_json::json!({ "bendAngle": angle });
            let leaning = flange(&plate(), lean).expect("leaning flange");
            refuse(&leaning, serde_json::json!({ "bendAngle": -angle }), "already");
            let clash = serde_json::json!({ "bendAngle": angle, "edgeIndex": 2.0 });
            refuse(&leaning, clash, "runs into");
        }
    }

    #[test]
    fn flat_refuses_what_it_cannot_unfold() {
        let refuse = |part: &Part, needle: &str| {
            let error = unfold(part, serde_json::json!({})).err().expect("must refuse");
            assert!(error.contains(needle), "{error}");
        };
        let flanged = flange(&plate(), serde_json::json!({})).expect("flange");
        // A boss on a bent part has no place in a flat blank.
        let boss = rod([20.0, 20.0, 2.0], Vec3::Z, 4.0, 6.0);
        let body = only_body(&flanged);
        let bossed = nodecraft_layers::boolean_breps_ops(body.brep(), &boss, BooleanOp::Union)
            .expect("boss")
            .expect("body");
        refuse(&Part::from_brep(bossed), "sheet");
        let bar = Part::from_brep(crate::scx_test_box([0.0; 3], [60.0, 40.0, 30.0]));
        refuse(&bar, "sheet");
        let disc = Part::from_brep(rod([0.0; 3], Vec3::Z, 30.0, 2.0));
        refuse(&disc, "straight");
        let solid_rod = Part::from_brep(rod([0.0; 3], Vec3::Z, 20.0, 30.0));
        refuse(&solid_rod, "sheet");
        // A slanted side has no one outline: the two skins are not the same size.
        refuse(&slanted(&plate()), "square");
        refuse(&slanted(&flanged), "square");
        // Two outlines that cross are not a blank that can be cut.
        let square = |at: f64| {
            let p = |x: f64, y: f64| Point2::new(at + x, y);
            let corners = [p(0.0, 0.0), p(10.0, 0.0), p(10.0, 10.0), p(0.0, 10.0)];
            (0..4)
                .map(|i| Trace::Line { start: corners[i], end: corners[(i + 1) % 4] })
                .collect::<Vec<_>>()
        };
        let error = Blank::new(vec![square(0.0), square(5.0)], None).err().expect("must refuse");
        assert!(error.contains("over itself"), "{error}");
    }

    #[test]
    fn flat_from_a_profile_adds_the_described_flange() {
        let values = settings("flat", serde_json::json!({}));
        let report = analyze_sheet_metal(&values, None, Some(&rect_sketch(60.0, 40.0)));
        close(report.expect("report").flat_width.expect("w"), 89.398, 1.0e-3, "flat length");
        let (part, sketch) =
            run(&values, None, Some(rect_sketch(60.0, 40.0))).expect("flat from a profile");
        close(part_volume(&part), (85.0 + PI / 2.0 * 2.8) * 80.0, 1.0e-3, "blank");
        assert!(sketch.is_some());
    }

    #[test]
    fn identity_travels_through_the_flange_and_the_blank() {
        let mut base = plate();
        let painted = base.bodies[0].body.brep().with_uniform_color([0.1, 0.2, 0.3]);
        base.bodies[0].body = SolidBody::new(painted);
        base.bodies[0].name = Some("Bracket".to_owned());
        base.bodies[0].color = Some([0.1, 0.2, 0.3]);
        base.bodies[0].material = Some([0.3, 1.0]);
        base.bodies[0].stamp_node("box");
        let part = flange(&base, serde_json::json!({})).expect("flange");
        let flat = unfold(&part, serde_json::json!({})).expect("unfold").part;
        for (body, name) in
            [(&part.bodies[0], "Bracket"), (&flat.bodies[0], "Sheet Metal Flat Pattern")]
        {
            assert_eq!(body.name.as_deref(), Some(name));
            assert_eq!(body.color, Some([0.1, 0.2, 0.3]));
            assert_eq!(body.material, Some([0.3, 1.0]));
            assert_eq!(body.provenance, vec!["box".to_owned()]);
            let faces = body.body.brep().faces().count();
            assert_eq!(body.body.brep().face_colors().len(), faces, "every face painted");
        }
        // Faces of the plate keep their maker; the bend and the flange are this node's.
        let origins = &part.bodies[0].face_origins;
        assert_eq!(origins.len(), part.bodies[0].body.brep().faces().count());
        for (face, origin) in part.bodies[0].body.brep().faces().zip(origins) {
            if matches!(face.surface(), Surface::Cylinder(_)) {
                assert_eq!(origin.as_deref(), Some("sm"));
            }
        }
        assert!(origins.iter().any(|origin| origin.as_deref() == Some("box")));
    }

    #[test]
    fn a_wired_chain_bends_and_unfolds() {
        let node = |id: &str, mode: &str, edge: f64| {
            let values = settings(mode, serde_json::json!({ "edgeIndex": edge }));
            serde_json::json!({
                "id": id, "type": "sheetmetal", "values": values, "cache": {"key": id}
            })
        };
        let request: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["flat"], "meshTargets": [],
            "nodes": [
                {"id": "s", "type": "sketch", "cache": {"key": "s"},
                 "values": {"sketch": serde_json::to_value(&rect_sketch(60.0, 40.0).sketch).unwrap()}},
                node("base", "base", 0.0), node("right", "flange", 0.0),
                node("left", "flange", 1.0), node("flat", "flat", 0.0)
            ],
            "connections": [
                {"from": "s", "to": "base", "in": "profile", "out": "sketch"},
                {"from": "base", "to": "right", "in": "shape", "out": "shape"},
                {"from": "right", "to": "left", "in": "shape", "out": "shape"},
                {"from": "left", "to": "flat", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("request");
        let output = crate::evaluate_exact(request, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("flat").expect("flat part");
        assert_eq!(part.bodies.len(), 1);
        let (lo, hi) = part.bodies[0].brep.bounds().expect("bounds");
        close(hi[0] - lo[0], 110.0 + PI * 2.8, BOX, "flat length");
        assert_eq!(part.bodies[0].provenance, ["s", "base", "right", "left", "flat"]);
    }

    /// The section of a 30 × 20 tube with rounded corners, inside radius 2, in 2 mm sheet,
    /// `inset` in from its outside; open tubes have a slit `slit` wide in the middle of the base.
    fn square_tube(slit: f64) -> Part {
        let ring = |inset: f64| -> Vec<Segment> {
            let (x, y, r) = (15.0 - inset, 10.0 - inset, 4.0 - inset);
            let p = |a: f64, b: f64| Point2::new(a, b);
            let corner = |cx: f64, cy: f64, from: (f64, f64), to: (f64, f64)| {
                Segment::arc(p(cx, cy), p(from.0, from.1), p(to.0, to.1), Sense::Forward)
            };
            vec![
                Segment::line(p(r - x, -y), p(x - r, -y)),
                corner(x - r, r - y, (x - r, -y), (x, r - y)),
                Segment::line(p(x, r - y), p(x, y - r)),
                corner(x - r, y - r, (x, y - r), (x - r, y)),
                Segment::line(p(x - r, y), p(r - x, y)),
                corner(r - x, y - r, (r - x, y), (-x, y - r)),
                Segment::line(p(-x, y - r), p(-x, r - y)),
                corner(r - x, r - y, (-x, r - y), (r - x, -y)),
            ]
        };
        let resolution = nodecraft_solidcore::default_document().resolution();
        let region = Region::new_collapsing(ring(0.0), vec![ring(2.0)], resolution).expect("ring");
        let span = scx_make::Span::new(Length::from_mm(0.0), Length::from_mm(50.0));
        let made =
            nodecraft_solidcore::with_cx(|cx| scx_make::extrude(&region, &Frame::WORLD, span, cx));
        let tube = Part::from_brep(Brep::new(made.expect("tube").body));
        if slit == 0.0 {
            return tube;
        }
        cut(&tube, crate::scx_test_box([-slit / 2.0, -11.0, -1.0], [slit, 4.0, 52.0]))
    }

    #[test]
    fn a_closed_section_needs_a_seam_to_unfold() {
        let error = unfold(&square_tube(0.0), serde_json::json!({})).err().expect("no seam");
        assert!(error.contains("seam"), "{error}");
        // Straights 22 and 12 between the corners, the slit out of one of them.
        let flat = unfold(&square_tube(1.0), serde_json::json!({})).expect("slit tube");
        let around = 2.0 * (22.0 + 12.0) - 1.0 + 4.0 * PI / 2.0 * 2.8;
        close(flat.width.max(flat.height), around, 1.0e-6, "flat length");
        close(flat.width.min(flat.height), 50.0, 1.0e-6, "flat width");
        close(flat.allowance, 4.0 * PI / 2.0 * 2.8, 1.0e-9, "four corners");
    }

    #[test]
    fn several_bodies_unfold_to_blanks_side_by_side() {
        let mut two = flange(&plate(), serde_json::json!({})).expect("flange");
        let mut stacked = two.bodies[0].clone();
        stacked.push_transform(crate::BodyTransform::Place {
            offset: [10.0, 5.0, 100.0],
            rotation: [0.0; 3],
        });
        stacked.name = Some("Second".to_owned());
        two.bodies.push(stacked);
        let values = settings("flat", serde_json::json!({}));
        let (part, sketch) = run(&values, Some(&two), None).expect("flat");
        assert_eq!(part.bodies.len(), 2, "one blank per body");
        assert_eq!(sketch.expect("sketch").profiles.len(), 2);
        let bounds: Vec<_> =
            part.realized_bodies().unwrap().iter().map(|b| b.brep().bounds().unwrap()).collect();
        assert!(bounds[1].0[0] > bounds[0].1[0], "blanks apart: {bounds:?}");
        close(part_volume(&part), 2.0 * (85.0 + PI / 2.0 * 2.8) * 80.0, 1.0e-3, "blanks");
    }

    #[test]
    fn a_bent_surface_unfolds_at_the_depth_of_its_k_factor() {
        // An open sheet: 30 flat, a 90° bend of radius 10, 20 flat, 50 wide.
        let p = |x: f64, y: f64| Point2::new(x, y);
        let path = vec![
            Segment::line(p(0.0, 0.0), p(30.0, 0.0)),
            Segment::arc(p(30.0, 10.0), p(30.0, 0.0), p(40.0, 10.0), Sense::Forward),
            Segment::line(p(40.0, 10.0), p(40.0, 30.0)),
        ];
        let resolution = nodecraft_solidcore::default_document().resolution();
        let path = nodecraft_solidcore::scx_planar::Polycurve::new(path, resolution).expect("path");
        let span = scx_make::Span::new(Length::from_mm(0.0), Length::from_mm(50.0));
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::extrude_sheet(&path, &Frame::WORLD, span, cx)
        });
        let part = Part::from_brep(Brep::new(made.expect("bent sheet").body));
        let flat = unfold(&part, serde_json::json!({})).expect("unfold");
        close(flat.width.min(flat.height), 50.0, 1.0e-6, "flat width");
        let long = flat.width.max(flat.height);
        close(long, 50.0 + flat.allowance, 1.0e-6, "straights and allowance");
        let radius = flat.allowance / (PI / 2.0);
        assert!([9.2, 10.8].iter().any(|r| (radius - r).abs() < 1.0e-6), "neutral at {radius}");
    }

    #[test]
    fn a_rounded_cut_out_stays_an_arc() {
        // A quarter circle out of one corner of the plate, seen from either side of the sheet.
        let bitten = cut(&plate(), rod([0.0, 40.0, -1.0], Vec3::Z, 8.0, 4.0));
        let part = flange(&bitten, serde_json::json!({})).expect("flange");
        let mut turned = part.clone();
        turned.bodies[0].push_transform(crate::BodyTransform::Place {
            offset: [0.0; 3],
            rotation: [180.0, 0.0, 0.0],
        });
        for part in [part, turned] {
            let flat = unfold(&part, serde_json::json!({})).expect("unfold");
            let area = (85.0 + PI / 2.0 * 2.8) * 40.0 - PI * 16.0;
            close(flat.volume, area * 2.0, 1.0e-3, "blank volume");
            let curves = &flat.sketch.sketch.curves;
            assert_eq!(curves.len(), 5);
            let arcs = curves
                .iter()
                .filter(|curve| matches!(curve.kind, crate::sketch::CurveKind::Arc { .. }));
            assert_eq!(arcs.count(), 1);
        }
    }

    #[test]
    fn a_hole_through_the_bend_is_unrolled_with_it() {
        // Radius 1, straight through the middle of the bend toward its axis.
        let part = flange(&plate(), serde_json::json!({})).expect("flange");
        let way = Vec3::new(0.5_f64.sqrt(), 0.0, -(0.5_f64.sqrt()));
        let drilled = cut(&part, rod([60.0, 20.0, 4.0], way, 1.0, 10.0));
        let flat = unfold(&drilled, serde_json::json!({})).expect("unfold");
        let profile = &flat.sketch.profiles[0];
        assert_eq!(profile.region.holes.len(), 1);
        // On the outside (radius 4) the hole reaches asin(√(1 − y²)/4) either way round the
        // bend; the neutral line lies at radius 2.8.
        let steps = 20_000;
        let hole: f64 = (0..steps)
            .map(|i| -1.0 + 2.0 * (f64::from(i) + 0.5) / f64::from(steps))
            .map(|y| 2.0 * 2.8 * ((1.0 - y * y).sqrt() / 4.0).asin() * 2.0 / f64::from(steps))
            .sum();
        let area = (85.0 + PI / 2.0 * 2.8) * 40.0 - hole;
        close(flat.volume, area * 2.0, 0.02, "blank volume");
        let report =
            analyze_sheet_metal(&settings("flat", serde_json::json!({})), Some(&drilled), None);
        let (lo, hi) = loops_bounds(&report.expect("report").flat_loops[1..]).expect("hole bounds");
        close((lo[0] + hi[0]) / 2.0, 60.0 + PI / 4.0 * 2.8, 1.0e-3, "middle of the bend");
        close((lo[1] + hi[1]) / 2.0, 20.0, 1.0e-3, "middle of the plate");
    }

    #[test]
    fn a_negative_angle_bends_the_flange_down() {
        for (edge, width) in [(0.0, 40.0), (1.0, 40.0), (2.0, 60.0), (3.0, 60.0)] {
            for angle in [-45.0_f64, -90.0, -135.0, -180.0] {
                let at = |angle: f64| {
                    let bend = serde_json::json!({ "bendAngle": angle, "edgeIndex": edge });
                    flange(&plate(), bend).expect("flange")
                };
                let part = at(angle);
                let body = only_body(&part);
                assert_eq!(cylinder_radii(&body), vec![2.0, 4.0], "edge {edge}, {angle}°");
                let volume = 4_800.0 + added_volume(-angle, 2.0, width);
                close(part_volume(&part), volume, 1.0e-3, "volume");
                // The same bend as the positive angle, mirrored through the plate's middle
                // (z = 1): as far out, and as far below the plate as the other is above it.
                let (lo, hi) = body.brep().bounds().expect("bounds");
                let (up_lo, up_hi) = only_body(&at(-angle)).brep().bounds().expect("bounds");
                for axis in 0..2 {
                    close(lo[axis], up_lo[axis], BOX, "low side");
                    close(hi[axis], up_hi[axis], BOX, "high side");
                }
                close(hi[2], 2.0, BOX, "nothing above the plate");
                close(lo[2], 2.0 - up_hi[2], BOX, "depth");
                if angle == -90.0 {
                    close(lo[2], -27.0, BOX, "tip");
                }
            }
        }
        let sharp = serde_json::json!({ "bendAngle": -90.0, "bendRadius": 0.0 });
        let part = flange(&plate(), sharp).expect("sharp");
        assert_eq!(cylinder_radii(&only_body(&part)), vec![2.0]);
        close(part_volume(&part), 4_800.0 + added_volume(90.0, 0.0, 40.0), 1.0e-3, "volume");
    }

    #[test]
    fn an_up_flange_and_a_down_flange_unfold_as_one_blank() {
        for (up, down) in [(90.0_f64, -90.0_f64), (45.0, -90.0), (-45.0, 45.0)] {
            let one = flange(&plate(), serde_json::json!({ "bendAngle": up })).expect("+X");
            let bend = serde_json::json!({ "bendAngle": down, "edgeIndex": 1.0 });
            let step = flange(&one, bend).expect("-X");
            only_body(&step);
            let volume =
                4_800.0 + added_volume(up.abs(), 2.0, 40.0) + added_volume(down.abs(), 2.0, 40.0);
            close(part_volume(&step), volume, 1.0e-3, "volume");
            let (lo, hi) = only_body(&step).brep().bounds().expect("bounds");
            assert!(lo[2] < -15.0 && hi[2] > 17.0, "one up, one down: {lo:?} {hi:?}");
            let flat = unfold(&step, serde_json::json!({})).expect("unfold");
            let allowance = (up.abs() + down.abs()).to_radians() * 2.8;
            close(flat.allowance, allowance, 1.0e-9, "both bends");
            close(flat.width, 110.0 + allowance, 1.0e-6, "flat length");
            close(flat.height, 40.0, 1.0e-6, "flat width");
            close(flat.lo[0], -25.0 - down.abs().to_radians() * 2.8, BOX, "the plate stays");
            assert_eq!(flat.sketch.sketch.curves.len(), 4, "a rectangle");
        }
    }

    /// A plate that can be bent and three bodies that cannot: one set further in, one of
    /// another thickness and one that is no plate at all, which has no name.
    fn mixed_bodies() -> Part {
        let named = |brep: Brep, name: Option<&str>| {
            let mut body = Part::from_brep(brep).bodies.remove(0);
            body.name = name.map(str::to_owned);
            body
        };
        let bodies = vec![
            named(crate::scx_test_box([0.0; 3], [60.0, 40.0, 2.0]), Some("Plate")),
            named(crate::scx_test_box([0.0, 0.0, 50.0], [30.0, 40.0, 2.0]), Some("Shelf")),
            named(crate::scx_test_box([0.0, 80.0, 0.0], [90.0, 40.0, 5.0]), Some("Block")),
            named(rod([20.0, 20.0, 80.0], Vec3::X, 3.0, 10.0), None),
        ];
        Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None }
    }

    #[test]
    fn bodies_left_unbent_are_named_in_one_warning() {
        let bodies = mixed_bodies();
        let values = settings("flange", serde_json::json!({}));
        let (part, _, warnings) = run_warned(&values, Some(&bodies), None).expect("flange");
        let volumes: Vec<f64> = part
            .bodies
            .iter()
            .map(|body| {
                part_volume(&Part {
                    bodies: vec![body.clone()],
                    sketches: Vec::new(),
                    datums: Vec::new(),
                    physics: None,
                    optics: None,
                })
            })
            .collect();
        let bent = 4_800.0 + added_volume(90.0, 2.0, 40.0);
        for (got, want) in volumes.iter().zip([bent, 2_400.0, 18_000.0, PI * 90.0]) {
            close(*got, want, 1.0e-3, "volume");
        }
        let [warning] = &warnings[..] else { panic!("one warning: {warnings:?}") };
        assert_eq!(
            warning,
            "Sheet Metal: 3 of 4 bodies left without a flange: \
             Body 2 \"Shelf\" (its +X side lies 30 mm further in than the one bent), \
             Body 3 \"Block\" (it has no flat plate 2 mm thick lying parallel to the XY plane; \
             it measures 5 mm there), \
             Body 4 (it has no flat plate 2 mm thick lying parallel to the XY plane)."
        );

        // The flat pattern of bare plates bends the same ones, and says the same.
        let mut plates = bodies.clone();
        plates.bodies.truncate(2);
        for mode in ["flange", "flat"] {
            let values = settings(mode, serde_json::json!({}));
            let (_, _, warnings) = run_warned(&values, Some(&plates), None).expect(mode);
            let [warning] = &warnings[..] else { panic!("one warning: {warnings:?}") };
            assert!(warning.contains("1 of 2 bodies") && warning.contains("Shelf"), "{warning}");
            let (_, _, warnings) = run_warned(&values, Some(&plate()), None).expect(mode);
            assert!(warnings.is_empty(), "nothing left unbent: {warnings:?}");
        }
        // A part that is already bent is unfolded as it is: nothing was asked to bend.
        let mut done = flange(&plate(), serde_json::json!({})).expect("flange");
        done.bodies.push(plates.bodies[1].clone());
        let values = settings("flat", serde_json::json!({}));
        let (_, _, warnings) = run_warned(&values, Some(&done), None).expect("flat");
        assert!(warnings.is_empty(), "{warnings:?}");
    }

    #[test]
    fn an_unbent_body_warns_on_its_node_in_a_wired_graph() {
        // Two rectangles make two plates; only the first reaches the far +X side.
        let mut two = rect_sketch(60.0, 40.0).sketch;
        let corners = [(0.0, 60.0), (30.0, 60.0), (30.0, 80.0), (0.0, 80.0)]
            .map(|(x, y)| two.add_point(Vec2::new(x, y), None).expect("corner"));
        for i in 0..4 {
            two.add_line_pts(corners[i], corners[(i + 1) % 4], None).expect("side");
        }
        let node = |id: &str, mode: &str, edge: f64| {
            let values =
                settings(mode, serde_json::json!({ "bendAngle": -90.0, "edgeIndex": edge }));
            serde_json::json!({
                "id": id, "type": "sheetmetal", "values": values, "cache": {"key": id}
            })
        };
        let request: nodecraft_protocol::Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["right", "left"], "meshTargets": [],
            "nodes": [
                {"id": "s", "type": "sketch", "cache": {"key": "s"},
                 "values": {"sketch": serde_json::to_value(&two).unwrap()}},
                node("base", "base", 0.0), node("right", "flange", 0.0), node("left", "flange", 1.0)
            ],
            "connections": [
                {"from": "s", "to": "base", "in": "profile", "out": "sketch"},
                {"from": "base", "to": "right", "in": "shape", "out": "shape"},
                {"from": "base", "to": "left", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("request");
        let response = crate::evaluate_exact(request, crate::EngineCache::new(), None).response;
        assert!(response.node_errors.is_empty(), "{:?}", response.node_errors);
        let [warning] = &response.node_warnings["right"][..] else {
            panic!("one warning: {:?}", response.node_warnings)
        };
        assert!(warning.contains("1 of 2 bodies"), "{warning}");
        assert!(warning.contains("Body 2 \"Sheet Metal Base\""), "{warning}");
        // Both plates reach the same -X side: both are bent and there is nothing to say.
        assert!(!response.node_warnings.contains_key("left"), "{:?}", response.node_warnings);
    }
}
