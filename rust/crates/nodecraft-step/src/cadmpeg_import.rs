//! Non-STEP CAD import: FreeCAD `.FCStd`, Rhino `.3dm`, and any other file cadmpeg recognises
//! that is not STEP.
//!
//! cadmpeg detects and decodes the bytes into its neutral model, [`CadIr`]. [`to_model`]
//! copies that model into `scx_cadir::Model` field by field and judges no geometry: a cone
//! stays a cone, and a kind scx does not read becomes `Other` with its name. `scx_cadir::read`
//! then builds the bodies, and [`read`] turns its output into the same [`CadImport`] the STEP
//! path returns. Only this module names cadmpeg; the STEP path never reaches it.

use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;

use cadmpeg_core::decode::{DecodeArena, DecodeContext, DecodePolicy, ResourceLimits, View};
use cadmpeg_ir::codec::{Codec, DecodeFailure, DecodeOptions};
use cadmpeg_ir::document::CadIr;
use cadmpeg_ir::geometry as cg;
use cadmpeg_ir::math::{Point3, Vector3};
use cadmpeg_ir::products::{Occurrence, ProductDefinition, Storage};
use cadmpeg_ir::topology as ct;
use cadmpeg_ir::transform::Transform;
use cadmpeg_ir::units::{OrthonormalFrame3, UnitVector3};
use cadmpeg_ir::validate::validate_neutral_for_decode;
use cadmpeg_registry::{
    DETECTION_PREFIX_LEN, InputCatalog, ResolveSourceError, ResolvedSource, forced_input,
};
use nodecraft_solidcore::scx_cadir::{self, Model};
use nodecraft_solidcore::scx_step::SolidOrSheet;
use nodecraft_solidcore::{Brep, with_cx};

use crate::cadir::{
    CadBody, CadFailure, CadImport, CadSolidTypeReport, CadTypeReport, MAX_INPUT_BYTES,
    classify_body,
};

/// The format name cadmpeg gives STEP text. STEP never takes this path.
const STEP_FORMAT: &str = "step";

fn extension_of(path: &str) -> String {
    std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// The decode policy: cadmpeg's tight service profile under our input cap.
fn policy() -> DecodePolicy {
    DecodePolicy {
        limits: ResourceLimits { max_input_bytes: MAX_INPUT_BYTES, ..ResourceLimits::service() },
    }
}

/// The codec cadmpeg detects from the bytes, else the one the extension forces.
fn detect<'a>(
    catalog: &'a InputCatalog,
    policy: &DecodePolicy,
    extension: &str,
    bytes: &[u8],
) -> Result<Option<&'a dyn Codec>, String> {
    let arena = DecodeArena::new();
    let (ctx, _) =
        DecodeContext::from_root_bytes(&[], &arena, policy).map_err(|e| e.to_string())?;
    let prefix = bytes.get(..DETECTION_PREFIX_LEN).unwrap_or(bytes);
    let resolved = catalog.resolve_seekable_source(
        &ctx,
        View::over_retained(prefix),
        &mut Cursor::new(bytes),
        None,
    );
    let resolved = match resolved {
        Ok(ResolvedSource::Unrecognized | ResolvedSource::Cadir)
        | Err(ResolveSourceError::Ambiguous(_)) => {
            match forced_input(extension).map_err(|e| e.to_string())? {
                Some(forced) => {
                    catalog.resolve_source(&ctx, View::over_retained(prefix), Some(forced))
                }
                None => Ok(ResolvedSource::Unrecognized),
            }
        }
        other => other,
    };
    ctx.finish_session().map_err(|e| e.to_string())?;
    match resolved.map_err(|e| e.to_string())? {
        ResolvedSource::Native { codec, .. } => Ok(Some(codec)),
        _ => Ok(None),
    }
}

/// Does cadmpeg recognise `bytes` as a format other than STEP? STEP text and bytes cadmpeg
/// does not recognise stay on the STEP path, which reports its own error.
pub(crate) fn is_non_step(bytes: &[u8], path: &str) -> bool {
    let catalog = InputCatalog::with_builtins();
    matches!(
        detect(&catalog, &policy(), &extension_of(path), bytes),
        Ok(Some(codec)) if codec.id().as_str() != STEP_FORMAT
    )
}

/// Read `bytes` (a file called `path`) through cadmpeg and `scx_cadir`.
///
/// Panics inside cadmpeg or the reader become errors. A body region the reader refuses is a
/// [`CadFailure`] with scx's typed cause; the other regions still import.
pub(crate) fn read(bytes: &[u8], path: &str) -> Result<CadImport, String> {
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!(
            "{path}: file is larger than the {} MiB import limit",
            MAX_INPUT_BYTES >> 20
        ));
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read_inner(bytes, path))).map_err(
        |panic| {
            let detail = panic
                .downcast_ref::<&str>()
                .map(|detail| (*detail).to_string())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            format!("{path}: cadmpeg import panicked: {detail}")
        },
    )?
}

fn read_inner(bytes: &[u8], path: &str) -> Result<CadImport, String> {
    let extension = extension_of(path);
    let policy = policy();
    let catalog = InputCatalog::with_builtins();
    let codec = detect(&catalog, &policy, &extension, bytes)
        .map_err(|e| format!("{path}: {e}"))?
        .ok_or_else(|| format!("{path}: unrecognised file contents"))?;
    let format = codec.id().as_str().to_string();
    let options = DecodeOptions { policy: self::policy(), ..DecodeOptions::default() };
    let decoded = codec.decode(&mut Cursor::new(bytes), &options).map_err(|error| match error {
        DecodeFailure::Codec(error) => {
            format!("{path}: could not read this {format} file: {error}")
        }
        other => format!("{path}: {other}"),
    })?;
    let (ir, report, _) = decoded.into_parts();
    if !report.geometry_transferred() {
        return Err(format!("{path}: no geometry could be read from this {format} file"));
    }
    let mut warnings: Vec<String> = report
        .losses
        .iter()
        .filter(|loss| !format!("{}", loss.code).starts_with("step/decode.opaque-record-preserved"))
        .map(|loss| format!("{}: {}", loss.code, loss.message))
        .collect();

    // Validate the neutral model, as cadmpeg's own conversion does.
    let arena = DecodeArena::new();
    let ctx = DecodeContext::for_loaded_input(&arena, &policy, bytes.len() as u64)
        .map_err(|error| error.to_string())?;
    let validation = validate_neutral_for_decode(&ctx, &ir).map_err(|error| error.to_string())?;
    ctx.finish_session().map_err(|error| error.to_string())?;
    warnings.extend(
        validation
            .findings
            .iter()
            .map(|finding| format!("{}: {}", finding.severity, finding.message)),
    );
    if !validation.is_ok() {
        return Err(format!(
            "{path}: the {format} model is invalid ({} errors)",
            validation.error_count()
        ));
    }

    let model = to_model(&ir);
    let read = with_cx(|cx| scx_cadir::read(&model, scx_cadir::Gaps::Closing, cx))
        .map_err(|error| format!("{path}: {error}"))?;

    let placements = Placements::of(&ir);
    warnings.extend(placements.warnings.iter().cloned());
    let by_id: BTreeMap<&str, &ct::Body> =
        ir.geometry.bodies.iter().map(|body| (body.id.as_str(), body)).collect();

    let mut bodies = Vec::new();
    let mut failures = Vec::new();
    let mut placed_instances = 0usize;
    let mut types = CadTypeReport::default();
    for body_read in read.bodies {
        let id = body_read.id;
        let Some(source) = by_id.get(id.as_str()).copied() else {
            continue;
        };
        let body_read = match body_read.outcome {
            Ok(body_read) => body_read,
            Err(cause) => {
                failures.push(CadFailure {
                    name: id.clone(),
                    id,
                    region: 0,
                    message: cause.to_string(),
                });
                continue;
            }
        };
        let body_rows = body_read.placement.map(rows4);
        let (definition, product) = match owner(&ir, &id) {
            Some((definition, path)) => (Some(definition), path),
            None => (None, Vec::new()),
        };
        let worlds = definition
            .map(|definition| placements.for_definition(definition.id.as_str()))
            .unwrap_or(&[]);
        let definition_name = definition.and_then(|definition| {
            definition
                .label
                .clone()
                .or_else(|| definition.source_name.clone())
                .filter(|name| !name.trim().is_empty())
        });
        let base = source
            .name
            .clone()
            .filter(|name| !name.trim().is_empty())
            .or(definition_name)
            .unwrap_or_else(|| id.clone());
        let color = body_color(&ir, source);
        let hidden = source.visible == Some(false);

        for (region_index, region) in body_read.regions.into_iter().enumerate() {
            for refusal in &region.refused {
                warnings.push(format!(
                    "body {id:?} region {region_index}: face {:?} was not read: {}",
                    refusal.face, refusal.cause
                ));
            }
            let loaded = match region.outcome {
                Ok(loaded) => loaded,
                Err(cause) => {
                    failures.push(CadFailure {
                        id: id.clone(),
                        region: region_index,
                        name: base.clone(),
                        message: cause.to_string(),
                    });
                    continue;
                }
            };
            let sheet = loaded.kind == SolidOrSheet::Sheet;
            let brep = Brep::new(loaded.body);
            let solid = classify_body(types.per_solid.len() as u32, &brep);
            add_solid(&mut types, solid);

            if worlds.is_empty() {
                // No occurrence places this body: keep it where its own placement says.
                if !ir.model.occurrences.is_empty() {
                    warnings.push(format!(
                        "body {base:?} is not placed by any assembly occurrence; it was imported in its own frame"
                    ));
                }
                bodies.push(CadBody {
                    id: id.clone(),
                    region: region_index,
                    name: base.clone(),
                    product: product.clone(),
                    color,
                    hidden,
                    placement: body_rows.and_then(column_major),
                    brep,
                    face_origin: Vec::new(),
                    sheet,
                    notes: Vec::new(),
                    turned: Vec::new(),
                });
                continue;
            }
            placed_instances += 1;
            for world in worlds {
                let name = world.name.clone().unwrap_or_else(|| base.clone());
                let mut rows = world.rows;
                if let Some(placement) = body_rows {
                    rows = matrix_mul(rows, placement);
                }
                let mut instance_path = product.clone();
                if let Some(instance) = world.name.clone() {
                    instance_path.push(instance);
                }
                bodies.push(CadBody {
                    id: id.clone(),
                    region: region_index,
                    name,
                    product: instance_path,
                    color,
                    hidden,
                    placement: column_major(rows),
                    brep: brep.clone(),
                    face_origin: Vec::new(),
                    sheet,
                    notes: Vec::new(),
                    turned: Vec::new(),
                });
            }
        }
    }
    for failure in &failures {
        warnings.push(format!(
            "body {:?} region {} was not read: {}",
            failure.id, failure.region, failure.message
        ));
    }
    let system = match format.as_str() {
        "fcstd" => "FreeCAD".to_string(),
        "rhino" => "Rhino".to_string(),
        "sldprt" => "SolidWorks".to_string(),
        "f3d" => "Fusion".to_string(),
        "xt" => "Parasolid".to_string(),
        "iges" => "IGES".to_string(),
        "sat" => "ACIS".to_string(),
        "inventor" => "Inventor".to_string(),
        "solidedge" => "Solid Edge".to_string(),
        "catia" => "CATIA".to_string(),
        "creo" => "Creo".to_string(),
        "nx" => "NX".to_string(),
        "solidcraft" => "SolidCraft".to_string(),
        "onshape" => "Onshape".to_string(),
        "usd" => "OpenUSD".to_string(),
        other => other.to_string(),
    };
    let solid_types = types.per_solid.clone();
    Ok(CadImport {
        file_name: std::path::Path::new(path)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(path)
            .to_owned(),
        format,
        system,
        tolerance: model.tolerance.unwrap_or(0.0),
        bodies,
        failures,
        warnings,
        instances: placements.count,
        placed_instances,
        unplaced_instances: placements.unplaced,
        type_report: types,
        solid_types,
    })
}

fn add_solid(types: &mut CadTypeReport, solid: CadSolidTypeReport) {
    types.solids += 1;
    types.faces += solid.faces;
    types.planes += solid.planes;
    types.cylinders += solid.cylinders;
    types.cones += solid.cones;
    types.spheres += solid.spheres;
    types.tori += solid.tori;
    types.bspline_surfaces += solid.bsplines;
    types.other_surfaces += solid.other;
    types.per_solid.push(solid);
}

// ---------------------------------------------------------------------------------------------
// CadIr -> scx_cadir::Model
// ---------------------------------------------------------------------------------------------

/// Copy `ir` into an `scx_cadir` model, entity by entity, in millimetres.
///
/// CadIr stores lengths in millimetres, so the model's unit is the millimetre and no value is
/// scaled. Each carrier keeps its kind; a carrier placed on another keeps its placement, and
/// its basis becomes a carrier of its own with the id `<id>#basis`. A kind scx does not read
/// becomes `Other` with cadmpeg's name for it. Ids are carried as strings. A coedge's pcurve
/// is not copied: scx makes its own from the edge and the surface, as it does for a source that
/// states none.
pub fn to_model(ir: &CadIr) -> Model {
    let points: HashMap<&str, [f64; 3]> = ir
        .geometry
        .points
        .iter()
        .map(|point| (point.id.as_str(), point3(point.position().get())))
        .collect();
    let mut converter = Converter {
        points,
        model: Model {
            units: scx_cadir::LengthUnit::Millimetre,
            tolerance: Some(ir.tolerances.linear.get()),
            description: Vec::new(),
            bodies: Vec::new(),
            regions: Vec::new(),
            shells: Vec::new(),
            faces: Vec::new(),
            loops: Vec::new(),
            coedges: Vec::new(),
            edges: Vec::new(),
            vertices: Vec::new(),
            curves: Vec::new(),
            surfaces: Vec::new(),
        },
    };
    converter.convert(ir);
    converter.model
}

struct Converter<'a> {
    /// Each point's coordinates, by the point's id.
    points: HashMap<&'a str, [f64; 3]>,
    model: Model,
}

impl Converter<'_> {
    fn convert(&mut self, ir: &CadIr) {
        for curve in &ir.geometry.curves {
            let carrier = self.curve_geometry(curve.id.as_str(), &curve.geometry);
            self.model.curves.push(scx_cadir::Curve { id: curve.id.as_str().to_owned(), carrier });
        }
        for surface in &ir.geometry.surfaces {
            let carrier = self.surface_geometry(surface.id.as_str(), &surface.geometry);
            self.model
                .surfaces
                .push(scx_cadir::Surface { id: surface.id.as_str().to_owned(), carrier });
        }
        let mut regions_by_body: HashMap<&str, Vec<&str>> = HashMap::new();
        for region in &ir.geometry.regions {
            regions_by_body.entry(region.body.as_str()).or_default().push(region.id.as_str());
        }
        for body in &ir.geometry.bodies {
            let region_ids = regions_by_body
                .get(body.id.as_str())
                .map(|list| ids(list.iter().copied()))
                .unwrap_or_default();
            self.model.bodies.push(scx_cadir::Body {
                id: body.id.as_str().to_owned(),
                name: body.name.clone(),
                kind: body_kind(body.kind),
                regions: region_ids,
                placement: body.transform.as_ref().map(placement),
            });
        }
        for region in &ir.geometry.regions {
            self.model.regions.push(scx_cadir::Region {
                id: region.id.as_str().to_owned(),
                body: region.body.as_str().to_owned(),
                shells: ids(region.stated_shells().map(|id| id.as_str())),
            });
        }
        let mut faces_by_shell: HashMap<&str, Vec<&str>> = HashMap::new();
        for face in &ir.geometry.faces {
            faces_by_shell.entry(face.shell.as_str()).or_default().push(face.id.as_str());
        }
        for shell in &ir.geometry.shells {
            let face_ids = faces_by_shell
                .get(shell.id.as_str())
                .map(|list| ids(list.iter().copied()))
                .unwrap_or_default();
            self.model.shells.push(scx_cadir::Shell {
                id: shell.id.as_str().to_owned(),
                region: shell.region.as_str().to_owned(),
                faces: face_ids,
                wire_edges: ids(shell.wire_edges().map(|id| id.as_str())),
                free_vertices: ids(shell.free_vertices().map(|id| id.as_str())),
            });
        }
        for face in &ir.geometry.faces {
            self.model.faces.push(scx_cadir::Face {
                id: face.id.as_str().to_owned(),
                shell: face.shell.as_str().to_owned(),
                surface: face.surface.as_str().to_owned(),
                sense: sense(face.sense),
                loops: face_loops(&face.loops),
                tolerance: face.tolerance.as_ref().map(|tolerance| tolerance.get()),
            });
        }
        for loop_ in &ir.geometry.loops {
            let boundary = match &loop_.boundary {
                ct::LoopBoundary::Vertex { vertex, .. } => {
                    scx_cadir::Boundary::Vertex(vertex.as_str().to_owned())
                }
                ct::LoopBoundary::Ring(ring) => {
                    scx_cadir::Boundary::Ring(ids(ring.coedges().iter().map(|id| id.as_str())))
                }
            };
            self.model.loops.push(scx_cadir::Loop {
                id: loop_.id.as_str().to_owned(),
                face: loop_.face.as_str().to_owned(),
                boundary,
            });
        }
        for coedge in &ir.geometry.coedges {
            self.model.coedges.push(scx_cadir::Coedge {
                id: coedge.id.as_str().to_owned(),
                owner_loop: coedge.owner_loop.as_str().to_owned(),
                edge: coedge.edge.as_str().to_owned(),
                sense: sense(coedge.sense),
                pcurve: None,
            });
        }
        for edge in &ir.geometry.edges {
            let carrier = match &edge.carrier {
                ct::EdgeCarrier::Free => scx_cadir::EdgeCarrier::Free,
                ct::EdgeCarrier::Endpoints(ends) => {
                    scx_cadir::EdgeCarrier::Endpoints([ends[0].get(), ends[1].get()])
                }
                ct::EdgeCarrier::Curve(curve) => {
                    scx_cadir::EdgeCarrier::Curve(curve.as_str().to_owned())
                }
                ct::EdgeCarrier::Bounded(curve, interval) => scx_cadir::EdgeCarrier::Bounded {
                    curve: curve.as_str().to_owned(),
                    interval: interval.endpoints(),
                },
            };
            self.model.edges.push(scx_cadir::Edge {
                id: edge.id.as_str().to_owned(),
                carrier,
                start: edge.start().map(|v| v.as_str().to_owned()).unwrap_or_default(),
                end: edge.end().map(|v| v.as_str().to_owned()).unwrap_or_default(),
                tolerance: edge.tolerance.as_ref().map(|tolerance| tolerance.get()),
            });
        }
        for vertex in &ir.geometry.vertices {
            // A vertex whose point the source does not state has no position: NaN is refused
            // by the reader (a finite number is required), so the faces at it are refused.
            let point = self.points.get(vertex.point.as_str()).copied().unwrap_or([f64::NAN; 3]);
            self.model.vertices.push(scx_cadir::Vertex {
                id: vertex.id.as_str().to_owned(),
                point,
                tolerance: vertex.tolerance.as_ref().map(|tolerance| tolerance.get()),
            });
        }
    }

    fn curve_geometry(
        &mut self,
        id: &str,
        geometry: &cg::CurveGeometry,
    ) -> scx_cadir::CurveCarrier {
        match geometry.solved() {
            Some(solved) => self.curve(id.to_owned(), solved),
            None => scx_cadir::CurveCarrier::Other { kind: "procedural".into() },
        }
    }

    fn curve(&mut self, id: String, geometry: &cg::SolvedCurveGeometry) -> scx_cadir::CurveCarrier {
        use cg::SolvedCurveGeometry as S;
        use scx_cadir::CurveCarrier as C;
        match geometry {
            S::Line(line) => {
                C::Line { origin: point3(line.origin().get()), direction: unit3(&line.direction()) }
            }
            S::Circle(circle) => C::Circle {
                frame: frame(circle.center().get(), circle.frame()),
                radius: circle.radius().get(),
            },
            S::Ellipse(ellipse) => C::Ellipse {
                frame: frame(ellipse.center().get(), ellipse.frame()),
                major: ellipse.major_radius().get(),
                minor: ellipse.minor_radius().get(),
            },
            S::Parabola(parabola) => C::Parabola {
                frame: frame(parabola.vertex().get(), parabola.frame()),
                focal: parabola.focal_distance().get(),
            },
            S::Hyperbola(hyperbola) => C::Hyperbola {
                frame: frame(hyperbola.center().get(), hyperbola.frame()),
                major: hyperbola.major_radius().get(),
                minor: hyperbola.minor_radius().get(),
            },
            S::Degenerate(degenerate) => C::Degenerate { point: point3(degenerate.point().get()) },
            S::Nurbs(nurbs) => C::Nurbs(scx_cadir::NurbsCurve {
                degree: nurbs.degree(),
                knots: nurbs.knots().as_slice().to_vec(),
                points: nurbs.control_points().iter().map(|p| point3(p.get())).collect(),
                weights: nurbs.weights().map(|w| w.iter().map(|w| w.get()).collect()),
                periodic: nurbs.periodic(),
            }),
            S::Transformed(placed) => {
                let basis = format!("{id}#basis");
                let carrier = self.curve(basis.clone(), placed.basis());
                self.model.curves.push(scx_cadir::Curve { id: basis.clone(), carrier });
                C::Placed { basis, placement: placement(placed.transform()) }
            }
            S::Polyline(_) => C::Other { kind: "polyline".into() },
            S::Composite { .. } => C::Other { kind: "composite".into() },
            S::Unknown { .. } => C::Other { kind: "unknown".into() },
        }
    }

    fn surface_geometry(
        &mut self,
        id: &str,
        geometry: &cg::SurfaceGeometry,
    ) -> scx_cadir::SurfaceCarrier {
        match geometry.solved() {
            Some(solved) => self.surface(id.to_owned(), solved),
            None => scx_cadir::SurfaceCarrier::Other { kind: "procedural".into() },
        }
    }

    fn surface(
        &mut self,
        id: String,
        geometry: &cg::SolvedSurfaceGeometry,
    ) -> scx_cadir::SurfaceCarrier {
        use cg::SolvedSurfaceGeometry as S;
        use scx_cadir::SurfaceCarrier as C;
        match geometry {
            S::Plane(plane) => C::Plane { frame: frame(plane.origin().get(), plane.frame()) },
            S::Cylinder(cylinder) => C::Cylinder {
                frame: frame(cylinder.origin().get(), cylinder.frame()),
                radius: cylinder.radius().get(),
            },
            S::Cone(cone) => {
                // scx reads circular cones only; an elliptical one is a kind it does not read.
                #[allow(clippy::float_cmp)]
                let circular = cone.ratio().get() == 1.0;
                if circular {
                    C::Cone {
                        frame: frame(cone.origin().get(), cone.frame()),
                        radius: cone.radius().get(),
                        half_angle: cone.half_angle().get(),
                    }
                } else {
                    C::Other { kind: "elliptical cone".into() }
                }
            }
            S::Sphere(sphere) => C::Sphere {
                frame: frame(sphere.center().get(), sphere.frame()),
                radius: sphere.radius().get(),
            },
            S::Torus(torus) => C::Torus {
                frame: frame(torus.center().get(), torus.frame()),
                major: torus.major_radius().get(),
                minor: torus.minor_radius().get(),
            },
            S::Nurbs(nurbs) => C::Nurbs(scx_cadir::NurbsSurface {
                u_degree: nurbs.u_degree(),
                v_degree: nurbs.v_degree(),
                u_knots: nurbs.u_knots().as_slice().to_vec(),
                v_knots: nurbs.v_knots().as_slice().to_vec(),
                points: nurbs
                    .control_grid()
                    .iter()
                    .map(|row| row.iter().map(|p| point3(p.get())).collect())
                    .collect(),
                weights: nurbs.weights().map(|grid| {
                    grid.iter().map(|row| row.iter().map(|w| w.get()).collect()).collect()
                }),
                u_periodic: nurbs.u_periodic(),
                v_periodic: nurbs.v_periodic(),
            }),
            S::Transformed(placed) => {
                let basis = format!("{id}#basis");
                let carrier = self.surface(basis.clone(), placed.basis());
                self.model.surfaces.push(scx_cadir::Surface { id: basis.clone(), carrier });
                C::Placed { basis, placement: placement(placed.transform()) }
            }
            S::Polygonal(_) => C::Other { kind: "polygonal".into() },
            S::Unknown { .. } => C::Other { kind: "unknown".into() },
        }
    }
}

fn ids<'a>(items: impl Iterator<Item = &'a str>) -> Vec<String> {
    items.map(str::to_owned).collect()
}

fn body_kind(kind: ct::BodyKind) -> scx_cadir::BodyKind {
    match kind {
        ct::BodyKind::Solid => scx_cadir::BodyKind::Solid,
        ct::BodyKind::Sheet => scx_cadir::BodyKind::Sheet,
        ct::BodyKind::Wire => scx_cadir::BodyKind::Wire,
        ct::BodyKind::General => scx_cadir::BodyKind::General,
    }
}

fn sense(sense: ct::Sense) -> scx_cadir::Sense {
    match sense {
        ct::Sense::Forward => scx_cadir::Sense::Forward,
        ct::Sense::Reversed => scx_cadir::Sense::Reversed,
    }
}

fn face_loops(loops: &ct::FaceLoops) -> scx_cadir::FaceLoops {
    match loops {
        ct::FaceLoops::Unspecified { loops } | ct::FaceLoops::PartialUnspecified { loops } => {
            scx_cadir::FaceLoops::Unspecified(ids(loops.iter().map(|id| id.as_str())))
        }
        ct::FaceLoops::Classified { outer, inner } => scx_cadir::FaceLoops::Classified {
            outer: outer.as_str().to_owned(),
            inner: ids(inner.iter().map(|id| id.as_str())),
        },
        ct::FaceLoops::PartialClassified { outer: Some(outer), inner } => {
            scx_cadir::FaceLoops::Classified {
                outer: outer.as_str().to_owned(),
                inner: ids(inner.iter().map(|id| id.as_str())),
            }
        }
        ct::FaceLoops::PartialClassified { outer: None, inner } => {
            scx_cadir::FaceLoops::Unspecified(ids(inner.iter().map(|id| id.as_str())))
        }
    }
}

fn point3(point: Point3) -> [f64; 3] {
    [point.x, point.y, point.z]
}

fn vector3(vector: Vector3) -> [f64; 3] {
    [vector.x, vector.y, vector.z]
}

fn unit3(direction: &UnitVector3) -> [f64; 3] {
    vector3(*direction.as_raw())
}

/// A CADIR frame at `origin`: its axis and its reference (x) direction, as scx's `Frame`.
fn frame(origin: Point3, frame: &OrthonormalFrame3) -> scx_cadir::Frame {
    scx_cadir::Frame {
        origin: point3(origin),
        axis: unit3(frame.axis()),
        x: unit3(frame.reference()),
    }
}

/// A placement's `[R | t]` rows, as scx's `Placement`.
fn placement(transform: &Transform) -> scx_cadir::Placement {
    let rows = (*transform).rows();
    scx_cadir::Placement { rows: [rows[0], rows[1], rows[2]] }
}

// ---------------------------------------------------------------------------------------------
// Assembly: occurrences, owners and colours (as the earlier cadmpeg adapter read them).
// ---------------------------------------------------------------------------------------------

/// One occurrence of a definition, placed in the world.
struct Instance {
    name: Option<String>,
    rows: [[f64; 4]; 4],
}

/// The world placements of every occurrence, by the definition it places.
struct Placements {
    by_definition: BTreeMap<String, Vec<Instance>>,
    count: usize,
    unplaced: usize,
    warnings: Vec<String>,
}

impl Placements {
    fn of(ir: &CadIr) -> Self {
        const IDENTITY: [[f64; 4]; 4] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let definitions: BTreeMap<&str, &ProductDefinition> = ir
            .model
            .product_definitions
            .iter()
            .map(|definition| (definition.id.as_str(), definition))
            .collect();
        let occ_by_id: BTreeMap<&str, &Occurrence> = ir
            .model
            .occurrences
            .iter()
            .map(|occurrence| (occurrence.id.as_str(), occurrence))
            .collect();
        let placed_defs: std::collections::BTreeSet<&str> =
            ir.model.occurrences.iter().map(|occurrence| occurrence.prototype.as_str()).collect();

        let mut warnings = Vec::new();
        let mut unplaced = 0usize;
        let mut by_definition: BTreeMap<String, Vec<Instance>> = BTreeMap::new();

        #[allow(clippy::too_many_arguments)]
        fn walk<'a>(
            def: &'a ProductDefinition,
            parent_rows: [[f64; 4]; 4],
            definitions: &BTreeMap<&'a str, &'a ProductDefinition>,
            occ_by_id: &BTreeMap<&'a str, &'a Occurrence>,
            visiting: &mut Vec<&'a str>,
            by_definition: &mut BTreeMap<String, Vec<Instance>>,
            unplaced: &mut usize,
            warnings: &mut Vec<String>,
        ) {
            if visiting.contains(&def.id.as_str()) {
                warnings.push(format!(
                    "assembly product definition {:?}: cyclic occurrence reference ignored",
                    def.label.as_deref().or(def.source_name.as_deref()).unwrap_or(def.id.as_str())
                ));
                return;
            }
            visiting.push(def.id.as_str());
            for occ_id in &def.occurrences {
                let Some(&occurrence) = occ_by_id.get(occ_id.as_str()) else {
                    *unplaced += 1;
                    warnings.push(format!(
                        "assembly occurrence {:?}: occurrence record not found",
                        occ_id.as_str()
                    ));
                    continue;
                };
                if occurrence.suppressed == Some(true) {
                    continue;
                }
                let label = occurrence.name.clone().unwrap_or_else(|| occurrence.id.to_string());
                let local_rows =
                    occurrence.transform.as_ref().map(|t| (*t).rows()).unwrap_or(IDENTITY);
                let world_rows = matrix_mul(parent_rows, local_rows);
                let Some(&proto) = definitions.get(occurrence.prototype.as_str()) else {
                    *unplaced += 1;
                    warnings.push(format!(
                        "assembly occurrence {label:?}: its product definition was not found; the instance was not placed"
                    ));
                    continue;
                };
                if let Storage::External(doc) = &proto.storage {
                    *unplaced += 1;
                    let doc_name = doc
                        .path
                        .as_ref()
                        .map(|p| p.as_str().to_owned())
                        .or_else(|| doc.document_id.as_ref().map(|d| d.as_str().to_owned()))
                        .unwrap_or_else(|| "an unnamed document".to_owned());
                    warnings.push(format!(
                        "assembly occurrence {label:?}: external document {doc_name} is not resolved by CADIR; the instance was not placed"
                    ));
                    continue;
                }
                by_definition.entry(proto.id.as_str().to_owned()).or_default().push(Instance {
                    name: occurrence.name.clone().filter(|name| !name.trim().is_empty()),
                    rows: world_rows,
                });
                walk(
                    proto,
                    world_rows,
                    definitions,
                    occ_by_id,
                    visiting,
                    by_definition,
                    unplaced,
                    warnings,
                );
            }
            visiting.pop();
        }

        // Start from root definitions (or any non-external definition not placed by another).
        let mut roots: Vec<&ProductDefinition> = ir
            .model
            .product_definitions
            .iter()
            .filter(|def| {
                def.is_root()
                    || (!placed_defs.contains(def.id.as_str())
                        && !matches!(def.storage, Storage::External(_)))
            })
            .collect();
        if roots.is_empty() {
            roots = ir.model.product_definitions.iter().collect();
        }
        let mut visiting = Vec::new();
        for root in roots {
            walk(
                root,
                IDENTITY,
                &definitions,
                &occ_by_id,
                &mut visiting,
                &mut by_definition,
                &mut unplaced,
                &mut warnings,
            );
        }

        Self { by_definition, count: ir.model.occurrences.len(), unplaced, warnings }
    }

    fn for_definition(&self, definition: &str) -> &[Instance] {
        self.by_definition.get(definition).map(Vec::as_slice).unwrap_or(&[])
    }
}

/// The product definition that owns `body`, with the names on its path from the root.
fn owner<'a>(ir: &'a CadIr, body: &str) -> Option<(&'a ProductDefinition, Vec<String>)> {
    let definition = ir
        .model
        .product_definitions
        .iter()
        .find(|definition| definition.bodies.iter().any(|id| id.as_str() == body))?;
    let mut path = Vec::new();
    if let Some(label) = definition
        .label
        .clone()
        .or_else(|| definition.source_name.clone())
        .filter(|label| !label.trim().is_empty())
    {
        path.push(label);
    }
    Some((definition, path))
}

/// The colour CADIR recorded for `body`: its own, else the one colour every face it owns
/// carries (STEP styling is per face, and exporters commonly style every face).
fn body_color(ir: &CadIr, body: &ct::Body) -> Option<[f64; 3]> {
    let rgb = |color: ct::Color| [f64::from(color.r()), f64::from(color.g()), f64::from(color.b())];
    if let Some(color) = body.color {
        return Some(rgb(color));
    }
    let mut faces_by_shell: BTreeMap<&str, Vec<&ct::Face>> = BTreeMap::new();
    for face in &ir.geometry.faces {
        faces_by_shell.entry(face.shell.as_str()).or_default().push(face);
    }
    let mut found: Option<[f64; 3]> = None;
    for region in ir.geometry.regions.iter().filter(|region| region.body == body.id) {
        for shell_id in region.stated_shells() {
            let Some(shell_faces) = faces_by_shell.get(shell_id.as_str()) else { continue };
            for face in shell_faces {
                let Some(color) = face.color else { continue };
                let color = rgb(color);
                match found {
                    Some(previous) if previous != color => return None,
                    Some(_) => {}
                    None => found = Some(color),
                }
            }
        }
    }
    found
}

/// `[R | t]` rows (4 x 4) to a column-major matrix, or `None` for the identity (NodeCraft's
/// convention: an unplaced body has no placement, not an identity one).
fn column_major(rows: [[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let identity =
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    (rows != identity).then(|| {
        let mut out = [[0.0; 4]; 4];
        for row in 0..4 {
            for column in 0..4 {
                out[column][row] = rows[row][column];
            }
        }
        out
    })
}

/// scx's `[R | t]` rows (3 x 4) as a 4 x 4 affine matrix.
fn rows4(rows: [[f64; 4]; 3]) -> [[f64; 4]; 4] {
    [rows[0], rows[1], rows[2], [0.0, 0.0, 0.0, 1.0]]
}

/// The matrix product `left * right` of two affine row matrices.
fn matrix_mul(left: [[f64; 4]; 4], right: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut out = [[0.0; 4]; 4];
    for row in 0..4 {
        for column in 0..4 {
            out[row][column] = (0..4).map(|k| left[row][k] * right[k][column]).sum();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use cadmpeg_ir::geometry::analytic::{LineCurve, PlaneSurface};
    use cadmpeg_ir::geometry::{
        Curve, CurveGeometry, SolvedCurveGeometry, SolvedSurfaceGeometry, Surface, SurfaceGeometry,
        derive_reference_direction,
    };
    use cadmpeg_ir::ids::{
        BodyId, CoedgeId, CurveId, EdgeId, FaceId, LoopId, PointId, RegionId, ShellId, SurfaceId,
        VertexId,
    };
    use cadmpeg_ir::topology::{Body, Coedge, Edge, Face, Loop, Point, Region, Shell, Vertex};

    fn fixture(name: &str) -> String {
        format!("{}/../nodecraft-mesh/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    /// The volume and bounds of one imported body, measured by scx.
    fn measure(body: &CadBody) -> (f64, ([f64; 3], [f64; 3])) {
        (crate::record_volume(&body.brep).unwrap(), crate::record_bounds(&body.brep).unwrap())
    }

    /// scx's bounds are the body's box grown by its tolerance zone (the document's resolution),
    /// with a picometre of floating-point round-off allowed beyond it.
    fn zone() -> f64 {
        nodecraft_kernel_profile::document().resolution().zone().mm() + 1.0e-12
    }

    fn assert_block(body: &CadBody, size: [f64; 3]) {
        let (volume, (min, max)) = measure(body);
        let expected = size[0] * size[1] * size[2];
        assert!(
            (volume - expected).abs() <= 1.0e-6 * expected,
            "volume {volume} mm^3, expected {expected} mm^3"
        );
        for axis in 0..3 {
            assert!(min[axis].abs() <= zone(), "min {min:?}");
            assert!((max[axis] - size[axis]).abs() <= zone(), "max {max:?}, expected {size:?}");
        }
    }

    /// One face of a box: name, outward normal, a point on it, and its ring of (edge, forward).
    type FaceDef = (&'static str, [f64; 3], [f64; 3], [(usize, bool); 4]);

    /// A closed box of `size` mm from the origin: 8 points, 12 edges, 6 planar faces, one shell,
    /// one region, one body, built entry by entry the way cadmpeg's own examples build theirs.
    fn box_ir(size: [f64; 3]) -> CadIr {
        // The corner order of cadmpeg's own box: the bottom ring, then the top ring.
        let [sx, sy, sz] = size;
        let corners: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [sx, 0.0, 0.0],
            [sx, sy, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, sz],
            [sx, 0.0, sz],
            [sx, sy, sz],
            [0.0, sy, sz],
        ];
        // (from corner, to corner) for each of the 12 edges.
        let edge_defs = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        // Each face: name, outward normal, a point on it, and its ring of (edge, forward) pairs,
        // counter-clockwise about the normal.
        let faces: [FaceDef; 6] = [
            (
                "bottom",
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 0.0],
                [(0, false), (3, false), (2, false), (1, false)],
            ),
            (
                "top",
                [0.0, 0.0, 1.0],
                [0.0, 0.0, size[2]],
                [(7, true), (4, true), (5, true), (6, true)],
            ),
            (
                "front",
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0],
                [(0, true), (9, true), (4, false), (8, false)],
            ),
            (
                "right",
                [1.0, 0.0, 0.0],
                [size[0], 0.0, 0.0],
                [(1, true), (10, true), (5, false), (9, false)],
            ),
            (
                "back",
                [0.0, 1.0, 0.0],
                [0.0, size[1], 0.0],
                [(2, true), (11, true), (6, false), (10, false)],
            ),
            (
                "left",
                [-1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [(3, true), (8, true), (7, false), (11, false)],
            ),
        ];
        let mut ir = CadIr::empty();
        for (i, corner) in corners.iter().enumerate() {
            let point =
                PointId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "point"), i);
            ir.geometry.points.push(Point::new(
                point.clone(),
                cadmpeg_ir::units::FinitePoint3::new(Point3::new(corner[0], corner[1], corner[2]))
                    .unwrap(),
                None,
            ));
            ir.geometry.vertices.push(Vertex {
                id: VertexId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "vertex"), i),
                point,
                tolerance: None,
            });
        }
        for (i, (a, b)) in edge_defs.iter().enumerate() {
            let (from, to) = (corners[*a], corners[*b]);
            let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
            let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let curve =
                CurveId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "curve"), i);
            ir.geometry.curves.push(Curve {
                id: curve.clone(),
                geometry: CurveGeometry::Solved(SolvedCurveGeometry::Line(
                    LineCurve::try_new(
                        Point3::new(from[0], from[1], from[2]),
                        Vector3::new(d[0] / len, d[1] / len, d[2] / len),
                    )
                    .unwrap(),
                )),
                parameter_range: None,
                source_object: None,
            });
            ir.geometry.edges.push(Edge {
                id: EdgeId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "edge"), i),
                carrier: ct::EdgeCarrier::new(Some(curve), Some([0.0, len])).unwrap(),
                ends: Some(ct::EdgeEnds::new(
                    VertexId::compose(
                        &cadmpeg_ir::identity_namespace!("test", "box", "vertex"),
                        *a,
                    ),
                    VertexId::compose(
                        &cadmpeg_ir::identity_namespace!("test", "box", "vertex"),
                        *b,
                    ),
                )),
                tolerance: None,
            });
        }
        let body =
            BodyId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "body"), 0_usize);
        let region =
            RegionId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "region"), 0_usize);
        let shell =
            ShellId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "shell"), 0_usize);
        for (fi, (name, normal, origin, ring)) in faces.into_iter().enumerate() {
            let face = FaceId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "face"), fi);
            let surface =
                SurfaceId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "surface"), fi);
            let loop_id =
                LoopId::compose(&cadmpeg_ir::identity_namespace!("test", "box", "loop"), fi);
            let n = Vector3::new(normal[0], normal[1], normal[2]);
            ir.geometry.surfaces.push(Surface {
                id: surface.clone(),
                geometry: SurfaceGeometry::Solved(SolvedSurfaceGeometry::Plane(
                    PlaneSurface::try_new(
                        Point3::new(origin[0], origin[1], origin[2]),
                        n,
                        derive_reference_direction(n),
                    )
                    .unwrap(),
                )),
                source_object: None,
            });
            let mut coedges = Vec::new();
            for (k, (edge, forward)) in ring.iter().enumerate() {
                let coedge = CoedgeId::compose(
                    &cadmpeg_ir::identity_namespace!("test", "box", "coedge"),
                    fi * 4 + k,
                );
                coedges.push(coedge.clone());
                ir.geometry.coedges.push(Coedge {
                    id: coedge,
                    owner_loop: loop_id.clone(),
                    edge: EdgeId::compose(
                        &cadmpeg_ir::identity_namespace!("test", "box", "edge"),
                        *edge,
                    ),
                    radial_next: coedges[k].clone(),
                    sense: if *forward { ct::Sense::Forward } else { ct::Sense::Reversed },
                    pcurves: Vec::new(),
                    use_curve: None,
                });
            }
            ir.geometry.loops.push(Loop {
                id: loop_id.clone(),
                face: face.clone(),
                boundary: ct::LoopBoundary::Ring(ct::LoopRing::new(coedges, Vec::new()).unwrap()),
            });
            ir.geometry.faces.push(Face {
                id: face.clone(),
                shell: shell.clone(),
                surface,
                sense: ct::Sense::Forward,
                loops: ct::FaceLoops::unspecified(vec![loop_id]),
                name: Some(name.to_owned()),
                color: None,
                tolerance: None,
            });
        }
        // Each edge has two coedges, one in each direction: pair them as their radial neighbours.
        let mut by_edge: BTreeMap<String, Vec<CoedgeId>> = BTreeMap::new();
        for coedge in &ir.geometry.coedges {
            by_edge.entry(coedge.edge.as_str().to_owned()).or_default().push(coedge.id.clone());
        }
        for coedge in &mut ir.geometry.coedges {
            let partners = &by_edge[coedge.edge.as_str()];
            coedge.radial_next = partners.iter().find(|p| **p != coedge.id).unwrap().clone();
        }
        ir.geometry.shells.push(Shell::new(shell.clone(), region.clone()));
        ir.geometry.regions.push(Region::new(region.clone(), body.clone(), vec![shell]));
        ir.geometry.bodies.push(Body {
            id: body,
            kind: ct::BodyKind::Solid,
            transform: None,
            name: Some("box".into()),
            color: None,
            visible: None,
            unstated: None,
        });
        ir
    }

    #[test]
    fn a_hand_built_box_converts_and_reads_to_its_closed_form_volume() {
        let size = [2.0, 3.0, 4.0];
        let ir = box_ir(size);
        let model = to_model(&ir);
        assert_eq!(model.units, scx_cadir::LengthUnit::Millimetre);
        assert_eq!((model.faces.len(), model.edges.len(), model.vertices.len()), (6, 12, 8));
        assert!(
            model
                .surfaces
                .iter()
                .all(|s| matches!(s.carrier, scx_cadir::SurfaceCarrier::Plane { .. }))
        );
        let read = with_cx(|cx| scx_cadir::read(&model, scx_cadir::Gaps::Closing, cx)).unwrap();
        let body = &read.bodies[0].outcome.as_ref().unwrap().regions[0];
        let loaded = body.outcome.as_ref().unwrap();
        assert!(body.refused.is_empty(), "{:?}", body.refused);
        assert_eq!(loaded.kind, SolidOrSheet::Solid);
        let brep = Brep::new(loaded.body.clone());
        let volume = crate::record_volume(&brep).unwrap();
        // The closed form: 2 mm x 3 mm x 4 mm.
        assert!((volume - 24.0).abs() <= 1.0e-6 * 24.0, "volume {volume}");
        let (min, max) = crate::record_bounds(&brep).unwrap();
        for axis in 0..3 {
            assert!(min[axis].abs() <= zone(), "min {min:?}");
            assert!((max[axis] - size[axis]).abs() <= zone(), "max {max:?}");
        }
    }

    #[test]
    fn freecad_block_fcstd_imports_one_closed_body_of_its_true_size() {
        // The file's Part::Box: Length 10, Width 20, Height 30 mm, placed at the origin.
        let path = fixture("block.FCStd");
        let bytes = std::fs::read(&path).unwrap();
        let import = crate::read_cad(&bytes, &path).unwrap();
        assert_eq!(import.format, "fcstd");
        assert!(import.failures.is_empty(), "{:?}", import.failures);
        assert_eq!(import.bodies.len(), 1, "{:?}", import.warnings);
        assert!(!import.bodies[0].sheet);
        assert_block(&import.bodies[0], [10.0, 20.0, 30.0]);
    }

    #[test]
    fn rhino_block_3dm_imports_one_closed_body_of_its_true_size() {
        // The file's units are millimetres (unit system 2), and its box spans 0..10 x 0..20 x 0..30.
        let path = fixture("block.3dm");
        let bytes = std::fs::read(&path).unwrap();
        let import = crate::read_cad(&bytes, &path).unwrap();
        assert_eq!(import.format, "rhino");
        assert!(import.failures.is_empty(), "{:?}", import.failures);
        assert_eq!(import.bodies.len(), 1, "{:?}", import.warnings);
        assert!(!import.bodies[0].sheet);
        assert_block(&import.bodies[0], [10.0, 20.0, 30.0]);
    }
}
