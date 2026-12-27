//! STEP export through `scx-step::write`.

use std::path::Path;

use nodecraft_solidcore::{Brep, with_cx};
use scx_brep::op::Scratch;
use scx_mass::{RelAccuracy, volume};
use scx_num::budget::{Budget, Stop};
use scx_num::frame::Frame;
use scx_num::vector3d::{Point3, Vec3};
use scx_step::write::{Body, Child, Colour, Part, WriteOptions, write, write_bodies};

/// One body to write to STEP.
#[derive(Clone, Debug)]
pub struct ExportBody {
    pub name: String,
    pub color: Option<[f64; 3]>,
    pub placement: Option<[[f64; 4]; 4]>,
    pub sheet: bool,
    pub brep: Brep,
}

impl ExportBody {
    pub fn new(name: impl Into<String>, brep: Brep) -> Self {
        Self { name: name.into(), color: None, placement: None, sheet: false, brep }
    }
}

/// STEP export header & presentation options.
#[derive(Clone, Debug)]
pub struct StepExportOptions {
    pub product_name: String,
    pub part_number: String,
    pub revision: String,
    pub schema: String,
    pub author: String,
    pub organization: String,
    pub color: Option<[f64; 3]>,
    pub layer: Option<String>,
}

impl Default for StepExportOptions {
    fn default() -> Self {
        Self {
            product_name: "model".to_owned(),
            part_number: String::new(),
            revision: String::new(),
            schema: "ap242".to_owned(),
            author: String::new(),
            organization: String::new(),
            color: None,
            layer: None,
        }
    }
}

/// Identity helper for callers that used to convert kernel `Brep` to `RecordBrep`.
pub fn record_of_brep(brep: &Brep) -> Result<Brep, String> {
    Ok(brep.clone())
}

/// Exact volume of an `scx` B-rep (mm³).
pub fn record_volume(brep: &Brep) -> Result<f64, String> {
    let mut scratch = Scratch::new();
    let mut budget = Budget::unlimited();
    let stop = Stop::new();
    let rel = RelAccuracy::new(1.0e-6).map_err(|error| error.to_string())?;
    let measured = volume(brep.inner(), rel, &mut scratch, &mut budget, &stop)
        .map_err(|error| format!("volume: {error}"))?;
    Ok(measured.value)
}

/// Axis-aligned bounding box of an `scx` B-rep.
pub fn record_bounds(brep: &Brep) -> Result<([f64; 3], [f64; 3]), String> {
    brep.bounds().ok_or_else(|| "body has no finite bounding box".to_owned())
}

/// Build [`ExportBody`] entries from a slice of B-reps.
pub fn bodies_from_breps(breps: &[Brep], base_name: &str) -> Result<Vec<ExportBody>, String> {
    Ok(breps
        .iter()
        .enumerate()
        .map(|(i, brep)| {
            let name = if breps.len() == 1 {
                base_name.to_owned()
            } else {
                format!("{base_name}_{}", i + 1)
            };
            ExportBody::new(name, brep.clone())
        })
        .collect())
}

/// Write `bodies` to a STEP file at `path` using `scx_step::write::write_bodies`.
pub fn write_step_with_options(
    path: impl AsRef<Path>,
    bodies: &[ExportBody],
    options: &StepExportOptions,
) -> Result<(), String> {
    if bodies.is_empty() {
        return Err("no bodies to export".to_owned());
    }
    let layer = options.layer.as_deref().unwrap_or("");
    // A body's own colour wins; the options' colour is the default for the rest.
    let colours: Vec<Option<Colour>> = bodies
        .iter()
        .map(|b| {
            b.color
                .or(options.color)
                .map(Colour::opaque)
                .transpose()
                .map_err(|error| format!("colour of {}: {error:?}", b.name))
        })
        .collect::<Result<_, _>>()?;
    let step_body = |index: usize| {
        let b = &bodies[index];
        Body {
            name: b.name.as_str(),
            body: b.brep.inner(),
            colour: colours[index].as_ref(),
            material: None,
            faces: &[],
            face_attributes: &[],
            layer,
        }
    };
    let write_opts = WriteOptions::default();
    let has_part_meta =
        !options.part_number.trim().is_empty() || !options.revision.trim().is_empty();
    let written = if bodies.iter().all(|b| b.placement.is_none()) && !has_part_meta {
        let step_bodies: Vec<Body<'_>> = (0..bodies.len()).map(step_body).collect();
        with_cx(|cx| write_bodies(&options.product_name, &step_bodies, &write_opts, cx))
    } else {
        // A placed body is its own part, placed under the root by a child occurrence, so the
        // placement reaches the file as an assembly transform rather than being dropped.
        let mut root = Part {
            name: options.product_name.as_str(),
            part_number: options.part_number.trim(),
            revision: options.revision.trim(),
            ..Part::default()
        };
        let mut parts = vec![Part::default()];
        for (index, b) in bodies.iter().enumerate() {
            match b.placement {
                None => root.bodies.push(step_body(index)),
                Some(matrix) => {
                    let placement = frame_of(&matrix)
                        .map_err(|error| format!("placement of {}: {error}", b.name))?;
                    root.children.push(Child {
                        part: parts.len(),
                        placement,
                        name: "",
                        reference_designator: "",
                        attributes: Vec::new(),
                        material: None,
                    });
                    parts.push(Part {
                        name: b.name.as_str(),
                        bodies: vec![step_body(index)],
                        ..Part::default()
                    });
                }
            }
        }
        parts[0] = root;
        with_cx(|cx| write(&parts, 0, &write_opts, cx))
    }
    .map_err(|error| format!("STEP write: {error}"))?;
    let (file, _provenance) = written.into_parts();
    // The provenance says which entities in the file are not certified (sampled, deferred,
    // decided or unbounded). This function returns `Result<(), String>` and has no warning
    // channel, and the scx writer deliberately writes such bodies rather than rejecting them,
    // so the provenance is not surfaced here. The file still carries `not certified:` lines.
    std::fs::write(path.as_ref(), file.text.as_bytes())
        .map_err(|error| format!("write STEP file: {error}"))
}

/// The rigid frame of a column-major placement matrix (x, y, z axes, then the translation),
/// the layout `cadir` reads placements into. STEP placements are rigid, so a matrix that
/// scales or mirrors is refused rather than written as something else.
fn frame_of(m: &[[f64; 4]; 4]) -> Result<Frame, String> {
    let axis = |c: usize| Vec3::new(m[c][0], m[c][1], m[c][2]);
    let (x, y, z) = (axis(0), axis(1), axis(2));
    let rigid = [x, y, z].iter().all(|a| (a.length() - 1.0).abs() <= 1.0e-9)
        && x.dot(y).abs() <= 1.0e-9
        && x.cross(y).dot(z) > 0.0;
    if !rigid {
        return Err("only rigid placements can be written to STEP".to_owned());
    }
    Frame::from_axes(Point3::new(m[3][0], m[3][1], m[3][2]), x, z)
        .map_err(|error| format!("{error:?}"))
}

/// Write `bodies` to a STEP file with default options.
pub fn write_step(path: impl AsRef<Path>, bodies: &[ExportBody]) -> Result<(), String> {
    write_step_with_options(path, bodies, &StepExportOptions::default())
}

/// Write `bodies` to an IGES 5.3 file at `path` using `scx_iges::write_bodies`.
pub fn write_iges(path: impl AsRef<Path>, bodies: &[ExportBody]) -> Result<(), String> {
    if bodies.is_empty() {
        return Err("no bodies to export".to_owned());
    }
    let colours: Vec<Option<Colour>> = bodies
        .iter()
        .map(|b| {
            b.color
                .map(Colour::opaque)
                .transpose()
                .map_err(|error| format!("colour of {}: {error:?}", b.name))
        })
        .collect::<Result<_, _>>()?;
    let iges_bodies: Vec<scx_iges::Body<'_>> = bodies
        .iter()
        .enumerate()
        .map(|(idx, b)| scx_iges::Body {
            name: b.name.as_str(),
            body: b.brep.inner(),
            colour: colours[idx].as_ref(),
            faces: &[],
        })
        .collect();
    let opts = scx_iges::WriteOptions::default();
    let written = with_cx(|cx| scx_iges::write_bodies(&iges_bodies, &opts, cx))
        .map_err(|error| format!("IGES write: {error}"))?;
    let (text, _provenance) = written.into_parts();
    std::fs::write(path.as_ref(), text.as_bytes())
        .map_err(|error| format!("write IGES file: {error}"))
}

/// Write one B-rep to a STEP file with default options.
pub fn write_brep_exact(path: impl AsRef<Path>, brep: &Brep) -> Result<(), String> {
    write_breps_exact(path, std::slice::from_ref(brep))
}

/// Write B-reps to a STEP file with default options.
pub fn write_breps_exact(path: impl AsRef<Path>, breps: &[Brep]) -> Result<(), String> {
    write_breps_exact_with_options(path, breps, &StepExportOptions::default())
}

/// Write B-reps to a STEP file with explicit options.
pub fn write_breps_exact_with_options(
    path: impl AsRef<Path>,
    breps: &[Brep],
    options: &StepExportOptions,
) -> Result<(), String> {
    let bodies = bodies_from_breps(breps, &options.product_name)?;
    write_step_with_options(path, &bodies, options)
}

/// Write a triangle mesh as a faceted STEP file (not supported by `scx-step` yet).
pub fn write_step_faceted(
    _path: impl AsRef<Path>,
    _vertices: &[[f32; 3]],
    _faces: &[[u32; 3]],
    _options: &StepExportOptions,
) -> Result<(), String> {
    Err("faceted STEP export is not supported yet on the scx kernel; use exact STEP export"
        .to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use scx_num::frame::Frame;
    use scx_num::units::Length;

    #[test]
    fn step_roundtrip_box() {
        let made = with_cx(|cx| scx_make::block(&Frame::WORLD, [Length::from_mm(10.0); 3], cx))
            .expect("box");
        let brep = Brep::new(made.body);
        let dir = std::env::temp_dir();
        let path = dir.join("nodecraft_scx_step_roundtrip.step");
        write_brep_exact(&path, &brep).expect("write");
        let bytes = std::fs::read(&path).expect("read");
        let _ = std::fs::remove_file(&path);
        let imported = crate::cadir::read_cad(&bytes, "roundtrip.step").expect("import");
        assert_eq!(imported.bodies.len(), 1);
        let vol = record_volume(&imported.bodies[0].brep).expect("volume");
        assert!((vol - 1000.0).abs() < 1.0e-2, "got {vol}");
    }
}
