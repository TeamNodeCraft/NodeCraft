//! CAD import: STEP through `scx-p21` and `scx-step`, other formats through cadmpeg.

use std::collections::HashMap;

use nodecraft_solidcore::{Brep, with_cx};
use scx_step::{ReadOptions, SolidOrSheet};
use scx_surface::Surface;

/// The largest CAD file NodeCraft reads.
pub const MAX_INPUT_BYTES: u64 = 512 << 20;

/// File extensions read through `nodecraft-step` (lower case).
pub const CAD_EXTS: [&str; 6] = ["step", "stp", "igs", "iges", "fcstd", "3dm"];

/// Is this a supported CAD path?
pub fn is_cad_path(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| CAD_EXTS.iter().any(|known| extension.eq_ignore_ascii_case(known)))
}

/// One body region read into an `scx` B-rep.
#[derive(Clone, Debug)]
pub struct CadBody {
    pub id: String,
    pub region: usize,
    pub name: String,
    pub product: Vec<String>,
    pub color: Option<[f64; 3]>,
    pub hidden: bool,
    pub placement: Option<[[f64; 4]; 4]>,
    pub brep: Brep,
    pub face_origin: Vec<u64>,
    pub sheet: bool,
    pub notes: Vec<String>,
    pub turned: Vec<u32>,
}

/// A body region that could not be read, and why.
#[derive(Clone, Debug)]
pub struct CadFailure {
    pub id: String,
    pub region: usize,
    pub name: String,
    pub message: String,
}

/// Summary of face surface kinds across imported bodies.
#[derive(Clone, Debug, Default)]
pub struct CadTypeReport {
    pub solids: usize,
    pub faces: usize,
    pub planes: usize,
    pub cylinders: usize,
    pub cones: usize,
    pub spheres: usize,
    pub tori: usize,
    pub bspline_surfaces: usize,
    pub faceted_breps: usize,
    pub other_surfaces: usize,
    pub per_solid: Vec<CadSolidTypeReport>,
}

impl CadTypeReport {
    #[must_use]
    pub fn mixed_surfaces(&self) -> usize {
        self.per_solid.iter().filter(|s| s.mixed()).count()
    }
}

/// Surface kind counts for one body.
#[derive(Clone, Debug, Default)]
pub struct CadSolidTypeReport {
    pub solid: u32,
    pub faces: usize,
    pub planes: usize,
    pub cylinders: usize,
    pub cones: usize,
    pub spheres: usize,
    pub tori: usize,
    pub bsplines: usize,
    pub faceted: bool,
    pub other: usize,
}

impl CadSolidTypeReport {
    #[must_use]
    pub fn mixed(&self) -> bool {
        let kinds = usize::from(self.planes > 0)
            + usize::from(self.cylinders > 0)
            + usize::from(self.cones > 0)
            + usize::from(self.spheres > 0)
            + usize::from(self.tori > 0)
            + usize::from(self.bsplines > 0)
            + usize::from(self.other > 0);
        kinds > 1
    }
}

/// Result of reading a CAD file.
#[derive(Clone, Debug)]
pub struct CadImport {
    pub file_name: String,
    pub format: String,
    pub system: String,
    pub tolerance: f64,
    pub bodies: Vec<CadBody>,
    pub failures: Vec<CadFailure>,
    pub warnings: Vec<String>,
    pub instances: usize,
    pub placed_instances: usize,
    pub unplaced_instances: usize,
    pub type_report: CadTypeReport,
    pub solid_types: Vec<CadSolidTypeReport>,
}

/// Read the STEP schema name from header text, if present.
#[must_use]
pub fn read_schema(bytes: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?;
    let upper = text.to_ascii_uppercase();
    for needle in ["AP242", "AP214", "AP203", "CONFIG_CONTROL_DESIGN", "AUTOMOTIVE_DESIGN"] {
        if upper.contains(needle) {
            return Some(needle.to_owned());
        }
    }
    None
}

/// Map a STEP schema string to a short application protocol label.
#[must_use]
pub fn application_protocol(schema: &str) -> String {
    let upper = schema.to_ascii_uppercase();
    if upper.contains("242") {
        "AP242".to_owned()
    } else if upper.contains("214") || upper.contains("AUTOMOTIVE") {
        "AP214".to_owned()
    } else if upper.contains("203") || upper.contains("CONFIG_CONTROL") {
        "AP203".to_owned()
    } else {
        schema.to_owned()
    }
}

const IDENTITY: [[f64; 4]; 4] =
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

fn affine_to_col_major(a: &scx_num::math::Affine) -> [[f64; 4]; 4] {
    let x = a.x_axis();
    let y = a.y_axis();
    let z = a.z_axis();
    let t = a.translation_part();
    [[x.x, x.y, x.z, 0.0], [y.x, y.y, y.z, 0.0], [z.x, z.y, z.z, 0.0], [t.x, t.y, t.z, 1.0]]
}

pub(crate) fn classify_body(solid_index: u32, brep: &Brep) -> CadSolidTypeReport {
    let mut rep = CadSolidTypeReport { solid: solid_index, ..Default::default() };
    for face in brep.faces() {
        rep.faces += 1;
        match face.surface() {
            Surface::Plane(_) => rep.planes += 1,
            Surface::Cylinder(_) => rep.cylinders += 1,
            Surface::Cone(_) => rep.cones += 1,
            Surface::Sphere(_) => rep.spheres += 1,
            Surface::Torus(_) => rep.tori += 1,
            Surface::Nurbs(_) => rep.bsplines += 1,
            _ => rep.other += 1,
        }
    }
    rep
}

/// Read a CAD file into `scx` B-rep bodies.
///
/// STEP text goes through `scx-p21` and `scx-step`. Any other file cadmpeg recognises
/// (FreeCAD, Rhino, USD) goes through [`crate::cadmpeg_import`], which converts cadmpeg's
/// neutral model into `scx_cadir` and reads it there.
pub fn read_cad(bytes: &[u8], path: &str) -> Result<CadImport, String> {
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err(format!("CAD file exceeds {} MiB limit", MAX_INPUT_BYTES >> 20));
    }
    if crate::cadmpeg_import::is_non_step(bytes, path) {
        return crate::cadmpeg_import::read(bytes, path);
    }
    let is_iges = std::path::Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("igs") || e.eq_ignore_ascii_case("iges"));
    let text = std::str::from_utf8(bytes)
        .map_err(|error| format!("CAD file is not valid UTF-8: {error}"))?;
    let opts = ReadOptions::default().closing_gaps();
    let (imported, exchange) = if is_iges {
        let (imp, tr) = with_cx(|cx| scx_iges::import(text, &opts, cx))
            .map_err(|error| format!("IGES import: {error}"))?;
        (imp, tr.exchange)
    } else {
        let parsed = scx_p21::parse(text).map_err(|error| format!("STEP parse: {error}"))?;
        let imp = with_cx(|cx| scx_step::import(&parsed.exchange, &opts, cx))
            .map_err(|error| format!("STEP import: {error}"))?;
        (imp, parsed.exchange)
    };

    let mut bodies = Vec::new();
    let mut failures = Vec::new();
    let mut types = CadTypeReport::default();

    // Each body's colour is the style of its solid item (`STYLED_ITEM` → `COLOUR_RGB`).
    let styles = scx_step::presentation::presentation(&exchange).styles;
    let mut placements_by_body: HashMap<u64, Vec<Option<[[f64; 4]; 4]>>> = HashMap::new();
    for placed in &imported.read.products.placed {
        // An unplaced body is `None`, NodeCraft's convention, not an identity matrix.
        let m = placed.world.placed().map(affine_to_col_major).filter(|m| *m != IDENTITY);
        placements_by_body.entry(placed.body).or_default().push(m);
    }

    for (idx, built) in imported.built.into_iter().enumerate() {
        let entity_id = built.entity;
        let sheet = built.kind == SolidOrSheet::Sheet;
        let brep = Brep::new(built.body);
        let solid_rep = classify_body(idx as u32, &brep);
        types.solids += 1;
        types.faces += solid_rep.faces;
        types.planes += solid_rep.planes;
        types.cylinders += solid_rep.cylinders;
        types.cones += solid_rep.cones;
        types.spheres += solid_rep.spheres;
        types.tori += solid_rep.tori;
        types.bspline_surfaces += solid_rep.bsplines;
        types.other_surfaces += solid_rep.other;
        types.per_solid.push(solid_rep);

        let name = if built.name.is_empty() { format!("body_{idx}") } else { built.name.clone() };
        let placements = placements_by_body.remove(&entity_id).unwrap_or_else(|| vec![None]);
        for (inst_idx, placement) in placements.into_iter().enumerate() {
            bodies.push(CadBody {
                id: format!("step:{entity_id}:{inst_idx}"),
                region: 0,
                name: name.clone(),
                product: vec![name.clone()],
                color: styles.get(&entity_id).map(|style| style.colour),
                hidden: false,
                placement,
                brep: brep.clone(),
                face_origin: Vec::new(),
                sheet,
                notes: Vec::new(),
                turned: Vec::new(),
            });
        }
    }

    for (idx, unbuilt) in imported.unbuilt.into_iter().enumerate() {
        failures.push(CadFailure {
            id: format!("step:{}", unbuilt.entity),
            region: idx,
            name: format!("body_{idx}"),
            message: format!("{:?}", unbuilt.why),
        });
    }

    let instances = bodies.len();
    let file_name =
        std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or(path).to_owned();
    let solid_types = types.per_solid.clone();

    Ok(CadImport {
        file_name,
        format: "step".to_owned(),
        system: "scx-step".to_owned(),
        tolerance: nodecraft_kernel_profile::document().resolution().zone().mm(),
        bodies,
        failures,
        warnings: Vec::new(),
        instances,
        placed_instances: instances,
        unplaced_instances: 0,
        type_report: types,
        solid_types,
    })
}
