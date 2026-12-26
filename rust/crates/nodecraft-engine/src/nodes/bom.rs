//! BOM / Cut List: aggregate assembly bodies into a grouped Bill of Materials
//! with quantities, stock bounding boxes, and mass, optionally exporting CSV
//! or JSON while passing the input `Part` through unchanged.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{BuiltinNode, NodeView, PartEval};
use crate::data_eval::DataValue;
use crate::{Part, RequestIndex, contract_number, contract_text};

/// Chord tolerance (mm) used as a fallback when computing body volume via
/// signed-tetrahedron integration.
const BOM_TESSELLATION_TOLERANCE_MM: f64 = 0.05;

/// One grouped row in a Bill of Materials.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BomRow {
    pub part: String,
    pub qty: usize,
    pub stock_mm: String,
    pub unit_mass_g: f64,
    pub total_mass_g: f64,
    pub volume_mm3: f64,
    /// Indices of the realized bodies in the input [`Part`] grouped into this
    /// BOM row (0-based, matching `Part::bodies` and viewport `PlanInstance`
    /// order), so selecting a BOM row can select the exact 3D bodies.
    #[serde(default)]
    pub body_indices: Vec<usize>,
}

/// Complete BOM aggregation result ready for formatting, export, or data ports.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BomReport {
    pub rows: Vec<BomRow>,
    pub formatted: String,
    pub total_mass_g: f64,
    pub part_count: usize,
}

impl BomReport {
    /// Data outputs matching the `bom` node contract (`rows`, `totalMass`,
    /// `partCount`).
    pub(crate) fn data_outputs(&self) -> Vec<(String, DataValue)> {
        vec![
            ("rows".to_owned(), DataValue::Text(self.formatted.clone())),
            ("totalMass".to_owned(), DataValue::Number(self.total_mass_g)),
            ("partCount".to_owned(), DataValue::Number(self.part_count as f64)),
        ]
    }
}

/// Infer material density in kg/m³ from optional material hints embedded in a
/// body name (e.g. `"PRT-001 — Upper Arm [ss304, cnc]"`). Returns `None` when
/// no known material token is present.
pub(crate) fn density_hint_kg_m3(body_name: &str) -> Option<f64> {
    let lower = body_name.to_ascii_lowercase();
    for (token, density) in [
        ("ss304", 7930.0),
        ("ss316", 8000.0),
        ("al6061", 2700.0),
        ("al7075", 2810.0),
        ("ti6al4v", 4430.0),
        ("delrin", 1410.0),
        ("cfrp", 1600.0),
    ] {
        if lower.contains(token) {
            return Some(density);
        }
    }
    None
}

/// Compute exact volume (mm³) and axis-aligned bounding box dimensions
/// (`[dx, dy, dz]` mm) for a realized B-rep body.
fn body_volume_and_bbox(brep: &nodecraft_solidcore::Brep) -> (f64, [f64; 3]) {
    let bounds = brep.bounds();
    let kernel_vol =
        nodecraft_layers::kernel_volume(brep).ok().filter(|v| v.is_finite() && *v > 0.0);

    if let (Some(vol), Some((lo, hi))) = (kernel_vol, bounds) {
        let dims = [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)];
        return (vol, dims);
    }

    // Fallback to tessellated signed-tetrahedron volume and vertex bounds.
    let Ok(tess) = nodecraft_layers::tessellate_for_export(brep, BOM_TESSELLATION_TOLERANCE_MM)
    else {
        let dims = bounds.map_or([0.0; 3], |(lo, hi)| {
            [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)]
        });
        return (kernel_vol.unwrap_or(0.0), dims);
    };

    let mut lo = bounds.map_or([f64::INFINITY; 3], |(bmin, _)| bmin);
    let mut hi = bounds.map_or([f64::NEG_INFINITY; 3], |(_, bmax)| bmax);
    let mut has_bounds = bounds.is_some();

    let ref_pt = bounds.map_or([0.0; 3], |(bmin, bmax)| {
        [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.5 * (bmin[2] + bmax[2])]
    });

    let mut vol6 = 0.0_f64;
    for face_plan in &tess.plan.faces {
        let positions = &face_plan.positions;
        if bounds.is_none() {
            for p in positions {
                has_bounds = true;
                lo[0] = lo[0].min(p.x);
                lo[1] = lo[1].min(p.y);
                lo[2] = lo[2].min(p.z);
                hi[0] = hi[0].max(p.x);
                hi[1] = hi[1].max(p.y);
                hi[2] = hi[2].max(p.z);
            }
        }
        if kernel_vol.is_none() {
            for &[i0, i1, i2] in &face_plan.triangles {
                let (Some(p0), Some(p1), Some(p2)) = (
                    positions.get(i0 as usize),
                    positions.get(i1 as usize),
                    positions.get(i2 as usize),
                ) else {
                    continue;
                };
                let a = [p0.x - ref_pt[0], p0.y - ref_pt[1], p0.z - ref_pt[2]];
                let b = [p1.x - ref_pt[0], p1.y - ref_pt[1], p1.z - ref_pt[2]];
                let c = [p2.x - ref_pt[0], p2.y - ref_pt[1], p2.z - ref_pt[2]];
                let cross = [
                    b[1] * c[2] - b[2] * c[1],
                    b[2] * c[0] - b[0] * c[2],
                    b[0] * c[1] - b[1] * c[0],
                ];
                let v6 = a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2];
                if v6.is_finite() {
                    vol6 += v6;
                }
            }
        }
    }

    let volume = kernel_vol.unwrap_or_else(|| (vol6 / 6.0).abs());
    let dims = if has_bounds {
        [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)]
    } else {
        [0.0; 3]
    };
    (volume, dims)
}

fn canonical_bbox_key(dims: [f64; 3]) -> [i64; 3] {
    let mut rounded = [
        (dims[0] * 10.0).round() as i64,
        (dims[1] * 10.0).round() as i64,
        (dims[2] * 10.0).round() as i64,
    ];
    rounded.sort_unstable();
    rounded
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_owned()
    }
}

/// Format BOM rows as CSV with header
/// `Part,Qty,Stock_mm,UnitMass_g,TotalMass_g,Volume_mm3`.
pub(crate) fn format_bom_csv(rows: &[BomRow]) -> String {
    let mut out = String::from("Part,Qty,Stock_mm,UnitMass_g,TotalMass_g,Volume_mm3\n");
    for row in rows {
        out.push_str(&format!(
            "{},{},{},{:.2},{:.2},{:.2}\n",
            csv_escape(&row.part),
            row.qty,
            csv_escape(&row.stock_mm),
            row.unit_mass_g,
            row.total_mass_g,
            row.volume_mm3,
        ));
    }
    out
}

/// Format BOM rows as pretty-printed JSON.
pub(crate) fn format_bom_json(rows: &[BomRow]) -> Result<String, String> {
    let items: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            serde_json::json!({
                "part": row.part,
                "qty": row.qty,
                "stock_mm": row.stock_mm,
                "unit_mass_g": row.unit_mass_g,
                "total_mass_g": row.total_mass_g,
                "volume_mm3": row.volume_mm3,
            })
        })
        .collect();
    serde_json::to_string_pretty(&items)
        .map_err(|err| format!("BOM JSON serialization failed: {err}"))
}

/// Aggregate all bodies of `part` into a grouped [`BomReport`].
///
/// `default_density_kg_m3` is used whenever a body's name does not contain a
/// recognized material hint (`ss304`, `ss316`, `al6061`, `al7075`, `ti6al4v`,
/// `delrin`, `cfrp`). `format` is `"csv"` or `"json"`.
pub(crate) fn compute_bom(
    part: &Part,
    default_density_kg_m3: f64,
    format: &str,
) -> Result<BomReport, String> {
    let fallback_density = if default_density_kg_m3.is_finite() && default_density_kg_m3 > 0.0 {
        default_density_kg_m3
    } else {
        0.0
    };

    let realized = part.realized_bodies()?;
    let mut rows: Vec<BomRow> = Vec::new();
    let mut index_by_key: HashMap<(String, [i64; 3]), usize> = HashMap::new();

    for (idx, solid) in realized.iter().enumerate() {
        let name = part
            .bodies
            .get(idx)
            .and_then(|inst| inst.name.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| format!("Body {}", idx + 1), str::to_owned);

        let (volume_mm3, dims) = body_volume_and_bbox(solid.brep());
        let density_kg_m3 = density_hint_kg_m3(&name).unwrap_or(fallback_density);
        // 1 m^3 = 1e9 mm^3, 1 kg = 1000 g => volume_mm3 * density_kg_m3 * 1e-6 g.
        let unit_mass_g = volume_mm3 * density_kg_m3 * 1.0e-6;
        let key = (name.clone(), canonical_bbox_key(dims));

        if let Some(&row_idx) = index_by_key.get(&key) {
            let row = &mut rows[row_idx];
            row.qty += 1;
            row.total_mass_g += unit_mass_g;
            row.unit_mass_g = row.total_mass_g / (row.qty as f64);
            row.body_indices.push(idx);
        } else {
            let stock_mm = format!("{:.1}x{:.1}x{:.1}", dims[0], dims[1], dims[2]);
            index_by_key.insert(key, rows.len());
            rows.push(BomRow {
                part: name,
                qty: 1,
                stock_mm,
                unit_mass_g,
                total_mass_g: unit_mass_g,
                volume_mm3,
                body_indices: vec![idx],
            });
        }
    }

    let total_mass_g = rows.iter().map(|r| r.total_mass_g).sum();
    let part_count = rows.iter().map(|r| r.qty).sum();
    let formatted = match format {
        "json" => format_bom_json(&rows)?,
        _ => format_bom_csv(&rows),
    };

    Ok(BomReport { rows, formatted, total_mass_g, part_count })
}

fn write_bom_file(
    output_folder: &str,
    output_file: &str,
    format: &str,
    content: &str,
) -> Result<(), String> {
    let folder = output_folder.trim();
    if folder.is_empty() {
        return Ok(());
    }
    let dir = Path::new(folder);
    std::fs::create_dir_all(dir)
        .map_err(|err| format!("BOM failed to create directory {}: {err}", dir.display()))?;
    let file_name = output_file.trim();
    let file_name = if file_name.is_empty() {
        if format == "json" { "bom.json" } else { "bom.csv" }
    } else {
        file_name
    };
    let path = dir.join(file_name);
    std::fs::write(&path, content)
        .map_err(|err| format!("BOM failed to write {}: {err}", path.display()))
}

/// Registered for the `bom` contract id.
pub(crate) struct BomNode;

impl BuiltinNode for BomNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["bom"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("BOM has no shape input".into());
        };

        let format = nodecraft_node_contract::resolve_choice_value("bom", node.values, "format")?;
        let output_file = contract_text("bom", node.values, "outputFile");
        let output_folder = contract_text("bom", node.values, "outputFolder");
        let density = contract_number("bom", node.values, "density");

        let report = compute_bom(source.as_ref(), density, format)?;
        write_bom_file(output_folder.as_ref(), output_file.as_ref(), format, &report.formatted)?;

        Ok((*source).clone())
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        part: &Part,
        _ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        let format = nodecraft_node_contract::resolve_choice_value("bom", node.values, "format")?;
        let density = contract_number("bom", node.values, "density");
        Ok(compute_bom(part, density, format)?.data_outputs().into_iter().collect())
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let format =
            nodecraft_node_contract::resolve_choice_value("bom", node.values, "format").ok()?;
        let density = contract_number("bom", node.values, "density");
        let report = compute_bom(part, density, format).ok()?;
        let mut out = std::collections::BTreeMap::new();
        out.insert("part_count".into(), serde_json::json!(report.part_count));
        out.insert("unique_parts".into(), serde_json::json!(report.rows.len()));
        out.insert(
            "total_mass_g".into(),
            serde_json::json!((report.total_mass_g * 100.0).round() / 100.0),
        );
        out.insert("table".into(), serde_json::json!(report.formatted));
        if let Ok(bom_val) = serde_json::to_value(&report) {
            out.insert("_bom_report".into(), bom_val);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_solidcore::SolidBody;

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestBomEval {
        input: Option<Arc<Part>>,
    }

    impl PartEval for TestBomEval {
        fn input_part(&mut self, _ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            Ok(self.input.clone())
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in BomNode tests")
        }

        fn input_state(&mut self, _port: &str) -> InputState {
            if self.input.is_some() { InputState::Active } else { InputState::Unconnected }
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
            crate::node_task::execute_exact(task, "bom-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, _warnings: Vec<String>) {}

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    fn named_assembly() -> Part {
        let mut part = Part::from_bodies(vec![
            SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([25.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([0.0, 30.0, 0.0], [20.0, 10.0, 5.0])),
        ]);
        part.bodies[0].name = Some("PRT-001 — Upper Arm [al6061, cnc]".to_owned());
        part.bodies[1].name = Some("PRT-001 — Upper Arm [al6061, cnc]".to_owned());
        part.bodies[2].name = Some("M4x12 SHCS".to_owned());
        part
    }

    #[test]
    fn groups_duplicate_bodies_and_computes_mass_with_material_hints() {
        let assembly = named_assembly();
        let report = compute_bom(&assembly, 7850.0, "csv").expect("bom compute");

        assert_eq!(report.rows.len(), 2, "two distinct part groups expected");
        assert_eq!(report.part_count, 3, "total quantity across all rows");

        let arm = &report.rows[0];
        assert_eq!(arm.part, "PRT-001 — Upper Arm [al6061, cnc]");
        assert_eq!(arm.qty, 2);
        assert_eq!(arm.stock_mm, "10.0x10.0x10.0");
        // 1000 mm^3 of al6061 (2700 kg/m^3) = 2.70 g each, 5.40 g total.
        assert!((arm.unit_mass_g - 2.70).abs() < 1.0e-2, "unit_mass_g={}", arm.unit_mass_g);
        assert!((arm.total_mass_g - 5.40).abs() < 1.0e-2, "total_mass_g={}", arm.total_mass_g);

        let bolt = &report.rows[1];
        assert_eq!(bolt.part, "M4x12 SHCS");
        assert_eq!(bolt.qty, 1);
        assert_eq!(bolt.stock_mm, "20.0x10.0x5.0");
        // 1000 mm^3 at default density 7850 kg/m^3 = 7.85 g.
        assert!((bolt.unit_mass_g - 7.85).abs() < 1.0e-2, "unit_mass_g={}", bolt.unit_mass_g);
        assert!(
            (report.total_mass_g - (5.40 + 7.85)).abs() < 1.0e-2,
            "total_mass_g={}",
            report.total_mass_g
        );

        // Verify CSV formatting and quoting.
        assert!(
            report.formatted.starts_with("Part,Qty,Stock_mm,UnitMass_g,TotalMass_g,Volume_mm3\n")
        );
        assert!(
            report.formatted.contains("\"PRT-001 — Upper Arm [al6061, cnc]\",2,10.0x10.0x10.0,")
        );
        assert!(report.formatted.contains("M4x12 SHCS,1,20.0x10.0x5.0,"));

        // Verify data outputs.
        let outputs = report.data_outputs();
        assert_eq!(outputs.len(), 3);
        assert_eq!(outputs[0].0, "rows");
        assert_eq!(outputs[1].0, "totalMass");
        assert_eq!(outputs[2], ("partCount".to_owned(), DataValue::Number(3.0)));
    }

    #[test]
    fn json_format_serializes_grouped_rows() {
        let assembly = named_assembly();
        let report = compute_bom(&assembly, 7850.0, "json").expect("bom json");
        let parsed: serde_json::Value =
            serde_json::from_str(&report.formatted).expect("valid bom json");
        let arr = parsed.as_array().expect("json array");
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["qty"], serde_json::json!(2));
        assert_eq!(arr[0]["part"], serde_json::json!("PRT-001 — Upper Arm [al6061, cnc]"));
        assert_eq!(arr[1]["qty"], serde_json::json!(1));
    }

    #[test]
    fn bom_node_writes_file_to_temp_dir_and_passes_part_through() {
        let dir = std::env::temp_dir().join(format!("sn-bom-node-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let assembly = named_assembly();
        let mut ctx = TestBomEval { input: Some(Arc::new(assembly)) };
        let values = serde_json::json!({
            "format": "csv",
            "outputFile": "assembly_bom.csv",
            "outputFolder": dir.to_string_lossy(),
            "density": 7850.0
        });
        let view = NodeView::new("bom-1", "bom", &values, false);
        let out = BomNode.evaluate(view, &mut ctx).expect("bom evaluate");

        assert_eq!(out.bodies.len(), 3, "input Part must pass through unchanged");

        let written = dir.join("assembly_bom.csv");
        assert!(written.is_file(), "expected BOM file at {}", written.display());
        let contents = std::fs::read_to_string(&written).expect("read written bom");
        assert!(contents.starts_with("Part,Qty,Stock_mm,UnitMass_g,TotalMass_g,Volume_mm3\n"));
        assert!(contents.contains(",2,10.0x10.0x10.0,"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
