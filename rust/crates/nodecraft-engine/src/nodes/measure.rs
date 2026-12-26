//! Measure: compute exact mass properties, surface area, bounding box, and
//! center of mass of a Part while passing the geometry through unchanged.

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

/// Chord tolerance (mm) used when tessellating curved B-rep faces for mass and
/// surface-area integration.
const MEASURE_TESSELLATION_TOLERANCE_MM: f64 = 0.01;

/// Physical measurements of a [`Part`] in millimeters and kilograms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PartMeasurements {
    pub volume_mm3: f64,
    pub area_mm2: f64,
    pub mass_kg: f64,
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: [f64; 3],
    pub com: [f64; 3],
}

/// Compute volume, surface area, mass, axis-aligned bounding box, and center of
/// mass from the realized B-rep bodies of `part`.
///
/// Uses exact signed-tetrahedron integration over full-proof tessellated faces
/// (`nodecraft_layers::tessellate_for_export`) shifted to each body's bounding
/// center for numerical stability. Empty parts return zeroed measurements.
pub(crate) fn compute_part_measurements(part: &Part, density_g_cm3: f64) -> PartMeasurements {
    if part.bodies.is_empty() {
        return PartMeasurements::default();
    }
    let Ok(realized) = part.realized_bodies() else {
        return PartMeasurements::default();
    };
    if realized.is_empty() {
        return PartMeasurements::default();
    }

    let mut total_volume = 0.0_f64;
    let mut total_area = 0.0_f64;
    let mut weighted_com = [0.0_f64; 3];
    let mut area_weighted_com = [0.0_f64; 3];

    let mut global_min = [f64::INFINITY; 3];
    let mut global_max = [f64::NEG_INFINITY; 3];
    let mut has_bounds = false;

    for solid in &realized {
        let brep = solid.brep();
        let body_bounds = brep.bounds();
        if let Some((bmin, bmax)) = body_bounds {
            has_bounds = true;
            for axis in 0..3 {
                global_min[axis] = global_min[axis].min(bmin[axis]);
                global_max[axis] = global_max[axis].max(bmax[axis]);
            }
        }

        let Ok(tess) =
            nodecraft_layers::tessellate_for_export(brep, MEASURE_TESSELLATION_TOLERANCE_MM)
        else {
            continue;
        };

        let ref_pt = body_bounds.map_or([0.0; 3], |(lo, hi)| {
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
        });

        let mut body_vol6 = 0.0_f64;
        let mut body_area = 0.0_f64;
        let mut body_com_moment = [0.0_f64; 3];
        let mut body_area_moment = [0.0_f64; 3];

        for face_plan in &tess.plan.faces {
            let positions = &face_plan.positions;
            if body_bounds.is_none() {
                for p in positions {
                    has_bounds = true;
                    global_min[0] = global_min[0].min(p.x);
                    global_min[1] = global_min[1].min(p.y);
                    global_min[2] = global_min[2].min(p.z);
                    global_max[0] = global_max[0].max(p.x);
                    global_max[1] = global_max[1].max(p.y);
                    global_max[2] = global_max[2].max(p.z);
                }
            }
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

                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cross_edges = cross3(e1, e2);
                let tri_area = 0.5 * length3(cross_edges);
                if tri_area > 0.0 && tri_area.is_finite() {
                    body_area += tri_area;
                    for axis in 0..3 {
                        let tri_center = (a[axis] + b[axis] + c[axis]) / 3.0;
                        body_area_moment[axis] += tri_area * tri_center;
                    }
                }

                // Signed 6 * volume of tetrahedron (ref_pt, p0, p1, p2).
                let v6 = dot3(a, cross3(b, c));
                if v6.is_finite() {
                    body_vol6 += v6;
                    for axis in 0..3 {
                        body_com_moment[axis] += v6 * 0.25 * (a[axis] + b[axis] + c[axis]);
                    }
                }
            }
        }

        let body_vol = (body_vol6 / 6.0).abs();
        total_volume += body_vol;
        total_area += body_area;

        if body_vol6.abs() > 1.0e-12 {
            // Sign of `body_vol6` cancels with sign of `body_com_moment`.
            let body_com = [
                ref_pt[0] + body_com_moment[0] / body_vol6,
                ref_pt[1] + body_com_moment[1] / body_vol6,
                ref_pt[2] + body_com_moment[2] / body_vol6,
            ];
            for axis in 0..3 {
                weighted_com[axis] += body_vol * body_com[axis];
            }
        }
        if body_area > 1.0e-12 {
            let area_com = [
                ref_pt[0] + body_area_moment[0] / body_area,
                ref_pt[1] + body_area_moment[1] / body_area,
                ref_pt[2] + body_area_moment[2] / body_area,
            ];
            for axis in 0..3 {
                area_weighted_com[axis] += body_area * area_com[axis];
            }
        }
    }

    let (min, max, size) = if has_bounds {
        (
            global_min,
            global_max,
            [
                (global_max[0] - global_min[0]).max(0.0),
                (global_max[1] - global_min[1]).max(0.0),
                (global_max[2] - global_min[2]).max(0.0),
            ],
        )
    } else {
        ([0.0; 3], [0.0; 3], [0.0; 3])
    };

    let com = if total_volume > 1.0e-12 {
        [
            weighted_com[0] / total_volume,
            weighted_com[1] / total_volume,
            weighted_com[2] / total_volume,
        ]
    } else if total_area > 1.0e-12 {
        [
            area_weighted_com[0] / total_area,
            area_weighted_com[1] / total_area,
            area_weighted_com[2] / total_area,
        ]
    } else if has_bounds {
        [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])]
    } else {
        [0.0; 3]
    };

    let density =
        if density_g_cm3.is_finite() && density_g_cm3 > 0.0 { density_g_cm3 } else { 0.0 };
    // 1 cm^3 = 1000 mm^3, 1 kg = 1000 g => volume_mm3 * density_g_cm3 * 1e-6 kg.
    let mass_kg = total_volume * density * 1.0e-6;

    PartMeasurements {
        volume_mm3: total_volume,
        area_mm2: total_area,
        mass_kg,
        min,
        max,
        size,
        com,
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn length3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Registered for the `measure` contract id.
pub(crate) struct Measure;

/// `part` measured with the density stored on `node`, in g/cm3 or (above 50) kg/m3.
fn measurements(node: NodeView<'_>, part: &Part) -> PartMeasurements {
    let raw_density = crate::contract_number("measure", node.values, "density");
    let density_g_cm3 = if raw_density > 50.0 { raw_density / 1000.0 } else { raw_density };
    compute_part_measurements(part, density_g_cm3)
}

impl BuiltinNode for Measure {
    fn node_types(&self) -> &'static [&'static str] {
        &["measure"]
    }

    fn evaluate(&self, _node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("Measure has no shape input".into());
        };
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
        use crate::data_eval::DataValue::{Number, Vec3};
        let m = measurements(node, part);
        if m.area_mm2 <= 0.0 {
            return Err("there is no body to measure".into());
        }
        let mut out: super::DataOutputs = [
            ("mass", m.mass_kg * 1000.0),
            ("volume", m.volume_mm3),
            ("area", m.area_mm2),
            ("sizeX", m.size[0]),
            ("sizeY", m.size[1]),
            ("sizeZ", m.size[2]),
            ("minZ", m.min[2]),
            ("maxZ", m.max[2]),
            ("comX", m.com[0]),
            ("comY", m.com[1]),
            ("comZ", m.com[2]),
        ]
        .into_iter()
        .map(|(port, value)| (port.to_owned(), Number(value)))
        .collect();
        // The same size and centre of mass as points, for fields that take one.
        out.insert("bbox".into(), Vec3(m.size));
        out.insert("com".into(), Vec3(m.com));
        Ok(out)
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let m = measurements(node, part);
        let mut out = std::collections::BTreeMap::new();
        out.insert("volume_mm3".into(), serde_json::json!((m.volume_mm3 * 100.0).round() / 100.0));
        out.insert("area_mm2".into(), serde_json::json!((m.area_mm2 * 100.0).round() / 100.0));
        out.insert(
            "mass_g".into(),
            serde_json::json!((m.mass_kg * 1000.0 * 100.0).round() / 100.0),
        );
        out.insert(
            "bbox_mm".into(),
            serde_json::json!(format!("{:.1} × {:.1} × {:.1}", m.size[0], m.size[1], m.size[2])),
        );
        out.insert(
            "com_mm".into(),
            serde_json::json!(format!("({:.1}, {:.1}, {:.1})", m.com[0], m.com[1], m.com[2])),
        );
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_solidcore::scx_make;
    use nodecraft_solidcore::scx_num::frame::Frame;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};

    fn test_cylinder(origin: [f64; 3], radius: f64, height: f64) -> nodecraft_solidcore::Brep {
        let frame = Frame::new(Point3::new(origin[0], origin[1], origin[2]), Vec3::Z, Vec3::X)
            .expect("cylinder frame");
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
        })
        .expect("cylinder");
        nodecraft_solidcore::Brep::new(made.body)
    }

    #[test]
    fn empty_part_returns_zero_measurements() {
        let m = compute_part_measurements(&Part::empty(), 7.93);
        assert_eq!(m, PartMeasurements::default());
    }

    #[test]
    fn box_measurements_match_exact_volume_area_mass_bbox_and_com() {
        let part = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let m = compute_part_measurements(&part, 7.93);
        assert!((m.volume_mm3 - 1000.0).abs() < 1.0e-3, "volume={}", m.volume_mm3);
        assert!((m.area_mm2 - 600.0).abs() < 1.0e-3, "area={}", m.area_mm2);
        assert!((m.mass_kg - 0.00793).abs() < 1.0e-7, "mass={}", m.mass_kg);
        for axis in 0..3 {
            assert!((m.min[axis] - 0.0).abs() < 1.0e-3, "min={:?}", m.min);
            assert!((m.max[axis] - 10.0).abs() < 1.0e-3, "max={:?}", m.max);
            assert!((m.size[axis] - 10.0).abs() < 1.0e-3, "size={:?}", m.size);
            assert!((m.com[axis] - 5.0).abs() < 1.0e-3, "com={:?}", m.com);
        }
    }

    #[test]
    fn translated_box_updates_bbox_and_com() {
        let base = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 20.0, 30.0]));
        let moved = base.translated([100.0, -50.0, 25.0], [0.0; 3]);
        let m = compute_part_measurements(&moved, 2.70);
        assert!((m.volume_mm3 - 6000.0).abs() < 1.0e-2, "volume={}", m.volume_mm3);
        assert!((m.area_mm2 - 2200.0).abs() < 1.0e-2, "area={}", m.area_mm2);
        assert!((m.mass_kg - 0.0162).abs() < 1.0e-6, "mass={}", m.mass_kg);
        assert!((m.com[0] - 105.0).abs() < 1.0e-2, "com={:?}", m.com);
        assert!((m.com[1] - (-40.0)).abs() < 1.0e-2, "com={:?}", m.com);
        assert!((m.com[2] - 40.0).abs() < 1.0e-2, "com={:?}", m.com);
        assert!((m.size[0] - 10.0).abs() < 1.0e-2, "size={:?}", m.size);
        assert!((m.size[1] - 20.0).abs() < 1.0e-2, "size={:?}", m.size);
        assert!((m.size[2] - 30.0).abs() < 1.0e-2, "size={:?}", m.size);
    }

    #[test]
    fn cylinder_measurements_match_analytic_values() {
        let radius = 5.0_f64;
        let height = 20.0_f64;
        let part = Part::from_brep(test_cylinder([0.0, 0.0, 0.0], radius, height));
        let m = compute_part_measurements(&part, 7.93);

        let expected_vol = std::f64::consts::PI * radius * radius * height;
        let expected_area = 2.0 * std::f64::consts::PI * radius * radius
            + 2.0 * std::f64::consts::PI * radius * height;
        let expected_mass = expected_vol * 7.93 * 1.0e-6;

        assert!(
            (m.volume_mm3 - expected_vol).abs() / expected_vol < 0.01,
            "volume={} expected={expected_vol}",
            m.volume_mm3
        );
        assert!(
            (m.area_mm2 - expected_area).abs() / expected_area < 0.01,
            "area={} expected={expected_area}",
            m.area_mm2
        );
        assert!(
            (m.mass_kg - expected_mass).abs() / expected_mass < 0.01,
            "mass={} expected={expected_mass}",
            m.mass_kg
        );
        assert!((m.size[0] - 10.0).abs() < 0.05, "size={:?}", m.size);
        assert!((m.size[1] - 10.0).abs() < 0.05, "size={:?}", m.size);
        assert!((m.size[2] - 20.0).abs() < 0.05, "size={:?}", m.size);
        assert!(m.com[0].abs() < 0.05, "com={:?}", m.com);
        assert!(m.com[1].abs() < 0.05, "com={:?}", m.com);
        assert!((m.com[2] - 10.0).abs() < 0.05, "com={:?}", m.com);
    }
}
