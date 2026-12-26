//! Select Body: extract one or more bodies from a multi-body Part by index,
//! volume, elevation, or name.

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex};

/// Registered for the `selectbody` contract id.
pub(crate) struct SelectBody;

/// Filter `source.bodies` according to `selectbody` contract fields (`mode`,
/// `index`, `name`) and return a `Part` containing only the matched bodies.
pub(crate) fn filter_bodies(source: &Part, values: &serde_json::Value) -> Result<Part, String> {
    if source.bodies.is_empty() {
        return Err("Select Body input has no bodies".into());
    }

    let mode = nodecraft_node_contract::resolve_choice_value("selectbody", values, "mode")
        .unwrap_or("index");

    let selected =
        match mode {
            "index" => {
                let raw = crate::contract_number("selectbody", values, "index");
                let idx = if raw.is_finite() && raw >= 0.0 { raw.round() as usize } else { 0 };
                let body = source.bodies.get(idx).ok_or_else(|| {
                    format!(
                        "Select Body index {idx} is out of range (input has {} bodies)",
                        source.bodies.len()
                    )
                })?;
                vec![body.clone()]
            }
            "largest" | "smallest" => {
                let realized = source.realized_bodies()?;
                let want_largest = mode == "largest";
                let mut best: Option<(usize, f64)> = None;
                for (idx, solid) in realized.iter().enumerate() {
                    let metric = body_volume_metric(solid.brep());
                    let better = best.is_none_or(|(_, best_v)| {
                        if want_largest { metric > best_v } else { metric < best_v }
                    });
                    if better {
                        best = Some((idx, metric));
                    }
                }
                let (idx, _) =
                    best.ok_or_else(|| "Select Body found no measurable bodies".to_owned())?;
                vec![source.bodies[idx].clone()]
            }
            "topmost" | "bottommost" => {
                let realized = source.realized_bodies()?;
                let want_top = mode == "topmost";
                let mut best: Option<(usize, f64, f64)> = None;
                for (idx, solid) in realized.iter().enumerate() {
                    let (min, max) = solid.brep().bounds().unwrap_or(([0.0; 3], [0.0; 3]));
                    let primary = if want_top { max[2] } else { min[2] };
                    let center_z = 0.5 * (min[2] + max[2]);
                    let better = best.is_none_or(|(_, best_p, best_c)| {
                        if want_top {
                            primary > best_p + 1.0e-6
                                || ((primary - best_p).abs() <= 1.0e-6 && center_z > best_c)
                        } else {
                            primary < best_p - 1.0e-6
                                || ((primary - best_p).abs() <= 1.0e-6 && center_z < best_c)
                        }
                    });
                    if better {
                        best = Some((idx, primary, center_z));
                    }
                }
                let (idx, _, _) =
                    best.ok_or_else(|| "Select Body found no positioned bodies".to_owned())?;
                vec![source.bodies[idx].clone()]
            }
            "name" => {
                let query = crate::contract_text("selectbody", values, "matchName");
                let needle = query.trim().to_ascii_lowercase();
                if needle.is_empty() {
                    source.bodies.clone()
                } else {
                    let matched: Vec<_> = source
                        .bodies
                        .iter()
                        .filter(|body| {
                            body.name
                                .as_deref()
                                .is_some_and(|name| name.to_ascii_lowercase().contains(&needle))
                        })
                        .cloned()
                        .collect();
                    if matched.is_empty() {
                        return Err(format!("Select Body: no body matched name {query:?}"));
                    }
                    matched
                }
            }
            other => return Err(format!("Select Body: unsupported mode {other:?}")),
        };

    Ok(Part {
        bodies: selected,
        sketches: Vec::new(),
        datums: Vec::new(),
        physics: None,
        optics: None,
    })
}

/// Measure a body's volume for `largest` / `smallest` ranking, falling back to
/// bounding-box volume if exact tessellation returns zero (e.g. sheet bodies).
fn body_volume_metric(brep: &nodecraft_solidcore::Brep) -> f64 {
    if let Ok(tess) = nodecraft_layers::tessellate_for_export(brep, 0.05) {
        let ref_pt = brep.bounds().map_or([0.0; 3], |(lo, hi)| {
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]
        });
        let mut vol6 = 0.0_f64;
        for face in &tess.plan.faces {
            let pts = &face.positions;
            for &[i0, i1, i2] in &face.triangles {
                let (Some(p0), Some(p1), Some(p2)) =
                    (pts.get(i0 as usize), pts.get(i1 as usize), pts.get(i2 as usize))
                else {
                    continue;
                };
                let a = [p0.x - ref_pt[0], p0.y - ref_pt[1], p0.z - ref_pt[2]];
                let b = [p1.x - ref_pt[0], p1.y - ref_pt[1], p1.z - ref_pt[2]];
                let c = [p2.x - ref_pt[0], p2.y - ref_pt[1], p2.z - ref_pt[2]];
                let bc = [
                    b[1] * c[2] - b[2] * c[1],
                    b[2] * c[0] - b[0] * c[2],
                    b[0] * c[1] - b[1] * c[0],
                ];
                vol6 += a[0] * bc[0] + a[1] * bc[1] + a[2] * bc[2];
            }
        }
        let vol = (vol6 / 6.0).abs();
        if vol > 1.0e-12 && vol.is_finite() {
            return vol;
        }
    }
    brep.bounds().map_or(0.0, |(lo, hi)| {
        ((hi[0] - lo[0]).max(0.0)) * ((hi[1] - lo[1]).max(0.0)) * ((hi[2] - lo[2]).max(0.0))
    })
}

impl BuiltinNode for SelectBody {
    fn node_types(&self) -> &'static [&'static str] {
        &["selectbody"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape", "a"])? else {
            return Err("Select Body has no shape input".into());
        };
        filter_bodies(&source, node.values)
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "a"]).map(|link| link.from.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn multi_body_part() -> Part {
        // Three boxes with distinct sizes, elevations, and names:
        // 0: small, bottom (z in [0, 5]), volume = 125
        // 1: large, middle (z in [10, 30]), volume = 8000
        // 2: medium, top   (z in [40, 50]), volume = 1000
        let mut p0 = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [5.0, 5.0, 5.0]));
        p0.bodies[0].name = Some("BasePlate".to_owned());

        let mut p1 = Part::from_brep(crate::scx_test_box([0.0, 0.0, 10.0], [20.0, 20.0, 20.0]));
        p1.bodies[0].name = Some("MainHousing".to_owned());

        let mut p2 = Part::from_brep(crate::scx_test_box([0.0, 0.0, 40.0], [10.0, 10.0, 10.0]));
        p2.bodies[0].name = Some("TopCap".to_owned());

        Part {
            bodies: vec![p0.bodies.remove(0), p1.bodies.remove(0), p2.bodies.remove(0)],
            sketches: Vec::new(),
            datums: Vec::new(),
            physics: None,
            optics: None,
        }
    }

    #[test]
    fn select_by_index() {
        let part = multi_body_part();
        let out = filter_bodies(&part, &serde_json::json!({ "mode": "index", "index": 1 }))
            .expect("index 1");
        assert_eq!(out.bodies.len(), 1);
        assert_eq!(out.bodies[0].name.as_deref(), Some("MainHousing"));

        let err = filter_bodies(&part, &serde_json::json!({ "mode": "index", "index": 9 }));
        assert!(err.is_err(), "out-of-range index should error");
    }

    #[test]
    fn select_largest_and_smallest() {
        let part = multi_body_part();
        let largest =
            filter_bodies(&part, &serde_json::json!({ "mode": "largest" })).expect("largest");
        assert_eq!(largest.bodies.len(), 1);
        assert_eq!(largest.bodies[0].name.as_deref(), Some("MainHousing"));

        let smallest =
            filter_bodies(&part, &serde_json::json!({ "mode": "smallest" })).expect("smallest");
        assert_eq!(smallest.bodies.len(), 1);
        assert_eq!(smallest.bodies[0].name.as_deref(), Some("BasePlate"));
    }

    #[test]
    fn select_topmost_and_bottommost() {
        let part = multi_body_part();
        let top = filter_bodies(&part, &serde_json::json!({ "mode": "topmost" })).expect("topmost");
        assert_eq!(top.bodies.len(), 1);
        assert_eq!(top.bodies[0].name.as_deref(), Some("TopCap"));

        let bottom =
            filter_bodies(&part, &serde_json::json!({ "mode": "bottommost" })).expect("bottommost");
        assert_eq!(bottom.bodies.len(), 1);
        assert_eq!(bottom.bodies[0].name.as_deref(), Some("BasePlate"));
    }

    #[test]
    fn select_by_name() {
        let part = multi_body_part();
        let matched =
            filter_bodies(&part, &serde_json::json!({ "mode": "name", "matchName": "housing" }))
                .expect("name match");
        assert_eq!(matched.bodies.len(), 1);
        assert_eq!(matched.bodies[0].name.as_deref(), Some("MainHousing"));

        let missing = filter_bodies(
            &part,
            &serde_json::json!({ "mode": "name", "matchName": "nonexistent" }),
        );
        assert!(missing.is_err(), "unmatched name should error");
    }
}
