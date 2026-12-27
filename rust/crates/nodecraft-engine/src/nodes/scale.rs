//! Scale: scale an exact Part uniformly or per axis about a center point.

use std::sync::Arc;

use nodecraft_solidcore::SolidBody;
use nodecraft_solidcore::scx_num::math::Affine;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};

use super::{BuiltinNode, NodeView, PartEval};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::sketch::{CurveKind, Sketch, Vec2, catmull_rom_to_nurbs};
use crate::{Part, RequestIndex, SketchOutput};

/// Registered for the `scale` contract id.
pub(crate) struct Scale;

impl BuiltinNode for Scale {
    fn node_types(&self) -> &'static [&'static str] {
        &["scale"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(source) = ctx.input_part(&["shape"])? else {
            return Err("Scale has no shape input".into());
        };
        if source.bodies.is_empty() && source.sketches.is_empty() {
            return Err("Scale source Part is empty".into());
        }

        let uniform = crate::contract_bool("scale", node.values, "uniform");
        let (sx, sy, sz) = if uniform {
            let factor = crate::contract_number("scale", node.values, "factor");
            (factor, factor, factor)
        } else {
            (
                crate::contract_number("scale", node.values, "scaleX"),
                crate::contract_number("scale", node.values, "scaleY"),
                crate::contract_number("scale", node.values, "scaleZ"),
            )
        };
        if !sx.is_finite()
            || !sy.is_finite()
            || !sz.is_finite()
            || sx <= 0.0
            || sy <= 0.0
            || sz <= 0.0
        {
            return Err(format!(
                "Scale factors must be finite and positive (got [{sx}, {sy}, {sz}])"
            ));
        }

        let cx = crate::contract_number("scale", node.values, "centerX");
        let cy = crate::contract_number("scale", node.values, "centerY");
        let cz = crate::contract_number("scale", node.values, "centerZ");
        if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() {
            return Err(format!("Scale center must be finite (got [{cx}, {cy}, {cz}])"));
        }

        if (sx - 1.0).abs() < 1.0e-12 && (sy - 1.0).abs() < 1.0e-12 && (sz - 1.0).abs() < 1.0e-12 {
            if let Some(first) = source.sketches.first() {
                ctx.publish_sketch(node, Arc::new(first.realized()));
            }
            return Ok((*source).clone());
        }

        let is_uniform = (sx - sy).abs() < 1.0e-12 && (sy - sz).abs() < 1.0e-12;
        let solids = source.realized_bodies()?;
        let bodies = if solids.is_empty() {
            Vec::new()
        } else {
            let result = ctx.execute_warned(ExactNodeTask::custom(move |_kernel| {
                let affine = if is_uniform {
                    Affine::uniform_scaling(Point3::new(cx, cy, cz), sx)
                        .map_err(|error| format!("scale: {error}"))?
                } else {
                    Affine::from_axes(
                        Vec3::new(sx, 0.0, 0.0),
                        Vec3::new(0.0, sy, 0.0),
                        Vec3::new(0.0, 0.0, sz),
                        Point3::new(cx * (1.0 - sx), cy * (1.0 - sy), cz * (1.0 - sz)),
                    )
                };
                let doc = nodecraft_kernel_profile::document();
                let mut scaled_bodies = Vec::with_capacity(solids.len());
                for solid in solids {
                    let brep = solid.brep();
                    let mut draft = brep.inner().edit();
                    draft.transform(&affine, &doc).map_err(|error| format!("scale: {error}"))?;
                    let (out, _) = draft.finish(&doc).map_err(|error| format!("scale: {error}"))?;
                    scaled_bodies.push(SolidBody::new(brep.with_inner(out)));
                }
                Ok(TaskResult::from(NodeOutput::Shapes(scaled_bodies)))
            }))?;
            ctx.warn(result.warnings);
            let scaled = result
                .output
                .into_shapes()
                .ok_or_else(|| "Scale task returned no shapes".to_owned())?;
            scaled
                .into_iter()
                .zip(source.bodies.iter())
                .map(|(body, orig)| crate::BodyInstance {
                    body,
                    placement: nodecraft_exact::Placement::identity(),
                    realized: Default::default(),
                    source: None,
                    source_body: 0,
                    name: orig.name.clone(),
                    color: orig.color,
                    material: orig.material,
                    provenance: orig.provenance.clone(),
                    face_origins: orig.face_origins.clone(),
                })
                .collect()
        };

        let mut sketches = Vec::with_capacity(source.sketches.len());
        for sketch_inst in &source.sketches {
            let realized = sketch_inst.realized();
            let (scaled_out, placement) =
                scale_sketch_output(&realized, [sx, sy, sz], [cx, cy, cz])?;
            sketches.push(crate::SketchInstance { output: Arc::new(scaled_out), placement });
        }
        if let Some(first) = sketches.first() {
            ctx.publish_sketch(node, Arc::new(first.realized()));
        }

        Ok(Part { bodies, sketches, datums: source.datums.clone(), physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        2
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index.first_incoming_any(node.id, &["shape", "profile"]).map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        super::input_layout(inputs, "shape").map(<[String]>::to_vec)
    }
}

fn scale_sketch_output(
    source: &SketchOutput,
    [sx, sy, sz]: [f64; 3],
    [cx, cy, cz]: [f64; 3],
) -> Result<(SketchOutput, nodecraft_exact::Placement), String> {
    let scale_affine = nodecraft_exact::Affine3::from_linear_translation(
        [[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, sz]],
        [cx * (1.0 - sx), cy * (1.0 - sy), cz * (1.0 - sz)],
    );

    // 3D curve / spline / helix paths: bake world-space scale directly.
    if source.path_3d.is_some() || source.path_3d_fit.is_some() {
        let composed = scale_affine.compose(source.matrix());
        let path_3d = source
            .path_3d
            .as_ref()
            .map(|pts| pts.iter().map(|&p| composed.apply_point(p)).collect());
        let path_3d_fit = source
            .path_3d_fit
            .as_ref()
            .map(|pts| pts.iter().map(|&p| composed.apply_point(p)).collect());
        return Ok((
            SketchOutput {
                sketch: Sketch::new(),
                profiles: Vec::new(),
                offset: [0.0; 3],
                rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                path_3d,
                path_3d_fit,
                helix: None,
                curves: None,
            },
            nodecraft_exact::Placement::identity(),
        ));
    }

    // 2D sketch: build an orthonormal frame on the scaled plane and bake the
    // 2D linear map (including non-uniform stretch/shear) into the sketch curves
    // so downstream `record_geometry()` stays exact and orthonormal.
    let m = source.matrix();
    let lin = m.linear();
    let x_col = [lin[0][0] * sx, lin[1][0] * sy, lin[2][0] * sz];
    let y_col = [lin[0][1] * sx, lin[1][1] * sy, lin[2][1] * sz];
    let origin = scale_affine.apply_point(m.translation());

    let dot3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross3 = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };

    let lx = dot3(x_col, x_col).sqrt();
    if !lx.is_finite() || lx <= 1.0e-12 {
        return Err("Scale produced a degenerate sketch X axis".into());
    }
    let ux = [x_col[0] / lx, x_col[1] / lx, x_col[2] / lx];
    let shear = dot3(y_col, ux);
    let y_perp = [y_col[0] - shear * ux[0], y_col[1] - shear * ux[1], y_col[2] - shear * ux[2]];
    let ly = dot3(y_perp, y_perp).sqrt();
    if !ly.is_finite() || ly <= 1.0e-12 {
        return Err("Scale produced a degenerate sketch Y axis".into());
    }
    let uy = [y_perp[0] / ly, y_perp[1] / ly, y_perp[2] / ly];
    let uz = cross3(ux, uy);

    let map_2d = |p: Vec2| Vec2::new(p.x * lx + p.y * shear, p.y * ly);
    let is_2d_uniform = (lx - ly).abs() <= 1.0e-9 && shear.abs() <= 1.0e-9;

    let mut scaled = source.sketch.clone();
    let orig_points: Vec<Vec2> = scaled.points.iter().map(|p| p.pos).collect();
    for pt in &mut scaled.points {
        pt.pos = map_2d(pt.pos);
    }

    let curve_count = scaled.curves.len();
    for ci in 0..curve_count {
        let kind = scaled.curves[ci].kind.clone();
        match kind {
            CurveKind::Circle { c, r } => {
                if is_2d_uniform {
                    scaled.curves[ci].kind = CurveKind::Circle { c, r: r * lx };
                } else {
                    // Circle under 2D non-uniform scale becomes an exact ellipse.
                    let pc = orig_points[c];
                    let axis_x = map_2d(pc + Vec2::new(r, 0.0)) - map_2d(pc);
                    let axis_y = map_2d(pc + Vec2::new(0.0, r)) - map_2d(pc);
                    let (major_vec, minor_r) = if axis_x.length() >= axis_y.length() {
                        (axis_x, axis_y.length())
                    } else {
                        (axis_y, axis_x.length())
                    };
                    let major_end = map_2d(pc) + major_vec;
                    let m_idx = scaled
                        .add_point(major_end, None)
                        .map_err(|e| format!("scale sketch circle: {e}"))?;
                    scaled.curves[ci].kind =
                        CurveKind::Ellipse { c, m: m_idx, r: minor_r.max(1.0e-6) };
                }
            }
            CurveKind::Arc { c, a, b } => {
                if !is_2d_uniform {
                    // Elliptical arc -> smooth clamped cubic NURBS spline.
                    let pc = orig_points[c];
                    let pa = orig_points[a];
                    let pb = orig_points[b];
                    let r = pc.dist(pa);
                    let start = (pa.y - pc.y).atan2(pa.x - pc.x);
                    let end = (pb.y - pc.y).atan2(pb.x - pc.x);
                    let mut sweep = end - start;
                    while sweep <= 0.0 {
                        sweep += std::f64::consts::TAU;
                    }
                    let steps = 24usize;
                    let pts: Vec<Vec2> = (0..=steps)
                        .map(|i| {
                            let ang = start + sweep * (i as f64) / (steps as f64);
                            map_2d(Vec2::new(pc.x + r * ang.cos(), pc.y + r * ang.sin()))
                        })
                        .collect();
                    if let Some((ctrl, nurbs)) = catmull_rom_to_nurbs(&pts, false) {
                        let mut pt_ids = Vec::with_capacity(ctrl.len());
                        for (i, p) in ctrl.into_iter().enumerate() {
                            if i == 0 {
                                pt_ids.push(a);
                            } else if i == steps {
                                pt_ids.push(b);
                            } else {
                                pt_ids.push(
                                    scaled
                                        .add_point(p, None)
                                        .map_err(|e| format!("scale sketch arc: {e}"))?,
                                );
                            }
                        }
                        scaled.curves[ci].kind = CurveKind::Spline {
                            pts: pt_ids,
                            control: true,
                            degree: 3,
                            periodic: false,
                            nurbs: Some(nurbs),
                        };
                    }
                }
            }
            CurveKind::Ellipse { c, m, r } => {
                let pc = orig_points[c];
                let pm = orig_points[m];
                let major = pm - pc;
                if let Some(u) = major.normalized() {
                    let minor_vec = Vec2::new(-u.y, u.x) * r;
                    let scaled_minor = map_2d(pc + minor_vec) - map_2d(pc);
                    scaled.curves[ci].kind =
                        CurveKind::Ellipse { c, m, r: scaled_minor.length().max(1.0e-6) };
                }
            }
            CurveKind::Line { .. } | CurveKind::Spline { .. } => {}
        }
    }

    // Clear driving constraints that would pull scaled points back on any later solve.
    scaled.constraints.clear();

    let new_frame = nodecraft_exact::Affine3::from_linear_translation(
        [[ux[0], uy[0], uz[0]], [ux[1], uy[1], uz[1]], [ux[2], uy[2], uz[2]]],
        origin,
    );
    Ok((
        SketchOutput::new(scaled).with_affine(new_frame),
        nodecraft_exact::Placement::from_matrix(new_frame),
    ))
}

#[cfg(test)]
mod tests {
    use super::{Sketch, Vec2};
    use nodecraft_protocol::Request;

    fn scale_request(values: serde_json::Value, suppressed: bool) -> Request {
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["box", "scale"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "box", "type": "primitive", "cache": {"key": "box"},
                 "values": {"primitiveType": "box", "length": 10, "width": 10, "height": 10}},
                {"id": "scale", "type": "scale", "cache": {"key": "scale"},
                 "suppressed": suppressed,
                 "values": values}
            ],
            "connections": [
                {"from": "box", "to": "scale", "in": "shape", "out": "shape"}
            ]
        }))
        .expect("scale request")
    }

    fn volume(brep: &nodecraft_solidcore::Brep) -> f64 {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        nodecraft_step::record_volume(&record).expect("brep volume")
    }

    fn bounds(brep: &nodecraft_solidcore::Brep) -> ([f64; 3], [f64; 3]) {
        let record = nodecraft_step::record_of_brep(brep).expect("brep record");
        let (min, max) = nodecraft_step::record_bounds(&record).expect("brep bounds");
        ([min[0], min[1], min[2]], [max[0], max[1], max[2]])
    }

    #[test]
    fn registry_routes_scale() {
        let builtin = crate::nodes::find("scale").expect("scale registered");
        assert_eq!(builtin.node_types(), &["scale"]);
        let values = serde_json::json!({"uniform": true, "factor": 2.0});
        let view = crate::nodes::NodeView::new("scale", "scale", &values, false);
        assert_eq!(builtin.exact_weight(view), 2);
        assert_eq!(
            builtin.body_layout(view, &[("shape", vec!["a".to_owned(), "b".to_owned()])]),
            Some(vec!["a".to_owned(), "b".to_owned()]),
        );
    }

    #[test]
    fn uniform_scale_2x_multiplies_volume_by_8() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 2.0}), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!((vol - 8000.0).abs() < 1.0e-3, "expected volume 8000, got {vol}");
    }

    #[test]
    fn non_uniform_scale_multiplies_volume_by_product_of_factors() {
        let output = crate::evaluate_exact(
            scale_request(
                serde_json::json!({"uniform": false, "scaleX": 2.0, "scaleY": 3.0, "scaleZ": 1.0}),
                false,
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        assert_eq!(part.bodies.len(), 1);
        let vol = volume(&part.bodies[0].brep);
        assert!((vol - 6000.0).abs() < 1.0e-3, "expected volume 6000, got {vol}");
    }

    #[test]
    fn scale_about_non_origin_center_shifts_bounds_and_centroid() {
        // 10x10x10 box sits in [-5, 5]^3. Scaling by 2x about (5, 0, 0) keeps x=5 fixed,
        // so X moves to [-15, 5] (centroid -5) while Y and Z expand to [-10, 10] (centroid 0).
        let output = crate::evaluate_exact(
            scale_request(
                serde_json::json!({
                    "uniform": true,
                    "factor": 2.0,
                    "centerX": 5.0,
                    "centerY": 0.0,
                    "centerZ": 0.0,
                }),
                false,
            ),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let part = output.exact_parts.get("scale").expect("scaled exact part");
        let (min, max) = bounds(&part.bodies[0].brep);
        let centroid = [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0];
        let expected_min = [-15.0, -10.0, -10.0];
        let expected_max = [5.0, 10.0, 10.0];
        let expected_centroid = [-5.0, 0.0, 0.0];
        for axis in 0..3 {
            assert!(
                (min[axis] - expected_min[axis]).abs() < 1.0e-4,
                "min {min:?} != {expected_min:?}",
            );
            assert!(
                (max[axis] - expected_max[axis]).abs() < 1.0e-4,
                "max {max:?} != {expected_max:?}",
            );
            assert!(
                (centroid[axis] - expected_centroid[axis]).abs() < 1.0e-4,
                "centroid {centroid:?} != {expected_centroid:?}",
            );
        }
    }

    #[test]
    fn identity_scale_passes_source_through_unchanged() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 1.0}), false),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let scale_part = output.exact_parts.get("scale").expect("scale exact part");
        assert_eq!(scale_part.bodies.len(), 1);
        assert_eq!(scale_part.bodies[0].key, box_part.bodies[0].key);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&scale_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "identity volume {after} vs {before}");
    }

    #[test]
    fn non_positive_scale_reports_error() {
        for (label, values) in [
            ("zero uniform", serde_json::json!({"uniform": true, "factor": 0.0})),
            ("negative uniform", serde_json::json!({"uniform": true, "factor": -2.0})),
            (
                "zero axis",
                serde_json::json!({"uniform": false, "scaleX": 2.0, "scaleY": 0.0, "scaleZ": 1.0}),
            ),
        ] {
            let output = crate::evaluate_exact(
                scale_request(values, false),
                crate::EngineCache::new(),
                None,
            );
            let error = output.response.node_errors.get("scale").cloned().unwrap_or_default();
            assert!(!error.is_empty(), "{label}: expected node error");
            assert!(error.contains("positive"), "{label}: unexpected error {error}");
        }
    }

    #[test]
    fn suppressed_scale_passes_source_through() {
        let output = crate::evaluate_exact(
            scale_request(serde_json::json!({"uniform": true, "factor": 3.0}), true),
            crate::EngineCache::new(),
            None,
        );
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let box_part = output.exact_parts.get("box").expect("box exact part");
        let scale_part = output.exact_parts.get("scale").expect("scale exact part");
        assert_eq!(scale_part.bodies.len(), 1);
        let before = volume(&box_part.bodies[0].brep);
        let after = volume(&scale_part.bodies[0].brep);
        assert!((after - before).abs() < 1.0e-6, "suppressed volume {after} vs {before}");
    }

    #[test]
    fn scale_uniform_scales_sketch_and_extrudes_to_expected_volume() {
        let mut sk = Sketch::new();
        let p0 = sk.add_point(Vec2::new(0.0, 0.0), None).unwrap();
        let p1 = sk.add_point(Vec2::new(10.0, 0.0), None).unwrap();
        let p2 = sk.add_point(Vec2::new(10.0, 10.0), None).unwrap();
        let p3 = sk.add_point(Vec2::new(0.0, 10.0), None).unwrap();
        let _ = sk.add_line_pts(p0, p1, None).unwrap();
        let _ = sk.add_line_pts(p1, p2, None).unwrap();
        let _ = sk.add_line_pts(p2, p3, None).unwrap();
        let _ = sk.add_line_pts(p3, p0, None).unwrap();
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["ext"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "sk", "type": "sketch", "cache": {"key": "sk"},
                 "values": {"sketch": serde_json::to_value(&sk).unwrap()}},
                {"id": "scale", "type": "scale", "cache": {"key": "scale"},
                 "values": {"uniform": true, "factor": 2.0, "centerX": 0, "centerY": 0, "centerZ": 0}},
                {"id": "ext", "type": "extrude", "cache": {"key": "ext"},
                 "values": {"distance": 10.0}}
            ],
            "connections": [
                {"from": "sk", "to": "scale", "in": "shape", "out": "shape"},
                {"from": "scale", "to": "ext", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("sketch scale request");
        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let ext = output.exact_parts.get("ext").expect("extruded scaled sketch");
        // 10x10 scaled 2x -> 20x20, extruded 10 -> exact 4000 mm^3.
        let v = volume(&ext.bodies[0].brep);
        assert!((v - 4000.0).abs() < 1.0, "expected scaled sketch extrude volume 4000, got {v}");
    }

    #[test]
    fn scale_non_uniform_scales_sketch_circle_to_ellipse_and_extrudes() {
        let mut sk = Sketch::new();
        let _ = sk.add_circle(Vec2::new(0.0, 0.0), 10.0, None, None).unwrap();
        let req: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["scale", "ext"], "meshTargets": [], "binaryMesh": false,
            "nodes": [
                {"id": "sk", "type": "sketch", "cache": {"key": "sk"},
                 "values": {"sketch": serde_json::to_value(&sk).unwrap()}},
                {"id": "scale", "type": "scale", "cache": {"key": "scale"},
                 "values": {"uniform": false, "scaleX": 2.0, "scaleY": 0.5, "scaleZ": 1.0,
                            "centerX": 0, "centerY": 0, "centerZ": 0}},
                {"id": "ext", "type": "extrude", "cache": {"key": "ext"},
                 "values": {"distance": 10.0}}
            ],
            "connections": [
                {"from": "sk", "to": "scale", "in": "shape", "out": "shape"},
                {"from": "scale", "to": "ext", "in": "profile", "out": "shape"}
            ]
        }))
        .expect("non-uniform sketch scale request");
        let output = crate::evaluate_exact(req, crate::EngineCache::new(), None);
        assert!(output.response.node_errors.is_empty(), "{:?}", output.response.node_errors);
        let ext = output.exact_parts.get("ext").expect("extruded non-uniform scaled sketch");
        // Area of ellipse with a=20, b=5 is pi*20*5 = 100*pi; extruded 10 -> 1000*pi ~= 3141.59
        let expected = std::f64::consts::PI * 20.0 * 5.0 * 10.0;
        let v = volume(&ext.bodies[0].brep);
        assert!((v - expected).abs() < 5.0, "expected volume {expected}, got {v}");
    }
}
