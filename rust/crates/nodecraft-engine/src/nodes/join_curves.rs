//! Join Curves: touching curves as one path, or as an outline when they close.
//!
//! The curves come from every wire on `curves`, in any order and direction. Curves whose ends
//! are within `gap` of each other are chained. A gap wider than the kernel's resolution is
//! closed with a straight line, and no curve is moved or refitted. Chains that do not join
//! each become a sketch of their own, and the warning says how far apart their nearest ends are.

use std::sync::Arc;

use nodecraft_solidcore::scx_num::vector3d::Point3;

use crate::exact_curves::{CurveChain, CurveSpan, chains, touching};
use crate::{Part, RequestIndex, SketchInstance, SketchOutput};

use super::{BuiltinNode, NodeView, PartEval};

/// Registered for the `join_curves` contract id.
pub(crate) struct JoinCurves;

/// Decimal places of a gap in the warning, which is a distance in mm.
const WARNING_MM_DIGITS: f64 = 1.0e4;

impl BuiltinNode for JoinCurves {
    fn node_types(&self) -> &'static [&'static str] {
        &["join_curves"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let gap = crate::contract_number("join_curves", node.values, "gap");
        let mut spans = Vec::new();
        for part in ctx.input_parts("curves") {
            let part = part?;
            if part.sketches.is_empty() && !part.bodies.is_empty() {
                return Err("Join Curves takes curves; Extract Curve gets them from a body".into());
            }
            for instance in &part.sketches {
                spans.extend(instance.realized().exact_spans()?);
            }
        }
        if spans.is_empty() {
            return Err("Join Curves needs at least one curve on its curves input".into());
        }
        let found = chains(spans, gap.max(touching()))
            .into_iter()
            .map(close_gaps)
            .collect::<Result<Vec<CurveChain>, String>>()?;
        let mut outputs = found
            .iter()
            .map(|chain| SketchOutput::from_chain(chain).map(Arc::new))
            .collect::<Result<Vec<_>, String>>()?;

        ctx.publish_sketch(node, outputs[0].clone());
        if outputs.len() == 1 {
            return Ok(Part::from_sketch(outputs.remove(0)));
        }
        ctx.warn(vec![separate_paths_warning(&found)]);
        let sketches = outputs
            .into_iter()
            .map(|output| SketchInstance {
                placement: nodecraft_exact::Placement::from_matrix(
                    nodecraft_exact::Affine3::from_linear_translation(
                        output.rotation,
                        output.offset,
                    ),
                ),
                output,
            })
            .collect();
        Ok(Part { bodies: Vec::new(), sketches, datums: Vec::new(), physics: None, optics: None })
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        // Join Curves makes something new from its inputs: suppressing it turns it off.
        None
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> super::OutputKind {
        super::OutputKind::Sketch
    }
}

/// `chain` with a straight line across each gap between its curves that is wider than the
/// kernel's resolution, and across the closing gap of a closed chain. Each curve keeps its own
/// shape and place.
fn close_gaps(chain: CurveChain) -> Result<CurveChain, String> {
    let CurveChain { spans, closed } = chain;
    let mut out: Vec<CurveSpan> = Vec::with_capacity(spans.len() + 1);
    for span in spans {
        if let Some(end) = out.last().map(CurveSpan::end) {
            bridge(&mut out, end, span.start())?;
        }
        out.push(span);
    }
    if closed
        && let (Some(end), Some(start)) =
            (out.last().map(CurveSpan::end), out.first().map(CurveSpan::start))
    {
        bridge(&mut out, end, start)?;
    }
    Ok(CurveChain { spans: out, closed })
}

/// Appends the line from `from` to `to`, unless the two points are the same point.
fn bridge(out: &mut Vec<CurveSpan>, from: Point3, to: Point3) -> Result<(), String> {
    if from.distance(to) <= touching() {
        return Ok(());
    }
    let line =
        CurveSpan::line(from, to).ok_or("Join Curves could not close a gap between two curves")?;
    out.push(line);
    Ok(())
}

/// Says how many separate paths there are, and how far apart the nearest ends of two of them
/// are, so the user knows what `gap` would join them.
fn separate_paths_warning(paths: &[CurveChain]) -> String {
    let mut nearest = f64::INFINITY;
    for (index, a) in paths.iter().enumerate() {
        for b in &paths[index + 1..] {
            for x in [a.start(), a.end()].into_iter().flatten() {
                for y in [b.start(), b.end()].into_iter().flatten() {
                    nearest = nearest.min(x.distance(y));
                }
            }
        }
    }
    let nearest = (nearest * WARNING_MM_DIGITS).round() / WARNING_MM_DIGITS;
    format!(
        "The curves make {} separate paths; their nearest ends are {nearest} mm apart. \
         Raise Close gaps above that to join them",
        paths.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::testing::{at_height, block, body, close, polygon, run, spline, volume};
    use std::f64::consts::PI;
    use std::sync::Arc;

    /// Sides of a 10 x 20 rectangle, given in mixed order and direction.
    fn rectangle_sides() -> Vec<Arc<Part>> {
        vec![
            polygon(&[[5.0, 10.0], [5.0, -10.0]], false, 0.0),
            polygon(&[[-5.0, 10.0], [-5.0, -10.0]], false, 0.0),
            polygon(&[[-5.0, -10.0], [5.0, -10.0]], false, 0.0),
            polygon(&[[5.0, 10.0], [-5.0, 10.0]], false, 0.0),
        ]
    }

    /// Wires every part into `curves`, in order.
    fn wires(parts: &[Arc<Part>]) -> Vec<(&'static str, &Arc<Part>)> {
        parts.iter().map(|part| ("curves", part)).collect()
    }

    #[test]
    fn four_sides_join_into_one_outline_that_extrudes() {
        let sides = rectangle_sides();
        let joined = run("join_curves", serde_json::json!({}), &wires(&sides));
        let joined_part = joined.part.clone().expect("join");
        assert!(joined.warnings.is_empty(), "{:?}", joined.warnings);
        assert_eq!(joined_part.sketches.len(), 1, "one outline");
        let made = run(
            "extrude",
            serde_json::json!({"amount": 5.0}),
            &[("shape", &Arc::new(joined_part))],
        );
        close(volume(&body(&made.part.expect("extrude"))), 1000.0, 1.0e-6);
    }

    #[test]
    fn a_half_circle_and_a_line_across_join_into_a_profile() {
        let mut sketch = crate::sketch::Sketch::new();
        let centre = sketch.add_point(crate::sketch::Vec2::new(0.0, 0.0), None).expect("point");
        let start = sketch.add_point(crate::sketch::Vec2::new(5.0, 0.0), None).expect("point");
        let end = sketch.add_point(crate::sketch::Vec2::new(-5.0, 0.0), None).expect("point");
        sketch
            .add_arc(
                crate::sketch::Vec2::new(0.0, 0.0),
                crate::sketch::Vec2::new(5.0, 0.0),
                crate::sketch::Vec2::new(-5.0, 0.0),
                [Some(centre), Some(start), Some(end)],
                None,
            )
            .expect("arc");
        let arc = at_height(sketch, 0.0);
        let line = polygon(&[[-5.0, 0.0], [5.0, 0.0]], false, 0.0);
        let joined =
            run("join_curves", serde_json::json!({}), &[("curves", &arc), ("curves", &line)]);
        assert!(joined.warnings.is_empty(), "{:?}", joined.warnings);
        let made = run(
            "extrude",
            serde_json::json!({"amount": 2.0}),
            &[("shape", &Arc::new(joined.part.expect("join")))],
        );
        close(volume(&body(&made.part.expect("extrude"))), PI * 5.0 * 5.0 / 2.0 * 2.0, 1.0e-6);
    }

    /// Lines in three directions, so the path is not in one plane.
    #[test]
    fn three_skew_pieces_make_one_path_that_pipes() {
        let pieces = [
            spline(&[[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]]),
            spline(&[[20.0, 0.0, 0.0], [20.0, 0.0, 10.0]]),
            spline(&[[20.0, 0.0, 10.0], [20.0, 15.0, 10.0]]),
        ];
        let joined = run("join_curves", serde_json::json!({}), &wires(&pieces));
        assert!(joined.warnings.is_empty(), "{:?}", joined.warnings);
        let path = Arc::new(joined.part.expect("join"));
        assert_eq!(path.sketches.len(), 1, "one path");
        let made = run("pipe", serde_json::json!({"diameter": 2.0}), &[("path", &path)]);
        let length = 20.0 + 10.0 + 15.0;
        let found = volume(&body(&made.part.expect("pipe")));
        close(found / (PI * length), 1.0, 0.02);
    }

    /// Ends 0.005 mm apart are closed by a 0.005 mm line with the default gap, and nothing is
    /// reported.
    #[test]
    fn ends_within_the_default_gap_are_closed_silently() {
        let parts = [
            polygon(&[[0.0, 0.0], [10.0, 0.0]], false, 0.0),
            polygon(&[[10.005, 0.0], [10.0, 10.0]], false, 0.0),
        ];
        let joined = run("join_curves", serde_json::json!({}), &wires(&parts));
        assert!(joined.warnings.is_empty(), "{:?}", joined.warnings);
        let found = joined.part.expect("join");
        assert_eq!(found.sketches.len(), 1);
        let spans = found.sketches[0].realized().exact_spans().expect("spans");
        assert_eq!(spans.len(), 3, "two curves and the closing line");
        let length: f64 = spans.iter().map(|s| s.start().distance(s.end())).sum();
        // 10 + the 0.005 mm bridge + the slanted line, whose run is sqrt(10^2 + 0.005^2).
        close(length, 10.0 + 0.005 + (100.0_f64 + 0.005 * 0.005).sqrt(), 1.0e-9);
    }

    /// Ends 0.5 mm apart are two paths with the default gap, and the warning gives that gap.
    /// With a gap of 1 mm they are one path.
    #[test]
    fn a_wider_gap_makes_two_paths_and_a_larger_gap_joins_them() {
        let parts = [
            polygon(&[[0.0, 0.0], [10.0, 0.0]], false, 0.0),
            polygon(&[[10.5, 0.0], [10.0, 10.0]], false, 0.0),
        ];
        let apart = run("join_curves", serde_json::json!({}), &wires(&parts));
        let apart_part = apart.part.expect("two paths");
        assert_eq!(apart_part.sketches.len(), 2);
        assert_eq!(apart.warnings.len(), 1, "{:?}", apart.warnings);
        assert!(
            apart.warnings[0].contains("2 separate paths")
                && apart.warnings[0].contains("0.5 mm apart"),
            "{:?}",
            apart.warnings
        );

        let joined = run("join_curves", serde_json::json!({"gap": 1.0}), &wires(&parts));
        assert!(joined.warnings.is_empty(), "{:?}", joined.warnings);
        assert_eq!(joined.part.expect("one path").sketches.len(), 1);
    }

    #[test]
    fn a_body_on_curves_is_an_error_that_says_where_curves_come_from() {
        let made =
            run("join_curves", serde_json::json!({}), &[("curves", &block([0.0; 3], [1.0; 3]))]);
        let error = made.part.expect_err("a body");
        assert_eq!(error, "Join Curves takes curves; Extract Curve gets them from a body");
    }

    #[test]
    fn no_curves_is_an_error() {
        let made = run("join_curves", serde_json::json!({}), &[]);
        assert_eq!(
            made.part.expect_err("no curves"),
            "Join Curves needs at least one curve on its curves input"
        );
    }
}
