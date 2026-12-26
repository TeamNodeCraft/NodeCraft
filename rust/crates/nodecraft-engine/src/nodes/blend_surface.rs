//! Blend Surface: a smooth surface from an edge chain of input `a` to an edge chain of
//! input `b`, continuing the face each side bounds.
//!
//! The chains are the picked edges when a Select Edges node is wired to the input. Otherwise
//! they are the body's open rims, each split at its corners (a turn of more than 25 degrees);
//! the pair of chains, one per input, whose middles are nearest is blended. The kernel's
//! [`scx_surfacing::bridge::blend_between`] makes the sheet, and [`scx_surfacing::bridge`]'s
//! `stitch_blend` joins it to both bodies when `stitch` is on.

use std::sync::Arc;

use nodecraft_solidcore::scx_brep::op::Cx;
use nodecraft_solidcore::scx_brep::{Edge, EdgeId};
use nodecraft_solidcore::scx_make::EndOrder;
use nodecraft_solidcore::scx_num::units::Length;
use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
use nodecraft_solidcore::scx_stitch::{self, Want};
use nodecraft_solidcore::{Brep, SolidBody};
use scx_surfacing::bridge::{self, Between, ChainSide};
use scx_surfacing::ruled;

use super::{BuiltinNode, NodeView, PartEval, open_rims};
use crate::exact_curves::{CurveSpan, touching};
use crate::node_task::{ExactNodeTask, NodeOutput, TaskResult};
use crate::{Part, contract_bool, contract_number, contract_text};

const NODE_TYPE: &str = "blend_surface";
const BODY_NAME: &str = "Blend Surface";
/// Stations along each chain the blend is fitted through (the kernel takes 5 to 401).
const SAMPLES: usize = 33;
/// A rim turning by more than this between two of its edges has a corner there.
const CORNER_DEGREES: f64 = 25.0;
/// Parameter step, as a fraction of an edge, for the tangent read at an edge end.
const TANGENT_STEP: f64 = 1.0e-4;
/// Samples per edge that give a chain's middle.
const MIDDLE_SAMPLES: usize = 8;

/// Registered for the `blend_surface` contract id.
pub(crate) struct BlendSurface;

impl BuiltinNode for BlendSurface {
    fn node_types(&self) -> &'static [&'static str] {
        &[NODE_TYPE]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let order = parse_order(&contract_text(NODE_TYPE, node.values, "continuity"))?;
        let tension = contract_number(NODE_TYPE, node.values, "tension");
        // Tension 1 is the kernel's own speed at each end; its crown is what is added to it.
        let crown = tension - 1.0;
        if !bridge::CROWN.contains(&crown) {
            return Err(format!(
                "Blend Surface tension must be between {:.1} and {:.1}, not {tension}.",
                bridge::CROWN.start() + 1.0,
                bridge::CROWN.end() + 1.0
            ));
        }
        let stitch = contract_bool(NODE_TYPE, node.values, "stitch");

        let part_a = single_part(ctx, "a")?;
        let part_b = single_part(ctx, "b")?;
        let brep_a = single_body(&part_a, "a")?;
        let brep_b = single_body(&part_b, "b")?;

        let chains_a = side_chains(ctx, "a", &brep_a)?;
        let chains_b = side_chains(ctx, "b", &brep_b)?;
        let (chain_a, chain_b) = choose_pair(&chains_a, &chains_b)?;

        let job = BlendJob {
            a: brep_a,
            a_edges: chain_a.edges.clone(),
            b: brep_b,
            b_edges: chain_b.edges.clone(),
            order: [order, order],
            crown,
            stitch,
        };
        let result = ctx.execute_warned(ExactNodeTask::custom(move |kernel| {
            let blended = kernel.with_cx(|cx| blend_bodies(&job, cx))?;
            Ok(TaskResult {
                output: NodeOutput::Shape(SolidBody::new(blended.brep)),
                warnings: blended.warnings,
            })
        }))?;
        if !result.warnings.is_empty() {
            ctx.warn(result.warnings);
        }
        let body = result
            .output
            .into_shape()
            .ok_or_else(|| "Blend Surface task returned no shape.".to_owned())?;

        let mut part = Part::from_bodies([body]);
        if let Some(inst) = part.bodies.first_mut() {
            inst.name = Some(BODY_NAME.to_owned());
        }
        Ok(part)
    }

    fn suppression_source(
        &self,
        _node: NodeView<'_>,
        _index: &crate::RequestIndex<'_>,
    ) -> Option<String> {
        // Blend Surface makes something new from its inputs: suppressing it turns it off.
        None
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        10
    }

    fn body_layout(
        &self,
        node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        Some(vec![node.id.to_owned()])
    }
}

/// What the kernel needs for one blend, owned so the task can run on the kernel pool.
struct BlendJob {
    a: Brep,
    a_edges: Vec<EdgeId>,
    b: Brep,
    b_edges: Vec<EdgeId>,
    order: [EndOrder; 2],
    /// The blend's crown: tension minus one (the kernel's speed at each end, relative).
    crown: f64,
    stitch: bool,
}

/// The finished blend body and the warnings it earned.
struct Blended {
    brep: Brep,
    warnings: Vec<String>,
}

/// One candidate chain of edges on one input, in order, with its middle for pairing.
#[derive(Clone, Debug)]
struct Chain {
    edges: Vec<EdgeId>,
    closed: bool,
    middle: Point3,
    /// The middle of each edge, which tells the edges of two chains apart.
    middles: Vec<Point3>,
}

impl Chain {
    /// Whether an edge of the two chains is the same edge in space.
    fn meets(&self, other: &Self) -> bool {
        self.middles.iter().any(|p| other.middles.iter().any(|q| p.distance(*q) <= touching()))
    }
}

fn parse_order(text: &str) -> Result<EndOrder, String> {
    match text {
        "g0" => Ok(EndOrder::G0),
        "g1" => Ok(EndOrder::G1),
        "g2" => Ok(EndOrder::G2),
        other => Err(format!("Blend Surface continuity must be g0, g1 or g2, not {other}.")),
    }
}

fn single_part(ctx: &mut dyn PartEval, port: &str) -> Result<Arc<Part>, String> {
    ctx.input_part(&[port])?.ok_or_else(|| format!("Blend Surface needs a body on input {port}."))
}

fn single_body(part: &Part, port: &str) -> Result<Brep, String> {
    let bodies = part.realized_bodies()?;
    match bodies.as_slice() {
        [only] => Ok(only.brep().clone()),
        _ => Err(format!(
            "Blend Surface takes exactly one body on input {port}; it has {}.",
            bodies.len()
        )),
    }
}

/// The candidate chains of one input: the picked edges as one chain, else its open rims
/// split at their corners.
fn side_chains(ctx: &dyn PartEval, port: &str, brep: &Brep) -> Result<Vec<Chain>, String> {
    if let Some(ordinals) = ctx.upstream_selected_edges_at(port, brep) {
        let all: Vec<EdgeId> = brep.edges().map(Edge::id).collect();
        let picked = ordinals
            .iter()
            .map(|&i| {
                all.get(i).copied().ok_or_else(|| {
                    format!("Blend Surface: a picked edge on input {port} is not on its body.")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (ordered, closed) = ruled::chain(brep, &picked).map_err(|error| {
            format!(
                "Blend Surface: the edges picked on input {port} do not form one chain ({error})."
            )
        })?;
        let edges = ordered.iter().map(|(e, _)| *e).collect();
        return Ok(vec![chain_of(brep, edges, closed)?]);
    }
    rim_chains(port, brep)
}

/// The open rims of `brep` split at their corners, each piece a candidate chain.
fn rim_chains(port: &str, brep: &Brep) -> Result<Vec<Chain>, String> {
    let rims = open_rims(brep);
    if rims.is_empty() {
        return Err(format!(
            "Blend Surface: input {port} is a closed solid with no open edges to blend from. \
             Pick the edges to blend on input {port} with Select Edges."
        ));
    }
    let mut chains = Vec::new();
    for rim in rims {
        let (ordered, closed) = ruled::chain(brep, &rim)
            .map_err(|error| format!("Blend Surface: input {port}'s rim: {error}."))?;
        for (edges, piece_closed) in split_rim(brep, &ordered, closed)? {
            chains.push(chain_of(brep, edges, piece_closed)?);
        }
    }
    Ok(chains)
}

/// Cut an ordered rim at each corner into open pieces. A closed rim with no corner stays one
/// closed piece. Each piece is its edges in order and whether it is closed.
fn split_rim(
    brep: &Brep,
    rim: &[(EdgeId, bool)],
    closed: bool,
) -> Result<Vec<(Vec<EdgeId>, bool)>, String> {
    let n = rim.len();
    let joint = |k: usize| corner(brep, rim[k], rim[(k + 1) % n]);
    if !closed {
        let corners = (0..n.saturating_sub(1)).map(joint).collect::<Result<Vec<bool>, String>>()?;
        return Ok(cut_run(rim.iter().map(|(e, _)| *e), &corners));
    }
    let corners = (0..n).map(joint).collect::<Result<Vec<bool>, String>>()?;
    let Some(first) = corners.iter().position(|&c| c) else {
        return Ok(vec![(rim.iter().map(|(e, _)| *e).collect(), true)]);
    };
    // start just after a corner, so every piece runs open from corner to corner
    let start = (first + 1) % n;
    let order: Vec<usize> = (0..n).map(|step| (start + step) % n).collect();
    let run_corners: Vec<bool> = order.iter().take(n - 1).map(|&k| corners[k]).collect();
    Ok(cut_run(order.iter().map(|&k| rim[k].0), &run_corners))
}

/// The edges of a run, cut into open pieces after each position whose `corners` entry is set.
/// `corners` has one entry per joint, so it is one shorter than the run.
fn cut_run(edges: impl Iterator<Item = EdgeId>, corners: &[bool]) -> Vec<(Vec<EdgeId>, bool)> {
    let mut pieces = Vec::new();
    let mut current = Vec::new();
    for (k, edge) in edges.enumerate() {
        current.push(edge);
        if corners.get(k).copied().unwrap_or(false) {
            pieces.push((std::mem::take(&mut current), false));
        }
    }
    pieces.push((current, false));
    pieces
}

/// Whether the rim turns by more than [`CORNER_DEGREES`] from edge `a` into edge `b`, where
/// each is given with the way the chain runs along it.
fn corner(brep: &Brep, a: (EdgeId, bool), b: (EdgeId, bool)) -> Result<bool, String> {
    let arriving = travel(brep, a.0, a.1, false)?;
    let leaving = travel(brep, b.0, b.1, true)?;
    let cos = arriving.dot(leaving) / (arriving.length() * leaving.length());
    if !cos.is_finite() {
        return Err("Blend Surface: an edge has no direction at its end.".to_owned());
    }
    Ok(cos < CORNER_DEGREES.to_radians().cos())
}

/// The direction a chain travels along `edge` at its start (`at_start`) or its end, with the
/// edge run `forward` along its own parameter. Read from a short step inside the edge.
fn travel(brep: &Brep, edge: EdgeId, forward: bool, at_start: bool) -> Result<Vec3, String> {
    let span = span_of(brep, edge)?;
    // the chain is at parameter 0 when it starts a forward edge or ends a backward one
    let at_zero = at_start == forward;
    let d = if at_zero {
        span.at(TANGENT_STEP) - span.at(0.0)
    } else {
        span.at(1.0) - span.at(1.0 - TANGENT_STEP)
    };
    Ok(if forward { d } else { -d })
}

fn chain_of(brep: &Brep, edges: Vec<EdgeId>, closed: bool) -> Result<Chain, String> {
    let spans = edges.iter().map(|&edge| span_of(brep, edge)).collect::<Result<Vec<_>, _>>()?;
    let points: Vec<Point3> = spans
        .iter()
        .flat_map(|span| {
            (0..MIDDLE_SAMPLES).map(|k| span.at((k as f64 + 0.5) / MIDDLE_SAMPLES as f64))
        })
        .collect();
    let sum = points.iter().fold(Vec3::ZERO, |sum, &p| sum + (p - Point3::ORIGIN));
    Ok(Chain {
        edges,
        closed,
        middle: Point3::ORIGIN + sum / points.len() as f64,
        middles: spans.iter().map(|span| span.at(0.5)).collect(),
    })
}

fn span_of(brep: &Brep, edge: EdgeId) -> Result<CurveSpan, String> {
    CurveSpan::of_edge(brep, edge)
        .ok_or_else(|| "Blend Surface: an edge is not a curve.".to_owned())
}

/// The pair, one chain from each input, whose middles are nearest: both closed or both open,
/// and not one edge met from both sides, as when both inputs are one body.
fn choose_pair<'a>(a: &'a [Chain], b: &'a [Chain]) -> Result<(&'a Chain, &'a Chain), String> {
    let pairs = || a.iter().flat_map(|ca| b.iter().map(move |cb| (ca, cb)));
    pairs()
        .filter(|(ca, cb)| ca.closed == cb.closed && !ca.meets(cb))
        .min_by(|x, y| x.0.middle.distance(x.1.middle).total_cmp(&y.0.middle.distance(y.1.middle)))
        .ok_or_else(|| {
            "Blend Surface needs both chains closed or both open, and apart from each other. Pick \
             such edges on each input with Select Edges."
                .to_owned()
        })
}

/// Blend the two chains, and join the blend to both bodies when `stitch` is on.
fn blend_bodies(job: &BlendJob, cx: &mut Cx<'_>) -> Result<Blended, String> {
    let side_a = ChainSide {
        body: &job.a,
        chain: &job.a_edges,
        order: job.order[0],
        align: None,
        seam: None,
    };
    let side_b = ChainSide {
        body: &job.b,
        chain: &job.b_edges,
        order: job.order[1],
        align: None,
        seam: None,
    };
    let between = bridge::blend_between(&side_a, &side_b, [job.crown; 2], SAMPLES, cx)
        .map_err(|error| format!("Blend Surface: {error}"))?;

    let mut warnings = Vec::new();
    let zone = touching();
    if between.gap.exceeds(zone) != Some(false) {
        warnings.push(format!(
            "Blend Surface: the blend strays up to {:.4} mm from the picked edges, more than the \
             kernel's {zone} mm resolution. Split the edges into shorter, straighter pieces to \
             bring the blend closer.",
            between.gap.upper()
        ));
    }

    let brep = if job.stitch {
        stitched(&side_a, &side_b, &between, cx)?
    } else {
        blend_sheet(&between, cx)?
    };
    Ok(Blended { brep, warnings })
}

/// Builds the unstitched blend sheet from one or more [`Between::faces`].
fn blend_sheet(between: &Between, cx: &mut Cx<'_>) -> Result<Brep, String> {
    let mut bodies = Vec::with_capacity(between.faces.len());
    for face in &between.faces {
        let made =
            face.blend.made.as_ref().map_err(|error| {
                format!("Blend Surface could not make the blend sheet: {error}")
            })?;
        bodies.push(&made.body);
    }
    match bodies.as_slice() {
        [] => Err("Blend Surface produced no faces".to_owned()),
        [only] => Ok(Brep::new((*only).clone())),
        many => {
            let gathered = scx_stitch::gather(many, cx)
                .map_err(|error| format!("Blend Surface could not gather blend faces: {error}"))?;
            let reach = Length::from_mm(between.gap.upper());
            match scx_stitch::sew_within(&gathered.body, reach, Want::Sheets, cx) {
                Ok(sewn) => Ok(Brep::new(sewn.done.body)),
                Err(_) => Ok(Brep::new(gathered.body)),
            }
        }
    }
}

/// Joins the blend to both bodies. `Want::Closed` gives a solid when every edge closes;
/// otherwise the blend and bodies are joined where they meet, leaving the open edges open.
fn stitched(
    side_a: &ChainSide<'_>,
    side_b: &ChainSide<'_>,
    between: &Between,
    cx: &mut Cx<'_>,
) -> Result<Brep, String> {
    match bridge::stitch_blend(side_a, side_b, between, Want::Closed, cx) {
        Ok(brep) => Ok(Brep::new(brep)),
        Err(_) => bridge::stitch_blend(side_a, side_b, between, Want::Sheets, cx)
            .map(Brep::new)
            .map_err(|error| format!("Blend Surface could not join the bodies: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nodecraft_solidcore::scx_local;
    use nodecraft_solidcore::scx_make;
    use nodecraft_solidcore::scx_num::frame::Frame;
    use nodecraft_solidcore::scx_num::units::Length;
    use nodecraft_solidcore::scx_num::vector2d::Point2;
    use nodecraft_solidcore::scx_num::vector3d::{Point3, Vec3};
    use nodecraft_solidcore::scx_stitch;
    use serde_json::json;

    use super::*;
    use crate::nodes::testing::{area, block, body, close, run, run_selected, volume};

    fn part_of(brep: Brep) -> Arc<Part> {
        Arc::new(Part::from_brep(brep))
    }

    /// An open tube of `radius` on the Z axis from `z0` up `height`: its caps removed.
    fn tube(radius: f64, z0: f64, height: f64) -> Brep {
        let frame = Frame::new(Point3::new(0.0, 0.0, z0), Vec3::Z, Vec3::X).expect("frame");
        nodecraft_solidcore::with_cx(|cx| {
            let made =
                scx_make::cylinder(&frame, Length::from_mm(radius), Length::from_mm(height), cx)
                    .expect("cylinder");
            let caps = [made.faces.bottom, made.faces.top];
            let removed = scx_local::remove_faces(&made.body, &caps, cx).expect("remove caps");
            Brep::new(removed.done.body)
        })
    }

    fn blend(a: &Arc<Part>, b: &Arc<Part>, values: serde_json::Value) -> Result<Part, String> {
        run("blend_surface", values, &[("a", a), ("b", b)]).part
    }

    #[test]
    fn flat_sheet_rim_splits_into_its_four_sides() {
        let sheet = crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]);
        let chains = rim_chains("a", &sheet).expect("rim chains");
        assert_eq!(chains.len(), 4);
        assert!(chains.iter().all(|c| c.edges.len() == 1 && !c.closed));
        // the side at x = 10 has its middle at (10, 5, 0)
        let right = chains
            .iter()
            .find(|c| c.middle.distance(Point3::new(10.0, 5.0, 0.0)) < 1.0e-6)
            .expect("the x = 10 side");
        assert_eq!(right.edges.len(), 1);
    }

    #[test]
    fn closed_solid_without_a_pick_is_refused() {
        let cube = body(&block([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let error = rim_chains("a", &cube).expect_err("closed solid");
        assert!(error.contains("Pick the edges to blend on input a"), "{error}");
    }

    #[test]
    fn two_flat_sheets_fill_the_gap_with_one_face_of_area_100() {
        let a = part_of(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let b = part_of(crate::scx_test_sheet([20.0, 0.0, 0.0], [10.0, 10.0]));
        let made = blend(&a, &b, json!({"continuity": "g1", "tension": 1, "stitch": false}));
        let blended = body(&made.expect("blend"));
        assert_eq!(blended.faces().count(), 1);
        close(area(&blended), 100.0, 1.0e-6);
        let (lo, hi) = blended.bounds().expect("bounds");
        // bounds are padded by the kernel resolution, 1e-5 mm
        close(lo[2], 0.0, 1.0e-4);
        close(hi[2], 0.0, 1.0e-4);
    }

    #[test]
    fn raised_sheet_g0_is_the_straight_band_between_its_edges() {
        let a = part_of(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let b = part_of(crate::scx_test_sheet([20.0, 0.0, 5.0], [10.0, 10.0]));
        let made = blend(&a, &b, json!({"continuity": "g0", "tension": 1, "stitch": false}));
        let blended = body(&made.expect("blend"));
        // two edges 10 long, 10 apart in x and 5 in z: width sqrt(125)
        close(area(&blended), 10.0 * 125.0_f64.sqrt(), 1.0e-3);
        let (lo, hi) = blended.bounds().expect("bounds");
        // bounds are padded by the kernel resolution, 1e-5 mm
        close(lo[2], 0.0, 1.0e-4);
        close(hi[2], 5.0, 1.0e-4);
    }

    #[test]
    fn tension_changes_the_raised_sheet_blend() {
        let a = part_of(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let b = part_of(crate::scx_test_sheet([20.0, 0.0, 5.0], [10.0, 10.0]));
        let area_at = |tension: f64| {
            let made =
                blend(&a, &b, json!({"continuity": "g1", "tension": tension, "stitch": false}));
            area(&body(&made.expect("blend")))
        };
        let (one, two) = (area_at(1.0), area_at(2.0));
        assert!((one - two).abs() > 1.0e-3, "tension 1 gave {one}, tension 2 gave {two}");
    }

    #[test]
    fn two_coaxial_tubes_blend_to_a_band_of_area_2_pi_r_h() {
        let a = part_of(tube(5.0, 0.0, 10.0));
        let b = part_of(tube(5.0, 20.0, 10.0));
        let made = blend(&a, &b, json!({"continuity": "g1", "tension": 1, "stitch": false}));
        let blended = body(&made.expect("blend"));
        assert_eq!(blended.faces().count(), 1);
        close(area(&blended), 2.0 * std::f64::consts::PI * 5.0 * 10.0, 1.0e-3);
        let (lo, hi) = blended.bounds().expect("bounds");
        close(lo[2], 10.0, 1.0e-3);
        close(hi[2], 20.0, 1.0e-3);
    }

    #[test]
    fn stitched_tubes_are_three_faces_open_at_both_ends() {
        let a = part_of(tube(5.0, 0.0, 10.0));
        let b = part_of(tube(5.0, 20.0, 10.0));
        let made = blend(&a, &b, json!({"continuity": "g1", "tension": 1, "stitch": true}));
        let joined = body(&made.expect("stitch"));
        assert_eq!(joined.faces().count(), 3);
        let open = scx_stitch::open_edges(&joined);
        assert!(!open.is_empty());
        let mut heights: Vec<f64> = open
            .iter()
            .map(|&e| CurveSpan::of_edge(&joined, e).expect("curve").at(0.5).z)
            .collect();
        heights.sort_by(f64::total_cmp);
        heights.dedup_by(|x, y| (*x - *y).abs() < 1.0e-6);
        assert_eq!(heights.len(), 2, "open rims at {heights:?}");
        close(heights[0], 0.0, 1.0e-6);
        close(heights[1], 30.0, 1.0e-6);
    }

    #[test]
    fn two_flat_sheets_stitch_into_one_three_face_body() {
        let a = part_of(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let b = part_of(crate::scx_test_sheet([20.0, 0.0, 0.0], [10.0, 10.0]));
        let made = blend(&a, &b, json!({"continuity": "g1", "tension": 1, "stitch": true}));
        let joined = body(&made.expect("stitch"));
        assert_eq!(joined.faces().count(), 3);
        close(area(&joined), 300.0, 1.0e-6);
    }

    #[test]
    fn a_closed_solid_without_a_pick_is_refused_by_the_node() {
        let a = part_of(crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]));
        let cube = block([20.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        let error = blend(&a, &cube, json!({})).expect_err("closed solid");
        assert!(error.contains("Pick the edges to blend on input b"), "{error}");
    }

    #[test]
    fn an_open_chain_and_a_closed_chain_are_refused() {
        let sheet = part_of(crate::scx_test_sheet([-10.0, 0.0, 0.0], [10.0, 10.0]));
        let rim = part_of(tube(5.0, 0.0, 10.0));
        let error = blend(&sheet, &rim, json!({})).expect_err("open and closed");
        assert!(error.contains("both chains closed or both open"), "{error}");
    }

    /// Tangent, the blend leaves each tube along its wall: 0.2 mm on, the radius has hardly
    /// moved. Touching only, it runs straight from the radius 5 rim to the radius 8 one.
    #[test]
    fn a_tangent_blend_leaves_each_tube_along_its_wall() {
        let (a, b) = (part_of(tube(5.0, 0.0, 10.0)), part_of(tube(8.0, 20.0, 10.0)));
        let radius_at = |continuity: &str, height: f64| {
            let sheet = body(&blend(&a, &b, json!({"continuity": continuity})).expect("blend"));
            radius_of(&sheet, height)
        };
        for (height, wall) in [(10.2, 5.0), (19.8, 8.0)] {
            close(radius_at("g1", height), wall, 0.02);
            close(radius_at("g2", height), wall, 0.02);
        }
        close(radius_at("g0", 10.2), 5.0 + 0.2 * 3.0 / 10.0, 1.0e-3);
    }

    /// The radius at `height` of `sheet`, a surface round the Z axis.
    fn radius_of(sheet: &Brep, height: f64) -> f64 {
        let face = sheet.faces().next().expect("face");
        let surface = face.surface();
        // The surface runs up along one parameter; halve it on the height.
        let at = |along: f64| {
            let (p, q) =
                (surface.point(Point2::new(along, 0.3)), surface.point(Point2::new(0.3, along)));
            if (surface.point(Point2::new(0.0, 0.3)).z - surface.point(Point2::new(1.0, 0.3)).z)
                .abs()
                > 1.0
            {
                p
            } else {
                q
            }
        };
        let rising = at(1.0).z > at(0.0).z;
        let (mut low, mut high) = (0.0, 1.0);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if (at(middle).z < height) == rising {
                low = middle;
            } else {
                high = middle;
            }
        }
        let p = at(low);
        close(p.z, height, 1.0e-6);
        p.x.hypot(p.y)
    }

    /// Two cups mouth to mouth, blended and stitched, close into a solid: a cylinder 30 long.
    #[test]
    fn cups_stitch_into_a_solid() {
        let cup = |z0: f64, open_top: bool| {
            let frame = Frame::new(Point3::new(0.0, 0.0, z0), Vec3::Z, Vec3::X).expect("frame");
            part_of(nodecraft_solidcore::with_cx(|cx| {
                let made =
                    scx_make::cylinder(&frame, Length::from_mm(5.0), Length::from_mm(10.0), cx)
                        .expect("cylinder");
                let lid = if open_top { made.faces.top } else { made.faces.bottom };
                let removed = scx_local::remove_faces(&made.body, &[lid], cx).expect("open it");
                Brep::new(removed.done.body)
            }))
        };
        let made = blend(&cup(0.0, true), &cup(20.0, false), json!({"stitch": true}));
        let solid = body(&made.expect("stitch"));
        assert!(solid.is_solid());
        close(volume(&solid), 750.0 * std::f64::consts::PI, 1.0e-2);
    }

    /// Select Edges names the rim on each side, on solids as on sheets, whichever rims are
    /// nearest: here the far ends of two cylinders.
    #[test]
    fn picked_edges_name_the_chains() {
        let cylinder = |z: f64| {
            let values = json!({"primitiveType": "cylinder", "radius": 5.0, "height": 10.0});
            let made = Arc::new(run("primitive", values, &[]).part.expect("cylinder"));
            let placed = run("translate", json!({"pos": [0.0, 0.0, z]}), &[("shape", &made)]);
            Arc::new(placed.part.expect("placed"))
        };
        let (a, b) = (cylinder(0.0), cylinder(30.0));
        let made = run_selected(
            "blend_surface",
            json!({"continuity": "g0"}),
            &[("a", &a), ("b", &b)],
            &[
                (0, "selectedges", json!({"mode": "topmost"})),
                (1, "selectedges", json!({"mode": "bottommost"})),
            ],
        );
        let band = body(&made.part.expect("blend"));
        close(area(&band), 2.0 * std::f64::consts::PI * 5.0 * 20.0, 1.0e-3);
    }

    /// Both inputs one body: its two open rims are blended with each other, not one with itself.
    #[test]
    fn one_body_on_both_inputs_blends_its_two_rims() {
        let tube = part_of(tube(5.0, 0.0, 10.0));
        let band = body(&blend(&tube, &tube, json!({"continuity": "g0"})).expect("blend"));
        close(area(&band), 100.0 * std::f64::consts::PI, 1.0e-3);
    }

    /// Every blend draws all its faces at every level of the display, the finest included,
    /// where the kernel's mesher gives up on the even-curvature blend.
    #[test]
    fn blends_draw_every_face_at_every_display_level() {
        let (a, b) = (part_of(tube(5.0, 0.0, 10.0)), part_of(tube(8.0, 25.0, 10.0)));
        for order in ["g0", "g1", "g2"] {
            let sheet = body(&blend(&a, &b, json!({"continuity": order})).expect("blend"));
            for tolerance in [0.05, 0.0125, 0.00625] {
                let plan = nodecraft_layers::plan_kernel(&sheet, tolerance, None).expect("plan");
                assert_eq!(plan.stats.unmeshed_faces, [], "{order} at {tolerance}");
                assert_eq!(plan.plan.faces.len(), 1, "{order} at {tolerance}");
            }
        }
    }
}
