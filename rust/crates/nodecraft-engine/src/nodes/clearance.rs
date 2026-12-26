//! Clearance Check: detect solid overlaps and verify minimum clearance between
//! two Parts or pairwise across bodies inside a single multi-body Part.
//!
//! Collision and distance both come from one kernel search, [`scx_bodyq::contact`], which
//! brackets the gap between two bodies' exact boundaries between proved bounds. A pair passes
//! on the lower bound alone, so no approximation can pass a part that is too close.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

use nodecraft_solidcore::scx_bodyq::{self, ContactError, Interiors, PointClass, classify_point};
use nodecraft_solidcore::{Brep, SolidBody, cancel};
use scx_boolean::{BooleanError, BooleanUnsupported, Interference, InterferenceUnsupported};
use scx_brep::op::{Cx, NoTrace, Scratch, Settings};
use scx_num::budget::{Budget, Stop};
use scx_num::certified::boxes_apart;
use scx_surface::{Aim, Bracket, Short};

use super::{BuiltinNode, NodeView, PartEval};
use crate::{Part, RequestIndex, contract_number};

/// The bracket width (mm) at which a gap is settled, and so also how far a proved lower bound
/// may fall short of a requirement the gap meets exactly. A tenth of the kernel's resolution.
const SETTLED_MM: f64 = 1.0e-6;

/// How near the reported minimum distance is to the true one (mm).
const REPORTED_MM: f64 = 1.0e-3;

/// The kernel work spent on every pair searched, about a quarter of a second at most. Pairs
/// nearest at a point or along a line settle well inside it.
const FIRST_UNITS: u64 = 100_000;

/// The kernel work spent on a pair the first search leaves open where that matters, a few
/// seconds at most: bodies nearest all along a circle, such as a ring round a shaft.
const LONG_UNITS: u64 = 2_000_000;

const CANCELLED: &str = "Clearance Check was cancelled";

/// What the check found for one pair of bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PairGap {
    /// The bodies share material.
    Collision,
    /// Their distance (mm): never more than the true one, and within [`REPORTED_MM`] of it.
    Measured(f64),
    /// Proved to have the clearance, or proved not to, and not to be the nearest pair, so the
    /// distance was not measured.
    Unmeasured { clears: bool },
    /// The kernel could not decide the pair within its budget.
    Undecided,
}

/// One pair of bodies, by index into A and into B (or into A twice without a B).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClearancePair {
    pub a: usize,
    pub b: usize,
    pub gap: PairGap,
}

/// Summary of a clearance check across body pairs.
#[derive(Clone, Debug)]
pub(crate) struct ClearanceReport {
    pub collisions: usize,
    /// The least distance over all pairs, measured as [`PairGap::Measured`] is; `None` when
    /// nothing was compared or the kernel could not measure it.
    pub min_distance_mm: Option<f64>,
    /// Every pair is proved clear. False when nothing was compared.
    pub passed: bool,
    pub pairs: Vec<ClearancePair>,
    /// What the kernel could not settle, by pair.
    pub doubts: Vec<String>,
}

impl ClearanceReport {
    /// The nearest pair with a distance to show.
    fn nearest(&self) -> Option<&ClearancePair> {
        self.pairs
            .iter()
            .filter_map(|pair| match pair.gap {
                PairGap::Collision => Some((0.0, pair)),
                PairGap::Measured(distance) => Some((distance, pair)),
                PairGap::Unmeasured { .. } | PairGap::Undecided => None,
            })
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map(|(_, pair)| pair)
    }

    /// Whether some pair is apart but nearer than `required`.
    fn has_short_gap(&self, required: f64) -> bool {
        self.pairs.iter().any(|pair| match pair.gap {
            PairGap::Measured(distance) => !meets(distance, required),
            PairGap::Unmeasured { clears } => !clears,
            PairGap::Collision | PairGap::Undecided => false,
        })
    }
}

/// Whether a proved lower bound meets the requirement, equality included.
fn meets(lower: f64, required: f64) -> bool {
    lower + SETTLED_MM >= required
}

/// What the kernel has proved about one pair of bodies so far.
#[derive(Clone, Debug)]
struct Proved {
    lower: f64,
    upper: f64,
    /// Whether one body has material inside the other; `None` while undecided.
    collides: Option<bool>,
    /// The most work a search has used up without meeting its aim: another needs more than this
    /// to prove anything new. `u64::MAX` where no budget would help.
    exhausted: u64,
    /// Why the last search fell short.
    doubt: Option<String>,
}

impl Proved {
    /// What two boxes `apart` from each other prove before any search.
    fn by_boxes(apart: f64) -> Self {
        Self {
            lower: apart,
            upper: f64::INFINITY,
            collides: (apart > 0.0).then_some(false),
            exhausted: 0,
            doubt: None,
        }
    }

    /// Proved bounds on the bodies' distance. It is nought where they share material, however
    /// far apart their boundaries are, so until that is ruled out nothing holds from below.
    fn distance(&self) -> (f64, f64) {
        match self.collides {
            Some(true) => (0.0, 0.0),
            Some(false) => (self.lower, self.upper),
            None => (0.0, self.upper),
        }
    }

    /// Whether the distance is known to within `width`.
    fn is_within(&self, width: f64) -> bool {
        let (lower, upper) = self.distance();
        upper - lower <= width
    }

    /// Whether the pair has the clearance: proved, disproved, or neither.
    fn clears(&self, required: f64) -> Option<bool> {
        let (lower, upper) = self.distance();
        if self.collides == Some(true) || upper < required - SETTLED_MM {
            return Some(false);
        }
        match (self.collides, meets(lower, required)) {
            (Some(false), true) => Some(true),
            (Some(false), false) if self.is_within(SETTLED_MM) => Some(false),
            _ => None,
        }
    }

    fn outcome(&self, required: f64) -> PairGap {
        match (self.collides, self.clears(required)) {
            (Some(true), _) => PairGap::Collision,
            (Some(false), Some(_)) if self.is_within(REPORTED_MM) => PairGap::Measured(self.lower),
            (Some(false), Some(clears)) => PairGap::Unmeasured { clears },
            _ => PairGap::Undecided,
        }
    }

    /// Decide whether the bodies collide, and measure their distance to `width` unless they are
    /// proved farther apart than `far`.
    fn measure(
        &mut self,
        pair: [&SolidBody; 2],
        far: f64,
        width: f64,
        units: u64,
        stop: &Stop,
    ) -> Result<(), String> {
        // Asked against `far`, a search ends early on either side of it. Only on the far side is
        // that enough.
        let against_far = far.is_finite().then_some(Aim::Decide { allowance: far, width });
        for aim in against_far.into_iter().chain([Aim::Width(width)]) {
            if self.collides.is_some() && (self.lower > far || self.is_within(width)) {
                break;
            }
            self.search(pair, aim, units, stop)?;
        }
        Ok(())
    }

    /// Search for a bracket that meets `aim` within `units` of work, and keep all it proves.
    /// The only error is cancellation.
    fn search(
        &mut self,
        pair: [&SolidBody; 2],
        aim: Aim,
        units: u64,
        stop: &Stop,
    ) -> Result<(), String> {
        if units <= self.exhausted {
            return Ok(());
        }
        let [a, b] = pair.map(|body| body.brep().inner());
        let ended = scx_bodyq::contact(a, b, aim, &mut Budget::new(units), stop);
        self.doubt = ended.as_ref().err().map(ToString::to_string);
        let interiors = match ended {
            Ok(contact) => {
                self.narrow(contact.closest.gap);
                contact.interiors
            }
            Err(_) if stop.is_set() => return Err(CANCELLED.to_owned()),
            Err(ContactError::Short { reached, why }) => {
                self.narrow(reached.gap);
                self.exhausted = if matches!(why, Short::Exhausted(_)) { units } else { u64::MAX };
                if self.collides.is_some() || self.lower <= 0.0 {
                    return Ok(());
                }
                // A search cut short says nothing of the interiors. This one ends as soon as it
                // proves again that the boundaries are apart, and then reads them.
                let apart = Aim::Against(0.0);
                match scx_bodyq::contact(a, b, apart, &mut Budget::new(units), stop) {
                    Ok(contact) => contact.interiors,
                    Err(_) if stop.is_set() => return Err(CANCELLED.to_owned()),
                    Err(_) => return Ok(()),
                }
            }
            Err(ContactError::Query(_)) => {
                self.exhausted = u64::MAX;
                return Ok(());
            }
        };
        if self.collides.is_none() {
            match material_shared(pair, interiors, self.lower, stop) {
                Ok(shared) => self.collides = Some(shared),
                Err(_) if stop.is_set() => return Err(CANCELLED.to_owned()),
                Err(why) => {
                    self.doubt = Some(why);
                    self.exhausted = u64::MAX;
                }
            }
        }
        Ok(())
    }

    fn narrow(&mut self, gap: Bracket) {
        self.lower = self.lower.max(gap.lower());
        self.upper = self.upper.min(gap.upper());
    }
}

/// Whether two bodies share material, given what the contact search found of their interiors.
fn material_shared(
    pair: [&SolidBody; 2],
    interiors: Interiors,
    apart: f64,
    stop: &Stop,
) -> Result<bool, String> {
    let [a, b] = pair.map(|body| body.brep().inner());
    if !pair.iter().all(|body| body.brep().is_solid()) {
        // A surface has no interior, so the search cannot see one buried in a solid. With the
        // boundaries apart each piece of it is wholly inside or wholly outside.
        if apart <= 0.0 {
            return Err("a surface that meets a body has no material to test".to_owned());
        }
        return Ok(has_vertex_inside(a, b, stop)? || has_vertex_inside(b, a, stop)?);
    }
    match interiors {
        Interiors::Overlap => return Ok(true),
        Interiors::Disjoint => return Ok(false),
        Interiors::Undecided => {}
    }
    // Boundaries that meet with no separating plane or cylinder, such as a screw seated in its
    // countersink: the kernel decides these by the exact intersection.
    let doc = nodecraft_solidcore::default_document();
    let settings = Settings::new().with_budget(LONG_UNITS);
    let mut scratch = Scratch::new();
    let mut cx = Cx::new(&doc, &settings, &mut scratch, stop, &NoTrace);
    match scx_boolean::interference(a, b, &mut cx) {
        Ok(Interference::Overlap { .. }) => Ok(true),
        Ok(_) => Ok(false),
        // Raised only when naming the touching faces, after the overlap is ruled out.
        Err(BooleanError::Unsupported(BooleanUnsupported::Interference(
            InterferenceUnsupported::Unsettled { .. },
        ))) => Ok(false),
        Err(error) => Err(error.to_string()),
    }
}

fn has_vertex_inside(
    body: &scx_brep::Brep,
    of: &scx_brep::Brep,
    stop: &Stop,
) -> Result<bool, String> {
    let mut budget = Budget::new(LONG_UNITS);
    for vertex in body.vertices() {
        let class = classify_point(of, vertex.point(), &mut budget, stop)
            .map_err(|error| error.to_string())?;
        if matches!(class, PointClass::In(id) if of.region(id).is_some_and(|r| r.is_solid())) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// A finished pair, kept for as long as both its bodies are.
struct Remembered {
    /// Held weakly: the address in the key cannot be reused while this exists.
    bodies: [Weak<Brep>; 2],
    proved: Proved,
}

/// Proofs about pairs of immutable bodies, by address. The node report asks the question the
/// evaluation has just answered, on every pass, and moving one body of an assembly leaves every
/// other pair as it was.
static REMEMBERED: LazyLock<Mutex<HashMap<[usize; 2], Remembered>>> = LazyLock::new(Mutex::default);

fn address(pair: [&SolidBody; 2]) -> [usize; 2] {
    pair.map(|body| std::ptr::from_ref(body.brep()) as usize)
}

fn recall(pair: [&SolidBody; 2]) -> Option<Proved> {
    let remembered = REMEMBERED.lock().unwrap_or_else(PoisonError::into_inner);
    remembered.get(&address(pair)).map(|entry| entry.proved.clone())
}

fn remember(pair: [&SolidBody; 2], proved: &Proved) {
    let bodies = pair.map(|body| Arc::downgrade(&body.shared()));
    REMEMBERED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(address(pair), Remembered { bodies, proved: proved.clone() });
}

fn forget_dropped_bodies() {
    REMEMBERED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|_, entry| entry.bodies.iter().all(|body| body.strong_count() > 0));
}

/// A pair of bodies to check and how far apart their boxes prove them to be.
struct Candidate<'a> {
    a: usize,
    b: usize,
    bodies: [&'a SolidBody; 2],
    apart: f64,
    proved: Option<Proved>,
}

/// Check clearance between every body in `a` and every body in `b` (when `b` is
/// `Some`), or pairwise across distinct `(i, j)` with `i < j` inside `a` (when
/// `b` is `None`).
///
/// # Errors
///
/// A body that cannot be placed, or cancellation. A pair the kernel cannot settle is not an
/// error: it fails the check and is named in `doubts`.
pub(crate) fn check_clearance(
    a: &Part,
    b: Option<&Part>,
    min_clearance: f64,
) -> Result<ClearanceReport, String> {
    check_within(a, b, min_clearance, FIRST_UNITS, LONG_UNITS)
}

fn check_within(
    a: &Part,
    b: Option<&Part>,
    min_clearance: f64,
    first_units: u64,
    long_units: u64,
) -> Result<ClearanceReport, String> {
    // A kernel worker's job carries its own stop; the coordinator thread has the revision's.
    let stop = if crate::kernel_pool::is_on_worker_thread() {
        cancel::current_stop()
    } else {
        crate::kernel_pool::with_current_token(cancel::current_stop)
    };
    let bodies_a = a.realized_bodies()?;
    let bodies_b = b.map(Part::realized_bodies).transpose()?;
    let mut candidates = Vec::new();
    for (i, body_a) in bodies_a.iter().enumerate() {
        let (others, first) = bodies_b.as_ref().map_or((&bodies_a, i + 1), |b| (b, 0));
        for (j, body_b) in others.iter().enumerate().skip(first) {
            let boxes = [body_a, body_b].map(|body| body.brep().inner().bounding_box());
            let apart = match boxes {
                [Some(box_a), Some(box_b)] => boxes_apart(&box_a, &box_b),
                _ => 0.0,
            };
            candidates.push(Candidate {
                a: i,
                b: j,
                bodies: [body_a, body_b],
                apart,
                proved: None,
            });
        }
    }

    // Nearest boxes first, until the boxes alone prove that every pair left is clear and that
    // none of them can be the nearest.
    candidates.sort_by(|x, y| x.apart.total_cmp(&y.apart));
    let mut nearest = f64::INFINITY;
    for pair in &mut candidates {
        if meets(pair.apart, min_clearance) && pair.apart >= nearest {
            break;
        }
        let mut proved = recall(pair.bodies).unwrap_or_else(|| Proved::by_boxes(pair.apart));
        // Farther apart than this, a pair is clear and is not the nearest.
        let far = nearest.max(min_clearance);
        proved.measure(pair.bodies, far, SETTLED_MM, first_units, &stop)?;
        remember(pair.bodies, &proved);
        nearest = nearest.min(proved.distance().1);
        pair.proved = Some(proved);
    }

    // Spend more only on the pairs that may hold the minimum or whose verdict is open.
    for pair in &mut candidates {
        let Some(proved) = &mut pair.proved else { continue };
        proved.measure(pair.bodies, nearest, REPORTED_MM, long_units, &stop)?;
        if proved.clears(min_clearance).is_none() {
            let aim = Aim::Against((min_clearance - SETTLED_MM).max(0.0));
            proved.search(pair.bodies, aim, long_units, &stop)?;
        }
        remember(pair.bodies, proved);
        nearest = nearest.min(proved.distance().1);
    }
    forget_dropped_bodies();

    candidates.sort_by_key(|pair| (pair.a, pair.b));
    let least = candidates
        .iter()
        .filter_map(|pair| Some(pair.proved.as_ref()?.distance().0))
        .min_by(f64::total_cmp);
    let min_distance_mm = least.filter(|least| nearest - least <= REPORTED_MM);
    let mut doubts = Vec::new();
    let mut pairs = Vec::with_capacity(candidates.len());
    for pair in &candidates {
        let gap = match &pair.proved {
            None => PairGap::Unmeasured { clears: true },
            Some(proved) => {
                let gap = proved.outcome(min_clearance);
                let holds_minimum = min_distance_mm.is_none() && least == Some(proved.distance().0);
                if gap == PairGap::Undecided || holds_minimum {
                    doubts.push(describe_doubt(a, b, pair, proved, min_clearance));
                }
                gap
            }
        };
        pairs.push(ClearancePair { a: pair.a, b: pair.b, gap });
    }
    let passed = !pairs.is_empty()
        && candidates.iter().all(|pair| {
            pair.proved.as_ref().is_none_or(|proved| proved.clears(min_clearance) == Some(true))
        });
    Ok(ClearanceReport {
        collisions: pairs.iter().filter(|pair| pair.gap == PairGap::Collision).count(),
        min_distance_mm,
        passed,
        pairs,
        doubts,
    })
}

fn describe_doubt(
    a: &Part,
    b: Option<&Part>,
    pair: &Candidate<'_>,
    proved: &Proved,
    required: f64,
) -> String {
    let (lower, upper) = proved.distance();
    let names = pair_names(a, b, pair.a, pair.b);
    let range = if upper.is_finite() {
        format!("the gap is between {} and {} mm", show_mm(lower), show_mm(upper))
    } else {
        format!("the gap is at least {} mm", show_mm(lower))
    };
    let open = if proved.collides.is_none() {
        "whether they collide is not decided"
    } else if proved.clears(required).is_none() {
        "whether that meets the requirement is not decided"
    } else {
        "too wide to report as the minimum distance"
    };
    let why = proved.doubt.as_deref().map(|why| format!(" ({why})")).unwrap_or_default();
    format!("Clearance check could not settle {names}: {range}, {open}{why}")
}

/// The two bodies of a pair as the user knows them: by name, or by input and position.
fn pair_names(a: &Part, b: Option<&Part>, i: usize, j: usize) -> String {
    let name = |part: &Part, port: &str, index: usize| match &part.bodies[index].name {
        Some(name) => format!("{name:?}"),
        None => format!("{port}body {}", index + 1),
    };
    match b {
        Some(b) => format!("{} and {}", name(a, "A ", i), name(b, "B ", j)),
        None => format!("{} and {}", name(a, "", i), name(a, "", j)),
    }
}

/// Millimetres to three decimals, or to the settled width where three would hide a difference.
fn show_mm(mm: f64) -> String {
    let text = format!("{mm:.6}");
    let shortest = text.len() - 3;
    let significant = text.trim_end_matches('0').len();
    text[..significant.max(shortest)].to_owned()
}

/// Registered for the `clearance` contract id.
pub(crate) struct ClearanceNode;

impl ClearanceNode {
    fn report_values(
        node: NodeView<'_>,
        a: &Part,
        b: Option<&Part>,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let min_clearance = contract_number("clearance", node.values, "minClearance").max(0.0);
        // The evaluation has already put a failure on the node; it leaves nothing to report.
        let r = check_clearance(a, b, min_clearance).ok()?;
        let undecided = r.pairs.iter().filter(|pair| pair.gap == PairGap::Undecided).count();
        let mut out = std::collections::BTreeMap::new();
        out.insert("passed".into(), serde_json::json!(r.passed));
        out.insert("collisions".into(), serde_json::json!(r.collisions));
        if let Some(distance) = r.min_distance_mm {
            let to_settled = (distance * 1.0e6).round() / 1.0e6;
            out.insert("min_distance_mm".into(), serde_json::json!(to_settled));
        }
        if undecided > 0 {
            out.insert("undecided_pairs".into(), serde_json::json!(undecided));
        }
        out.insert("required_mm".into(), serde_json::json!(min_clearance));
        Some(out)
    }
}

impl BuiltinNode for ClearanceNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["clearance"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let Some(a) = ctx.input_part(&["a", "shape"])? else {
            return Err("Clearance Check has no A input".into());
        };
        let b = ctx.input_part(&["b"])?;
        let min_clearance = contract_number("clearance", node.values, "minClearance").max(0.0);

        let report = check_clearance(a.as_ref(), b.as_deref(), min_clearance)?;
        let mut warnings = Vec::new();
        if report.pairs.is_empty() {
            warnings.push(match &b {
                Some(b) => format!(
                    "Clearance check compared nothing: A has {} bodies and B has {}",
                    a.bodies.len(),
                    b.bodies.len()
                ),
                None => format!(
                    "Clearance check compared nothing: it needs two bodies and A has {}",
                    a.bodies.len()
                ),
            });
        }
        if report.collisions > 0 || report.has_short_gap(min_clearance) {
            let distance = report
                .min_distance_mm
                .map_or_else(|| "not settled".to_owned(), |mm| format!("{} mm", show_mm(mm)));
            let nearest = report
                .nearest()
                .map(|pair| format!(" between {}", pair_names(&a, b.as_deref(), pair.a, pair.b)))
                .unwrap_or_default();
            warnings.push(format!(
                "Clearance check failed: {} collision(s), min distance {distance}{nearest} (required {} mm)",
                report.collisions,
                show_mm(min_clearance)
            ));
        }
        warnings.extend(report.doubts);
        ctx.warn(warnings);

        let mut bodies = a.bodies.clone();
        let mut sketches = a.sketches.clone();
        let mut datums = a.datums.clone();
        if let Some(b_part) = b {
            bodies.extend(b_part.bodies.clone());
            sketches.extend(b_part.sketches.clone());
            datums.extend(b_part.datums.clone());
        }
        Ok(Part { bodies, sketches, datums, physics: None, optics: None })
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        4
    }

    fn data_outputs(
        &self,
        node: NodeView<'_>,
        _part: &Part,
        ctx: &mut dyn PartEval,
    ) -> Result<super::DataOutputs, String> {
        use crate::data_eval::DataValue::{Bool, Number};
        let a = ctx.input_part(&["a", "shape"])?.ok_or("Clearance Check has no A input")?;
        let b = ctx.input_part(&["b"])?;
        let min_clearance = contract_number("clearance", node.values, "minClearance").max(0.0);
        let report = check_clearance(&a, b.as_deref(), min_clearance)?;
        let undecided = report.pairs.iter().any(|pair| pair.gap == PairGap::Undecided);
        let mut out = super::DataOutputs::new();
        out.insert("passed".into(), Bool(report.passed));
        if let Some(distance) = report.min_distance_mm {
            out.insert("minDistance".into(), Number(distance));
        }
        // With an undecided pair the count is only a lower bound.
        if !undecided {
            out.insert("collisions".into(), Number(report.collisions as f64));
        }
        if !undecided || report.collisions > 0 {
            out.insert("interfering".into(), Bool(report.collisions > 0));
        }
        Ok(out)
    }

    fn node_report(
        &self,
        node: NodeView<'_>,
        part: &Part,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        Self::report_values(node, part, None)
    }

    fn node_report_from_inputs(
        &self,
        node: NodeView<'_>,
        _part: &Part,
        input: &dyn Fn(&[&str]) -> Result<Option<Arc<Part>>, String>,
    ) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
        let a = input(&["a", "shape"]).ok()??;
        let b = input(&["b"]).ok()?;
        Self::report_values(node, &a, b.as_deref())
    }

    fn suppression_source(&self, node: NodeView<'_>, index: &RequestIndex<'_>) -> Option<String> {
        index
            .first_incoming(node.id, "a")
            .or_else(|| index.first_incoming(node.id, "shape"))
            .map(|link| link.from.clone())
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        let mut layout = Vec::new();
        if let Some(a) = super::input_layout(inputs, "a") {
            layout.extend(a.iter().cloned());
        }
        if let Some(b) = super::input_layout(inputs, "b") {
            layout.extend(b.iter().cloned());
        }
        (!layout.is_empty()).then_some(layout)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use scx_num::frame::Frame;
    use scx_num::units::Length;
    use scx_num::vector3d::{Point3, Vec3};

    use super::*;
    use crate::node_task::{ExactNodeTask, TaskResult};
    use crate::nodes::{
        ExportInput, InputSection, InputState, NodeDiagnostic, ProfileInput, StepImport, UnionRun,
    };

    struct TestClearanceEval {
        a: Option<Arc<Part>>,
        b: Option<Arc<Part>>,
        warnings: Vec<String>,
    }

    impl PartEval for TestClearanceEval {
        fn input_part(&mut self, ports: &[&str]) -> Result<Option<Arc<Part>>, String> {
            if ports.contains(&"a") {
                Ok(self.a.clone())
            } else if ports.contains(&"b") {
                Ok(self.b.clone())
            } else {
                Ok(None)
            }
        }

        fn step_import(&mut self, _node: NodeView<'_>) -> Result<Option<StepImport>, String> {
            Ok(None)
        }

        fn export_input(&mut self, _node: NodeView<'_>) -> ExportInput {
            unreachable!("not used in ClearanceNode tests")
        }

        fn input_state(&mut self, port: &str) -> InputState {
            match port {
                "a" if self.a.is_some() => InputState::Active,
                "b" if self.b.is_some() => InputState::Active,
                _ => InputState::Unconnected,
            }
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
            crate::node_task::execute_exact(task, "clearance-test", 0).map(TaskResult::from)
        }

        fn warn(&mut self, warnings: Vec<String>) {
            self.warnings.extend(warnings);
        }

        fn record_diagnostics(&mut self, _diagnostics: Vec<NodeDiagnostic>) {}

        fn record_error(&mut self, _message: String) {}
    }

    #[test]
    fn separated_boxes_pass_with_accurate_min_distance() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([15.0, 0.0, 0.0], [10.0, 10.0, 10.0]));

        let report = check_clearance(&a, Some(&b), 0.2).expect("clearance");
        assert!(report.passed, "expected separated boxes to pass: {report:?}");
        assert_eq!(report.collisions, 0);
        assert_eq!(report.pairs.len(), 1);
        assert!(
            (report.min_distance_mm.expect("a distance") - 5.0).abs() < 1.0e-3,
            "expected ~5.0 mm gap, got {:?}",
            report.min_distance_mm
        );
    }

    #[test]
    fn overlapping_boxes_report_collision_and_fail() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([5.0, 0.0, 0.0], [10.0, 10.0, 10.0]));

        let report = check_clearance(&a, Some(&b), 0.2).expect("clearance");
        assert!(!report.passed, "expected overlapping boxes to fail: {report:?}");
        assert_eq!(report.collisions, 1);
        assert_eq!(report.min_distance_mm, Some(0.0));
        assert_eq!(report.pairs.len(), 1);
    }

    #[test]
    fn single_multibody_part_pairwise_check_detects_overlap_and_clean_pairs() {
        let bodies = vec![
            SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([6.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([30.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
        ];
        let part = Part::from_bodies(bodies);

        let report = check_clearance(&part, None, 0.2).expect("clearance");
        assert_eq!(report.pairs.len(), 3, "3 bodies have 3 distinct pairs");
        assert_eq!(report.collisions, 1, "only bodies 0 and 1 overlap");
        assert!(!report.passed);
        assert_eq!(report.min_distance_mm, Some(0.0));

        let clean_part = Part::from_bodies(vec![
            SolidBody::new(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
            SolidBody::new(crate::scx_test_box([14.0, 0.0, 0.0], [10.0, 10.0, 10.0])),
        ]);
        let clean = check_clearance(&clean_part, None, 0.2).expect("clearance");
        assert!(clean.passed);
        assert_eq!(clean.collisions, 0);
        assert!((clean.min_distance_mm.expect("a distance") - 4.0).abs() < 1.0e-3);
    }

    #[test]
    fn clearance_node_warns_on_collision_and_combines_parts() {
        let a = Part::from_brep(crate::scx_test_box([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let b = Part::from_brep(crate::scx_test_box([5.0, 0.0, 0.0], [10.0, 10.0, 10.0]));
        let mut ctx =
            TestClearanceEval { a: Some(Arc::new(a)), b: Some(Arc::new(b)), warnings: Vec::new() };
        let values = serde_json::json!({ "minClearance": 0.5 });
        let view = NodeView::new("clr-1", "clearance", &values, false);
        let combined = ClearanceNode.evaluate(view, &mut ctx).expect("clearance evaluate");

        assert_eq!(combined.bodies.len(), 2);
        assert_eq!(ctx.warnings.len(), 1);
        assert!(ctx.warnings[0].contains("1 collision"), "{:?}", ctx.warnings);
        assert!(ctx.warnings[0].contains("0.000 mm"), "{:?}", ctx.warnings);
    }

    fn frame(origin: [f64; 3], axis: [f64; 3]) -> Frame {
        let across = if axis[2].abs() > 0.5 { Vec3::X } else { Vec3::Z };
        let axis = Vec3::new(axis[0], axis[1], axis[2]);
        Frame::new(Point3::new(origin[0], origin[1], origin[2]), axis, across).expect("frame")
    }

    fn cylinder(origin: [f64; 3], axis: [f64; 3], radius: f64, height: f64) -> Part {
        let (radius, height) = (Length::from_mm(radius), Length::from_mm(height));
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::cylinder(&frame(origin, axis), radius, height, cx)
        })
        .expect("cylinder");
        Part::from_brep(Brep::new(made.body))
    }

    fn sphere(centre: [f64; 3], radius: f64) -> Part {
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::sphere(&frame(centre, [0.0, 0.0, 1.0]), Length::from_mm(radius), cx)
        })
        .expect("sphere");
        Part::from_brep(Brep::new(made.body))
    }

    fn torus(centre: [f64; 3], major: f64, minor: f64) -> Part {
        let (major, minor) = (Length::from_mm(major), Length::from_mm(minor));
        let made = nodecraft_solidcore::with_cx(|cx| {
            scx_make::torus(&frame(centre, [0.0, 0.0, 1.0]), major, minor, cx)
        })
        .expect("torus");
        Part::from_brep(Brep::new(made.body))
    }

    fn cuboid(origin: [f64; 3], size: [f64; 3]) -> Part {
        Part::from_brep(crate::scx_test_box(origin, size))
    }

    /// A 40 x 40 x 10 plate with a hole of radius 5 through its middle.
    fn drilled_plate() -> Part {
        let plate = crate::scx_test_box([0.0; 3], [40.0, 40.0, 10.0]);
        let drill = cylinder([20.0, 20.0, -5.0], [0.0, 0.0, 1.0], 5.0, 20.0);
        let cut = nodecraft_solidcore::with_cx(|cx| {
            let drill = drill.bodies[0].body.brep().inner();
            scx_boolean::boolean(plate.inner(), drill, scx_boolean::BooleanOp::Subtract, cx)
        })
        .expect("drilled plate");
        Part::from_brep(Brep::new(cut.body))
    }

    fn joined(parts: Vec<Part>) -> Part {
        let bodies = parts.into_iter().flat_map(|part| part.bodies).collect();
        Part { bodies, sketches: Vec::new(), datums: Vec::new(), physics: None, optics: None }
    }

    /// What the node shows the user: its report values and its warnings.
    #[derive(Debug)]
    struct Shown {
        passed: bool,
        collisions: u64,
        min_distance: Option<f64>,
        warnings: Vec<String>,
    }

    fn shown(a: &Part, b: Option<&Part>, required: f64) -> Shown {
        let (a, b) = (Arc::new(a.clone()), b.map(|b| Arc::new(b.clone())));
        let mut ctx = TestClearanceEval { a: Some(a.clone()), b: b.clone(), warnings: Vec::new() };
        let values = serde_json::json!({ "minClearance": required });
        let view = || NodeView::new("clr", "clearance", &values, false);
        let part = ClearanceNode.evaluate(view(), &mut ctx).expect("clearance evaluate");
        let input =
            |ports: &[&str]| Ok(if ports.contains(&"b") { b.clone() } else { Some(a.clone()) });
        let report =
            ClearanceNode.node_report_from_inputs(view(), &part, &input).expect("clearance report");
        Shown {
            passed: report["passed"].as_bool().expect("passed"),
            collisions: report["collisions"].as_u64().expect("collisions"),
            min_distance: report.get("min_distance_mm").and_then(serde_json::Value::as_f64),
            warnings: ctx.warnings,
        }
    }

    /// The node reports `truth` for the pair, and decides requirements a micron either side of it,
    /// and `truth` itself, the right way.
    fn assert_gap(name: &str, a: &Part, b: &Part, truth: f64) {
        for (first, second) in [(a, b), (b, a)] {
            for (required, passes) in
                [(truth - 1.0e-3, true), (truth, true), (truth + 1.0e-3, false)]
            {
                let shown = shown(first, Some(second), required);
                let distance = shown.min_distance.expect("a distance");
                assert!(
                    (distance - truth).abs() <= 1.0e-6,
                    "{name}: true gap {truth:.6} mm, reported {distance:.6} mm"
                );
                assert_eq!(shown.collisions, 0, "{name} at {required}: {shown:?}");
                assert_eq!(shown.passed, passes, "{name} at {required}: {shown:?}");
                assert_eq!(shown.warnings.is_empty(), passes, "{name} at {required}: {shown:?}");
            }
        }
    }

    const Z: [f64; 3] = [0.0, 0.0, 1.0];

    #[test]
    fn parallel_cylinders_are_their_axes_apart_less_their_radii() {
        // Axes 20 apart at 37 degrees, radii 5 and 7; one runs on past the other's ends.
        let (sin, cos) = 37.0_f64.to_radians().sin_cos();
        let a = cylinder([0.0; 3], Z, 5.0, 30.0);
        let b = cylinder([20.0 * cos, 20.0 * sin, -4.0], Z, 7.0, 50.0);
        assert_gap("parallel cylinders", &a, &b, 8.0);
    }

    #[test]
    fn sphere_over_a_box_face_is_its_height_less_its_radius() {
        let a = sphere([4.0, 6.0, 15.657], 5.0);
        let b = cuboid([0.0; 3], [10.0; 3]);
        assert_gap("sphere over box", &a, &b, 0.657);
    }

    /// The boxes of these spheres are only 19.05 mm apart, which used to be reported as the
    /// distance, and the first pair is near enough to be meshed.
    #[test]
    fn diagonal_spheres_are_their_centres_apart_less_their_radii() {
        let a = sphere([0.0; 3], 4.0);
        let near = 194.0_f64.sqrt() - 9.0;
        assert_gap("near diagonal spheres", &a, &sphere([7.0, 8.0, 9.0], 5.0), near);
        let far = 1200.0_f64.sqrt() - 9.0;
        assert_gap("far diagonal spheres", &a, &sphere([20.0; 3], 5.0), far);
        let shown = shown(&a, Some(&sphere([20.0; 3], 5.0)), 0.2);
        assert!((shown.min_distance.expect("a distance") - far).abs() <= 1.0e-6, "{shown:?}");
    }

    #[test]
    fn cylinder_beside_a_box_edge_is_its_axis_distance_less_its_radius() {
        let a = cylinder([15.0, 16.0, 0.0], Z, 3.0, 10.0);
        let b = cuboid([0.0; 3], [10.0; 3]);
        assert_gap("cylinder beside edge", &a, &b, 5.0_f64.hypot(6.0) - 3.0);
    }

    #[test]
    fn pin_in_a_hole_has_its_radial_clearance_and_no_collision() {
        let plate = drilled_plate();
        let pin = |x: f64, radius: f64| cylinder([x, 20.0, -5.0], Z, radius, 20.0);
        assert_gap("centred pin", &plate, &pin(20.0, 4.9), 0.1);
        assert_gap("pin off centre", &plate, &pin(20.06, 4.9), 0.04);

        let flush = shown(&plate, Some(&pin(20.0, 5.0)), 0.0);
        assert!(flush.passed && flush.collisions == 0, "a flush pin only touches: {flush:?}");
        assert_eq!(flush.min_distance, Some(0.0));
        let tight = shown(&plate, Some(&pin(20.0, 5.01)), 0.0);
        assert!(!tight.passed && tight.collisions == 1, "an oversize pin collides: {tight:?}");
    }

    #[test]
    fn touching_bodies_are_nought_apart_and_do_not_collide() {
        let a = cuboid([0.0; 3], [10.0; 3]);
        let pairs = [
            ("whole face", cuboid([10.0, 0.0, 0.0], [10.0; 3])),
            ("part of a face", cuboid([10.0, 3.0, 4.0], [10.0; 3])),
            ("an edge", cuboid([10.0, 10.0, 0.0], [10.0; 3])),
            ("a corner", cuboid([10.0; 3], [10.0; 3])),
            ("sphere on a face", sphere([5.0, 5.0, 13.0], 3.0)),
        ];
        for (name, b) in &pairs {
            let at_nought = shown(&a, Some(b), 0.0);
            assert_eq!(at_nought.min_distance, Some(0.0), "{name}: {at_nought:?}");
            assert_eq!(at_nought.collisions, 0, "{name}: {at_nought:?}");
            assert!(at_nought.passed && at_nought.warnings.is_empty(), "{name}: {at_nought:?}");
            let above = shown(&a, Some(b), 0.2);
            assert!(!above.passed && above.collisions == 0, "{name}: {above:?}");
        }
    }

    #[test]
    fn shared_material_is_a_collision_however_the_boundaries_lie() {
        let a = cuboid([0.0; 3], [10.0; 3]);
        let pairs = [
            ("corner overlap", cuboid([5.0; 3], [10.0; 3])),
            ("the same body", a.clone()),
            // No boundary comes within 3 mm of the other.
            ("box inside the material", cuboid([3.0; 3], [4.0; 3])),
            ("sphere sunk a micron into a face", sphere([5.0, 5.0, 12.999], 3.0)),
            ("rod through", cylinder([5.0, 5.0, -5.0], Z, 2.0, 20.0)),
            (
                "surface inside the material",
                Part::from_brep(crate::scx_test_sheet([3.0; 3], [4.0; 2])),
            ),
        ];
        for (name, b) in &pairs {
            for (first, second) in [(&a, b), (b, &a)] {
                let shown = shown(first, Some(second), 0.0);
                assert_eq!(shown.collisions, 1, "{name}: {shown:?}");
                assert_eq!(shown.min_distance, Some(0.0), "{name}: {shown:?}");
                assert!(!shown.passed && shown.warnings.len() == 1, "{name}: {shown:?}");
            }
        }
    }

    #[test]
    fn a_requirement_the_gap_only_just_misses_fails() {
        let a = cylinder([0.0; 3], Z, 5.0, 30.0);
        let at = |gap: f64| cylinder([12.0 + gap, 0.0, 0.0], Z, 7.0, 30.0);
        for (gap, passes) in [(1.0, true), (0.99999, false), (0.999, false), (1.00001, true)] {
            let shown = shown(&a, Some(&at(gap)), 1.0);
            assert_eq!(shown.passed, passes, "gap {gap}: {shown:?}");
        }
        // The message must not read "1.000 mm (required 1.000 mm)".
        let warnings = shown(&a, Some(&at(0.99999)), 1.0).warnings;
        assert!(warnings[0].contains("min distance 0.99999 mm"), "{warnings:?}");
    }

    #[test]
    fn placed_bodies_keep_their_gap() {
        let a = cylinder([0.0; 3], Z, 5.0, 30.0);
        let b = cylinder([20.0, 0.0, 0.0], Z, 7.0, 30.0);
        let place = |part: &Part| part.translated([120.0, -35.5, 8.25], [31.0, -17.0, 64.0]);
        assert_gap("turned and moved together", &place(&a), &place(&b), 8.0);

        // Turned about its own axis's midpoint, the second cylinder's axis passes over the
        // first's at the same 20 mm.
        let skew = b.translated_around_pivot([0.0; 3], [40.0, 0.0, 0.0], [20.0, 0.0, 15.0]);
        assert_gap("one turned", &a, &skew, 8.0);

        // A cube on its edge: that edge is sqrt(50) below its centre.
        let cube = cuboid([0.0; 3], [10.0; 3]);
        let tipped = cube.translated_around_pivot([0.0, 0.0, 14.0], [45.0, 0.0, 0.0], [5.0; 3]);
        assert_gap("edge over face", &cube, &tipped, 9.0 - 50.0_f64.sqrt());
    }

    /// The pair with the nearest boxes is not the nearest pair, and a pair the boxes rule out
    /// has no distance to show.
    #[test]
    fn the_minimum_is_over_every_pair_and_a_pair_left_out_shows_no_distance() {
        let part = joined(vec![
            sphere([0.0; 3], 4.0),
            sphere([9.0; 3], 4.0),
            cuboid([100.0, 0.0, 0.0], [10.0; 3]),
            cuboid([112.0, 0.0, 0.0], [10.0; 3]),
        ]);
        let spheres = 9.0 * 3.0_f64.sqrt() - 8.0;
        let report = check_clearance(&part, None, 0.2).expect("clearance");
        assert!(report.passed && report.collisions == 0 && report.doubts.is_empty(), "{report:?}");
        assert!((report.min_distance_mm.expect("a distance") - 2.0).abs() <= 1.0e-6, "{report:?}");
        let gaps: Vec<_> = report.pairs.iter().map(|pair| (pair.a, pair.b, pair.gap)).collect();
        let near = |gap: PairGap, truth: f64| matches!(gap, PairGap::Measured(mm) if (mm - truth).abs() <= 1.0e-6);
        assert_eq!(gaps.len(), 6);
        for (a, b, gap) in gaps {
            match (a, b) {
                (0, 1) => assert!(near(gap, spheres), "{gap:?}"),
                (2, 3) => assert!(near(gap, 2.0), "{gap:?}"),
                _ => assert_eq!(gap, PairGap::Unmeasured { clears: true }, "{a} {b}"),
            }
        }

        // Asked for more than the boxes prove, every pair is measured.
        let report = check_clearance(&part, None, 500.0).expect("clearance");
        assert!(!report.passed);
        assert!(
            report.pairs.iter().all(|pair| matches!(pair.gap, PairGap::Measured(_))),
            "{report:?}"
        );
    }

    /// A and B are checked against each other, not among themselves, in the warnings and the
    /// report alike.
    #[test]
    fn bodies_that_touch_inside_one_input_do_not_fail_the_check_against_the_other() {
        let a = joined(vec![cuboid([0.0; 3], [10.0; 3]), cuboid([10.0, 0.0, 0.0], [10.0; 3])]);
        let b = cuboid([25.0, 0.0, 0.0], [10.0; 3]);
        let shown = shown(&a, Some(&b), 1.0);
        assert!(shown.passed && shown.warnings.is_empty(), "{shown:?}");
        assert_eq!(shown.min_distance, Some(5.0), "{shown:?}");
    }

    /// A ring round a shaft is nearest all along a circle, where the bracket closes slowly.
    #[test]
    fn a_ring_round_a_shaft_is_measured_from_below_by_the_longer_search() {
        let ring = torus([0.0; 3], 10.0, 2.0);
        let shaft = cylinder([0.0, 0.0, -10.0], Z, 7.9, 20.0);
        let report = check_clearance(&ring, Some(&shaft), 0.05).expect("clearance");
        assert!(report.passed && report.doubts.is_empty(), "{report:?}");
        let distance = report.min_distance_mm.expect("a distance");
        assert!((0.099..=0.1).contains(&distance), "true gap 0.1 mm, reported {distance}");
    }

    /// A pair the kernel runs out of work on fails, by name, with no distance.
    #[test]
    fn an_undecided_pair_does_not_pass_and_is_named() {
        let ring = torus([0.0; 3], 10.0, 2.0);
        let mut shaft = cylinder([0.0, 0.0, -10.0], Z, 7.9, 20.0);
        shaft.bodies[0].name = Some("Shaft".to_owned());
        let report = check_within(&ring, Some(&shaft), 0.05, 50, 60).expect("clearance");
        assert!(!report.passed, "{report:?}");
        assert_eq!(report.collisions, 0);
        assert_eq!(report.min_distance_mm, None);
        assert_eq!(report.pairs[0].gap, PairGap::Undecided);
        assert_eq!(report.doubts.len(), 1);
        assert!(report.doubts[0].contains("A body 1 and \"Shaft\""), "{report:?}");
        assert!(report.doubts[0].contains("budget"), "{report:?}");

        // The proof picks up where it stopped once there is budget for it.
        let report = check_clearance(&ring, Some(&shaft), 0.05).expect("clearance");
        assert!(report.passed && report.doubts.is_empty(), "{report:?}");
    }

    /// Boundaries 3 mm apart are also what a body inside another's material looks like.
    #[test]
    fn a_wide_gap_does_not_pass_until_a_collision_is_ruled_out() {
        let open = Proved { upper: 3.0, collides: None, ..Proved::by_boxes(3.0) };
        assert_eq!(open.outcome(1.0), PairGap::Undecided);
        assert_eq!(open.distance(), (0.0, 3.0));
        let apart = Proved { collides: Some(false), ..open };
        assert_eq!(apart.outcome(1.0), PairGap::Measured(3.0));
    }

    #[test]
    fn a_check_with_nothing_to_compare_does_not_pass() {
        let lone = shown(&cuboid([0.0; 3], [10.0; 3]), None, 0.2);
        assert!(!lone.passed && lone.min_distance.is_none(), "{lone:?}");
        assert!(lone.warnings[0].contains("needs two bodies and A has 1"), "{lone:?}");
    }

    #[test]
    fn a_cancelled_check_is_an_error_and_keeps_nothing() {
        let a = cuboid([0.0; 3], [10.0; 3]);
        let b = cuboid([11.0, 0.0, 0.0], [10.0; 3]);
        let token = crate::kernel_pool::RevisionToken::new();
        token.cancel();
        crate::kernel_pool::set_current_revision_token(token);
        let cancelled = check_clearance(&a, Some(&b), 0.2);
        crate::kernel_pool::set_current_revision_token(crate::kernel_pool::RevisionToken::new());
        assert_eq!(cancelled.expect_err("cancelled"), CANCELLED);
        assert!(check_clearance(&a, Some(&b), 0.2).expect("clearance").passed);
    }

    /// Through the engine: the warning, the report and the output agree, and the report of a
    /// cached Part is the one its evaluation gave.
    #[test]
    fn a_graph_reports_the_distance_between_its_inputs() {
        let request = || {
            let cube = |id: &str, x: f64| {
                serde_json::json!({"id": id, "type": "translate", "cache": {"key": id},
                    "values": {"pos": [x, 0, 0]}})
            };
            serde_json::from_value::<nodecraft_protocol::Request>(serde_json::json!({
                "requestId": 1, "targets": ["check"], "meshTargets": [], "binaryMesh": false,
                "nodes": [
                    {"id": "ball", "type": "primitive", "cache": {"key": "ball"},
                     "values": {"primitiveType": "sphere", "radius": 5}},
                    cube("beside", 10.0), cube("away", 20.657),
                    {"id": "pair", "type": "combine", "cache": {"key": "pair"}, "values": {}},
                    {"id": "check", "type": "clearance", "cache": {"key": "check"},
                     "values": {"minClearance": 0.7}}
                ],
                "connections": [
                    {"from": "ball", "to": "beside", "in": "shape", "out": "shape"},
                    {"from": "ball", "to": "away", "in": "shape", "out": "shape"},
                    {"from": "ball", "to": "pair", "in": "shape", "out": "shape"},
                    {"from": "beside", "to": "pair", "in": "shape", "out": "shape"},
                    {"from": "pair", "to": "check", "in": "a", "out": "shape"},
                    {"from": "away", "to": "check", "in": "b", "out": "shape"}
                ]
            }))
            .expect("clearance request")
        };
        let first = crate::evaluate_exact(request(), crate::EngineCache::new(), None);
        assert!(first.response.node_errors.is_empty(), "{:?}", first.response.node_errors);
        let second = crate::evaluate_exact(request(), first.cache, None);
        for response in [&first.response, &second.response] {
            let report = &response.node_reports["check"];
            assert_eq!(report["min_distance_mm"], serde_json::json!(0.657), "{report:?}");
            assert_eq!(report["collisions"], serde_json::json!(0), "{report:?}");
            assert_eq!(report["passed"], serde_json::json!(false), "{report:?}");
            let warnings = &response.node_warnings["check"];
            assert_eq!(
                warnings.as_slice(),
                ["Clearance check failed: 0 collision(s), min distance 0.657 mm between \
                  A body 2 and B body 1 (required 0.700 mm)"],
            );
        }
    }
}
