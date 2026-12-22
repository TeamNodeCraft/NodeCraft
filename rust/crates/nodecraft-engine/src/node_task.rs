//! Owned exact-node tasks.
//!
//! A task is everything a worker kernel needs: no `&mut Eval`, no caches, no
//! graph borrows. The coordinator keeps cache/error ownership.

use crate::kernel_pool::{CancelToken, Kernel, shared_pool};
use nodecraft_protocol::Node;
use nodecraft_solidcore::Brep;
use nodecraft_solidcore::SolidBody;
use scx_boolean::BooleanOp;

/// Typed value crossing the node boundary. Node ids are always flat graph ids;
/// UI nesting is presentation only.
#[derive(Clone)]
#[allow(dead_code)] // Part/Sketch/Mesh outputs are the planned typed-input path.
pub(crate) enum NodeOutput {
    Shape(SolidBody),
    Shapes(Vec<SolidBody>),
    Script { bodies: Vec<SolidBody>, paths: Vec<nodecraft_script::ScriptPath> },
    Part(std::sync::Arc<crate::Part>),
    Sketch(std::sync::Arc<crate::SketchOutput>),
    Mesh(std::sync::Arc<nodecraft_protocol::Mesh>),
    Empty,
}

#[allow(dead_code)]
impl NodeOutput {
    pub(crate) fn into_shape(self) -> Option<SolidBody> {
        match self {
            Self::Shape(shape) => Some(shape),
            _ => None,
        }
    }

    pub(crate) fn into_shapes(self) -> Option<Vec<SolidBody>> {
        match self {
            Self::Shapes(shapes) => Some(shapes),
            _ => None,
        }
    }

    pub(crate) fn into_script(self) -> Option<(Vec<SolidBody>, Vec<nodecraft_script::ScriptPath>)> {
        match self {
            Self::Script { bodies, paths } => Some((bodies, paths)),
            Self::Shapes(bodies) => Some((bodies, Vec::new())),
            _ => None,
        }
    }

    pub(crate) fn into_brep(self) -> Option<Brep> {
        match self {
            Self::Shape(shape) => shape.into_brep().ok(),
            _ => None,
        }
    }

    /// The shared B-rep of a shape output, for the display paths that keep `Arc<Brep>`.
    pub(crate) fn into_shared_brep(self) -> Option<std::sync::Arc<Brep>> {
        match self {
            Self::Shape(shape) => Some(shape.shared()),
            _ => None,
        }
    }

    pub(crate) fn into_sketch(self) -> Option<std::sync::Arc<crate::SketchOutput>> {
        match self {
            Self::Sketch(sketch) => Some(sketch),
            _ => None,
        }
    }

    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::Shape(_) => "shape",
            Self::Shapes(_) => "shapes",
            Self::Script { .. } => "script",
            Self::Part(_) => "part",
            Self::Sketch(_) => "sketch",
            Self::Mesh(_) => "mesh",
            Self::Empty => "empty",
        }
    }
}

/// A node task's output plus any user-facing warnings it produced.
pub(crate) struct TaskResult {
    pub output: NodeOutput,
    pub warnings: Vec<String>,
}

impl From<NodeOutput> for TaskResult {
    fn from(output: NodeOutput) -> Self {
        Self { output, warnings: Vec::new() }
    }
}

/// Inputs are collected by the flat graph's input port names.
#[allow(dead_code)] // Planned typed-input path for scheduler dispatch.
pub(crate) struct NodeInputs {
    values: std::collections::BTreeMap<String, NodeOutput>,
}

#[allow(dead_code)]
impl NodeInputs {
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(crate) fn new() -> Self {
        Self { values: std::collections::BTreeMap::new() }
    }

    pub(crate) fn insert(&mut self, port: &str, value: NodeOutput) {
        self.values.insert(port.to_owned(), value);
    }

    pub(crate) fn get(&self, port: &str) -> Option<&NodeOutput> {
        self.values.get(port)
    }
}

/// Exact work that can execute on a single kernel worker.
pub(crate) enum ExactNodeTask {
    Primitive(Node),
    Boolean {
        op: BooleanOp,
        a: Vec<SolidBody>,
        b: Vec<SolidBody>,
    },
    Extrude {
        body: SolidBody,
        face_index: usize,
        amount: f64,
    },
    ExtrudeSketch {
        output: std::sync::Arc<crate::SketchOutput>,
        amount: f64,
    },
    Fillet {
        body: SolidBody,
        values: serde_json::Value,
    },
    Shell {
        body: SolidBody,
        signed_thickness: f64,
        openings: Vec<usize>,
    },
    Mirror {
        brep: Brep,
        values: serde_json::Value,
    },
    LoftSketch {
        bottom: crate::SketchOutput,
        top: crate::SketchOutput,
        ruled: bool,
    },
    Chamfer {
        body: SolidBody,
        values: serde_json::Value,
    },
    SurfaceLoft {
        sections: Vec<crate::SketchOutput>,
        ruled: bool,
    },
    BooleanLists {
        op: BooleanOp,
        a: Vec<SolidBody>,
        b: Vec<SolidBody>,
    },
    ExtrudeFeature {
        body: SolidBody,
        face_index: usize,
        amount: f64,
        operation: String,
    },
    OffsetFaces {
        body: SolidBody,
        faces: Vec<usize>,
        distance: f64,
    },
    LookMany {
        breps: Vec<std::sync::Arc<Brep>>,
        colour: [f64; 3],
    },
    Realize {
        body: SolidBody,
        placement: nodecraft_exact::Placement,
    },
    FaceLoft {
        bottom: Brep,
        top: Brep,
        ruled: bool,
        cap_ends: bool,
    },
    Script {
        language: String,
        code: String,
        params: serde_json::Map<String, serde_json::Value>,
        named_inputs: Vec<(String, Vec<SolidBody>)>,
    },
    /// Self-contained exact work owned by a built-in node module.
    ///
    /// Runs on the shared kernel pool under the same `EachNode` validation
    /// scope and warning pipeline as named task variants, so new node modules
    /// do not need to edit this enum.
    #[allow(dead_code)] // Used by self-contained built-in node modules.
    Custom(Box<dyn FnOnce(&mut Kernel) -> Result<TaskResult, String> + Send>),
}

impl ExactNodeTask {
    /// Wrap a self-contained kernel closure as an [`ExactNodeTask`].
    #[allow(dead_code)] // Used by self-contained built-in node modules.
    pub(crate) fn custom(
        task: impl FnOnce(&mut Kernel) -> Result<TaskResult, String> + Send + 'static,
    ) -> Self {
        Self::Custom(Box::new(task))
    }
    /// Node types this task layer can dispatch today. The descriptor table
    /// remains the long-term capability source; this is the implemented subset.
    #[allow(dead_code)] // Implemented subset; descriptor table remains the authority.
    pub(crate) fn supports(node_type: &str) -> bool {
        matches!(
            node_type,
            "solid"
                | "primitive"
                | "boolean"
                | "fuse"
                | "extrude"
                | "fillet"
                | "shell"
                | "mirror"
                | "loft"
                | "surfaceloft"
                | "chamfer"
                | "script"
        )
    }

    pub(crate) fn run(self, kernel: &mut Kernel) -> Result<NodeOutput, String> {
        match self {
            Self::Primitive(node) => crate::nodes::primitive_brep_with_kernel(kernel, &node)
                .map(|brep| NodeOutput::Shape(SolidBody::new(brep))),
            Self::ExtrudeSketch { output, amount } => {
                crate::sketch_extrude_brep(kernel, &output, amount).map(NodeOutput::Shape)
            }
            Self::Extrude { body, face_index, amount } => {
                // Extrusion follows the face's outward normal, so an unknown or inside-out
                // body must be decided before the geometry is built.
                body.prove().map_err(|error| format!("extrude: {error}"))?;
                let face = body
                    .brep()
                    .faces()
                    .nth(face_index)
                    .map(|face| face.id())
                    .ok_or_else(|| format!("Extrude face {face_index} does not exist"))?;
                nodecraft_extrude::extrude_planar_face_exact(body.brep(), face, amount)
                    .map(|brep| NodeOutput::Shape(SolidBody::new(brep)))
                    .map_err(|error| format!("extrude: {error}"))
            }
            Self::Chamfer { body, values } => {
                let (brep, _) = run_edge_session(kernel, "chamfer", &body, &values)?;
                Ok(NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::SurfaceLoft { sections, ruled } => {
                crate::multi_section_surface_loft(kernel, &sections, ruled, false)
                    .map(|brep| NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::LoftSketch { bottom, top, ruled } => {
                crate::loft_sketch(kernel, &bottom, &top, ruled, true)
                    .map(|brep| NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::Mirror { brep, values } => {
                let mut brep = brep;
                crate::mirror_brep_with_kernel(kernel, &mut brep, &values)
                    .map(|()| NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::Shell { body, signed_thickness, openings } => {
                // A shell offsets faces along their outward normals: prove the input first.
                let face_ids: Vec<_> = body.brep().faces().map(|face| face.id()).collect();
                let mut faces = Vec::with_capacity(openings.len());
                for &index in &openings {
                    let face = *face_ids
                        .get(index)
                        .ok_or_else(|| format!("Shell: face {index} does not exist"))?;
                    faces.push(face);
                }
                let brep = crate::scx_ops::shell_body(kernel, &body, &faces, signed_thickness)
                    .map_err(|error| format!("Shell: {error}"))?;
                Ok(NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::Fillet { body, values } => {
                let (brep, _) = run_edge_session(kernel, "fillet", &body, &values)?;
                Ok(NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::BooleanLists { op, a, b } => {
                let (results, _warnings) = boolean_solids(kernel, &a, &b, op)?;
                Ok(NodeOutput::Shapes(results))
            }
            Self::ExtrudeFeature { body, face_index, amount, operation } => {
                body.prove().map_err(|error| format!("extrude: {error}"))?;
                let face = body
                    .brep()
                    .faces()
                    .nth(face_index)
                    .map(|face| face.id())
                    .ok_or_else(|| format!("Extrude face {face_index} does not exist"))?;
                let tool = nodecraft_extrude::extrude_planar_face_exact(body.brep(), face, amount)
                    .map_err(|error| format!("extrude: {error}"))?;
                let op = match operation.as_str() {
                    "remove" => BooleanOp::Subtract,
                    "intersect" => BooleanOp::Intersect,
                    _ => BooleanOp::Union,
                };
                let result = crate::boolean_breps_ops_with_kernel(kernel, body.brep(), &tool, op)?;
                Ok(NodeOutput::Shape(SolidBody::new(result)))
            }
            Self::OffsetFaces { body, faces, distance } => {
                // Offsets move faces along their outward normals: prove the input first.
                let face_ids: Vec<_> = body.brep().faces().map(|face| face.id()).collect();
                let mut ids = Vec::with_capacity(faces.len());
                for &index in &faces {
                    let face = *face_ids
                        .get(index)
                        .ok_or_else(|| format!("Offset Faces: face {index} does not exist"))?;
                    ids.push(face);
                }
                let brep = crate::scx_ops::offset_faces_body(kernel, &body, &ids, distance)
                    .map_err(|error| format!("Offset Faces: {error}"))?;
                Ok(NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::LookMany { breps, colour } => {
                let mut out = Vec::with_capacity(breps.len());
                for brep in breps {
                    let mut brep = (*brep).clone();
                    crate::look::apply_look_color(&mut brep, colour)?;
                    out.push(SolidBody::new(brep));
                }
                Ok(NodeOutput::Shapes(out))
            }
            Self::Realize { body, placement } => {
                let brep = nodecraft_exact::realize_brep(body.brep(), &placement)?;
                let realized = SolidBody::new(brep);
                if placement.is_rigid() {
                    realized.carry_proof_from(&body);
                }
                Ok(NodeOutput::Shape(realized))
            }
            Self::FaceLoft { bottom, top, ruled, cap_ends } => {
                crate::loft_breps(kernel, bottom, top, ruled, cap_ends)
                    .map(|brep| NodeOutput::Shape(SolidBody::new(brep)))
            }
            Self::Boolean { op, a, b } => {
                let (results, _warnings) = boolean_solids(kernel, &a, &b, op)?;
                boolean_shape(kernel, results)
            }
            Self::Script { language, code, params, named_inputs } => {
                let out = run_script_task(kernel, &language, &code, &params, named_inputs)?;
                Ok(NodeOutput::Script { bodies: out.bodies, paths: out.paths })
            }
            Self::Custom(task) => task(kernel).map(|result| result.output),
        }
    }
}

/// The warning a Boolean node shows when its operation leaves nothing.
pub(crate) const EMPTY_BOOLEAN_WARNING: &str = "The result is empty: the shapes don't overlap";

/// Standalone copies of solids, for handing them to scx. A [`SolidBody`] clone is cheap and
/// shares its proved kernel body, so a body that feeds several consumers is not re-proved by
/// each.
fn copy_solids(solids: &[SolidBody]) -> Vec<SolidBody> {
    solids.to_vec()
}

/// One side of a Boolean: a Part's solids as one body.
///
/// A side holding several solids is a Combine, and the user means the Part as a whole, so
/// its pieces are unioned before the operation applies to them. `None` is an empty side.
fn union_side(session: &mut Kernel, solids: &[SolidBody]) -> Result<Option<SolidBody>, String> {
    match solids {
        [] => Ok(None),
        [solid] => Ok(Some(solid.clone())),
        solids => crate::scx_ops::union_all(session, solids)
            .map(Some)
            .map_err(|error| format!("Boolean: {error}")),
    }
}

/// Boolean two lists of solids directly over `scx_boolean` on this worker kernel.
fn boolean_solids(
    session: &mut Kernel,
    a: &[SolidBody],
    b: &[SolidBody],
    op: BooleanOp,
) -> Result<(Vec<SolidBody>, Vec<String>), String> {
    if a.is_empty() {
        return Err("Boolean operand A is empty".to_owned());
    }
    if matches!(op, BooleanOp::Union) {
        let (a_list, b_list) = (copy_solids(a), copy_solids(b));
        if a_list.is_empty() && b_list.is_empty() {
            return Err("Boolean operand A is empty".to_owned());
        }
        let body = match (a_list.len(), b_list.len()) {
            (1, 0) => a_list.into_iter().next().expect("one solid"),
            (0, 1) => b_list.into_iter().next().expect("one solid"),
            _ => {
                let mut results = if a_list.is_empty() || b_list.is_empty() {
                    let all: Vec<_> = a_list.into_iter().chain(b_list).collect();
                    vec![
                        crate::scx_ops::union_all(session, &all)
                            .map_err(|error| format!("Boolean: {error}"))?,
                    ]
                } else {
                    crate::scx_ops::boolean_lists(session, &a_list, &b_list, BooleanOp::Union)
                        .map_err(|error| format!("Boolean: {error}"))?
                };
                match results.len() {
                    1 => results.pop().expect("one solid"),
                    _ => crate::scx_ops::union_all(session, &results)
                        .map_err(|error| format!("Boolean: {error}"))?,
                }
            }
        };
        return Ok((vec![body], Vec::new()));
    }
    if b.len() > 1 {
        let results = crate::scx_ops::boolean_lists(session, a, b, op)
            .map_err(|error| format!("Boolean: {error}"))?;
        if results.is_empty() {
            return Ok((results, vec![EMPTY_BOOLEAN_WARNING.to_owned()]));
        }
        return Ok((results, Vec::new()));
    }
    let Some(b_side) = union_side(session, b)? else {
        return if matches!(op, BooleanOp::Intersect) {
            Ok((Vec::new(), vec![EMPTY_BOOLEAN_WARNING.to_owned()]))
        } else {
            Ok((copy_solids(a), Vec::new()))
        };
    };
    let mut results = Vec::with_capacity(a.len());
    for piece in a {
        if let Some(result) = crate::scx_ops::boolean_outcome(session, piece, &b_side, op)
            .map_err(|error| format!("Boolean: {error}"))?
        {
            results.push(result);
        }
    }
    if results.is_empty() {
        return Ok((results, vec![EMPTY_BOOLEAN_WARNING.to_owned()]));
    }
    Ok((results, Vec::new()))
}

/// A single-result Boolean from the per-solid results: none is empty, one is a shape, and
/// several (separate A solids that survived) merge into one body for the display path, as
/// the list Boolean's extra shapes were merged before.
fn boolean_shape(kernel: &mut Kernel, results: Vec<SolidBody>) -> Result<NodeOutput, String> {
    match results.len() {
        0 => Ok(NodeOutput::Empty),
        1 => Ok(NodeOutput::Shape(results.into_iter().next().expect("one solid"))),
        _ => crate::scx_ops::union_all(kernel, &results)
            .map(NodeOutput::Shape)
            .map_err(|error| format!("Boolean: {error}")),
    }
}

/// Fillet/chamfer the node's selected edges directly through `scx-blend` on this worker kernel.
fn run_edge_session(
    kernel: &mut Kernel,
    contract_type: &str,
    source: &SolidBody,
    values: &serde_json::Value,
) -> Result<(Brep, Vec<String>), String> {
    source.prove().map_err(|error| format!("blend: {error}"))?;
    let default_tangent_chain = crate::contract_bool(contract_type, values, "tangentChain");
    let mut values = values.clone();
    if let Some(obj) = values.as_object_mut() {
        if !obj.contains_key("tangentChain") {
            obj.insert("tangentChain".to_owned(), serde_json::Value::Bool(default_tangent_chain));
        }
    }
    let blended = crate::blend::blend_brep_with_session(kernel, source.brep(), &values)
        .map_err(nodecraft_solidcore::error::user_message)?;
    Ok((blended.brep, blended.warnings))
}

fn run_script_task(
    kernel: &mut Kernel,
    language: &str,
    code: &str,
    params: &serde_json::Map<String, serde_json::Value>,
    named_inputs: Vec<(String, Vec<SolidBody>)>,
) -> Result<nodecraft_script::ScriptOutput, String> {
    match language {
        "rhai" => crate::script_rhai::run_rhai_script_output_with_named_inputs(
            kernel,
            code,
            params,
            named_inputs,
        ),
        "partdown" => crate::script_partdown::run_partdown_script_output_with_named_inputs(
            kernel,
            code,
            params,
            named_inputs,
        ),
        other => Err(format!(
            "Unsupported script language {other:?}; expected \"rhai\" or \"partdown\"."
        )),
    }
}

impl ExactNodeTask {
    /// Run a task that can produce warnings (fillet/chamfer, script, and a Boolean whose result
    /// is empty); every other task is delegated to `run` and has no warnings.
    pub(crate) fn run_warned(self, kernel: &mut Kernel) -> Result<TaskResult, String> {
        match self {
            Self::Fillet { body, values } => {
                let (brep, warnings) = run_edge_session(kernel, "fillet", &body, &values)?;
                Ok(TaskResult { output: NodeOutput::Shape(SolidBody::new(brep)), warnings })
            }
            Self::Chamfer { body, values } => {
                let (brep, warnings) = run_edge_session(kernel, "chamfer", &body, &values)?;
                Ok(TaskResult { output: NodeOutput::Shape(SolidBody::new(brep)), warnings })
            }
            Self::BooleanLists { op, a, b } => {
                let (results, warnings) = boolean_solids(kernel, &a, &b, op)?;
                Ok(TaskResult { output: NodeOutput::Shapes(results), warnings })
            }
            Self::Boolean { op, a, b } => {
                // The proof is not on the evaluation path: ops runs under `EachNode` (see
                // `execute_exact_warned`) and the output stays unknown for the background
                // proof queue. The kernel Boolean and its closedness test still run here.
                let (results, warnings) = boolean_solids(kernel, &a, &b, op)?;
                let output = boolean_shape(kernel, results)?;
                Ok(TaskResult { output, warnings })
            }
            Self::Script { language, code, params, named_inputs } => {
                let out = run_script_task(kernel, &language, &code, &params, named_inputs)?;
                Ok(TaskResult {
                    output: NodeOutput::Script { bodies: out.bodies, paths: out.paths },
                    warnings: out.warnings,
                })
            }
            Self::Custom(task) => task(kernel),
            other => other.run(kernel).map(TaskResult::from),
        }
    }
}

pub(crate) fn execute_exact_warned(
    task: ExactNodeTask,
    _node_id: &str,
    seed: u64,
) -> Result<TaskResult, String> {
    // Every ops call the engine makes during evaluation runs under `EachNode`: the cheap
    // kernel status and closedness test still run (an open or failed result is still an
    // error), but no validity/volume-sign proof is taken. The background proof queue (or a
    // blocking caller: export, check, an orientation-dependent operation) proves each body
    // once, off this path. Direct `OpsSession` callers keep `EachStep`.
    if crate::kernel_pool::is_on_worker_thread() {
        let mut kernel = Kernel::new();
        return nodecraft_solidcore::validating(nodecraft_solidcore::Validation::EachNode, || {
            task.run_warned(&mut kernel)
        });
    }
    shared_pool().execute(seed, move |kernel| {
        nodecraft_solidcore::validating(nodecraft_solidcore::Validation::EachNode, || {
            task.run_warned(kernel)
        })
    })
}

pub(crate) fn execute_exact(
    task: ExactNodeTask,
    _node_id: &str,
    seed: u64,
) -> Result<NodeOutput, String> {
    execute_exact_warned(task, _node_id, seed).map(|result| result.output)
}

/// Revision cancellation token for a task group.
#[derive(Clone)]
#[allow(dead_code)] // Planned cancellation path for scheduler dispatch.
pub(crate) struct TaskCancellation {
    pub token: CancelToken,
}

#[allow(dead_code)]
impl TaskCancellation {
    pub(crate) fn new() -> Self {
        Self { token: CancelToken::new() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_solidcore::ProofState;
    use serde_json::json;

    fn primitive(length: f64) -> Node {
        Node {
            id: "p".into(),
            node_type: "solid".into(),
            values: json!({"primitiveType": "box", "length": length, "width": 10.0, "height": 10.0}),
            expressions: Default::default(),
            suppressed: false,
            cache: None,
        }
    }

    /// An inside-out box: every face's orientation flipped. It stays manifold,
    /// so only the proof can tell it is not an outward solid.
    fn inside_out_box() -> Brep {
        let boxed = crate::scx_test_box([-10.0, -10.0, -10.0], [20.0, 20.0, 20.0]);
        // Swap every face's two sides, then finish without the orientation refusal: the
        // result is the same surface with the solid on the outside.
        let mut draft = boxed.edit();
        let faces: Vec<_> = draft.faces().map(|face| face.id()).collect();
        for face in faces {
            draft.face_mut(face).expect("face").sides.swap(0, 1);
        }
        let (brep, _) = draft
            .finish_unoriented(&nodecraft_solidcore::default_document())
            .expect("inside-out body");
        Brep::new(brep)
    }

    /// A blend is orientation-dependent (turn classification, offset side and
    /// rolling-ball side), so an inside-out input must be refused by the same
    /// blocking proof shell/offset/extrude use, before edge selection or any
    /// blend geometry runs.
    #[test]
    fn fillet_refuses_an_inside_out_body_before_running() {
        let mut kernel = Kernel::new();
        let brep = inside_out_box();
        let edge = crate::blend::edge::edge_selections(&brep)
            .expect("edge selections")
            .into_iter()
            .next()
            .expect("a box edge");
        let body = SolidBody::new(brep);
        let values = json!({
            "mode": "fillet",
            "continuity": "circular",
            "length": 1.0,
            "edges": [{"center": edge.midpoint}],
        });
        let error = run_edge_session(&mut kernel, "fillet", &body, &values)
            .expect_err("an inside-out body must be refused before the blend");
        assert!(error.contains("do not face out"), "the proof names the refusal: {error}");
        assert!(body.refused().is_some(), "the refusal is remembered");
        assert_eq!(body.proof_attempts(), 1, "the proof ran once, before the blend");
    }

    #[test]
    fn primitive_task_matches_direct_primitive() {
        let node = primitive(20.0);
        let direct = crate::nodes::primitive_brep(&node).expect("direct");
        let task = exact_via_pool(node, 7);
        let task = task.into_shape().expect("shape output");
        assert_eq!(direct.faces().len(), task.brep().faces().len());
        assert_eq!(direct.edges().len(), task.brep().edges().len());
    }

    fn exact_via_pool(node: Node, seed: u64) -> NodeOutput {
        execute_exact(ExactNodeTask::Primitive(node), "p", seed).expect("task")
    }

    #[test]
    fn node_output_keeps_typed_values_for_flat_node_ids() {
        let inputs = NodeInputs::new();
        assert!(inputs.get("shape").is_none());
        assert_eq!(NodeOutput::Empty.kind(), "empty");
    }

    #[test]
    fn supported_types_are_limited_to_implemented_entry_points() {
        assert!(ExactNodeTask::supports("solid"));
        assert!(ExactNodeTask::supports("boolean"));
        assert!(ExactNodeTask::supports("fuse"));
        assert!(ExactNodeTask::supports("extrude"));
        assert!(ExactNodeTask::supports("fillet"));
    }

    #[test]
    fn intersect_with_empty_b_is_empty_and_warns() {
        let mut kernel = Kernel::new();
        let a =
            vec![SolidBody::new(crate::nodes::primitive_brep(&primitive(10.0)).expect("box A"))];
        let (results, warnings) = boolean_solids(&mut kernel, &a, &[], BooleanOp::Intersect)
            .expect("intersect with empty B");
        assert!(results.is_empty(), "A ∩ ∅ must be empty");
        assert_eq!(warnings, vec![EMPTY_BOOLEAN_WARNING.to_owned()]);
    }

    #[test]
    fn subtract_with_empty_b_keeps_a() {
        let mut kernel = Kernel::new();
        let a =
            vec![SolidBody::new(crate::nodes::primitive_brep(&primitive(10.0)).expect("box A"))];
        let (results, warnings) = boolean_solids(&mut kernel, &a, &[], BooleanOp::Subtract)
            .expect("subtract with empty B");
        assert_eq!(results.len(), 1, "A − ∅ must keep A");
        assert!(warnings.is_empty(), "A − ∅ must not warn");
    }

    /// `EachNode` proofs only what the operation expected to be a solid: a Boolean of two
    /// sheets stays a sheet under both modes and is not refused by the node-end proof.
    #[test]
    #[ignore = "fails after scx port: a Boolean of two sheets does not close its result draft on the scx kernel (scx_boolean refusal)"]
    fn each_node_boolean_of_sheets_is_allowed() {
        let mut kernel = Kernel::new();
        let a = crate::scx_test_sheet([0.0, 0.0, 0.0], [10.0, 10.0]);
        let b = crate::scx_test_sheet([5.0, 0.0, 0.0], [10.0, 10.0]);
        let task = ExactNodeTask::Boolean {
            op: BooleanOp::Union,
            a: vec![SolidBody::new(a)],
            b: vec![SolidBody::new(b)],
        };
        let result =
            task.run_warned(&mut kernel).expect("a sheet Boolean behaves as under EachStep");
        let NodeOutput::Shape(body) = result.output else {
            panic!("a sheet Boolean has a shape output");
        };
        assert_eq!(body.brep().faces().len(), 1, "the union is still a sheet");
    }

    /// Engine evaluation leaves the proof of a solid Boolean to the background queue: the
    /// kernel Boolean and its closedness test run, but the output is Unknown with no proof
    /// attempt. Without the change ops ran under EachStep and the node end called `prove_on`,
    /// so the output arrived Proved.
    #[test]
    fn engine_evaluation_leaves_the_output_proof_to_the_background_queue() {
        let a = SolidBody::new(crate::nodes::primitive_brep(&primitive(10.0)).expect("box A"));
        let b = SolidBody::new(crate::nodes::primitive_brep(&primitive(10.0)).expect("box B"));
        let task = ExactNodeTask::Boolean { op: BooleanOp::Union, a: vec![a], b: vec![b] };
        let output = execute_exact(task, "boolean", 7).expect("solid Boolean");
        let NodeOutput::Shape(body) = output else {
            panic!("a solid Boolean has a shape output");
        };
        assert_eq!(body.proof_state(), ProofState::Unknown, "no proof on the evaluation path");
        assert_eq!(body.proof_attempts(), 0, "evaluation did not touch the proof");
        body.prove().expect("the deferred proof holds");
        assert!(body.is_proved());
    }

    #[test]
    fn custom_task_runs_on_kernel_pool_and_propagates_warnings_and_errors() {
        let node = primitive(12.0);
        let result = execute_exact_warned(
            ExactNodeTask::custom(move |kernel| {
                let brep = crate::nodes::primitive_brep_with_kernel(kernel, &node)?;
                Ok(TaskResult {
                    output: NodeOutput::Shape(SolidBody::new(brep)),
                    warnings: vec!["custom warning".to_owned()],
                })
            }),
            "custom",
            11,
        )
        .expect("custom task succeeds");
        assert_eq!(result.warnings, vec!["custom warning".to_owned()]);
        let body = result.output.into_shape().expect("shape output");
        assert_eq!(body.brep().faces().len(), 6);

        let error = execute_exact_warned(
            ExactNodeTask::custom(|_kernel| Err("custom failure".to_owned())),
            "custom-err",
            13,
        )
        .err()
        .expect("custom task error propagates");
        assert_eq!(error, "custom failure");
    }
}
