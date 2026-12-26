//! Thin Rust CLI over the NodeCraft session + engine stack.
//!
//! Loads documents through `nodecraft-session` (canonicalizing, migrating,
//! applying `--set` commands, and flattening `Graph` subgraphs / linked parts
//! identically to the GUI app), then evaluates either in-process (`--check`) or
//! through `nodecraft-worker`.

mod mcp;

use nodecraft_session::flat::FlatGraphCache;
use nodecraft_session::{Command as SessionCommand, GraphDocument, Session, store};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

struct Args {
    graph: PathBuf,
    targets: Vec<String>,
    all_targets: bool,
    check: bool,
    verify: Option<PathBuf>,
    mesh: bool,
    save: bool,
    export: Option<PathBuf>,
    format: Option<String>,
    json: bool,
    log: Option<PathBuf>,
    patches: Vec<String>,
    time: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let graph = args.next().ok_or("usage: nodecraft GRAPH.nodecraft [--check] [--verify RULES.json] [--target ID] [--all-targets] [--mesh] [--time] [--set NODE:FIELD=VALUE] [--save] [--log PATH] [--export PATH] [--json]")?;
    let mut out = Args {
        graph: PathBuf::from(graph),
        targets: Vec::new(),
        all_targets: false,
        check: false,
        verify: None,
        mesh: false,
        save: false,
        export: None,
        format: None,
        json: false,
        log: None,
        patches: Vec::new(),
        time: false,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--target" => out.targets.push(args.next().ok_or("--target needs a node id")?),
            "--all-targets" | "--all" => out.all_targets = true,
            "--check" => out.check = true,
            "--verify" => {
                out.verify =
                    Some(PathBuf::from(args.next().ok_or("--verify needs a rules JSON path")?))
            }
            "--mesh" => out.mesh = true,
            "--save" => out.save = true,
            "--json" => out.json = true,
            "--time" => out.time = true,
            "--log" => out.log = Some(PathBuf::from(args.next().ok_or("--log needs a path")?)),
            "--set" => out.patches.push(args.next().ok_or("--set needs NODE:FIELD=VALUE")?),
            "--export" => {
                out.export = Some(PathBuf::from(args.next().ok_or("--export needs a path")?))
            }
            "--format" => out.format = Some(args.next().ok_or("--format needs exact|faceted")?),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(out)
}

fn worker_binary() -> Result<PathBuf, String> {
    if let Ok(value) = std::env::var("NODECRAFT_WORKER_BIN") {
        return Ok(PathBuf::from(value));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            for name in ["nodecraft-worker", "nodecraft-worker.exe"] {
                let candidate = parent.join(name);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for relative in ["target/release/nodecraft-worker", "target/debug/nodecraft-worker"] {
        let candidate = root.join(relative);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err("nodecraft-worker not found; build with ./rust/scripts/build.sh or set NODECRAFT_WORKER_BIN".into())
}

fn terminal_targets(nodes: &[Value], connections: &[Value]) -> Vec<String> {
    let sources: std::collections::BTreeSet<&str> =
        connections.iter().filter_map(|link| link.get("from").and_then(Value::as_str)).collect();
    nodes
        .iter()
        .filter_map(|node| node.get("id").and_then(Value::as_str))
        .filter(|id| !sources.contains(*id))
        .map(str::to_string)
        .collect()
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("mcp") {
        if let Err(error) = mcp::run_stdio() {
            eprintln!("error: {error}");
            std::process::exit(2);
        }
        return;
    }
    if let Err(error) = nodecraft_engine::thread_pools::init_rayon_pool() {
        eprintln!("{error}");
    }
    let kernel_fixes = std::env::var("NODECRAFT_KERNEL_FIXES").map_or(true, |value| value != "0");
    nodecraft_engine::configure_solidcore_fixes(kernel_fixes);
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(2);
    }
}

fn parse_set_commands(patches: &[String]) -> Result<Vec<SessionCommand>, String> {
    let mut commands = Vec::with_capacity(patches.len());
    for patch in patches {
        let (path, raw) = patch
            .split_once('=')
            .ok_or_else(|| format!("--set expects NODE:FIELD=VALUE, got {patch}"))?;
        let (node_id, field) = path
            .split_once(':')
            .ok_or_else(|| format!("--set expects NODE:FIELD=VALUE, got {patch}"))?;
        let value = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!(raw));
        commands.push(SessionCommand::SetValue {
            node: node_id.to_owned(),
            field: field.to_owned(),
            value,
        });
    }
    Ok(commands)
}

fn prepare_flat_document(
    document: GraphDocument,
    graph_path: Option<&Path>,
    patches: &[String],
) -> Result<(GraphDocument, GraphDocument), String> {
    let mut session = Session::new(document);
    if let Some(path) = graph_path {
        let import_cmds = store::import_path_commands(session.document(), path);
        if !import_cmds.is_empty() {
            session
                .apply_derived_commands(&import_cmds)
                .map_err(|error| format!("import path resolution failed: {error}"))?;
        }
    }
    let set_cmds = parse_set_commands(patches)?;
    if !set_cmds.is_empty() {
        session.apply_commands(&set_cmds).map_err(|error| format!("--set failed: {error}"))?;
    }
    let edited = session.document().clone();
    let mut cache = FlatGraphCache::new();
    let flat = cache
        .resolve(&edited, &BTreeMap::new())
        .map_err(|error| format!("graph flatten failed: {error}"))?
        .document()
        .clone();
    Ok((edited, flat))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    if args.time && cfg!(debug_assertions) {
        eprintln!("warning: --time in a debug build; timings are not release-representative");
    }
    let (loaded, mut raw_json) = store::load_with_envelope(&args.graph)?;
    let viewed: Vec<String> = raw_json
        .get("viewedNodes")
        .and_then(Value::as_object)
        .map(|values| values.values().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();

    let (edited, flat) = prepare_flat_document(loaded, Some(&args.graph), &args.patches)?;
    if args.save {
        store::save_atomic_value(&args.graph, &mut raw_json, &edited)?;
    }
    let mut nodes: Vec<Value> = flat
        .nodes
        .iter()
        .map(|node| {
            serde_json::to_value(node)
                .map_err(|error| format!("serialize node {}: {error}", node.id))
        })
        .collect::<Result<_, _>>()?;
    let mut connections: Vec<Value> = flat
        .connections
        .iter()
        .map(|link| {
            serde_json::to_value(link).map_err(|error| {
                format!("serialize connection {}->{}: {error}", link.from, link.to)
            })
        })
        .collect::<Result<_, _>>()?;
    let mut targets = if args.all_targets {
        nodes
            .iter()
            .filter_map(|node| node.get("id").and_then(Value::as_str).map(str::to_string))
            .collect()
    } else if args.targets.is_empty() {
        terminal_targets(&nodes, &connections)
    } else {
        args.targets.clone()
    };
    for viewed in viewed {
        if nodes.iter().any(|n| n.get("id").and_then(Value::as_str) == Some(viewed.as_str()))
            && !targets.contains(&viewed)
        {
            targets.push(viewed);
        }
    }
    if targets.is_empty() {
        return Err("no target node".into());
    }
    let original_targets = targets.clone();
    if let Some(path) = &args.export {
        let absolute = path
            .canonicalize()
            .unwrap_or_else(|_| std::env::current_dir().unwrap_or_default().join(path));
        let parent = absolute.parent().ok_or("export path has no parent")?;
        let stem = absolute.file_stem().and_then(|value| value.to_str()).unwrap_or("model");
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("{}: {error}", parent.display()))?;
        let mut exporter_values =
            json!({"directory":parent.to_string_lossy(),"fileName":stem,"overwrite":true});
        if let Some(format) = &args.format {
            exporter_values["format"] = json!(format);
        }
        nodes.push(
            json!({"id":"__cli_export","type":"exporter","values":exporter_values,"x":0,"y":0}),
        );
        let selected = targets[0].clone();
        let source = if nodes
            .iter()
            .find(|node| node.get("id").and_then(Value::as_str) == Some(selected.as_str()))
            .and_then(|node| node.get("type"))
            .and_then(Value::as_str)
            == Some("exporter")
        {
            connections
                .iter()
                .find(|link| link.get("to").and_then(Value::as_str) == Some(selected.as_str()))
                .and_then(|link| link.get("from"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or("selected exporter has no input")?
        } else {
            selected
        };
        connections.push(json!({"from":source,"out":"shape","to":"__cli_export","in":"shape"}));
        if args.check {
            if !targets.iter().any(|t| t == "__cli_export") {
                targets.push("__cli_export".into());
            }
        } else {
            targets = vec!["__cli_export".into()];
        }
    }
    let request = json!({
        "requestId": 1,
        "targets": targets,
        "meshTargets": targets,
        "nodes": nodes,
        "connections": connections,
        "binaryMesh": true,
        "runExporters": args.export.is_some(),
    });
    if args.check || args.verify.is_some() {
        return run_exact_check(&args, request, &original_targets);
    }
    let worker = worker_binary()?;
    let stderr =
        if std::env::var("NODECRAFT_CLI_DEBUG").is_ok() { Stdio::inherit() } else { Stdio::null() };
    let mut child = Command::new(&worker)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(stderr)
        .spawn()
        .map_err(|error| format!("{}: {error}", worker.display()))?;
    {
        let mut stdin = child.stdin.take().ok_or("worker stdin")?;
        stdin.write_all(format!("{request}\n").as_bytes()).map_err(|error| error.to_string())?;
    }
    let mut reader = BufReader::new(child.stdout.take().ok_or("worker stdout")?);
    let response: Value = loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line).map_err(|error| error.to_string())?;
        if bytes == 0 {
            let _ = child.wait();
            return Err("worker exited without sending a response".into());
        }
        if line.trim().is_empty() {
            continue;
        }
        let frame: Value =
            serde_json::from_str(&line).map_err(|error| format!("bad worker response: {error}"))?;
        if frame.get("type").and_then(Value::as_str) == Some("evaluation-progress") {
            continue;
        }
        break frame;
    };
    let _ = child.wait();
    if let Some(path) = &args.log {
        let errors =
            response.get("nodeErrors").and_then(Value::as_object).cloned().unwrap_or_default();
        let entry = json!({
            "graph": args.graph.to_string_lossy(),
            "targets": targets,
            "ok": errors.is_empty(),
            "evaluationMs": response.get("evaluationMs").and_then(Value::as_f64),
            "nodeErrors": errors,
            "emptyTargets": response.get("emptyTargets").cloned().unwrap_or_else(|| json!([])),
            "meshes": response.get("meshes").and_then(Value::as_object).map(|meshes| meshes.iter().map(|(id, payload)| (id.clone(), json!({
                "triangles": payload.get("mesh").and_then(|mesh| mesh.get("faces")).and_then(Value::as_array).map_or(0, Vec::len),
                "vertices": payload.get("mesh").and_then(|mesh| mesh.get("vertices")).and_then(Value::as_array).map_or(0, Vec::len),
            }))).collect::<serde_json::Map<_, _>>()),
        });
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        writeln!(file, "{}", serde_json::to_string(&entry).unwrap())
            .map_err(|error| error.to_string())?;
    }
    if args.time {
        let ms = response.get("evaluationMs").and_then(Value::as_f64).unwrap_or(f64::NAN);
        println!("TIME {ms:.3} ms");
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&response).unwrap());
    } else {
        let errors =
            response.get("nodeErrors").and_then(Value::as_object).cloned().unwrap_or_default();
        let empty =
            response.get("emptyTargets").and_then(Value::as_array).cloned().unwrap_or_default();
        for (id, message) in &errors {
            println!("ERROR {id}: {}", message.as_str().unwrap_or(""));
        }
        if !empty.is_empty() {
            println!(
                "EMPTY {}",
                empty.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ")
            );
        }
        if let Some(meshes) = response.get("meshes").and_then(Value::as_object) {
            for (id, payload) in meshes {
                if let Some(mesh) = payload.get("mesh") {
                    let triangles = mesh.get("faces").and_then(Value::as_array).map_or(0, Vec::len);
                    let vertices =
                        mesh.get("vertices").and_then(Value::as_array).map_or(0, Vec::len);
                    if triangles > 0 || vertices > 0 {
                        println!("{id}: triangles={triangles} vertices={vertices}");
                    }
                }
            }
        }
        if errors.is_empty() && empty.is_empty() {
            println!("OK");
        }
    }
    if let Some(path) = args.export {
        let produced = path.canonicalize().unwrap_or(path);
        if !produced.exists() {
            return Err(format!("worker did not produce {}", produced.display()));
        }
        println!("exported: {}", produced.display());
    }
    let has_node_errors = !response
        .get("nodeErrors")
        .and_then(Value::as_object)
        .map_or(true, |errors| errors.is_empty());
    let has_empty_targets =
        response.get("emptyTargets").and_then(Value::as_array).is_some_and(|empty| {
            empty.iter().filter_map(Value::as_str).any(|id| {
                // Data-only nodes (parameters, math, range, etc.) intentionally emit no mesh.
                let ntype = nodes
                    .iter()
                    .find(|n| n.get("id").and_then(Value::as_str) == Some(id))
                    .and_then(|n| n.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                !matches!(
                    ntype,
                    "parameters"
                        | "math"
                        | "range"
                        | "valuelist"
                        | "listdispatch"
                        | "xy"
                        | "xyz"
                        | "quaternion"
                        | "frame"
                        | "datum"
                )
            })
        });
    if has_node_errors || has_empty_targets {
        std::process::exit(1);
    }
    Ok(())
}

fn run_exact_check(args: &Args, raw_request: Value, targets: &[String]) -> Result<(), String> {
    let mut request: nodecraft_protocol::Request =
        serde_json::from_value(raw_request).map_err(|error| format!("invalid request: {error}"))?;
    if args.export.is_some() {
        request.run_exporters = true;
    }
    let output =
        nodecraft_engine::evaluate_exact(request, nodecraft_engine::EngineCache::new(), None);
    let mut target_reports = serde_json::Map::new();
    let mut display_errors: BTreeMap<String, String> = BTreeMap::new();
    for id in targets {
        let mut entry = serde_json::Map::new();
        if let Some(part) = output.exact_parts.get(id) {
            let realized = part.realized_breps()?;
            let mut faces = 0usize;
            let mut edges = 0usize;
            let mut min = [f64::INFINITY; 3];
            let mut max = [f64::NEG_INFINITY; 3];
            let mut has_bounds = false;
            for (body_idx, brep) in realized.iter().enumerate() {
                faces += brep.faces().count();
                edges += brep.edges().len();
                if let Some((lo, hi)) = brep.bounds() {
                    has_bounds = true;
                    for axis in 0..3 {
                        min[axis] = min[axis].min(lo[axis]);
                        max[axis] = max[axis].max(hi[axis]);
                    }
                }
                if let Err(err) = nodecraft_layers::plan_kernel(brep, 0.05, None) {
                    display_errors
                        .entry(id.clone())
                        .or_insert_with(|| format!("body[{body_idx}]: {err}"));
                }
            }
            let datums: Vec<Value> = part
                .datums
                .iter()
                .map(|datum| match datum {
                    nodecraft_exact::Datum::Axis(a) => json!({
                        "kind": "axis",
                        "origin": a.origin,
                        "dir": a.dir,
                    }),
                    nodecraft_exact::Datum::Plane(p) => json!({
                        "kind": "plane",
                        "origin": p.origin,
                        "normal": p.normal,
                    }),
                })
                .collect();
            entry.insert("bodies".into(), json!(realized.len()));
            entry.insert("faces".into(), json!(faces));
            entry.insert("edges".into(), json!(edges));
            if has_bounds {
                entry.insert("bounds".into(), json!({"min": min, "max": max}));
            }
            if !datums.is_empty() {
                entry.insert("datums".into(), json!(datums));
            }
        } else {
            entry.insert("missing".into(), json!(true));
        }
        target_reports.insert(id.clone(), Value::Object(entry));
    }

    let mut verify_report: Option<nodecraft_verify::VerificationReport> = None;
    if let Some(rules_path) = &args.verify {
        let raw = std::fs::read_to_string(rules_path)
            .map_err(|error| format!("{}: {error}", rules_path.display()))?;
        let rules: Vec<nodecraft_verify::Rule> = serde_json::from_str(&raw)
            .map_err(|error| format!("{}: invalid rules JSON: {error}", rules_path.display()))?;
        let mut verified_bodies = Vec::new();
        for id in targets {
            let Some(part) = output.exact_parts.get(id) else {
                continue;
            };
            let realized = part.realized_breps()?;
            let multi = realized.len() > 1;
            for (idx, brep) in realized.into_iter().enumerate() {
                let body_id = if multi { format!("{id}#{idx}") } else { id.clone() };
                let brep = std::sync::Arc::new(brep);
                let display = nodecraft_layers::tessellate_kernel(&brep, 0.25)?;
                let exact_body = part.bodies.get(idx);
                let provenance = exact_body
                    .map(|b| b.provenance.clone())
                    .filter(|p| !p.is_empty())
                    .unwrap_or_else(|| vec![id.clone()]);
                let face_origins = exact_body.map(|b| b.face_origins.clone()).unwrap_or_default();
                verified_bodies.push(nodecraft_verify::VerifiedBody {
                    id: body_id,
                    brep,
                    mesh: display.mesh,
                    provenance,
                    face_origins,
                });
            }
        }
        verify_report = Some(nodecraft_verify::verify_all(&verified_bodies, &rules)?);
    }

    if args.time {
        println!("TIME {:.3} ms", output.response.evaluation_ms);
    }
    let verify_failed = verify_report.as_ref().is_some_and(|r| !r.passed);
    let ok = output.response.node_errors.is_empty() && display_errors.is_empty() && !verify_failed;
    if args.json {
        let mut summary = json!({
            "graph": args.graph.to_string_lossy(),
            "ok": ok,
            "evaluationMs": output.response.evaluation_ms,
            "nodeErrors": output.response.node_errors,
            "displayErrors": display_errors,
            "nodeWarnings": output.response.node_warnings,
            "targets": target_reports,
        });
        if let Some(report) = &verify_report {
            summary["verification"] = serde_json::to_value(report).unwrap_or(Value::Null);
        }
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    } else {
        for (id, msg) in &output.response.node_errors {
            println!("ERROR {id}: {msg}");
        }
        for (id, msg) in &display_errors {
            println!("DISPLAY ERROR {id}: {msg}");
        }
        for (id, warns) in &output.response.node_warnings {
            for warn in warns {
                println!("WARN {id}: {warn}");
            }
        }
        for (id, report) in &target_reports {
            let bodies = report.get("bodies").and_then(Value::as_u64).unwrap_or(0);
            let faces = report.get("faces").and_then(Value::as_u64).unwrap_or(0);
            let edges = report.get("edges").and_then(Value::as_u64).unwrap_or(0);
            let bounds = report.get("bounds").map_or_else(String::new, |b| {
                let lo = &b["min"];
                let hi = &b["max"];
                format!(
                    " bounds=[{:.2},{:.2},{:.2}]..[{:.2},{:.2},{:.2}]",
                    lo[0].as_f64().unwrap_or(0.0),
                    lo[1].as_f64().unwrap_or(0.0),
                    lo[2].as_f64().unwrap_or(0.0),
                    hi[0].as_f64().unwrap_or(0.0),
                    hi[1].as_f64().unwrap_or(0.0),
                    hi[2].as_f64().unwrap_or(0.0),
                )
            });
            let datums = report
                .get("datums")
                .and_then(Value::as_array)
                .map(|list| format!(" datums={}", list.len()))
                .unwrap_or_default();
            println!("{id}: bodies={bodies} faces={faces} edges={edges}{bounds}{datums}");
        }
        if let Some(report) = &verify_report {
            for r in &report.results {
                match &r.outcome {
                    nodecraft_verify::RuleOutcome::Certified { measured, margin, unit } => {
                        println!(
                            "CERTIFIED {}: {:.4} {} (margin {:+.4})",
                            r.rule, measured, unit, margin
                        );
                    }
                    nodecraft_verify::RuleOutcome::Violated { witness, .. } => {
                        println!(
                            "VIOLATED {}: {} [features: {}]",
                            r.rule,
                            witness.summary,
                            witness.feature_nodes.join(", ")
                        );
                    }
                }
            }
        }
        if ok {
            println!("OK");
        }
    }
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_session::{GraphConnection, GraphDefinition, GraphInterface, GraphNode};

    #[test]
    fn prepare_flat_document_applies_set_and_flattens_graph_definitions() {
        let mut doc = GraphDocument::new("cli-flat-test");
        doc.definitions.push(GraphDefinition {
            id: "def_box".into(),
            name: "BoxMaker".into(),
            kind: "graph".into(),
            interface: GraphInterface { inputs: vec![], outputs: vec!["shape".into()] },
            nodes: vec![
                GraphNode {
                    id: "inner_box".into(),
                    node_type: "solid".into(),
                    values: json!({"primitiveType": "box", "length": 10.0, "width": 10.0, "height": 10.0}),
                    expressions: Default::default(),
                    suppressed: false,
                    x: 0.0,
                    y: 0.0,
                },
                GraphNode {
                    id: "inner_out".into(),
                    node_type: "groupoutput".into(),
                    values: json!({"port": "shape"}),
                    expressions: Default::default(),
                    suppressed: false,
                    x: 0.0,
                    y: 120.0,
                },
            ],
            connections: vec![GraphConnection {
                from: "inner_box".into(),
                to: "inner_out".into(),
                input: "shape".into(),
                out: "shape".into(),
            }],
            groups: vec![],
            notes: vec![],
        });
        doc.nodes.push(GraphNode {
            id: "g1".into(),
            node_type: "graph".into(),
            values: json!({"definition": "def_box"}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        });
        doc.nodes.push(GraphNode {
            id: "move1".into(),
            node_type: "translate".into(),
            values: json!({"x": 0.0, "y": 0.0, "z": 0.0}),
            expressions: Default::default(),
            suppressed: false,
            x: 0.0,
            y: 160.0,
        });
        doc.connections.push(GraphConnection {
            from: "g1".into(),
            to: "move1".into(),
            input: "shape".into(),
            out: "shape".into(),
        });

        let (edited, flat) =
            prepare_flat_document(doc, None, &["move1:z=25".to_owned()]).expect("prepare flat");
        let moved = edited.nodes.iter().find(|n| n.id == "move1").expect("move1");
        assert_eq!(moved.values["z"], json!(25));
        assert!(
            !flat.nodes.iter().any(|n| n.node_type == "graph"),
            "graph node must be flattened before engine evaluation"
        );
        assert!(flat.nodes.iter().any(|n| n.id == "move1"));
        assert!(flat.nodes.iter().any(|n| n.node_type == "solid"));
    }
}
