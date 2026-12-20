//! Pure-Rust MCP stdio server (`nodecraft-cli mcp`).
//!
//! Speaks newline-delimited JSON-RPC 2.0 over stdin/stdout and forwards tool
//! calls to the running NodeCraft app's localhost control server
//! (`127.0.0.1:$NODECRAFT_CONTROL_PORT`, default `47831`).

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const DEFAULT_PORT: u16 = 47831;

fn control_port() -> u16 {
    std::env::var("NODECRAFT_CONTROL_PORT")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_PORT)
}

fn post_control(endpoint: &str, payload: &Value) -> Result<String, String> {
    let port = control_port();
    let body = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .map_err(|e| format!("cannot connect to NodeCraft on 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(12)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let header = format!(
        "POST {endpoint} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(&body).map_err(|e| e.to_string())?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response).map_err(|e| e.to_string())?;
    let (header_bytes, body_bytes) = match response.windows(4).position(|w| w == b"\r\n\r\n") {
        Some(i) => (&response[..i], &response[i + 4..]),
        None => (&response[..], &[][..]),
    };
    let status_line = std::str::from_utf8(header_bytes).unwrap_or("").lines().next().unwrap_or("");
    let status_code =
        status_line.split_whitespace().nth(1).and_then(|code| code.parse::<u16>().ok());
    let body_text = String::from_utf8_lossy(body_bytes).into_owned();
    match status_code {
        Some(200..=299) => Ok(body_text),
        Some(code) => Err(format!("control server returned HTTP {code}: {body_text}")),
        None => Err(format!("invalid HTTP response from control server: {status_line:?}")),
    }
}

fn tool_list() -> Value {
    let capture_viewport = json!({
        "name": "capture_viewport",
        "description": "Capture a clean PNG of just the 3D part on an independent offscreen scratch renderer (default model_only=true uses clean studio shaded defaults and never reads or mutates the user's live camera, X-ray, section cut, or UI panels).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "view": {"type": "string", "enum": ["iso", "top", "bottom", "front", "back", "left", "right"]},
                "model_only": {"type": "boolean"},
                "grid": {"type": "boolean"},
                "width": {"type": "integer"},
                "height": {"type": "integer"},
                "zoom": {"type": "number"},
                "xray": {"type": "boolean"},
                "shadows": {"type": "boolean"},
                "ssao": {"type": "boolean"},
                "edges": {"type": "boolean"},
                "triangles": {"type": "boolean"},
                "zebra": {"type": "boolean"},
                "section": {"type": "boolean"},
                "clip_axis": {"type": "string", "enum": ["x", "y", "z"]},
                "clip_position": {"type": "number"},
                "clip_flip": {"type": "boolean"},
                "clip_cap": {"type": "boolean"},
                "direct_intensity": {"type": "number"},
                "ambient_intensity": {"type": "number"},
                "projection": {"type": "string", "enum": ["perspective", "ortho"]}
            },
            "required": ["path"]
        }
    });
    json!([
        {"name": "live_state", "description": "Read the running NodeCraft app's graph, selection, errors, and viewer state.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "inspect_geometry", "description": "Inspect real evaluated B-Rep geometry (body count, faces, edges, world bounds, per-body bounds, datums) and evaluation node errors (`errors`).", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
        {"name": "load_project", "description": "Replace the active tab's project with a full NodeCraft project JSON of root shape {id, definitions, root: {id, nodes, connections, groups}}.", "inputSchema": {"type": "object", "properties": {"project": {"type": "object"}}, "required": ["project"]}},
        {"name": "save_project", "description": "Save the active tab's project atomically to its current path or a provided path.", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "batch_edit", "description": "Apply multiple graph/sketch/frame mutations in ONE atomic Cmd+Z undoable transaction. Op shapes: add_node {op,type,id?,values?,x?,y?}; remove_node {op,id}; move_node {op,id,x,y}; set or set_value {op,node,field,value}; connect {op,from,to,in|input,out?}; disconnect {op,from,to,in|input}; frame {op,nodes,id?,name?,color?}; remove_frame {op,id}; sketch_ops {op,node,ops:[...]}.", "inputSchema": {"type": "object", "properties": {"ops": {"type": "array", "items": {"type": "object"}}}, "required": ["ops"]}},
        {"name": "add_node", "description": "Add a node to the live session (undoable).", "inputSchema": {"type": "object", "properties": {"type": {"type": "string"}, "id": {"type": "string"}, "values": {"type": "object"}, "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["type"]}},
        {"name": "remove_node", "description": "Remove a node and its cables (undoable).", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
        {"name": "connect_nodes", "description": "Connect two nodes (undoable).", "inputSchema": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "in": {"type": "string"}, "out": {"type": "string"}}, "required": ["from", "to", "in"]}},
        {"name": "disconnect_nodes", "description": "Disconnect two nodes (undoable).", "inputSchema": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "in": {"type": "string"}}, "required": ["from", "to", "in"]}},
        {"name": "set_value", "description": "Set a field value on a node (undoable).", "inputSchema": {"type": "object", "properties": {"node": {"type": "string"}, "field": {"type": "string"}, "value": {}}, "required": ["node", "field", "value"]}},
        {"name": "sketch_ops", "description": "Apply high-level sketch construction ops to a sketch node (undoable). Op shapes: clear {op}; line {op,a:[x,y],b:[x,y]}; polyline {op,points:[[x,y],...],closed?}; rectangle {op,min:[x,y],max:[x,y]}; circle {op,center:[x,y],radius}; arc_3pt {op,a:[x,y],mid:[x,y],b:[x,y]}; arc_sagitta {op,a:[x,y],b:[x,y],sagitta}; fillet_corner {op,point:[x,y],radius}.", "inputSchema": {"type": "object", "properties": {"node": {"type": "string"}, "ops": {"type": "array", "items": {"type": "object"}}}, "required": ["node", "ops"]}},
        {"name": "upsert_frame", "description": "Create or update a visual Frame around nodes (undoable).", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}, "color": {"type": "string"}, "nodes": {"type": "array", "items": {"type": "string"}}}, "required": ["nodes"]}},
        {"name": "view_node", "description": "Set the viewer breakpoint to a node and evaluate it.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
        {"name": "set_camera", "description": "Snap and fit the 3D camera to a standard view.", "inputSchema": {"type": "object", "properties": {"view": {"type": "string", "enum": ["iso", "top", "bottom", "front", "back", "left", "right"]}}, "required": ["view"]}},
        {"name": "set_shadows", "description": "Enable or disable shadows in the 3D viewport.", "inputSchema": {"type": "object", "properties": {"enabled": {"type": "boolean"}}, "required": ["enabled"]}},
        capture_viewport,
        {"name": "fit_graph", "description": "Fit the node canvas to all nodes.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "zoom_out", "description": "Zoom the node canvas out one step.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "ensure_visible", "description": "Fit both the node graph and 3D viewer.", "inputSchema": {"type": "object", "properties": {}}},
        {"name": "open_step", "description": "Open a STEP file in the running app.", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        {"name": "create_script_node", "description": "Create a new Rhai script node in the running app.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "code": {"type": "string"}, "params": {"type": "object"}, "connectFrom": {"type": "string"}, "openEditor": {"type": "boolean"}}}},
        {"name": "edit_script_node", "description": "Edit an existing Rhai script node in the running app.", "inputSchema": {"type": "object", "properties": {"node": {"type": "string"}, "code": {"type": "string"}, "startChar": {"type": "integer"}, "endChar": {"type": "integer"}, "replacement": {"type": "string"}, "name": {"type": "string"}, "params": {"type": "object"}, "openEditor": {"type": "boolean"}}}},
        {"name": "script_editor_state", "description": "Read live script editor state, caret, selection, and diagnostics.", "inputSchema": {"type": "object", "properties": {}}}
    ])
}

fn dispatch_tool(name: &str, args: &Value) -> Result<String, String> {
    match name {
        "live_state" => post_control("/state", &json!({})),
        "inspect_geometry" => post_control("/inspect", args),
        "load_project" => {
            let proj = args.get("project").ok_or("missing project object")?;
            post_control("/replace-project", proj)
        }
        "save_project" => post_control("/save", args),
        "batch_edit" => post_control("/batch", args),
        "add_node" => post_control("/add-node", args),
        "remove_node" => post_control("/remove-node", args),
        "connect_nodes" => post_control("/connect", args),
        "disconnect_nodes" => post_control("/disconnect", args),
        "set_value" => post_control("/set", args),
        "sketch_ops" => post_control("/sketch-ops", args),
        "upsert_frame" => post_control("/frame", args),
        "view_node" => post_control("/view", args),
        "set_camera" => post_control("/camera", args),
        "set_shadows" => post_control("/shadows", args),
        "capture_viewport" => post_control("/capture", args),
        "fit_graph" => post_control("/fit-graph", &json!({})),
        "zoom_out" => post_control("/zoom-out", &json!({})),
        "ensure_visible" => post_control("/ensure-visible", &json!({})),
        "open_step" => post_control("/open-step", args),
        "create_script_node" => post_control("/script/create", args),
        "edit_script_node" => post_control("/script/edit", args),
        "script_editor_state" => post_control("/script/state", &json!({})),
        other => Err(format!("unknown tool {other:?}")),
    }
}

fn write_reply(stdout: &mut impl Write, message: &Value) -> Result<(), String> {
    let line = serde_json::to_string(message).map_err(|e| e.to_string())?;
    writeln!(stdout, "{line}").map_err(|e| e.to_string())?;
    stdout.flush().map_err(|e| e.to_string())
}

pub fn run_stdio() -> Result<(), String> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in BufReader::new(stdin.lock()).lines() {
        let line = line.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let request: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(error) => {
                write_reply(
                    &mut stdout,
                    &json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": error.to_string()}}),
                )?;
                continue;
            }
        };
        let method = request.get("method").and_then(Value::as_str).unwrap_or("");
        let id = request.get("id").cloned();
        match method {
            "initialize" => {
                let version = request
                    .pointer("/params/protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or("2024-11-05");
                write_reply(
                    &mut stdout,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": version,
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "nodecraft", "version": env!("CARGO_PKG_VERSION")},
                        }
                    }),
                )?;
            }
            "notifications/initialized" => {}
            "ping" => {
                write_reply(&mut stdout, &json!({"jsonrpc": "2.0", "id": id, "result": {}}))?;
            }
            "tools/list" => {
                write_reply(
                    &mut stdout,
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tool_list()}}),
                )?;
            }
            "tools/call" => {
                let name = request.pointer("/params/name").and_then(Value::as_str).unwrap_or("");
                let args =
                    request.pointer("/params/arguments").cloned().unwrap_or_else(|| json!({}));
                let result = match dispatch_tool(name, &args) {
                    Ok(text) => {
                        json!({"content": [{"type": "text", "text": text}], "isError": false})
                    }
                    Err(error) => {
                        json!({"content": [{"type": "text", "text": error}], "isError": true})
                    }
                };
                write_reply(&mut stdout, &json!({"jsonrpc": "2.0", "id": id, "result": result}))?;
            }
            _ => {
                if let Some(id) = id {
                    write_reply(
                        &mut stdout,
                        &json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("unknown method {method}")}}),
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_list_exposes_batch_sketch_ops_and_inspect() {
        let list = tool_list();
        let names: Vec<&str> = list
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .collect();
        for required in [
            "batch_edit",
            "sketch_ops",
            "inspect_geometry",
            "set_camera",
            "add_node",
            "save_project",
            "set_shadows",
            "capture_viewport",
            "load_project",
        ] {
            assert!(names.contains(&required), "missing MCP tool {required}");
        }
        let capture = list
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t.get("name").and_then(Value::as_str) == Some("capture_viewport"))
            .expect("capture_viewport tool");
        let props = capture.pointer("/inputSchema/properties").and_then(Value::as_object).unwrap();
        for key in ["path", "view", "model_only", "grid", "width", "height", "zoom"] {
            assert!(props.contains_key(key), "capture_viewport missing property {key}");
        }
    }
}
