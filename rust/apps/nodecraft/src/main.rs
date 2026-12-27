#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![forbid(unsafe_code)]

//! NodeCraft native front end.
//!
//! This is the first slice of the Swift/WebView front-end port. The authority is
//! still the existing NodeCraft session/evaluation engine; the UI only sends graph
//! requests and displays the resulting mesh.

mod adapter;
mod animation;
mod app;
mod bom_editor;
mod control_server;
mod crash_report;
mod drawing_editor;
#[cfg(feature = "gpu-viewport")]
mod edge_ribbon;
mod engine_bridge;
mod expression_input;
mod file_dialog;
mod form_gui;
#[cfg(feature = "gpu-viewport")]
mod gpu_backdrop;
#[cfg(feature = "gpu-viewport")]
mod gpu_gi;
#[cfg(feature = "gpu-viewport")]
mod gpu_ibl;
#[cfg(feature = "gpu-viewport")]
mod gpu_pick;
#[cfg(feature = "gpu-viewport")]
mod gpu_plan;
mod gpu_profiler;
#[cfg(feature = "gpu-viewport")]
mod gpu_section;
#[cfg(feature = "gpu-viewport")]
mod gpu_ssao;
#[cfg(feature = "gpu-viewport")]
mod gpu_viewport;
mod hover;
mod keyframe_editor;
mod motion_plan_editor;
mod optics_sim;
mod physics_sim;
mod plan_math;
mod rich_tooltip;
mod sketch_gui;
mod source_service;
mod theme;
mod ui_shape;
// Measurement-only harness; its test is `#[ignore]`d and never runs by default.
#[cfg(test)]
mod edit_overhead;
mod inspector;
#[cfg(test)]
mod test_support;
mod view_navigator;
mod viewer_gizmo;
mod viewport;
mod viewport_grid;
mod widgets;
mod window_chrome;

use std::path::PathBuf;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "gpu-viewport")]
use crate::gpu_viewport::msaa_samples;

#[cfg(not(feature = "gpu-viewport"))]
fn msaa_samples() -> u32 {
    1
}

fn main() -> eframe::Result {
    crash_report::install_hook();
    match crash_report::catch(run) {
        Some(result) => result,
        None => {
            std::process::exit(101);
        }
    }
}

fn run() -> eframe::Result {
    if let Err(error) = nodecraft_engine::thread_pools::init_rayon_pool() {
        eprintln!("{error}");
    }
    #[cfg(target_os = "macos")]
    nodecraft_macos::install_observer();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--check") {
        return check(args.get(1).map(PathBuf::from));
    }
    if args.first().map(String::as_str) == Some("--layout") {
        return layout_document(
            args.get(1).map(PathBuf::from),
            args.get(2).map(String::as_str).unwrap_or("timeline"),
        );
    }
    let crash_test = args.iter().any(|arg| arg == "--crash-test");
    if crash_test && std::env::var_os("NODECRAFT_DEV").is_none() {
        eprintln!("--crash-test is a developer check; set NODECRAFT_DEV=1 to enable it");
        std::process::exit(2);
    }
    args.retain(|arg| arg != "--crash-test");
    let render_model = args.iter().any(|arg| arg == "--render-model");
    let screenshot_flag = if render_model { "--render-model" } else { "--screenshot" };
    let screenshot = args
        .iter()
        .position(|arg| arg == screenshot_flag)
        .and_then(|index| args.get(index + 1).cloned())
        .map(PathBuf::from)
        .or_else(|| {
            if render_model {
                None
            } else {
                std::env::var_os("NODECRAFT_EGUI_SCREENSHOT").map(PathBuf::from)
            }
        });
    if let Some(index) = args.iter().position(|arg| arg == screenshot_flag) {
        args.remove(index);
        if index < args.len() {
            args.remove(index);
        }
    }
    if render_model && screenshot.is_none() {
        eprintln!("usage: nodecraft --render-model <output.png> <document.nodecraft>");
        std::process::exit(2);
    }
    let initial = args.first().cloned().map(PathBuf::from);
    let viewport = egui::ViewportBuilder::default()
        .with_inner_size([1440.0, 900.0])
        .with_min_inner_size([960.0, 600.0])
        .with_title("NodeCraft");
    let viewport = window_chrome::configure_main_viewport(viewport);
    let options = eframe::NativeOptions {
        viewport,
        wgpu_options: wgpu_options_with_timestamps(),
        // The SolidCraft viewport needs a depth buffer in eframe's pass. Matching the
        // scene and window depth targets lets it draw directly into the egui pass
        // instead of relying on an offscreen blit that can stay hidden on first show.
        depth_buffer: 24,
        stencil_buffer: 8,
        multisampling: msaa_samples() as u16,
        ..Default::default()
    };
    eframe::run_native(
        "NodeCraft",
        options,
        Box::new(move |cc| {
            Ok(Box::new(app::NodeCraftApp::new(cc, initial, screenshot, render_model, crash_test)))
        }),
    )
}

/// Ask for the pass-boundary timestamp feature only when this adapter exposes
/// it. The frame profiler is optional, but a device's enabled features cannot
/// change after creation, so this request is made unconditionally (and cheaply)
/// for every device that can support it. Backends without it (GL/WebGL) simply
/// leave the bit out and the profiler shows CPU timings only.
fn wgpu_options_with_timestamps() -> egui_wgpu::WgpuConfiguration {
    let mut options = egui_wgpu::WgpuConfiguration::default();
    if let egui_wgpu::WgpuSetup::CreateNew(setup) = &mut options.wgpu_setup {
        setup.power_preference = eframe::wgpu::PowerPreference::HighPerformance;
        let base = setup.device_descriptor.clone();
        setup.device_descriptor = std::sync::Arc::new(move |adapter| {
            let mut descriptor = base(adapter);
            if adapter.features().contains(eframe::wgpu::Features::TIMESTAMP_QUERY) {
                descriptor.required_features |= eframe::wgpu::Features::TIMESTAMP_QUERY;
            }
            if adapter.features().contains(eframe::wgpu::Features::DEPTH32FLOAT_STENCIL8) {
                descriptor.required_features |= eframe::wgpu::Features::DEPTH32FLOAT_STENCIL8;
            }
            descriptor
        });
    }
    options
}

/// Headless auto-layout using the exact same `node_width`, `nodecraft_worker::layout`,
/// and `separate_overlapping_frames` pass as the canvas Tidy button (single source of truth).
fn layout_document(path: Option<PathBuf>, mode: &str) -> eframe::Result {
    let Some(path) = path else {
        eprintln!("usage: nodecraft --layout <document.nodecraft> [timeline|centered]");
        std::process::exit(2);
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!("could not read {}: {error}", path.display());
            std::process::exit(2);
        }
    };
    let mut raw: serde_json::Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("could not parse JSON {}: {error}", path.display());
            std::process::exit(2);
        }
    };
    let mut document: nodecraft_session::GraphDocument = match serde_json::from_str(&text) {
        Ok(doc) => doc,
        Err(error) => {
            eprintln!("could not parse document {}: {error}", path.display());
            std::process::exit(2);
        }
    };
    let nodes: Vec<serde_json::Value> = document
        .nodes
        .iter()
        .map(|node| {
            serde_json::json!({
                "id": node.id,
                "x": node.x,
                "y": node.y,
                "width": nodecraft_node_canvas::canvas::node_width(node)
                    + nodecraft_node_canvas::canvas::NODE_LEFT_PADDING
                    + nodecraft_node_canvas::canvas::NODE_RIGHT_PADDING
                    + 28.0,
                "height": nodecraft_node_canvas::canvas::NODE_HEIGHT + 28.0,
            })
        })
        .collect();
    let connections: Vec<serde_json::Value> = document
        .connections
        .iter()
        .map(|link| serde_json::json!({ "from": link.from, "to": link.to }))
        .collect();
    let group_members: Vec<Vec<String>> = document.groups.iter().map(|g| g.nodes.clone()).collect();
    let result =
        match nodecraft_worker::layout::compute_grouped(mode, &nodes, &connections, &group_members)
        {
            Ok(res) => res,
            Err(error) => {
                eprintln!("layout failed for {}: {error}", path.display());
                std::process::exit(1);
            }
        };
    let mut positions: std::collections::HashMap<String, (f64, f64)> = result
        .get("positions")
        .and_then(serde_json::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|p| {
                    Some((
                        p.get("id")?.as_str()?.to_owned(),
                        (p.get("x")?.as_f64()?, p.get("y")?.as_f64()?),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let note_positions =
        nodecraft_node_canvas::canvas::separate_overlapping_frames(&document, &mut positions);

    for (list, positions) in [("nodes", &positions), ("notes", &note_positions)] {
        let items = raw.pointer_mut(&format!("/root/{list}")).and_then(|v| v.as_array_mut());
        for item in items.into_iter().flatten() {
            if let Some(id) = item.get("id").and_then(serde_json::Value::as_str)
                && let Some(&(x, y)) = positions.get(id)
            {
                item["x"] = serde_json::json!((x * 10.0).round() / 10.0);
                item["y"] = serde_json::json!((y * 10.0).round() / 10.0);
            }
        }
    }
    for node in &mut document.nodes {
        if let Some(&(x, y)) = positions.get(&node.id) {
            node.x = x;
            node.y = y;
        }
    }
    let formatted = serde_json::to_string_pretty(&raw).unwrap_or(text) + "\n";
    if let Err(error) = std::fs::write(&path, formatted) {
        eprintln!("could not write {}: {error}", path.display());
        std::process::exit(1);
    }
    println!(
        "{} laid out {} nodes ({} groups, mode={mode})",
        path.display(),
        document.nodes.len(),
        document.groups.len()
    );
    Ok(())
}

/// Headless smoke check used by CI and by the first-port acceptance test.
fn check(path: Option<PathBuf>) -> eframe::Result {
    let Some(path) = path else {
        eprintln!("usage: nodecraft --check <document.nodecraft>");
        std::process::exit(2);
    };
    let document: nodecraft_session::GraphDocument =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|error| {
            eprintln!("{}: {error}", path.display());
            std::process::exit(2);
        }))
        .unwrap_or_else(|error| {
            eprintln!("{}: {error}", path.display());
            std::process::exit(2);
        });
    let Some(target) = engine_bridge::target_for(&document, None) else {
        eprintln!("{}: document has no target", path.display());
        std::process::exit(2);
    };
    let (evaluation, _) = engine_bridge::evaluate_flat_exact(
        &document,
        target.clone(),
        nodecraft_engine::EngineCache::new(),
        None,
        false,
        &Default::default(),
        None,
        None,
        &[],
        None,
        false,
    );
    let Some(evaluation) = evaluation else {
        eprintln!("{}: document has no target", path.display());
        std::process::exit(2);
    };
    let mut plan_cache = nodecraft_display::PlanCache::new(1024);
    let mesh = evaluation
        .exact_parts
        .get(&target)
        .and_then(|part| {
            nodecraft_display::mesh_part(
                part,
                nodecraft_display::default_quality(),
                &mut plan_cache,
            )
            .ok()
        })
        .map(|display| display.mesh);
    let ok = evaluation.error.is_none() && evaluation.node_errors.is_empty();
    let warn_count: usize = evaluation.node_warnings.values().map(Vec::len).sum();
    println!(
        "{} target={} ok={} node_errors={} node_warnings={} verts={} tris={} edges={} elapsed_ms={:.1}",
        path.display(),
        evaluation.target,
        ok,
        evaluation.node_errors.len(),
        warn_count,
        mesh.as_ref().map_or(0, |mesh| mesh.vertices.len()),
        mesh.as_ref().map_or(0, |mesh| mesh.faces.len()),
        mesh.as_ref().map_or(0, |mesh| mesh.brep_edges.len()),
        evaluation.elapsed_ms
    );
    for (node_id, err) in &evaluation.node_errors {
        eprintln!("  error {node_id}: {err}");
    }
    for (node_id, warnings) in &evaluation.node_warnings {
        for warning in warnings {
            eprintln!("  warn {node_id}: {warning}");
        }
    }
    for (node_id, report) in &evaluation.node_reports {
        let summary: Vec<String> = report
            .iter()
            .filter(|(k, _)| k.as_str() != "table" && !k.starts_with('_'))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  report {node_id}: {}", summary.join(" "));
    }
    if let Some(error) = evaluation.error {
        eprintln!("{error}");
        std::process::exit(1);
    }
    if !evaluation.node_errors.is_empty() {
        std::process::exit(1);
    }
    Ok(())
}
