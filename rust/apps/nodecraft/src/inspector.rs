//! Schema-driven inspector widgets for graph node values.
//!
//! Known node fields get deliberate widgets (text, switch, drag-value, slider,
//! choice). Raw/unknown JSON fields are not shown.

use crate::ui_shape;
use egui::{Response, Sense, Ui, Vec2};
use nodecraft_session::GraphNode;
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Change {
    pub field: String,
    pub value: Value,
}

#[derive(Default)]
pub struct Output {
    pub changes: Vec<Change>,
    /// Expression edits to persist under the node's reserved JSON map.
    pub expressions: Vec<(String, Option<String>)>,
    pub choose_file: bool,
    pub choose_directory: bool,
    pub toggle_suppressed: bool,
    pub delete: bool,
    /// A new order for the Loft's sections: the place each one has now.
    pub section_order: Option<Vec<usize>>,
    pub begin_selection: Option<String>,
    pub toggle_sketch_edit: bool,
    pub toggle_form_edit: bool,
    pub choose_linked_part: bool,
    pub open_linked_part: bool,
    /// Open a graph instance's definition.
    pub open_definition: bool,
    /// Rename the referenced local graph definition.
    pub graph_name: Option<String>,
    /// Resize the referenced local graph definition's interface.
    pub definition_ports: Option<(usize, usize)>,
    /// Resize the current document's root graph interface from a marker.
    pub root_interface_ports: Option<(Option<usize>, Option<usize>)>,
    /// Clone the referenced local definition for this instance.
    pub make_unique: bool,
    /// Import an external definition into the current document.
    pub make_local: bool,
    /// Resize the body input/output ports of an inline graph.
    pub graph_ports: Option<(usize, usize)>,
    /// Re-import the selected importer's changed source.
    pub reload_source: bool,
    /// Pick a replacement for a missing CAD original.
    pub locate_import: bool,
    /// Save the embedded copy beside the document and re-link the importer.
    pub save_import_copy: bool,
}

/// Render live structured report outputs (`Measure`, `Clearance`, `DfmCnc`,
/// `Bom`, `Drawing`, `SelectFaces`, `SelectEdges`) in the Inspector.
pub fn show_node_report(ui: &mut Ui, report: &std::collections::BTreeMap<String, Value>) {
    if report.is_empty() {
        return;
    }
    let theme = crate::theme::get();
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("REPORT").size(10.5).strong().color(theme.color(theme.muted)));
        if let Some(passed) = report.get("passed").and_then(Value::as_bool) {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (label, bg, fg) = if passed {
                    (
                        "PASS",
                        egui::Color32::from_rgba_unmultiplied(34, 197, 94, 42),
                        egui::Color32::from_rgb(74, 222, 128),
                    )
                } else {
                    (
                        "FAIL",
                        egui::Color32::from_rgba_unmultiplied(239, 68, 68, 42),
                        egui::Color32::from_rgb(248, 113, 113),
                    )
                };
                egui::Frame::new()
                    .fill(bg)
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new(label).size(10.0).strong().color(fg));
                    });
            });
        }
    });
    ui.add_space(4.0);
    egui::Frame::new()
        .fill(theme.color(theme.panel))
        .stroke(egui::Stroke::new(1.0, theme.color(theme.border)))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            for (key, value) in report {
                if key == "passed" || key.starts_with('_') {
                    continue;
                }
                if key == "table" || key == "issues" {
                    if let Some(text) = value.as_str() {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(key.to_uppercase())
                                    .size(10.0)
                                    .color(theme.color(theme.muted)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("Copy").clicked() {
                                        ui.ctx().copy_text(text.to_owned());
                                    }
                                },
                            );
                        });
                        egui::ScrollArea::vertical()
                            .id_salt(format!("report_{key}"))
                            .max_height(130.0)
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(text)
                                        .monospace()
                                        .size(10.5)
                                        .color(theme.color(theme.text)),
                                );
                            });
                    }
                    continue;
                }
                let formatted = match value {
                    Value::String(s) => s.clone(),
                    Value::Number(n) => n.to_string(),
                    Value::Bool(b) => {
                        if *b {
                            "true".into()
                        } else {
                            "false".into()
                        }
                    }
                    other => other.to_string(),
                };
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(key.replace('_', " "))
                            .size(11.5)
                            .color(theme.color(theme.muted)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(formatted)
                                .monospace()
                                .size(11.5)
                                .color(theme.color(theme.text)),
                        );
                    });
                });
            }
        });
}

/// Paint the inspector reset control at an exact header rect. This is separate
/// from layout so the caller can centre it against the whole header rather than
/// only the title row.
pub fn reset_icon_button_at(ui: &mut Ui, rect: egui::Rect) -> Response {
    let theme = crate::theme::get();
    let response = ui.interact(rect, egui::Id::new("inspector-reset"), Sense::click());
    if response.hovered() || response.is_pointer_button_down_on() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        let alpha = if response.is_pointer_button_down_on() { 44 } else { 26 };
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(8),
            theme.with_alpha(theme.highlight, alpha),
        );
    }
    let colour = if response.hovered() { theme.color(theme.text) } else { theme.color(theme.icon) };
    let svg = std::str::from_utf8(include_bytes!("../../../../vendor/iconify-design/restore.svg"))
        .unwrap_or_default()
        .replace("currentColor", &crate::theme::Theme::hex(colour.to_array()));
    let image = egui::Image::from_bytes("bytes://nodecraft-inspector-reset.svg", svg.into_bytes())
        .fit_to_exact_size(Vec2::splat(17.0));
    image.paint_at(ui, rect.shrink(4.5));
    response.on_hover_text("Reset this node's settings to defaults")
}

#[derive(Clone)]
enum Widget {
    Text,
    Switch,
    Number {
        min: Option<f64>,
        max: Option<f64>,
        step: f64,
        kind: nodecraft_node_contract::NumberKind,
    },
    Vec2 {
        step: f64,
        kind: nodecraft_node_contract::NumberKind,
    },
    Vec3 {
        step: f64,
        kind: nodecraft_node_contract::NumberKind,
    },
    Quat {
        step: f64,
    },
    Choice(Vec<(String, String)>),
}

#[derive(Clone)]
struct FieldSpec {
    key: String,
    label: String,
    default: Value,
    widget: Widget,
}

fn field(key: &'static str, label: &'static str, default: Value, widget: Widget) -> FieldSpec {
    FieldSpec { key: key.to_owned(), label: label.to_owned(), default, widget }
}

fn text(key: &'static str, label: &'static str, default: &str) -> FieldSpec {
    field(key, label, Value::String(default.to_owned()), Widget::Text)
}

fn switch(key: &'static str, label: &'static str, default: bool) -> FieldSpec {
    field(key, label, Value::Bool(default), Widget::Switch)
}

fn choice(
    key: &'static str,
    label: &'static str,
    default: &'static str,
    choices: &[(&str, &str)],
) -> FieldSpec {
    let owned_choices =
        choices.iter().map(|(value, text)| ((*value).to_owned(), (*text).to_owned())).collect();
    field(key, label, Value::String(default.to_owned()), Widget::Choice(owned_choices))
}

fn primitive_specs(node: &GraphNode) -> Vec<FieldSpec> {
    let kind = node.values.get("primitiveType").and_then(Value::as_str).unwrap_or("box");
    let mut specs =
        vec![choice("primitiveType", "Primitive", "box", nodecraft_node_contract::PRIMITIVE_TYPES)];
    specs.extend(contract_field_specs(nodecraft_node_contract::primitive_fields(kind)));
    specs
}

/// The sections of a Loft in the order it runs through them, with buttons to move each.
fn loft_sections(ui: &mut Ui, sections: &[String], output: &mut Output) {
    let theme = crate::theme::get();
    ui.label(egui::RichText::new("SECTIONS").size(9.0).color(theme.with_alpha(theme.muted, 190)));
    let mut order: Vec<usize> = (0..sections.len()).collect();
    let mut changed = false;
    for index in 0..order.len() {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!("{}. {}", index + 1, sections[order[index]]))
                    .size(11.0)
                    .color(theme.color(theme.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("↓").clicked() && index + 1 < order.len() {
                    order.swap(index, index + 1);
                    changed = true;
                }
                if ui.small_button("↑").clicked() && index > 0 {
                    order.swap(index, index - 1);
                    changed = true;
                }
            });
        });
    }
    if changed {
        output.section_order = Some(order);
    }
}

/// The reference ids a topology field currently stores, in document order.
/// The inspector list and the viewport highlight read the same ids.
pub(crate) fn topology_reference_ids(node: &GraphNode, field: &str) -> Vec<String> {
    node.values
        .get(field)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("id").and_then(Value::as_str))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn topology_references(
    ui: &mut Ui,
    node: &GraphNode,
    output: &mut Output,
    field: &str,
    title: &str,
    empty: &str,
    remove_hint: &str,
    clear_label: &str,
    clear_hint: &str,
    active: bool,
) {
    let theme = crate::theme::get();
    let mut references = topology_reference_ids(node, field);
    let title = if references.is_empty() {
        title.to_owned()
    } else {
        format!("{title}  {}", references.len())
    };
    egui::Frame::new()
        .fill(theme.with_alpha(theme.control, 90))
        .stroke(egui::Stroke::new(1.0, theme.with_alpha(theme.border, 170)))
        .corner_radius(6.0)
        .inner_margin(8.0)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(title).size(9.0).color(theme.with_alpha(theme.muted, 190)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let svg = include_str!("../../../../vendor/fluent/edit.svg");
                    let colour = if active {
                        crate::theme::Theme::hex(theme.highlight)
                    } else {
                        "#ffffff".to_owned()
                    };
                    let svg = crate::app::tint_svg(svg.as_bytes(), &colour);
                    let icon = egui::Image::from_bytes(
                        if active {
                            "bytes://inspector-edit-active.svg"
                        } else {
                            "bytes://inspector-edit-idle.svg"
                        },
                        svg.into_bytes(),
                    )
                    .fit_to_exact_size(egui::vec2(14.0, 14.0));
                    if ui
                        .add(egui::Button::image(icon).frame(false))
                        .on_hover_text("Edit selection")
                        .clicked()
                    {
                        output.begin_selection = Some(field.to_owned());
                    }
                });
            });
            if references.is_empty() {
                ui.label(
                    egui::RichText::new(empty).size(10.0).color(theme.with_alpha(theme.muted, 220)),
                );
            } else {
                let mut remove = None;
                for (index, reference) in references.iter().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(reference)
                                .size(10.0)
                                .color(theme.color(theme.text)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("×").on_hover_text(remove_hint).clicked() {
                                remove = Some(index);
                            }
                        });
                    });
                }
                let mut changed = remove.is_some();
                if let Some(index) = remove {
                    references.remove(index);
                }
                if !references.is_empty()
                    && ui.small_button(clear_label).on_hover_text(clear_hint).clicked()
                {
                    references.clear();
                    changed = true;
                }
                if changed {
                    output.changes.push(Change {
                        field: field.to_owned(),
                        value: Value::Array(
                            references
                                .into_iter()
                                .map(|id| serde_json::json!({ "id": id }))
                                .collect(),
                        ),
                    });
                }
            }
        });
}

/// Whether a spline shows its control points. The contract owns the default;
/// this is the one read used by the point list label and any future reader.
fn spline_control_points(node: &GraphNode) -> bool {
    nodecraft_node_contract::resolve_bool("spline", &node.values, "control")
        .expect("spline.control is a contract switch")
}

fn spline_points(ui: &mut Ui, node: &GraphNode, output: &mut Output) -> Vec<IndexedVectorRow> {
    let theme = crate::theme::get();
    let mut points: Vec<(f64, f64, f64)> = node
        .values
        .get("points")
        .and_then(Value::as_array)
        .map(|points| {
            points
                .iter()
                .filter_map(|point| {
                    let x = point.get("x").and_then(Value::as_f64)?;
                    let y = point.get("y").and_then(Value::as_f64)?;
                    let z = point.get("z").and_then(Value::as_f64).unwrap_or(0.0);
                    Some((x, y, z))
                })
                .collect()
        })
        .unwrap_or_default();
    let control = spline_control_points(node);
    ui.label(
        egui::RichText::new(if control { "CONTROL POINTS" } else { "FIT POINTS" })
            .size(9.0)
            .color(theme.with_alpha(theme.muted, 190)),
    );
    let mut changed = false;
    let mut remove = None;
    let row_count = points.len();
    let mut laid_out = Vec::with_capacity(row_count);
    for (index, (x, y, z)) in points.iter_mut().enumerate() {
        let mut row_changed = false;
        let row =
            indexed_vector_row(ui, index, row_count, 3, "Remove point", |ui, field, width| {
                let (value, axis, prefix, id) = match field {
                    0 => (&mut *x, "x", "X ", egui::Id::new(("spline-x", &node.id, index))),
                    1 => (&mut *y, "y", "Y ", egui::Id::new(("spline-y", &node.id, index))),
                    2 => (&mut *z, "z", "Z ", egui::Id::new(("spline-z", &node.id, index))),
                    _ => unreachable!("a spline point has three values"),
                };
                let expression_key = format!("points.{index}.{axis}");
                let mut response = ui.add_sized(
                    [width, FIELD_ROW_HEIGHT],
                    crate::expression_input::number_drag(
                        ui,
                        value,
                        nodecraft_node_contract::NumberKind::Length,
                        0.5,
                        2,
                        id,
                        node.expressions.get(&expression_key).map(String::as_str),
                    )
                    .range(-10000.0..=10000.0)
                    .prefix(prefix),
                );
                crate::widgets::locked_number_drag(
                    ui,
                    &mut response,
                    value,
                    0.5,
                    2,
                    Some(-10000.0),
                    Some(10000.0),
                );
                crate::expression_input::remember_rect(id, response.rect);
                if let Some(expression) = crate::expression_input::take_expression_change(id) {
                    output.expressions.push((expression_key, expression));
                }
                row_changed |= response.changed();
            });
        changed |= row_changed;
        if row.remove.clicked() {
            remove = Some(index);
        }
        laid_out.push(row);
    }
    if let Some(index) = remove {
        if points.len() > 2 {
            points.remove(index);
            changed = true;
        }
    }
    if ui.small_button("+ Add point").clicked() && points.len() < 500 {
        let (x, y, z) = points.last().copied().unwrap_or((0.0, 0.0, 0.0));
        points.push((x + 20.0, y, z));
        changed = true;
    }
    if changed {
        let value = Value::Array(
            points
                .into_iter()
                .map(|(x, y, z)| serde_json::json!({"x": x, "y": y, "z": z}))
                .collect(),
        );
        output.changes.push(Change { field: "points".to_owned(), value });
    }
    laid_out
}

fn parse_look_color(text: &str) -> Option<egui::Color32> {
    let hex = text.trim_start_matches('#');
    if hex.len() != 6 {
        return None;
    }
    let channel = |range: std::ops::Range<usize>| u8::from_str_radix(&hex[range], 16).ok();
    Some(egui::Color32::from_rgb(channel(0..2)?, channel(2..4)?, channel(4..6)?))
}

fn look_color(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let current = node
        .values
        .get("color")
        .and_then(Value::as_str)
        .and_then(parse_look_color)
        .unwrap_or_else(|| egui::Color32::from_rgb(127, 160, 207));
    let mut color = current;
    ui.horizontal(|ui| {
        ui.label("Colour");
        if ui.color_edit_button_srgba(&mut color).changed() {
            output.changes.push(Change {
                field: "color".to_owned(),
                value: Value::String(format!(
                    "#{:02x}{:02x}{:02x}",
                    color.r(),
                    color.g(),
                    color.b()
                )),
            });
        }
        ui.colored_label(color, format!("#{:02x}{:02x}{:02x}", color.r(), color.g(), color.b()));
    });
}

fn contract_field_specs(fields: &[nodecraft_node_contract::NodeFieldSpec]) -> Vec<FieldSpec> {
    fields
        .iter()
        .map(|spec| {
            let default = match spec.default {
                nodecraft_node_contract::FieldDefault::Text(value) => {
                    Value::String(value.to_owned())
                }
                nodecraft_node_contract::FieldDefault::Bool(value) => Value::Bool(value),
                nodecraft_node_contract::FieldDefault::Number(value) => Value::from(value),
                nodecraft_node_contract::FieldDefault::Vec2(value) => serde_json::json!(value),
                nodecraft_node_contract::FieldDefault::Vec3(value) => serde_json::json!(value),
                nodecraft_node_contract::FieldDefault::Quat(value) => serde_json::json!(value),
                nodecraft_node_contract::FieldDefault::Choice(value) => {
                    Value::String(value.to_owned())
                }
            };
            let widget = match spec.kind {
                nodecraft_node_contract::FieldKind::Text => Widget::Text,
                nodecraft_node_contract::FieldKind::Switch => Widget::Switch,
                nodecraft_node_contract::FieldKind::Number { min, max, step, kind } => {
                    Widget::Number { min, max, step, kind }
                }
                nodecraft_node_contract::FieldKind::Vec2 { step, kind } => {
                    Widget::Vec2 { step, kind }
                }
                nodecraft_node_contract::FieldKind::Vec3 { step, kind } => {
                    Widget::Vec3 { step, kind }
                }
                nodecraft_node_contract::FieldKind::Quat { step } => Widget::Quat { step },
                nodecraft_node_contract::FieldKind::Choice(choices) => Widget::Choice(
                    choices
                        .iter()
                        .map(|(value, text)| ((*value).to_owned(), (*text).to_owned()))
                        .collect(),
                ),
            };
            FieldSpec { key: spec.key.to_owned(), label: spec.label.to_owned(), default, widget }
        })
        .collect()
}

/// Convert `script` node controls resolved from Rhai or stored schema into
/// standard inspector [`FieldSpec`]s so dynamic controls share the same widgets.
fn script_control_specs(node: &GraphNode) -> Vec<FieldSpec> {
    use nodecraft_node_contract::{NumberKind, ScriptControlKind};
    nodecraft_engine::script_rhai::resolve_script_controls(&node.values)
        .into_iter()
        .map(|control| {
            let widget = match control.kind {
                ScriptControlKind::Length => Widget::Number {
                    min: control.min,
                    max: control.max,
                    step: control.step.unwrap_or(0.5),
                    kind: NumberKind::Length,
                },
                ScriptControlKind::Angle => Widget::Number {
                    min: control.min,
                    max: control.max,
                    step: control.step.unwrap_or(1.0),
                    kind: NumberKind::Angle,
                },
                ScriptControlKind::Unitless => Widget::Number {
                    min: control.min,
                    max: control.max,
                    step: control.step.unwrap_or(1.0),
                    kind: NumberKind::Unitless,
                },
                ScriptControlKind::Switch => Widget::Switch,
                ScriptControlKind::Text => Widget::Text,
                ScriptControlKind::Choice => Widget::Choice(control.choices),
            };
            FieldSpec { key: control.key, label: control.label, default: control.default, widget }
        })
        .collect()
}

/// Map the contract's neutral field metadata onto this egui inspector: the fields that `node`
/// has with its values as they are. `None` for a type with a dedicated UI.
fn contract_specs(node: &GraphNode) -> Option<Vec<FieldSpec>> {
    nodecraft_node_contract::fields(&node.node_type)?;
    let fields = nodecraft_node_contract::fields_for(&node.node_type, &node.values);
    Some(contract_field_specs(fields))
}

fn math_specs(node: &GraphNode) -> Vec<FieldSpec> {
    let mut specs = vec![text("expression", "Formula", "a + b")];
    for var in nodecraft_engine::data_eval::math_input_ports(&node.values) {
        specs.push(FieldSpec {
            key: var.clone(),
            label: var,
            widget: Widget::Number {
                step: 1.0,
                min: None,
                max: None,
                kind: nodecraft_node_contract::NumberKind::Unitless,
            },
            default: serde_json::json!(0.0),
        });
    }
    specs
}

fn known_specs(node: &GraphNode) -> Vec<FieldSpec> {
    if node.node_type == "math" {
        return math_specs(node);
    }
    if let Some(specs) = contract_specs(node) {
        return specs;
    }
    match node.node_type.as_str() {
        "solid" | "primitive" => primitive_specs(node),
        "stepimporter" => vec![text("path", "CAD path", ""), switch("heal", "Heal", true)],
        "exporter" => vec![
            text("fileName", "File name", "model"),
            text("directory", "Directory", ""),
            switch("overwrite", "Overwrite", false),
        ],
        "script" => script_control_specs(node),
        _ => Vec::new(),
    }
}

/// Values restored by the inspector reset action. This replaces settings for the
/// node type while preserving asset/geometry payloads (STEP paths, sketch and
/// spline point data, and script source/schema) that are not settings.
pub fn reset_values(node: &GraphNode) -> Vec<Change> {
    if node.node_type == "parameters" {
        let mut entries = node
            .values
            .get("entries")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_else(nodecraft_engine::data_eval::default_parameters_entries);
        let meta = node.values.get("meta").and_then(Value::as_object);
        if let Some(meta) = meta {
            for (key, val) in &mut entries {
                if let Some(key_meta) = meta.get(key).and_then(Value::as_object)
                    && let Some(def) = key_meta.get("default")
                {
                    let is_int = key_meta.get("kind").and_then(Value::as_str) == Some("int");
                    if let Some(n) = def.as_f64() {
                        let lo = key_meta
                            .get("min")
                            .and_then(Value::as_f64)
                            .unwrap_or(f64::NEG_INFINITY);
                        let hi =
                            key_meta.get("max").and_then(Value::as_f64).unwrap_or(f64::INFINITY);
                        let clamped = n.clamp(lo, hi);
                        *val = if is_int {
                            serde_json::json!(clamped.round() as i64)
                        } else {
                            serde_json::json!(clamped)
                        };
                    } else {
                        *val = def.clone();
                    }
                }
            }
        }
        let mut changes =
            vec![Change { field: "entries".to_owned(), value: Value::Object(entries) }];
        for key in ["meta", "source"] {
            if let Some(value) = node.values.get(key) {
                changes.push(Change { field: key.to_owned(), value: value.clone() });
            }
        }
        return changes;
    }
    let mut values = serde_json::Map::new();
    for spec in known_specs(node) {
        values.insert(spec.key, spec.default);
    }
    if node.node_type == "look" {
        values.insert("color".to_owned(), Value::String("#7fa0cf".to_owned()));
    }
    if let Some(spec) = nodecraft_node_contract::selection_spec_for(&node.node_type, &node.values) {
        values.insert(spec.field.to_owned(), Value::Array(Vec::new()));
    }
    for key in
        ["path", "sketch", "points", "code", "language", "controls", "inputs", "outputs", "name"]
    {
        if let Some(value) = node.values.get(key) {
            values.insert(key.to_owned(), value.clone());
        }
    }
    let changes: Vec<Change> =
        values.into_iter().map(|(field, value)| Change { field, value }).collect();
    changes
}

fn current_value(node: &GraphNode, spec: &FieldSpec) -> Value {
    if let Some(value) = node.values.get(spec.key.as_str()) {
        return value.clone();
    }
    if node.node_type == "look"
        && matches!(spec.key.as_str(), "roughness" | "metallic")
        && let Some(preset) = node.values.get("material").and_then(Value::as_str)
        && let Some([r, m]) = nodecraft_node_contract::look_material_preset(preset)
    {
        return Value::from(if spec.key == "roughness" { r } else { m });
    }
    spec.default.clone()
}

/// One inspector control row. The label column and the control column are the
/// same width for every field, on every node: number boxes, dropdowns, text
/// entries and switches all line up instead of sizing themselves from their
/// longest label or current value.
const FIELD_ROW_HEIGHT: f32 = 24.0;
const FIELD_ROW_GAP: f32 = 7.0;
const FIELD_COLUMN_GAP: f32 = 10.0;
const LABEL_COLUMN_SHARE: f32 = 0.40;

fn field_columns_for(total: f32) -> (f32, f32) {
    let label = (total * LABEL_COLUMN_SHARE).clamp(72.0, 140.0);
    let control = (total - label - FIELD_COLUMN_GAP).max(64.0);
    (label, control)
}

fn field_columns(ui: &Ui) -> (f32, f32) {
    field_columns_for(ui.available_width())
}

fn field_row(ui: &mut Ui, label: &str, add_control: impl FnOnce(&mut Ui, f32)) {
    let (label_width, control_width) = field_columns(ui);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = FIELD_COLUMN_GAP;
        ui.set_height(FIELD_ROW_HEIGHT);
        ui.allocate_ui_with_layout(
            egui::vec2(label_width, FIELD_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(label_width);
                ui.add(egui::Label::new(label).truncate()).on_hover_text(label);
            },
        );
        ui.allocate_ui_with_layout(
            egui::vec2(control_width, FIELD_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(control_width);
                ui.spacing_mut().interact_size.y = FIELD_ROW_HEIGHT;
                add_control(ui, control_width);
            },
        );
    });
    ui.add_space(FIELD_ROW_GAP);
}

/// The laid-out columns of one indexed vector row. `fields` are the value cells
/// (X, Y, …) and `remove` is the remove button; both use the same padded content
/// width as `field_row`, so they line up with every other inspector control.
struct IndexedVectorRow {
    // Production only needs the remove response; the headless layout test reads
    // these rects to pin the columns. The test covers this exception.
    #[allow(dead_code)]
    index: egui::Rect,
    #[allow(dead_code)]
    fields: Vec<egui::Rect>,
    remove: Response,
}

/// Width of the right-aligned index column. The widest index is measured from
/// the same 10 pt face the label uses, with room for at least two digits so the
/// column does not resize as points are added or removed.
fn indexed_vector_index_width(ui: &Ui, rows: usize) -> f32 {
    let widest = format!("{}.", rows.max(99));
    ui.painter()
        .layout_no_wrap(widest, egui::FontId::proportional(10.0), ui.visuals().text_color())
        .size()
        .x
}

/// One inspector row for an indexed vector list: a fixed index column, `fields`
/// equal-width value cells, then the remove button on the padded content edge.
/// Callers add their own widgets through `add_field`; every value cell is handed
/// the same width so no field sizes itself from its text.
fn indexed_vector_row(
    ui: &mut Ui,
    index: usize,
    rows: usize,
    fields: usize,
    remove_hint: &str,
    mut add_field: impl FnMut(&mut Ui, usize, f32),
) -> IndexedVectorRow {
    let content_width = ui.available_width();
    let index_width = indexed_vector_index_width(ui, rows);
    // A remove button is square at the row height, leaving the rest of the
    // content width to the equal value cells.
    let remove_width = FIELD_ROW_HEIGHT;
    let field_width =
        ((content_width - index_width - remove_width - FIELD_COLUMN_GAP * (fields + 1) as f32)
            / fields.max(1) as f32)
            .max(1.0);
    let theme = crate::theme::get();
    let mut index_rect = egui::Rect::ZERO;
    let mut field_rects = Vec::with_capacity(fields);
    let mut remove = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = FIELD_COLUMN_GAP;
        ui.set_height(FIELD_ROW_HEIGHT);
        index_rect = ui
            .allocate_ui_with_layout(
                egui::vec2(index_width, FIELD_ROW_HEIGHT),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    ui.set_width(index_width);
                    ui.label(
                        egui::RichText::new(format!("{}.", index + 1))
                            .size(10.0)
                            .color(theme.with_alpha(theme.muted, 220)),
                    );
                },
            )
            .response
            .rect;
        for field in 0..fields {
            let (cell_rect, _) = ui.allocate_exact_size(
                egui::vec2(field_width, FIELD_ROW_HEIGHT),
                egui::Sense::hover(),
            );
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(cell_rect)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            child.set_clip_rect(child.clip_rect().intersect(cell_rect));
            child.spacing_mut().interact_size.y = FIELD_ROW_HEIGHT;
            add_field(&mut child, field, field_width);
            field_rects.push(cell_rect);
        }
        remove = Some(
            ui.allocate_ui_with_layout(
                egui::vec2(remove_width, FIELD_ROW_HEIGHT),
                egui::Layout::right_to_left(egui::Align::Center),
                |ui| {
                    ui.set_width(remove_width);
                    ui.small_button("×").on_hover_text(remove_hint)
                },
            )
            .inner,
        );
    });
    ui.add_space(FIELD_ROW_GAP);
    IndexedVectorRow {
        index: index_rect,
        fields: field_rects,
        remove: remove.expect("an indexed vector row always lays out its remove button"),
    }
}

/// Lay out one boolean row: the switch only needs its own width, so the label
/// gets the rest of the row minus the column gap. The switch is right-aligned
/// on the same edge as every other inspector control. Returns the label and
/// switch responses; `field_switch_row` exposes the switch response to callers.
/// `tooltip` replaces the label's default hover text when a row needs help text.
fn field_switch_row_layout(
    ui: &mut Ui,
    label: &str,
    value: &mut bool,
    tooltip: Option<&str>,
) -> (Response, Response) {
    let switch_width = crate::widgets::SWITCH_SIZE.x;
    let label_width = (ui.available_width() - switch_width - FIELD_COLUMN_GAP).max(0.0);
    let mut label_response = None;
    let mut switch_response = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = FIELD_COLUMN_GAP;
        ui.set_height(FIELD_ROW_HEIGHT);
        ui.allocate_ui_with_layout(
            egui::vec2(label_width, FIELD_ROW_HEIGHT),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_width(label_width);
                label_response = Some(
                    ui.add(egui::Label::new(label).truncate())
                        .on_hover_text(tooltip.unwrap_or(label)),
                );
            },
        );
        ui.allocate_ui_with_layout(
            egui::vec2(switch_width, FIELD_ROW_HEIGHT),
            egui::Layout::right_to_left(egui::Align::Center),
            |ui| {
                ui.set_width(switch_width);
                ui.spacing_mut().interact_size.y = FIELD_ROW_HEIGHT;
                switch_response = Some(crate::widgets::switch(ui, value));
            },
        );
    });
    ui.add_space(FIELD_ROW_GAP);
    (
        label_response.expect("a switch row always lays out its label"),
        switch_response.expect("a switch row always lays out its switch"),
    )
}

/// One boolean inspector row. See `field_switch_row_layout` for the geometry.
fn field_switch_row(ui: &mut Ui, label: &str, value: &mut bool, tooltip: Option<&str>) -> Response {
    field_switch_row_layout(ui, label, value, tooltip).1
}

fn draw_choice(
    ui: &mut Ui,
    key: &str,
    value: &mut String,
    choices: &[(String, String)],
    width: f32,
) -> bool {
    let selected = choices
        .iter()
        .find(|(candidate, _)| candidate.as_str() == value.as_str())
        .map(|(_, label)| label.clone())
        .unwrap_or_else(|| value.clone());
    let mut changed = false;
    crate::widgets::choice_dropdown(
        ui,
        format!("inspector-{key}"),
        selected,
        width,
        choices.len(),
        |ui| {
            for (candidate, label) in choices {
                if ui.selectable_value(value, candidate.clone(), label.as_str()).changed() {
                    changed = true;
                }
            }
        },
    );
    changed
}

fn clamp_number(value: &mut f64, min: Option<f64>, max: Option<f64>) -> bool {
    let mut changed = false;
    if let Some(min) = min {
        if *value < min {
            *value = min;
            changed = true;
        }
    }
    if let Some(max) = max {
        if *value > max {
            *value = max;
            changed = true;
        }
    }
    changed
}

fn draw_number(
    ui: &mut Ui,
    number: &mut f64,
    step: f64,
    min: Option<f64>,
    max: Option<f64>,
    kind: nodecraft_node_contract::NumberKind,
    id: egui::Id,
    stored_expression: Option<&str>,
    focus: bool,
) -> (bool, Option<Option<String>>) {
    let mut changed = false;
    let control_width = ui.available_width();
    ui.horizontal(|ui| {
        // Use the field's full control width, not the nested horizontal's
        // available width: the nested layout subtracts its own indent.
        ui.set_width(control_width);
        ui.spacing_mut().item_spacing.x = 4.0;
        let button_size = Vec2::new(24.0, FIELD_ROW_HEIGHT);
        let theme = crate::theme::get();
        let minus = ui_shape::button(
            ui,
            "-",
            button_size.x,
            button_size.y,
            theme.color(theme.control),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
            theme.color(theme.text),
        )
        .on_hover_text("Decrease");
        if minus.clicked() {
            *number -= step;
            clamp_number(number, min, max);
            changed = true;
        }
        // Keep the number entry centered in the remaining width. The DragValue
        // is a text entry first: clicking it types an exact number.
        let entry_width = (control_width - button_size.x * 2.0 - 8.0).max(40.0);
        let decimals = if step >= 1.0 {
            0
        } else if step >= 0.1 {
            1
        } else {
            2
        };
        let mut entry = ui.add_sized(
            [entry_width, button_size.y],
            crate::expression_input::number_drag(
                ui,
                number,
                kind,
                step,
                decimals,
                id,
                stored_expression,
            ),
        );
        crate::widgets::locked_number_drag(ui, &mut entry, number, step, decimals, min, max);
        crate::expression_input::remember_rect(id, entry.rect);
        if entry.changed() {
            clamp_number(number, min, max);
            changed = true;
        }
        if focus {
            ui.memory_mut(|memory| memory.request_focus(entry.id));
        }
        let plus = ui_shape::button(
            ui,
            "+",
            button_size.x,
            button_size.y,
            theme.color(theme.control),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
            theme.color(theme.text),
        )
        .on_hover_text("Increase");
        if plus.clicked() {
            *number += step;
            clamp_number(number, min, max);
            changed = true;
        }
    });
    (changed, crate::expression_input::take_expression_change(id))
}

pub fn node_title(node: &GraphNode) -> String {
    let metadata = nodecraft_node_contract::metadata(&node.node_type);
    if metadata
        .is_some_and(|metadata| metadata.icon_kind == nodecraft_node_contract::IconKind::Primitive)
    {
        let kind = node.values.get("primitiveType").and_then(Value::as_str).unwrap_or("box");
        return nodecraft_node_contract::primitive_label(kind)
            .map_or_else(|| title_case(kind), str::to_owned);
    }
    if node.node_type == "script"
        && let Some(name) = node.values.get("name").and_then(Value::as_str).map(str::trim)
        && !name.is_empty()
    {
        return name.to_owned();
    }
    if let Some(metadata) = metadata {
        return metadata.label.to_owned();
    }
    title_case(&node.node_type.replace(['_', '-'], " "))
}

fn title_case(text: &str) -> String {
    text.split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn node_badge(node: &GraphNode) -> String {
    nodecraft_node_contract::metadata(&node.node_type)
        .map_or("Node", |metadata| metadata.category)
        .to_owned()
}

fn section_title(node: &GraphNode) -> std::borrow::Cow<'static, str> {
    nodecraft_node_contract::metadata(&node.node_type)
        .map_or(std::borrow::Cow::Borrowed("VALUES"), |metadata| metadata.section_title())
}

fn node_description(node: &GraphNode) -> Option<String> {
    nodecraft_node_contract::description(&node.node_type, &node.values)
}

fn graph_port_count(node: &GraphNode, field: &str) -> usize {
    node.values.get(field).and_then(|value| value.as_array()).map_or(0, Vec::len)
}

fn graph_instance_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let mut name = node.values.get("name").and_then(Value::as_str).unwrap_or("Graph").to_owned();
    let definition = match node.values.get("definition").and_then(Value::as_str) {
        Some(id) => format!("Local · {id}"),
        None => node
            .values
            .get("external")
            .and_then(|external| external.get("path"))
            .and_then(Value::as_str)
            .map(|path| format!("External · {path}"))
            .unwrap_or_else(|| "Unresolved".to_owned()),
    };
    let inputs = node.values.get("inputs").and_then(Value::as_array).map_or(0, Vec::len);
    let outputs = node.values.get("outputs").and_then(Value::as_array).map_or(0, Vec::len);
    let is_local = node.values.get("definition").and_then(Value::as_str).is_some();
    field_row(ui, "Name", |ui, control_width| {
        if ui
            .add_sized(
                [control_width, FIELD_ROW_HEIGHT],
                egui::TextEdit::singleline(&mut name).hint_text("Graph name"),
            )
            .changed()
        {
            output.graph_name = Some(name.clone());
        }
    });
    field_row(ui, "Definition", |ui, _| {
        ui.label(definition);
    });
    if is_local || node.values.get("external").is_some() {
        let mut input_count = inputs as f64;
        let mut output_count = outputs as f64;
        let mut changed = false;
        field_row(ui, "Num inputs", |ui, _| {
            let (edited, _) = draw_number(
                ui,
                &mut input_count,
                1.0,
                Some(0.0),
                Some(nodecraft_session::groups::MAX_GRAPH_PORTS as f64),
                nodecraft_node_contract::NumberKind::Unitless,
                egui::Id::new(("graph-definition-inputs", &node.id)),
                None,
                false,
            );
            changed |= edited;
        });
        field_row(ui, "Num outputs", |ui, _| {
            let (edited, _) = draw_number(
                ui,
                &mut output_count,
                1.0,
                Some(0.0),
                Some(nodecraft_session::groups::MAX_GRAPH_PORTS as f64),
                nodecraft_node_contract::NumberKind::Unitless,
                egui::Id::new(("graph-definition-outputs", &node.id)),
                None,
                false,
            );
            changed |= edited;
        });
        if changed {
            output.definition_ports =
                Some((input_count.round() as usize, output_count.round() as usize));
        }
    } else {
        field_row(ui, "Inputs", |ui, _| {
            ui.label(inputs.to_string());
        });
        field_row(ui, "Outputs", |ui, _| {
            ui.label(outputs.to_string());
        });
    }
    ui.add_space(6.0);
    if ui_shape::button(
        ui,
        "Open graph",
        ui.available_width(),
        30.0,
        crate::theme::get().with_alpha(crate::theme::get().control, 220),
        egui::Stroke::new(1.0, crate::theme::get().with_alpha(crate::theme::get().border, 210)),
        crate::theme::get().color(crate::theme::get().text),
    )
    .clicked()
    {
        output.open_definition = true;
    }
    if !is_local
        && ui_shape::button(
            ui,
            "Make local",
            ui.available_width(),
            30.0,
            crate::theme::get().with_alpha(crate::theme::get().control, 220),
            egui::Stroke::new(1.0, crate::theme::get().with_alpha(crate::theme::get().border, 210)),
            crate::theme::get().color(crate::theme::get().text),
        )
        .clicked()
    {
        output.make_local = true;
    }
    if is_local
        && ui_shape::button(
            ui,
            "Make unique",
            ui.available_width(),
            30.0,
            crate::theme::get().with_alpha(crate::theme::get().control, 220),
            egui::Stroke::new(1.0, crate::theme::get().with_alpha(crate::theme::get().border, 210)),
            crate::theme::get().color(crate::theme::get().text),
        )
        .clicked()
    {
        output.make_unique = true;
    }
}

fn graph_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output, editable_ports: bool) {
    let mut name = node.values.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
    field_row(ui, "Name", |ui, control_width| {
        if ui
            .add_sized(
                [control_width, FIELD_ROW_HEIGHT],
                egui::TextEdit::singleline(&mut name).hint_text("Graph name"),
            )
            .changed()
        {
            output
                .changes
                .push(Change { field: "name".to_owned(), value: Value::String(name.clone()) });
        }
    });
    let inputs = graph_port_count(node, "inputs");
    let outputs = graph_port_count(node, "outputs");
    if !editable_ports {
        field_row(ui, "Num inputs", |ui, _| {
            ui.label(inputs.to_string());
        });
        field_row(ui, "Num outputs", |ui, _| {
            ui.label(outputs.to_string());
        });
        return;
    }
    let mut input_value = inputs as f64;
    let mut output_value = outputs as f64;
    let mut changed = false;
    field_row(ui, "Num inputs", |ui, _| {
        let (edited, _) = draw_number(
            ui,
            &mut input_value,
            1.0,
            Some(0.0),
            Some(nodecraft_session::groups::MAX_GRAPH_PORTS as f64),
            nodecraft_node_contract::NumberKind::Unitless,
            egui::Id::new(("graph-input-ports", &node.id)),
            None,
            false,
        );
        changed |= edited;
    });
    field_row(ui, "Num outputs", |ui, _| {
        let (edited, _) = draw_number(
            ui,
            &mut output_value,
            1.0,
            Some(0.0),
            Some(nodecraft_session::groups::MAX_GRAPH_PORTS as f64),
            nodecraft_node_contract::NumberKind::Unitless,
            egui::Id::new(("graph-output-ports", &node.id)),
            None,
            false,
        );
        changed |= edited;
    });
    if changed {
        output.graph_ports = Some((input_value.round() as usize, output_value.round() as usize));
    }
}

fn marker_ports(node: &GraphNode) -> Vec<String> {
    if let Some(ports) = node.values.get("ports").and_then(Value::as_array) {
        return ports.iter().filter_map(|port| port.as_str().map(str::to_owned)).collect();
    }
    node.values.get("port").and_then(Value::as_str).map(str::to_owned).into_iter().collect()
}

fn marker_interface_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output, editable: bool) {
    let ports = marker_ports(node);
    if !editable {
        field_row(ui, "Ports", |ui, _| {
            let text = if ports.is_empty() { "None".to_owned() } else { ports.join(", ") };
            ui.label(text);
        });
        return;
    }
    let is_input = node.node_type == "groupinput";
    let label = if is_input { "Num inputs" } else { "Num outputs" };
    let mut count = ports.len() as f64;
    let mut changed = false;
    field_row(ui, label, |ui, _| {
        let (edited, _) = draw_number(
            ui,
            &mut count,
            1.0,
            Some(0.0),
            Some(nodecraft_session::groups::MAX_GRAPH_PORTS as f64),
            nodecraft_node_contract::NumberKind::Unitless,
            egui::Id::new(("root-interface-ports", &node.id)),
            None,
            false,
        );
        changed |= edited;
    });
    if changed {
        let count = Some(count.round() as usize);
        output.root_interface_ports = Some(if is_input { (count, None) } else { (None, count) });
    }
}

fn section_label(ui: &mut Ui, text: &str) {
    let theme = crate::theme::get();
    ui.add_space(4.0);
    ui.label(
        egui::RichText::new(text).size(10.0).strong().color(theme.with_alpha(theme.muted, 220)),
    );
}

fn description(ui: &mut Ui, text: &str) {
    ui_shape::callout(ui, text);
}

/// Show an error for the selected node even when it is outside the viewed
/// target closure. The canvas glow says where; this says why.
fn linked_part_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let mut path = node.values.get("path").and_then(Value::as_str).unwrap_or_default().to_owned();
    ui.horizontal(|ui| {
        let button_width = 76.0;
        let path_width = (ui.available_width() - button_width - 8.0).max(80.0);
        if ui
            .add_sized(
                [path_width, 26.0],
                egui::TextEdit::singleline(&mut path).hint_text("Path to .nodecraft"),
            )
            .changed()
        {
            output
                .changes
                .push(Change { field: "path".to_owned(), value: Value::String(path.clone()) });
        }
        if ui.button("Choose…").clicked() {
            output.choose_linked_part = true;
        }
    });
    ui.add_space(6.0);
    let enabled = !path.is_empty();
    if ui.add_enabled(enabled, egui::Button::new("Open in new tab")).clicked() {
        output.open_linked_part = true;
    }
    description(
        ui,
        "Opens this .nodecraft document as an editable tab. Linked parts may themselves link further documents.",
    );
}

fn step_schema(ui: &Ui, path: &str) -> Option<String> {
    let id = egui::Id::new(("step-schema", path));
    if let Some(cached) = ui.ctx().data(|data| data.get_temp::<Option<String>>(id)) {
        return cached;
    }
    let schema = std::fs::read(path).ok().and_then(|bytes| nodecraft_step::read_schema(&bytes));
    ui.ctx().data_mut(|data| data.insert_temp(id, schema.clone()));
    schema
}

fn step_import_field(key: &str) -> &'static nodecraft_node_contract::NodeFieldSpec {
    nodecraft_node_contract::field_spec("stepimporter", &Value::Null, key)
        .unwrap_or_else(|| panic!("stepimporter.{key} is a contract field"))
}

/// The one rule for the path-dependent controls: an importer with no path has
/// nothing to point at, embed or watch, so those controls are disabled together.
fn import_controls_enabled(path: &str) -> bool {
    !path.is_empty()
}

const MONTHS: [&str; 12] =
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

fn human_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = 1024 * 1024;
    if bytes < KB {
        format!("{bytes} B")
    } else if bytes < MB {
        format!("{} KB", (bytes + KB / 2) / KB)
    } else {
        format!("{:.1} MB", bytes as f64 / MB as f64)
    }
}

/// The short date shown for an embedded copy, e.g. `16 Nov`. The stored value
/// is UTC ISO-8601; only its date part matters here. `None` keeps callers from
/// inventing a date for older records.
fn short_embedded_date(embedded_at: &str) -> Option<String> {
    let date = embedded_at.split('T').next()?;
    let mut parts = date.split('-');
    let _year = parts.next()?;
    let month: usize = parts.next()?.parse().ok()?;
    let day: u32 = parts.next()?.parse().ok()?;
    if !(1..=12).contains(&month) || day == 0 {
        return None;
    }
    Some(format!("{day} {}", MONTHS[month - 1]))
}

fn embedded_copy_status_text(copy: &nodecraft_engine::import_io::EmbeddedCopyStatus) -> String {
    let mut details = format!("{}, {}", copy.file_name, human_size(copy.byte_length));
    if let Some(date) = copy.embedded_at.as_deref().and_then(short_embedded_date) {
        details.push_str(&format!(", embedded {date}"));
    }
    format!("Original not found \u{2014} using embedded copy ({details})")
}

/// One inspector action button with the same geometry and colours as Choose….
fn import_action_button(ui: &mut Ui, label: &str, width: f32) -> Response {
    let theme = crate::theme::get();
    ui_shape::button(
        ui,
        label,
        width,
        26.0,
        theme.color(theme.control),
        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
        theme.color(theme.text),
    )
}

/// Draw the engine-status line directly under the path field, plus the actions
/// that make sense for it. This never stats or hashes a file itself.
fn import_status_fields(
    ui: &mut Ui,
    status: &nodecraft_engine::import_io::ImportStatus,
    output: &mut Output,
) {
    use nodecraft_engine::import_io::ImportStatus;
    let theme = crate::theme::get();
    match status {
        ImportStatus::Available { kind, path } => {
            let modifier = if *kind == nodecraft_engine::import_io::ImportSourceKind::Alternate {
                " (alternate path)"
            } else {
                ""
            };
            ui.label(
                egui::RichText::new(format!("{}{modifier}", path.display()))
                    .size(10.5)
                    .color(theme.color(theme.muted)),
            );
        }
        ImportStatus::Ingested { copy, .. } => {
            ui.label(
                egui::RichText::new(embedded_copy_status_text(copy))
                    .size(10.5)
                    .color(theme.color(theme.node_warning)),
            );
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if import_action_button(ui, nodecraft_node_contract::STEP_IMPORT_LOCATE_LABEL, 74.0)
                    .clicked()
                {
                    output.locate_import = true;
                }
                if import_action_button(
                    ui,
                    nodecraft_node_contract::STEP_IMPORT_SAVE_COPY_LABEL,
                    116.0,
                )
                .clicked()
                {
                    output.save_import_copy = true;
                }
            });
        }
        ImportStatus::Missing { path } => {
            ui.label(
                egui::RichText::new(format!("Original not found: {}", path.display()))
                    .size(10.5)
                    .color(theme.color(theme.node_error)),
            );
            if import_action_button(ui, nodecraft_node_contract::STEP_IMPORT_LOCATE_LABEL, 74.0)
                .clicked()
            {
                output.locate_import = true;
            }
        }
    }
}

fn step_import_fields(
    ui: &mut Ui,
    node: &GraphNode,
    output: &mut Output,
    document_directory: Option<&std::path::Path>,
    source_changed: bool,
    import_status: Option<&nodecraft_engine::import_io::ImportStatus>,
) {
    let theme = crate::theme::get();
    let mut path = node.values.get("path").and_then(Value::as_str).unwrap_or_default().to_owned();
    ui.horizontal(|ui| {
        let button_width = 76.0;
        let path_width = (ui.available_width() - button_width - 8.0).max(80.0);
        let changed = ui
            .add_sized(
                [path_width, 26.0],
                egui::TextEdit::singleline(&mut path)
                    .hint_text("Path to .step, .stp, .FCStd or .3dm"),
            )
            .changed();
        if changed {
            output
                .changes
                .push(Change { field: "path".to_owned(), value: Value::String(path.clone()) });
        }
        let button_colour = theme.color(theme.control);
        if ui_shape::button(
            ui,
            "Choose…",
            button_width,
            26.0,
            button_colour,
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
            theme.color(theme.text),
        )
        .clicked()
        {
            output.choose_file = true;
        }
    });
    // An unconfigured importer is neutral, not an error: point at the next
    // action in the same muted style as the other secondary source notes.
    if path.is_empty() {
        ui.label(
            egui::RichText::new("Choose a CAD file").size(10.5).color(theme.color(theme.muted)),
        );
    }
    // The path-dependent controls share one enabled rule: no path, no source to
    // point at, embed or watch. Heal stays available.
    let controls_enabled = import_controls_enabled(&path);
    if let Some(status) = import_status {
        import_status_fields(ui, status, output);
    }
    if !path.is_empty()
        && let Some(schema) = step_schema(ui, &path)
    {
        let protocol = nodecraft_step::application_protocol(&schema);
        ui.label(
            egui::RichText::new(format!("{protocol} · {schema}"))
                .size(11.0)
                .color(theme.color(theme.muted)),
        )
        .on_hover_text(
            "Supported: AP203/AP214/AP242 Part 21 B-rep import. \n\
             AP242 PMI/GD&T, tessellated geometry and STEP XML (Part 28) are not yet supported.",
        );
    }
    if source_changed {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("Source changed")
                    .size(11.0)
                    .color(theme.color(theme.node_warning)),
            );
            if ui_shape::button(
                ui,
                "Reload?",
                66.0,
                26.0,
                theme.color(theme.control),
                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
                theme.color(theme.text),
            )
            .clicked()
            {
                output.reload_source = true;
            }
        });
    }
    let path_mode = step_import_field("pathMode");
    let path_mode_choices: Vec<(String, String)> = match path_mode.kind {
        nodecraft_node_contract::FieldKind::Choice(choices) => choices
            .iter()
            .map(|(value, label)| ((*value).to_owned(), (*label).to_owned()))
            .collect(),
        _ => unreachable!("stepimporter.pathMode is a choice field"),
    };
    let mut mode = nodecraft_engine::import_io::path_mode(&node.values).to_owned();
    let mut selected_mode = None;
    ui.add_enabled_ui(controls_enabled, |ui| {
        field_row(ui, path_mode.label, |ui, control_width| {
            if draw_choice(ui, path_mode.key, &mut mode, &path_mode_choices, control_width) {
                selected_mode = Some(mode.clone());
            }
        });
    });
    if let Some(mode) = selected_mode
        && let Some((path, relative, warning)) =
            nodecraft_engine::import_io::switch_path_mode(&node.values, &mode, document_directory)
    {
        output
            .changes
            .push(Change { field: "pathMode".to_owned(), value: Value::String(mode.clone()) });
        output.changes.push(Change { field: "path".to_owned(), value: Value::String(path) });
        output.changes.push(Change {
            field: "relativePath".to_owned(),
            value: Value::String(relative.unwrap_or_default()),
        });
        output.changes.push(Change {
            field: "pathWarning".to_owned(),
            value: Value::String(warning.unwrap_or_default()),
        });
    }
    let mut ingest = nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "ingest")
        .unwrap_or(false);
    let ingest_changed = ui
        .add_enabled_ui(controls_enabled, |ui| {
            field_switch_row(
                ui,
                step_import_field("ingest").label,
                &mut ingest,
                Some("Save a copy of the CAD file inside this document, used if the original goes missing."),
            )
        })
        .inner
        .changed();
    if ingest_changed {
        output.changes.push(Change { field: "ingest".to_owned(), value: Value::Bool(ingest) });
    }
    let mut watch = nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "watch")
        .unwrap_or(false);
    let watch_tooltip = if ingest {
        "Re-import automatically when the CAD file changes on disk, and update the embedded copy."
    } else {
        "Re-import automatically when the CAD file changes on disk."
    };
    let watch_changed = ui
        .add_enabled_ui(controls_enabled, |ui| {
            field_switch_row(ui, step_import_field("watch").label, &mut watch, Some(watch_tooltip))
        })
        .inner
        .changed();
    if watch_changed {
        output.changes.push(Change { field: "watch".to_owned(), value: Value::Bool(watch) });
    }
    let mut heal =
        nodecraft_node_contract::resolve_bool("stepimporter", &node.values, "heal").unwrap_or(true);
    if field_switch_row(ui, "Heal imported B-rep", &mut heal, None).changed() {
        output.changes.push(Change { field: "heal".to_owned(), value: Value::Bool(heal) });
    }
}

fn convert_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let theme = crate::theme::get();
    let target_type =
        nodecraft_node_contract::resolve_choice("convert", &node.values, "targetType")
            .map(std::borrow::Cow::into_owned)
            .unwrap_or_default();
    let current_swizzle = nodecraft_node_contract::resolve_text("convert", &node.values, "swizzle")
        .map(std::borrow::Cow::into_owned)
        .unwrap_or_default();

    ui.add_space(4.0);
    ui.label(egui::RichText::new("Output Type").size(11.0).color(theme.color(theme.muted)));
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
        for (id, label) in
            [("float", "FLOAT"), ("int", "INT"), ("xy", "XY"), ("xyz", "XYZ"), ("xyzw", "XYZW")]
        {
            let selected = target_type == id;
            let fill = if selected {
                theme.color(theme.accent)
            } else {
                theme.with_alpha(theme.control, 220)
            };
            let text_col =
                if selected { theme.color(theme.control) } else { theme.color(theme.text) };
            let btn =
                egui::Button::new(egui::RichText::new(label).size(10.5).strong().color(text_col))
                    .fill(fill)
                    .stroke(egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)))
                    .corner_radius(egui::CornerRadius::same(6));
            if ui.add(btn).clicked() && !selected {
                output
                    .changes
                    .push(Change { field: "targetType".into(), value: Value::String(id.into()) });
                let default_swiz = match id {
                    "xy" => "xy",
                    "xyz" => "xyz",
                    "xyzw" => "xyzw",
                    _ => "x",
                };
                output.changes.push(Change {
                    field: "swizzle".into(),
                    value: Value::String(default_swiz.into()),
                });
            }
        }
    });

    ui.add_space(8.0);
    ui.label(egui::RichText::new("Swizzle / Mapping").size(11.0).color(theme.color(theme.muted)));
    ui.add_space(3.0);
    let mut swiz_buf = current_swizzle.clone();
    let resp = ui.add(
        egui::TextEdit::singleline(&mut swiz_buf)
            .desired_width(ui.available_width())
            .hint_text("e.g. x, z, len, xzy, xxx, 00x, euler"),
    );
    if resp.changed() {
        output.changes.push(Change { field: "swizzle".into(), value: Value::String(swiz_buf) });
    }

    ui.add_space(6.0);
    let presets: &[&str] = match target_type.as_str() {
        "xy" => &["xy", "yx", "xz", "yz", "xx", "x0", "0x"],
        "xyz" => &["xyz", "xzy", "zyx", "xxx", "xy0", "x00", "0x0", "00x", "euler"],
        "xyzw" => &["xyzw", "xyz1", "xyz0", "xxxx", "euler"],
        _ => &["x", "y", "z", "w", "len"],
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
        for &preset in presets {
            let active = current_swizzle.eq_ignore_ascii_case(preset);
            let fill = if active {
                theme.with_alpha(theme.port_input, 230)
            } else {
                theme.with_alpha(theme.control, 190)
            };
            let text_col =
                if active { egui::Color32::from_rgb(18, 18, 22) } else { theme.color(theme.text) };
            let chip = egui::Button::new(
                egui::RichText::new(preset.to_ascii_uppercase())
                    .size(10.0)
                    .monospace()
                    .color(text_col),
            )
            .fill(fill)
            .stroke(egui::Stroke::new(0.8, theme.with_alpha(theme.border, 170)))
            .corner_radius(egui::CornerRadius::same(5));
            if ui.add(chip).clicked() {
                output
                    .changes
                    .push(Change { field: "swizzle".into(), value: Value::String(preset.into()) });
            }
        }
    });

    ui.add_space(6.0);
    let summary = format!(
        "Swizzle '{}' -> {}",
        current_swizzle.to_ascii_uppercase(),
        target_type.to_ascii_uppercase()
    );
    ui.label(egui::RichText::new(summary).size(10.5).color(theme.color(theme.muted)));
}

fn parameters_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let theme = crate::theme::get();
    let mut entries = node
        .values
        .get("entries")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_else(nodecraft_engine::data_eval::default_parameters_entries);
    let mut meta = node.values.get("meta").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut ports = nodecraft_engine::data_eval::parameters_output_ports(&node.values);
    let mut dirty = false;
    let mut meta_dirty = false;

    let mut source =
        node.values.get("source").and_then(Value::as_str).unwrap_or_default().to_owned();
    if !source.is_empty() {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("JSON:").size(11.0).color(theme.with_alpha(theme.muted, 220)),
            );
            let file_name = std::path::Path::new(&source)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&source);
            ui.label(egui::RichText::new(file_name).size(11.0).color(theme.color(theme.accent)));
            if ui.small_button("×").on_hover_text("Detach external JSON file").clicked() {
                source.clear();
                output.changes.push(Change {
                    field: "source".to_owned(),
                    value: Value::String(String::new()),
                });
            }
        });
        ui.add_space(4.0);
    }

    ui.scope(|ui| {
        let cr = egui::CornerRadius::same(6);
        let visuals = ui.visuals_mut();
        visuals.widgets.noninteractive.corner_radius = cr;
        visuals.widgets.inactive.corner_radius = cr;
        visuals.widgets.hovered.corner_radius = cr;
        visuals.widgets.active.corner_radius = cr;
        visuals.widgets.open.corner_radius = cr;

        let search_id = egui::Id::new(("parameters-search", &node.id));
        let mut query: String = ui.ctx().data(|d| d.get_temp(search_id)).unwrap_or_default();
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let clear_w = if query.is_empty() { 0.0 } else { 22.0 + 6.0 };
            let search_w = (ui.available_width() - clear_w).max(60.0);
            ui.add_sized(
                [search_w, FIELD_ROW_HEIGHT],
                egui::TextEdit::singleline(&mut query).hint_text("Search parameters…"),
            );
            if !query.is_empty() {
                let (rect, resp) = ui
                    .allocate_exact_size(egui::vec2(22.0, FIELD_ROW_HEIGHT), egui::Sense::click());
                if resp.hovered() {
                    ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                }
                ui.painter().rect(
                    rect,
                    cr,
                    theme.with_alpha(theme.control, if resp.hovered() { 235 } else { 180 }),
                    egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                    egui::StrokeKind::Inside,
                );
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "×",
                    egui::FontId::proportional(13.0),
                    theme.color(if resp.hovered() { theme.text } else { theme.muted }),
                );
                if resp.on_hover_text("Clear search").clicked() {
                    query.clear();
                }
            }
        });
        ui.ctx().data_mut(|d| d.insert_temp(search_id, query.clone()));
        ui.add_space(6.0);
        let needle = query.trim().to_ascii_lowercase();

        let mut remove_index: Option<usize> = None;
        let mut rename: Option<(usize, String)> = None;

        for (idx, key) in ports.iter().enumerate() {
            if !needle.is_empty() && !key.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            let Some(val) = entries.get_mut(key) else {
                continue;
            };
            let key_meta = meta.get(key).and_then(Value::as_object);
            let stored_kind = key_meta
                .and_then(|m| m.get("kind").or_else(|| m.get("type")))
                .and_then(Value::as_str);
            let param_kind = match stored_kind {
                Some("int") => "int",
                Some("xy") => "xy",
                Some("xyz") => "xyz",
                Some("xyzw") => "xyzw",
                Some("float") => "float",
                _ => match val {
                    Value::Array(arr) if arr.iter().all(Value::is_number) => match arr.len() {
                        2 => "xy",
                        3 => "xyz",
                        4 => "xyzw",
                        _ => "float",
                    },
                    _ => "float",
                },
            };
            let is_int = param_kind == "int";
            let is_vec = matches!(param_kind, "xy" | "xyz" | "xyzw");
            let is_number = matches!(val, Value::Number(_)) && !is_vec;
            let is_numeric_kind = is_number || is_vec;
            let min_bound = key_meta.and_then(|m| m.get("min")).and_then(Value::as_f64);
            let max_bound = key_meta.and_then(|m| m.get("max")).and_then(Value::as_f64);
            let default_bound = key_meta.and_then(|m| m.get("default")).and_then(Value::as_f64);

            let open_id = egui::Id::new(("param-meta-open", &node.id, key));
            let mut expanded: bool = ui.ctx().data(|d| d.get_temp(open_id)).unwrap_or(false);

            ui.push_id(("param-row", &node.id, idx), |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let avail = ui.available_width();
                    let chev_w = 24.0;
                    let inner = (avail - chev_w - 12.0).max(120.0);
                    let key_w = (inner * 0.44).clamp(64.0, 120.0);
                    let val_w = (inner - key_w).max(60.0);

                    let mut key_buf = key.clone();
                    let key_resp = ui.add_sized(
                        [key_w, FIELD_ROW_HEIGHT],
                        egui::TextEdit::singleline(&mut key_buf).hint_text("name"),
                    );
                    if key_resp.changed() {
                        let trimmed = key_buf.trim().to_owned();
                        if !trimmed.is_empty()
                            && trimmed != *key
                            && !ports.iter().any(|existing| existing == &trimmed)
                        {
                            rename = Some((idx, trimmed));
                        }
                    }

                    if is_vec {
                        let badge = match param_kind {
                            "xy" => "XY",
                            "xyz" => "XYZ",
                            _ => "XYZW",
                        };
                        let (badge_rect, _) = ui.allocate_exact_size(
                            egui::vec2(val_w, FIELD_ROW_HEIGHT),
                            egui::Sense::hover(),
                        );
                        ui.painter().text(
                            egui::pos2(badge_rect.right() - 4.0, badge_rect.center().y),
                            egui::Align2::RIGHT_CENTER,
                            badge,
                            egui::FontId::proportional(10.5),
                            theme.color(theme.muted),
                        );
                    } else {
                        match &mut *val {
                            Value::Number(num) => {
                                let mut v = num.as_f64().unwrap_or(0.0);
                                let step = if is_int { 1.0 } else { 0.5 };
                                let decimals = if is_int { 0 } else { 3 };
                                let mut dv = egui::DragValue::new(&mut v).speed(step);
                                if is_int {
                                    dv = dv.max_decimals(0);
                                }
                                if min_bound.is_some() || max_bound.is_some() {
                                    dv = dv.range(
                                        min_bound.unwrap_or(f64::NEG_INFINITY)
                                            ..=max_bound.unwrap_or(f64::INFINITY),
                                    );
                                }
                                let mut resp = ui.add_sized([val_w, FIELD_ROW_HEIGHT], dv);
                                crate::widgets::locked_number_drag(
                                    ui, &mut resp, &mut v, step, decimals, min_bound, max_bound,
                                );
                                if resp.changed() {
                                    if let Some(lo) = min_bound {
                                        v = v.max(lo);
                                    }
                                    if let Some(hi) = max_bound {
                                        v = v.min(hi);
                                    }
                                    *val = if is_int {
                                        serde_json::json!(v.round() as i64)
                                    } else {
                                        serde_json::json!(v)
                                    };
                                    dirty = true;
                                }
                            }
                            Value::Bool(flag) => {
                                if crate::widgets::switch(ui, flag).changed() {
                                    dirty = true;
                                }
                            }
                            other => {
                                let mut text = match other {
                                    Value::String(s) => s.clone(),
                                    _ => other.to_string(),
                                };
                                let resp = ui.add_sized(
                                    [val_w, FIELD_ROW_HEIGHT],
                                    egui::TextEdit::singleline(&mut text),
                                );
                                if resp.changed() {
                                    *other = serde_json::from_str::<Value>(text.trim())
                                        .unwrap_or_else(|_| Value::String(text));
                                    dirty = true;
                                }
                            }
                        }
                    }

                    // Flippy vector chevron on the right
                    let (chev_rect, chev_resp) = ui.allocate_exact_size(
                        egui::vec2(chev_w, FIELD_ROW_HEIGHT),
                        egui::Sense::click(),
                    );
                    if chev_resp.hovered() {
                        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                    }
                    let bg_alpha = if expanded || chev_resp.hovered() { 230 } else { 170 };
                    ui.painter().rect(
                        chev_rect,
                        cr,
                        theme.with_alpha(theme.control, bg_alpha),
                        egui::Stroke::new(1.0, theme.with_alpha(theme.border, 160)),
                        egui::StrokeKind::Inside,
                    );
                    let c = chev_rect.center();
                    let stroke = egui::Stroke::new(
                        1.5,
                        if expanded || chev_resp.hovered() {
                            theme.color(theme.text)
                        } else {
                            theme.with_alpha(theme.muted, 210)
                        },
                    );
                    if expanded {
                        // Downward chevron (v)
                        ui.painter().line_segment(
                            [egui::pos2(c.x - 4.0, c.y - 2.0), egui::pos2(c.x, c.y + 2.5)],
                            stroke,
                        );
                        ui.painter().line_segment(
                            [egui::pos2(c.x, c.y + 2.5), egui::pos2(c.x + 4.0, c.y - 2.0)],
                            stroke,
                        );
                    } else {
                        // Rightward chevron (>)
                        ui.painter().line_segment(
                            [egui::pos2(c.x - 2.0, c.y - 4.0), egui::pos2(c.x + 2.5, c.y)],
                            stroke,
                        );
                        ui.painter().line_segment(
                            [egui::pos2(c.x + 2.5, c.y), egui::pos2(c.x - 2.0, c.y + 4.0)],
                            stroke,
                        );
                    }
                    if chev_resp
                        .on_hover_text("Parameter settings (type, default, min, max, remove)")
                        .clicked()
                    {
                        expanded = !expanded;
                        ui.ctx().data_mut(|d| d.insert_temp(open_id, expanded));
                    }
                });

                if is_vec {
                    let count = match param_kind {
                        "xy" => 2,
                        "xyz" => 3,
                        _ => 4,
                    };
                    let mut comps = [0.0_f64; 4];
                    if count == 4 {
                        comps[3] = 1.0;
                    }
                    if let Value::Array(arr) = val {
                        for (i, slot) in comps.iter_mut().take(count).enumerate() {
                            if let Some(v) = arr.get(i).and_then(Value::as_f64) {
                                *slot = v;
                            }
                        }
                    } else if let Some(v) = val.as_f64() {
                        comps[0] = v;
                    }
                    let axis_colors = [
                        egui::Color32::from_rgb(235, 110, 110),
                        egui::Color32::from_rgb(120, 210, 125),
                        egui::Color32::from_rgb(110, 165, 240),
                        egui::Color32::from_rgb(195, 135, 235),
                    ];
                    let labels = ["X", "Y", "Z", "W"];
                    let mut vec_changed = false;
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        let avail = ui.available_width();
                        let per_w = ((avail - (count as f32) * 14.0) / count as f32).max(26.0);
                        for i in 0..count {
                            ui.label(
                                egui::RichText::new(labels[i])
                                    .size(10.0)
                                    .strong()
                                    .color(axis_colors[i]),
                            );
                            let mut dv = egui::DragValue::new(&mut comps[i])
                                .speed(if count == 4 { 0.05 } else { 0.5 })
                                .max_decimals(3);
                            if min_bound.is_some() || max_bound.is_some() {
                                dv = dv.range(
                                    min_bound.unwrap_or(f64::NEG_INFINITY)
                                        ..=max_bound.unwrap_or(f64::INFINITY),
                                );
                            }
                            if ui.add_sized([per_w, 22.0], dv).changed() {
                                if let Some(lo) = min_bound {
                                    comps[i] = comps[i].max(lo);
                                }
                                if let Some(hi) = max_bound {
                                    comps[i] = comps[i].min(hi);
                                }
                                vec_changed = true;
                            }
                        }
                    });
                    if vec_changed {
                        *val = serde_json::json!(&comps[..count]);
                        dirty = true;
                    }
                }

                if expanded {
                    ui.add_space(4.0);
                    egui::Frame::NONE
                        .fill(theme.with_alpha(theme.window, 150))
                        .stroke(egui::Stroke::new(1.0, theme.with_alpha(theme.border, 130)))
                        .corner_radius(cr)
                        .inner_margin(egui::Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width((ui.available_width()).max(100.0));
                            let mut entry_meta = meta
                                .get(key)
                                .and_then(Value::as_object)
                                .cloned()
                                .unwrap_or_default();
                            let mut changed_here = false;

                            // Top row: Data Type selector (Float / Int / XY / XYZ / XYZW) + Remove × on the right
                            let label_w = 50.0;
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                if is_numeric_kind {
                                    ui.add_sized(
                                        [label_w, 22.0],
                                        egui::Label::new(
                                            egui::RichText::new("Type")
                                                .size(11.0)
                                                .color(theme.color(theme.muted)),
                                        ),
                                    );
                                    let mut next_kind = param_kind.to_owned();
                                    let type_choices = [
                                        ("float".to_owned(), "Float".to_owned()),
                                        ("int".to_owned(), "Int".to_owned()),
                                        ("xy".to_owned(), "XY (Vec2)".to_owned()),
                                        ("xyz".to_owned(), "XYZ (Vec3)".to_owned()),
                                        ("xyzw".to_owned(), "XYZW (Quat)".to_owned()),
                                    ];
                                    let choice_w = (ui.available_width() - 32.0).max(80.0);
                                    if draw_choice(
                                        ui,
                                        &format!("param-kind-{}-{key}", node.id),
                                        &mut next_kind,
                                        &type_choices,
                                        choice_w,
                                    ) && next_kind != param_kind
                                    {
                                        let mut cur = [0.0_f64; 4];
                                        cur[3] = 1.0;
                                        match val {
                                            Value::Number(n) => {
                                                cur[0] = n.as_f64().unwrap_or(0.0);
                                            }
                                            Value::Array(arr) => {
                                                for (i, slot) in cur.iter_mut().enumerate() {
                                                    if let Some(v) =
                                                        arr.get(i).and_then(Value::as_f64)
                                                    {
                                                        *slot = v;
                                                    }
                                                }
                                            }
                                            _ => {}
                                        }
                                        *val = match next_kind.as_str() {
                                            "int" => serde_json::json!(cur[0].round() as i64),
                                            "xy" => serde_json::json!([cur[0], cur[1]]),
                                            "xyz" => serde_json::json!([cur[0], cur[1], cur[2]]),
                                            "xyzw" => {
                                                serde_json::json!([cur[0], cur[1], cur[2], cur[3]])
                                            }
                                            _ => serde_json::json!(cur[0]),
                                        };
                                        entry_meta
                                            .insert("kind".to_owned(), Value::String(next_kind));
                                        dirty = true;
                                        changed_here = true;
                                    }
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let (del_rect, del_resp) = ui.allocate_exact_size(
                                            egui::vec2(22.0, 22.0),
                                            egui::Sense::click(),
                                        );
                                        if del_resp.hovered() {
                                            ui.ctx()
                                                .set_cursor_icon(egui::CursorIcon::PointingHand);
                                        }
                                        let danger = egui::Color32::from_rgb(245, 132, 122);
                                        let fill = if del_resp.hovered() {
                                            egui::Color32::from_rgba_unmultiplied(80, 28, 26, 170)
                                        } else {
                                            theme.with_alpha(theme.control, 180)
                                        };
                                        let stroke_col = if del_resp.hovered() {
                                            egui::Color32::from_rgba_unmultiplied(
                                                245, 132, 122, 180,
                                            )
                                        } else {
                                            theme.with_alpha(theme.border, 160)
                                        };
                                        ui.painter().rect(
                                            del_rect,
                                            cr,
                                            fill,
                                            egui::Stroke::new(1.0, stroke_col),
                                            egui::StrokeKind::Inside,
                                        );
                                        ui.painter().text(
                                            del_rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            "×",
                                            egui::FontId::proportional(13.0),
                                            if del_resp.hovered() {
                                                danger
                                            } else {
                                                theme.color(theme.muted)
                                            },
                                        );
                                        if del_resp.on_hover_text("Remove parameter").clicked() {
                                            remove_index = Some(idx);
                                        }
                                    },
                                );
                            });

                            if is_numeric_kind {
                                // Default, Min, Max — each on its own line
                                let bound_rows: &[(&str, &str, Option<f64>)] = if is_vec {
                                    &[("Min", "min", min_bound), ("Max", "max", max_bound)]
                                } else {
                                    &[
                                        ("Default", "default", default_bound),
                                        ("Min", "min", min_bound),
                                        ("Max", "max", max_bound),
                                    ]
                                };
                                for &(label, meta_key, current) in bound_rows {
                                    ui.add_space(5.0);
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        ui.add_sized(
                                            [label_w, 22.0],
                                            egui::Label::new(
                                                egui::RichText::new(label)
                                                    .size(11.0)
                                                    .color(theme.color(theme.muted)),
                                            ),
                                        );
                                        let field_w = ui.available_width().max(60.0);
                                        let buf_id =
                                            egui::Id::new(("param-bound", &node.id, key, meta_key));
                                        let mut text: String = ui
                                            .ctx()
                                            .data(|d| d.get_temp(buf_id))
                                            .unwrap_or_else(|| {
                                                current.map(|v| format!("{v}")).unwrap_or_default()
                                            });
                                        let resp = ui.add_sized(
                                            [field_w, 22.0],
                                            egui::TextEdit::singleline(&mut text).hint_text("none"),
                                        );
                                        if resp.changed() {
                                            let trimmed = text.trim();
                                            if trimmed.is_empty() {
                                                entry_meta.remove(meta_key);
                                                changed_here = true;
                                            } else if let Ok(parsed) = trimmed.parse::<f64>()
                                                && parsed.is_finite()
                                            {
                                                let stored = if meta_key == "default" && is_int {
                                                    serde_json::json!(parsed.round() as i64)
                                                } else {
                                                    serde_json::json!(parsed)
                                                };
                                                entry_meta.insert(meta_key.to_owned(), stored);
                                                if meta_key != "default"
                                                    && let Some(v) = val.as_f64()
                                                {
                                                    let clamped = if meta_key == "min" {
                                                        v.max(parsed)
                                                    } else {
                                                        v.min(parsed)
                                                    };
                                                    if (clamped - v).abs() > 1e-12 {
                                                        *val = if is_int {
                                                            serde_json::json!(
                                                                clamped.round() as i64
                                                            )
                                                        } else {
                                                            serde_json::json!(clamped)
                                                        };
                                                        dirty = true;
                                                    }
                                                }
                                                changed_here = true;
                                            }
                                            ui.ctx().data_mut(|d| d.insert_temp(buf_id, text));
                                        } else if !resp.has_focus() {
                                            ui.ctx().data_mut(|d| {
                                                d.insert_temp(
                                                    buf_id,
                                                    current
                                                        .map(|v| format!("{v}"))
                                                        .unwrap_or_default(),
                                                );
                                            });
                                        }
                                    });
                                }
                            }

                            if changed_here {
                                if entry_meta.is_empty() {
                                    meta.remove(key);
                                } else {
                                    meta.insert(key.clone(), Value::Object(entry_meta));
                                }
                                meta_dirty = true;
                            }
                        });
                }
            });
            ui.add_space(4.0);
        }

        if let Some((idx, new_key)) = rename {
            let old_key = ports[idx].clone();
            if let Some(val) = entries.remove(&old_key) {
                entries.insert(new_key.clone(), val);
                if let Some(m) = meta.remove(&old_key) {
                    meta.insert(new_key.clone(), m);
                    meta_dirty = true;
                }
                ports[idx] = new_key;
                dirty = true;
            }
        }
        if let Some(idx) = remove_index {
            let removed = ports.remove(idx);
            entries.remove(&removed);
            if meta.remove(&removed).is_some() {
                meta_dirty = true;
            }
            dirty = true;
        }
    });

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let btn_w = ((ui.available_width() - 6.0) * 0.5).max(70.0);
        if ui_shape::button(
            ui,
            "+ Add",
            btn_w,
            28.0,
            theme.with_alpha(theme.control, 220),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
            theme.color(theme.text),
        )
        .clicked()
        {
            let mut n = ports.len() + 1;
            let mut key = format!("param_{n}");
            while entries.contains_key(&key) {
                n += 1;
                key = format!("param_{n}");
            }
            entries.insert(key.clone(), serde_json::json!(0.0));
            ports.push(key);
            dirty = true;
        }
        if ui_shape::button(
            ui,
            "Load JSON…",
            btn_w,
            28.0,
            theme.with_alpha(theme.control, 220),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 200)),
            theme.color(theme.text),
        )
        .clicked()
            && let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).pick_file()
            && let Ok(text) = std::fs::read_to_string(&path)
            && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&text)
        {
            let mut next_ports: Vec<String> = map.keys().cloned().collect();
            next_ports.sort();
            entries = map;
            ports = next_ports;
            output.changes.push(Change {
                field: "source".to_owned(),
                value: Value::String(path.display().to_string()),
            });
            dirty = true;
        }
    });

    if dirty {
        output.changes.push(Change { field: "entries".to_owned(), value: Value::Object(entries) });
        output
            .changes
            .push(Change { field: "outputs".to_owned(), value: serde_json::json!(ports) });
    }
    if meta_dirty {
        output.changes.push(Change { field: "meta".to_owned(), value: Value::Object(meta) });
    }
}

fn export_fields(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let theme = crate::theme::get();
    let mut name =
        node.values.get("fileName").and_then(Value::as_str).unwrap_or("model").to_owned();
    let mut directory =
        node.values.get("directory").and_then(Value::as_str).unwrap_or_default().to_owned();
    let mut overwrite = node.values.get("overwrite").and_then(Value::as_bool).unwrap_or(false);
    field_row(ui, "File name", |ui, control_width| {
        if ui
            .add_sized(
                [control_width, FIELD_ROW_HEIGHT],
                egui::TextEdit::singleline(&mut name).hint_text("model"),
            )
            .changed()
        {
            output
                .changes
                .push(Change { field: "fileName".to_owned(), value: Value::String(name.clone()) });
        }
    });

    field_row(ui, "Directory", |ui, control_width| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let button_width = 76.0;
            let path_width = (control_width - button_width - 6.0).max(60.0);
            if ui
                .add_sized(
                    [path_width, FIELD_ROW_HEIGHT],
                    egui::TextEdit::singleline(&mut directory).hint_text("STEP output folder"),
                )
                .changed()
            {
                output.changes.push(Change {
                    field: "directory".to_owned(),
                    value: Value::String(directory.clone()),
                });
            }
            if ui_shape::button(
                ui,
                "Choose…",
                button_width,
                FIELD_ROW_HEIGHT,
                theme.color(theme.control),
                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 190)),
                theme.color(theme.text),
            )
            .clicked()
            {
                output.choose_directory = true;
            }
        });
    });

    if field_switch_row(ui, "Overwrite", &mut overwrite, None).changed() {
        output
            .changes
            .push(Change { field: "overwrite".to_owned(), value: Value::Bool(overwrite) });
    }
    let _ = theme;
}

fn action_buttons(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let theme = crate::theme::get();
    if nodecraft_session::groups::is_graph_interface_node(node) {
        ui.add_space(10.0);
        ui.label(
            egui::RichText::new("Graph interface nodes are structural and cannot be deleted.")
                .size(11.0)
                .color(theme.with_alpha(theme.muted, 220)),
        );
        return;
    }
    ui.add_space(12.0);
    let width = ui.available_width();
    if nodecraft_node_contract::supports_suppress(&node.node_type) {
        let suppress_label = if node.suppressed { "Unsuppress node" } else { "Suppress node" };
        if ui_shape::button(
            ui,
            suppress_label,
            width,
            30.0,
            theme.with_alpha(theme.control, 220),
            egui::Stroke::new(1.0, theme.with_alpha(theme.border, 210)),
            theme.color(theme.text),
        )
        .clicked()
        {
            output.toggle_suppressed = true;
        }
        ui.add_space(6.0);
    }
    if delete_button(ui, "Delete node") {
        output.delete = true;
    }
}

fn delete_button(ui: &mut Ui, label: &str) -> bool {
    let danger = egui::Color32::from_rgb(245, 132, 122);
    let width = ui.available_width();
    ui_shape::button(
        ui,
        label,
        width,
        30.0,
        egui::Color32::from_rgba_unmultiplied(80, 28, 26, 120),
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(245, 132, 122, 170)),
        danger,
    )
    .clicked()
}

/// Settings of a selected canvas note. Returns true when it should be deleted.
pub fn canvas_note(ui: &mut Ui, note: &mut nodecraft_session::CanvasNote) -> bool {
    use nodecraft_session::NoteTextSize;
    let choices = NoteTextSize::ALL.map(|size| (size.label().to_owned(), size.label().to_owned()));
    let mut chosen = note.text_size.label().to_owned();
    field_row(ui, "Text size", |ui, control_width| {
        if draw_choice(ui, "note-text-size", &mut chosen, &choices, control_width)
            && let Some(size) = NoteTextSize::ALL.into_iter().find(|size| size.label() == chosen)
        {
            note.text_size = size;
        }
    });
    field_switch_row(ui, "Collapsed", &mut note.collapsed, Some("Show only the note's title"));
    ui.add_space(12.0);
    delete_button(ui, "Delete note")
}

fn script_name_field(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let mut name = node.values.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
    field_row(ui, "Name", |ui, control_width| {
        if ui
            .add_sized(
                [control_width, FIELD_ROW_HEIGHT],
                egui::TextEdit::singleline(&mut name).hint_text("Script name"),
            )
            .changed()
        {
            output
                .changes
                .push(Change { field: "name".to_owned(), value: Value::String(name.clone()) });
        }
    });
}

fn script_language_field(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    let current = node
        .values
        .get("language")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE);
    let theme = crate::theme::get();
    field_row(ui, "Language", |ui, control_width| {
        let half = ((control_width - 4.0) * 0.5).max(36.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            for (id, label) in [("rhai", "Rhai"), ("partdown", "PartDown")] {
                let selected = current == id;
                let fill =
                    if selected { theme.color(theme.accent) } else { theme.color(theme.panel) };
                let text_color = if selected {
                    egui::Color32::from_rgb(16, 18, 22)
                } else {
                    theme.color(theme.text)
                };
                let btn = egui::Button::new(
                    egui::RichText::new(label).size(11.5).strong().color(text_color),
                )
                .fill(fill)
                .stroke(egui::Stroke::new(
                    1.0,
                    if selected { theme.color(theme.accent) } else { theme.color(theme.border) },
                ))
                .corner_radius(5.0)
                .min_size(egui::vec2(half, FIELD_ROW_HEIGHT));
                if ui.add(btn).clicked() && !selected {
                    output.changes.push(Change {
                        field: "language".to_owned(),
                        value: Value::String(id.to_owned()),
                    });
                    let existing_code =
                        node.values.get("code").and_then(Value::as_str).unwrap_or("");
                    let is_default_or_empty = existing_code.trim().is_empty()
                        || existing_code == nodecraft_node_contract::DEFAULT_SCRIPT_CODE
                        || existing_code
                            == nodecraft_engine::script_partdown::DEFAULT_PARTDOWN_CODE;
                    if is_default_or_empty {
                        let next_code = if id == "partdown" {
                            nodecraft_engine::script_partdown::DEFAULT_PARTDOWN_CODE
                        } else {
                            nodecraft_node_contract::DEFAULT_SCRIPT_CODE
                        };
                        output.changes.push(Change {
                            field: "code".to_owned(),
                            value: Value::String(next_code.to_owned()),
                        });
                    }
                }
            }
        });
    });
}

/// The loaded STEP file's display name, without its extension.
fn step_file_name(node: &GraphNode) -> Option<String> {
    let path = node.values.get("path").and_then(Value::as_str)?;
    let name = std::path::Path::new(path).file_stem()?.to_str()?;
    (!name.is_empty()).then(|| name.to_owned())
}

/// Draw the generated inspector for one node and return field and action changes.
pub fn show(
    ui: &mut Ui,
    node: &GraphNode,
    sections: &[String],
    active_selection: Option<&str>,
    sketch_editing: bool,
    form_editing: bool,
    editable_ports: bool,
    editable_root_ports: bool,
    document_directory: Option<&std::path::Path>,
    source_changed: bool,
    import_status: Option<&nodecraft_engine::import_io::ImportStatus>,
    focus_field: Option<&str>,
    wired_inputs: &std::collections::HashMap<String, String>,
) -> Output {
    let mut output = Output::default();
    if node.node_type == "stepimporter" {
        if let Some(name) = step_file_name(node) {
            let theme = crate::theme::get();
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(format!("File name: {name}"))
                    .size(12.0)
                    .strong()
                    .color(theme.color(theme.text)),
            );
        }
        section_label(ui, &section_title(node));
        step_import_fields(
            ui,
            node,
            &mut output,
            document_directory,
            source_changed,
            import_status,
        );
    } else if node.node_type == "linkedpart" {
        section_label(ui, &section_title(node));
        linked_part_fields(ui, node, &mut output);
    } else if node.node_type == "exporter" {
        section_label(ui, &section_title(node));
        export_fields(ui, node, &mut output);
    } else if node.node_type == "group" {
        section_label(ui, &section_title(node));
        graph_fields(ui, node, &mut output, editable_ports);
    } else if node.node_type == "graph" {
        section_label(ui, &section_title(node));
        graph_instance_fields(ui, node, &mut output);
    } else if node.node_type == "parameters" {
        section_label(ui, &section_title(node));
        parameters_fields(ui, node, &mut output);
    } else if node.node_type == "convert" {
        section_label(ui, &section_title(node));
        convert_fields(ui, node, &mut output);
    } else if matches!(node.node_type.as_str(), "groupinput" | "groupoutput") {
        section_label(ui, &section_title(node));
        marker_interface_fields(ui, node, &mut output, editable_root_ports);
    } else {
        let specs = known_specs(node);
        section_label(ui, &section_title(node));
        if node.node_type == "sketch" {
            let theme = crate::theme::get();
            ui.add_space(6.0);
            let label = if sketch_editing { "Finish Sketch" } else { "Edit Sketch" };
            if ui_shape::button(
                ui,
                label,
                ui.available_width(),
                30.0,
                if sketch_editing {
                    theme.color(theme.accent)
                } else {
                    theme.with_alpha(theme.control, 220)
                },
                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 210)),
                if sketch_editing { theme.color(theme.control) } else { theme.color(theme.text) },
            )
            .clicked()
            {
                output.toggle_sketch_edit = true;
            }
            ui.add_space(8.0);
        }
        if node.node_type == "form" {
            let theme = crate::theme::get();
            ui.add_space(6.0);
            let label = if form_editing { "Finish Form" } else { "Edit Form" };
            if ui_shape::button(
                ui,
                label,
                ui.available_width(),
                30.0,
                if form_editing {
                    theme.color(theme.accent)
                } else {
                    theme.with_alpha(theme.control, 220)
                },
                egui::Stroke::new(1.0, theme.with_alpha(theme.border, 210)),
                if form_editing { theme.color(theme.control) } else { theme.color(theme.text) },
            )
            .clicked()
            {
                output.toggle_form_edit = true;
            }
            ui.add_space(8.0);
        }
        if node.node_type == "spline" {
            let _ = spline_points(ui, node, &mut output);
            ui.add_space(6.0);
        }
        // Two sections make the same loft either way round.
        if node.node_type == "loft" && sections.len() > 2 {
            loft_sections(ui, sections, &mut output);
            ui.add_space(6.0);
        }
        if node.node_type == "look" {
            look_color(ui, node, &mut output);
            ui.add_space(6.0);
        }
        if let Some(selection) =
            nodecraft_node_contract::selection_spec_for(&node.node_type, &node.values)
            && let Some(selection_ui) = selection.ui
        {
            topology_references(
                ui,
                node,
                &mut output,
                selection.field,
                selection_ui.title,
                selection_ui.empty_hint,
                selection_ui.remove_hint,
                selection_ui.clear_label,
                selection_ui.clear_hint,
                active_selection == Some(selection.field),
            );
            ui.add_space(6.0);
        }
        if node.node_type == "script" {
            script_name_field(ui, node, &mut output);
            script_language_field(ui, node, &mut output);
        }
        for spec in &specs {
            let wired_source = wired_inputs.get(&spec.key).or_else(|| {
                if spec.key == "radius"
                    && matches!(node.node_type.as_str(), "populate" | "pattern2d" | "voronoi")
                {
                    wired_inputs.get("boundary")
                } else {
                    None
                }
            });
            if let Some(source_label) = wired_source {
                let theme = crate::theme::get();
                field_row(ui, &spec.label, |ui, control_width| {
                    let (rect, resp) = ui.allocate_exact_size(
                        egui::vec2(control_width, FIELD_ROW_HEIGHT),
                        egui::Sense::hover(),
                    );
                    let orange = theme.color(theme.port_input);
                    ui.painter().rect(
                        rect,
                        egui::CornerRadius::same(6),
                        theme.with_alpha(theme.port_input, 28),
                        egui::Stroke::new(1.0, theme.with_alpha(theme.port_input, 120)),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        egui::pos2(rect.left() + 8.0, rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        format!("← {source_label}"),
                        egui::FontId::proportional(11.5),
                        orange,
                    );
                    resp.on_hover_text(format!(
                        "Driven by upstream wire from {source_label}. Disconnect the wire to edit locally."
                    ));
                });
                continue;
            }
            let mut value = current_value(node, spec);
            let mut changed = false;
            if matches!(&spec.widget, Widget::Switch) {
                let mut enabled = value.as_bool().unwrap_or(false);
                if field_switch_row(ui, &spec.label, &mut enabled, None).changed() {
                    value = Value::Bool(enabled);
                    changed = true;
                }
            } else {
                field_row(ui, &spec.label, |ui, control_width| match &spec.widget {
                    Widget::Text => {
                        let mut text = value.as_str().unwrap_or_default().to_owned();
                        if ui
                            .add_sized(
                                [control_width, FIELD_ROW_HEIGHT],
                                egui::TextEdit::singleline(&mut text),
                            )
                            .changed()
                        {
                            value = Value::String(text);
                            changed = true;
                        }
                    }
                    Widget::Switch => unreachable!("switch rows use field_switch_row"),
                    Widget::Number { min, max, step, kind } => {
                        let mut number = value.as_f64().unwrap_or(0.0);
                        let field_id = egui::Id::new(("inspector-number", &node.id, &spec.key));
                        let stored_expression = node.expressions.get(&spec.key).map(String::as_str);
                        let (number_changed, expression_change) = draw_number(
                            ui,
                            &mut number,
                            *step,
                            *min,
                            *max,
                            *kind,
                            field_id,
                            stored_expression,
                            focus_field == Some(spec.key.as_str()),
                        );
                        if number_changed {
                            value = Value::from(number);
                            changed = true;
                        }
                        if let Some(expression) = expression_change {
                            output.expressions.push((spec.key.clone(), expression));
                        }
                    }
                    Widget::Vec2 { step, kind } => {
                        let mut v = nodecraft_node_contract::resolve_vec2(
                            &node.node_type,
                            &node.values,
                            &spec.key,
                        )
                        .unwrap_or([0.0, 0.0]);
                        let suffix = match kind {
                            nodecraft_node_contract::NumberKind::Length => "",
                            nodecraft_node_contract::NumberKind::Angle => "°",
                            nodecraft_node_contract::NumberKind::Unitless => "",
                        };
                        let axis_colors = [
                            egui::Color32::from_rgb(235, 110, 110),
                            egui::Color32::from_rgb(120, 210, 125),
                        ];
                        let labels = ["X", "Y"];
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 3.0;
                            let per_w = ((control_width - 26.0) / 2.0).max(36.0);
                            for i in 0..2 {
                                ui.label(
                                    egui::RichText::new(labels[i])
                                        .size(10.0)
                                        .strong()
                                        .color(axis_colors[i]),
                                );
                                let resp = ui.add_sized(
                                    [per_w, 22.0],
                                    egui::DragValue::new(&mut v[i])
                                        .speed(*step)
                                        .suffix(suffix)
                                        .max_decimals(3),
                                );
                                if resp.changed() {
                                    changed = true;
                                }
                            }
                        });
                        if changed {
                            value = serde_json::json!(v);
                        }
                    }
                    Widget::Vec3 { step, kind } => {
                        let mut v = nodecraft_node_contract::resolve_vec3(
                            &node.node_type,
                            &node.values,
                            &spec.key,
                        )
                        .unwrap_or([0.0, 0.0, 0.0]);
                        let suffix = match kind {
                            nodecraft_node_contract::NumberKind::Angle => "°",
                            _ => "",
                        };
                        let axis_colors = [
                            egui::Color32::from_rgb(235, 110, 110),
                            egui::Color32::from_rgb(120, 210, 125),
                            egui::Color32::from_rgb(110, 165, 240),
                        ];
                        let labels = ["X", "Y", "Z"];
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            let per_w = ((control_width - 34.0) / 3.0).max(28.0);
                            for i in 0..3 {
                                ui.label(
                                    egui::RichText::new(labels[i])
                                        .size(10.0)
                                        .strong()
                                        .color(axis_colors[i]),
                                );
                                let resp = ui.add_sized(
                                    [per_w, 22.0],
                                    egui::DragValue::new(&mut v[i])
                                        .speed(*step)
                                        .suffix(suffix)
                                        .max_decimals(3),
                                );
                                if resp.changed() {
                                    changed = true;
                                }
                            }
                        });
                        if changed {
                            value = serde_json::json!(v);
                        }
                    }
                    Widget::Quat { step } => {
                        let q = nodecraft_node_contract::resolve_quat(
                            &node.node_type,
                            &node.values,
                            &spec.key,
                        )
                        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
                        let mode_id = egui::Id::new(("inspector-quat-mode", &node.id, &spec.key));
                        let mut raw_quat =
                            ui.data_mut(|d| d.get_temp::<bool>(mode_id).unwrap_or(false));
                        let axis_colors = [
                            egui::Color32::from_rgb(235, 110, 110),
                            egui::Color32::from_rgb(120, 210, 125),
                            egui::Color32::from_rgb(110, 165, 240),
                            egui::Color32::from_rgb(225, 175, 95),
                        ];
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 2.0;
                            if raw_quat {
                                let mut vals = q;
                                let per_w = ((control_width - 62.0) / 4.0).max(22.0);
                                for (i, lbl) in ["X", "Y", "Z", "W"].iter().enumerate() {
                                    ui.label(
                                        egui::RichText::new(*lbl)
                                            .size(9.5)
                                            .strong()
                                            .color(axis_colors[i]),
                                    );
                                    if ui
                                        .add_sized(
                                            [per_w, 22.0],
                                            egui::DragValue::new(&mut vals[i])
                                                .speed(0.01)
                                                .range(-1.0..=1.0)
                                                .max_decimals(3),
                                        )
                                        .changed()
                                    {
                                        value = serde_json::json!(
                                            nodecraft_node_contract::normalize_quat(vals)
                                        );
                                        changed = true;
                                    }
                                }
                            } else {
                                let mut euler = nodecraft_node_contract::quat_to_euler_deg(q);
                                let per_w = ((control_width - 52.0) / 3.0).max(26.0);
                                for (i, lbl) in ["X", "Y", "Z"].iter().enumerate() {
                                    ui.label(
                                        egui::RichText::new(*lbl)
                                            .size(10.0)
                                            .strong()
                                            .color(axis_colors[i]),
                                    );
                                    if ui
                                        .add_sized(
                                            [per_w, 22.0],
                                            egui::DragValue::new(&mut euler[i])
                                                .speed(*step)
                                                .suffix("°")
                                                .max_decimals(1),
                                        )
                                        .changed()
                                    {
                                        value = serde_json::json!(
                                            nodecraft_node_contract::euler_deg_to_quat(euler)
                                        );
                                        changed = true;
                                    }
                                }
                            }
                            let toggle_label = if raw_quat { "Q" } else { "°" };
                            if ui
                                .small_button(toggle_label)
                                .on_hover_text("Toggle Euler° / Quaternion XYZW")
                                .clicked()
                            {
                                raw_quat = !raw_quat;
                                ui.data_mut(|d| d.insert_temp(mode_id, raw_quat));
                            }
                        });
                    }
                    Widget::Choice(choices) => {
                        let mut selected = value.as_str().unwrap_or_default().to_owned();
                        if draw_choice(ui, &spec.key, &mut selected, choices, control_width) {
                            value = Value::String(selected);
                            changed = true;
                        }
                    }
                });
            }
            if changed {
                if node.node_type == "look" && spec.key == "material" {
                    if let Some(preset) = value.as_str()
                        && let Some([r, m]) = nodecraft_node_contract::look_material_preset(preset)
                    {
                        output
                            .changes
                            .push(Change { field: "roughness".into(), value: Value::from(r) });
                        output
                            .changes
                            .push(Change { field: "metallic".into(), value: Value::from(m) });
                    }
                } else if node.node_type == "look"
                    && matches!(spec.key.as_str(), "roughness" | "metallic")
                    && let Some(preset) = node.values.get("material").and_then(Value::as_str)
                    && let Some([r, m]) = nodecraft_node_contract::look_material_preset(preset)
                {
                    output.changes.push(Change {
                        field: "material".into(),
                        value: Value::String("custom".into()),
                    });
                    let other_key = if spec.key == "roughness" { "metallic" } else { "roughness" };
                    if node.values.get(other_key).is_none() {
                        let other_val = if other_key == "metallic" { m } else { r };
                        output.changes.push(Change {
                            field: other_key.into(),
                            value: Value::from(other_val),
                        });
                    }
                }
                output.changes.push(Change { field: spec.key.clone(), value });
            }
        }
    }
    output
}

/// Live evaluated output preview for `Maths & List` (`f(x)`) dataflow nodes.
pub fn show_data_output(
    ui: &mut Ui,
    node: &GraphNode,
    list_wired: bool,
    value: Option<&nodecraft_engine::data_eval::DataValue>,
    error: Option<&str>,
) {
    if node.node_type == "parameters" && error.is_none() {
        return;
    }
    let theme = crate::theme::get();
    ui.add_space(10.0);
    let badge = match value {
        Some(nodecraft_engine::data_eval::DataValue::List(items)) => {
            format!("{} item{}", items.len(), if items.len() == 1 { "" } else { "s" })
        }
        Some(_) => "scalar".to_owned(),
        None => "empty".to_owned(),
    };
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("OUTPUT").size(10.0).strong().color(theme.color(theme.muted)));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(badge).size(10.0).color(theme.with_alpha(theme.muted, 190)),
            );
        });
    });
    if node.node_type == "valuelist" && list_wired {
        ui.label(
            egui::RichText::new("Driven by upstream wire (pass-through)")
                .size(11.0)
                .color(theme.color(theme.accent)),
        );
    }
    ui.add_space(4.0);
    if let Some(err) = error {
        egui::Frame::NONE
            .fill(theme.with_alpha(theme.preview_cut, 28))
            .stroke(egui::Stroke::new(1.0, theme.with_alpha(theme.preview_cut, 140)))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.label(egui::RichText::new(err).size(11.5).color(theme.color(theme.preview_cut)));
            });
        return;
    }
    let Some(val) = value else {
        ui.label(
            egui::RichText::new("No evaluated output yet.")
                .size(11.5)
                .color(theme.color(theme.muted)),
        );
        return;
    };
    let mut rows = val.indexed_rows();
    if node.node_type == "listdispatch" {
        if let Some(first) = rows.get_mut(0) {
            first.0 = "A".to_owned();
        }
        if let Some(second) = rows.get_mut(1) {
            second.0 = "B".to_owned();
        }
    } else if node.node_type == "parameters" {
        let keys = nodecraft_engine::data_eval::parameters_output_ports(&node.values);
        for (row, key) in rows.iter_mut().zip(keys.iter()) {
            row.0 = key.clone();
        }
    }
    const MAX_PREVIEW_ROWS: usize = 40;
    egui::Frame::NONE
        .fill(theme.with_alpha(theme.window, 180))
        .stroke(egui::Stroke::new(1.0, theme.with_alpha(theme.border, 150)))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width((ui.available_width()).max(80.0));
            if rows.is_empty() {
                ui.label(
                    egui::RichText::new("[]")
                        .monospace()
                        .size(11.5)
                        .color(theme.color(theme.muted)),
                );
            } else {
                for (i, (idx, text)) in rows.iter().take(MAX_PREVIEW_ROWS).enumerate() {
                    let row_bg = if i % 2 == 1 {
                        theme.with_alpha(theme.control, 45)
                    } else {
                        egui::Color32::TRANSPARENT
                    };
                    egui::Frame::NONE
                        .fill(row_bg)
                        .corner_radius(egui::CornerRadius::same(3))
                        .inner_margin(egui::Margin::symmetric(4, 2))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(idx)
                                        .monospace()
                                        .size(11.0)
                                        .color(theme.color(theme.muted)),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    egui::RichText::new(text)
                                        .monospace()
                                        .size(11.5)
                                        .color(theme.color(theme.text)),
                                );
                            });
                        });
                }
                if rows.len() > MAX_PREVIEW_ROWS {
                    ui.add_space(2.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "… +{} more items",
                            rows.len() - MAX_PREVIEW_ROWS
                        ))
                        .size(10.5)
                        .color(theme.color(theme.muted)),
                    );
                }
            }
        });
}

pub fn note(ui: &mut Ui, node: &GraphNode) {
    if let Some(text) = node_description(node) {
        ui.add_space(8.0);
        description(ui, &text);
    }
}

pub fn actions(ui: &mut Ui, node: &GraphNode, output: &mut Output) {
    action_buttons(ui, node, output);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(node_type: &str, values: Value) -> GraphNode {
        GraphNode {
            expressions: Default::default(),
            id: "n".into(),
            node_type: node_type.into(),
            values,
            suppressed: false,
            x: 0.0,
            y: 0.0,
        }
    }

    #[test]
    fn note_controls_collapse_and_delete() {
        let ctx = egui::Context::default();
        let original = nodecraft_session::CanvasNote::centred_at("n".into(), 0.0, 0.0);
        let mut note = original.clone();
        let mut deleted = false;
        // Press down the right-hand edge, below the text size row, where the
        // switch and then the delete button sit.
        for step in 0..30 {
            let pos = egui::pos2(236.0, FIELD_ROW_HEIGHT * 1.5 + 4.0 * step as f32);
            for pressed in [None, Some(true), Some(false)] {
                let event = match pressed {
                    None => egui::Event::PointerMoved(pos),
                    Some(pressed) => egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                };
                let size = egui::vec2(248.0, 240.0);
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
                    events: vec![event],
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    ui.set_width(size.x);
                    if !note.collapsed {
                        assert!(!canvas_note(ui, &mut note), "the switch comes first");
                    } else {
                        deleted |= canvas_note(ui, &mut note.clone());
                    }
                });
                output.textures_delta.clear();
            }
        }
        assert_eq!(note, nodecraft_session::CanvasNote { collapsed: true, ..original });
        assert!(deleted);
    }

    #[test]
    fn switch_rows_leave_the_label_the_rest_of_the_row() {
        // The default inspector panel is 280 px wide with 16 px insets on each
        // side, so a field row gets 248 px.
        const CONTENT_WIDTH: f32 = 248.0;
        let ctx = egui::Context::default();
        let mut value = false;
        let mut labels = Vec::new();
        let mut switch_right = None;
        let mut control_right = None;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(CONTENT_WIDTH, 200.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(CONTENT_WIDTH);
                for label in ["Auto-reload", "Embed file"] {
                    let (label_response, switch_response) =
                        field_switch_row_layout(ui, label, &mut value, None);
                    let galley = ui.painter().layout_no_wrap(
                        label.to_owned(),
                        egui::TextStyle::Body.resolve(ui.style()),
                        ui.visuals().text_color(),
                    );
                    labels.push((label, label_response.rect.width(), galley.size().x));
                    switch_right = Some(switch_response.rect.right());
                }
                field_row(ui, "Path", |ui, _| {
                    control_right = Some(ui.max_rect().right());
                });
            },
        );
        output.textures_delta.clear();
        let switch_right = switch_right.expect("switch laid out");
        let control_right = control_right.expect("control laid out");
        assert_eq!(
            switch_right, control_right,
            "a switch shares the right edge of the popup/control column"
        );
        for (label, available, needed) in labels {
            assert!(
                available >= needed,
                "{label:?} label has {available} px but needs {needed} px"
            );
        }
    }

    #[test]
    fn spline_point_rows_fill_and_share_the_inspector_columns() {
        // The default inspector panel is 280 px wide with 16 px insets on each
        // side, so the padded content width is 248 px.
        const CONTENT_WIDTH: f32 = 248.0;
        const ROWS: usize = 9;
        let ctx = egui::Context::default();
        let points: Vec<Value> = (0..ROWS)
            .map(|index| {
                serde_json::json!({
                    "x": -205.33 + index as f64,
                    "y": 50.4 - index as f64,
                })
            })
            .collect();
        let node = node("spline", serde_json::json!({ "points": points }));
        let mut output = Output::default();
        let mut rows = Vec::new();
        let mut popup_right = None;
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(CONTENT_WIDTH, 1200.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(CONTENT_WIDTH);
                rows = spline_points(ui, &node, &mut output);
                let mut value = "a".to_owned();
                field_row(ui, "Popup", |ui, width| {
                    draw_choice(
                        ui,
                        "test-popup",
                        &mut value,
                        &[("a".to_owned(), "A".to_owned())],
                        width,
                    );
                    popup_right = Some(ui.max_rect().right());
                });
            },
        );
        frame.textures_delta.clear();

        assert_eq!(rows.len(), ROWS, "every point should lay out one row");
        let first = &rows[0];
        assert_eq!(first.fields.len(), 3, "a point row has X, Y, and Z fields");
        let popup_right = popup_right.expect("the popup row laid out");
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row.index.width(), first.index.width(), "row {index} index width");
            assert_eq!(row.index.right(), first.index.right(), "row {index} index right");
            assert_eq!(row.fields[0].left(), first.fields[0].left(), "row {index} X left");
            assert_eq!(row.fields[0].right(), first.fields[0].right(), "row {index} X right");
            assert_eq!(row.fields[1].left(), first.fields[1].left(), "row {index} Y left");
            assert_eq!(row.fields[1].right(), first.fields[1].right(), "row {index} Y right");
            assert_eq!(row.fields[2].left(), first.fields[2].left(), "row {index} Z left");
            assert_eq!(row.fields[2].right(), first.fields[2].right(), "row {index} Z right");
            assert_eq!(row.fields[0].width(), row.fields[1].width(), "row {index} X/Y widths");
            assert_eq!(row.fields[1].width(), row.fields[2].width(), "row {index} Y/Z widths");
            assert_eq!(
                row.remove.rect.right(),
                popup_right,
                "row {index} remove button shares the padded content edge"
            );
        }
    }

    #[test]
    fn import_cad_rows_read_their_labels_from_the_contract() {
        assert_eq!(step_import_field("pathMode").label, "Path");
        assert_eq!(step_import_field("ingest").label, "Embed file");
        assert_eq!(step_import_field("watch").label, "Auto-reload");
        assert_eq!(
            step_import_field("pathMode").kind,
            nodecraft_node_contract::FieldKind::Choice(&[
                ("relative", "Relative"),
                ("absolute", "Full path"),
            ])
        );
    }

    fn import_frame_texts(frame: &egui::FullOutput) -> Vec<String> {
        fn collect(shape: &egui::Shape, texts: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(shape) => texts.push(shape.galley.text().to_owned()),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect(shape, texts);
                    }
                }
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for clipped in &frame.shapes {
            collect(&clipped.shape, &mut texts);
        }
        texts
    }

    /// Click inside the source controls at a known right-column x. The inspector
    /// lays switches out on the same right edge as the popup, so x = 225 lands on
    /// both without depending on their individual widths.
    fn click_import_control(ctx: &egui::Context, node: &GraphNode, y: f32) -> Vec<Change> {
        let at = egui::pos2(225.0, y);
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(248.0, 600.0),
            )),
            ..Default::default()
        };
        input.events.push(egui::Event::PointerMoved(at));
        input.events.push(egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        });
        input.events.push(egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        });
        let mut output = Output::default();
        let mut frame = ctx.run_ui(input, |ui| {
            ui.set_width(248.0);
            step_import_fields(ui, node, &mut output, None, false, None);
        });
        frame.textures_delta.clear();
        output.changes
    }

    #[test]
    fn empty_path_disables_the_source_controls_and_clicks_do_not_change_them() {
        assert!(!import_controls_enabled(""));
        assert!(import_controls_enabled("part.step"));
        let ctx = egui::Context::default();
        let node = node("stepimporter", serde_json::json!({ "path": "" }));
        let mut changes = Vec::new();
        // Cover the whole inspector: Path popup, Embed file, Auto-reload and Heal
        // all live in the right column. Only the three source controls are
        // asserted; Heal intentionally stays enabled.
        for step in 0..150 {
            changes.extend(click_import_control(&ctx, &node, step as f32 * 4.0));
        }
        assert!(
            !changes
                .iter()
                .any(|change| { matches!(change.field.as_str(), "pathMode" | "ingest" | "watch") }),
            "disabled source controls must not emit changes: {changes:?}"
        );
    }

    #[test]
    fn empty_path_shows_the_choose_a_cad_file_hint() {
        let ctx = egui::Context::default();
        let empty = node("stepimporter", serde_json::json!({ "path": "" }));
        let mut output = Output::default();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                step_import_fields(ui, &empty, &mut output, None, false, None);
            },
        );
        let texts = import_frame_texts(&frame);
        frame.textures_delta.clear();
        assert!(
            texts.iter().any(|text| text == "Choose a CAD file"),
            "empty path hint missing, got {texts:?}"
        );

        let configured = node("stepimporter", serde_json::json!({ "path": "part.step" }));
        let mut output = Output::default();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                step_import_fields(ui, &configured, &mut output, None, false, None);
            },
        );
        let texts = import_frame_texts(&frame);
        frame.textures_delta.clear();
        assert!(
            !texts.iter().any(|text| text == "Choose a CAD file"),
            "the hint is only for an unconfigured importer, got {texts:?}"
        );
    }

    #[test]
    fn a_path_enables_the_source_controls() {
        let ctx = egui::Context::default();
        let node = node(
            "stepimporter",
            serde_json::json!({ "path": "part.step", "pathMode": "relative" }),
        );
        let mut changes = Vec::new();
        // The switch rows sit below the path field and the Path popup row.
        for step in 0..35 {
            changes.extend(click_import_control(&ctx, &node, 55.0 + step as f32 * 2.0));
        }
        assert!(
            changes.iter().any(|change| matches!(change.field.as_str(), "ingest" | "watch")),
            "enabled switches should emit their change: {changes:?}"
        );
    }

    #[test]
    fn ingested_copy_status_names_the_copy_and_offers_both_actions() {
        use nodecraft_engine::import_io::{EmbeddedCopyStatus, ImportStatus};
        let copy = EmbeddedCopyStatus {
            file_name: "bracket.step".into(),
            byte_length: 18 * 1024,
            embedded_at: Some("2026-11-16T09:30:00Z".into()),
        };
        let status = ImportStatus::Ingested {
            missing: std::path::PathBuf::from("/models/bracket.step"),
            copy,
        };
        let node = node(
            "stepimporter",
            serde_json::json!({
                "path": "/models/bracket.step",
                "pathMode": "absolute",
                "ingest": true,
                "ingestHash": "abc",
            }),
        );
        let ctx = egui::Context::default();
        let mut output = Output::default();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                step_import_fields(ui, &node, &mut output, None, false, Some(&status));
            },
        );
        let texts = import_frame_texts(&frame);
        frame.textures_delta.clear();
        assert!(
            texts.iter().any(|text| text.contains(
                "Original not found \u{2014} using embedded copy (bracket.step, 18 KB, embedded 16 Nov)"
            )),
            "warning status line missing, got {texts:?}"
        );
        assert!(
            texts.iter().any(|text| text == nodecraft_node_contract::STEP_IMPORT_LOCATE_LABEL),
            "Locate… button missing, got {texts:?}"
        );
        assert!(
            texts.iter().any(|text| text == nodecraft_node_contract::STEP_IMPORT_SAVE_COPY_LABEL),
            "Save copy as… button missing, got {texts:?}"
        );
        assert_eq!(
            embedded_copy_status_text(&EmbeddedCopyStatus {
                file_name: "bracket.step".into(),
                byte_length: 18 * 1024,
                embedded_at: None,
            }),
            "Original not found \u{2014} using embedded copy (bracket.step, 18 KB)",
            "a record without embeddedAt omits the date"
        );
    }

    #[test]
    fn missing_copy_status_uses_the_error_line_and_only_offers_locate() {
        use nodecraft_engine::import_io::ImportStatus;
        let status =
            ImportStatus::Missing { path: std::path::PathBuf::from("/models/bracket.step") };
        let node = node(
            "stepimporter",
            serde_json::json!({ "path": "/models/bracket.step", "pathMode": "absolute" }),
        );
        let ctx = egui::Context::default();
        let mut output = Output::default();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                step_import_fields(ui, &node, &mut output, None, false, Some(&status));
            },
        );
        let texts = import_frame_texts(&frame);
        frame.textures_delta.clear();
        assert!(
            texts.iter().any(|text| text.contains("Original not found: /models/bracket.step")),
            "error status line missing, got {texts:?}"
        );
        assert!(
            texts.iter().any(|text| text == nodecraft_node_contract::STEP_IMPORT_LOCATE_LABEL),
            "Locate… button missing, got {texts:?}"
        );
        assert!(
            !texts.iter().any(|text| text == nodecraft_node_contract::STEP_IMPORT_SAVE_COPY_LABEL),
            "Save copy as… needs an embedded copy: {texts:?}"
        );
    }

    #[test]
    fn old_document_with_an_absolute_path_shows_full_path_without_a_change() {
        let ctx = egui::Context::default();
        let node = node("stepimporter", serde_json::json!({ "path": "/models/old/part.step" }));
        let mut inspector = Output::default();
        let mut frame = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                step_import_fields(ui, &node, &mut inspector, None, false, None);
            },
        );
        assert!(inspector.changes.is_empty(), "showing a derived path mode must not emit a change");

        fn collect(shape: &egui::Shape, texts: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(shape) => texts.push(shape.galley.text().to_owned()),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect(shape, texts);
                    }
                }
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for clipped in &frame.shapes {
            collect(&clipped.shape, &mut texts);
        }
        frame.textures_delta.clear();
        assert!(
            texts.iter().any(|text| text == "Full path"),
            "the path popup should show Full path, got {texts:?}"
        );
    }

    #[test]
    fn field_columns_are_shared_and_stable() {
        for width in [220.0, 280.0, 360.0, 480.0] {
            let (label, control) = field_columns_for(width);
            assert!(label >= 72.0 && label <= 140.0, "{width}: label {label}");
            assert!(control >= 64.0, "{width}: control {control}");
            assert!(
                label + control + FIELD_COLUMN_GAP <= width + f32::EPSILON,
                "{width}: columns overflow"
            );
            // The same width always produces the same columns. Labels and
            // current widget values are not inputs to the layout.
            assert_eq!((label, control), field_columns_for(width));
        }
    }

    #[test]
    fn contract_fields_drive_static_inspector_specs() {
        let shell = known_specs(&node("shell", Value::Null));
        assert_eq!(shell.len(), 2);
        let thickness = shell.iter().find(|spec| spec.key == "thickness").expect("thickness");
        assert_eq!(thickness.default, serde_json::json!(2.0));
        assert!(matches!(thickness.widget, Widget::Number { min: Some(0.0), .. }));
        let direction = shell.iter().find(|spec| spec.key == "direction").expect("direction");
        assert_eq!(direction.default, serde_json::json!("inward"));
        assert!(matches!(direction.widget, Widget::Choice(_)));

        let mirror = known_specs(&node("mirror", Value::Null));
        let combine = mirror.iter().find(|spec| spec.key == "combine").expect("combine");
        assert_eq!(combine.default, serde_json::json!(true));
        assert!(matches!(combine.widget, Widget::Switch));

        let fillet = known_specs(&node("fillet", Value::Null));
        let continuity = fillet.iter().find(|spec| spec.key == "continuity").expect("continuity");
        assert_eq!(continuity.default, serde_json::json!(""));

        let box_specs =
            known_specs(&node("primitive", serde_json::json!({"primitiveType": "box"})));
        assert_eq!(box_specs.len(), 6);
        let length = box_specs.iter().find(|spec| spec.key == "length").expect("length");
        assert_eq!(length.default, serde_json::json!(40.0));
        assert!(matches!(length.widget, Widget::Number { min: Some(0.0), .. }));
        let cone = known_specs(&node("primitive", serde_json::json!({"primitiveType": "cone"})));
        assert!(cone.iter().any(|spec| spec.key == "bottomRadius"));
        assert!(cone.iter().any(|spec| spec.key == "topRadius"));
    }

    /// Some of a node's fields depend on its values, and the panel is where they are set.
    #[test]
    fn the_inspector_shows_the_fields_a_node_s_values_call_for() {
        for (node_type, values) in [
            ("extrude", serde_json::json!({"operation": "new"})),
            ("extrude", serde_json::json!({"operation": "cut"})),
            ("hole", serde_json::json!({"holeType": "counterbore"})),
            ("hole", serde_json::json!({"holeType": "countersink"})),
            ("plane", serde_json::json!({"mode": "along-path"})),
        ] {
            let specs = known_specs(&node(node_type, values.clone()));
            let shown: Vec<_> = specs.iter().map(|spec| spec.key.as_str()).collect();
            let fields = nodecraft_node_contract::fields_for(node_type, &values);
            let expected: Vec<_> = fields.iter().map(|field| field.key).collect();
            assert_eq!(shown, expected, "{node_type} {values}");
        }
        let cut = known_specs(&node("extrude", serde_json::json!({"operation": "cut"})));
        let through = cut.iter().find(|spec| spec.key == "throughAll").expect("through all");
        assert!(matches!(through.widget, Widget::Switch));
    }

    #[test]
    fn cad_dimensions_have_no_inspector_upper_bound() {
        let specs = known_specs(&node(
            "primitive",
            serde_json::json!({ "primitiveType": "box", "length": 5000.0 }),
        ));
        let length = specs.iter().find(|spec| spec.key == "length").expect("length");
        assert!(matches!(length.widget, Widget::Number { max: None, .. }));
        let translate = known_specs(&node("translate", Value::Null));
        let pos = translate.iter().find(|spec| spec.key == "pos").expect("pos");
        assert!(matches!(pos.widget, Widget::Vec3 { .. }));
    }

    #[test]
    fn step_file_name_drops_the_extension() {
        let step =
            node("stepimporter", serde_json::json!({ "path": "/tmp/models/MoonBaguette.stp" }));
        assert_eq!(step_file_name(&step).as_deref(), Some("MoonBaguette"));
        let no_path = node("stepimporter", serde_json::json!({}));
        assert_eq!(step_file_name(&no_path), None);
    }

    #[test]
    fn generate_translate_widgets() {
        let specs = known_specs(&node("translate", Value::Null));
        let keys: Vec<&str> = specs.iter().map(|spec| spec.key.as_str()).collect();
        assert_eq!(keys, ["space", "pivot", "pos", "rot"]);
        assert!(matches!(specs[2].widget, Widget::Vec3 { .. }));
        assert!(matches!(specs[3].widget, Widget::Quat { .. }));
    }

    #[test]
    fn generate_primitive_widgets_from_type() {
        let cylinder = node("primitive", serde_json::json!({ "primitiveType": "cylinder" }));
        let specs = known_specs(&cylinder);
        let keys: Vec<&str> = specs.iter().map(|spec| spec.key.as_str()).collect();
        assert_eq!(keys, ["primitiveType", "radius", "height", "anchor", "pos"]);
    }

    #[test]
    fn unknown_and_raw_fields_are_not_inspected() {
        let custom =
            node("custom", serde_json::json!({ "label": "x", "enabled": true, "size": 3 }));
        assert!(known_specs(&custom).is_empty());
        let extrude = node(
            "extrude",
            serde_json::json!({ "operation": "new", "faces": [{ "id": "face:1" }] }),
        );
        assert!(!known_specs(&extrude).iter().any(|spec| spec.key == "faces"));
    }

    #[test]
    fn boolean_and_fuse_generate_an_operation_inspector() {
        for node_type in ["boolean", "fuse"] {
            let specs = known_specs(&node(node_type, Value::Null));
            assert_eq!(specs.len(), 1);
            assert_eq!(specs[0].key, "mode");
            assert!(matches!(specs[0].widget, Widget::Choice(_)));
        }
    }

    #[test]
    fn spline_control_points_use_the_contract_default() {
        // The contract default for spline.control is false. This pins the
        // resolver path; the promoted contract-defaults-only rule flags a
        // private values.get(...).as_bool().unwrap_or(false) instead.
        let missing = node("spline", serde_json::json!({}));
        assert!(!spline_control_points(&missing));
        assert_eq!(
            spline_control_points(&missing),
            nodecraft_node_contract::resolve_bool("spline", &missing.values, "control")
                .expect("spline.control is a contract switch")
        );
        assert!(spline_control_points(&node("spline", serde_json::json!({"control": true}))));
        assert!(!spline_control_points(&node("spline", serde_json::json!({"control": false}))));
    }

    #[test]
    fn boolean_description_reads_mode_through_the_contract() {
        assert_eq!(
            node_description(&node("boolean", serde_json::json!({}))).as_deref(),
            Some("Combines both input shapes into one result.")
        );
        // The contract accepts the legacy `operation`/`op` aliases. A private
        // values.get("mode") read would fall back to union here.
        assert_eq!(
            node_description(&node("boolean", serde_json::json!({"operation": "subtract"})))
                .as_deref(),
            Some("A minus B: removes the second shape from the first.")
        );
        assert_eq!(
            node_description(&node("fuse", serde_json::json!({"op": "intersect"}))).as_deref(),
            Some("Shared volume of both input shapes.")
        );
    }

    #[test]
    fn reset_values_restores_settings_but_preserves_asset_data() {
        let look = GraphNode {
            expressions: Default::default(),
            id: "look".into(),
            node_type: "look".into(),
            values: serde_json::json!({"color": "#ff0000"}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let reset = reset_values(&look);
        assert!(
            reset
                .iter()
                .any(|change| change.field == "color"
                    && change.value == serde_json::json!("#7fa0cf"))
        );

        let spline = GraphNode {
            expressions: Default::default(),
            id: "s".into(),
            node_type: "spline".into(),
            values: serde_json::json!({"degree": 5.0, "points": [[0.0, 0.0], [1.0, 1.0]]}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let reset = reset_values(&spline);
        assert!(
            reset
                .iter()
                .any(|change| change.field == "degree" && change.value == serde_json::json!(3.0))
        );
        assert!(reset.iter().any(|change| change.field == "points"
            && change.value == serde_json::json!([[0.0, 0.0], [1.0, 1.0]])));

        let fillet = GraphNode {
            expressions: Default::default(),
            id: "f".into(),
            node_type: "fillet".into(),
            values: serde_json::json!({"length": 9.0, "edges": [{"id": "edge:1"}]}),
            suppressed: false,
            x: 0.0,
            y: 0.0,
        };
        let reset = reset_values(&fillet);
        assert!(
            reset
                .iter()
                .any(|change| change.field == "edges" && change.value == serde_json::json!([]))
        );

        for (node_type, field) in [
            ("shell", "faces"),
            ("offsetfaces", "faces"),
            ("extrude", "faces"),
            ("chamfer", "edges"),
        ] {
            let candidate = node(node_type, serde_json::json!({ field: [{"id": "ref:0"}] }));
            let reset = reset_values(&candidate);
            assert!(
                reset
                    .iter()
                    .any(|change| change.field == field && change.value == serde_json::json!([])),
                "reset_values must clear {field} on {node_type} via selection_spec"
            );
        }
    }

    #[test]
    fn reset_values_restores_parameter_defaults_from_meta() {
        let params = node(
            "parameters",
            serde_json::json!({
                "entries": { "arm_spread": 21.5, "rib_count": 9, "unchanged": 42.0 },
                "meta": {
                    "arm_spread": { "kind": "float", "default": 10.0, "min": 0.0, "max": 45.0 },
                    "rib_count": { "kind": "int", "default": 7.0, "min": 5.0, "max": 9.0 }
                }
            }),
        );
        let reset = reset_values(&params);
        let entries = reset.iter().find(|c| c.field == "entries").expect("entries change");
        assert_eq!(entries.value["arm_spread"], serde_json::json!(10.0));
        assert_eq!(entries.value["rib_count"], serde_json::json!(7));
        assert_eq!(entries.value["unchanged"], serde_json::json!(42.0));
        assert!(reset.iter().any(|c| c.field == "meta"), "meta must be preserved");
    }

    /// Pin the inspector metadata map before it moves into the contract table.
    /// The expected values are the ones this file produced before the move.
    #[test]
    fn inspector_metadata_map_is_pinned() {
        let cases: &[(&str, Value, &str, &str, &str, Option<&str>)] = &[
            (
                "primitive",
                serde_json::json!({"primitiveType": "box"}),
                "Box",
                "Solid",
                "PARAMETERS",
                Some("Creates an exact parametric rectangular box solid."),
            ),
            (
                "solid",
                serde_json::json!({"primitiveType": "cylinder"}),
                "Cylinder",
                "Solid",
                "PARAMETERS",
                Some("Creates an exact parametric cylinder solid."),
            ),
            (
                "primitive",
                serde_json::json!({"primitiveType": "partialSphere"}),
                "Partial sphere",
                "Solid",
                "PARAMETERS",
                Some("Creates an exact partial sphere solid between start and end angles."),
            ),
            (
                "stepimporter",
                serde_json::json!({}),
                "Import CAD",
                "Import",
                "CAD FILE",
                Some(
                    "Imports CAD solids with cadmpeg: STEP (AP203/AP214/AP242), FreeCAD .FCStd and Rhino .3dm are detected from the file contents.",
                ),
            ),
            (
                "exporter",
                serde_json::json!({}),
                "Export STEP",
                "Output",
                "OUTPUT FILE",
                Some("Writes the connected shape to a STEP file on disk."),
            ),
            (
                "translate",
                serde_json::json!({}),
                "Transform",
                "Transform",
                "TRANSFORM",
                Some(
                    "Moves and rotates the incoming shape. Select it in the graph or use the viewport gizmo.",
                ),
            ),
            (
                "circularpattern",
                serde_json::json!({}),
                "Circular Pattern",
                "Pattern",
                "CIRCULAR PATTERN",
                Some("Repeats copies of a shape evenly around a world or datum axis."),
            ),
            (
                "group",
                serde_json::json!({
                    "nodes": [{"type": "box"}, {"type": "groupinput"}, {"type": "groupoutput"}],
                    "inputs": [{"name": "in"}],
                    "outputs": []
                }),
                "Graph",
                "Graph",
                "GRAPH",
                Some(
                    "Graph with 1 child node(s), 1 input port(s) and 0 output port(s). It is flattened into the parent graph during evaluation.",
                ),
            ),
            (
                "graph",
                serde_json::json!({}),
                "Graph",
                "Graph",
                "GRAPH",
                Some(
                    "Packages a reusable sub-graph with its own exposed input and output ports, flattened into the parent graph during evaluation.",
                ),
            ),
            (
                "offsetfaces",
                serde_json::json!({}),
                "Offset Faces",
                "Feature",
                "OFFSET",
                Some("Moves the selected faces along their normals or in any direction."),
            ),
            (
                "groupinput",
                serde_json::json!({}),
                "Graph Input",
                "Interface",
                "GRAPH INTERFACE",
                Some(
                    "Defines the incoming interface ports exposed on the boundary of a reusable sub-graph.",
                ),
            ),
            (
                "groupoutput",
                serde_json::json!({}),
                "Graph Output",
                "Interface",
                "GRAPH INTERFACE",
                Some(
                    "Defines the outgoing interface ports exposed on the boundary of a reusable sub-graph.",
                ),
            ),
            (
                "boolean",
                serde_json::json!({}),
                "Boolean",
                "Boolean",
                "OPERATION",
                Some("Combines both input shapes into one result."),
            ),
            (
                "boolean",
                serde_json::json!({"mode": "subtract"}),
                "Boolean",
                "Boolean",
                "OPERATION",
                Some("A minus B: removes the second shape from the first."),
            ),
            (
                "boolean",
                serde_json::json!({"mode": "subtract-reverse"}),
                "Boolean",
                "Boolean",
                "OPERATION",
                Some("B minus A: removes the first shape from the second."),
            ),
            (
                "boolean",
                serde_json::json!({"mode": "intersect"}),
                "Boolean",
                "Boolean",
                "OPERATION",
                Some("Shared volume of both input shapes."),
            ),
            (
                "fuse",
                serde_json::json!({"op": "intersect"}),
                "Fuse",
                "Boolean",
                "OPERATION",
                Some("Shared volume of both input shapes."),
            ),
            (
                "combine",
                serde_json::json!({}),
                "Combine to Part",
                "Part",
                "SHAPES",
                Some("Collects every connected shape into a single Part."),
            ),
            (
                "chamfer",
                serde_json::json!({}),
                "Chamfer",
                "Feature",
                "CHAMFER",
                Some("Cuts beveled flat chamfers along selected edges of the incoming shape."),
            ),
            (
                "fillet",
                serde_json::json!({}),
                "Fillet",
                "Feature",
                "FILLET",
                Some("Rounds selected edges of the incoming shape with a constant radius."),
            ),
            (
                "look",
                serde_json::json!({}),
                "Look",
                "Feature",
                "LOOK",
                Some(
                    "Applies a colour to every body in the incoming Part. The geometry is unchanged.",
                ),
            ),
            (
                "shell",
                serde_json::json!({}),
                "Shell",
                "Feature",
                "SHELL",
                Some(
                    "Hollows the incoming solid to a wall thickness, removing selected faces to open it.",
                ),
            ),
            (
                "mirror",
                serde_json::json!({}),
                "Mirror",
                "Node",
                "MIRROR",
                Some("Reflects the incoming shape across a world or datum plane."),
            ),
            (
                "scatter",
                serde_json::json!({}),
                "Scatter",
                "Generator",
                "SCATTER",
                Some("Distributes copies of a shape across a seeded area."),
            ),
            (
                "sketch",
                serde_json::json!({}),
                "Sketch",
                "Sketch",
                "SKETCH",
                Some(
                    "Creates a 2D parametric sketch on a datum plane with constrained geometry and dimensions for downstream features.",
                ),
            ),
            (
                "spline",
                serde_json::json!({}),
                "Spline",
                "Curve",
                "SPLINE",
                Some(
                    "Creates a smooth 2D or 3D NURBS spline curve passing through or guided by control points.",
                ),
            ),
            (
                "extrude",
                serde_json::json!({}),
                "Extrude",
                "Operation",
                "EXTRUSION",
                Some(
                    "Extrudes a sketch or a picked face, as a new solid or to join or cut a part.",
                ),
            ),
            (
                "loft",
                serde_json::json!({}),
                "Loft",
                "Node",
                "VALUES",
                Some(
                    "Runs a solid or surface through two or more outlines or curves, along optional guide rails. Wire a point into top to end in a tip.",
                ),
            ),
            (
                "linkedpart",
                serde_json::json!({}),
                "Linkedpart",
                "Output",
                "VALUES",
                Some(
                    "Links an external .nodecraft file into this graph as a reusable part, staying in sync when the source file changes.",
                ),
            ),
            (
                "time",
                serde_json::json!({}),
                "Time",
                "Animate",
                "TIME",
                Some(
                    "Realtime playback clock driven on the animation thread. Outputs seconds, normalized phase (0..1), and frame number without re-evaluating CAD geometry.",
                ),
            ),
            (
                "sceneTransform",
                serde_json::json!({}),
                "Animate Transform",
                "Animate",
                "ANIMATE TRANSFORM",
                Some(
                    "Strictly realtime scene-graph transform driven on the animation thread. Moves or rotates GPU mesh instances with zero B-rep rebuilds or re-tessellation.",
                ),
            ),
            ("not-a-node", serde_json::json!({}), "Not A Node", "Node", "VALUES", None),
        ];
        for (node_type, values, title, badge, section, description) in cases {
            let node = node(node_type, values.clone());
            assert_eq!(node_title(&node), *title, "{node_type} title");
            assert_eq!(node_badge(&node), *badge, "{node_type} badge");
            assert_eq!(section_title(&node), *section, "{node_type} section");
            assert_eq!(node_description(&node).as_deref(), *description, "{node_type} description",);
        }
    }

    /// The transform gizmo's click asks the inspector to focus one field; the
    /// number entry takes the focus so the clicked axis or angle is the field
    /// the user is looking at.
    #[test]
    fn a_focus_request_focuses_the_number_entry() {
        let ctx = egui::Context::default();
        let mut value = 0.0;
        let mut focused = None;
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(248.0, 120.0),
                )),
                ..Default::default()
            },
            |ui| {
                ui.set_width(248.0);
                draw_number(
                    ui,
                    &mut value,
                    1.0,
                    None,
                    None,
                    nodecraft_node_contract::NumberKind::Unitless,
                    egui::Id::new(("inspector-number", "translate", "x")),
                    None,
                    true,
                );
                focused = ui.memory(|memory| memory.focused());
            },
        );
        output.textures_delta.clear();
        assert!(focused.is_some(), "a focus request focuses the number entry");
    }

    #[test]
    fn topology_list_reads_the_nodes_committed_face_references() {
        let node = node(
            "shell",
            serde_json::json!({"faces": [{"id": "face:2"}, {"id": "body:1:face:5"}]}),
        );
        assert_eq!(
            topology_reference_ids(&node, "faces"),
            vec!["face:2".to_owned(), "body:1:face:5".to_owned()],
        );
        assert!(topology_reference_ids(&node, "edges").is_empty());
    }

    #[test]
    fn script_node_known_specs_reads_controls_from_rhai_code() {
        let script = node(
            "script",
            serde_json::json!({
                "language": nodecraft_node_contract::DEFAULT_SCRIPT_LANGUAGE,
                "code": nodecraft_node_contract::DEFAULT_SCRIPT_CODE,
            }),
        );
        let specs = known_specs(&script);
        let keys: Vec<&str> = specs.iter().map(|spec| spec.key.as_str()).collect();
        assert_eq!(keys, ["width", "height", "hole_radius", "fillet_radius"]);

        let check = |idx: usize, label: &str, default: f64, min: f64, max: f64, step: f64| {
            let spec = &specs[idx];
            assert_eq!(spec.label, label);
            assert_eq!(spec.default, serde_json::json!(default));
            assert!(matches!(
                spec.widget,
                Widget::Number {
                    min: Some(actual_min),
                    max: Some(actual_max),
                    step: actual_step,
                    kind: nodecraft_node_contract::NumberKind::Length,
                } if (actual_min - min).abs() < 1e-9
                    && (actual_max - max).abs() < 1e-9
                    && (actual_step - step).abs() < 1e-9
            ));
        };
        check(0, "Width", 30.0, 2.0, 200.0, 0.5);
        check(1, "Height", 20.0, 2.0, 200.0, 0.5);
        check(2, "Hole Radius", 6.0, 0.0, 80.0, 0.5);
        check(3, "Fillet", 2.0, 0.0, 20.0, 0.25);
    }

    #[test]
    fn script_node_known_specs_supports_all_control_kinds() {
        let code = r#"fn controls() {
    [
        switch("chamfer_top", "Chamfer Top", true),
        text("tag", "Tag", "rev-a"),
        choice("profile", "Profile", "round", [["round", "Round"], ["square", "Square"]]),
        angle("twist", "Twist", 45.0, -180.0, 180.0, ()),
        number("spokes", "Spokes", 6, 1, 24, 1),
    ]
}
scx.box(10.0, 10.0, 10.0)"#;
        let script = node("script", serde_json::json!({ "language": "rhai", "code": code }));
        let specs = known_specs(&script);
        assert_eq!(specs.len(), 5);

        assert_eq!(specs[0].key, "chamfer_top");
        assert_eq!(specs[0].default, serde_json::json!(true));
        assert!(matches!(specs[0].widget, Widget::Switch));

        assert_eq!(specs[1].key, "tag");
        assert_eq!(specs[1].default, serde_json::json!("rev-a"));
        assert!(matches!(specs[1].widget, Widget::Text));

        assert_eq!(specs[2].key, "profile");
        assert_eq!(specs[2].default, serde_json::json!("round"));
        match &specs[2].widget {
            Widget::Choice(choices) => {
                assert_eq!(
                    choices,
                    &vec![
                        ("round".to_owned(), "Round".to_owned()),
                        ("square".to_owned(), "Square".to_owned()),
                    ]
                );
            }
            _ => panic!("expected Widget::Choice"),
        }

        assert_eq!(specs[3].key, "twist");
        assert_eq!(specs[3].default, serde_json::json!(45.0));
        assert!(matches!(
            specs[3].widget,
            Widget::Number {
                min: Some(-180.0),
                max: Some(180.0),
                step: 1.0,
                kind: nodecraft_node_contract::NumberKind::Angle,
            }
        ));

        assert_eq!(specs[4].key, "spokes");
        assert_eq!(specs[4].default, serde_json::json!(6.0));
        assert!(matches!(
            specs[4].widget,
            Widget::Number {
                min: Some(1.0),
                max: Some(24.0),
                step: 1.0,
                kind: nodecraft_node_contract::NumberKind::Unitless,
            }
        ));
    }

    #[test]
    fn script_node_reset_restores_control_defaults_and_preserves_code() {
        let code = nodecraft_node_contract::DEFAULT_SCRIPT_CODE;
        let script = node(
            "script",
            serde_json::json!({
                "name": "Mounting Plate",
                "language": "rhai",
                "code": code,
                "inputs": ["target", "item"],
                "outputs": ["shape"],
                "width": 95.0,
                "height": 42.0,
                "hole_radius": 12.0,
                "fillet_radius": 4.5,
            }),
        );
        let reset = reset_values(&script);
        assert!(reset.iter().any(|c| c.field == "width" && c.value == serde_json::json!(30.0)));
        assert!(reset.iter().any(|c| c.field == "height" && c.value == serde_json::json!(20.0)));
        assert!(
            reset.iter().any(|c| c.field == "hole_radius" && c.value == serde_json::json!(6.0))
        );
        assert!(
            reset.iter().any(|c| c.field == "fillet_radius" && c.value == serde_json::json!(2.0))
        );
        assert!(reset.iter().any(|c| c.field == "code" && c.value == serde_json::json!(code)));
        assert!(
            reset.iter().any(|c| c.field == "language" && c.value == serde_json::json!("rhai"))
        );
        assert!(
            reset
                .iter()
                .any(|c| c.field == "inputs" && c.value == serde_json::json!(["target", "item"]))
        );
        assert!(
            reset.iter().any(|c| c.field == "outputs" && c.value == serde_json::json!(["shape"]))
        );
        assert!(
            reset
                .iter()
                .any(|c| c.field == "name" && c.value == serde_json::json!("Mounting Plate"))
        );
    }

    #[test]
    fn script_node_title_uses_non_empty_name_and_falls_back_to_script() {
        let named = node("script", serde_json::json!({ "name": "  Hex Nut  " }));
        assert_eq!(node_title(&named), "Hex Nut");

        let blank = node("script", serde_json::json!({ "name": "   " }));
        assert_eq!(node_title(&blank), "Script");

        let unnamed = node("script", serde_json::json!({}));
        assert_eq!(node_title(&unnamed), "Script");
    }

    #[test]
    fn script_name_field_emits_name_change_on_edit() {
        let ctx = egui::Context::default();
        let script = node(
            "script",
            serde_json::json!({
                "name": "Old",
                "language": "rhai",
                "code": "scx.box(10.0, 10.0, 10.0)",
            }),
        );
        let base_raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(248.0, 400.0),
            )),
            ..Default::default()
        };

        let mut click_pos = egui::Pos2::ZERO;
        let run_show = |raw: egui::RawInput, click_pos: &mut egui::Pos2| -> Output {
            let mut out = Output::default();
            let mut frame = ctx.run_ui(raw, |ui| {
                ui.set_width(248.0);
                let top = ui.cursor().top();
                out = show(
                    ui,
                    &script,
                    &[],
                    None,
                    false,
                    false,
                    false,
                    false,
                    None,
                    false,
                    None,
                    None,
                    &std::collections::HashMap::new(),
                );
                *click_pos = egui::pos2(180.0, top + 28.0);
            });
            frame.textures_delta.clear();
            out
        };

        // Frame 0: initial layout so egui registers widget rects.
        let _ = run_show(base_raw.clone(), &mut click_pos);

        // Frame 1: click inside the Name TextEdit in the control column.
        let mut click_raw = base_raw.clone();
        click_raw.events.push(egui::Event::PointerMoved(click_pos));
        click_raw.events.push(egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        });
        click_raw.events.push(egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        });
        let _ = run_show(click_raw, &mut click_pos);

        // Frame 2: type into the focused Name TextEdit.
        let mut type_raw = base_raw;
        type_raw.events.push(egui::Event::Text("2".to_owned()));
        let output = run_show(type_raw, &mut click_pos);
        assert!(
            output
                .changes
                .iter()
                .any(|change| change.field == "name" && change.value == serde_json::json!("Old2")),
            "expected name change in {:?}",
            output.changes,
        );
    }

    #[test]
    fn math_node_known_specs_tracks_formula_variables() {
        let math = node(
            "math",
            serde_json::json!({
                "expression": "a + b + c + thing",
            }),
        );
        let keys: Vec<String> = known_specs(&math).into_iter().map(|spec| spec.key).collect();
        assert_eq!(keys, vec!["expression", "a", "b", "c", "thing"]);
    }
}
