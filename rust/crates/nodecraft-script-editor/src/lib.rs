pub mod highlight;

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Severity of a script lint or compiler diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
}

/// A 1-based line/column diagnostic attached to a script buffer.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScriptDiagnostic {
    pub line: usize,
    pub column: usize,
    pub end_column: Option<usize>,
    pub severity: DiagnosticSeverity,
    pub message: String,
}

/// Caret location tracked in both char offset and 1-based line/column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorCaret {
    pub char_offset: usize,
    pub line: usize,
    pub column: usize,
}

impl Default for EditorCaret {
    fn default() -> Self {
        Self { char_offset: 0, line: 1, column: 1 }
    }
}

impl EditorCaret {
    /// Computes caret line/column from a char offset in `text`.
    pub fn from_char_offset(text: &str, char_offset: usize) -> Self {
        let clamped = char_offset.min(text.chars().count());
        let (line, column) = char_offset_to_line_col(text, clamped);
        Self { char_offset: clamped, line, column }
    }
}

/// Active text selection tracked in char offsets, 1-based line/columns, and slice text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditorSelection {
    pub start_char: usize,
    pub end_char: usize,
    pub start_line: usize,
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub text: String,
}

mod color32_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(color: &egui::Color32, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        color.to_array().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<egui::Color32, D::Error>
    where
        D: Deserializer<'de>,
    {
        let [r, g, b, a] = <[u8; 4]>::deserialize(deserializer)?;
        Ok(egui::Color32::from_rgba_unmultiplied(r, g, b, a))
    }
}

/// Color theme for [`ScriptEditor`] and Rhai syntax highlighting.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EditorTheme {
    #[serde(with = "color32_serde")]
    pub background: egui::Color32,
    #[serde(with = "color32_serde")]
    pub gutter_bg: egui::Color32,
    #[serde(with = "color32_serde")]
    pub gutter_text: egui::Color32,
    #[serde(with = "color32_serde")]
    pub active_line_bg: egui::Color32,
    #[serde(with = "color32_serde")]
    pub border: egui::Color32,
    #[serde(with = "color32_serde")]
    pub text: egui::Color32,
    #[serde(with = "color32_serde")]
    pub muted: egui::Color32,
    #[serde(with = "color32_serde")]
    pub accent: egui::Color32,
    #[serde(with = "color32_serde")]
    pub error: egui::Color32,
    #[serde(with = "color32_serde")]
    pub warning: egui::Color32,
    #[serde(with = "color32_serde")]
    pub keyword: egui::Color32,
    #[serde(with = "color32_serde")]
    pub function: egui::Color32,
    #[serde(with = "color32_serde")]
    pub string: egui::Color32,
    #[serde(with = "color32_serde")]
    pub number: egui::Color32,
    #[serde(with = "color32_serde")]
    pub comment: egui::Color32,
    #[serde(with = "color32_serde")]
    pub operator: egui::Color32,
}

impl Default for EditorTheme {
    fn default() -> Self {
        Self::dark()
    }
}

impl EditorTheme {
    /// Clean dark IDE theme for Rhai script editing.
    pub fn dark() -> Self {
        Self {
            background: egui::Color32::from_rgb(24, 26, 31),
            gutter_bg: egui::Color32::from_rgb(20, 22, 27),
            gutter_text: egui::Color32::from_rgb(98, 106, 122),
            active_line_bg: egui::Color32::from_rgb(34, 38, 46),
            border: egui::Color32::from_rgb(46, 52, 64),
            text: egui::Color32::from_rgb(226, 230, 238),
            muted: egui::Color32::from_rgb(134, 142, 158),
            accent: egui::Color32::from_rgb(91, 158, 255),
            error: egui::Color32::from_rgb(242, 109, 109),
            warning: egui::Color32::from_rgb(229, 181, 103),
            keyword: egui::Color32::from_rgb(199, 146, 234),
            function: egui::Color32::from_rgb(130, 170, 255),
            string: egui::Color32::from_rgb(195, 232, 141),
            number: egui::Color32::from_rgb(247, 140, 108),
            comment: egui::Color32::from_rgb(105, 112, 128),
            operator: egui::Color32::from_rgb(137, 221, 255),
        }
    }
}

#[derive(Clone, Debug, Default)]
struct HighlightCache {
    key: Option<HighlightCacheKey>,
    job: Option<Arc<egui::text::LayoutJob>>,
}

impl PartialEq for HighlightCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HighlightCacheKey {
    code_hash: u64,
    wrap_width_bits: u32,
    font_size_bits: u32,
    extras_hash: u64,
}

/// Persistent draft and caret/selection state for an open script editor session.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScriptEditorState {
    pub node_id: String,
    pub name: String,
    pub language: String,
    pub code: String,
    pub committed_code: String,
    pub caret: EditorCaret,
    pub selection: Option<EditorSelection>,
    pub diagnostics: Vec<ScriptDiagnostic>,
    #[serde(skip)]
    highlight_cache: HighlightCache,
}

impl ScriptEditorState {
    /// Opens an editor state initialized with committed code.
    pub fn open(
        node_id: impl Into<String>,
        name: impl Into<String>,
        language: impl Into<String>,
        code: impl Into<String>,
    ) -> Self {
        let initial_code = code.into();
        Self {
            node_id: node_id.into(),
            name: name.into(),
            language: language.into(),
            committed_code: initial_code.clone(),
            code: initial_code,
            caret: EditorCaret::default(),
            selection: None,
            diagnostics: Vec::new(),
            highlight_cache: HighlightCache::default(),
        }
    }

    /// Synchronizes external node title and committed code without overwriting dirty drafts.
    pub fn sync_committed(&mut self, name: &str, committed_code: &str) {
        if self.name != name {
            self.name = name.to_owned();
        }
        let was_dirty = self.is_dirty();
        if committed_code != self.committed_code {
            self.committed_code = committed_code.to_owned();
            if !was_dirty {
                self.code = committed_code.to_owned();
                self.caret = EditorCaret::from_char_offset(&self.code, self.caret.char_offset);
                self.selection = None;
            }
        }
    }

    /// Updates the active script language (invalidating highlight cache on change).
    pub fn set_language(&mut self, language: &str) {
        if self.language != language {
            self.language = language.to_owned();
            self.highlight_cache = HighlightCache::default();
        }
    }

    /// Returns `true` when the live buffer differs from the last committed code.
    pub fn is_dirty(&self) -> bool {
        self.code != self.committed_code
    }

    /// Marks the current draft buffer as committed.
    pub fn mark_committed(&mut self) {
        self.committed_code = self.code.clone();
    }

    /// Replaces `[start_char, end_char)` in char coordinates, moves the caret, and clears selection.
    pub fn apply_range_edit(
        &mut self,
        start_char: usize,
        end_char: usize,
        replacement: &str,
    ) -> Result<(), String> {
        if start_char > end_char {
            return Err(format!(
                "invalid char range: start_char ({start_char}) > end_char ({end_char})"
            ));
        }
        let char_len = self.code.chars().count();
        if end_char > char_len {
            return Err(format!("char range end ({end_char}) exceeds buffer length ({char_len})"));
        }

        let start_byte = char_offset_to_byte_offset(&self.code, start_char);
        let end_byte = char_offset_to_byte_offset(&self.code, end_char);
        self.code.replace_range(start_byte..end_byte, replacement);

        let new_caret_char = start_char + replacement.chars().count();
        self.caret = EditorCaret::from_char_offset(&self.code, new_caret_char);
        self.selection = None;
        Ok(())
    }

    /// Returns a JSON snapshot of the editor buffer, caret, selection, and diagnostics.
    pub fn snapshot_json(&self) -> serde_json::Value {
        serde_json::json!({
            "node_id": self.node_id,
            "name": self.name,
            "language": self.language,
            "code": self.code,
            "dirty": self.is_dirty(),
            "caret": self.caret,
            "selection": self.selection,
            "diagnostics": self.diagnostics,
        })
    }
}

/// Per-frame events emitted by [`ScriptEditor::show`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptEditorOutput {
    pub code_changed: bool,
    pub apply_requested: bool,
    pub close_requested: bool,
    pub language_changed: Option<String>,
}

/// Self-contained egui code editor widget for NodeCraft scripts.
pub struct ScriptEditor;

impl ScriptEditor {
    /// Renders the script editor inside `rect` and updates caret/selection state.
    pub fn show(
        ui: &mut egui::Ui,
        rect: egui::Rect,
        theme: &EditorTheme,
        state: &mut ScriptEditorState,
    ) -> ScriptEditorOutput {
        let mut output = ScriptEditorOutput::default();
        if rect.width() <= 1.0 || rect.height() <= 1.0 {
            return output;
        }

        let editor_id = egui::Id::new(("nodecraft-script-editor-input", &state.node_id));

        ui.scope_builder(egui::UiBuilder::new().max_rect(rect), |ui| {
            ui.set_clip_rect(rect);
            let painter = ui.painter();
            painter.rect_filled(rect, 4.0, theme.background);
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0, theme.border),
                egui::StrokeKind::Inside,
            );

            let toolbar_height = 38.0_f32.min(rect.height());
            let diag_height = if state.diagnostics.is_empty() {
                0.0
            } else {
                let needed = state.diagnostics.len() as f32 * 20.0 + 10.0;
                needed.clamp(28.0, 68.0).min((rect.height() - toolbar_height).max(0.0))
            };

            let toolbar_rect = egui::Rect::from_min_max(
                rect.min,
                egui::pos2(rect.max.x, rect.min.y + toolbar_height),
            );
            let code_rect = egui::Rect::from_min_max(
                egui::pos2(rect.min.x, toolbar_rect.max.y),
                egui::pos2(rect.max.x, (rect.max.y - diag_height).max(toolbar_rect.max.y)),
            );
            let diag_rect =
                egui::Rect::from_min_max(egui::pos2(rect.min.x, code_rect.max.y), rect.max);

            show_toolbar(ui, toolbar_rect, theme, state, &mut output);

            if code_rect.height() > 2.0 {
                show_code_area(ui, code_rect, editor_id, theme, state, &mut output);
            }

            if diag_height > 2.0 {
                show_diagnostics_strip(ui, diag_rect, editor_id, theme, state);
            }
        });

        output
    }
}

fn show_toolbar(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    theme: &EditorTheme,
    state: &ScriptEditorState,
    output: &mut ScriptEditorOutput,
) {
    ui.painter().rect_filled(rect, 0.0, theme.gutter_bg);
    ui.painter().line_segment(
        [egui::pos2(rect.min.x, rect.max.y), egui::pos2(rect.max.x, rect.max.y)],
        egui::Stroke::new(1.0, theme.border),
    );

    let inner = rect.shrink2(egui::vec2(12.0, 6.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 8.0;

            let back_btn =
                egui::Button::new(egui::RichText::new("← Graph").size(12.0).color(theme.text))
                    .fill(theme.active_line_bg)
                    .stroke(egui::Stroke::new(1.0, theme.border))
                    .corner_radius(4.0)
                    .min_size(egui::vec2(0.0, 24.0));
            if ui.add(back_btn).clicked() {
                output.close_requested = true;
            }

            let title =
                if state.name.trim().is_empty() { "(untitled)" } else { state.name.as_str() };
            ui.label(egui::RichText::new(title).size(13.0).strong().color(theme.text));

            let active_lang =
                if state.language.trim().is_empty() { "rhai" } else { state.language.as_str() };
            egui::Frame::new()
                .fill(theme.active_line_bg)
                .stroke(egui::Stroke::new(1.0, theme.border))
                .corner_radius(5.0)
                .inner_margin(egui::Margin::same(2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        for (id, label) in [("rhai", "Rhai"), ("partdown", "PartDown")] {
                            let selected = active_lang == id;
                            let fill =
                                if selected { theme.accent } else { egui::Color32::TRANSPARENT };
                            let text_color = if selected { theme.gutter_bg } else { theme.muted };
                            let btn = egui::Button::new(
                                egui::RichText::new(label).size(11.0).strong().color(text_color),
                            )
                            .fill(fill)
                            .stroke(egui::Stroke::NONE)
                            .corner_radius(3.0)
                            .min_size(egui::vec2(0.0, 20.0));
                            if ui.add(btn).clicked() && !selected {
                                output.language_changed = Some(id.to_owned());
                            }
                        }
                    });
                });

            if state.is_dirty() {
                let (dot_rect, _) =
                    ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                ui.painter().circle_filled(dot_rect.center(), 3.5, theme.warning);
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;

                let dirty = state.is_dirty();
                let apply_fill = if dirty { theme.accent } else { theme.active_line_bg };
                let apply_text = if dirty { theme.gutter_bg } else { theme.muted };
                let apply_btn = egui::Button::new(
                    egui::RichText::new("Apply").size(12.0).strong().color(apply_text),
                )
                .fill(apply_fill)
                .stroke(egui::Stroke::new(1.0, if dirty { theme.accent } else { theme.border }))
                .corner_radius(4.0)
                .min_size(egui::vec2(56.0, 24.0));
                if ui.add(apply_btn).on_hover_text("Apply changes (Cmd+S / Cmd+Enter)").clicked() {
                    output.apply_requested = true;
                }

                ui.label(
                    egui::RichText::new(format!(
                        "Ln {}, Col {}",
                        state.caret.line, state.caret.column
                    ))
                    .size(11.5)
                    .monospace()
                    .color(theme.muted),
                );

                let errors = state
                    .diagnostics
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Error)
                    .count();
                let warnings = state
                    .diagnostics
                    .iter()
                    .filter(|d| d.severity == DiagnosticSeverity::Warning)
                    .count();
                if warnings > 0 {
                    ui.label(
                        egui::RichText::new(format!("{warnings}W"))
                            .size(11.5)
                            .monospace()
                            .color(theme.warning),
                    );
                }
                if errors > 0 {
                    ui.label(
                        egui::RichText::new(format!("{errors}E"))
                            .size(11.5)
                            .monospace()
                            .color(theme.error),
                    );
                }
            });
        });
    });
}

fn show_code_area(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    editor_id: egui::Id,
    theme: &EditorTheme,
    state: &mut ScriptEditorState,
    output: &mut ScriptEditorOutput,
) {
    let was_focused = ui.ctx().memory(|m| m.has_focus(editor_id));
    if was_focused {
        let apply_shortcut = ui.ctx().input_mut(|input| {
            input.consume_key(egui::Modifiers::COMMAND, egui::Key::S)
                || input.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter)
                || input.consume_key(egui::Modifiers::CTRL, egui::Key::S)
                || input.consume_key(egui::Modifiers::CTRL, egui::Key::Enter)
        });
        if apply_shortcut {
            output.apply_requested = true;
        }

        let tab_pressed = ui.ctx().input_mut(|input| {
            let consumed = input.consume_key(egui::Modifiers::NONE, egui::Key::Tab);
            if consumed {
                input.events.retain(|ev| !matches!(ev, egui::Event::Text(t) if t == "\t"));
            }
            consumed
        });
        if tab_pressed {
            let range = egui::TextEdit::load_state(ui.ctx(), editor_id)
                .and_then(|s| s.cursor.char_range())
                .unwrap_or_else(|| {
                    egui::text::CCursorRange::one(egui::text::CCursor::new(state.caret.char_offset))
                });
            let primary_idx: usize = range.primary.index.into();
            let secondary_idx: usize = range.secondary.index.into();
            let start_char = primary_idx.min(secondary_idx);
            let end_char = primary_idx.max(secondary_idx);
            if state.apply_range_edit(start_char, end_char, "    ").is_ok() {
                output.code_changed = true;
                sync_egui_caret(ui.ctx(), editor_id, state.caret.char_offset);
            }
        }

        let enter_pressed = ui.ctx().input_mut(|input| {
            let consumed = input.consume_key(egui::Modifiers::NONE, egui::Key::Enter);
            if consumed {
                input
                    .events
                    .retain(|ev| !matches!(ev, egui::Event::Text(t) if t == "\n" || t == "\r"));
            }
            consumed
        });
        if enter_pressed {
            let range = egui::TextEdit::load_state(ui.ctx(), editor_id)
                .and_then(|s| s.cursor.char_range())
                .unwrap_or_else(|| {
                    egui::text::CCursorRange::one(egui::text::CCursor::new(state.caret.char_offset))
                });
            let primary_idx: usize = range.primary.index.into();
            let secondary_idx: usize = range.secondary.index.into();
            let start_char = primary_idx.min(secondary_idx);
            let end_char = primary_idx.max(secondary_idx);
            let indent = auto_indent_for_enter(&state.code, start_char);
            let replacement = format!("\n{indent}");
            if state.apply_range_edit(start_char, end_char, &replacement).is_ok() {
                output.code_changed = true;
                sync_egui_caret(ui.ctx(), editor_id, state.caret.char_offset);
            }
        }
    }

    let font_id = egui::FontId::monospace(13.0);
    let (char_width, font_row_height) =
        ui.fonts_mut(|f| (f.glyph_width(&font_id, ' ').max(6.0), f.row_height(&font_id).max(14.0)));
    let row_height = (font_id.size * 1.48).round().max(font_row_height);
    let line_count = state.code.split('\n').count().max(1);
    let digits = (line_count.ilog10() as usize + 1).max(2);
    let gutter_width = digits as f32 * char_width + 26.0;

    let inner_rect = rect.shrink2(egui::vec2(1.0, 1.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner_rect), |ui| {
        ui.set_clip_rect(inner_rect);
        egui::ScrollArea::vertical()
            .id_salt(("nodecraft-script-editor-scroll", &state.node_id))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;

                    let gutter_origin = ui.cursor().min;
                    ui.add_space(gutter_width);

                    let active_bg_idx = ui.painter().add(egui::Shape::Noop);
                    let indent_guides_idx = ui.painter().add(egui::Shape::Noop);
                    ui.add_space(10.0);

                    let ScriptEditorState { code, language, diagnostics, highlight_cache, .. } =
                        state;

                    let font_for_layouter = font_id.clone();
                    let mut layouter =
                        |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap_width: f32| {
                            layout_script_galley(
                                ui,
                                highlight_cache,
                                buf.as_str(),
                                language,
                                diagnostics,
                                theme,
                                &font_for_layouter,
                                wrap_width,
                            )
                        };

                    let available_width = ui.available_width().max(40.0);
                    let text_output = egui::TextEdit::multiline(code)
                        .id(editor_id)
                        .code_editor()
                        .font(font_id.clone())
                        .frame(egui::Frame::NONE)
                        .margin(egui::Margin { left: 0, right: 12, top: 8, bottom: 12 })
                        .desired_width(f32::INFINITY)
                        .min_size(egui::vec2(available_width, inner_rect.height()))
                        .lock_focus(true)
                        .layouter(&mut layouter)
                        .show(ui);

                    if text_output.response.changed() {
                        output.code_changed = true;
                    }

                    let active_range =
                        text_output.cursor_range.or_else(|| text_output.state.cursor.char_range());
                    update_caret_and_selection(state, active_range);

                    let content_bottom = text_output
                        .response
                        .rect
                        .bottom()
                        .max(gutter_origin.y + inner_rect.height());
                    let gutter_rect = egui::Rect::from_min_max(
                        gutter_origin,
                        egui::pos2(gutter_origin.x + gutter_width, content_bottom),
                    );
                    paint_gutter_and_active_line(
                        ui.painter(),
                        gutter_rect,
                        inner_rect.right(),
                        active_bg_idx,
                        indent_guides_idx,
                        &text_output.galley,
                        text_output.galley_pos,
                        &state.code,
                        char_width,
                        row_height,
                        &font_id,
                        theme,
                        state.caret.line,
                        &state.diagnostics,
                    );
                });
            });
    });
}

fn show_diagnostics_strip(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    editor_id: egui::Id,
    theme: &EditorTheme,
    state: &mut ScriptEditorState,
) {
    ui.painter().rect_filled(rect, 0.0, theme.gutter_bg);
    ui.painter().line_segment(
        [egui::pos2(rect.min.x, rect.min.y), egui::pos2(rect.max.x, rect.min.y)],
        egui::Stroke::new(1.0, theme.border),
    );

    let inner = rect.shrink2(egui::vec2(8.0, 4.0));
    ui.scope_builder(egui::UiBuilder::new().max_rect(inner), |ui| {
        ui.set_clip_rect(inner);
        egui::ScrollArea::vertical()
            .id_salt(("nodecraft-script-diag-scroll", &state.node_id))
            .max_height(68.0)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let mut jump_target: Option<(usize, usize)> = None;
                for diag in &state.diagnostics {
                    let color = match diag.severity {
                        DiagnosticSeverity::Error => theme.error,
                        DiagnosticSeverity::Warning => theme.warning,
                    };
                    let label = format!("L{}:{} {}", diag.line, diag.column, diag.message);
                    let resp = ui.add(
                        egui::Label::new(
                            egui::RichText::new(label).size(11.5).monospace().color(color),
                        )
                        .sense(egui::Sense::click()),
                    );
                    if resp.clicked() {
                        jump_target = Some((diag.line, diag.column));
                    }
                }
                if let Some((line, column)) = jump_target {
                    let char_off = line_col_to_char_offset(&state.code, line, column);
                    state.caret = EditorCaret::from_char_offset(&state.code, char_off);
                    state.selection = None;
                    sync_egui_caret(ui.ctx(), editor_id, state.caret.char_offset);
                    ui.ctx().memory_mut(|m| m.request_focus(editor_id));
                }
            });
    });
}

fn sync_egui_caret(ctx: &egui::Context, editor_id: egui::Id, char_offset: usize) {
    if let Some(mut text_state) = egui::TextEdit::load_state(ctx, editor_id) {
        let cursor = egui::text::CCursor::new(char_offset);
        text_state.cursor.set_char_range(Some(egui::text::CCursorRange::one(cursor)));
        text_state.store(ctx, editor_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn layout_script_galley(
    ui: &egui::Ui,
    highlight_cache: &mut HighlightCache,
    text: &str,
    language: &str,
    diagnostics: &[ScriptDiagnostic],
    theme: &EditorTheme,
    font_id: &egui::FontId,
    wrap_width: f32,
) -> Arc<egui::Galley> {
    let job =
        cached_layout_job(highlight_cache, text, language, diagnostics, theme, font_id, wrap_width);
    let mut galley = ui.fonts_mut(|f| f.layout_job((*job).clone()));
    let char_width = ui.fonts_mut(|f| f.glyph_width(font_id, ' '));
    apply_hanging_indent(ui, &mut galley, &job, text, char_width, wrap_width);
    galley
}

fn leading_indent_columns(line: &str) -> usize {
    let mut cols = 0usize;
    for ch in line.chars() {
        match ch {
            ' ' => cols += 1,
            '\t' => cols += 4,
            _ => break,
        }
    }
    cols
}

/// Returns the stack of unclosed `(`, `{`, `[` delimiters and their 0-based
/// visual columns in `slice`, skipping string literals and `//` or `#` comments.
fn unclosed_delimiters_in_line(slice: &str) -> Vec<(char, usize)> {
    let mut stack: Vec<(char, usize)> = Vec::new();
    let mut chars = slice.chars().peekable();
    let mut col = 0usize;
    let mut in_string: Option<char> = None;
    let mut escaped = false;

    while let Some(ch) = chars.next() {
        let width = if ch == '\t' { 4 } else { 1 };
        if let Some(quote) = in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == quote {
                in_string = None;
            }
            col += width;
            continue;
        }
        if ch == '#' && chars.peek() != Some(&'{') {
            break;
        }
        if ch == '/' && chars.peek() == Some(&'/') {
            break;
        }
        if matches!(ch, '"' | '\'' | '`') {
            in_string = Some(ch);
            col += width;
            continue;
        }
        match ch {
            '(' | '{' | '[' => stack.push((ch, col)),
            ')' => {
                if let Some(pos) = stack.iter().rposition(|&(d, _)| d == '(') {
                    stack.truncate(pos);
                }
            }
            '}' => {
                if let Some(pos) = stack.iter().rposition(|&(d, _)| d == '{') {
                    stack.truncate(pos);
                }
            }
            ']' => {
                if let Some(pos) = stack.iter().rposition(|&(d, _)| d == '[') {
                    stack.truncate(pos);
                }
            }
            _ => {}
        }
        col += width;
    }
    stack
}

/// Computes the hanging-indent column for wrapped continuation rows of `line`
/// after its first wrapped row (`first_row_chars` characters).
///
/// If the first row leaves an opening `(` or `{` unclosed (e.g. a function call
/// with arguments or an inline block/map), continuation rows align right after
/// that opening delimiter (`col + 1`). Otherwise they align to the logical
/// line's leading indentation.
fn continuation_indent_columns(line: &str, first_row_chars: usize) -> usize {
    let base = leading_indent_columns(line);
    let prefix_end =
        line.char_indices().nth(first_row_chars).map_or(line.len(), |(byte_idx, _)| byte_idx);
    let open = unclosed_delimiters_in_line(&line[..prefix_end]);
    if let Some(&(_, col)) = open.iter().find(|&&(d, _)| matches!(d, '(' | '{')) {
        return (col + 1).max(base);
    }
    if let Some(&(_, col)) = open.first() {
        return (col + 1).max(base);
    }
    base
}

fn detect_indent_unit(code: &str) -> usize {
    for line in code.lines() {
        let cols = leading_indent_columns(line);
        if cols > 0 && cols <= 4 {
            return cols;
        }
    }
    2
}

/// Computes the indentation string inserted after pressing `Enter` at `caret_char`.
fn auto_indent_for_enter(code: &str, caret_char: usize) -> String {
    let byte_pos = char_offset_to_byte_offset(code, caret_char);
    let line_start = code[..byte_pos].rfind('\n').map_or(0, |idx| idx + 1);
    let before = &code[line_start..byte_pos];
    let base = leading_indent_columns(before);
    let open = unclosed_delimiters_in_line(before);
    let target_cols = if before.trim_end().ends_with('{') {
        base + detect_indent_unit(code)
    } else if let Some(&(_, col)) = open.iter().rev().find(|&&(d, _)| d == '(') {
        col + 1
    } else if let Some(&(_, col)) = open.last() {
        col + 1
    } else {
        base
    };
    " ".repeat(target_cols)
}

/// Slices `job` to byte range `start..end` with a new `max_width`.
fn slice_layout_job(
    job: &egui::text::LayoutJob,
    start: usize,
    end: usize,
    max_width: f32,
) -> egui::text::LayoutJob {
    let mut sub = job.clone();
    sub.text = job.text[start..end].to_owned();
    sub.sections.clear();
    sub.wrap.max_width = max_width;
    let start_idx = egui::text::ByteIndex(start);
    let end_idx = egui::text::ByteIndex(end);
    for sec in &job.sections {
        let s = sec.byte_range.start.max(start_idx);
        let e = sec.byte_range.end.min(end_idx);
        if s < e {
            sub.sections.push(egui::text::LayoutSection {
                leading_space: 0.0,
                byte_range: egui::text::ByteIndex(s.0 - start)..egui::text::ByteIndex(e.0 - start),
                format: sec.format.clone(),
            });
        }
    }
    sub
}

fn apply_hanging_indent(
    ui: &egui::Ui,
    galley: &mut Arc<egui::Galley>,
    job: &egui::text::LayoutJob,
    text: &str,
    char_width: f32,
    wrap_width: f32,
) {
    if galley.rows.is_empty() || !wrap_width.is_finite() || wrap_width <= 0.0 {
        return;
    }

    // Map each logical line to its byte span in `text`.
    let mut line_spans: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    for line in text.split('\n') {
        let end = cursor + line.len();
        line_spans.push((cursor, end));
        cursor = (end + 1).min(text.len());
    }

    // Group rows by logical line.
    let mut line_groups: Vec<(usize, usize, usize)> = Vec::new(); // (logical_line_idx, start_row, end_row_excl)
    let mut logical_line_idx = 0usize;
    let mut group_start = 0usize;
    for (row_idx, row) in galley.rows.iter().enumerate() {
        if row.ends_with_newline {
            line_groups.push((logical_line_idx, group_start, row_idx + 1));
            logical_line_idx += 1;
            group_start = row_idx + 1;
        }
    }
    if group_start < galley.rows.len() {
        line_groups.push((logical_line_idx, group_start, galley.rows.len()));
    }

    let galley_mut = Arc::make_mut(galley);
    let old_rows = std::mem::take(&mut galley_mut.rows);
    let mut new_rows: Vec<egui::epaint::text::PlacedRow> = Vec::with_capacity(old_rows.len());
    let mut y = 0.0_f32;
    let mut max_x = 0.0_f32;
    let mut old_iter = old_rows.into_iter();

    for (line_idx, start_row, end_row) in line_groups {
        let count = end_row - start_row;
        let mut group: Vec<egui::epaint::text::PlacedRow> =
            (0..count).filter_map(|_| old_iter.next()).collect();
        if group.is_empty() {
            continue;
        }

        if group.len() == 1 {
            let mut row = group.remove(0);
            row.pos.y = y;
            y += row.row.size.y;
            max_x = max_x.max(row.pos.x + row.row.size.x);
            new_rows.push(row);
            continue;
        }

        let (line_start, line_end) = line_spans.get(line_idx).copied().unwrap_or((0, 0));
        let line_str = &text[line_start..line_end];
        let first_row = group.remove(0);
        let first_row_chars = first_row.row.glyphs.len();
        let indent_cols = continuation_indent_columns(line_str, first_row_chars);

        let mut first_placed = first_row;
        first_placed.pos.y = y;
        y += first_placed.row.size.y;
        max_x = max_x.max(first_placed.pos.x + first_placed.row.size.x);
        new_rows.push(first_placed);

        if indent_cols == 0 {
            for mut row in group {
                row.pos.y = y;
                y += row.row.size.y;
                max_x = max_x.max(row.pos.x + row.row.size.x);
                new_rows.push(row);
            }
            continue;
        }

        let desired_shift = (indent_cols as f32 * char_width).min(wrap_width * 0.45).round();
        let needs_rewrap = group.iter().any(|r| desired_shift + r.row.size.x > wrap_width + 0.5);

        if needs_rewrap {
            let cont_start_rel = line_str
                .char_indices()
                .nth(first_row_chars)
                .map_or(line_str.len(), |(byte_idx, _)| byte_idx);
            let cont_start = line_start + cont_start_rel;
            let ended_with_newline = group.last().is_some_and(|r| r.ends_with_newline);
            let cont_width = (wrap_width - desired_shift).max(char_width * 10.0);
            let sub_job = slice_layout_job(job, cont_start, line_end, cont_width);
            let sub_galley = ui.fonts_mut(|f| f.layout_job(sub_job));
            let sub_len = sub_galley.rows.len();
            for (i, sub_row) in sub_galley.rows.iter().enumerate() {
                let mut placed = sub_row.clone();
                placed.pos.x = desired_shift;
                placed.pos.y = y;
                placed.ends_with_newline = ended_with_newline && i + 1 == sub_len;
                y += placed.row.size.y;
                max_x = max_x.max(placed.pos.x + placed.row.size.x);
                new_rows.push(placed);
            }
        } else {
            for mut row in group {
                let shift = desired_shift.min((wrap_width - row.row.size.x).max(0.0)).round();
                row.pos.x += shift;
                row.pos.y = y;
                y += row.row.size.y;
                max_x = max_x.max(row.pos.x + row.row.size.x);
                new_rows.push(row);
            }
        }
    }

    galley_mut.rows = new_rows;
    galley_mut.rect.max.x = galley_mut.rect.max.x.max(max_x);
    galley_mut.rect.max.y = y;
    galley_mut.mesh_bounds.max.x = galley_mut.mesh_bounds.max.x.max(max_x);
    galley_mut.mesh_bounds.max.y = galley_mut.mesh_bounds.max.y.max(y);
}

#[allow(clippy::too_many_arguments)]
fn paint_gutter_and_active_line(
    painter: &egui::Painter,
    gutter_rect: egui::Rect,
    code_right: f32,
    active_bg_idx: egui::layers::ShapeIdx,
    indent_guides_idx: egui::layers::ShapeIdx,
    galley: &egui::Galley,
    galley_pos: egui::Pos2,
    code: &str,
    char_width: f32,
    fallback_row_height: f32,
    font_id: &egui::FontId,
    theme: &EditorTheme,
    active_line: usize,
    diagnostics: &[ScriptDiagnostic],
) {
    painter.rect_filled(gutter_rect, 0.0, theme.gutter_bg);
    painter.line_segment(
        [
            egui::pos2(gutter_rect.max.x, gutter_rect.min.y),
            egui::pos2(gutter_rect.max.x, gutter_rect.max.y),
        ],
        egui::Stroke::new(1.0, theme.border),
    );

    let mut active_top: Option<f32> = None;
    let mut active_bottom: Option<f32> = None;
    let mut guide_shapes = Vec::new();
    let guide_color = egui::Color32::from_rgba_unmultiplied(
        theme.border.r(),
        theme.border.g(),
        theme.border.b(),
        45,
    );
    let guide_stroke = egui::Stroke::new(1.0, guide_color);

    if galley.rows.is_empty() {
        let y_top = galley_pos.y;
        let y_bottom = galley_pos.y + fallback_row_height;
        draw_gutter_line_marker(
            painter,
            gutter_rect,
            1,
            (y_top + y_bottom) * 0.5,
            font_id,
            theme,
            active_line == 1,
            line_diagnostic_severity(diagnostics, 1),
        );
        if active_line == 1 {
            active_top = Some(y_top);
            active_bottom = Some(y_bottom);
        }
    } else {
        let line_indents: Vec<usize> = code.split('\n').map(leading_indent_columns).collect();
        let mut logical_line = 1usize;
        let mut is_line_start = true;
        for row in &galley.rows {
            let row_top = galley_pos.y + row.pos.y;
            let row_bottom = row_top + row.row.size.y;
            if logical_line == active_line {
                active_top = Some(active_top.map_or(row_top, |t| t.min(row_top)));
                active_bottom = Some(active_bottom.map_or(row_bottom, |b| b.max(row_bottom)));
            }
            if is_line_start {
                draw_gutter_line_marker(
                    painter,
                    gutter_rect,
                    logical_line,
                    (row_top + row_bottom) * 0.5,
                    font_id,
                    theme,
                    logical_line == active_line,
                    line_diagnostic_severity(diagnostics, logical_line),
                );
            }

            let indent_cols = line_indents.get(logical_line - 1).copied().unwrap_or(0);
            push_row_indent_guides(
                &mut guide_shapes,
                galley_pos.x,
                row_top,
                row_bottom,
                row.pos.x,
                is_line_start,
                indent_cols,
                char_width,
                guide_stroke,
            );

            is_line_start = row.ends_with_newline;
            if is_line_start {
                logical_line += 1;
            }
        }
    }

    if let (Some(top), Some(bottom)) = (active_top, active_bottom)
        && code_right > gutter_rect.max.x
    {
        let active_rect = egui::Rect::from_min_max(
            egui::pos2(gutter_rect.max.x + 1.0, top),
            egui::pos2(code_right, bottom),
        );
        painter
            .set(active_bg_idx, egui::Shape::rect_filled(active_rect, 0.0, theme.active_line_bg));
    }
    if !guide_shapes.is_empty() {
        painter.set(indent_guides_idx, egui::Shape::Vec(guide_shapes));
    }
}

#[allow(clippy::too_many_arguments)]
fn push_row_indent_guides(
    guide_shapes: &mut Vec<egui::Shape>,
    galley_x: f32,
    row_top: f32,
    row_bottom: f32,
    row_pos_x: f32,
    is_line_start: bool,
    indent_cols: usize,
    char_width: f32,
    guide_stroke: egui::Stroke,
) {
    if indent_cols < 4 {
        return;
    }
    let text_start_offset = if is_line_start { indent_cols as f32 * char_width } else { row_pos_x };
    let mut col = 0usize;
    while col + 4 <= indent_cols {
        let offset_x = col as f32 * char_width;
        if offset_x + 1.0 < text_start_offset {
            let x = galley_x + offset_x;
            guide_shapes.push(egui::Shape::line_segment(
                [egui::pos2(x, row_top), egui::pos2(x, row_bottom)],
                guide_stroke,
            ));
        }
        col += 4;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_gutter_line_marker(
    painter: &egui::Painter,
    gutter_rect: egui::Rect,
    line_num: usize,
    center_y: f32,
    font_id: &egui::FontId,
    theme: &EditorTheme,
    is_active: bool,
    diag_severity: Option<DiagnosticSeverity>,
) {
    if let Some(severity) = diag_severity {
        let dot_color = match severity {
            DiagnosticSeverity::Error => theme.error,
            DiagnosticSeverity::Warning => theme.warning,
        };
        painter.circle_filled(egui::pos2(gutter_rect.min.x + 8.0, center_y), 3.0, dot_color);
    }

    let text_color = if is_active { theme.text } else { theme.gutter_text };
    painter.text(
        egui::pos2(gutter_rect.max.x - 10.0, center_y),
        egui::Align2::RIGHT_CENTER,
        line_num.to_string(),
        font_id.clone(),
        text_color,
    );
}

fn line_diagnostic_severity(
    diagnostics: &[ScriptDiagnostic],
    line: usize,
) -> Option<DiagnosticSeverity> {
    let mut best = None;
    for diag in diagnostics {
        if diag.line == line {
            match (best, diag.severity) {
                (_, DiagnosticSeverity::Error) => return Some(DiagnosticSeverity::Error),
                (None, DiagnosticSeverity::Warning) => best = Some(DiagnosticSeverity::Warning),
                _ => {}
            }
        }
    }
    best
}

fn update_caret_and_selection(
    state: &mut ScriptEditorState,
    cursor_range: Option<egui::text::CCursorRange>,
) {
    let Some(range) = cursor_range else {
        state.caret = EditorCaret::from_char_offset(&state.code, state.caret.char_offset);
        state.selection = None;
        return;
    };

    let char_len = state.code.chars().count();
    let primary_raw: usize = range.primary.index.into();
    let secondary_raw: usize = range.secondary.index.into();
    let primary = primary_raw.min(char_len);
    let secondary = secondary_raw.min(char_len);

    state.caret = EditorCaret::from_char_offset(&state.code, primary);

    if primary == secondary {
        state.selection = None;
    } else {
        let start_char = primary.min(secondary);
        let end_char = primary.max(secondary);
        let (start_line, start_col) = char_offset_to_line_col(&state.code, start_char);
        let (end_line, end_col) = char_offset_to_line_col(&state.code, end_char);
        let start_byte = char_offset_to_byte_offset(&state.code, start_char);
        let end_byte = char_offset_to_byte_offset(&state.code, end_char);
        let text = state.code[start_byte..end_byte].to_owned();
        state.selection = Some(EditorSelection {
            start_char,
            end_char,
            start_line,
            start_col,
            end_line,
            end_col,
            text,
        });
    }
}

fn cached_layout_job(
    cache: &mut HighlightCache,
    code: &str,
    language: &str,
    diagnostics: &[ScriptDiagnostic],
    theme: &EditorTheme,
    font_id: &egui::FontId,
    wrap_width: f32,
) -> Arc<egui::text::LayoutJob> {
    let key = HighlightCacheKey {
        code_hash: hash_value(&code),
        wrap_width_bits: wrap_width.to_bits(),
        font_size_bits: font_id.size.to_bits(),
        extras_hash: hash_value(&(language, diagnostics, theme)),
    };

    if cache.key == Some(key)
        && let Some(job) = &cache.job
    {
        return Arc::clone(job);
    }

    let job = Arc::new(highlight::build_layout_job_for_language(
        code,
        language,
        diagnostics,
        theme,
        font_id.clone(),
        wrap_width,
    ));
    cache.key = Some(key);
    cache.job = Some(Arc::clone(&job));
    job
}

fn hash_value<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Converts a char offset into 1-based `(line, column)` coordinates.
pub fn char_offset_to_line_col(text: &str, char_offset: usize) -> (usize, usize) {
    let mut line = 1usize;
    let mut column = 1usize;
    for ch in text.chars().take(char_offset) {
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

/// Converts 1-based `(line, column)` coordinates into a clamped char offset.
pub fn line_col_to_char_offset(text: &str, line: usize, column: usize) -> usize {
    let target_line = line.max(1);
    let target_col = column.max(1);
    let mut cur_line = 1usize;
    let mut cur_col = 1usize;
    let mut offset = 0usize;

    for ch in text.chars() {
        if cur_line > target_line {
            return offset;
        }
        if cur_line == target_line && cur_col == target_col {
            return offset;
        }
        if ch == '\n' {
            if cur_line == target_line {
                return offset;
            }
            cur_line += 1;
            cur_col = 1;
        } else {
            cur_col += 1;
        }
        offset += 1;
    }

    offset
}

pub(crate) fn char_offset_to_byte_offset(text: &str, char_offset: usize) -> usize {
    text.char_indices().nth(char_offset).map_or(text.len(), |(byte_idx, _)| byte_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::highlight::{TokenKind, build_layout_job, tokenize_rhai};

    #[test]
    fn char_offset_to_line_col_handles_multiline_and_utf8() {
        let text = "aéb\n🦀cd\ne";
        assert_eq!(char_offset_to_line_col(text, 0), (1, 1));
        assert_eq!(char_offset_to_line_col(text, 1), (1, 2));
        assert_eq!(char_offset_to_line_col(text, 2), (1, 3));
        assert_eq!(char_offset_to_line_col(text, 3), (1, 4));
        assert_eq!(char_offset_to_line_col(text, 4), (2, 1));
        assert_eq!(char_offset_to_line_col(text, 5), (2, 2));
        assert_eq!(char_offset_to_line_col(text, 7), (2, 4));
        assert_eq!(char_offset_to_line_col(text, 8), (3, 1));
        assert_eq!(char_offset_to_line_col(text, 9), (3, 2));
        assert_eq!(char_offset_to_line_col(text, 99), (3, 2));

        assert_eq!(line_col_to_char_offset(text, 1, 1), 0);
        assert_eq!(line_col_to_char_offset(text, 2, 2), 5);
        assert_eq!(line_col_to_char_offset(text, 3, 1), 8);
    }

    #[test]
    fn apply_range_edit_splices_and_moves_caret() {
        let mut state = ScriptEditorState::open(
            "node-1",
            "Bracket",
            "rhai",
            "let w = 10.0;\nscx.box(w, 20.0, 5.0)",
        );
        state.selection = Some(EditorSelection {
            start_char: 8,
            end_char: 12,
            start_line: 1,
            start_col: 9,
            end_line: 1,
            end_col: 13,
            text: "10.0".to_owned(),
        });

        state.apply_range_edit(8, 12, "42.5\n    + 1.0").expect("valid edit");
        assert_eq!(state.code, "let w = 42.5\n    + 1.0;\nscx.box(w, 20.0, 5.0)");
        assert!(state.is_dirty());
        assert_eq!(state.selection, None);
        assert_eq!(state.caret, EditorCaret { char_offset: 22, line: 2, column: 10 });

        assert!(state.apply_range_edit(10, 5, "x").is_err());
        assert!(state.apply_range_edit(0, 999, "x").is_err());

        let snap = state.snapshot_json();
        assert_eq!(snap["node_id"], "node-1");
        assert_eq!(snap["dirty"], true);
        assert_eq!(snap["caret"]["line"], 2);
        assert_eq!(snap["caret"]["column"], 10);

        state.mark_committed();
        assert!(!state.is_dirty());
        state.sync_committed("Bracket v2", "let w = 1.0;");
        assert_eq!(state.name, "Bracket v2");
        assert_eq!(state.code, "let w = 1.0;");
    }

    #[test]
    fn highlight_rhai_classifies_keywords_strings_comments_numbers_and_calls() {
        let code = concat!(
            "// header comment\n",
            "/* block /* nested */ comment */\n",
            "let width = length(\"W\", 12.5e-1);\n",
            "let raw = `hello \\`world\\``;\n",
            "let result = helper_fn(scx, width) + 0xFF;\n",
        );
        let spans = tokenize_rhai(code);
        let labeled: Vec<(&str, TokenKind)> =
            spans.iter().map(|s| (&code[s.start..s.end], s.kind)).collect();

        assert!(labeled.contains(&("// header comment", TokenKind::Comment)));
        assert!(labeled.contains(&("/* block /* nested */ comment */", TokenKind::Comment)));
        assert!(labeled.contains(&("let", TokenKind::Keyword)));
        assert!(labeled.contains(&("length", TokenKind::Builtin)));
        assert!(labeled.contains(&("scx", TokenKind::Builtin)));
        assert!(labeled.contains(&("\"W\"", TokenKind::String)));
        assert!(labeled.contains(&("`hello \\`world\\``", TokenKind::String)));
        assert!(labeled.contains(&("12.5e-1", TokenKind::Number)));
        assert!(labeled.contains(&("0xFF", TokenKind::Number)));
        assert!(labeled.contains(&("helper_fn", TokenKind::Function)));
        assert!(labeled.contains(&("+", TokenKind::Operator)));

        let theme = EditorTheme::dark();
        let diags = vec![ScriptDiagnostic {
            line: 5,
            column: 14,
            end_column: Some(23),
            severity: DiagnosticSeverity::Error,
            message: "unknown helper".to_owned(),
        }];
        let job = build_layout_job(code, &diags, &theme, egui::FontId::monospace(13.0), 800.0);
        assert!(
            job.sections.iter().any(|sec| {
                let start: usize = sec.byte_range.start.into();
                let end: usize = sec.byte_range.end.into();
                &job.text[start..end] == "helper_fn"
                    && sec.format.color == theme.function
                    && sec.format.underline == egui::Stroke::new(1.5, theme.error)
                    && sec.format.line_height == Some((13.0_f32 * 1.48).round())
            }),
            "expected helper_fn section with function color, error underline, and line_height"
        );
    }

    #[test]
    fn editor_tracks_caret_and_selection_in_headless_egui() {
        let ctx = egui::Context::default();
        let theme = EditorTheme::dark();
        let mut state =
            ScriptEditorState::open("script-1", "Main", "rhai", "let a = 10;\nlet b = 20;");
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(560.0, 320.0));
        let base_raw = egui::RawInput { screen_rect: Some(rect), ..Default::default() };

        // Frame 0: initial layout so the TextEdit registers its ID and rect.
        let mut frame0 = ctx.run_ui(base_raw.clone(), |ui| {
            let _ = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        frame0.textures_delta.clear();

        // Focus the editor TextEdit and set a multi-line selection across lines 1 and 2.
        let editor_id = egui::Id::new(("nodecraft-script-editor-input", &state.node_id));
        ctx.memory_mut(|m| m.request_focus(editor_id));
        if let Some(mut text_state) = egui::TextEdit::load_state(&ctx, editor_id) {
            let range = egui::text::CCursorRange::two(
                egui::text::CCursor::new(4),  // secondary: line 1 col 5 ('a')
                egui::text::CCursor::new(17), // primary: line 2 col 6 (after 'b')
            );
            text_state.cursor.set_char_range(Some(range));
            text_state.store(&ctx, editor_id);
        }

        let mut frame1 = ctx.run_ui(base_raw, |ui| {
            let _ = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        frame1.textures_delta.clear();

        assert_eq!(state.caret, EditorCaret { char_offset: 17, line: 2, column: 6 });
        let sel = state.selection.as_ref().expect("selection should be tracked");
        assert_eq!(sel.start_char, 4);
        assert_eq!(sel.end_char, 17);
        assert_eq!(sel.start_line, 1);
        assert_eq!(sel.start_col, 5);
        assert_eq!(sel.end_line, 2);
        assert_eq!(sel.end_col, 6);
        assert_eq!(sel.text, "a = 10;\nlet b");
    }

    #[test]
    fn highlight_cache_reuses_layout_job_until_inputs_change() {
        let mut cache = HighlightCache::default();
        let theme = EditorTheme::dark();
        let font = egui::FontId::monospace(13.0);
        let code = "let x = 1.0;\n";

        let job1 = cached_layout_job(&mut cache, code, "rhai", &[], &theme, &font, 400.0);
        let job2 = cached_layout_job(&mut cache, code, "rhai", &[], &theme, &font, 400.0);
        assert!(Arc::ptr_eq(&job1, &job2), "expected identical Arc on cache hit");

        let job3 =
            cached_layout_job(&mut cache, "let x = 2.0;\n", "rhai", &[], &theme, &font, 400.0);
        assert!(!Arc::ptr_eq(&job1, &job3), "expected cache miss on text change");

        let diags = [ScriptDiagnostic {
            line: 1,
            column: 5,
            end_column: Some(6),
            severity: DiagnosticSeverity::Warning,
            message: "unused".to_owned(),
        }];
        let job4 =
            cached_layout_job(&mut cache, "let x = 2.0;\n", "rhai", &diags, &theme, &font, 400.0);
        assert!(!Arc::ptr_eq(&job3, &job4), "expected cache miss on diagnostics change");
    }

    #[test]
    fn editor_tab_inserts_four_spaces_and_shortcuts_emit_apply() {
        let ctx = egui::Context::default();
        let theme = EditorTheme::dark();
        let mut state = ScriptEditorState::open("script-2", "TabTest", "rhai", "let x = 1;");
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(560.0, 320.0));
        let base_raw = egui::RawInput { screen_rect: Some(rect), ..Default::default() };

        let mut f0 = ctx.run_ui(base_raw.clone(), |ui| {
            let _ = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        f0.textures_delta.clear();

        let editor_id = egui::Id::new(("nodecraft-script-editor-input", &state.node_id));
        ctx.memory_mut(|m| m.request_focus(editor_id));
        let mut f_focus = ctx.run_ui(base_raw.clone(), |ui| {
            let _ = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        f_focus.textures_delta.clear();

        if let Some(mut text_state) = egui::TextEdit::load_state(&ctx, editor_id) {
            text_state
                .cursor
                .set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(0))));
            text_state.store(&ctx, editor_id);
        }

        // Frame with Tab key pressed.
        let mut tab_raw = base_raw.clone();
        tab_raw.events.push(egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        let mut tab_out = ScriptEditorOutput::default();
        let mut f1 = ctx.run_ui(tab_raw, |ui| {
            tab_out = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        f1.textures_delta.clear();
        assert!(tab_out.code_changed);
        assert_eq!(state.code, "    let x = 1;");
        assert_eq!(state.caret.char_offset, 4);

        // Frame with Cmd+S pressed.
        let mut save_raw = base_raw;
        save_raw.events.push(egui::Event::Key {
            key: egui::Key::S,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::COMMAND,
        });
        let mut save_out = ScriptEditorOutput::default();
        let mut f2 = ctx.run_ui(save_raw, |ui| {
            save_out = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        f2.textures_delta.clear();
        assert!(save_out.apply_requested);
        assert_eq!(state.code, "    let x = 1;");
    }

    #[test]
    fn wrapped_continuation_rows_indent_to_logical_line_indent() {
        let ctx = egui::Context::default();
        let theme = EditorTheme::dark();
        let font_id = egui::FontId::monospace(13.0);
        let code = concat!(
            "        let indented = alpha + beta + gamma + delta + epsilon;\n",
            "let unindented = alpha + beta + gamma + delta + epsilon;",
        );
        let wrap_width = 220.0;
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(300.0, 320.0));
        let base_raw = egui::RawInput { screen_rect: Some(rect), ..Default::default() };

        let mut cache = HighlightCache::default();
        let mut measured_char_width = 0.0_f32;
        let mut measured_galley: Option<Arc<egui::Galley>> = None;

        let mut frame = ctx.run_ui(base_raw.clone(), |ui| {
            measured_char_width = ui.fonts_mut(|f| f.glyph_width(&font_id, ' '));
            measured_galley = Some(layout_script_galley(
                ui,
                &mut cache,
                code,
                "rhai",
                &[],
                &theme,
                &font_id,
                wrap_width,
            ));

            let mut state = ScriptEditorState::open("script-wrap", "WrapTest", "rhai", code);
            let _ = ScriptEditor::show(ui, rect, &theme, &mut state);
        });
        frame.textures_delta.clear();

        let galley = measured_galley.expect("galley should be built");
        assert!(measured_char_width > 0.0);

        let mut logical_line = 0usize;
        let mut prev_ended_with_newline = false;
        let mut indented_continuations = Vec::new();
        let mut unindented_continuations = Vec::new();

        for (idx, row) in galley.rows.iter().enumerate() {
            if idx > 0 && prev_ended_with_newline {
                logical_line += 1;
            }
            let is_continuation = idx > 0 && !prev_ended_with_newline;
            if is_continuation {
                if logical_line == 0 {
                    indented_continuations.push((row.pos.x, row.row.size.x));
                } else if logical_line == 1 {
                    unindented_continuations.push((row.pos.x, row.row.size.x));
                }
            } else {
                assert_eq!(row.pos.x, 0.0, "first row of line {logical_line} should start at 0");
            }
            assert!(
                galley.rect.max.x >= row.pos.x + row.row.size.x - 1e-3,
                "galley rect max.x should cover indented row"
            );
            prev_ended_with_newline = row.ends_with_newline;
        }

        assert!(
            !indented_continuations.is_empty(),
            "expected indented line to wrap into continuation rows"
        );
        assert!(
            !unindented_continuations.is_empty(),
            "expected unindented line to wrap into continuation rows"
        );

        for (pos_x, row_width) in indented_continuations {
            let expected = (8.0 * measured_char_width)
                .min(wrap_width * 0.45)
                .min((wrap_width - row_width).max(0.0))
                .round();
            assert!(pos_x > 0.0, "indented continuation row should have pos.x > 0.0");
            assert!(
                (pos_x - expected).abs() < 1e-3,
                "expected continuation pos.x {expected}, got {pos_x}"
            );
        }

        for (pos_x, _) in unindented_continuations {
            assert_eq!(pos_x, 0.0, "unindented continuation row should have pos.x == 0.0");
        }
    }

    #[test]
    fn wrapped_function_call_indents_continuations_to_opening_paren_for_partdown_and_rhai() {
        let ctx = egui::Context::default();
        let theme = EditorTheme::dark();
        let font_id = egui::FontId::monospace(13.0);
        let wrap_width = 440.0;
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(500.0, 320.0));
        let base_raw = egui::RawInput { screen_rect: Some(rect), ..Default::default() };

        for (lang, line) in [
            (
                "partdown",
                "  foot_screws = hole(foot.top, at: row(from: [-width / 4, -depth * 0.7], to: [width / 4, -depth * 0.7], count: 2), d: screw_d)",
            ),
            (
                "rhai",
                "    let part = scx.fillet(base, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], fillet_radius + 1.5);",
            ),
        ] {
            let mut cache = HighlightCache::default();
            let mut measured_char_width = 0.0_f32;
            let mut measured_galley: Option<Arc<egui::Galley>> = None;

            let mut frame = ctx.run_ui(base_raw.clone(), |ui| {
                measured_char_width = ui.fonts_mut(|f| f.glyph_width(&font_id, ' '));
                measured_galley = Some(layout_script_galley(
                    ui,
                    &mut cache,
                    line,
                    lang,
                    &[],
                    &theme,
                    &font_id,
                    wrap_width,
                ));
            });
            frame.textures_delta.clear();

            let galley = measured_galley.expect("galley");
            assert!(galley.rows.len() >= 2, "{lang}: expected wrapped rows");
            let paren_col = line.find('(').expect("opening paren");
            let expected_x =
                (((paren_col + 1) as f32) * measured_char_width).min(wrap_width * 0.45).round();
            for cont in &galley.rows[1..] {
                assert!(
                    (cont.pos.x - expected_x).abs() < 1e-3,
                    "{lang}: expected continuation x={expected_x}, got {}",
                    cont.pos.x
                );
                assert!(
                    cont.pos.x + cont.row.size.x <= wrap_width + measured_char_width,
                    "{lang}: continuation overflowed wrap_width"
                );
            }
        }
    }

    #[test]
    fn enter_auto_indent_aligns_function_args_and_blocks() {
        let partdown = "part \"Shelf\" {\n  foot_screws = hole(foot.top, at: [0, 0],";
        assert_eq!(
            auto_indent_for_enter(partdown, partdown.chars().count()).len(),
            "  foot_screws = hole(".len()
        );

        let block = "part \"Shelf\" {\n  sketch foot_plan on xy {";
        assert_eq!(auto_indent_for_enter(block, block.chars().count()), "    ");

        let rhai = "fn controls() {\n    let b = scx.box(10,";
        assert_eq!(
            auto_indent_for_enter(rhai, rhai.chars().count()).len(),
            "    let b = scx.box(".len()
        );
    }
}
