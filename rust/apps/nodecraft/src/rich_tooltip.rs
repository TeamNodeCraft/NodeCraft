//! Rich Markdown-inspired tooltip engine for NodeCraft.
//!
//! Supported block syntax:
//! - `# Title` / `## Subtitle` (inline formatting supported, including trailing tags)
//! - `::: Section Title` ... `:::` — rounded rectangular boxed section card
//! - `> Callout` — accented highlight callout box
//! - `- Bullet item` — bulleted list row
//! - `---` — subtle horizontal divider
//! - Plain paragraphs (wrapped cleanly to `TOOLTIP_MAX_WIDTH`)
//!
//! Supported inline syntax (usable inside any block):
//! - `**bold**` — bold emphasis
//! - `*italic*` — italic emphasis
//! - `` `code` `` — rounded monospace code/keycap pill
//! - `==highlight==` — softly highlighted text span
//! - `[tag]` or `[color:tag]` — coloured inline badge pill
//!   (`blue`, `orange`, `green`, `red`, `accent`, `muted`)

use eframe::egui::{
    self, Color32, CornerRadius, FontId, Frame, Margin, Response, RichText, Stroke, Ui,
};

const TOOLTIP_MAX_WIDTH: f32 = 300.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TagTone {
    Neutral,
    Blue,
    Orange,
    Green,
    Red,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum InlineSpan {
    Text(String),
    Bold(String),
    Italic(String),
    Code(String),
    Highlight(String),
    Tag { label: String, tone: TagTone },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TooltipBlock {
    Heading { level: u8, spans: Vec<InlineSpan> },
    Paragraph(Vec<InlineSpan>),
    Bullet(Vec<InlineSpan>),
    Callout(Vec<InlineSpan>),
    Divider,
    Section { title: Option<String>, blocks: Vec<TooltipBlock> },
}

/// Attach a rich formatted tooltip to any egui `Response`.
pub(crate) fn attach(response: Response, markup: &str) -> Response {
    if markup.trim().is_empty() {
        return response;
    }
    response.on_hover_ui(|ui| {
        render(ui, markup);
    })
}

/// Render rich tooltip markup into an egui `Ui`.
pub(crate) fn render(ui: &mut Ui, markup: &str) {
    let blocks = parse_blocks(markup);
    ui.set_max_width(TOOLTIP_MAX_WIDTH);
    ui.spacing_mut().item_spacing = egui::vec2(4.0, 5.0);
    render_blocks(ui, &blocks);
}

pub(crate) fn parse_blocks(input: &str) -> Vec<TooltipBlock> {
    let lines: Vec<&str> = input.lines().collect();
    parse_block_slice(&lines)
}

fn parse_block_slice(lines: &[&str]) -> Vec<TooltipBlock> {
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let raw = lines[i];
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":::") {
            let title_str = rest.trim();
            let title = if title_str.is_empty() { None } else { Some(title_str.to_owned()) };
            i += 1;
            let start = i;
            while i < lines.len() && lines[i].trim() != ":::" {
                i += 1;
            }
            let inner = parse_block_slice(&lines[start..i]);
            if i < lines.len() && lines[i].trim() == ":::" {
                i += 1;
            }
            blocks.push(TooltipBlock::Section { title, blocks: inner });
            continue;
        }
        if trimmed == "---" || trimmed == "***" {
            blocks.push(TooltipBlock::Divider);
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("## ") {
            blocks.push(TooltipBlock::Heading { level: 2, spans: parse_inline(rest.trim()) });
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            blocks.push(TooltipBlock::Heading { level: 1, spans: parse_inline(rest.trim()) });
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("> ") {
            blocks.push(TooltipBlock::Callout(parse_inline(rest.trim())));
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            blocks.push(TooltipBlock::Bullet(parse_inline(rest.trim())));
            i += 1;
            continue;
        }
        blocks.push(TooltipBlock::Paragraph(parse_inline(trimmed)));
        i += 1;
    }
    blocks
}

pub(crate) fn parse_inline(input: &str) -> Vec<InlineSpan> {
    let mut spans = Vec::new();
    let mut plain = String::new();
    let bytes = input.as_bytes();
    let mut i = 0;

    let flush_plain = |plain: &mut String, spans: &mut Vec<InlineSpan>| {
        if !plain.is_empty() {
            spans.push(InlineSpan::Text(std::mem::take(plain)));
        }
    };

    while i < bytes.len() {
        // **bold**
        if input[i..].starts_with("**")
            && let Some(end) = input[i + 2..].find("**")
        {
            flush_plain(&mut plain, &mut spans);
            let inner = &input[i + 2..i + 2 + end];
            if !inner.is_empty() {
                spans.push(InlineSpan::Bold(inner.to_owned()));
            }
            i += 4 + end;
            continue;
        }
        // ==highlight==
        if input[i..].starts_with("==")
            && let Some(end) = input[i + 2..].find("==")
        {
            flush_plain(&mut plain, &mut spans);
            let inner = &input[i + 2..i + 2 + end];
            if !inner.is_empty() {
                spans.push(InlineSpan::Highlight(inner.to_owned()));
            }
            i += 4 + end;
            continue;
        }
        // `code`
        if bytes[i] == b'`'
            && let Some(end) = input[i + 1..].find('`')
        {
            flush_plain(&mut plain, &mut spans);
            let inner = &input[i + 1..i + 1 + end];
            if !inner.is_empty() {
                spans.push(InlineSpan::Code(inner.to_owned()));
            }
            i += 2 + end;
            continue;
        }
        // [tone:label] or [label]
        if bytes[i] == b'['
            && let Some(end) = input[i + 1..].find(']')
        {
            let inner = &input[i + 1..i + 1 + end];
            if !inner.is_empty() && !inner.contains('\n') {
                flush_plain(&mut plain, &mut spans);
                let (tone, label) = if let Some((prefix, rest)) = inner.split_once(':') {
                    match prefix.trim().to_ascii_lowercase().as_str() {
                        "blue" | "accent" => (TagTone::Blue, rest.trim()),
                        "orange" | "data" => (TagTone::Orange, rest.trim()),
                        "green" | "ok" | "pass" => (TagTone::Green, rest.trim()),
                        "red" | "error" | "invalid" => (TagTone::Red, rest.trim()),
                        "muted" | "neutral" => (TagTone::Neutral, rest.trim()),
                        _ => (TagTone::Neutral, inner.trim()),
                    }
                } else {
                    (TagTone::Neutral, inner.trim())
                };
                if !label.is_empty() {
                    spans.push(InlineSpan::Tag { label: label.to_owned(), tone });
                }
                i += 2 + end;
                continue;
            }
        }
        // *italic*
        if bytes[i] == b'*'
            && !input[i..].starts_with("**")
            && let Some(end) = input[i + 1..].find('*')
        {
            flush_plain(&mut plain, &mut spans);
            let inner = &input[i + 1..i + 1 + end];
            if !inner.is_empty() {
                spans.push(InlineSpan::Italic(inner.to_owned()));
            }
            i += 2 + end;
            continue;
        }
        let ch = input[i..].chars().next().unwrap();
        plain.push(ch);
        i += ch.len_utf8();
    }
    flush_plain(&mut plain, &mut spans);
    spans
}

fn render_blocks(ui: &mut Ui, blocks: &[TooltipBlock]) {
    let theme = crate::theme::get();
    for block in blocks {
        match block {
            TooltipBlock::Heading { level, spans } => {
                let size = if *level == 1 { 12.5 } else { 10.0 };
                let color =
                    if *level == 1 { theme.color(theme.text) } else { theme.color(theme.muted) };
                render_inline_row(ui, spans, size, *level == 1, color);
            }
            TooltipBlock::Paragraph(spans) => {
                render_inline_row(ui, spans, 11.5, false, theme.with_alpha(theme.text, 225));
            }
            TooltipBlock::Bullet(spans) => {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    ui.label(
                        RichText::new("•").size(11.5).strong().color(theme.color(theme.accent)),
                    );
                    render_inline_row(ui, spans, 11.2, false, theme.with_alpha(theme.text, 220));
                });
            }
            TooltipBlock::Callout(spans) => {
                let accent = theme.color(theme.accent);
                let fill = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 26);
                let stroke = Stroke::new(
                    1.0,
                    Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 110),
                );
                Frame::new()
                    .fill(fill)
                    .stroke(stroke)
                    .corner_radius(CornerRadius::same(7))
                    .inner_margin(Margin::symmetric(8, 5))
                    .show(ui, |ui| {
                        render_inline_row(ui, spans, 11.0, false, theme.color(theme.text));
                    });
            }
            TooltipBlock::Divider => {
                let (rect, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width().max(40.0), 6.0),
                    egui::Sense::hover(),
                );
                let y = rect.center().y;
                ui.painter().line_segment(
                    [egui::pos2(rect.min.x, y), egui::pos2(rect.max.x, y)],
                    Stroke::new(1.0, theme.with_alpha(theme.border, 130)),
                );
            }
            TooltipBlock::Section { title, blocks: inner } => {
                Frame::new()
                    .fill(theme.with_alpha(theme.control, 200))
                    .stroke(Stroke::new(1.0, theme.with_alpha(theme.border, 150)))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                        if let Some(title) = title {
                            ui.label(
                                RichText::new(title.to_ascii_uppercase())
                                    .size(9.5)
                                    .strong()
                                    .color(theme.color(theme.muted)),
                            );
                        }
                        render_blocks(ui, inner);
                    });
            }
        }
    }
}

fn render_inline_row(
    ui: &mut Ui,
    spans: &[InlineSpan],
    font_size: f32,
    default_bold: bool,
    base_color: Color32,
) {
    let theme = crate::theme::get();
    // Fast path: if there are no pills/tags/code badges, use a single wrapped LayoutJob
    // so text wraps seamlessly at word boundaries.
    let has_widgets =
        spans.iter().any(|s| matches!(s, InlineSpan::Tag { .. } | InlineSpan::Code(_)));
    if !has_widgets {
        let mut job = egui::text::LayoutJob::default();
        job.wrap.max_width = ui.available_width().max(120.0);
        for span in spans {
            let (text, bold, italics, bg, color) = match span {
                InlineSpan::Text(s) => {
                    (s.as_str(), default_bold, false, Color32::TRANSPARENT, base_color)
                }
                InlineSpan::Bold(s) => {
                    (s.as_str(), true, false, Color32::TRANSPARENT, theme.color(theme.text))
                }
                InlineSpan::Italic(s) => {
                    (s.as_str(), false, true, Color32::TRANSPARENT, theme.color(theme.muted))
                }
                InlineSpan::Highlight(s) => {
                    let accent = theme.color(theme.accent);
                    (
                        s.as_str(),
                        true,
                        false,
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 52),
                        theme.color(theme.text),
                    )
                }
                InlineSpan::Code(_) | InlineSpan::Tag { .. } => unreachable!(),
            };
            let mut fmt = egui::TextFormat {
                font_id: FontId::proportional(font_size),
                color,
                background: bg,
                italics,
                ..Default::default()
            };
            if bold {
                fmt.font_id = FontId::proportional(font_size);
                // Slightly brighter / heavier contrast for bold spans in egui proportional font
                fmt.color = theme.color(theme.text);
            }
            job.append(text, 0.0, fmt);
        }
        ui.label(job);
        return;
    }

    // Mixed inline flow with pill tags / code chips:
    // Each pill is measured with `layout_no_wrap` and allocated with `allocate_exact_size`
    // so `horizontal_wrapped` treats every pill as an indivisible unit (never squashing text
    // vertically). Text chunks preserve exact whitespace so punctuation never orphans.
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(0.0, 4.0);
        let draw_pill = |ui: &mut Ui,
                         text: &str,
                         font_id: FontId,
                         text_col: Color32,
                         fill: Color32,
                         stroke: Stroke,
                         pad_x: f32,
                         pad_y: f32,
                         radius: f32| {
            let galley = ui.painter().layout_no_wrap(text.to_owned(), font_id, text_col);
            let size = egui::vec2(galley.size().x + pad_x * 2.0, galley.size().y + pad_y * 2.0);
            let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
            ui.painter().rect(rect, radius, fill, stroke, egui::StrokeKind::Inside);
            let text_pos = egui::pos2(rect.min.x + pad_x, rect.center().y - galley.size().y * 0.5);
            ui.painter().galley(text_pos, galley, text_col);
        };
        let draw_text_chunks =
            |ui: &mut Ui, text: &str, font_size: f32, bold: bool, italic: bool, color: Color32| {
                let mut rest = text;
                while !rest.is_empty() {
                    let split_at = if let Some(ws) = rest.find(char::is_whitespace) {
                        rest[ws..].find(|c: char| !c.is_whitespace()).map_or(rest.len(), |n| ws + n)
                    } else {
                        rest.len()
                    };
                    let chunk = &rest[..split_at];
                    rest = &rest[split_at..];
                    let mut rt = RichText::new(chunk).size(font_size).color(color);
                    if bold {
                        rt = rt.strong();
                    }
                    if italic {
                        rt = rt.italics();
                    }
                    ui.add(egui::Label::new(rt).wrap_mode(egui::TextWrapMode::Extend));
                }
            };

        for span in spans {
            match span {
                InlineSpan::Text(text) => {
                    draw_text_chunks(ui, text, font_size, default_bold, false, base_color);
                }
                InlineSpan::Bold(text) => {
                    draw_text_chunks(ui, text, font_size, true, false, theme.color(theme.text));
                }
                InlineSpan::Italic(text) => {
                    draw_text_chunks(ui, text, font_size, false, true, theme.color(theme.muted));
                }
                InlineSpan::Highlight(text) => {
                    let accent = theme.color(theme.accent);
                    draw_pill(
                        ui,
                        text,
                        FontId::proportional(font_size),
                        theme.color(theme.text),
                        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 52),
                        Stroke::NONE,
                        4.5,
                        1.5,
                        4.0,
                    );
                }
                InlineSpan::Code(code) => {
                    draw_pill(
                        ui,
                        code,
                        FontId::monospace((font_size - 1.0).max(9.5)),
                        theme.color(theme.text),
                        theme.with_alpha(theme.window, 215),
                        Stroke::new(0.8, theme.with_alpha(theme.border, 175)),
                        5.0,
                        1.5,
                        5.0,
                    );
                }
                InlineSpan::Tag { label, tone } => {
                    let (fill, stroke_col, text_col) = match tone {
                        TagTone::Blue => {
                            let c = theme.color(theme.accent);
                            (
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 44),
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 185),
                                Color32::from_rgb(160, 212, 255),
                            )
                        }
                        TagTone::Orange => {
                            let c = theme.color(theme.port_input);
                            (
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 44),
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 190),
                                Color32::from_rgb(255, 206, 128),
                            )
                        }
                        TagTone::Green => (
                            Color32::from_rgba_unmultiplied(52, 199, 89, 42),
                            Color32::from_rgba_unmultiplied(52, 199, 89, 185),
                            Color32::from_rgb(142, 238, 166),
                        ),
                        TagTone::Red => {
                            let c = theme.color(theme.node_error);
                            (
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 46),
                                Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 195),
                                Color32::from_rgb(255, 168, 168),
                            )
                        }
                        TagTone::Neutral => (
                            theme.with_alpha(theme.control, 230),
                            theme.with_alpha(theme.border, 190),
                            theme.color(theme.text),
                        ),
                    };
                    draw_pill(
                        ui,
                        label,
                        FontId::monospace((font_size - 1.3).max(9.2)),
                        text_col,
                        fill,
                        Stroke::new(0.9, stroke_col),
                        6.0,
                        1.5,
                        5.0,
                    );
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sections_headings_bullets_tags_bold_and_code() {
        let md = "\
# Convert / Swizzle [orange:DATA]
Explicitly converts **Float**, `xzy`, and ==Euler== values.
::: Ports
**In** [orange:value]
**Out** [orange:value]
:::
> Supports list broadcasting.
- Pick any channel
---";
        let blocks = parse_blocks(md);
        assert_eq!(blocks.len(), 6);
        assert!(matches!(
            &blocks[0],
            TooltipBlock::Heading { level: 1, spans }
                if matches!(spans.last(), Some(InlineSpan::Tag { label, tone: TagTone::Orange }) if label == "DATA")
        ));
        assert!(matches!(
            &blocks[1],
            TooltipBlock::Paragraph(spans)
                if spans.contains(&InlineSpan::Bold("Float".into()))
                && spans.contains(&InlineSpan::Code("xzy".into()))
                && spans.contains(&InlineSpan::Highlight("Euler".into()))
        ));
        assert!(matches!(
            &blocks[2],
            TooltipBlock::Section { title: Some(t), blocks } if t == "Ports" && blocks.len() == 2
        ));
        assert!(matches!(&blocks[3], TooltipBlock::Callout(_)));
        assert!(matches!(&blocks[4], TooltipBlock::Bullet(_)));
        assert!(matches!(&blocks[5], TooltipBlock::Divider));
    }
}
