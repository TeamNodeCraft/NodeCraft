//! Markdown text for canvas notes.
//!
//! Line breaks, row positions and heights are computed once, in graph units.
//! Painting only applies the canvas transform (`origin + position * zoom`), so
//! text always scales with the cards and never re-wraps when the zoom changes.

use egui::epaint::text::VariationCoords;
use egui::text::{LayoutJob, TextFormat};
use egui::{Align, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

/// Horizontal step per list level, as a multiple of the text size.
const LIST_INDENT: f32 = 1.5;
/// Horizontal step per block-quote level, as a multiple of the text size.
const QUOTE_INDENT: f32 = 1.0;
/// Padding inside a code block, as a multiple of the text size.
const CODE_PAD: f32 = 0.55;
/// Weight of bold text and headings on the variable Inter font.
const BOLD_WEIGHT: f32 = 700.0;
/// Height of a collapsed note's only line, as a multiple of the text size.
const TITLE_LINE: f32 = 1.3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanStyle {
    pub bold: bool,
    pub italic: bool,
    pub strike: bool,
    pub code: bool,
    pub link: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    pub text: String,
    pub style: SpanStyle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Paragraph,
    Heading(u8),
    Code,
    Rule,
}

impl BlockKind {
    /// Text size relative to the note's own text size.
    fn scale(self) -> f32 {
        match self {
            Self::Heading(1) => 1.6,
            Self::Heading(2) => 1.35,
            Self::Heading(3) => 1.15,
            Self::Code => 0.92,
            Self::Heading(_) | Self::Paragraph | Self::Rule => 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub kind: BlockKind,
    pub spans: Vec<Span>,
    /// List nesting depth; 0 outside a list.
    pub list_depth: u8,
    /// Block-quote nesting depth.
    pub quote_depth: u8,
    /// Bullet or number, on the first block of a list item only.
    pub marker: Option<String>,
    /// An item of a list written without blank lines between its items.
    pub tight: bool,
}

/// Parse note text. Tables, images and task lists are not enabled, so their
/// source stays visible as plain text instead of disappearing.
#[must_use]
pub fn parse(source: &str) -> Vec<Block> {
    let mut builder = BlockBuilder::default();
    for event in Parser::new_ext(source, Options::ENABLE_STRIKETHROUGH) {
        builder.event(event);
    }
    builder.flush();
    builder.blocks
}

/// The note's title: the plain text of its first line that has any.
#[must_use]
pub fn title(source: &str) -> String {
    parse(source)
        .iter()
        .map(|block| block.spans.iter().map(|span| span.text.as_str()).collect::<String>())
        .find_map(|text| {
            text.lines().map(str::trim).find(|line| !line.is_empty()).map(str::to_owned)
        })
        .unwrap_or_default()
}

/// Height of the line a collapsed note shows, in graph units. It follows from
/// the text size alone, so a card's bounds never depend on loaded fonts.
#[must_use]
pub fn title_height(text_size: f32) -> f32 {
    text_size * TITLE_LINE
}

#[derive(Default)]
struct BlockBuilder {
    blocks: Vec<Block>,
    current: Option<Block>,
    style: SpanStyle,
    /// Next number of each open list; `None` for a bulleted list.
    lists: Vec<Option<u64>>,
    quote_depth: u8,
    pending_marker: Option<String>,
}

impl BlockBuilder {
    fn open(&mut self, kind: BlockKind, tight: bool) -> &mut Block {
        if self.current.is_none() {
            self.current = Some(Block {
                kind,
                spans: Vec::new(),
                list_depth: self.lists.len().min(usize::from(u8::MAX)) as u8,
                quote_depth: self.quote_depth,
                marker: self.pending_marker.take(),
                tight: tight && !self.lists.is_empty(),
            });
        }
        self.current.as_mut().expect("block was just opened")
    }

    fn flush(&mut self) {
        self.blocks.extend(self.current.take());
    }

    fn text(&mut self, text: &str, style: SpanStyle) {
        // Items of a tight list hold their text directly, without a paragraph.
        let block = self.open(BlockKind::Paragraph, true);
        match block.spans.last_mut() {
            Some(last) if last.style == style => last.text.push_str(text),
            _ => block.spans.push(Span { text: text.to_owned(), style }),
        }
    }

    fn event(&mut self, event: Event<'_>) {
        match event {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(text) | Event::Html(text) | Event::InlineHtml(text) => {
                self.text(&text, self.style);
            }
            Event::Code(text) => self.text(&text, SpanStyle { code: true, ..self.style }),
            // A single Enter in a note is a line the author meant to keep.
            Event::SoftBreak | Event::HardBreak => self.text("\n", self.style),
            Event::Rule => {
                self.flush();
                self.open(BlockKind::Rule, false);
                self.flush();
            }
            // Only emitted by extensions `parse` does not enable.
            Event::InlineMath(text) | Event::DisplayMath(text) | Event::FootnoteReference(text) => {
                self.text(&text, self.style);
            }
            Event::TaskListMarker(_) => {}
        }
    }

    fn start(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => {
                self.flush();
                self.open(BlockKind::Paragraph, false);
            }
            Tag::Heading { level, .. } => {
                self.flush();
                self.open(BlockKind::Heading(heading_level(level)), false);
            }
            Tag::CodeBlock(_) => {
                self.flush();
                self.open(BlockKind::Code, false);
            }
            Tag::BlockQuote(_) => {
                self.flush();
                self.quote_depth = self.quote_depth.saturating_add(1);
            }
            Tag::List(first) => {
                self.flush();
                self.lists.push(first);
            }
            Tag::Item => {
                self.flush();
                self.pending_marker = Some(match self.lists.last_mut() {
                    Some(Some(number)) => {
                        let marker = format!("{number}.");
                        *number += 1;
                        marker
                    }
                    _ => "•".to_owned(),
                });
            }
            Tag::Emphasis => self.style.italic = true,
            Tag::Strong => self.style.bold = true,
            Tag::Strikethrough => self.style.strike = true,
            Tag::Link { .. } => self.style.link = true,
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph | TagEnd::Heading(_) | TagEnd::HtmlBlock => self.flush(),
            TagEnd::CodeBlock => {
                if let Some(last) = self.current.as_mut().and_then(|block| block.spans.last_mut())
                    && last.text.ends_with('\n')
                {
                    last.text.pop();
                }
                self.flush();
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.quote_depth = self.quote_depth.saturating_sub(1);
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
            }
            TagEnd::Item => {
                // An item the author has not filled in yet still shows its bullet.
                if self.pending_marker.is_some() {
                    self.open(BlockKind::Paragraph, true);
                }
                self.flush();
            }
            TagEnd::Emphasis => self.style.italic = false,
            TagEnd::Strong => self.style.bold = false,
            TagEnd::Strikethrough => self.style.strike = false,
            TagEnd::Link => self.style.link = false,
            _ => {}
        }
    }
}

fn heading_level(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

/// Colours the note text is painted with, taken from the canvas theme.
#[derive(Clone, Copy, Debug)]
pub struct NoteColors {
    pub text: Color32,
    pub muted: Color32,
    pub link: Color32,
    pub code_background: Color32,
}

impl NoteColors {
    /// Glyph metrics do not depend on colour, so measuring uses any palette.
    const MEASURING: Self = Self {
        text: Color32::WHITE,
        muted: Color32::WHITE,
        link: Color32::WHITE,
        code_background: Color32::TRANSPARENT,
    };

    #[must_use]
    pub fn from_theme(theme: &crate::theme::CanvasTheme) -> Self {
        Self {
            text: theme.color(theme.text),
            muted: theme.color(theme.muted),
            link: theme.color(theme.accent),
            code_background: theme.with_alpha(theme.window, 150),
        }
    }
}

fn text_format(kind: BlockKind, style: SpanStyle, size: f32, colors: &NoteColors) -> TextFormat {
    let color = if style.link { colors.link } else { colors.text };
    let line = Stroke::new(size * 0.06, color);
    let code = style.code || kind == BlockKind::Code;
    let bold = style.bold || matches!(kind, BlockKind::Heading(_));
    TextFormat {
        font_id: if code { FontId::monospace(size) } else { FontId::proportional(size) },
        color,
        background: if style.code { colors.code_background } else { Color32::TRANSPARENT },
        coords: if bold && !code {
            VariationCoords::new([(b"wght", BOLD_WEIGHT)])
        } else {
            VariationCoords::default()
        },
        italics: style.italic,
        underline: if style.link { line } else { Stroke::NONE },
        strikethrough: if style.strike { line } else { Stroke::NONE },
        valign: Align::BOTTOM,
        ..TextFormat::default()
    }
}

fn layout_job(
    kind: BlockKind,
    spans: &[Span],
    size: f32,
    wrap_width: f32,
    colors: &NoteColors,
) -> LayoutJob {
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap_width;
    for span in spans {
        job.append(&span.text, 0.0, text_format(kind, span.style, size, colors));
    }
    job
}

/// One line of text, positioned in graph units from the text's top-left corner.
#[derive(Clone, Debug, PartialEq)]
struct Row {
    position: Vec2,
    height: f32,
    /// Text size in graph units.
    size: f32,
    kind: BlockKind,
    spans: Vec<Span>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Decoration {
    CodeBackground,
    QuoteBar,
    Rule,
}

/// Note text laid out in graph units.
#[derive(Clone, Debug, PartialEq)]
pub struct NoteLayout {
    rows: Vec<Row>,
    decorations: Vec<(Decoration, Rect)>,
    height: f32,
}

impl NoteLayout {
    /// Lay out `source` for a text column `width` graph units wide.
    #[must_use]
    pub fn new(ctx: &egui::Context, source: &str, text_size: f32, width: f32) -> Self {
        let mut layout = Self { rows: Vec::new(), decorations: Vec::new(), height: 0.0 };
        let mut previous: Option<Block> = None;
        for block in parse(source) {
            if let Some(previous) = &previous {
                layout.height += gap(previous, &block) * text_size;
            }
            layout.push(ctx, &block, text_size, width);
            previous = Some(block);
        }
        layout
    }

    /// Lay out `title` on one line, cut off with an ellipsis at `width`.
    #[must_use]
    pub fn title(ctx: &egui::Context, title: &str, text_size: f32, width: f32) -> Self {
        let kind = BlockKind::Heading(4);
        let span = |text: String| vec![Span { text, style: SpanStyle::default() }];
        let mut job =
            layout_job(kind, &span(title.to_owned()), text_size, width, &NoteColors::MEASURING);
        job.wrap.max_rows = 1;
        job.wrap.break_anywhere = true;
        let galley = ctx.fonts_mut(|fonts| fonts.layout_job(job));
        let height = title_height(text_size);
        let rows = galley.rows.first().map(|placed| Row {
            position: Vec2::new(0.0, (height - placed.rect().height()) * 0.5),
            height: placed.rect().height(),
            size: text_size * kind.scale(),
            kind,
            spans: span(placed.row.glyphs.iter().map(|glyph| glyph.chr).collect()),
        });
        Self { rows: rows.into_iter().collect(), decorations: Vec::new(), height }
    }

    /// Height of the laid-out text, in graph units.
    #[must_use]
    pub fn height(&self) -> f32 {
        self.height
    }

    fn push(&mut self, ctx: &egui::Context, block: &Block, text_size: f32, width: f32) {
        let top = self.height;
        let quote_x = f32::from(block.quote_depth) * QUOTE_INDENT * text_size;
        let left = quote_x + f32::from(block.list_depth) * LIST_INDENT * text_size;
        if block.kind == BlockKind::Rule {
            self.height += text_size;
            let y = top + text_size * 0.5;
            let half = text_size * 0.04;
            self.decorations.push((
                Decoration::Rule,
                Rect::from_min_max(Pos2::new(left, y - half), Pos2::new(width, y + half)),
            ));
            return;
        }
        let size = text_size * block.kind.scale();
        let pad = if block.kind == BlockKind::Code { CODE_PAD * text_size } else { 0.0 };
        // A column narrower than one character still has to lay out somewhere.
        let column = (width - left - 2.0 * pad).max(size);
        let galley = ctx.fonts_mut(|fonts| {
            let colors = &NoteColors::MEASURING;
            fonts.layout_job(layout_job(block.kind, &block.spans, size, column, colors))
        });
        if let Some(marker) = &block.marker {
            self.rows.push(Row {
                position: Vec2::new(left - LIST_INDENT * text_size * 0.8, top),
                height: galley.rows.first().map_or(size, |row| row.rect().height()),
                size,
                kind: BlockKind::Paragraph,
                spans: vec![Span { text: marker.clone(), style: SpanStyle::default() }],
            });
        }
        let mut chars = block
            .spans
            .iter()
            .flat_map(|span| span.text.chars().map(move |character| (character, span.style)));
        for placed in &galley.rows {
            let mut spans: Vec<Span> = Vec::new();
            for (character, style) in chars.by_ref().take(placed.row.glyphs.len()) {
                match spans.last_mut() {
                    Some(last) if last.style == style => last.text.push(character),
                    _ => spans.push(Span { text: character.to_string(), style }),
                }
            }
            if placed.ends_with_newline {
                chars.next();
            }
            self.rows.push(Row {
                position: Vec2::new(left + pad, top + pad + placed.pos.y),
                height: placed.rect().height(),
                size,
                kind: block.kind,
                spans,
            });
        }
        self.height = top + galley.size().y.max(size) + 2.0 * pad;
        if block.kind == BlockKind::Code {
            self.decorations.push((
                Decoration::CodeBackground,
                Rect::from_min_max(Pos2::new(left, top), Pos2::new(width, self.height)),
            ));
        }
        for depth in 0..block.quote_depth {
            let x = f32::from(depth) * QUOTE_INDENT * text_size;
            self.decorations.push((
                Decoration::QuoteBar,
                Rect::from_min_max(Pos2::new(x, top), Pos2::new(x + text_size * 0.2, self.height)),
            ));
        }
    }

    /// Paint at `origin` (the text's top-left corner on screen) and `zoom`.
    pub fn paint(&self, painter: &egui::Painter, origin: Pos2, zoom: f32, colors: &NoteColors) {
        let clip = painter.clip_rect();
        for (decoration, rect) in &self.decorations {
            let rect = Rect::from_min_max(
                origin + rect.min.to_vec2() * zoom,
                origin + rect.max.to_vec2() * zoom,
            );
            match decoration {
                Decoration::CodeBackground => {
                    painter.rect_filled(rect, 5.0 * zoom, colors.code_background);
                }
                Decoration::QuoteBar | Decoration::Rule => {
                    painter.rect_filled(rect, 0.0, colors.muted);
                }
            }
        }
        // A line under one physical pixel tall leaves no mark, so do not lay it out.
        let smallest = 1.0 / painter.pixels_per_point();
        for row in &self.rows {
            let position = origin + row.position * zoom;
            let height = row.height * zoom;
            if height < smallest || position.y > clip.max.y || position.y + height < clip.min.y {
                continue;
            }
            let job = layout_job(row.kind, &row.spans, row.size * zoom, f32::INFINITY, colors);
            painter.galley(position, painter.layout_job(job), colors.text);
        }
    }
}

/// Space between two blocks, as a multiple of the text size.
fn gap(previous: &Block, next: &Block) -> f32 {
    if matches!(next.kind, BlockKind::Heading(_)) {
        0.9
    } else if previous.list_depth > 0 && next.list_depth > 0 && next.tight {
        0.15
    } else {
        0.55
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "# Bracket notes\n\nFillet the **outer edges** first, then shell.\n\
        See `Fillet 3` for the radius that worked, and keep the wall at 2.4 mm or more.\n\n\
        - Sketch the profile on the front plane\n- Extrude it, then mirror\n  - one nested step\n\n\
        1. measure\n2. check\n\n> Do not shell before the fillet.\n\n```\nr = wall * 2\n```\n\n---\n\nDone.";

    fn with_ctx(run: impl FnOnce(&egui::Context)) {
        let ctx = egui::Context::default();
        let mut run = Some(run);
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            if let Some(run) = run.take() {
                run(ui.ctx());
            }
        });
        output.textures_delta.clear();
        assert!(run.is_none(), "the test body must have run");
    }

    fn plain(block: &Block) -> String {
        block.spans.iter().map(|span| span.text.as_str()).collect()
    }

    #[test]
    fn markdown_becomes_the_expected_blocks() {
        let blocks = parse(SAMPLE);
        let summary: Vec<(BlockKind, u8, Option<&str>)> = blocks
            .iter()
            .map(|block| (block.kind, block.list_depth, block.marker.as_deref()))
            .collect();
        assert_eq!(
            summary,
            [
                (BlockKind::Heading(1), 0, None),
                (BlockKind::Paragraph, 0, None),
                (BlockKind::Paragraph, 1, Some("•")),
                (BlockKind::Paragraph, 1, Some("•")),
                (BlockKind::Paragraph, 2, Some("•")),
                (BlockKind::Paragraph, 1, Some("1.")),
                (BlockKind::Paragraph, 1, Some("2.")),
                (BlockKind::Paragraph, 0, None),
                (BlockKind::Code, 0, None),
                (BlockKind::Rule, 0, None),
                (BlockKind::Paragraph, 0, None),
            ]
        );
        assert!(blocks[1].spans.iter().any(|span| span.style.bold && span.text == "outer edges"));
        assert!(blocks[1].spans.iter().any(|span| span.style.code && span.text == "Fillet 3"));
        assert_eq!(blocks[7].quote_depth, 1);
        assert_eq!(plain(&blocks[8]), "r = wall * 2");
    }

    #[test]
    fn a_single_enter_keeps_its_line_break() {
        assert_eq!(plain(&parse("first\nsecond")[0]), "first\nsecond");
    }

    #[test]
    fn unsupported_markdown_stays_visible_as_text() {
        assert_eq!(plain(&parse("- [ ] check the wall")[0]), "[ ] check the wall");
        assert_eq!(plain(&parse("a <b>c</b>")[0]), "a <b>c</b>");
    }

    #[test]
    fn title_is_the_first_line_without_markdown_marks() {
        assert_eq!(title(SAMPLE), "Bracket notes");
        assert_eq!(title("\n\n**Why** this works\nmore"), "Why this works");
        assert_eq!(title("---\n\n- first step"), "first step");
        assert_eq!(title("  \n"), "");
    }

    #[test]
    fn rows_hold_all_of_the_text_in_order() {
        with_ctx(|ctx| {
            let source = "alpha beta gamma delta epsilon zeta eta theta\niota kappa";
            let layout = NoteLayout::new(ctx, source, 14.0, 110.0);
            assert!(layout.rows.len() > 3, "the sample must wrap: {:?}", layout.rows);
            let joined: String = layout
                .rows
                .iter()
                .flat_map(|row| &row.spans)
                .map(|span| span.text.as_str())
                .collect();
            assert_eq!(joined, source.replace('\n', ""));
            for pair in layout.rows.windows(2) {
                assert!(pair[1].position.y > pair[0].position.y);
            }
        });
    }

    /// The text must fit the same card at every zoom using the breaks chosen
    /// once: a line that outgrew its scaled column would show that the text and
    /// the card no longer share one transform.
    #[test]
    fn scaled_lines_stay_inside_the_scaled_column() {
        with_ctx(|ctx| {
            let width = 240.0;
            let layout = NoteLayout::new(ctx, SAMPLE, 14.0, width);
            let colors = NoteColors::from_theme(&crate::theme::CanvasTheme::default());
            for zoom in [0.1, 0.25, 0.5, 0.8, 1.0, 1.7, 2.5, 4.0] {
                for row in &layout.rows {
                    let job =
                        layout_job(row.kind, &row.spans, row.size * zoom, f32::INFINITY, &colors);
                    let galley = ctx.fonts_mut(|fonts| fonts.layout_job(job));
                    let right = row.position.x * zoom + galley.size().x;
                    assert!(
                        right <= width * zoom + 1.5,
                        "zoom {zoom}: {:?} ends at {right}, column is {}",
                        row.spans,
                        width * zoom
                    );
                }
            }
        });
    }

    #[test]
    fn a_long_title_is_one_line_that_ends_in_an_ellipsis() {
        with_ctx(|ctx| {
            let shown = |width| {
                let layout = NoteLayout::title(ctx, "Bracket notes for the left arm", 16.0, width);
                assert_eq!(layout.rows.len(), 1);
                assert_eq!(layout.height(), title_height(16.0));
                let row = &layout.rows[0];
                assert!(row.position.y >= 0.0 && row.position.y + row.height <= layout.height());
                row.spans[0].text.clone()
            };
            assert_eq!(shown(1000.0), "Bracket notes for the left arm");
            let cut = shown(90.0);
            assert!(cut.starts_with("Brac") && cut.ends_with('…'), "{cut}");
            assert!(cut.chars().count() < 20, "{cut}");
        });
    }

    #[test]
    fn a_narrower_column_needs_more_height() {
        with_ctx(|ctx| {
            let wide = NoteLayout::new(ctx, SAMPLE, 14.0, 400.0).height();
            let narrow = NoteLayout::new(ctx, SAMPLE, 14.0, 160.0).height();
            assert!(narrow > wide, "narrow {narrow} must be taller than wide {wide}");
        });
    }
}
