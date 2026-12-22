//! Unified inline layout for text with formula boxes.
//!
//! A paragraph is a sequence of [`InlineItem`]s covering the plain byte range in
//! order. Text items are shaped once by the window text system; formula boxes
//! contribute only their logical metrics and an opaque content key. Line
//! breaking, justification and vertical alignment happen here, and painting,
//! hit testing and selection rectangles all read x through
//! [`JustifyPlan::glyph_x`] and [`JustifyPlan::line_end`].
//!
//! The layout never holds a rendered image: [`InlineLayout::paint`] receives an
//! [`InlineImages`] view keyed by the formula key and byte range, and reports a
//! missing image instead of drawing a stale one.

use std::{
    fmt,
    ops::Range,
    sync::{Arc, OnceLock},
};

use smallvec::SmallVec;

use crate::{
    App, Bounds, Corners, Hsla, Pixels, Point, RenderImage, SharedString, Size, StrikethroughStyle,
    TextAlign, TextRun, UnderlineStyle, Window, point, px, size,
};

use super::justify::{JustifyAtom, JustifyPlan, plan_justification};
use super::line_wrapper::LineWrapper;
use super::{ShapedLine, WindowTextSystem};

/// A canonical, opaque key for one rendered formula. The application derives it
/// from its formula key (latex, display, scale, color, font size); layout only
/// compares it.
pub type InlineFormulaKey = [u8; 32];

/// The identity of a formula box: content key plus its plain byte range.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InlineFormulaRef {
    /// Formula cache key digest at build time.
    pub key: InlineFormulaKey,
    /// Plain byte range of the `$latex$` spelling.
    pub byte_range: Range<usize>,
}

/// One item of a paragraph's plain byte stream.
#[derive(Clone, Debug)]
pub enum InlineItem {
    /// Styled text shaped by the window text system.
    Text(InlineTextItem),
    /// A ready formula box with logical metrics and an opaque content key.
    Formula(InlineFormulaItem),
    /// A hard line break occupying one plain byte (a space in the app's plain).
    HardBreak {
        /// Plain byte covered by the break (exactly one byte).
        byte_range: Range<usize>,
    },
}

/// A contiguous styled text run in the plain byte stream.
#[derive(Clone, Debug)]
pub struct InlineTextItem {
    /// Absolute plain byte range; `text.len()` bytes.
    pub byte_range: Range<usize>,
    /// Text of this item; it must not contain `\n`.
    pub text: SharedString,
    /// Font/color/underline/strikethrough runs covering `text` exactly.
    pub runs: Vec<TextRun>,
    /// Logical font size used to shape this item.
    pub font_size: Pixels,
}

/// A ready inline formula box; its image is supplied later at paint time.
#[derive(Clone, Debug)]
pub struct InlineFormulaItem {
    /// Absolute plain byte range of the `$latex$` spelling.
    pub byte_range: Range<usize>,
    /// Opaque content digest of the formula raster key.
    pub key: InlineFormulaKey,
    /// Logical width from the formula cache; never scaled here.
    pub width: Pixels,
    /// Logical height from the formula cache; never scaled here.
    pub height: Pixels,
    /// Baseline to image top (ascent).
    pub baseline: Pixels,
}

/// Fixed vertical metrics and available width for one inline layout.
#[derive(Clone, Copy, Debug)]
pub struct InlineLayoutParams {
    /// Height of the text line box (28 for reply body text).
    pub text_line_height: Pixels,
    /// Baseline of the text line relative to its top (18.2 for reply body text).
    pub formula_baseline: Pixels,
    /// Width available for wrapping. Zero means unlimited.
    pub wrap_width: Pixels,
}

/// Why a paragraph's item list cannot be laid out as given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineLayoutError {
    /// The next item does not start where the previous one ended.
    BytesNotContiguous {
        /// Byte offset the next item had to start at.
        expected: usize,
        /// Byte offset it actually starts at.
        found: usize,
    },
    /// A text item's byte range is not `text.len()` bytes long.
    TextLengthMismatch {
        /// Length of the declared byte range.
        expected: usize,
        /// Length of `text`.
        found: usize,
    },
    /// Text run lengths do not cover the item's text exactly.
    TextRunsMismatch {
        /// Number of text bytes.
        expected: usize,
        /// Sum of the run lengths.
        found: usize,
    },
    /// Text items must use `HardBreak` instead of an embedded newline.
    TextContainsNewline,
    /// A formula item has an empty byte range.
    EmptyFormulaRange,
    /// Formula width/height/baseline are negative or not finite.
    FormulaMetricsInvalid,
    /// A hard break must cover exactly one plain byte.
    HardBreakLength,
    /// A caller passed a range outside this layout.
    InvalidRange,
}

impl fmt::Display for InlineLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BytesNotContiguous { expected, found } => {
                write!(
                    f,
                    "inline items are not contiguous at byte {found} (expected {expected})"
                )
            }
            Self::TextLengthMismatch { expected, found } => {
                write!(
                    f,
                    "text item byte range length {expected} != text length {found}"
                )
            }
            Self::TextRunsMismatch { expected, found } => {
                write!(
                    f,
                    "text runs cover {found} bytes, item has {expected} bytes"
                )
            }
            Self::TextContainsNewline => write!(f, "text item contains a newline; use HardBreak"),
            Self::EmptyFormulaRange => write!(f, "formula item has an empty byte range"),
            Self::FormulaMetricsInvalid => {
                write!(f, "formula metrics must be finite and non-negative")
            }
            Self::HardBreakLength => write!(f, "hard break must cover exactly one plain byte"),
            Self::InvalidRange => write!(f, "plain range does not belong to this layout"),
        }
    }
}

impl std::error::Error for InlineLayoutError {}

/// Read-only view of the current formula images. Keyed by content key and plain
/// byte range, never by item index: rebuilding items can renumber them.
pub trait InlineImages {
    /// Current image for this formula key and plain byte range, if any.
    fn image(&self, key: &InlineFormulaKey, byte_range: &Range<usize>) -> Option<Arc<RenderImage>>;
}

/// Missing images reported by [`InlineLayout::paint`]. The caller turns these
/// formulas back into `$latex$` text and rebuilds the items.
#[derive(Clone, Debug, Default)]
pub struct InlinePaintResult {
    /// Formulas whose images were not available; the caller rebuilds them as
    /// Pending text instead of painting a stale image.
    pub missing: SmallVec<[InlineFormulaRef; 2]>,
}

#[derive(Clone, Copy, Debug)]
struct RawAtom {
    kind: RawKind,
    /// Absolute x inside the current hard segment.
    x: Pixels,
    end: Pixels,
    byte_start: usize,
    byte_end: usize,
}

#[derive(Clone, Copy, Debug)]
enum RawKind {
    Text {
        item: usize,
        run_ix: usize,
        glyph_ix: usize,
        ch: char,
    },
    Formula {
        item: usize,
        key: InlineFormulaKey,
        width: Pixels,
        height: Pixels,
        baseline: Pixels,
    },
}

impl RawAtom {
    fn is_space(self) -> bool {
        matches!(self.kind, RawKind::Text { ch, .. } if ch.is_whitespace())
    }
}

#[derive(Clone, Debug)]
struct LineAtom {
    raw: RawAtom,
    /// x relative to the visual line's left edge (natural, before justify).
    x: Pixels,
}

#[derive(Clone, Debug)]
struct Line {
    top: Pixels,
    height: Pixels,
    /// Text/formula baseline relative to the line top (after vertical expansion).
    baseline: Pixels,
    natural_end: Pixels,
    byte_start: usize,
    byte_end: usize,
    /// Index of this line's first atom in the concatenated JustifyPlan.
    plan_base: usize,
    /// True for the last visual line before a hard break or the paragraph end. Such a
    /// line keeps its natural spacing.
    ends_segment: bool,
    atoms: Vec<LineAtom>,
}

/// A laid out paragraph: shaped text items, visual lines and one shared
/// justification plan. It contains no images and no per-frame allocations.
#[derive(Clone, Debug)]
pub struct InlineLayout {
    items: Vec<InlineItem>,
    shaped: Vec<Option<ShapedLine>>,
    lines: Vec<Line>,
    /// Computed on the first Justify paint/hit/range; Left never pays for it.
    plan: OnceLock<JustifyPlan>,
    params: InlineLayoutParams,
    plain_len: usize,
    size: Size<Pixels>,
}

/// One hit/selection rectangle. Formula rectangles are painted above the image
/// (the owner's overlay rule); text rectangles use the glyph box.
#[derive(Clone, Copy, Debug)]
pub struct InlineRangeRect {
    /// Selection/highlight rectangle in the caller's coordinate space.
    pub bounds: Bounds<Pixels>,
    /// True for a formula box, false for a run of text glyph boxes.
    pub formula: bool,
}

/// How a hit test position maps to a byte.
#[derive(Clone, Copy, Debug)]
pub struct InlineHit {
    /// Plain byte the position maps to, as a selection end: the right half of a formula
    /// box maps to the box's exclusive end.
    pub index: usize,
    /// First plain byte of the glyph or formula box under the point; equal to `index` when
    /// `inside` is false. Link clicks use it, because `index` on a box's right half already
    /// belongs to whatever follows the box.
    pub atom_start: usize,
    /// False when the point lies left/right of the line (used for drag clamping).
    pub inside: bool,
}

impl InlineHit {
    fn outside(index: usize) -> Self {
        Self {
            index,
            atom_start: index,
            inside: false,
        }
    }
}

impl InlineLayout {
    /// Shape the text items and lay out lines, hard breaks and formula boxes.
    /// The justification plan is computed lazily on the first Justify query.
    pub fn new(
        text_system: &WindowTextSystem,
        items: Vec<InlineItem>,
        params: InlineLayoutParams,
    ) -> Result<Arc<Self>, InlineLayoutError> {
        validate_items(&items)?;
        let plain_len = items
            .last()
            .map(|item| match item {
                InlineItem::Text(item) => item.byte_range.end,
                InlineItem::Formula(item) => item.byte_range.end,
                InlineItem::HardBreak { byte_range } => byte_range.end,
            })
            .unwrap_or(0);

        let mut shaped = Vec::with_capacity(items.len());
        for item in &items {
            shaped.push(match item {
                InlineItem::Text(item) => Some(text_system.shape_line(
                    item.text.clone(),
                    item.font_size,
                    &item.runs,
                    None,
                )),
                _ => None,
            });
        }

        let segments = build_segments(&items, &shaped);
        let mut lines = Vec::new();
        for segment in &segments {
            let line_ranges = if params.wrap_width > px(0.0) {
                break_segment(&segment.atoms, params.wrap_width)
            } else {
                vec![(0, segment.atoms.len())]
            };
            let last_range = line_ranges.len().saturating_sub(1);
            for (range_ix, (start, end)) in line_ranges.into_iter().enumerate() {
                let atom_slice = &segment.atoms[start..end];
                let (line_atoms, natural_end) = if atom_slice.is_empty() {
                    (Vec::new(), px(0.0))
                } else {
                    let start_x = atom_slice[0].x;
                    let mut atoms = Vec::with_capacity(atom_slice.len());
                    for raw in atom_slice.iter().copied() {
                        atoms.push(LineAtom {
                            raw,
                            x: raw.x - start_x,
                        });
                    }
                    let natural_end = atom_slice.last().map_or(px(0.0), |atom| atom.end - start_x);
                    (atoms, natural_end)
                };
                let byte_start = line_atoms
                    .first()
                    .map_or(segment.plain_start, |atom| atom.raw.byte_start);
                let mut byte_end = line_atoms
                    .last()
                    .map_or(segment.plain_end, |atom| atom.raw.byte_end);
                if line_atoms.is_empty() || (range_ix == last_range && segment.hard_break) {
                    byte_end = segment.plain_end;
                }
                lines.push(Line {
                    top: px(0.0),
                    height: params.text_line_height,
                    baseline: params.formula_baseline,
                    natural_end,
                    byte_start,
                    byte_end,
                    plan_base: 0,
                    ends_segment: range_ix == last_range,
                    atoms: line_atoms,
                });
            }
        }
        if lines.is_empty() {
            lines.push(Line {
                top: px(0.0),
                height: params.text_line_height,
                baseline: params.formula_baseline,
                natural_end: px(0.0),
                byte_start: 0,
                byte_end: plain_len,
                plan_base: 0,
                ends_segment: true,
                atoms: Vec::new(),
            });
        }

        // `JustifyPlan::extra_before` is concatenated across lines, so each line
        // remembers the ordinal base of its first atom; the plan itself is built
        // lazily on the first Justify query.
        let mut plan_base = 0usize;
        for line in &mut lines {
            line.plan_base = plan_base;
            plan_base += line.atoms.len();
        }

        // Vertical metrics: every formula box is aligned to the fixed baseline B;
        // the line grows to cover the union of the text line box and all formulas.
        let text_height = params.text_line_height;
        let mut top = px(0.0);
        for line in &mut lines {
            let mut min_top = px(0.0);
            let mut max_bottom = text_height;
            for atom in &line.atoms {
                if let RawKind::Formula {
                    height, baseline, ..
                } = atom.raw.kind
                {
                    let formula_top = params.formula_baseline - baseline;
                    let formula_bottom = formula_top + height;
                    min_top = min_top.min(formula_top);
                    max_bottom = max_bottom.max(formula_bottom);
                }
            }
            let shift = -min_top;
            line.top = top;
            line.height = max_bottom - min_top;
            line.baseline = params.formula_baseline + shift;
            top += line.height;
        }

        let max_content_end = lines
            .iter()
            .map(line_content_end)
            .fold(px(0.0), |acc, end| acc.max(end));
        let width = params.wrap_width.max(max_content_end);
        Ok(Arc::new(Self {
            items,
            shaped,
            lines,
            plan: OnceLock::new(),
            params,
            plain_len,
            size: size(width, top),
        }))
    }

    /// Build and cache the shared justification plan on first use. Left paints
    /// and hit tests never call this; Justify paint, hit and range rectangles all
    /// read x through the same plan.
    fn plan(&self) -> &JustifyPlan {
        self.plan.get_or_init(|| {
            let mut plan = JustifyPlan::default();
            // `plan_justification` leaves the last line it is given unstretched, so every
            // hard segment is planned on its own.
            for segment in self.lines.split_inclusive(|line| line.ends_segment) {
                let line_atoms: Vec<Vec<JustifyAtom>> = segment
                    .iter()
                    .map(|line| {
                        line.atoms
                            .iter()
                            .map(|atom| match atom.raw.kind {
                                RawKind::Text { ch, .. } => JustifyAtom::glyph(ch, atom.x),
                                RawKind::Formula { width, .. } => {
                                    JustifyAtom::formula(atom.x, width)
                                }
                            })
                            .collect()
                    })
                    .collect();
                let plan_lines: Vec<(&[JustifyAtom], Pixels)> = line_atoms
                    .iter()
                    .zip(segment)
                    .map(|(atoms, line)| (atoms.as_slice(), line.natural_end))
                    .collect();
                plan.append(plan_justification(&plan_lines, self.params.wrap_width));
            }
            plan
        })
    }

    /// Measured size: width is `max(wrap_width, content right edge)`, height is
    /// the sum of the visual line heights.
    pub fn size(&self) -> Size<Pixels> {
        self.size
    }

    /// Number of plain bytes covered by the items.
    pub fn plain_len(&self) -> usize {
        self.plain_len
    }

    /// Number of visual lines.
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Bounds of one visual line at `origin`, or `None` for an invalid index.
    pub fn line_bounds(&self, line: usize, origin: Point<Pixels>) -> Option<Bounds<Pixels>> {
        let line = self.lines.get(line)?;
        let width = self.size.width;
        Some(Bounds::new(
            point(origin.x, origin.y + line.top),
            size(width, line.height),
        ))
    }

    /// Final x of one line atom, relative to the layout's left edge.
    fn atom_x(&self, line_ix: usize, ordinal: usize, align: TextAlign) -> Pixels {
        let line = &self.lines[line_ix];
        let atom = &line.atoms[ordinal];
        if align == TextAlign::Justify {
            self.plan()
                .glyph_x(px(0.0), atom.x, line.plan_base + ordinal)
        } else {
            atom.x
        }
    }

    /// Right edge of one line atom (for underlines/text rows); formulas are not
    /// underlined and use their own box.
    fn atom_right(&self, line_ix: usize, ordinal: usize, align: TextAlign) -> Pixels {
        let line = &self.lines[line_ix];
        if ordinal + 1 < line.atoms.len() {
            self.atom_x(line_ix, ordinal + 1, align)
        } else {
            match align {
                TextAlign::Justify => self.plan().line_end(px(0.0), line_ix, line.natural_end),
                _ => line.natural_end,
            }
        }
    }

    fn line_end_x(&self, line_ix: usize, align: TextAlign) -> Pixels {
        let line = &self.lines[line_ix];
        match align {
            TextAlign::Justify => self.plan().line_end(px(0.0), line_ix, line.natural_end),
            _ => line.natural_end,
        }
    }

    /// Map a layout point (absolute screen coordinates) to a plain byte.
    /// `inside` is false when the point is left/right of the line; callers that
    /// only need in-line hit testing can ignore those results.
    pub fn index_for_position(
        &self,
        origin: Point<Pixels>,
        position: Point<Pixels>,
        align: TextAlign,
    ) -> InlineHit {
        let y = position.y - origin.y;
        if y < px(0.0) {
            return InlineHit::outside(0);
        }
        let Some((line_ix, _)) = self
            .lines
            .iter()
            .enumerate()
            .find(|(_, line)| y <= line.top + line.height)
        else {
            return InlineHit::outside(self.plain_len);
        };
        let line = &self.lines[line_ix];
        let x = position.x - origin.x;
        let line_end_x = self.line_end_x(line_ix, align);
        if x < px(0.0) {
            return InlineHit::outside(line.byte_start);
        }
        if x >= line_end_x {
            return InlineHit::outside(line.byte_end);
        }
        let mut last: Option<usize> = None;
        for ordinal in 0..line.atoms.len() {
            if self.atom_x(line_ix, ordinal, align) <= x {
                last = Some(ordinal);
            } else {
                break;
            }
        }
        let Some(ordinal) = last else {
            return InlineHit {
                index: line.byte_start,
                atom_start: line.byte_start,
                inside: true,
            };
        };
        let atom = &line.atoms[ordinal];
        let index = match atom.raw.kind {
            RawKind::Text { .. } => atom.raw.byte_start,
            RawKind::Formula { width, .. } => {
                let left = self.atom_x(line_ix, ordinal, align);
                if x < left + width / 2.0 {
                    atom.raw.byte_start
                } else {
                    atom.raw.byte_end
                }
            }
        };
        InlineHit {
            index,
            atom_start: atom.raw.byte_start,
            inside: true,
        }
    }

    /// Map a plain byte to a layout point. The y is the visual line's top, like
    /// `TextLayout::position_for_index`; formula start/end map to its box edges.
    pub fn position_for_index(
        &self,
        origin: Point<Pixels>,
        index: usize,
        align: TextAlign,
    ) -> Option<Point<Pixels>> {
        let line_ix = self.line_for_index(index)?;
        let line = &self.lines[line_ix];
        let line_end = self.line_end_x(line_ix, align);
        let mut x = line_end;
        'atoms: for ordinal in 0..line.atoms.len() {
            let atom = &line.atoms[ordinal];
            match atom.raw.kind {
                RawKind::Formula { width, .. } => {
                    if index >= atom.raw.byte_start && index <= atom.raw.byte_end {
                        let x0 = self.atom_x(line_ix, ordinal, align);
                        x = if index >= atom.raw.byte_end {
                            x0 + width
                        } else {
                            x0
                        };
                        break 'atoms;
                    }
                }
                RawKind::Text { .. } => {
                    if index >= atom.raw.byte_start && index < atom.raw.byte_end {
                        x = self.atom_x(line_ix, ordinal, align);
                        break 'atoms;
                    }
                }
            }
        }
        Some(point(origin.x + x, origin.y + line.top))
    }

    fn line_for_index(&self, index: usize) -> Option<usize> {
        if index > self.plain_len {
            return None;
        }
        for (line_ix, line) in self.lines.iter().enumerate() {
            if index >= line.byte_start && index < line.byte_end {
                return Some(line_ix);
            }
        }
        if index == self.plain_len {
            return self.lines.len().checked_sub(1);
        }
        None
    }

    /// Rectangles covering `range`, left to right per line. Text rectangles use the glyph
    /// box. A formula rectangle covers the complete box and at least the neighbouring text's
    /// glyph box, so one selection reads as one band. Both kinds reach the next atom, which
    /// closes the justification gaps.
    pub fn range_rects(
        &self,
        range: Range<usize>,
        origin: Point<Pixels>,
        align: TextAlign,
    ) -> SmallVec<[InlineRangeRect; 4]> {
        let mut out = SmallVec::new();
        if range.is_empty() || range.start >= range.end || range.end > self.plain_len {
            return out;
        }
        for (line_ix, line) in self.lines.iter().enumerate() {
            let glyph_inset =
                (self.params.text_line_height - self.params.text_line_height * 0.68) / 2.0;
            let shift = line.baseline - self.params.formula_baseline;
            let text_top = origin.y + line.top + shift + glyph_inset;
            let text_height = self.params.text_line_height * 0.68;
            let mut run_start: Option<(Pixels, Pixels)> = None;
            let flush_run = |run: &mut Option<(Pixels, Pixels)>,
                             out: &mut SmallVec<[InlineRangeRect; 4]>| {
                if let Some((left, right)) = run.take() {
                    out.push(InlineRangeRect {
                        bounds: Bounds::new(
                            point(origin.x + left, text_top),
                            size(right - left, text_height),
                        ),
                        formula: false,
                    });
                }
            };
            for ordinal in 0..line.atoms.len() {
                let atom = &line.atoms[ordinal];
                match atom.raw.kind {
                    RawKind::Text { .. } => {
                        if range.start < atom.raw.byte_end && range.end > atom.raw.byte_start {
                            let x = self.atom_x(line_ix, ordinal, align);
                            let right = self.atom_right(line_ix, ordinal, align);
                            match &mut run_start {
                                Some((_, last)) if (*last - x).abs() <= px(0.01) => {
                                    *last = right;
                                }
                                Some(_) => {
                                    flush_run(&mut run_start, &mut out);
                                    run_start = Some((x, right));
                                }
                                None => run_start = Some((x, right)),
                            }
                        } else {
                            flush_run(&mut run_start, &mut out);
                        }
                    }
                    RawKind::Formula {
                        width,
                        height,
                        baseline,
                        ..
                    } => {
                        flush_run(&mut run_start, &mut out);
                        if range.start < atom.raw.byte_end && range.end > atom.raw.byte_start {
                            let x = self.atom_x(line_ix, ordinal, align);
                            let right = self.atom_right(line_ix, ordinal, align).max(x + width);
                            let box_top = origin.y + line.top + line.baseline - baseline;
                            let top = box_top.min(text_top);
                            let bottom = (box_top + height).max(text_top + text_height);
                            out.push(InlineRangeRect {
                                bounds: Bounds::new(
                                    point(origin.x + x, top),
                                    size(right - x, bottom - top),
                                ),
                                formula: true,
                            });
                        }
                    }
                }
            }
            flush_run(&mut run_start, &mut out);
        }
        out
    }

    /// Paint the paragraph and its formula images. Text and formulas are painted
    /// in atom order; the caller paints selection/quote/flash overlays, with
    /// formula boxes covered above their images. Missing images are returned so
    /// the caller can turn those formulas back into `$latex$` text.
    pub fn paint(
        &self,
        origin: Point<Pixels>,
        align: TextAlign,
        images: &dyn InlineImages,
        window: &mut Window,
        _cx: &mut App,
    ) -> crate::Result<InlinePaintResult> {
        let mut missing = SmallVec::new();
        for (line_ix, line) in self.lines.iter().enumerate() {
            let baseline_y = origin.y + line.top + line.baseline;
            let shift = line.baseline - self.params.formula_baseline;
            for ordinal in 0..line.atoms.len() {
                let atom = &line.atoms[ordinal];
                match atom.raw.kind {
                    RawKind::Text {
                        item,
                        run_ix,
                        glyph_ix,
                        ..
                    } => {
                        let Some(shaped) = self.shaped.get(item).and_then(|item| item.as_ref())
                        else {
                            continue;
                        };
                        let Some(run) = shaped.layout.runs.get(run_ix) else {
                            continue;
                        };
                        let Some(glyph) = run.glyphs.get(glyph_ix) else {
                            continue;
                        };
                        let (color, underline, strikethrough) = decoration_for(shaped, glyph.index);
                        let x = origin.x + self.atom_x(line_ix, ordinal, align);
                        let baseline = point(x, baseline_y);
                        if glyph.is_emoji {
                            window.paint_emoji(
                                baseline,
                                run.font_id,
                                glyph.id,
                                shaped.layout.font_size,
                            )?;
                        } else {
                            window.paint_glyph(
                                baseline,
                                run.font_id,
                                glyph.id,
                                shaped.layout.font_size,
                                color,
                            )?;
                        }
                        let right = origin.x + self.atom_right(line_ix, ordinal, align);
                        if let Some(style) = underline {
                            window.paint_underline(
                                point(x, baseline_y + shaped.layout.descent * 0.618),
                                right - x,
                                &style,
                            );
                        }
                        if let Some(style) = strikethrough {
                            window.paint_strikethrough(
                                point(x, baseline_y - shaped.layout.ascent * 0.25),
                                right - x,
                                &style,
                            );
                        }
                    }
                    RawKind::Formula {
                        item,
                        key,
                        width,
                        height,
                        baseline,
                        ..
                    } => {
                        let Some(formula) = self.items.get(item) else {
                            continue;
                        };
                        let byte_range = match formula {
                            InlineItem::Formula(item) => item.byte_range.clone(),
                            _ => continue,
                        };
                        let x = origin.x + self.atom_x(line_ix, ordinal, align);
                        let top =
                            origin.y + line.top + self.params.formula_baseline - baseline + shift;
                        if let Some(image) = images.image(&key, &byte_range) {
                            window.paint_image(
                                Bounds::new(point(x, top), size(width, height)),
                                Corners::default(),
                                image,
                                0,
                                false,
                            )?;
                        } else {
                            missing.push(InlineFormulaRef { key, byte_range });
                        }
                    }
                }
            }
        }
        Ok(InlinePaintResult { missing })
    }
}

/// Right edge of a line's last visible atom; trailing spaces never extend it.
/// Used for the measured width before any justification plan exists.
fn line_content_end(line: &Line) -> Pixels {
    let Some(last_visible) = line.atoms.iter().rposition(|atom| !atom.raw.is_space()) else {
        return px(0.0);
    };
    let atom = &line.atoms[last_visible];
    match atom.raw.kind {
        RawKind::Formula { width, .. } => atom.x + width,
        RawKind::Text { .. } => line
            .atoms
            .get(last_visible + 1)
            .map_or(line.natural_end, |next| next.x),
    }
}

fn decoration_for(
    shaped: &ShapedLine,
    index: usize,
) -> (Hsla, Option<UnderlineStyle>, Option<StrikethroughStyle>) {
    let mut end = 0usize;
    for run in &shaped.decoration_runs {
        end += run.len as usize;
        if index < end {
            return (run.color, run.underline.clone(), run.strikethrough.clone());
        }
    }
    (
        shaped
            .decoration_runs
            .last()
            .map_or(Hsla::default(), |run| run.color),
        None,
        None,
    )
}

struct Segment {
    atoms: Vec<RawAtom>,
    plain_start: usize,
    plain_end: usize,
    hard_break: bool,
}

fn validate_items(items: &[InlineItem]) -> Result<(), InlineLayoutError> {
    let mut expected = 0usize;
    for item in items {
        match item {
            InlineItem::Text(item) => {
                if item.byte_range.start != expected {
                    return Err(InlineLayoutError::BytesNotContiguous {
                        expected,
                        found: item.byte_range.start,
                    });
                }
                if item.byte_range.len() != item.text.len() {
                    return Err(InlineLayoutError::TextLengthMismatch {
                        expected: item.byte_range.len(),
                        found: item.text.len(),
                    });
                }
                let runs: usize = item.runs.iter().map(|run| run.len).sum();
                if runs != item.text.len() {
                    return Err(InlineLayoutError::TextRunsMismatch {
                        expected: item.text.len(),
                        found: runs,
                    });
                }
                if item.text.contains('\n') {
                    return Err(InlineLayoutError::TextContainsNewline);
                }
                expected = item.byte_range.end;
            }
            InlineItem::Formula(item) => {
                if item.byte_range.start != expected {
                    return Err(InlineLayoutError::BytesNotContiguous {
                        expected,
                        found: item.byte_range.start,
                    });
                }
                if item.byte_range.is_empty() {
                    return Err(InlineLayoutError::EmptyFormulaRange);
                }
                let width = f32::from(item.width);
                let height = f32::from(item.height);
                let baseline = f32::from(item.baseline);
                if !width.is_finite()
                    || !height.is_finite()
                    || !baseline.is_finite()
                    || item.width < px(0.0)
                    || item.height < px(0.0)
                    || item.baseline < px(0.0)
                {
                    return Err(InlineLayoutError::FormulaMetricsInvalid);
                }
                expected = item.byte_range.end;
            }
            InlineItem::HardBreak { byte_range } => {
                if byte_range.start != expected {
                    return Err(InlineLayoutError::BytesNotContiguous {
                        expected,
                        found: byte_range.start,
                    });
                }
                if byte_range.len() != 1 {
                    return Err(InlineLayoutError::HardBreakLength);
                }
                expected = byte_range.end;
            }
        }
    }
    Ok(())
}

/// End of the cluster starting at `start`: the next cluster's start, or the text's end.
/// `cluster_starts` is sorted and free of duplicates.
fn cluster_end(cluster_starts: &[usize], start: usize, text_len: usize) -> usize {
    let next = cluster_starts.partition_point(|candidate| *candidate <= start);
    cluster_starts.get(next).copied().unwrap_or(text_len)
}

fn build_segments(items: &[InlineItem], shaped: &[Option<ShapedLine>]) -> Vec<Segment> {
    let mut segments = Vec::new();
    let mut atoms = Vec::new();
    let mut cursor = px(0.0);
    let mut plain_start = 0usize;
    let mut plain_end = 0usize;
    for (item_ix, item) in items.iter().enumerate() {
        match item {
            InlineItem::Text(item) => {
                let Some(shaped) = shaped.get(item_ix).and_then(|line| line.as_ref()) else {
                    continue;
                };
                let mut glyphs = Vec::new();
                for (run_ix, run) in shaped.layout.runs.iter().enumerate() {
                    for (glyph_ix, glyph) in run.glyphs.iter().enumerate() {
                        glyphs.push((run_ix, glyph_ix, glyph));
                    }
                }
                let item_end = cursor + shaped.layout.width;
                // One glyph can spell several characters (an emoji sequence, a base with
                // its combining marks): its bytes run up to the next cluster's start.
                let mut cluster_starts: Vec<usize> =
                    glyphs.iter().map(|(_, _, glyph)| glyph.index).collect();
                cluster_starts.sort_unstable();
                cluster_starts.dedup();
                for (index, (run_ix, glyph_ix, glyph)) in glyphs.iter().enumerate() {
                    let ch = item
                        .text
                        .get(glyph.index..)
                        .and_then(|rest| rest.chars().next())
                        .unwrap_or('\u{FFFD}');
                    let cluster_end = cluster_end(&cluster_starts, glyph.index, item.text.len());
                    let x = cursor + glyph.position.x;
                    let end = glyphs
                        .get(index + 1)
                        .map_or(item_end, |(_, _, next)| cursor + next.position.x);
                    atoms.push(RawAtom {
                        kind: RawKind::Text {
                            item: item_ix,
                            run_ix: *run_ix,
                            glyph_ix: *glyph_ix,
                            ch,
                        },
                        x,
                        end,
                        byte_start: item.byte_range.start + glyph.index,
                        byte_end: item.byte_range.start + cluster_end,
                    });
                }
                cursor = item_end;
                plain_end = item.byte_range.end;
            }
            InlineItem::Formula(item) => {
                let x = cursor;
                let end = x + item.width;
                atoms.push(RawAtom {
                    kind: RawKind::Formula {
                        item: item_ix,
                        key: item.key,
                        width: item.width,
                        height: item.height,
                        baseline: item.baseline,
                    },
                    x,
                    end,
                    byte_start: item.byte_range.start,
                    byte_end: item.byte_range.end,
                });
                cursor = end;
                plain_end = item.byte_range.end;
            }
            InlineItem::HardBreak { byte_range } => {
                segments.push(Segment {
                    atoms: std::mem::take(&mut atoms),
                    plain_start,
                    plain_end: byte_range.end,
                    hard_break: true,
                });
                plain_start = byte_range.end;
                cursor = px(0.0);
                plain_end = byte_range.end;
            }
        }
    }
    segments.push(Segment {
        atoms,
        plain_start,
        plain_end,
        hard_break: false,
    });
    segments
}

/// Greedy line breaking over text glyphs and neutral formula atoms. Text-to-text
/// break decisions come from `LineWrapper::may_break_between` and its word-char
/// rules; formula atoms behave like neutral words for kinsoku.
fn break_segment(atoms: &[RawAtom], wrap_width: Pixels) -> Vec<(usize, usize)> {
    let n = atoms.len();
    if n == 0 {
        return vec![(0, 0)];
    }
    let candidates = break_candidates(atoms);
    let mut lines = Vec::new();
    let mut line_start = 0usize;
    let mut last_candidate: Option<usize> = None;
    let mut i = 0usize;
    while i < n {
        if i > line_start && candidates[i] {
            last_candidate = Some(i);
        }
        let line_x = atoms[line_start].x;
        let width = atoms[i].end - line_x;
        if width > wrap_width && i > line_start {
            if last_candidate.is_none() && !kinsoku_allows_break(atoms, i) {
                i += 1;
                continue;
            }
            let break_at = last_candidate.take().unwrap_or(i);
            let break_at = break_at.max(line_start + 1).min(i);
            lines.push((line_start, break_at));
            line_start = break_at;
            i = line_start;
            last_candidate = None;
            if i < n && candidates[i] && i > line_start {
                last_candidate = Some(i);
            }
            continue;
        }
        i += 1;
    }
    if line_start < n {
        lines.push((line_start, n));
    }
    lines
}

/// Whether the kinsoku rules allow a line break just before atom `i`, ignoring
/// word-space/word-internal preferences (the greedy fallback uses this to keep
/// opening punctuation with what follows and closing punctuation with what
/// precedes it, including a neutral formula between them).
fn kinsoku_allows_break(atoms: &[RawAtom], i: usize) -> bool {
    if i == 0 || i >= atoms.len() {
        return true;
    }
    let prev = atoms[i - 1];
    let current = atoms[i];
    if prev.is_space() || current.is_space() {
        return true;
    }
    match (prev.kind, current.kind) {
        (RawKind::Formula { .. }, RawKind::Formula { .. }) => true,
        (RawKind::Formula { .. }, RawKind::Text { ch, .. }) => {
            LineWrapper::may_break_between('a', ch)
        }
        (RawKind::Text { ch, .. }, RawKind::Formula { .. }) => {
            LineWrapper::may_break_between(ch, 'a')
        }
        (RawKind::Text { ch: prev_ch, .. }, RawKind::Text { ch, .. }) => {
            LineWrapper::may_break_between(prev_ch, ch)
        }
    }
}

fn break_candidates(atoms: &[RawAtom]) -> Vec<bool> {
    let mut candidates = vec![false; atoms.len()];
    let mut seen_visible = false;
    let mut prev_is_space = false;
    let mut prev_is_formula = false;
    let mut prev_char = '\0';
    for i in 0..atoms.len() {
        let atom = atoms[i];
        let allowed = if atom.is_space() {
            false
        } else {
            match atom.kind {
                RawKind::Formula { .. } => {
                    if prev_is_space {
                        seen_visible
                    } else if prev_is_formula {
                        true
                    } else if i > 0 {
                        LineWrapper::may_break_between(prev_char, 'a')
                    } else {
                        false
                    }
                }
                RawKind::Text { ch, .. } => {
                    if prev_is_space {
                        seen_visible
                    } else if prev_is_formula {
                        LineWrapper::may_break_between('a', ch)
                    } else if i > 0 && !prev_is_space {
                        if LineWrapper::is_word_char(ch) {
                            false
                        } else {
                            LineWrapper::may_break_between(prev_char, ch)
                        }
                    } else {
                        false
                    }
                }
            }
        };
        candidates[i] = allowed;
        match atom.kind {
            RawKind::Formula { .. } => {
                seen_visible = true;
                prev_is_space = false;
                prev_is_formula = true;
            }
            RawKind::Text { ch, .. } => {
                if ch.is_whitespace() {
                    prev_is_space = true;
                    prev_is_formula = false;
                    prev_char = ' ';
                } else {
                    seen_visible = true;
                    prev_is_space = false;
                    prev_is_formula = false;
                    prev_char = ch;
                }
            }
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAppContext, TestDispatcher, TextRun, WindowTextSystem, font};
    use rand::SeedableRng;

    fn system() -> (TestAppContext, WindowTextSystem) {
        let dispatcher = TestDispatcher::new(rand::rngs::StdRng::seed_from_u64(0));
        let cx = TestAppContext::build(dispatcher, None);
        let text_system = WindowTextSystem::new(cx.text_system().clone());
        (cx, text_system)
    }

    fn text_item(start: usize, text: &str) -> InlineItem {
        let run = TextRun {
            len: text.len(),
            font: font(".ZedMono"),
            color: Default::default(),
            underline: None,
            strikethrough: None,
            background_color: None,
        };
        InlineItem::Text(InlineTextItem {
            byte_range: start..start + text.len(),
            text: SharedString::from(text.to_string()),
            runs: vec![run],
            font_size: px(16.0),
        })
    }

    fn formula_item(
        start: usize,
        bytes: usize,
        width: f32,
        height: f32,
        baseline: f32,
    ) -> InlineItem {
        InlineItem::Formula(InlineFormulaItem {
            byte_range: start..start + bytes,
            key: [7u8; 32],
            width: px(width),
            height: px(height),
            baseline: px(baseline),
        })
    }

    fn build(ts: &WindowTextSystem, items: Vec<InlineItem>, wrap_width: f32) -> Arc<InlineLayout> {
        InlineLayout::new(
            ts,
            items,
            InlineLayoutParams {
                text_line_height: px(28.0),
                formula_baseline: px(18.2),
                wrap_width: px(wrap_width),
            },
        )
        .expect("layout")
    }

    #[test]
    fn a_short_formula_does_not_grow_the_text_line() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "A"),
            formula_item(1, 3, 20.0, 8.0, 6.0),
            text_item(4, "B"),
        ];
        let layout = build(&ts, items, 500.0);
        assert_eq!(layout.size().height, px(28.0));
        let rects = layout.range_rects(1..4, point(px(0.0), px(0.0)), TextAlign::Left);
        let formula = rects
            .iter()
            .find(|rect| rect.formula)
            .expect("formula rect");
        // The 8 px box sits inside the text's glyph box, which the rectangle keeps.
        assert!((f32::from(formula.bounds.size.height) - 28.0 * 0.68).abs() < 0.01);
        assert!((f32::from(formula.bounds.origin.y) - 28.0 * 0.16).abs() < 0.01);
        drop(cx);
    }

    #[test]
    fn a_tall_formula_expands_the_line_by_the_baseline_union() {
        let (cx, ts) = system();
        let items = vec![text_item(0, "A"), formula_item(1, 3, 20.0, 40.0, 30.0)];
        let layout = build(&ts, items, 500.0);
        // top_f = 18.2 - 30 = -11.8, bottom_f = 28.2 -> height 40, shift 11.8.
        assert_eq!(layout.size().height, px(40.0));
        let rects = layout.range_rects(1..4, point(px(0.0), px(0.0)), TextAlign::Left);
        let formula = rects
            .iter()
            .find(|rect| rect.formula)
            .expect("formula rect");
        assert_eq!(formula.bounds.origin.y, px(0.0));
        assert_eq!(formula.bounds.size.height, px(40.0));
        assert_eq!(layout.lines[0].baseline, px(30.0));
        drop(cx);
    }

    #[test]
    fn formula_hit_position_and_selection_share_the_same_x() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "A"),
            formula_item(1, 3, 40.0, 12.0, 8.0),
            text_item(4, "B"),
        ];
        let layout = build(&ts, items, 500.0);
        let origin = point(px(0.0), px(0.0));
        let start = layout
            .position_for_index(origin, 1, TextAlign::Justify)
            .expect("start");
        let end = layout
            .position_for_index(origin, 4, TextAlign::Justify)
            .expect("end");
        assert_eq!(end.x - start.x, px(40.0));
        let rects = layout.range_rects(1..4, origin, TextAlign::Justify);
        let formula = rects
            .iter()
            .find(|rect| rect.formula)
            .expect("formula rect");
        assert_eq!(formula.bounds.origin.x, start.x);
        assert_eq!(formula.bounds.origin.x + formula.bounds.size.width, end.x);
        assert_eq!(
            layout
                .index_for_position(
                    origin,
                    point(start.x + px(2.0), px(10.0)),
                    TextAlign::Justify
                )
                .index,
            1
        );
        assert_eq!(
            layout
                .index_for_position(
                    origin,
                    point(start.x + px(38.0), px(10.0)),
                    TextAlign::Justify
                )
                .index,
            4
        );
        // A partial formula byte range still covers the whole box.
        let partial = layout.range_rects(2..3, origin, TextAlign::Justify);
        let partial_formula = partial
            .iter()
            .find(|rect| rect.formula)
            .expect("partial formula rect");
        assert_eq!(partial_formula.bounds.size.width, px(40.0));
        drop(cx);
    }

    #[test]
    fn the_right_half_of_a_formula_still_belongs_to_the_formula() {
        let (cx, ts) = system();
        // `$x$` directly followed by the text of a link that starts at byte 3.
        let items = vec![formula_item(0, 3, 40.0, 12.0, 8.0), text_item(3, "link")];
        let layout = build(&ts, items, 500.0);
        let origin = point(px(0.0), px(0.0));
        let hit = layout.index_for_position(origin, point(px(38.0), px(10.0)), TextAlign::Justify);
        assert_eq!((hit.index, hit.atom_start, hit.inside), (3, 0, true));
        let hit = layout.index_for_position(origin, point(px(41.0), px(10.0)), TextAlign::Justify);
        assert_eq!((hit.index, hit.atom_start, hit.inside), (3, 3, true));
        drop(cx);
    }

    #[test]
    fn a_cluster_owns_every_byte_up_to_the_next_cluster() {
        // "a❤️b": the heart glyph starts at byte 1 and also spells the 3-byte selector.
        assert_eq!(cluster_end(&[0, 1, 7], 1, 8), 7);
        // A trailing cluster runs to the end of the text, not to its first character's end.
        assert_eq!(cluster_end(&[0, 1], 1, 7), 7);
    }

    #[test]
    fn a_line_before_a_hard_break_keeps_its_natural_spacing() {
        let (cx, ts) = system();
        let first = "短行";
        let long = "后面的文字足够长所以一定会换行";
        let start = first.len() + 3;
        let items = vec![
            text_item(0, first),
            formula_item(first.len(), 3, 20.0, 10.0, 7.0),
            InlineItem::HardBreak {
                byte_range: start..start + 1,
            },
            text_item(start + 1, long),
        ];
        let layout = build(&ts, items, 100.0);
        assert!(layout.line_count() >= 3, "the second segment must wrap");
        let origin = point(px(0.0), px(0.0));
        for index in [0, 3, first.len(), start] {
            assert_eq!(
                layout.position_for_index(origin, index, TextAlign::Justify),
                layout.position_for_index(origin, index, TextAlign::Left),
                "byte {index} of the short line must not move"
            );
        }
        // The wrapped line after the break is still stretched to the full width.
        assert_eq!(layout.line_end_x(1, TextAlign::Justify), px(100.0));
        drop(cx);
    }

    #[test]
    fn a_selection_band_reaches_across_the_gap_after_a_formula() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "设"),
            formula_item(3, 3, 20.0, 10.0, 7.0),
            text_item(6, "为一段会换行的文字"),
        ];
        let layout = build(&ts, items, 90.0);
        assert!(layout.line_count() >= 2);
        let rects = layout.range_rects(0..9, point(px(0.0), px(0.0)), TextAlign::Justify);
        assert_eq!(rects.len(), 3);
        for pair in rects.windows(2) {
            let right = pair[0].bounds.origin.x + pair[0].bounds.size.width;
            assert!((right - pair[1].bounds.origin.x).abs() < px(0.01));
            assert_eq!(pair[0].bounds.origin.y, pair[1].bounds.origin.y);
            assert_eq!(pair[0].bounds.size.height, pair[1].bounds.size.height);
        }
        drop(cx);
    }

    #[test]
    fn hard_breaks_split_lines_and_keep_an_empty_line() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "a"),
            InlineItem::HardBreak { byte_range: 1..2 },
            InlineItem::HardBreak { byte_range: 2..3 },
            text_item(3, "b"),
        ];
        let layout = build(&ts, items, 500.0);
        assert_eq!(layout.line_count(), 3);
        let origin = point(px(0.0), px(0.0));
        assert_eq!(
            layout
                .position_for_index(origin, 0, TextAlign::Left)
                .expect("a")
                .y,
            px(0.0)
        );
        assert_eq!(
            layout
                .position_for_index(origin, 2, TextAlign::Left)
                .expect("blank line")
                .y,
            px(28.0)
        );
        assert_eq!(
            layout
                .position_for_index(origin, 3, TextAlign::Left)
                .expect("b")
                .y,
            px(56.0)
        );
        drop(cx);
    }

    #[test]
    fn invalid_items_are_rejected() {
        let (_cx, ts) = system();
        let params = InlineLayoutParams {
            text_line_height: px(28.0),
            formula_baseline: px(18.2),
            wrap_width: px(500.0),
        };
        assert!(matches!(
            InlineLayout::new(&ts, vec![text_item(1, "A")], params),
            Err(InlineLayoutError::BytesNotContiguous { .. })
        ));
        assert!(matches!(
            InlineLayout::new(
                &ts,
                vec![InlineItem::Text(InlineTextItem {
                    byte_range: 0..1,
                    text: SharedString::from("AB"),
                    runs: vec![],
                    font_size: px(16.0),
                })],
                params
            ),
            Err(InlineLayoutError::TextLengthMismatch { .. })
        ));
        assert!(matches!(
            InlineLayout::new(&ts, vec![text_item(0, "a\nb")], params),
            Err(InlineLayoutError::TextContainsNewline)
        ));
        assert!(matches!(
            InlineLayout::new(&ts, vec![formula_item(0, 0, 10.0, 10.0, 5.0)], params),
            Err(InlineLayoutError::EmptyFormulaRange)
        ));
        assert!(matches!(
            InlineLayout::new(
                &ts,
                vec![InlineItem::HardBreak { byte_range: 0..2 }],
                params
            ),
            Err(InlineLayoutError::HardBreakLength)
        ));
    }

    #[test]
    fn kinsoku_keeps_parentheses_and_formula_together() {
        let atoms = vec![
            RawAtom {
                kind: RawKind::Text {
                    item: 0,
                    run_ix: 0,
                    glyph_ix: 0,
                    ch: '（',
                },
                x: px(0.0),
                end: px(10.0),
                byte_start: 0,
                byte_end: 3,
            },
            RawAtom {
                kind: RawKind::Formula {
                    item: 1,
                    key: [0; 32],
                    width: px(30.0),
                    height: px(10.0),
                    baseline: px(6.0),
                },
                x: px(10.0),
                end: px(40.0),
                byte_start: 3,
                byte_end: 6,
            },
            RawAtom {
                kind: RawKind::Text {
                    item: 2,
                    run_ix: 0,
                    glyph_ix: 0,
                    ch: '）',
                },
                x: px(40.0),
                end: px(50.0),
                byte_start: 6,
                byte_end: 9,
            },
        ];
        assert_eq!(break_segment(&atoms, px(30.0)), vec![(0, 3)]);
        assert_eq!(break_segment(&atoms, px(100.0)), vec![(0, 3)]);
    }

    #[test]
    fn an_overwide_formula_is_never_split_or_compressed() {
        let make = |ch: char, item: usize, x: f32, end: f32| RawAtom {
            kind: RawKind::Text {
                item,
                run_ix: 0,
                glyph_ix: 0,
                ch,
            },
            x: px(x),
            end: px(end),
            byte_start: 0,
            byte_end: 1,
        };
        let atoms = vec![
            make('A', 0, 0.0, 10.0),
            RawAtom {
                kind: RawKind::Formula {
                    item: 1,
                    key: [0; 32],
                    width: px(40.0),
                    height: px(10.0),
                    baseline: px(6.0),
                },
                x: px(10.0),
                end: px(50.0),
                byte_start: 1,
                byte_end: 4,
            },
            make('B', 2, 50.0, 60.0),
        ];
        assert_eq!(
            break_segment(&atoms, px(20.0)),
            vec![(0, 1), (1, 2), (2, 3)]
        );
    }

    #[test]
    fn left_queries_do_not_compute_the_justify_plan() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "设"),
            formula_item(3, 3, 40.0, 10.0, 7.0),
            text_item(6, "为"),
        ];
        let layout = build(&ts, items, 500.0);
        let origin = point(px(0.0), px(0.0));
        let _ = layout.position_for_index(origin, 3, TextAlign::Left);
        let _ = layout.range_rects(0..9, origin, TextAlign::Left);
        let _ = layout.index_for_position(origin, point(px(10.0), px(10.0)), TextAlign::Left);
        assert!(layout.plan.get().is_none(), "Left must stay plan-free");
        let _ = layout.position_for_index(origin, 3, TextAlign::Justify);
        assert!(
            layout.plan.get().is_some(),
            "Justify computes the shared plan"
        );
        drop(cx);
    }

    #[test]
    fn width_changes_do_not_reshape_text_items() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "设"),
            formula_item(3, 3, 40.0, 10.0, 7.0),
            text_item(6, "为"),
        ];
        let before = ts.shape_misses();
        let wide = build(&ts, items.clone(), 500.0);
        let first_shapes = ts.shape_misses() - before;
        assert!(first_shapes >= 2, "both text items should shape once");
        let _narrow = build(&ts, items.clone(), 55.0);
        let _medium = build(&ts, items.clone(), 80.0);
        assert_eq!(
            ts.shape_misses() - before,
            first_shapes,
            "width changes must only re-wrap/re-justify, never re-shape"
        );
        let narrow_again = build(&ts, items, 55.0);
        let wide_again = build(&ts, items_placeholder(), 500.0);
        assert!(Arc::ptr_eq(
            &wide.shaped[0].as_ref().expect("wide text").layout,
            &wide_again.shaped[0]
                .as_ref()
                .expect("wide text again")
                .layout
        ));
        assert!(Arc::ptr_eq(
            &narrow_again.shaped[0].as_ref().expect("narrow text").layout,
            &wide.shaped[0].as_ref().expect("wide text").layout
        ));
        drop(cx);
    }

    fn items_placeholder() -> Vec<InlineItem> {
        vec![
            text_item(0, "设"),
            formula_item(3, 3, 40.0, 10.0, 7.0),
            text_item(6, "为"),
        ]
    }

    #[test]
    fn justified_formula_x_uses_the_shared_plan() {
        let (cx, ts) = system();
        let items = vec![
            text_item(0, "设"),
            formula_item(3, 3, 40.0, 10.0, 7.0),
            text_item(6, "为"),
        ];
        let unlimited = build(&ts, items.clone(), 500.0);
        let prefix = unlimited
            .position_for_index(point(px(0.0), px(0.0)), 6, TextAlign::Left)
            .expect("prefix")
            .x;
        let wrap = prefix + px(5.0);
        let left = build(&ts, items.clone(), f32::from(wrap));
        let justified = build(&ts, items, f32::from(wrap));
        let origin = point(px(0.0), px(0.0));
        let left_x = left
            .position_for_index(origin, 3, TextAlign::Left)
            .expect("left")
            .x;
        let justified_x = justified
            .position_for_index(origin, 3, TextAlign::Justify)
            .expect("justified")
            .x;
        assert!(justified_x > left_x, "the CJK|formula gap must stretch");
        // The selection rect begins at the exact position reported for the
        // formula start, and the plan's glyph x is that same value.
        let rect = justified
            .range_rects(3..4, origin, TextAlign::Justify)
            .into_iter()
            .find(|rect| rect.formula)
            .expect("formula rect");
        assert_eq!(rect.bounds.origin.x, justified_x);
        assert_eq!(
            justified.lines[0].atoms[1].x + justified.plan().extra_before[1],
            justified_x - origin.x
        );
        drop(cx);
        drop(ts);
    }
}
