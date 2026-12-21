use crate::{
    FontId, GlyphId, Pixels, PlatformTextSystem, Point, SharedString, Size, TextAlign, point, px,
};
use collections::FxHashMap;
use parking_lot::{Mutex, RwLock, RwLockUpgradableReadGuard};
use smallvec::SmallVec;
use std::{
    borrow::Borrow,
    hash::{Hash, Hasher},
    ops::Range,
    sync::{Arc, OnceLock},
};

use super::LineWrapper;
use super::justify::{JustifyAtom, JustifyPlan, plan_justification};

/// A laid out and styled line of text
#[derive(Default, Debug)]
pub struct LineLayout {
    /// The font size for this line
    pub font_size: Pixels,
    /// The width of the line
    pub width: Pixels,
    /// The ascent of the line
    pub ascent: Pixels,
    /// The descent of the line
    pub descent: Pixels,
    /// The shaped runs that make up this line
    pub runs: Vec<ShapedRun>,
    /// The length of the line in utf-8 bytes
    pub len: usize,
}

/// A run of text that has been shaped .
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The font id for this run
    pub font_id: FontId,
    /// The glyphs that make up this run
    pub glyphs: Vec<ShapedGlyph>,
}

/// A single glyph, ready to paint.
#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    /// The ID for this glyph, as determined by the text system.
    pub id: GlyphId,

    /// The position of this glyph in its containing line.
    pub position: Point<Pixels>,

    /// The index of this glyph in the original text.
    pub index: usize,

    /// Whether this glyph is an emoji
    pub is_emoji: bool,
}

impl LineLayout {
    /// The index for the character at the given x coordinate
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        if x >= self.width {
            None
        } else {
            for run in self.runs.iter().rev() {
                for glyph in run.glyphs.iter().rev() {
                    if glyph.position.x <= x {
                        return Some(glyph.index);
                    }
                }
            }
            Some(0)
        }
    }

    /// closest_index_for_x returns the character boundary closest to the given x coordinate
    /// (e.g. to handle aligning up/down arrow keys)
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        let mut prev_index = 0;
        let mut prev_x = px(0.);

        for run in self.runs.iter() {
            for glyph in run.glyphs.iter() {
                if glyph.position.x >= x {
                    if glyph.position.x - x < x - prev_x {
                        return glyph.index;
                    } else {
                        return prev_index;
                    }
                }
                prev_index = glyph.index;
                prev_x = glyph.position.x;
            }
        }

        if self.len == 1 {
            if x > self.width / 2. {
                return 1;
            } else {
                return 0;
            }
        }

        self.len
    }

    /// The x position of the character at the given index
    pub fn x_for_index(&self, index: usize) -> Pixels {
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return glyph.position.x;
                }
            }
        }
        self.width
    }

    /// The corresponding Font at the given index
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return Some(run.font_id);
                }
            }
        }
        None
    }

    fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        let mut first_non_whitespace_ix = None;
        let mut last_candidate_ix = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary = WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        };
        let mut last_boundary_x = px(0.);
        let mut prev_ch = '\0';
        let mut glyphs = self
            .runs
            .iter()
            .enumerate()
            .flat_map(move |(run_ix, run)| {
                run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                    let character = text[glyph.index..].chars().next().unwrap();
                    (
                        WrapBoundary { run_ix, glyph_ix },
                        character,
                        glyph.position.x,
                    )
                })
            })
            .peekable();

        while let Some((boundary, ch, x)) = glyphs.next() {
            if ch == '\n' {
                continue;
            }

            // Here is very similar to `LineWrapper::wrap_line` to determine text wrapping,
            // but there are some differences, so we have to duplicate the code here.
            if LineWrapper::is_word_char(ch) {
                if prev_ch == ' ' && ch != ' ' && first_non_whitespace_ix.is_some() {
                    last_candidate_ix = Some(boundary);
                    last_candidate_x = x;
                }
            } else {
                // Kinsoku: see `LineWrapper::may_break_between`.
                if ch != ' '
                    && first_non_whitespace_ix.is_some()
                    && LineWrapper::may_break_between(prev_ch, ch)
                {
                    last_candidate_ix = Some(boundary);
                    last_candidate_x = x;
                }
            }

            if ch != ' ' && first_non_whitespace_ix.is_none() {
                first_non_whitespace_ix = Some(boundary);
            }

            let next_x = glyphs.peek().map_or(self.width, |(_, _, x)| *x);
            let width = next_x - last_boundary_x;

            // Kinsoku hanging: with no earlier break point, a character that may not start
            // a line (，。」…) stays at the end of this one; the next glyph breaks.
            if width > wrap_width
                && boundary > last_boundary
                && last_candidate_ix.is_none()
                && !LineWrapper::may_break_between(prev_ch, ch)
            {
                prev_ch = ch;
                continue;
            }
            if width > wrap_width && boundary > last_boundary {
                // When used line_clamp, we should limit the number of lines.
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines - 1
                {
                    break;
                }

                if let Some(last_candidate_ix) = last_candidate_ix.take() {
                    last_boundary = last_candidate_ix;
                    last_boundary_x = last_candidate_x;
                } else {
                    last_boundary = boundary;
                    last_boundary_x = x;
                }
                boundaries.push(last_boundary);
            }
            prev_ch = ch;
        }

        boundaries
    }
}

/// A line of text that has been wrapped to fit a given width
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    pub unwrapped_layout: Arc<LineLayout>,

    /// The boundaries at which the line was wrapped
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,

    /// The width of the line, if it was wrapped
    pub wrap_width: Option<Pixels>,

    /// The shaped text, kept so justification can be computed lazily on first use
    /// without re-shaping.
    text: SharedString,

    /// Shaped glyph positions and per-visual-line ordinal ranges, built once here so
    /// painting/highlighting never reallocate them.
    glyph_positions: Vec<(usize, Pixels)>,
    line_ranges: SmallVec<[(usize, usize); 1]>,

    /// Justification geometry for every visual line. Computed on first Justify paint or
    /// hit test; a Left layout sharing the cache pays nothing until it is justified.
    justify: OnceLock<JustifyPlan>,
}

/// A boundary at which a line was wrapped
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// The index in the run just before the line was wrapped
    pub run_ix: usize,
    /// The index of the glyph just before the line was wrapped
    pub glyph_ix: usize,
}

fn build_glyph_positions(layout: &LineLayout) -> Vec<(usize, Pixels)> {
    let mut positions = Vec::new();
    for run in &layout.runs {
        for glyph in &run.glyphs {
            positions.push((glyph.index, glyph.position.x));
        }
    }
    positions
}

fn build_line_ranges(
    layout: &LineLayout,
    wrap_boundaries: &[WrapBoundary],
) -> SmallVec<[(usize, usize); 1]> {
    let mut starts: SmallVec<[usize; 1]> = SmallVec::with_capacity(wrap_boundaries.len() + 1);
    starts.push(0usize);
    let total_glyphs: usize = layout.runs.iter().map(|run| run.glyphs.len()).sum();
    let mut ends: SmallVec<[usize; 1]> = SmallVec::with_capacity(wrap_boundaries.len() + 1);
    for boundary in wrap_boundaries {
        let ordinal = boundary_ordinal(layout, boundary);
        ends.push(ordinal);
        starts.push(ordinal);
    }
    ends.push(total_glyphs);
    starts.into_iter().zip(ends).collect()
}

fn boundary_ordinal(layout: &LineLayout, boundary: &WrapBoundary) -> usize {
    let mut ordinal = 0;
    for (run_ix, run) in layout.runs.iter().enumerate() {
        if run_ix == boundary.run_ix {
            return ordinal + boundary.glyph_ix;
        }
        ordinal += run.glyphs.len();
    }
    ordinal
}

fn glyph_char(text: &str, index: usize) -> char {
    text.get(index..)
        .and_then(|rest| rest.chars().next())
        .unwrap_or('\u{FFFD}')
}

/// Compute the shared justification geometry for one shaped hard line. This is
/// independent of the active `TextAlign`; callers only choose whether to apply
/// it. `wrap_width == None` leaves every line at its natural right edge.
fn compute_justification(
    text: &str,
    layout: &LineLayout,
    wrap_boundaries: &[WrapBoundary],
    wrap_width: Option<Pixels>,
) -> JustifyPlan {
    let mut flat = Vec::new();
    for run in &layout.runs {
        for glyph in &run.glyphs {
            flat.push((glyph_char(text, glyph.index), glyph.index, glyph.position.x));
        }
    }

    let boundary_ordinals: Vec<usize> = wrap_boundaries
        .iter()
        .map(|boundary| boundary_ordinal(layout, boundary))
        .collect();
    let mut starts = Vec::with_capacity(boundary_ordinals.len() + 1);
    starts.push(0);
    starts.extend(boundary_ordinals.iter().copied());
    let mut ends = boundary_ordinals;
    ends.push(flat.len());

    let mut line_glyphs = Vec::with_capacity(starts.len());
    let mut natural_ends = Vec::with_capacity(starts.len());
    for (start, end) in starts.into_iter().zip(ends.into_iter()) {
        let start_x = flat.get(start).map_or(layout.width, |glyph| glyph.2);
        let end_x = flat.get(end).map_or(layout.width, |glyph| glyph.2);
        line_glyphs.push(
            flat[start..end]
                .iter()
                .map(|(ch, _, x)| JustifyAtom::glyph(*ch, *x - start_x))
                .collect::<Vec<_>>(),
        );
        natural_ends.push(end_x - start_x);
    }

    let lines: Vec<(&[JustifyAtom], Pixels)> = line_glyphs
        .iter()
        .zip(natural_ends.iter())
        .map(|(glyphs, end)| (glyphs.as_slice(), *end))
        .collect();
    plan_justification(&lines, wrap_width.unwrap_or(Pixels::ZERO))
}

impl WrappedLineLayout {
    /// The length of the underlying text, in utf8 bytes.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }

    /// The width of this line, in pixels, whether or not it was wrapped.
    pub fn width(&self) -> Pixels {
        self.wrap_width
            .unwrap_or(Pixels::MAX)
            .min(self.unwrapped_layout.width)
    }

    /// The size of the whole wrapped text, for the given line_height.
    /// can span multiple lines if there are multiple wrap boundaries.
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size {
            width: self.width(),
            height: line_height * (self.wrap_boundaries.len() + 1),
        }
    }

    /// The ascent of a line in this layout
    pub fn ascent(&self) -> Pixels {
        self.unwrapped_layout.ascent
    }

    /// The descent of a line in this layout
    pub fn descent(&self) -> Pixels {
        self.unwrapped_layout.descent
    }

    /// The wrap boundaries in this layout
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }

    /// The font size of this layout
    pub fn font_size(&self) -> Pixels {
        self.unwrapped_layout.font_size
    }

    /// The runs in this layout, sans wrapping
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }

    fn glyph_positions(&self) -> &[(usize, Pixels)] {
        &self.glyph_positions
    }

    fn line_ordinal_ranges(&self) -> &[(usize, usize)] {
        &self.line_ranges
    }

    /// Justification geometry for this wrapped line, computed once on first use.
    pub(crate) fn justification(&self) -> &JustifyPlan {
        self.justify.get_or_init(|| {
            compute_justification(
                self.text.as_ref(),
                &self.unwrapped_layout,
                &self.wrap_boundaries,
                self.wrap_width,
            )
        })
    }

    /// Index for a mouse position when the layout is drawn with `align`.
    /// `Justify` uses the same per-line offsets as painting; the other
    /// alignments keep the historical mapping.
    pub fn index_for_position_with_align(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
        align: TextAlign,
    ) -> Result<usize, usize> {
        if align != TextAlign::Justify {
            return self._index_for_position(position, line_height, false);
        }

        let wrapped_line_ix = (position.y / line_height) as usize;
        let ranges = self.line_ordinal_ranges();
        let Some(&(start_ordinal, end_ordinal)) = ranges.get(wrapped_line_ix) else {
            return Err(0);
        };
        let positions = self.glyph_positions();
        let start_index = positions
            .get(start_ordinal)
            .map_or(self.len(), |(index, _)| *index);
        let end_index = positions
            .get(end_ordinal)
            .map_or(self.len(), |(index, _)| *index);
        let line_start_x = positions
            .get(start_ordinal)
            .map_or(Pixels::ZERO, |(_, x)| *x);
        let end_x = self
            .justification()
            .line_ends
            .get(wrapped_line_ix)
            .copied()
            .unwrap_or_else(|| self.width());

        if position.x < Pixels::ZERO {
            return Err(start_index);
        }
        if position.x >= end_x {
            return Err(end_index);
        }

        let mut result = start_index;
        for ordinal in start_ordinal..end_ordinal {
            let x = self
                .justification()
                .glyph_x(line_start_x, positions[ordinal].1, ordinal);
            if x <= position.x {
                result = positions[ordinal].0;
            } else {
                break;
            }
        }
        Ok(result)
    }

    /// Position for a byte index when the layout is drawn with `align`.
    pub fn position_for_index_with_align(
        &self,
        index: usize,
        line_height: Pixels,
        align: TextAlign,
    ) -> Option<Point<Pixels>> {
        if align != TextAlign::Justify {
            return self.position_for_index(index, line_height);
        }

        let ranges = self.line_ordinal_ranges();
        let positions = self.glyph_positions();
        let mut line_start_ix = 0;
        for (line_ix, &(start_ordinal, end_ordinal)) in ranges.iter().enumerate() {
            let line_end_ix = positions
                .get(end_ordinal)
                .map_or(self.len(), |(index, _)| *index);
            let line_y = line_ix as f32 * line_height;
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_start_ix = line_end_ix;
                continue;
            }

            let line_end_x = self
                .justification()
                .line_ends
                .get(line_ix)
                .copied()
                .unwrap_or_else(|| self.width());
            if index == line_end_ix {
                return Some(point(line_end_x, line_y));
            }

            let line_start_x = positions
                .get(start_ordinal)
                .map_or(Pixels::ZERO, |(_, x)| *x);
            let mut x = line_end_x;
            for ordinal in start_ordinal..end_ordinal {
                let (glyph_index, glyph_x) = positions[ordinal];
                if glyph_index >= index {
                    x = self.justification().glyph_x(line_start_x, glyph_x, ordinal);
                    break;
                }
            }
            return Some(point(x, line_y));
        }
        None
    }

    /// The index corresponding to a given position in this layout for the given line height.
    ///
    /// See also [`Self::closest_index_for_position`].
    pub fn index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, false)
    }

    /// The closest index to a given position in this layout for the given line height.
    ///
    /// Closest means the character boundary closest to the given position.
    ///
    /// See also [`LineLayout::closest_index_for_x`].
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, true)
    }

    fn _index_for_position(
        &self,
        mut position: Point<Pixels>,
        line_height: Pixels,
        closest: bool,
    ) -> Result<usize, usize> {
        let wrapped_line_ix = (position.y / line_height) as usize;

        let wrapped_line_start_index;
        let wrapped_line_start_x;
        if wrapped_line_ix > 0 {
            let Some(line_start_boundary) = self.wrap_boundaries.get(wrapped_line_ix - 1) else {
                return Err(0);
            };
            let run = &self.unwrapped_layout.runs[line_start_boundary.run_ix];
            let glyph = &run.glyphs[line_start_boundary.glyph_ix];
            wrapped_line_start_index = glyph.index;
            wrapped_line_start_x = glyph.position.x;
        } else {
            wrapped_line_start_index = 0;
            wrapped_line_start_x = Pixels::ZERO;
        };

        let wrapped_line_end_index;
        let wrapped_line_end_x;
        if wrapped_line_ix < self.wrap_boundaries.len() {
            let next_wrap_boundary_ix = wrapped_line_ix;
            let next_wrap_boundary = self.wrap_boundaries[next_wrap_boundary_ix];
            let run = &self.unwrapped_layout.runs[next_wrap_boundary.run_ix];
            let glyph = &run.glyphs[next_wrap_boundary.glyph_ix];
            wrapped_line_end_index = glyph.index;
            wrapped_line_end_x = glyph.position.x;
        } else {
            wrapped_line_end_index = self.unwrapped_layout.len;
            wrapped_line_end_x = self.unwrapped_layout.width;
        };

        let mut position_in_unwrapped_line = position;
        position_in_unwrapped_line.x += wrapped_line_start_x;
        if position_in_unwrapped_line.x < wrapped_line_start_x {
            Err(wrapped_line_start_index)
        } else if position_in_unwrapped_line.x >= wrapped_line_end_x {
            Err(wrapped_line_end_index)
        } else {
            if closest {
                Ok(self
                    .unwrapped_layout
                    .closest_index_for_x(position_in_unwrapped_line.x))
            } else {
                Ok(self
                    .unwrapped_layout
                    .index_for_x(position_in_unwrapped_line.x)
                    .unwrap())
            }
        }
    }

    /// Returns the pixel position for the given byte index.
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        let mut line_start_ix = 0;
        let mut line_end_indices = self
            .wrap_boundaries
            .iter()
            .map(|wrap_boundary| {
                let run = &self.unwrapped_layout.runs[wrap_boundary.run_ix];
                let glyph = &run.glyphs[wrap_boundary.glyph_ix];
                glyph.index
            })
            .chain([self.len()])
            .enumerate();
        for (ix, line_end_ix) in line_end_indices {
            let line_y = ix as f32 * line_height;
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_start_ix = line_end_ix;
                continue;
            } else {
                let line_start_x = self.unwrapped_layout.x_for_index(line_start_ix);
                let x = self.unwrapped_layout.x_for_index(index) - line_start_x;
                return Some(point(x, line_y));
            }
        }

        None
    }
}

pub(crate) struct LineLayoutCache {
    previous_frame: Mutex<FrameCache>,
    current_frame: RwLock<FrameCache>,
    platform_text_system: Arc<dyn PlatformTextSystem>,
    /// Test-only count of actual platform shaping misses. Width changes are
    /// expected to re-wrap and re-justify without changing this number.
    #[cfg(test)]
    shape_misses: std::sync::atomic::AtomicUsize,
}

#[derive(Default)]
struct FrameCache {
    lines: FxHashMap<Arc<CacheKey>, Arc<LineLayout>>,
    wrapped_lines: FxHashMap<Arc<CacheKey>, Arc<WrappedLineLayout>>,
    used_lines: Vec<Arc<CacheKey>>,
    used_wrapped_lines: Vec<Arc<CacheKey>>,
}

#[derive(Clone, Default)]
pub(crate) struct LineLayoutIndex {
    lines_index: usize,
    wrapped_lines_index: usize,
}

impl LineLayoutCache {
    pub fn new(platform_text_system: Arc<dyn PlatformTextSystem>) -> Self {
        Self {
            previous_frame: Mutex::default(),
            current_frame: RwLock::default(),
            platform_text_system,
            #[cfg(test)]
            shape_misses: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn shape_misses(&self) -> usize {
        self.shape_misses.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn layout_index(&self) -> LineLayoutIndex {
        let frame = self.current_frame.read();
        LineLayoutIndex {
            lines_index: frame.used_lines.len(),
            wrapped_lines_index: frame.used_wrapped_lines.len(),
        }
    }

    pub fn reuse_layouts(&self, range: Range<LineLayoutIndex>) {
        let mut previous_frame = &mut *self.previous_frame.lock();
        let mut current_frame = &mut *self.current_frame.write();

        for key in &previous_frame.used_lines[range.start.lines_index..range.end.lines_index] {
            if let Some((key, line)) = previous_frame.lines.remove_entry(key) {
                current_frame.lines.insert(key, line);
            }
            current_frame.used_lines.push(key.clone());
        }

        for key in &previous_frame.used_wrapped_lines
            [range.start.wrapped_lines_index..range.end.wrapped_lines_index]
        {
            if let Some((key, line)) = previous_frame.wrapped_lines.remove_entry(key) {
                current_frame.wrapped_lines.insert(key, line);
            }
            current_frame.used_wrapped_lines.push(key.clone());
        }
    }

    pub fn truncate_layouts(&self, index: LineLayoutIndex) {
        let mut current_frame = &mut *self.current_frame.write();
        current_frame.used_lines.truncate(index.lines_index);
        current_frame
            .used_wrapped_lines
            .truncate(index.wrapped_lines_index);
    }

    pub fn finish_frame(&self) {
        let mut prev_frame = self.previous_frame.lock();
        let mut curr_frame = self.current_frame.write();
        std::mem::swap(&mut *prev_frame, &mut *curr_frame);
        curr_frame.lines.clear();
        curr_frame.wrapped_lines.clear();
        curr_frame.used_lines.clear();
        curr_frame.used_wrapped_lines.clear();
    }

    pub fn layout_wrapped_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width,
            force_width: None,
        } as &dyn AsCacheKeyRef;

        let current_frame = self.current_frame.upgradable_read();
        if let Some(layout) = current_frame.wrapped_lines.get(key) {
            return layout.clone();
        }

        let previous_frame_entry = self.previous_frame.lock().wrapped_lines.remove_entry(key);
        if let Some((key, layout)) = previous_frame_entry {
            let mut current_frame = RwLockUpgradableReadGuard::upgrade(current_frame);
            current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            current_frame.used_wrapped_lines.push(key);
            layout
        } else {
            drop(current_frame);
            let text = SharedString::from(text);
            let unwrapped_layout = self.layout_line::<&SharedString>(&text, font_size, runs, None);
            let wrap_boundaries = if let Some(wrap_width) = wrap_width {
                unwrapped_layout.compute_wrap_boundaries(text.as_ref(), wrap_width, max_lines)
            } else {
                SmallVec::new()
            };
            let glyph_positions = build_glyph_positions(&unwrapped_layout);
            let line_ranges = build_line_ranges(&unwrapped_layout, &wrap_boundaries);
            let layout = Arc::new(WrappedLineLayout {
                unwrapped_layout,
                wrap_boundaries,
                wrap_width,
                text: text.clone(),
                glyph_positions,
                line_ranges,
                justify: OnceLock::new(),
            });
            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width,
                force_width: None,
            });

            let mut current_frame = self.current_frame.write();
            current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            current_frame.used_wrapped_lines.push(key);

            layout
        }
    }

    pub fn layout_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width: None,
            force_width,
        } as &dyn AsCacheKeyRef;

        let current_frame = self.current_frame.upgradable_read();
        if let Some(layout) = current_frame.lines.get(key) {
            return layout.clone();
        }

        let mut current_frame = RwLockUpgradableReadGuard::upgrade(current_frame);
        if let Some((key, layout)) = self.previous_frame.lock().lines.remove_entry(key) {
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        } else {
            let text = SharedString::from(text);
            let mut layout = self
                .platform_text_system
                .layout_line(&text, font_size, runs);
            #[cfg(test)]
            self.shape_misses
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

            if let Some(force_width) = force_width {
                let mut glyph_pos = 0;
                for run in layout.runs.iter_mut() {
                    for glyph in run.glyphs.iter_mut() {
                        if (glyph.position.x - glyph_pos * force_width).abs() > px(1.) {
                            glyph.position.x = glyph_pos * force_width;
                        }
                        glyph_pos += 1;
                    }
                }
            }

            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width: None,
                force_width,
            });
            let layout = Arc::new(layout);
            current_frame.lines.insert(key.clone(), layout.clone());
            current_frame.used_lines.push(key);
            layout
        }
    }
}

/// A run of text with a single font.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct FontRun {
    pub(crate) len: usize,
    pub(crate) font_id: FontId,
}

trait AsCacheKeyRef {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_>;
}

#[derive(Clone, Debug, Eq)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    force_width: Option<Pixels>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    force_width: Option<Pixels>,
}

impl PartialEq for dyn AsCacheKeyRef + '_ {
    fn eq(&self, other: &dyn AsCacheKeyRef) -> bool {
        self.as_cache_key_ref() == other.as_cache_key_ref()
    }
}

impl Eq for dyn AsCacheKeyRef + '_ {}

impl Hash for dyn AsCacheKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state)
    }
}

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            text: &self.text,
            font_size: self.font_size,
            runs: self.runs.as_slice(),
            wrap_width: self.wrap_width,
            force_width: self.force_width,
        }
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_cache_key_ref().eq(&other.as_cache_key_ref())
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state);
    }
}

impl<'a> Borrow<dyn AsCacheKeyRef + 'a> for Arc<CacheKey> {
    fn borrow(&self) -> &(dyn AsCacheKeyRef + 'a) {
        self.as_ref() as &dyn AsCacheKeyRef
    }
}

impl AsCacheKeyRef for CacheKeyRef<'_> {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestAppContext, TestDispatcher, TextRun, WindowTextSystem, font};
    use rand::SeedableRng;

    #[test]
    fn left_then_justify_uses_the_same_cached_wrapped_line() {
        let dispatcher = TestDispatcher::new(rand::rngs::StdRng::seed_from_u64(0));
        let cx = TestAppContext::build(dispatcher, None);
        let text_system = WindowTextSystem::new(cx.text_system().clone());
        let text = SharedString::from("一二三四五六七八九十".repeat(8));
        let run = TextRun {
            len: text.len(),
            font: font(".ZedMono"),
            color: Default::default(),
            underline: Default::default(),
            strikethrough: None,
            background_color: None,
        };
        let lines = text_system
            .shape_text(text.clone(), px(16.0), &[run], Some(px(80.0)), None)
            .expect("shape the Chinese paragraph");
        let line = &lines[0];

        // The wrapped line is shaped once; the same cached geometry must
        // provide the natural (Left) positions and the justified offsets.
        assert!(
            line.justification()
                .extra_before
                .iter()
                .any(|x| *x > px(0.0)),
            "the CJK line should have justification gaps"
        );
        let natural = line
            .position_for_index(1, px(20.0))
            .expect("natural position of the second glyph");
        let justified = line
            .position_for_index_with_align(1, px(20.0), TextAlign::Justify)
            .expect("justified position of the second glyph");
        assert!(
            justified.x > natural.x,
            "the second CJK glyph should move right under Justify: natural={:?}, justified={:?}",
            natural,
            justified
        );
        assert_eq!(line.position_for_index(0, px(20.0)).unwrap().x, px(0.0));

        // The painter computes each glyph's x from JustifyPlan::glyph_x. For every
        // glyph on the first visual line, that painted x must equal the x that
        // `position_for_index` reports for the same glyph (the geometry used by
        // selection/highlight). This catches double-applied cumulative offsets.
        let mut flat = Vec::new();
        for run in &line.unwrapped_layout.runs {
            for glyph in &run.glyphs {
                flat.push((glyph.index, glyph.position.x));
            }
        }
        let first_line_end = line
            .wrap_boundaries
            .first()
            .map(|boundary| boundary_ordinal(&line.unwrapped_layout, boundary))
            .unwrap_or(flat.len());
        let line_start = flat[0].1;
        let line_origin = px(17.0);
        for ordinal in 0..first_line_end {
            let (glyph_index, glyph_x) = flat[ordinal];
            // This is the exact function the painter calls with the real line
            // origin; position_for_index returns the same x relative to the line,
            // so adding the line origin must give the painted x.
            let painted_x =
                line_origin + line.justification().glyph_x(line_start, glyph_x, ordinal);
            let selected_x = line_origin
                + line
                    .position_for_index_with_align(glyph_index, px(20.0), TextAlign::Justify)
                    .expect("position of a first-line glyph")
                    .x;
            assert_eq!(
                painted_x, selected_x,
                "painted x and position_for_index disagree for glyph ordinal {ordinal} (byte {glyph_index})"
            );
        }
        // The first visual line is stretched exactly to the wrap width; the
        // painter and marks both take their right edge from this value.
        assert_eq!(
            line.justification()
                .line_end(line_origin, 0, line.justification().max_line_end),
            line_origin + px(80.0),
            "the justified visual line must end at wrap_width"
        );
    }
}
