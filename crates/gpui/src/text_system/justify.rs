//! Justification geometry for wrapped text.
//!
//! The plan is computed for every wrapped line, independently of the text
//! alignment in use, and stored with the shared `WrappedLineLayout` so that
//! `Left` and `Justify` views of the same shaped line share the cache. The
//! alignment only selects whether the extra advances are applied.
//!
//! Lines are split by the shaping layer: a soft-wrapped line that is not the
//! last line of its shaped hard line is stretched, while the last line of every
//! shaped line (including a line before a hard newline) stays left aligned.

use crate::Pixels;

/// One atom of a line, relative to the line's left edge: a shaped glyph or an
/// inline formula box. Formula boxes are never stretched; a justify gap may be
/// placed before or after them, and their left edge is read from `glyph_x` like
/// any glyph.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JustifyAtom {
    pub(crate) kind: JustifyAtomKind,
    pub(crate) x: Pixels,
    /// Only formula atoms carry a width of their own; a text glyph's advance is
    /// the next atom's x (or the line's natural end).
    pub(crate) width: Option<Pixels>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JustifyAtomKind {
    Glyph(char),
    Formula,
}

impl JustifyAtom {
    pub(crate) fn glyph(ch: char, x: Pixels) -> Self {
        Self {
            kind: JustifyAtomKind::Glyph(ch),
            x,
            width: None,
        }
    }

    pub(crate) fn formula(x: Pixels, width: Pixels) -> Self {
        Self {
            kind: JustifyAtomKind::Formula,
            x,
            width: Some(width),
        }
    }

    fn is_space(self) -> bool {
        matches!(self.kind, JustifyAtomKind::Glyph(ch) if ch.is_whitespace())
    }

    fn atom_kind(self) -> AtomKind {
        match self.kind {
            JustifyAtomKind::Glyph(ch) => AtomKind::Glyph(glyph_kind(ch)),
            JustifyAtomKind::Formula => AtomKind::Formula,
        }
    }
}

/// Justification geometry for all visual lines of one `WrappedLine`.
#[derive(Clone, Debug, Default)]
pub(crate) struct JustifyPlan {
    /// Cumulative extra advance before each glyph of the unwrapped layout, in
    /// glyph order, relative to the start of that visual line.
    pub(crate) extra_before: Vec<Pixels>,
    /// Right edge of every visual line, relative to its left edge.
    pub(crate) line_ends: Vec<Pixels>,
    /// Largest line right edge; used for paint bounds.
    pub(crate) max_line_end: Pixels,
}

impl JustifyPlan {
    /// The single source of glyph x for justification, relative to the visual
    /// line's left edge: natural shaped x - the x of the first glyph in the
    /// line + the cumulative extra before this glyph. Paint adds the line
    /// origin; hit testing and `position_for_index` work relative to the line
    /// (their caller adds the same origin), so both compute the identical
    /// floating-point value in the identical order.
    pub(crate) fn glyph_x(
        &self,
        line_start_original_x: Pixels,
        glyph_original_x: Pixels,
        ordinal: usize,
    ) -> Pixels {
        glyph_original_x - line_start_original_x
            + self
                .extra_before
                .get(ordinal)
                .copied()
                .unwrap_or(Pixels::ZERO)
    }

    /// Append the plan of the lines that follow. `InlineLayout` plans every hard segment
    /// on its own and joins them here.
    pub(crate) fn append(&mut self, next: JustifyPlan) {
        self.extra_before.extend(next.extra_before);
        self.line_ends.extend(next.line_ends);
        self.max_line_end = self.max_line_end.max(next.max_line_end);
    }

    /// Absolute right edge of one visual line. Both painting functions and the
    /// tests use this instead of re-deriving the line width.
    pub(crate) fn line_end(
        &self,
        line_origin_x: Pixels,
        line_ix: usize,
        fallback: Pixels,
    ) -> Pixels {
        line_origin_x + self.line_ends.get(line_ix).copied().unwrap_or(fallback)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlyphKind {
    Cjk,
    Latin,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AtomKind {
    Glyph(GlyphKind),
    Formula,
}

/// Pure planning function. `lines` are the visual lines in order; each entry
/// holds the line's glyphs (x relative to the line start) and the natural full
/// line width (including trailing whitespace). Only all but the last visual line
/// are candidates for justification.
pub(crate) fn plan_justification(
    lines: &[(&[JustifyAtom], Pixels)],
    wrap_width: Pixels,
) -> JustifyPlan {
    let mut plan = JustifyPlan::default();
    let line_count = lines.len();

    for (line_index, (glyphs, natural_end)) in lines.iter().enumerate() {
        let is_last = line_index + 1 == line_count;
        let mut extra_before = vec![Pixels::default(); glyphs.len()];
        let mut end = *natural_end;

        if !is_last && wrap_width > Pixels::default() {
            if let Some((end_x, extras)) = justify_line(glyphs, *natural_end, wrap_width) {
                extra_before = extras;
                end = end_x;
            }
        }

        // A trailing space still follows the stretched content for hit testing, but the
        // painted right edge (selection/underline) must never run past the content's
        // right edge or the wrap width: cap at max(wrap_width, content_end).
        let content_end = line_content_end(glyphs, *natural_end);
        end = end.min(wrap_width.max(content_end));

        plan.extra_before.extend(extra_before);
        plan.line_ends.push(end);
        if end > plan.max_line_end {
            plan.max_line_end = end;
        }
    }

    plan
}

/// Right edge of the last non-whitespace atom; trailing spaces never extend it.
fn line_content_end(atoms: &[JustifyAtom], natural_end: Pixels) -> Pixels {
    let Some(last_visible) = atoms.iter().rposition(|atom| !atom.is_space()) else {
        return Pixels::default();
    };
    match atoms[last_visible] {
        JustifyAtom {
            kind: JustifyAtomKind::Formula,
            x,
            width,
        } => x + width.unwrap_or_default(),
        _ => {
            if last_visible + 1 < atoms.len() {
                atoms[last_visible + 1].x
            } else {
                natural_end
            }
        }
    }
}

fn justify_line(
    atoms: &[JustifyAtom],
    natural_end: Pixels,
    wrap_width: Pixels,
) -> Option<(Pixels, Vec<Pixels>)> {
    let last_visible = atoms.iter().rposition(|atom| !atom.is_space())?;
    let content_end = line_content_end(atoms, natural_end);
    let slack = wrap_width - content_end;
    if slack <= Pixels::default() {
        return None;
    }

    let mut targets = Vec::new();
    let mut previous: Option<AtomKind> = None;
    let mut seen_visible = false;
    let mut space_run = false;

    for (index, atom) in atoms.iter().enumerate().take(last_visible + 1) {
        if atom.is_space() {
            space_run = true;
            continue;
        }
        let kind = atom.atom_kind();
        if space_run {
            // Leading whitespace never creates a gap; whitespace after
            // visible text is one word-space opportunity at the next atom.
            if seen_visible {
                targets.push(index);
            }
            space_run = false;
        } else if let Some(previous) = previous {
            if is_gap(previous, kind) {
                targets.push(index);
            }
        }
        seen_visible = true;
        previous = Some(kind);
    }

    if targets.is_empty() {
        return None;
    }

    let share = slack / targets.len() as f32;
    let mut extras = vec![Pixels::default(); atoms.len()];
    let mut passed = 0usize;
    for (index, extra) in extras.iter_mut().enumerate() {
        while passed < targets.len() && targets[passed] <= index {
            passed += 1;
        }
        *extra = share * passed as f32;
    }

    // Trailing whitespace is not a gap, but it still follows the stretched
    // content; keep the full line right edge consistent for hit testing.
    let end = natural_end + share * targets.len() as f32;
    Some((end, extras))
}

fn glyph_kind(ch: char) -> GlyphKind {
    if is_cjk(ch) {
        GlyphKind::Cjk
    } else if is_latin_word(ch) {
        GlyphKind::Latin
    } else {
        GlyphKind::Other
    }
}

fn is_gap(left: AtomKind, right: AtomKind) -> bool {
    matches!(
        (left, right),
        (AtomKind::Glyph(GlyphKind::Cjk), AtomKind::Glyph(GlyphKind::Cjk))
            | (AtomKind::Glyph(GlyphKind::Cjk), AtomKind::Glyph(GlyphKind::Latin))
            | (AtomKind::Glyph(GlyphKind::Latin), AtomKind::Glyph(GlyphKind::Cjk))
            // A formula is a neutral word-like atom: adjacent CJK still
            // distributes the line's slack on both sides of it. Space runs
            // before/after a formula are handled as word spaces; formula to
            // Latin and formula to formula never add a gap.
            | (AtomKind::Glyph(GlyphKind::Cjk), AtomKind::Formula)
            | (AtomKind::Formula, AtomKind::Glyph(GlyphKind::Cjk))
    )
}

/// CJK ideographs, kana, Hangul, CJK punctuation and fullwidth forms. A gap is
/// only placed between visible characters; whitespace is handled separately.
fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x2E80..=0x2EFF
            | 0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3100..=0x312F
            | 0x3130..=0x318F
            | 0x31A0..=0x31BF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xA960..=0xA97F
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE1F
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFFEF
            | 0x20000..=0x3FFFF
    )
}

/// ASCII and Latin-script letters/digits. Latin words stay together; only
/// their spaces and boundaries against CJK characters are justification gaps.
fn is_latin_word(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch as u32,
            0x00C0..=0x00D6 | 0x00D8..=0x00F6 | 0x00F8..=0x024F
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::px;

    fn glyphs(chars: &[(char, f32)]) -> Vec<JustifyAtom> {
        chars
            .iter()
            .map(|(ch, x)| JustifyAtom::glyph(*ch, px(*x)))
            .collect()
    }

    fn formula(x: f32, width: f32) -> JustifyAtom {
        JustifyAtom::formula(px(x), px(width))
    }

    fn plan(chars: &[(char, f32)], natural_end: f32, width: f32) -> JustifyPlan {
        let first = glyphs(chars);
        // A trailing visual line makes the first line a soft-wrapped,
        // justified candidate just as it would be in a real paragraph.
        let tail = glyphs(&[('x', 0.0)]);
        plan_justification(&[(&first, px(natural_end)), (&tail, px(10.0))], px(width))
    }

    #[test]
    fn english_lines_expand_only_at_word_spaces() {
        // "ab cd": a=0, b=10, space=20, c=30, d=40; width 60 -> 10px slack.
        let plan = plan(
            &[
                ('a', 0.0),
                ('b', 10.0),
                (' ', 20.0),
                ('c', 30.0),
                ('d', 40.0),
            ],
            50.0,
            60.0,
        );
        assert_eq!(
            plan.extra_before,
            vec![px(0.0), px(0.0), px(0.0), px(10.0), px(10.0), px(0.0)]
        );
        assert_eq!(plan.line_ends, vec![px(60.0), px(10.0)]);
    }

    #[test]
    fn chinese_lines_expand_between_characters() {
        // 使(0) 用(10) G(20) P(30) U(40) I(50) 框(60) 架(70), width 80.
        // Gaps: 使|用, 用|G, I|框, 框|架. Slack = 10.
        let plan = plan(
            &[
                ('使', 0.0),
                ('用', 10.0),
                ('G', 20.0),
                ('P', 30.0),
                ('U', 40.0),
                ('I', 50.0),
                ('框', 60.0),
                ('架', 70.0),
            ],
            80.0,
            90.0,
        );
        assert_eq!(
            plan.extra_before,
            vec![
                px(0.0),
                px(2.5),
                px(5.0),
                px(5.0),
                px(5.0),
                px(5.0),
                px(7.5),
                px(10.0),
                px(0.0)
            ]
        );
        assert_eq!(plan.line_ends, vec![px(90.0), px(10.0)]);
    }

    #[test]
    fn cjk_and_latin_adjacency_creates_gaps() {
        // "G框I": G|框 (Latin->CJK) and 框|I (CJK->Latin) are both gaps;
        // the Latin letters themselves add no internal gap.
        let plan = plan(&[('G', 0.0), ('框', 10.0), ('I', 20.0)], 30.0, 40.0);
        assert_eq!(plan.extra_before, vec![px(0.0), px(5.0), px(10.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(40.0), px(10.0)]);
    }

    #[test]
    fn paint_line_end_and_glyph_x_are_consistent() {
        // "ab cd" length 50, wrap width 60: the 10px slack goes before "c";
        // the final "d" is at 40 + 10 = 50 and ends at the wrap width 60.
        let line = glyphs(&[
            ('a', 0.0),
            ('b', 10.0),
            (' ', 20.0),
            ('c', 30.0),
            ('d', 40.0),
        ]);
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(50.0)), (&tail, px(10.0))], px(60.0));
        let origin = px(17.0);
        assert_eq!(
            origin + plan.glyph_x(px(0.0), px(40.0), 4),
            origin + px(50.0)
        );
        // Both paint functions close backgrounds/underlines at this edge.
        assert_eq!(
            plan.line_end(origin, 0, plan.max_line_end),
            origin + px(60.0)
        );
    }

    #[test]
    fn last_line_stays_left() {
        let glyphs = glyphs(&[('a', 0.0), ('b', 10.0), (' ', 20.0), ('c', 30.0)]);
        let lines = [(&glyphs[..], px(50.0)), (&glyphs[..], px(50.0))];
        let plan = plan_justification(&lines, px(80.0));
        assert_eq!(plan.line_ends, vec![px(80.0), px(50.0)]);
        // First line: the gap before "c" (index 3) gets the 30px slack; the
        // second (last) line keeps its natural positions.
        assert_eq!(plan.extra_before[3], px(30.0));
        assert_eq!(
            &plan.extra_before[4..],
            &[px(0.0), px(0.0), px(0.0), px(0.0)]
        );
    }

    #[test]
    fn overfull_line_is_not_compressed() {
        let plan = plan(&[('a', 0.0), (' ', 10.0), ('b', 20.0)], 30.0, 20.0);
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0), px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(30.0), px(10.0)]);
    }

    #[test]
    fn long_word_without_gaps_stays_left() {
        let plan = plan(&[('a', 0.0), ('b', 10.0), ('c', 20.0)], 30.0, 80.0);
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0), px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(30.0), px(10.0)]);
    }

    #[test]
    fn trailing_whitespace_does_not_extend_a_justified_line_past_wrap_width() {
        // "ab " on a justified line: content ends at 30, wrap is 35, the one gap gets
        // 5px, and the nominal right edge (natural 40 + 5 = 45) is capped to 35.
        let line = glyphs(&[('a', 0.0), (' ', 10.0), ('b', 20.0), (' ', 30.0)]);
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(40.0)), (&tail, px(10.0))], px(35.0));
        assert_eq!(plan.extra_before[2], px(5.0));
        assert_eq!(plan.line_ends[0], px(35.0));
        // An overfull content edge is still allowed to overflow; trailing space is not.
        let wide = glyphs(&[('a', 0.0), (' ', 10.0), ('b', 20.0), (' ', 40.0)]);
        let plan = plan_justification(&[(&wide, px(50.0)), (&tail, px(10.0))], px(35.0));
        assert_eq!(plan.line_ends[0], px(40.0));
    }

    #[test]
    fn trailing_whitespace_does_not_create_a_gap() {
        let plan = plan(&[('a', 0.0), (' ', 10.0)], 20.0, 80.0);
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(20.0), px(10.0)]);
    }

    #[test]
    fn formula_between_cjk_creates_gaps_on_both_sides() {
        // 设$x$为: 设|formula and formula|为 are both stretchable; share 10px = 5+5.
        let line = [
            glyphs(&[('设', 0.0)])[0],
            formula(10.0, 10.0),
            glyphs(&[('为', 20.0)])[0],
        ];
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(30.0)), (&tail, px(10.0))], px(40.0));
        assert_eq!(plan.extra_before, vec![px(0.0), px(5.0), px(10.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(40.0), px(10.0)]);
    }

    #[test]
    fn formula_adjacent_to_latin_adds_no_gap() {
        // GPUI$x$: Latin|formula is not a stretchable gap.
        let mut line = glyphs(&[('G', 0.0), ('P', 10.0), ('U', 20.0), ('I', 30.0)]);
        line.push(formula(40.0, 10.0));
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(50.0)), (&tail, px(10.0))], px(100.0));
        assert_eq!(
            plan.extra_before,
            vec![px(0.0), px(0.0), px(0.0), px(0.0), px(0.0), px(0.0)]
        );
        assert_eq!(plan.line_ends, vec![px(50.0), px(10.0)]);
    }

    #[test]
    fn spaces_around_a_formula_are_word_space_gaps() {
        // 设 $x$ 为: one word-space target before the formula and one before 为.
        let line = [
            glyphs(&[('设', 0.0)])[0],
            glyphs(&[(' ', 10.0)])[0],
            formula(20.0, 10.0),
            glyphs(&[(' ', 30.0)])[0],
            glyphs(&[('为', 40.0)])[0],
        ];
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(50.0)), (&tail, px(10.0))], px(60.0));
        assert_eq!(
            plan.extra_before,
            vec![px(0.0), px(0.0), px(5.0), px(5.0), px(10.0), px(0.0)]
        );
        assert_eq!(plan.line_ends, vec![px(60.0), px(10.0)]);
    }

    #[test]
    fn consecutive_formulas_have_no_gap_between_them() {
        let line = [formula(0.0, 10.0), formula(10.0, 10.0)];
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(20.0)), (&tail, px(10.0))], px(40.0));
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(20.0), px(10.0)]);
    }

    #[test]
    fn trailing_space_after_a_formula_does_not_extend_line_end() {
        // formula(20px) + trailing space: content ends at 20, natural end 30, wrap 25.
        let line = [formula(0.0, 20.0), glyphs(&[(' ', 20.0)])[0]];
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(30.0)), (&tail, px(10.0))], px(25.0));
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(25.0), px(10.0)]);
    }

    #[test]
    fn overfull_formula_is_not_compressed() {
        let line = [formula(0.0, 30.0)];
        let tail = glyphs(&[('x', 0.0)]);
        let plan = plan_justification(&[(&line, px(30.0)), (&tail, px(10.0))], px(20.0));
        assert_eq!(plan.extra_before, vec![px(0.0), px(0.0)]);
        assert_eq!(plan.line_ends, vec![px(30.0), px(10.0)]);
    }
}
