// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Draws a block that is still being denoised at the end of the terminal's
//! output (`--diffusing`, issue #4606).
//!
//! [`DenoisingView`] knows nothing about models or threads. It is given the
//! text that became final, the text of the open block and the window size, and
//! returns the bytes to write. The screen after the final text is its *region*.
//! Between frames the cursor rests on the region's first cell, so the next
//! frame starts by erasing to the end of the screen, wherever a resize moved
//! that cell. Then it writes the text that became final, draws the open block
//! and moves the cursor back.
//!
//! * Final text wraps by itself, so it scrolls, reflows and copies like any
//!   other output, and is never written again. Its last character stays in the
//!   region until the next one is known, because a combining mark may still
//!   join it.
//! * The region is at most one row shorter than the window. The rest of a
//!   taller block is not drawn until it is final, so no provisional text
//!   reaches the scrollback.
//! * The cursor is never hidden and every frame ends with the attributes
//!   reset, so there is nothing to restore if the process is killed.

use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Synchronized output: a terminal that knows it shows a frame at once, the
/// others ignore it.
const BEGIN_FRAME: &str = "\x1b[?2026h";
const END_FRAME: &str = "\x1b[?2026l";
const ERASE_BELOW: &str = "\x1b[J";
const CHANGED: &str = "\x1b[4;36m";
const CHANGED_NO_COLOR: &str = "\x1b[4m";
const RESET: &str = "\x1b[0m";
const TAB_STOP: usize = 8;
/// Below this the open block is not drawn, only final text is.
const MIN_COLUMNS: usize = 8;
/// Largest comparison of two frames, in table cells. Beyond it the whole
/// differing part counts as changed.
const MAX_COMPARED_CELLS: usize = 250_000;

/// The window, in character cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Size {
    pub(super) rows: usize,
    pub(super) cols: usize,
}

/// What a drawn cell run does to the cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Newline,
    Columns(usize),
}

/// A place in the output. `col` equals the window's width right after a row
/// was filled, when the next character goes to the next row.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Pos {
    row: usize,
    col: usize,
}

impl Pos {
    fn after(self, step: Step, cols: usize) -> Self {
        match step {
            Step::Newline => Self {
                row: self.row + 1,
                col: 0,
            },
            Step::Columns(width) if self.col + width > cols => Self {
                row: self.row + 1,
                col: width.min(cols),
            },
            Step::Columns(width) => Self {
                row: self.row,
                col: self.col + width,
            },
        }
    }

    fn after_all(self, steps: &[Step], cols: usize) -> Self {
        steps.iter().fold(self, |pos, &step| pos.after(step, cols))
    }
}

/// Appends to a frame and follows the cursor.
struct Pen {
    out: String,
    pos: Pos,
    cols: usize,
    /// The cursor already is on the row after a filled one.
    wrapped: bool,
    styled: bool,
    changed_style: &'static str,
}

impl Pen {
    /// Write one character of the text. Returns what was written.
    fn write(&mut self, cluster: &str, changed: bool) -> Vec<Step> {
        let already_wrapped = std::mem::take(&mut self.wrapped);
        if is_newline(cluster) {
            self.style(false);
            if !already_wrapped {
                self.out.push_str("\r\n");
            }
            return self.advance(vec![Step::Newline]);
        }
        self.style(changed);
        if cluster == "\t" {
            // Spaces, because a tab neither wraps nor erases.
            let stop = ((self.pos.col / TAB_STOP + 1) * TAB_STOP).min(self.cols);
            let spaces = stop.saturating_sub(self.pos.col);
            self.out.extend(std::iter::repeat_n(' ', spaces));
            return self.advance(vec![Step::Columns(1); spaces]);
        }
        let start = self.out.len();
        self.out.extend(cluster.chars().map(printable));
        let width = self.out[start..].width();
        self.advance(vec![Step::Columns(width)])
    }

    fn advance(&mut self, steps: Vec<Step>) -> Vec<Step> {
        self.pos = self.pos.after_all(&steps, self.cols);
        steps
    }

    fn style(&mut self, changed: bool) {
        if changed != self.styled {
            self.out
                .push_str(if changed { self.changed_style } else { RESET });
            self.styled = changed;
        }
    }
}

fn is_newline(cluster: &str) -> bool {
    matches!(cluster, "\n" | "\r\n")
}

/// The character to show for `c`. Control characters come from the model like
/// any other text, so they are shown and not sent.
fn printable(c: char) -> char {
    match c {
        '\0'..='\x1f' => char::from_u32(0x2400 + u32::from(c)).unwrap_or('\u{FFFD}'),
        '\x7f' => '\u{2421}',
        '\u{80}'..='\u{9f}' => '\u{FFFD}',
        '\u{2028}' | '\u{2029}' => ' ',
        c => c,
    }
}

pub(super) struct DenoisingView {
    changed_style: &'static str,
    size: Size,
    /// The final text on the region's first line, before the region.
    line: Vec<Step>,
    /// Column after that text, where the region starts.
    start_col: usize,
    /// The final text fills its row and the cursor is on the next one, where
    /// the region's first cell then is.
    wrapped: bool,
    /// Columns of the region's first character, 0 when nothing is drawn.
    first_width: usize,
    /// The width changed since the last frame. The terminal then moved the
    /// cursor along with its cell.
    resized: bool,
    /// Final text that is still drawn as part of the region.
    held: String,
    /// The region's text, with what did not fit, and the characters of it
    /// that are marked.
    text: Vec<String>,
    marks: Vec<bool>,
}

impl DenoisingView {
    /// A view that starts where the cursor is after `before` was printed on a
    /// line of its own. Changed characters are underlined, and with `color`
    /// colored too.
    pub(super) fn new(color: bool, size: Size, before: &str) -> Self {
        let mut view = Self {
            changed_style: if color { CHANGED } else { CHANGED_NO_COLOR },
            size,
            line: Vec::new(),
            start_col: 0,
            wrapped: false,
            first_width: 0,
            resized: false,
            held: String::new(),
            text: Vec::new(),
            marks: Vec::new(),
        };
        let mut pen = view.pen();
        for cluster in before.graphemes(true) {
            extend_line(&mut view.line, pen.write(cluster, false));
        }
        view.start_col = pen.pos.col;
        view
    }

    pub(super) fn size(&self) -> Size {
        self.size
    }

    fn pen(&self) -> Pen {
        Pen {
            out: String::new(),
            pos: Pos {
                row: 0,
                col: self.start_col,
            },
            cols: self.size.cols,
            wrapped: self.wrapped,
            styled: false,
            changed_style: self.changed_style,
        }
    }

    /// The frame that adds `committed` to the final text and shows `open`
    /// after it. `is_snapshot` says that `open` is a new state of the block,
    /// whose changes are marked. `None` when the screen already shows this.
    pub(super) fn frame(
        &mut self,
        committed: &str,
        open: &str,
        is_snapshot: bool,
        size: Size,
    ) -> Option<String> {
        self.held.push_str(committed);
        let text = format!("{}{open}", self.held);
        let clusters: Vec<&str> = text.graphemes(true).collect();
        let same_text = clusters.iter().eq(self.text.iter());
        let marks = if is_snapshot {
            let mut marks = changed(&self.text, &clusters);
            marks[..whole_clusters(&clusters, self.held.len())].fill(false);
            marks
        } else if same_text {
            self.marks.clone()
        } else {
            vec![false; clusters.len()]
        };
        if committed.is_empty() && same_text && marks == self.marks && size == self.size {
            return None;
        }
        self.start_frame(size);
        // The next character may still join the last final one.
        let keep = usize::from(!self.held.ends_with('\n'));
        let settled = self.held.graphemes(true).count().saturating_sub(keep);
        let settled = self.room_for_echo(&clusters[..settled]);
        Some(self.draw(&clusters, &marks, settled))
    }

    /// The last frame: adds `committed`, removes the open block, and leaves
    /// the cursor after the final text, or on a line of its own.
    pub(super) fn finish(&mut self, committed: &str, own_line: bool, size: Size) -> String {
        self.held.push_str(committed);
        let text = self.held.clone();
        let clusters: Vec<&str> = text.graphemes(true).collect();
        let marks = vec![false; clusters.len()];
        self.start_frame(size);
        let mut out = self.draw(&clusters, &marks, clusters.len());
        if own_line && self.start_col > 0 && !self.wrapped {
            out.push_str("\r\n");
        }
        out
    }

    /// Something else wrote to the terminal: leave the region as it is and go
    /// on from the start of the cursor's line.
    pub(super) fn restart(&mut self) {
        self.line.clear();
        self.start_col = 0;
        self.wrapped = false;
        self.first_width = 0;
    }

    /// How many of the `final_clusters` can leave the region so that it does
    /// not start in the last column. There, the `^C` the terminal echoes for
    /// an interrupt would wrap and take the cursor to another row.
    fn room_for_echo(&self, final_clusters: &[&str]) -> usize {
        if self.size.cols < MIN_COLUMNS {
            return final_clusters.len();
        }
        let mut pen = self.pen();
        let mut settled = 0;
        for (index, cluster) in final_clusters.iter().enumerate() {
            pen.write(cluster, false);
            if pen.pos.col + 1 != self.size.cols {
                settled = index + 1;
            }
        }
        settled
    }

    /// Replace the region. The first `settled` clusters leave it for good.
    fn draw(&mut self, clusters: &[&str], marks: &[bool], settled: usize) -> String {
        let size = self.size;
        let mut pen = self.pen();
        pen.out.push_str(BEGIN_FRAME);
        // On a filled row nothing is drawn yet, the terminal wraps by itself,
        // and erasing would take the row's last character.
        if self.start_col < size.cols || self.wrapped {
            if !self.resized {
                // Not relative to the cursor, which an echo may have moved.
                self.go_to_column(&mut pen.out);
            }
            pen.out.push_str(ERASE_BELOW);
        }

        for cluster in &clusters[..settled] {
            extend_line(&mut self.line, pen.write(cluster, false));
        }
        let settled_bytes: usize = clusters[..settled].iter().map(|c| c.len()).sum();
        self.held.drain(..settled_bytes);
        let start = pen.pos;
        let start_filled = start.col >= size.cols;

        // One row less than the window, so that the first one stays on it.
        let last_row = start.row + size.rows.saturating_sub(2);
        let mut drawn = false;
        if size.cols >= MIN_COLUMNS {
            for (cluster, &mark) in clusters[settled..].iter().zip(&marks[settled..]) {
                let step = if is_newline(cluster) {
                    Step::Newline
                } else {
                    Step::Columns(cluster.width())
                };
                if pen.pos.after(step, size.cols).row > last_row {
                    break;
                }
                if start_filled && pen.pos == start && step == Step::Columns(0) {
                    // Has no cell of its own to come back to.
                    continue;
                }
                pen.write(cluster, mark);
                drawn = true;
            }
        }
        pen.style(false);

        self.start_col = start.col;
        self.wrapped = start_filled && (pen.wrapped || pen.pos.row > start.row);
        self.resized = false;
        self.first_width = if drawn { clusters[settled].width() } else { 0 };
        if drawn {
            let up = pen.pos.row - start.row - usize::from(self.wrapped);
            if up > 0 {
                pen.out.push_str(&format!("\x1b[{up}A"));
            }
            self.go_to_column(&mut pen.out);
        }
        pen.out.push_str(END_FRAME);

        self.text = clusters[settled..].iter().map(|c| c.to_string()).collect();
        self.marks = marks[settled..].to_vec();
        pen.out
    }

    /// Find the region's first cell in a window of `size`.
    fn start_frame(&mut self, size: Size) {
        if size.cols != self.size.cols {
            self.resized = true;
            self.start_col = Pos::default().after_all(&self.line, size.cols).col;
            // The cursor went to the next row if its character no longer fits
            // on this one.
            self.wrapped = self.start_col + self.first_width > size.cols;
            if self.wrapped {
                self.start_col = size.cols;
            }
        }
        self.size = size;
    }

    fn go_to_column(&self, out: &mut String) {
        let col = if self.wrapped { 0 } else { self.start_col };
        out.push('\r');
        if col > 0 {
            out.push_str(&format!("\x1b[{col}C"));
        }
    }
}

/// Add what was written to the steps of the last line.
fn extend_line(line: &mut Vec<Step>, steps: Vec<Step>) {
    for step in steps {
        match step {
            Step::Newline => line.clear(),
            step => line.push(step),
        }
    }
}

/// How many of `clusters` lie in the first `bytes` bytes of their text.
fn whole_clusters(clusters: &[&str], bytes: usize) -> usize {
    let mut end = 0;
    clusters
        .iter()
        .take_while(|cluster| {
            end += cluster.len();
            end <= bytes
        })
        .count()
}

/// Which clusters of `after` are not in `before`: the ones outside a longest
/// common subsequence of words. White space is never marked.
fn changed(before: &[String], after: &[&str]) -> Vec<bool> {
    let mut marks = vec![false; after.len()];
    let (old, new) = differing(before, after, 0..before.len(), 0..after.len());
    let old_words = words(before, old.clone());
    let new_words = words(after, new.clone());
    if (old_words.len() + 1) * (new_words.len() + 1) > MAX_COMPARED_CELLS {
        marks[new].fill(true);
    } else {
        let width = new_words.len() + 1;
        let same = |row: usize, col: usize| {
            before[old_words[row].clone()]
                .iter()
                .eq(after[new_words[col].clone()].iter())
        };
        let mut common = vec![0u32; (old_words.len() + 1) * width];
        for row in (0..old_words.len()).rev() {
            for col in (0..new_words.len()).rev() {
                common[row * width + col] = if same(row, col) {
                    common[(row + 1) * width + col + 1] + 1
                } else {
                    common[(row + 1) * width + col].max(common[row * width + col + 1])
                };
            }
        }
        // Walk both texts; each stretch between common words is a change.
        let (mut row, mut col) = (0, 0);
        let (mut old_at, mut new_at) = (old.start, new.start);
        loop {
            let done = row == old_words.len() || col == new_words.len();
            if done || same(row, col) {
                let old_to = if done { old.end } else { old_words[row].start };
                let new_to = if done { new.end } else { new_words[col].start };
                let (_, inserted) = differing(before, after, old_at..old_to, new_at..new_to);
                marks[inserted].fill(true);
                if done {
                    break;
                }
                (old_at, new_at) = (old_words[row].end, new_words[col].end);
                (row, col) = (row + 1, col + 1);
            } else if common[(row + 1) * width + col] >= common[row * width + col + 1] {
                row += 1;
            } else {
                col += 1;
            }
        }
    }
    for (mark, cluster) in marks.iter_mut().zip(after) {
        *mark &= !cluster.chars().all(char::is_whitespace);
    }
    marks
}

/// Both ranges without their common start and end.
fn differing(
    before: &[String],
    after: &[&str],
    old: Range<usize>,
    new: Range<usize>,
) -> (Range<usize>, Range<usize>) {
    let (a, b) = (&before[old.clone()], &after[new.clone()]);
    let start = a.iter().zip(b).take_while(|(a, b)| a == *b).count();
    let end = a[start..]
        .iter()
        .rev()
        .zip(b[start..].iter().rev())
        .take_while(|(a, b)| a == *b)
        .count();
    (
        old.start + start..old.end - end,
        new.start + start..new.end - end,
    )
}

/// `range` cut into words. Symbols, spaces and the characters of scripts
/// written without spaces stand alone.
fn words<S: AsRef<str>>(clusters: &[S], range: Range<usize>) -> Vec<Range<usize>> {
    let in_word = |cluster: &str| {
        cluster.chars().next().is_some_and(|c| {
            (c.is_alphanumeric() || c == '_')
                && !matches!(c, '\u{e00}'..='\u{e7f}' | '\u{3040}'..='\u{30ff}' | '\u{3400}'..='\u{9fff}' | '\u{20000}'..='\u{3ffff}')
        })
    };
    let mut words: Vec<Range<usize>> = Vec::new();
    let mut open = false;
    for index in range {
        let joins = in_word(clusters[index].as_ref());
        match words.last_mut() {
            Some(word) if open && joins => word.end = index + 1,
            _ => words.push(index..index + 1),
        }
        open = joins;
    }
    words
}

#[cfg(test)]
#[path = "denoising_view_tests.rs"]
mod tests;
