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
//! A frame erases the region, writes the text that became final, draws the
//! open block and puts the cursor back on the region's first cell.
//!
//! * The terminal keeps the position of that cell, not this module. Terminals
//!   disagree about the width of many emoji, so a computed column can be wrong,
//!   and erasing from it would take final text along.
//! * For the same reason the rows of the open block are written one by one
//!   with automatic wrapping off. They then are as many as computed, whatever
//!   the terminal makes of their widths.
//! * Final text wraps by itself, so it scrolls, reflows and copies like any
//!   other output, and is never written again. Its last character stays in the
//!   region until the next one is known, because a combining mark may still
//!   join it.
//! * The region never starts on the window's first row, because tmux moves a
//!   screen that is erased from there to the scrollback. The rest of a taller
//!   block is not drawn until it is final.
//! * The cursor is never hidden, and a frame leaves no attribute or mode
//!   behind, so there is nothing to restore if the process is killed.

use std::ops::Range;

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Synchronized output: a terminal that knows it shows a frame at once, the
/// others ignore it.
const BEGIN_FRAME: &str = "\x1b[?2026h";
const END_FRAME: &str = "\x1b[?2026l";
const SAVE_CURSOR: &str = "\x1b7";
const RESTORE_CURSOR: &str = "\x1b8";
/// Erase to the end of the screen. The attributes and the wrapping are set
/// first because Ctrl+C drops output that is still on its way, and with it
/// maybe the end of the last frame.
const ERASE_BELOW: &str = "\x1b[0m\x1b[?7h\x1b[J";
/// To the next row in the same column, scrolling at the bottom.
const NEXT_ROW: &str = "\x1bD";
const WRAP_OFF: &str = "\x1b[?7l";
const WRAP_ON: &str = "\x1b[?7h";
const CHANGED: &str = "\x1b[4;36m";
const CHANGED_NO_COLOR: &str = "\x1b[4m";
const RESET: &str = "\x1b[0m";
const TAB_STOP: usize = 8;
/// Below these the open block is not drawn, only final text is.
const MIN_COLUMNS: usize = 8;
const MIN_ROWS: usize = 2;
/// Largest comparison of two frames, in table cells. Beyond it the whole
/// differing part counts as changed.
const MAX_COMPARED_CELLS: usize = 250_000;

/// The window, in character cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Size {
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl Size {
    fn fits_block(self) -> bool {
        self.rows >= MIN_ROWS && self.cols >= MIN_COLUMNS
    }
}

/// Column after a line, equal to the width after a filled row.
///
/// Some terminals draw an emoji sequence as its separate characters, and tmux
/// wraps it by the width of the first one, so there are three of them.
#[derive(Debug, Clone, Copy, Default)]
struct Column {
    by_cluster: usize,
    by_char: usize,
    by_first: usize,
}

impl Column {
    fn after(line: &str, cols: usize) -> Self {
        let mut column = Self::default();
        column.add(line, cols);
        column
    }

    /// Go on with `text`, which has no newline.
    fn add(&mut self, text: &str, cols: usize) {
        // The first width says whether the character still fits on the row.
        let add = |col: &mut usize, first: usize, width: usize| {
            let start = if *col + first > cols { 0 } else { *col };
            *col = (start + width).min(cols);
        };
        for cluster in text.graphemes(true) {
            let whole = cluster.width();
            let mut chars = cluster.chars().map(|c| c.width().unwrap_or(0));
            let first = chars.next().unwrap_or(0);
            add(&mut self.by_cluster, whole, whole);
            add(&mut self.by_first, first, whole);
            add(&mut self.by_char, first, first);
            chars.for_each(|width| add(&mut self.by_char, width, width));
        }
    }

    fn largest(self) -> usize {
        self.by_cluster.max(self.by_char).max(self.by_first)
    }
}

/// What is on the screen after the final text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Region {
    /// Nothing. The cursor is where the final text ends.
    Empty,
    /// The open block. The cursor and the saved position are on its first cell.
    Drawn,
    /// The open block, with the cursor where the next frame starts and the
    /// saved position out of date.
    Moved,
}

pub(super) struct DenoisingView {
    changed_style: &'static str,
    size: Size,
    region: Region,
    /// The last line of the final text, as it was written, and where it ends.
    line: String,
    end: Column,
    /// The final text fills its row and the cursor is on the next one.
    on_next_row: bool,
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
            region: Region::Empty,
            line: String::new(),
            end: Column::default(),
            on_next_row: false,
            held: String::new(),
            text: Vec::new(),
            marks: Vec::new(),
        };
        view.write_final(before.graphemes(true));
        view
    }

    pub(super) fn size(&self) -> Size {
        self.size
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
        let final_count = self.held.graphemes(true).count();
        let same_text = clusters.iter().eq(self.text.iter());
        let marks = if is_snapshot {
            let mut marks = changed(&self.text, &clusters);
            marks[..final_count].fill(false);
            marks
        } else if same_text {
            self.marks.clone()
        } else {
            vec![false; clusters.len()]
        };
        if committed.is_empty() && same_text && marks == self.marks && size == self.size {
            return None;
        }
        let mut out = self.begin(size);
        // The next character may still join the last final one.
        let keep = usize::from(!self.held.ends_with('\n'));
        let settled = self.settled(&clusters[..final_count.saturating_sub(keep)]);
        out.push_str(&self.write_final(clusters[..settled].iter().copied()));
        let bytes: usize = clusters[..settled].iter().map(|c| c.len()).sum();
        self.held.drain(..bytes);
        self.draw_open(&mut out, &clusters[settled..], &marks[settled..]);
        self.text = clusters[settled..].iter().map(|c| c.to_string()).collect();
        self.marks = marks[settled..].to_vec();
        out.push_str(END_FRAME);
        Some(out)
    }

    /// The last frame: adds `committed`, removes the open block, and leaves
    /// the cursor after the final text, or on a line of its own.
    pub(super) fn finish(&mut self, committed: &str, own_line: bool, size: Size) -> String {
        let mut out = self.begin(size);
        let text = std::mem::take(&mut self.held) + committed;
        out.push_str(&self.write_final(text.graphemes(true)));
        if own_line && !self.line.is_empty() {
            out.push_str(&self.write_final(["\n"]));
        }
        self.text.clear();
        self.marks.clear();
        out.push_str(END_FRAME);
        out
    }

    /// Something else wrote whole lines to the terminal: go on from where the
    /// cursor is, in the first column.
    pub(super) fn displaced(&mut self) {
        if self.region == Region::Drawn {
            self.region = Region::Moved;
        }
        self.line.clear();
        self.end = Column::default();
        self.on_next_row = false;
    }

    /// Start a frame for a window of `size` by erasing the region.
    fn begin(&mut self, size: Size) -> String {
        if size != self.size {
            self.end = Column::after(&self.line, size.cols);
        }
        if size != self.size && self.region != Region::Empty {
            // The terminal moved the cursor along with the region's first
            // cell, which is on the next row if it no longer fits on this one.
            self.region = Region::Moved;
            let first = self
                .text
                .first()
                .map_or(1, |cluster| cluster.width().max(1));
            self.on_next_row = self.end.by_cluster + first > size.cols;
        }
        self.size = size;
        let mut out = String::from(BEGIN_FRAME);
        if self.region == Region::Drawn {
            // Typed keys, also the ones of an interrupt, are echoed at the
            // cursor and move it.
            out.push_str(RESTORE_CURSOR);
        }
        if self.region != Region::Empty {
            out.push_str(ERASE_BELOW);
        }
        self.region = Region::Empty;
        out
    }

    /// What to write for text that leaves the region for good.
    fn write_final<'a>(&mut self, clusters: impl IntoIterator<Item = &'a str>) -> String {
        let cols = self.size.cols;
        let mut out = String::new();
        for cluster in clusters {
            let on_next_row = std::mem::take(&mut self.on_next_row);
            if !is_newline(cluster) {
                let text = shown(cluster, self.end.by_cluster, cols);
                self.end.add(&text, cols);
                self.line.push_str(&text);
                out.push_str(&text);
                continue;
            }
            if !on_next_row {
                out.push_str("\r\n");
            }
            self.line.clear();
            self.end = Column::default();
        }
        out
    }

    /// How many of these final `clusters` leave the region: as many as let it
    /// start neither on a filled row, where the cursor has no cell to come
    /// back to, nor in the last column, where the `^C` a terminal echoes
    /// would wrap.
    fn settled(&self, clusters: &[&str]) -> usize {
        if !self.size.fits_block() {
            return clusters.len();
        }
        let cols = self.size.cols;
        let mut end = self.end;
        let mut settled = 0;
        for (index, cluster) in clusters.iter().enumerate() {
            if is_newline(cluster) {
                end = Column::default();
            } else {
                end.add(&shown(cluster, end.by_cluster, cols), cols);
            }
            if end.largest() + 1 < cols {
                settled = index + 1;
            }
        }
        settled
    }

    /// Draw the open block and put the cursor back on its first cell.
    fn draw_open(&mut self, out: &mut String, clusters: &[&str], marks: &[bool]) {
        let Size { rows, cols } = self.size;
        if !self.size.fits_block() {
            return;
        }
        let mut col = if self.on_next_row {
            0
        } else {
            self.end.by_cluster
        };
        if col >= cols {
            // Take the cursor from the filled row to the next one.
            out.push_str(" \x08");
            self.on_next_row = true;
            col = 0;
        }
        let mut open = String::new();
        let mut below = 0;
        let mut marked = false;
        for (cluster, &mark) in clusters.iter().zip(marks) {
            let text = shown(cluster, col, cols);
            let width = text.width();
            if is_newline(cluster) || col + width > cols {
                // A row above the region and one below it stay free.
                if below == rows.saturating_sub(3) {
                    break;
                }
                below += 1;
                open.push_str("\r\n");
                col = 0;
            }
            if mark != marked {
                open.push_str(if mark { self.changed_style } else { RESET });
                marked = mark;
            }
            open.push_str(&text);
            col += width;
        }
        if marked {
            open.push_str(RESET);
        }
        // Scroll before the position is saved and not after it, by one row
        // more than the region needs for the echo of Enter.
        let room = below + 1;
        out.push_str(&NEXT_ROW.repeat(room));
        out.push_str(&format!("\x1b[{room}A"));
        for part in [SAVE_CURSOR, WRAP_OFF, &open, WRAP_ON, RESTORE_CURSOR] {
            out.push_str(part);
        }
        self.region = Region::Drawn;
    }
}

fn is_newline(cluster: &str) -> bool {
    matches!(cluster, "\n" | "\r\n")
}

/// What to write for `cluster` in a column, nothing for a newline.
fn shown(cluster: &str, col: usize, cols: usize) -> String {
    match cluster {
        "\n" | "\r\n" => String::new(),
        // Spaces, because a tab neither wraps nor erases.
        "\t" => {
            let stop = ((col / TAB_STOP + 1) * TAB_STOP).min(cols);
            " ".repeat(stop.saturating_sub(col))
        }
        _ => cluster.chars().map(printable).collect(),
    }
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
