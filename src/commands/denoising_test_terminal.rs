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

//! A terminal just large enough to check what `denoising_view` draws: a grid
//! with scrollback, deferred wrapping, double-width cells and the few escape
//! sequences the view uses. Any other escape sequence or control character is
//! a panic.

use unicode_segmentation::UnicodeSegmentation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use super::denoising_view::Size;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cell {
    /// Empty in the second column of a double-width character.
    pub(crate) text: String,
    pub(crate) underlined: bool,
    pub(crate) colored: bool,
}

#[derive(Debug, Clone, Default)]
struct Row {
    cells: Vec<Cell>,
    /// The line goes on in the next row.
    wrapped: bool,
}

/// How a terminal draws an emoji sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Emoji {
    /// As one character of two columns.
    Whole,
    /// As its separate characters.
    Split,
    /// As one character that wraps by the width of its first part, like tmux.
    Widened,
}

pub(crate) struct Terminal {
    size: Size,
    /// Rows that scrolled away, then the ones on the screen.
    rows: Vec<Row>,
    /// First row of the screen.
    top: usize,
    row: usize,
    /// Equals the width while the wrap of a filled row is pending.
    col: usize,
    underlined: bool,
    colored: bool,
    wraps: bool,
    /// Row on the screen and column. A resize does not update it.
    saved: (usize, usize),
    emoji: Emoji,
}

impl Terminal {
    pub(crate) fn new(rows: usize, cols: usize) -> Self {
        Self {
            size: Size { rows, cols },
            rows: vec![Row::default()],
            top: 0,
            row: 0,
            col: 0,
            underlined: false,
            colored: false,
            wraps: true,
            saved: (0, 0),
            emoji: Emoji::Whole,
        }
    }

    pub(crate) fn drawing_emoji(mut self, emoji: Emoji) -> Self {
        self.emoji = emoji;
        self
    }

    pub(crate) fn feed(&mut self, output: &str) {
        let mut rest = output;
        while let Some(at) = rest.find('\x1b') {
            self.print(&rest[..at]);
            rest = self.escape(&rest[at + 1..]);
        }
        self.print(rest);
    }

    fn escape<'a>(&mut self, rest: &'a str) -> &'a str {
        let last_col = self.size.cols - 1;
        let Some(body) = rest.strip_prefix('[') else {
            match &rest[..1] {
                "7" => self.saved = (self.row - self.top, self.col.min(last_col)),
                "8" => (self.row, self.col) = (self.top + self.saved.0, self.saved.1),
                "D" => {
                    self.col = self.col.min(last_col);
                    self.line_feed();
                }
                other => panic!("unexpected sequence {other}"),
            }
            return &rest[1..];
        };
        let end = body
            .find(|c: char| ('\x40'..='\x7e').contains(&c))
            .expect("a complete sequence");
        let (parameters, tail) = body.split_at(end);
        let count = || parameters.parse::<usize>().expect("a count");
        match &tail[..1] {
            "A" => {
                self.row = self.row.saturating_sub(count()).max(self.top);
                self.col = self.col.min(last_col);
            }
            "J" => {
                assert_eq!(parameters, "");
                self.rows[self.row].cells.truncate(self.col.min(last_col));
                self.rows[self.row].wrapped = false;
                self.rows.truncate(self.row + 1);
            }
            "h" | "l" if parameters == "?7" => self.wraps = tail.starts_with('h'),
            "h" | "l" => assert_eq!(parameters, "?2026"),
            "m" => {
                for parameter in parameters.split(';') {
                    match parameter {
                        "0" => (self.underlined, self.colored) = (false, false),
                        "4" => self.underlined = true,
                        "36" => self.colored = true,
                        other => panic!("unexpected attribute {other}"),
                    }
                }
            }
            other => panic!("unexpected sequence {parameters}{other}"),
        }
        &tail[1..]
    }

    fn print(&mut self, text: &str) {
        for cluster in text.graphemes(true) {
            match cluster {
                "\r" => self.col = 0,
                "\n" => self.line_feed(),
                "\x08" => self.col = self.col.saturating_sub(1),
                "\r\n" => {
                    self.col = 0;
                    self.line_feed();
                }
                _ => {
                    assert!(!cluster.chars().any(char::is_control), "{cluster:?}");
                    let width = |c: char| c.width().unwrap_or(0);
                    match self.emoji {
                        Emoji::Whole => self.put(cluster, cluster.width(), cluster.width()),
                        Emoji::Split => {
                            for c in cluster.chars() {
                                self.put(c.encode_utf8(&mut [0; 4]), width(c), width(c));
                            }
                        }
                        Emoji::Widened => {
                            let first = cluster.chars().next().map_or(0, width);
                            self.put(cluster, first, cluster.width());
                        }
                    }
                }
            }
        }
    }

    /// `first` columns have to fit on the row, or the cluster wraps.
    fn put(&mut self, cluster: &str, first: usize, width: usize) {
        if width == 0 {
            let at = self.col.min(self.rows[self.row].cells.len());
            if let Some(cell) = self.rows[self.row].cells[..at].last_mut() {
                cell.text.push_str(cluster);
            }
            return;
        }
        if self.col + first > self.size.cols && !self.wraps {
            self.col = self.size.cols - 1;
            if width > 1 {
                return;
            }
        } else if self.col + first > self.size.cols {
            self.rows[self.row].wrapped = true;
            self.col = 0;
            self.line_feed();
        }
        let mut cell = Cell {
            text: cluster.to_string(),
            underlined: self.underlined,
            colored: self.colored,
        };
        for _ in 0..width.min(self.size.cols - self.col) {
            self.set(cell.clone());
            cell.text.clear();
        }
    }

    fn set(&mut self, cell: Cell) {
        let blank = Cell {
            text: " ".to_string(),
            underlined: false,
            colored: false,
        };
        let cells = &mut self.rows[self.row].cells;
        while cells.len() <= self.col {
            cells.push(blank.clone());
        }
        cells[self.col] = cell;
        self.col += 1;
    }

    fn line_feed(&mut self) {
        self.row += 1;
        if self.row == self.rows.len() {
            self.rows.push(Row::default());
        }
        self.top = self.top.max((self.row + 1).saturating_sub(self.size.rows));
    }

    /// Change the window. The lines wrap again at the new width and the
    /// cursor stays on its character, as in current terminals.
    pub(crate) fn resize(&mut self, rows: usize, cols: usize) {
        self.size = Size { rows, cols };
        let old = std::mem::take(&mut self.rows);
        let (at_row, at_col) = (self.row, self.col);
        let mut line: Vec<Cell> = Vec::new();
        let mut cursor = None;
        for (index, row) in old.into_iter().enumerate() {
            if index == at_row {
                cursor = Some(line.len() + at_col);
            }
            line.extend(row.cells);
            if !row.wrapped {
                self.wrap(std::mem::take(&mut line), cursor.take());
            }
        }
        if !line.is_empty() || cursor.is_some() {
            self.wrap(line, cursor);
        }
        self.top = (self.rows.len().saturating_sub(rows)).min(self.row);
    }

    fn wrap(&mut self, line: Vec<Cell>, cursor: Option<usize>) {
        let first = self.rows.len();
        self.rows.push(Row::default());
        let len = line.len();
        let mut cells = line.into_iter().enumerate().peekable();
        while let Some((index, cell)) = cells.next() {
            let is_wide = cells.peek().is_some_and(|(_, next)| next.text.is_empty());
            let row = self.rows.last_mut().expect("a row");
            if row.cells.len() + 1 + usize::from(is_wide) > self.size.cols && !cell.text.is_empty()
            {
                row.wrapped = true;
                self.rows.push(Row::default());
            }
            let row = self.rows.len() - 1;
            if cursor == Some(index) {
                (self.row, self.col) = (row, self.rows[row].cells.len());
            }
            self.rows[row].cells.push(cell);
        }
        if let Some(cursor) = cursor.filter(|&cursor| cursor >= len) {
            let row = self.rows.len() - 1;
            let col = self.rows[row].cells.len() + cursor - len;
            (self.row, self.col) = (row.max(first), col.min(self.size.cols));
        }
    }

    fn lines(rows: &[Row]) -> Vec<String> {
        rows.iter()
            .map(|row| {
                let text: String = row.cells.iter().map(|cell| cell.text.as_str()).collect();
                text.trim_end().to_string()
            })
            .collect()
    }

    /// Everything that was printed, by window row, without empty rows below
    /// the cursor.
    pub(crate) fn all_rows(&self) -> Vec<String> {
        let mut rows = Self::lines(&self.rows);
        while rows.len() > self.row + 1 && rows.last().is_some_and(String::is_empty) {
            rows.pop();
        }
        rows
    }

    pub(crate) fn scrolled_away(&self) -> Vec<String> {
        Self::lines(&self.rows[..self.top])
    }

    /// Everything that was printed, with wrapped rows joined.
    pub(crate) fn text(&self) -> String {
        let mut text = String::new();
        for row in &self.rows {
            text.extend(row.cells.iter().map(|cell| cell.text.as_str()));
            if !row.wrapped {
                text.push('\n');
            }
        }
        text.trim_end().to_string()
    }

    /// The characters that carry an attribute.
    pub(crate) fn marked(&self) -> String {
        let cells = self.rows.iter().flat_map(|row| &row.cells);
        cells
            .filter(|cell| cell.underlined)
            .map(|cell| cell.text.as_str())
            .collect()
    }

    pub(crate) fn any_color(&self) -> bool {
        self.rows
            .iter()
            .flat_map(|row| &row.cells)
            .any(|cell| cell.colored)
    }

    /// Row in [`Self::all_rows`] and column.
    pub(crate) fn cursor(&self) -> (usize, usize) {
        (self.row, self.col)
    }

    pub(crate) fn is_restored(&self) -> bool {
        !self.underlined && !self.colored && self.wraps
    }
}
