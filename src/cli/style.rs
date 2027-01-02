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

//! Color for the text the command line tools print.
//!
//! Everything here adds escape codes around text that is already complete, so
//! output without color is exactly the text the call site wrote. `anstream`
//! makes the decision for each stream, the same one clap makes for `--help`:
//! a non-empty `NO_COLOR` turns color off, `CLICOLOR_FORCE` turns it on, and
//! otherwise it needs a terminal that is not `TERM=dumb`.
//!
//! Generated text and JSON never go through this module.
//!
//! Used by: `src/main.rs`, `src/bin/mlx_server.rs`, `src/commands`,
//! `src/downloader`, `src/cli`

use anstream::{AutoStream, ColorChoice};
use clap::builder::styling::{AnsiColor, Style, Styles};
use std::fmt::Write as _;
use std::process::ExitCode;

/// Starts dimmed text, for what surrounds the answer rather than being it.
pub const DIM: &str = "\x1b[2m";
/// Ends any style.
pub const RESET: &str = "\x1b[0m";

const HEADING: Style = AnsiColor::Green.on_default().bold();
const LITERAL: Style = AnsiColor::Cyan.on_default().bold();
const ERROR: Style = AnsiColor::Red.on_default().bold();
const WARNING: Style = AnsiColor::Yellow.on_default().bold();
const NOTE: Style = AnsiColor::Cyan.on_default().bold();

/// Styles for the help and usage errors of both binaries.
pub const HELP: Styles = Styles::styled()
    .header(HEADING)
    .usage(HEADING)
    .literal(LITERAL)
    .placeholder(AnsiColor::Cyan.on_default())
    .error(ERROR)
    .valid(LITERAL)
    .invalid(WARNING);

/// Whether text on stdout may carry color.
#[must_use]
pub fn stdout_color() -> bool {
    AutoStream::choice(&std::io::stdout()) != ColorChoice::Never
}

/// Whether text on stderr may carry color.
#[must_use]
pub fn stderr_color() -> bool {
    AutoStream::choice(&std::io::stderr()) != ColorChoice::Never
}

/// Print a diagnostic on stderr, coloring its `error:`, `warning:` or `note:`
/// label. Takes the arguments of `eprintln!`.
#[macro_export]
macro_rules! cli_notice {
    ($($arg:tt)*) => {
        eprintln!(
            "{}",
            $crate::cli::style::label(&format!($($arg)*), $crate::cli::style::stderr_color())
        )
    };
}

/// Print a progress or summary line on stdout, dimmed so that the model's
/// answer stands out. Takes the arguments of `println!`.
#[macro_export]
macro_rules! cli_status {
    ($($arg:tt)*) => {
        println!(
            "{}",
            $crate::cli::style::dim(&format!($($arg)*), $crate::cli::style::stdout_color())
        )
    };
}

fn paint(style: Style, text: &str) -> String {
    format!("{style}{text}{style:#}")
}

/// `text` dimmed when `color` is set.
#[must_use]
pub fn dim(text: &str, color: bool) -> String {
    if color {
        format!("{DIM}{text}{RESET}")
    } else {
        text.to_owned()
    }
}

/// Color the leading `error:`, `warning:` or `note:` of `text`, in any letter
/// case. A `[tool]` prefix before the label is dimmed. Other text is returned
/// as it is.
#[must_use]
pub fn label(text: &str, color: bool) -> String {
    if !color {
        return text.to_owned();
    }
    let (tag, rest) = match text.find("] ") {
        Some(end) if text.starts_with('[') => text.split_at(end + 1),
        _ => ("", text),
    };
    let (gap, rest) = rest.split_at(rest.len() - rest.trim_start_matches(' ').len());
    let mut out = if tag.is_empty() {
        String::new()
    } else {
        dim(tag, true)
    };
    out.push_str(gap);
    for (name, style) in [("error:", ERROR), ("warning:", WARNING), ("note:", NOTE)] {
        if let Some(head) = rest.get(..name.len())
            && head.eq_ignore_ascii_case(name)
        {
            out.push_str(&paint(style, head));
            out.push_str(&rest[name.len()..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

/// Color the headings of a plain-text outline: lines that start at the margin
/// and end with a colon.
#[must_use]
pub fn headings(text: &str, color: bool) -> String {
    outline(text, color, false)
}

/// [`headings`], and the name column of two-space-indented entries as well.
#[must_use]
pub fn entries(text: &str, color: bool) -> String {
    outline(text, color, true)
}

/// The text below the options of a `--help` page. Always styled: clap removes
/// the escapes when the stream takes no color.
#[must_use]
pub fn help_footer(text: &str) -> String {
    entries(text, true)
}

fn outline(text: &str, color: bool, names: bool) -> String {
    if !color {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 256);
    for line in text.split_inclusive('\n') {
        let body = line.trim_end_matches('\n');
        let end = &line[body.len()..];
        let name = body
            .strip_prefix("  ")
            .filter(|_| names)
            .map_or(0, entry_name);
        if !body.starts_with(char::is_whitespace) && body.ends_with(':') {
            out.push_str(&paint(HEADING, body));
        } else if name > 0 {
            let _ = write!(
                out,
                "  {}{}",
                paint(LITERAL, &body[2..2 + name]),
                &body[2 + name..]
            );
        } else {
            out.push_str(body);
        }
        out.push_str(end);
    }
    out
}

/// Length of the name that starts an entry line: an environment variable, or
/// whatever stands before a column gap. Zero for prose and deeper indents.
fn entry_name(entry: &str) -> usize {
    if entry.starts_with(' ') {
        return 0;
    }
    let word = entry.split(' ').next().unwrap_or_default();
    let is_variable = word.contains('_')
        && word
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    if is_variable {
        word.len()
    } else {
        entry.find("  ").unwrap_or(0)
    }
}

/// End a binary the way returning the error from `main` would: the same text,
/// with its label colored, and the same exit status.
pub fn exit_code(result: anyhow::Result<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            crate::cli_notice!("Error: {err:?}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[path = "style_tests.rs"]
mod tests;
