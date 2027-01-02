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

use super::*;

fn plain(text: &str) -> String {
    anstream::adapter::strip_str(text).to_string()
}

#[test]
fn a_label_is_colored_in_any_case_and_only_at_the_start() {
    assert_eq!(
        label("error: no", true),
        format!("{ERROR}error:{ERROR:#} no")
    );
    assert_eq!(
        label("WARNING: slow", true),
        format!("{WARNING}WARNING:{WARNING:#} slow")
    );
    assert_eq!(label("Note: x", true), format!("{NOTE}Note:{NOTE:#} x"));
    for untouched in ["an error: inside", "errors", "", "é: text", "[a: b]"] {
        assert_eq!(label(untouched, true), untouched);
    }
}

#[test]
fn a_tool_prefix_is_dimmed_before_the_label() {
    assert_eq!(
        label("[mlxcel] warning: x", true),
        format!("{DIM}[mlxcel]{RESET} {WARNING}warning:{WARNING:#} x")
    );
}

#[test]
fn a_warning_inside_a_report_is_colored_and_not_dimmed() {
    let text = "Total: 3\n\nWARNING: low\n";
    let warning = format!("{WARNING}WARNING:{WARNING:#} low");
    assert_eq!(
        status(text, true),
        format!("{DIM}Total: 3{RESET}\n\n{warning}\n")
    );
    assert_eq!(labels(text, true), format!("Total: 3\n\n{warning}\n"));
}

#[test]
fn headings_and_entry_names_are_colored_and_prose_is_not() {
    let text = "Variables:\n  A_LONG_NAME What it does\n  /bye   Leave\n  Plain prose: here\n      deep  indent\n";
    let out = entries(text, true);
    assert!(out.starts_with(&format!("{HEADING}Variables:{HEADING:#}\n")));
    assert!(out.contains(&format!("  {LITERAL}A_LONG_NAME{LITERAL:#} What")));
    assert!(out.contains(&format!("  {LITERAL}/bye{LITERAL:#}   Leave")));
    assert!(out.ends_with("\n  Plain prose: here\n      deep  indent\n"));
    assert!(headings(text, true).contains("\n  A_LONG_NAME What"));
}

#[test]
fn the_text_is_the_same_with_and_without_color() {
    let text = "Error: a\n\nCaused by:\n    0: b";
    for (paint, name) in [
        (label as fn(&str, bool) -> String, "label"),
        (labels, "labels"),
        (dim, "dim"),
        (status, "status"),
        (headings, "headings"),
        (entries, "entries"),
    ] {
        assert_eq!(paint(text, false), text, "{name}");
        assert_eq!(plain(&paint(text, true)), text, "{name}");
    }
}
