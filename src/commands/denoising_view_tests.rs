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

//! `denoising_view` drawn into a small terminal model.

use super::super::denoising_test_terminal::{Emoji, Terminal};
use super::*;

const NARROW: Size = Size { rows: 6, cols: 10 };

/// A view and the terminal it draws to.
struct Session {
    view: DenoisingView,
    terminal: Terminal,
    size: Size,
}

impl Session {
    fn new(size: Size) -> Self {
        Self::after(size, "")
    }

    fn after(size: Size, before: &str) -> Self {
        Self::on(Terminal::new(size.rows, size.cols), size, before)
    }

    fn on(mut terminal: Terminal, size: Size, before: &str) -> Self {
        terminal.feed(&before.replace('\n', "\r\n"));
        Self {
            view: DenoisingView::new(true, size, before),
            terminal,
            size,
        }
    }

    fn step(&mut self, committed: &str, open: &str) {
        if let Some(frame) = self.view.frame(committed, open, true, self.size) {
            self.terminal.feed(&frame);
        }
        assert!(self.terminal.is_restored());
    }

    fn resize(&mut self, rows: usize, cols: usize) {
        self.size = Size { rows, cols };
        self.terminal.resize(rows, cols);
    }

    fn finish(&mut self, committed: &str, own_line: bool) {
        let frame = self.view.finish(committed, own_line, self.size);
        self.terminal.feed(&frame);
        assert!(self.terminal.is_restored());
    }
}

/// The terminal after `text` was printed without a view.
fn printed(size: Size, text: &str) -> Terminal {
    printed_on(Terminal::new(size.rows, size.cols), text)
}

fn printed_on(mut terminal: Terminal, text: &str) -> Terminal {
    terminal.feed(&text.replace('\n', "\r\n"));
    terminal
}

#[test]
fn a_block_is_replaced_in_place_and_wraps() {
    let mut session = Session::new(NARROW);
    session.step("", "one two three four");
    assert_eq!(session.terminal.all_rows(), ["one two th", "ree four"]);
    session.step("", "one 222 three");
    assert_eq!(session.terminal.all_rows(), ["one 222 th", "ree"]);
    session.step("one 222 ", "3");
    assert_eq!(session.terminal.all_rows(), ["one 222 3"]);
    session.finish("done\n", false);
    assert_eq!(session.terminal.all_rows(), ["one 222 do", "ne", ""]);
    assert_eq!(session.terminal.cursor(), (2, 0));
}

#[test]
fn double_width_text_wraps_whole() {
    let mut session = Session::new(NARROW);
    // The fifth syllable does not fit into the one column left.
    session.step("", "x가나다라마바");
    assert_eq!(session.terminal.all_rows(), ["x가나다라", "마바"]);
    session.step("x가나다라", "사");
    assert_eq!(session.terminal.all_rows(), ["x가나다라", "사"]);
    session.step("", "아자");
    assert_eq!(session.terminal.all_rows(), ["x가나다라", "아자"]);
    session.step("마", "");
    session.finish("", false);
    assert_eq!(session.terminal.all_rows(), ["x가나다라", "마"]);
}

/// The next piece of text can still join the last final character.
#[test]
fn a_character_is_never_cut_between_final_and_open_text() {
    let family = "👨\u{200d}👩\u{200d}👧";
    let mut session = Session::new(NARROW);
    session.step("a👨", "\u{200d}👩");
    assert_eq!(session.terminal.all_rows(), ["a👨\u{200d}👩"]);
    session.step("\u{200d}👩\u{200d}👧e", "\u{301}!");
    assert_eq!(session.terminal.all_rows(), [format!("a{family}e\u{301}!")]);
    session.step("", "?");
    assert_eq!(session.terminal.all_rows(), [format!("a{family}e?")]);
    session.finish("\u{301}", false);
    assert_eq!(session.terminal.all_rows(), [format!("a{family}e\u{301}")]);
}

#[test]
fn a_block_taller_than_the_window_leaves_nothing_provisional_behind() {
    let size = Size { rows: 4, cols: 10 };
    let mut session = Session::new(size);
    session.step("start\n", &"draft\n".repeat(20));
    assert_eq!(session.terminal.all_rows(), ["start", "draft", "draft"]);
    session.step("", &"other\n".repeat(20));
    assert_eq!(session.terminal.all_rows(), ["start", "other", "other"]);
    // The block does not start on the first row of the window.
    assert!(session.terminal.scrolled_away().is_empty());
    let last: String = (0..20).map(|n| format!("line {n}\n")).collect();
    session.step(&last, "");
    session.finish("", false);
    let want = printed(size, &format!("start\n{last}"));
    assert_eq!(session.terminal.all_rows(), want.all_rows());
}

#[test]
fn shrinking_text_leaves_no_old_rows() {
    let mut session = Session::new(NARROW);
    session.step("> ", "a long block of several rows");
    session.step("", "short");
    assert_eq!(session.terminal.all_rows(), ["> short"]);
    session.step("", "");
    assert_eq!(session.terminal.all_rows(), [">"]);
    session.step("", "\n\nx");
    session.step("", "y");
    assert_eq!(session.terminal.all_rows(), ["> y"]);
}

#[test]
fn a_resize_leaves_no_old_rows() {
    let mut session = Session::new(NARROW);
    session.step("final text ", "of a block that is open");
    for (rows, cols) in [(12, 8), (12, 30), (5, 30), (12, 9), (12, 60), (6, 23)] {
        session.resize(rows, cols);
        session.step("", &format!("at {cols}"));
        let want = printed(session.size, &format!("final text at {cols}"));
        assert_eq!(session.terminal.all_rows(), want.all_rows(), "{cols}");
        session.step("", "of a block that is open");
    }
    session.resize(12, 9);
    session.finish("is done", true);
    assert_eq!(session.terminal.text(), "final text is done");
    assert_eq!(session.terminal.cursor().1, 0);
}

#[test]
fn control_characters_are_shown_and_not_sent() {
    let mut session = Session::new(Size { rows: 6, cols: 40 });
    // The terminal model panics on any sequence the view does not use.
    let hostile = "\x1b]0;title\x07\x1b[2J\x08\x7f\u{9b}5m\r!";
    let shown = "␛]0;title␇␛[2J␈␡\u{FFFD}5m␍!";
    session.step("", hostile);
    assert_eq!(session.terminal.all_rows(), [shown]);
    session.step(hostile, "");
    session.finish("", false);
    assert_eq!(session.terminal.all_rows(), [shown]);
    assert_eq!(session.terminal.cursor(), (0, shown.width()));
}

#[test]
fn a_tab_goes_to_the_next_stop() {
    let mut session = Session::new(Size { rows: 6, cols: 20 });
    session.step("a\tb", "\tc\td");
    assert_eq!(session.terminal.all_rows(), ["a       b       c", "d"]);
    session.step("\r\nx", "");
    assert_eq!(session.terminal.all_rows(), ["a       b", "x"]);
}

#[test]
fn only_changed_characters_are_marked() {
    let mut session = Session::new(Size { rows: 6, cols: 60 });
    session.step("", "the cat sat");
    assert_eq!(session.terminal.marked(), "thecatsat");
    session.step("", "the dog sat");
    assert_eq!(session.terminal.marked(), "dog");
    // An insertion does not mark what it moved.
    session.step("", "the big dog sat");
    assert_eq!(session.terminal.marked(), "big");
    session.step("", "the big dogs sat");
    assert_eq!(session.terminal.marked(), "s");
    assert!(session.terminal.any_color());
    // Final text is in the normal style, and a new frame without a new
    // snapshot keeps the marks of the rest.
    let frame = session
        .view
        .frame("the", " big dogs sat", false, session.size);
    session.terminal.feed(&frame.expect("a frame"));
    assert_eq!(session.terminal.marked(), "s");
    session.step(" big dogs", " sat");
    assert_eq!(session.terminal.marked(), "");
    session.step("", " 앉았다");
    assert_eq!(session.terminal.marked(), "앉았다");
    // The last final character is redrawn, but not marked.
    session.step(" stood", " up");
    assert_eq!(session.terminal.marked(), "up");
}

#[test]
fn a_very_different_long_block_is_marked_whole() {
    let before: Vec<String> = (0..600).flat_map(|n| [n.to_string(), " ".into()]).collect();
    let after: Vec<String> = (600..1200)
        .flat_map(|n| [n.to_string(), " ".into()])
        .collect();
    let after: Vec<&str> = after.iter().map(String::as_str).collect();
    let marks = changed(&before, &after);
    assert!(
        marks
            .iter()
            .zip(&after)
            .all(|(&mark, &c)| mark == (c != " "))
    );
}

#[test]
fn without_color_changes_are_still_underlined() {
    let mut view = DenoisingView::new(false, NARROW, "");
    let mut terminal = Terminal::new(NARROW.rows, NARROW.cols);
    terminal.feed(&view.frame("", "new", true, NARROW).expect("a frame"));
    assert_eq!(terminal.marked(), "new");
    assert!(!terminal.any_color());
}

#[test]
fn an_unchanged_state_draws_nothing() {
    let mut view = DenoisingView::new(true, NARROW, "");
    assert!(view.frame("", "same", true, NARROW).is_some());
    // The marks go away once, then there is nothing left to do.
    assert!(view.frame("", "same", true, NARROW).is_some());
    assert_eq!(view.frame("", "same", true, NARROW), None);
    let wider = Size { rows: 6, cols: 20 };
    assert!(view.frame("", "same", true, wider).is_some());
}

/// The answer to a raw prompt goes on in the prompt's last line.
#[test]
fn a_block_starts_where_the_prompt_ended() {
    for prompt in ["Once upon", "Once upon ", "a line\nOnce upon a time"] {
        for answer in ["abc", "\nabc"] {
            let mut session = Session::after(NARROW, prompt);
            session.step("", "xx yy zz");
            session.step("", "ab");
            session.step(answer, " d");
            session.finish(" e", true);
            let want = printed(NARROW, &format!("{prompt}{answer} e\n"));
            assert_eq!(session.terminal.all_rows(), want.all_rows(), "{prompt:?}");
        }
    }
}

/// Terminals disagree about the width of these. The final text is neither cut
/// nor padded, and the block still takes the rows it was given.
#[test]
fn the_final_text_survives_emoji_of_another_width() {
    let text = "👨\u{200d}💻 ok 👍🏽 no";
    for emoji in [Emoji::Whole, Emoji::Split, Emoji::Widened] {
        let terminal = || Terminal::new(NARROW.rows, NARROW.cols).drawing_emoji(emoji);
        let mut session = Session::on(terminal(), NARROW, "");
        session.step("", "👩\u{200d}🚀👩\u{200d}🚀👩\u{200d}🚀 a draft");
        session.step(text, "👩\u{200d}🚀👩\u{200d}🚀 b");
        session.step("", "c");
        session.finish(" end", false);
        let want = printed_on(terminal(), &format!("{text} end"));
        assert_eq!(session.terminal.all_rows(), want.all_rows(), "{emoji:?}");
        assert_eq!(session.terminal.cursor(), want.cursor(), "{emoji:?}");
    }
}

/// The terminal echoes keys at the cursor, `^C` before the signal comes.
#[test]
fn typed_keys_leave_no_trace() {
    // The line is the last one of the window, where a line feed scrolls.
    let before = "above\n".repeat(NARROW.rows);
    for line in [
        "",
        "12345678",
        "123456789",
        "1234567890",
        "12345678901",
        "1\n",
    ] {
        for typed in ["^C", "abc", "^[[A\r\n"] {
            for ends in [false, true] {
                let final_text = format!("{before}{line}");
                let mut session = Session::new(NARROW);
                session.step(&final_text, "open");
                session.terminal.feed(typed);
                if !ends {
                    session.step("", "changed");
                    let want = printed(NARROW, &format!("{final_text}changed"));
                    assert_eq!(session.terminal.all_rows(), want.all_rows(), "{typed:?}");
                }
                session.finish("", true);
                let want = printed(NARROW, &final_text).text();
                assert_eq!(session.terminal.text(), want, "{typed:?}");
                assert_eq!(session.terminal.cursor().1, 0, "{line:?}");
            }
        }
    }
}

/// Ctrl+C makes the terminal drop output, here the end of a frame.
#[test]
fn a_frame_that_was_cut_is_cleaned_up() {
    let mut session = Session::new(NARROW);
    session.step("final ", "open");
    let frame = session.view.frame("", "a longer draft", true, NARROW);
    let frame = frame.expect("a frame");
    session
        .terminal
        .feed(&frame[..frame.find("draft").expect("drawn")]);
    assert!(!session.terminal.is_restored());
    session.finish("text", true);
    assert_eq!(session.terminal.all_rows(), ["final text", ""]);
}

#[test]
fn a_run_goes_on_below_what_the_shell_wrote() {
    let mut session = Session::new(NARROW);
    session.step("one\n", "two");
    // Ctrl+Z, then `fg`.
    session.finish("", true);
    session.terminal.feed("shell\r\n");
    // The block is shown again without waiting for a new snapshot.
    let frame = session.view.frame("", "two", false, NARROW);
    session.terminal.feed(&frame.expect("a frame"));
    assert_eq!(session.terminal.all_rows(), ["one", "shell", "two"]);
    session.finish("three", false);
    assert_eq!(session.terminal.all_rows(), ["one", "shell", "three"]);
}

#[test]
fn a_message_in_between_is_not_erased() {
    let mut session = Session::new(NARROW);
    session.step("one", " two");
    session.terminal.feed("\r\npanicked\r\n");
    session.view.displaced();
    session.finish(" three", true);
    let rows = session.terminal.all_rows();
    assert_eq!(rows[1..], ["panicked", "e three", ""]);
}

#[test]
fn a_tiny_window_shows_only_final_text() {
    let mut session = Session::new(Size { rows: 3, cols: 4 });
    session.step("abcdef", "draft");
    assert_eq!(session.terminal.all_rows(), ["abcd", "e"]);
    session.finish("g", false);
    assert_eq!(session.terminal.all_rows(), ["abcd", "efg"]);
}

/// One row has none for the block: a frame would scroll the window each time.
#[test]
fn a_window_of_one_row_shows_only_final_text() {
    let size = Size { rows: 1, cols: 10 };
    let mut session = Session::new(size);
    for draft in ["one", "two", "three"] {
        session.step("ab", draft);
    }
    session.finish("c", false);
    assert_eq!(session.terminal.all_rows(), ["abababc"]);
    // A window that shrinks to it loses the block.
    let mut session = Session::new(NARROW);
    session.step("ab", "draft");
    session.resize(1, 10);
    session.step("cd", "draft");
    session.finish("e", false);
    assert_eq!(session.terminal.all_rows(), ["abcde"]);
}

/// A model that repeats itself may never end the line. The time of a frame
/// must not depend on how long the line is, nor on characters without width.
#[test]
fn a_line_without_an_end_stays_cheap() {
    let size = Size {
        rows: 24,
        cols: 120,
    };
    let start = std::time::Instant::now();
    for text in ["\t", "\u{200b}", "word "] {
        let mut view = DenoisingView::new(true, size, "");
        // No region can start in the last column.
        view.frame(&"x".repeat(119), "", true, size);
        for _ in 0..40 {
            view.frame(&text.repeat(500), "draft", true, size);
        }
        view.finish(&text.repeat(20_000), false, size);
    }
    let took = start.elapsed();
    assert!(took.as_secs() < 5, "{took:?}");
}

/// Random blocks and commits, half of the runs with resizes and the others on
/// terminals that draw emoji in different ways. Whatever happened, the
/// terminal ends up as if the final text had been printed at once.
#[test]
fn random_runs_end_like_plain_output() {
    const PIECES: [&str; 16] = [
        "a",
        "word ",
        "가",
        "한국어 ",
        "漢字",
        "👨\u{200d}👩\u{200d}👧",
        "e\u{301}",
        "\u{302}",
        "\n",
        "\n\n",
        " ",
        "0123456789",
        "🇰🇷",
        "\u{200d}",
        "👍🏽",
        "⚠\u{fe0f}",
    ];
    let mut state = 1u64;
    let mut random = |below: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize % below
    };
    for run in 0..3000 {
        let resizes = run % 2 == 1;
        let size = Size {
            rows: 2 + random(8),
            cols: 8 + random(16),
        };
        let terminal = |size: Size| {
            let emoji = match run % 8 {
                2 => Emoji::Split,
                6 => Emoji::Widened,
                _ => Emoji::Whole,
            };
            Terminal::new(size.rows, size.cols).drawing_emoji(emoji)
        };
        let mut session = Session::on(terminal(size), size, "");
        let mut all = String::new();
        for _ in 0..1 + random(12) {
            let mut text = |pieces: usize| -> String {
                (0..random(pieces))
                    .map(|_| PIECES[random(PIECES.len())])
                    .collect()
            };
            let (committed, open) = (text(6), text(if resizes { 4 } else { 30 }));
            all.push_str(&committed);
            session.step(&committed, &open);
            if resizes {
                session.resize(40, 8 + random(30));
            } else {
                let plain = printed_on(terminal(size), &all);
                let gone = session.terminal.scrolled_away();
                let rows = plain.all_rows();
                assert!(gone.len() <= rows.len(), "run {run}");
                // The last final character may still be in the region.
                for (row, want) in gone.iter().zip(&rows) {
                    assert_eq!(row, want, "run {run}: {all:?} + {open:?}");
                }
            }
        }
        session.finish("", false);
        if resizes {
            let want = printed_on(terminal(session.size), &all).text();
            assert_eq!(session.terminal.text(), want, "run {run}: {all:?}");
        } else {
            let want = printed_on(terminal(size), &all);
            assert_eq!(
                session.terminal.all_rows(),
                want.all_rows(),
                "run {run}: {all:?}"
            );
            assert_eq!(
                session.terminal.cursor(),
                want.cursor(),
                "run {run}: {all:?}"
            );
        }
    }
}
