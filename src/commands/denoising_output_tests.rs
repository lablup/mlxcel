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

//! `--diffusing` from token ids to bytes, without a model: what is written
//! when stdout can and cannot be redrawn, how a run ends, and which runs say
//! that the flag has no effect.

use std::sync::atomic::{AtomicBool, Ordering};

use super::super::denoising_test_terminal::Terminal;
use super::super::generate_nld::tests::parse;
use super::*;

const SIZE: Size = Size { rows: 8, cols: 20 };
const END_OF_FRAME: &str = "\x1b[?2026l";

/// Collects output that is still wanted after the writer is gone.
#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl Write for Captured {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        lock(&self.0).extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Captured {
    fn text(&self) -> String {
        String::from_utf8(lock(&self.0).clone()).expect("whole characters")
    }

    fn terminal(&self) -> Terminal {
        let mut terminal = Terminal::new(SIZE.rows, SIZE.cols);
        terminal.feed(&self.text());
        terminal
    }

    fn wait_for(&self, text: &str) {
        let give_up = Instant::now() + Duration::from_secs(20);
        while !self.text().contains(text) {
            assert!(Instant::now() < give_up, "{:?}", self.text());
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

fn interrupt(display: &Display) {
    close_on_interrupt(&Arc::downgrade(&display.shared));
}

fn display(out: Box<dyn Write + Send>) -> Display {
    let view = DenoisingView::new(true, SIZE, "");
    Display::start(view, || Some(SIZE), out)
}

/// A tokenizer whose ids are bytes.
fn byte_tokenizer() -> MlxcelTokenizer {
    let vocab: serde_json::Map<String, serde_json::Value> = (0..256)
        .map(|byte| (format!("<0x{byte:02X}>"), byte.into()))
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "decoder": {"type": "ByteFallback"},
        "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": []},
    });
    let tokenizer = tokenizers::Tokenizer::from_bytes(json.to_string()).expect("a tokenizer");
    MlxcelTokenizer::HuggingFace(tokenizer)
}

fn ids(text: &str) -> Vec<i32> {
    text.bytes().map(i32::from).collect()
}

const BLOCKS: [&str; 3] = ["첫 블록, first", " 둘째 👩\u{200d}👧\n", "tail \u{1b}[31m"];

/// Decode [`BLOCKS`] as an engine does. Returns the final text.
fn decode(output: BlockOutput<'_>) -> String {
    let mut committed = Vec::new();
    for block in BLOCKS {
        for provisional in ["???", "", block] {
            if output.wants_snapshots() {
                let mut snapshot = committed.clone();
                snapshot.extend(ids(provisional));
                output.on_snapshot(&snapshot);
            }
        }
        for id in ids(block) {
            committed.push(id);
            output.on_token(id);
        }
    }
    // An answer cut inside a character ends with a replacement one.
    output.on_token(0xEA);
    output.flush();
    output.finish();
    BLOCKS.concat() + "\u{FFFD}"
}

fn run_with(sink: Sink, tokenizer: &MlxcelTokenizer) -> String {
    decode(BlockOutput::new(tokenizer, &ids("? "), sink))
}

fn choose(
    diffusion: &DiffusionCliOptions,
    is_terminal: bool,
    term: Option<&str>,
    out: &Captured,
) -> Sink {
    let out = Box::new(out.clone());
    choose_sink(diffusion, is_terminal, term, || Some(SIZE), "", out)
}

#[test]
fn output_that_cannot_be_redrawn_is_the_same_with_and_without_the_flag() {
    let tokenizer = byte_tokenizer();
    let model = Path::new("m");
    let mut outputs = Vec::new();
    for flags in [&[][..], &["--diffusing"][..]] {
        let diffusion = parse(model, flags).generation.diffusion;
        for (is_terminal, term) in [
            (false, Some("xterm-256color")),
            (false, None),
            (true, Some("dumb")),
            (true, Some("")),
        ] {
            let captured = Captured::default();
            let sink = choose(&diffusion, is_terminal, term, &captured);
            assert!(matches!(sink, Sink::Append(_)));
            let text = run_with(sink, &tokenizer);
            assert_eq!(captured.text(), text);
            outputs.push(captured.text());
        }
    }
    assert_eq!(outputs.len(), 8);
    outputs.dedup();
    assert_eq!(outputs.len(), 1);

    // On a terminal the flag alone decides.
    for (flags, redraws) in [(&[][..], false), (&["--diffusing"][..], true)] {
        let diffusion = parse(model, flags).generation.diffusion;
        let sink = choose(&diffusion, true, Some("xterm"), &Captured::default());
        assert_eq!(matches!(sink, Sink::Redraw(_)), redraws);
    }
}

#[test]
fn a_redrawn_run_ends_with_the_final_text() {
    let tokenizer = byte_tokenizer();
    let captured = Captured::default();
    let sink = Sink::Redraw(display(Box::new(captured.clone())));
    let text = run_with(sink, &tokenizer).replace('\u{1b}', "␛");
    let mut plain = Terminal::new(SIZE.rows, SIZE.cols);
    plain.feed(&text.replace('\n', "\r\n"));
    let terminal = captured.terminal();
    assert_eq!(terminal.all_rows(), plain.all_rows());
    assert_eq!(terminal.cursor(), plain.cursor());
    assert!(terminal.is_restored());
    assert!(!captured.text().contains("\x1b[31m"));
}

#[test]
fn a_preview_leaves_out_an_incomplete_character() {
    let tokenizer = byte_tokenizer();
    let mut state = StreamingDecodeState::new(&tokenizer, &ids("? "));
    for id in ids("가") {
        state.on_token(id, &tokenizer);
    }
    let mut snapshot = ids("가나다");
    assert_eq!(state.provisional_text(&snapshot, &tokenizer), "나다");
    snapshot.pop();
    let cut = state.provisional_text(&snapshot, &tokenizer);
    assert!(!cut.ends_with('\u{FFFD}'), "{cut:?}");
    // The preview committed nothing.
    assert_eq!(state.provisional_text(&ids("가b"), &tokenizer), "b");
}

#[test]
fn no_color_counts_only_when_it_is_not_empty() {
    assert!(wants_color(None));
    assert!(wants_color(Some(OsStr::new(""))));
    for value in ["1", "0"] {
        assert!(!wants_color(Some(OsStr::new(value))), "{value}");
    }
}

#[test]
fn frames_are_drawn_at_most_once_per_interval() {
    let captured = Captured::default();
    let display = display(Box::new(captured.clone()));
    let start = Instant::now();
    let mut snapshots = 0;
    while start.elapsed() < FRAME_INTERVAL * 6 {
        display.show(&format!("snapshot {snapshots}"));
        snapshots += 1;
        std::thread::sleep(Duration::from_millis(1));
    }
    captured.wait_for(END_OF_FRAME);
    let frames = captured.text().matches("\x1b[?2026h").count() as u128;
    // One at once, then one for each interval that has passed.
    let limit = start.elapsed().as_nanos() / FRAME_INTERVAL.as_nanos() + 1;
    assert!(
        frames <= limit,
        "{frames} frames for {snapshots} snapshots, at most {limit} are due"
    );
}

#[test]
fn text_that_becomes_final_leaves_the_open_block() {
    let display = display(Box::new(Captured::default()));
    let open = || lock(&display.shared.pending).open.clone();
    display.show("one two");
    display.commit("one ");
    assert_eq!(open(), "two");
    // Not what the block showed, so the rest of it is out of date.
    display.commit("three");
    assert_eq!(open(), "");
}

#[test]
fn an_error_or_an_interrupt_restores_the_terminal() {
    for interrupted in [false, true] {
        let captured = Captured::default();
        let display = display(Box::new(captured.clone()));
        display.commit("final");
        display.show(" and an open block");
        captured.wait_for("open");
        display.commit(" and");
        if interrupted {
            interrupt(&display);
        }
        let shared = display.shared.clone();
        if interrupted {
            // Nothing is drawn after the signal.
            let before = captured.text();
            display.show("late");
            std::thread::sleep(FRAME_INTERVAL * 2);
            drop(display);
            assert_eq!(captured.text(), before);
        } else {
            drop(display);
        }
        assert!(lock(&shared.screen).closed);
        let terminal = captured.terminal();
        assert_eq!(terminal.all_rows(), ["final and", ""]);
        assert_eq!(terminal.cursor(), (1, 0));
        assert!(terminal.is_restored());
        assert!(!captured.text().contains("?25"), "the cursor is not hidden");
    }
}

#[test]
fn a_panic_while_generating_restores_the_terminal() {
    let captured = Captured::default();
    let out = captured.clone();
    let result = std::thread::spawn(move || {
        let display = display(Box::new(out.clone()));
        display.commit("final");
        display.show(" open");
        out.wait_for("open");
        // Stands in for the panic message, which is not captured.
        let _ = out.clone().write_all(b"\r\nmessage\r\n");
        panic!("expected by the test");
    })
    .join();
    assert!(result.is_err());
    let terminal = captured.terminal();
    assert_eq!(terminal.all_rows(), ["final open", "message", "l", ""]);
    assert!(terminal.is_restored());
}

#[test]
#[cfg(unix)]
fn ctrl_z_takes_the_open_block_off_the_screen_until_the_run_goes_on() {
    let captured = Captured::default();
    let display = display(Box::new(captured.clone()));
    display.commit("final");
    display.show(" open");
    captured.wait_for("open");
    display.shared.clone().suspend(|| {
        assert_eq!(captured.terminal().all_rows(), ["final", ""]);
        display.show(" later");
        std::thread::sleep(FRAME_INTERVAL * 2);
        assert!(!captured.text().contains("later"), "drawn while stopped");
        let _ = captured.clone().write_all(b"shell\r\n");
    });
    captured.wait_for("later");
    display.commit(" text");
    display.finish();
    let rows = captured.terminal().all_rows();
    assert_eq!(rows, ["final", "shell", " text"]);
}

/// After `bg` the cursor and the rows below it belong to the shell.
#[test]
#[cfg(unix)]
fn in_the_background_only_final_text_is_added() {
    static AWAY: AtomicBool = AtomicBool::new(false);
    let size = || (!AWAY.load(Ordering::Acquire)).then_some(SIZE);
    let captured = Captured::default();
    let view = DenoisingView::new(true, SIZE, "");
    let display = Display::start(view, size, Box::new(captured.clone()));
    display.commit("final");
    display.show(" open");
    captured.wait_for("open");
    display.shared.clone().suspend(|| {
        AWAY.store(true, Ordering::Release);
        let _ = captured.clone().write_all(b"$ bg\r\n$ ");
    });
    display.show("draft");
    display.commit("more");
    captured.wait_for("more");
    display.show("draft");
    display.commit(" text");
    captured.wait_for(" text");
    let text = captured.text();
    let background = &text[text.find("$ bg").expect("stopped")..];
    assert!(!background.contains("draft"), "{background:?}");
    for moves in ["\x1b7", "\x1b8", "\x1b[J", "\x1bD"] {
        assert!(!background.contains(moves), "{background:?}");
    }
    let _ = captured.clone().write_all(b"\r\n$ fg\r\n");
    AWAY.store(false, Ordering::Release);
    display.show("draft");
    captured.wait_for("draft");
    display.commit("\nend");
    display.finish();
    let rows = captured.terminal().all_rows();
    assert_eq!(rows, ["final", "$ bg", "$ more text", "$ fg", "", "end"]);
}

/// SIGINT is ignored in the background jobs of a script, for example.
#[test]
#[cfg(unix)]
fn a_signal_that_is_ignored_stays_ignored() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let _inside = runtime.enter();
    // One that nothing else in this process uses.
    let number = libc::SIGUSR2;
    // SAFETY: neither disposition runs any code.
    unsafe { libc::signal(number, libc::SIG_IGN) };
    assert!(Listener::new(number).expect("a signal").0.is_none());
    // SAFETY: as above.
    let before = unsafe { libc::signal(number, libc::SIG_DFL) };
    assert_eq!(before, libc::SIG_IGN);
    assert!(Listener::new(number).expect("a signal").0.is_some());
}

/// A terminal that takes no output, as after Ctrl+S.
struct Stuck(Arc<AtomicBool>, Captured);

impl Write for Stuck {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        while self.0.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.1.write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_stuck_terminal_delays_neither_the_model_nor_an_interrupt() {
    let stuck = Arc::new(AtomicBool::new(true));
    let captured = Captured::default();
    let display = display(Box::new(Stuck(stuck.clone(), captured.clone())));
    // These would not return if they waited for the terminal.
    for n in 0..1000 {
        display.show(&format!("snapshot {n}"));
    }
    display.commit("done");
    while display.shared.screen.try_lock().is_ok() {
        std::thread::sleep(Duration::from_millis(1));
    }
    interrupt(&display);
    stuck.store(false, Ordering::Release);
    display.finish();
    assert_eq!(captured.terminal().text(), "done");
    let frames = captured.text().matches("\x1b[?2026h").count();
    assert!(frames < 100, "{frames} frames for 1000 snapshots");
}

/// Here the interrupt itself is the first to write to the stuck terminal.
#[test]
fn a_stuck_terminal_does_not_delay_an_interrupt_between_frames() {
    let stuck = Arc::new(AtomicBool::new(false));
    let captured = Captured::default();
    let display = display(Box::new(Stuck(stuck.clone(), captured.clone())));
    display.commit("final");
    captured.wait_for(END_OF_FRAME);
    stuck.store(true, Ordering::Release);
    interrupt(&display);
    stuck.store(false, Ordering::Release);
    drop(display);
    assert_eq!(captured.terminal().all_rows(), ["final", ""]);
}

#[test]
#[cfg(unix)]
fn a_stuck_terminal_does_not_keep_the_process_from_stopping() {
    let stuck = Arc::new(AtomicBool::new(true));
    let captured = Captured::default();
    let display = display(Box::new(Stuck(stuck.clone(), captured.clone())));
    display.commit("final");
    let mut stopped = false;
    display.shared.clone().suspend(|| stopped = true);
    assert!(stopped && captured.text().is_empty());
    stuck.store(false, Ordering::Release);
    display.commit(" text");
    drop(display);
    let text = captured.terminal().text().replace('\n', "");
    assert_eq!(text, "final text");
}

#[test]
fn the_flags_parse_and_the_interval_needs_the_view() {
    let model = Path::new("m");
    let plain = parse(model, &[]).generation.diffusion;
    assert!(!plain.diffusing);
    assert_eq!(plain.diffusing_interval.get(), 1);
    let set = parse(model, &["--diffusing", "--diffusing-interval", "3"]);
    assert!(set.generation.diffusion.diffusing);
    assert_eq!(set.generation.diffusion.diffusing_interval.get(), 3);
    for (flags, message) in [
        (&["--diffusing-interval", "3"][..], "--diffusing"),
        (
            &["--diffusing", "--diffusing-interval", "0"][..],
            "invalid value '0'",
        ),
    ] {
        let argv = ["mlxcel", "generate", "-m", "m", "-p", "x"];
        let argv = argv.iter().chain(flags).map(|arg| arg.to_string());
        let err =
            super::super::generate_nld::tests::try_parse(argv.collect()).expect_err("refused");
        assert!(err.contains(message), "{err}");
    }
}

#[test]
fn only_supported_models_and_modes_show_denoising() {
    for (config, mode, shows) in [
        (r#"{"model_type": "diffusion_gemma"}"#, None, true),
        (r#"{"model_type": "deepseek_v4"}"#, None, false),
        (r#"{"model_type": "deepseek_v4"}"#, Some("ar"), false),
        (r#"{"model_type": "deepseek_v4"}"#, Some("diffusion"), true),
        (
            r#"{"model_type": "deepseek_v4"}"#,
            Some("linear_speculative"),
            true,
        ),
        (
            r#"{"model_type": "nemotron_labs_diffusion"}"#,
            Some("diffusion"),
            false,
        ),
        (r#"{"model_type": "llada2_moe"}"#, None, false),
        (r#"{"model_type": "llama"}"#, None, false),
    ] {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(dir.path().join("config.json"), config).expect("config");
        let mut flags = vec!["--diffusing"];
        flags.extend(
            mode.into_iter()
                .flat_map(|mode| ["--generation-mode", mode]),
        );
        let args = parse(dir.path(), &flags);
        assert_eq!(
            shows_denoising(dir.path(), &args.generation.diffusion),
            shows,
            "{config} {mode:?}"
        );
    }
}
