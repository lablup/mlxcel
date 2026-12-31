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

//! Prints what a block-decoding model generates, and with `--diffusing` also
//! the block that is still being denoised (issue #4606).
//!
//! [`BlockOutput`] turns token ids into text for the drivers of MIR and
//! DiffusionGemma. Without `--diffusing`, or when stdout is not a terminal
//! that can be redrawn, it prints each piece of final text as it comes.
//! Otherwise it hands the text to a [`Display`], whose thread draws the newest
//! state at most every [`FRAME_INTERVAL`]. A slow terminal therefore costs
//! frames and not generation time.

use std::cell::RefCell;
use std::ffi::OsStr;
use std::io::{self, IsTerminal, Write};
use std::path::Path;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mlxcel::models::ModelType;
use mlxcel::server::model_provider::model_worker::StreamingDecodeState;
use mlxcel::tokenizer::MlxcelTokenizer;

use super::cli_turn::{SIGINT, terminate_by_signal};
use super::denoising_view::{DenoisingView, Size};
use crate::DiffusionCliOptions;

/// The shortest time between two frames.
const FRAME_INTERVAL: Duration = Duration::from_millis(33);
/// How long a signal waits for a terminal that takes no output.
const SIGNAL_PATIENCE: Duration = Duration::from_millis(300);

/// Whether `--diffusing` has something to show for this checkpoint and mode.
fn shows_denoising(model_path: &Path, diffusion: &DiffusionCliOptions) -> bool {
    match mlxcel::models::get_model_type(model_path) {
        Ok(ModelType::DiffusionGemma) => true,
        // Only a MIR checkpoint passes the validation of the two modes.
        Ok(ModelType::DeepSeekV4) => matches!(
            diffusion.generation_mode.as_deref(),
            Some("diffusion" | "linear_speculative")
        ),
        _ => false,
    }
}

/// Say once, before the model loads, that `--diffusing` has no effect.
pub(super) fn note_without_denoising(model_path: &Path, diffusion: &DiffusionCliOptions) {
    if diffusion.diffusing && !shows_denoising(model_path, diffusion) {
        note_diffusing_ignored();
    }
}

/// The notice for a run that does not get as far as choosing a decode mode.
pub(super) fn note_diffusing_ignored() {
    eprintln!(
        "Note: --diffusing has no effect on this run. It shows the denoising of one-shot prompts on DiffusionGemma, and on MIR with --generation-mode diffusion or linear_speculative."
    );
}

/// The text side of one block-decoding run.
pub(super) struct BlockOutput<'t> {
    tokenizer: &'t MlxcelTokenizer,
    decode_state: RefCell<StreamingDecodeState>,
    sink: Sink,
}

enum Sink {
    Append(RefCell<Box<dyn Write + Send>>),
    Redraw(Display),
}

impl<'t> BlockOutput<'t> {
    /// Output on stdout. `echoed` is what was printed since the last line that
    /// is known to have started in the first column.
    pub(super) fn stdout(
        diffusion: &DiffusionCliOptions,
        tokenizer: &'t MlxcelTokenizer,
        prompt_tokens: &[i32],
        echoed: &str,
    ) -> Self {
        let sink = choose_sink(
            diffusion,
            io::stdout().is_terminal(),
            std::env::var("TERM").ok().as_deref(),
            terminal_size,
            echoed,
            Box::new(io::stdout()),
        );
        if let Sink::Redraw(display) = &sink {
            display.restore_on_signals();
        }
        Self::new(tokenizer, prompt_tokens, sink)
    }

    fn new(tokenizer: &'t MlxcelTokenizer, prompt_tokens: &[i32], sink: Sink) -> Self {
        Self {
            tokenizer,
            decode_state: RefCell::new(StreamingDecodeState::new(tokenizer, prompt_tokens)),
            sink,
        }
    }

    /// Whether the engine should report snapshots of the open block.
    pub(super) fn wants_snapshots(&self) -> bool {
        matches!(self.sink, Sink::Redraw(_))
    }

    /// Take a final token. Returns the text it completed.
    pub(super) fn on_token(&self, token_id: i32) -> Option<String> {
        let text = self
            .decode_state
            .borrow_mut()
            .on_token(token_id, self.tokenizer)?;
        self.write(&text);
        Some(text)
    }

    /// Show a snapshot: the final ids followed by those of the open block.
    pub(super) fn on_snapshot(&self, snapshot: &[i32]) {
        let Sink::Redraw(display) = &self.sink else {
            return;
        };
        let text = self
            .decode_state
            .borrow_mut()
            .provisional_text(snapshot, self.tokenizer);
        display.show(&text);
    }

    /// Write out the final text that was held back as an incomplete character.
    pub(super) fn flush(&self) {
        let tail = self.decode_state.borrow_mut().flush(self.tokenizer);
        if let Some(tail) = tail {
            self.write(&tail);
        }
    }

    pub(super) fn write(&self, text: &str) {
        match &self.sink {
            Sink::Append(out) => {
                let mut out = out.borrow_mut();
                // What `print!` does.
                if let Err(err) = out.write_all(text.as_bytes()) {
                    panic!("failed printing to stdout: {err}");
                }
                let _ = out.flush();
            }
            Sink::Redraw(display) => display.commit(text),
        }
    }

    /// End a complete answer, with the cursor right after it. Dropping the
    /// output instead leaves the cursor on a line of its own.
    pub(super) fn finish(self) {
        if let Sink::Redraw(display) = self.sink {
            display.finish();
        }
    }
}

/// Redraw only with `--diffusing` on a terminal of known size that is not
/// `TERM=dumb`; append everywhere else.
fn choose_sink(
    diffusion: &DiffusionCliOptions,
    is_terminal: bool,
    term: Option<&str>,
    size_now: fn() -> Option<Size>,
    echoed: &str,
    out: Box<dyn Write + Send>,
) -> Sink {
    let redraws = diffusion.diffusing && can_redraw(is_terminal, term);
    let Some(size) = redraws.then(size_now).flatten() else {
        return Sink::Append(RefCell::new(out));
    };
    let color = wants_color(std::env::var_os("NO_COLOR").as_deref());
    let view = DenoisingView::new(color, size, echoed);
    Sink::Redraw(Display::start(view, size_now, out))
}

/// Changes are colored unless `NO_COLOR` is set to something.
fn wants_color(no_color: Option<&OsStr>) -> bool {
    no_color.is_none_or(OsStr::is_empty)
}

/// Whether stdout is a terminal that understands cursor movement.
fn can_redraw(is_terminal: bool, term: Option<&str>) -> bool {
    is_terminal
        && match term {
            Some(term) => !term.is_empty() && term != "dumb",
            // Windows consoles do not set it, and have to be told to take
            // escape sequences. This call does that.
            None => cfg!(windows) && console::Term::stdout().features().colors_supported(),
        }
}

/// The window to redraw, `None` when its size is unknown or the shell has the
/// terminal (`bg` after Ctrl+Z): the cursor and the rows below it are then not
/// ours.
fn terminal_size() -> Option<Size> {
    #[cfg(unix)]
    {
        // SAFETY: neither call has a precondition. The owner is not positive
        // when stdout is not the terminal that controls this process, or when
        // the owner is outside of this container.
        let (owner, own) = unsafe { (libc::tcgetpgrp(libc::STDOUT_FILENO), libc::getpgrp()) };
        if owner > 0 && owner != own {
            return None;
        }
    }
    let (rows, cols) = console::Term::stdout().size_checked()?;
    (rows > 0 && cols > 0).then_some(Size {
        rows: rows.into(),
        cols: cols.into(),
    })
}

/// What the next frame has to show.
#[derive(Default)]
struct Pending {
    committed: String,
    open: String,
    /// `open` is a snapshot no frame has shown yet.
    is_snapshot: bool,
    changed: bool,
    closing: bool,
}

struct Screen {
    view: DenoisingView,
    size_now: fn() -> Option<Size>,
    out: Box<dyn Write + Send>,
    /// `size_now` had no window the last time.
    away: bool,
    closed: bool,
}

/// Lock order: `screen`, then `pending`. The generating thread takes only
/// `pending`, so it never waits for the terminal.
struct Shared {
    screen: Mutex<Screen>,
    pending: Mutex<Pending>,
    wake: Condvar,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Draws the final text and the open block from a thread of its own.
struct Display {
    shared: Arc<Shared>,
    painter: Option<JoinHandle<()>>,
}

impl Display {
    fn start(
        view: DenoisingView,
        size_now: fn() -> Option<Size>,
        out: Box<dyn Write + Send>,
    ) -> Self {
        let shared = Arc::new(Shared {
            screen: Mutex::new(Screen {
                view,
                size_now,
                out,
                away: false,
                closed: false,
            }),
            pending: Mutex::new(Pending::default()),
            wake: Condvar::new(),
        });
        let painter = std::thread::Builder::new()
            .name("mlxcel-denoising".to_string())
            .spawn({
                let shared = shared.clone();
                move || shared.paint_until_closed()
            });
        // Without the thread only the final text is drawn, at the end.
        Self {
            shared,
            painter: painter.ok(),
        }
    }

    fn commit(&self, text: &str) {
        let mut pending = lock(&self.shared.pending);
        // The open block starts with the text that became final, unless the
        // model settled on something else since the last snapshot.
        pending.open = match pending.open.strip_prefix(text) {
            Some(rest) => rest.to_string(),
            None => String::new(),
        };
        pending.committed.push_str(text);
        pending.changed = true;
        self.shared.wake.notify_all();
    }

    fn show(&self, open: &str) {
        let mut pending = lock(&self.shared.pending);
        pending.open = open.to_string();
        pending.is_snapshot = true;
        pending.changed = true;
        self.shared.wake.notify_all();
    }

    fn finish(mut self) {
        self.close(false);
    }

    fn close(&mut self, own_line: bool) {
        lock(&self.shared.pending).closing = true;
        self.shared.wake.notify_all();
        if let Some(painter) = self.painter.take() {
            let _ = painter.join();
        }
        self.shared.close(own_line);
    }

    /// Put the terminal in order before SIGINT or SIGTERM ends the process
    /// and before Ctrl+Z stops it.
    fn restore_on_signals(&self) {
        let shared = Arc::downgrade(&self.shared);
        let (ready, registered) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("mlxcel-denoising-signals".to_string())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                if let Ok(runtime) = runtime {
                    let _ = runtime.block_on(watch_signals(shared, ready));
                }
            });
        if spawned.is_ok() {
            // Closed without a message when the handlers cannot be installed;
            // the signals then end the process as they always did.
            let _ = registered.recv();
        }
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        // An error or a panic left the answer unfinished.
        if std::thread::panicking() {
            // Its message is where the open block was, and ends its line.
            lock(&self.shared.screen).view.displaced();
        }
        self.close(true);
    }
}

impl Shared {
    fn paint_until_closed(&self) {
        let mut last_frame: Option<Instant> = None;
        loop {
            let mut pending = lock(&self.pending);
            while !pending.changed && !pending.closing {
                pending = self
                    .wake
                    .wait(pending)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            // Newer states replace this one until the next frame is due.
            if let Some(due) = last_frame.map(|at| at + FRAME_INTERVAL) {
                while !pending.closing {
                    let left = due.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    pending = self
                        .wake
                        .wait_timeout(pending, left)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            if pending.closing {
                return;
            }
            drop(pending);
            self.paint();
            last_frame = Some(Instant::now());
        }
    }

    fn paint(&self) {
        let mut screen = lock(&self.screen);
        if screen.closed {
            return;
        }
        let (committed, open, is_snapshot) = {
            let mut pending = lock(&self.pending);
            pending.changed = false;
            (
                std::mem::take(&mut pending.committed),
                pending.open.clone(),
                std::mem::take(&mut pending.is_snapshot),
            )
        };
        let frame = match screen.window() {
            Some(size) => screen.view.frame(&committed, &open, is_snapshot, size),
            // Only add the final text, as a run without the view does.
            None if committed.is_empty() => None,
            None => {
                let size = screen.view.size();
                Some(screen.view.finish(&committed, false, size))
            }
        };
        if let Some(frame) = frame {
            screen.write(&frame);
        }
    }

    /// Draw the final text without the open block, for good.
    fn close(&self, own_line: bool) {
        let mut screen = lock(&self.screen);
        if !std::mem::replace(&mut screen.closed, true) {
            self.remove_open_block(&mut screen, own_line);
        }
    }

    fn remove_open_block(&self, screen: &mut Screen, own_line: bool) {
        let committed = std::mem::take(&mut lock(&self.pending).committed);
        let size = screen.window().unwrap_or(screen.view.size());
        let frame = screen.view.finish(&committed, own_line, size);
        screen.write(&frame);
    }

    /// Stop the process with the terminal in order, if it takes output, and
    /// draw again when the process goes on.
    #[cfg(unix)]
    fn suspend(self: Arc<Self>, stop: impl FnOnce()) {
        let (go_on, stopped) = mpsc::channel::<()>();
        let shared = self.clone();
        briefly(move |cleared| {
            // Kept locked, so that nothing is drawn before the process stops.
            let mut screen = lock(&shared.screen);
            if !screen.closed {
                shared.remove_open_block(&mut screen, true);
            }
            let _ = cleared.send(());
            let _ = stopped.recv();
        });
        stop();
        drop(go_on);
        lock(&self.pending).changed = true;
        self.wake.notify_all();
    }
}

impl Screen {
    /// The window to redraw, if there is one now.
    fn window(&mut self) -> Option<Size> {
        let size = (self.size_now)();
        if std::mem::replace(&mut self.away, size.is_none()) != size.is_none() {
            self.view.displaced();
        }
        size
    }

    /// A terminal that is gone is no reason to stop generating.
    fn write(&mut self, frame: &str) {
        let _ = self.out.write_all(frame.as_bytes());
        let _ = self.out.flush();
    }
}

/// Run `task` on a thread until it reports, but do not wait long for a
/// terminal that takes no output.
fn briefly(task: impl FnOnce(mpsc::Sender<()>) + Send + 'static) {
    let (done, wait) = mpsc::channel();
    let _ = std::thread::Builder::new().spawn(move || task(done));
    let _ = wait.recv_timeout(SIGNAL_PATIENCE);
}

/// Close the display, if it still is there, before a signal ends the process.
fn close_on_interrupt(shared: &Weak<Shared>) {
    if let Some(shared) = shared.upgrade() {
        briefly(move |closed| {
            shared.close(true);
            let _ = closed.send(());
        });
    }
}

/// Close the display and end the process by the signal, as an unhandled one
/// does. Runs until then.
#[cfg(unix)]
async fn watch_signals(shared: Weak<Shared>, ready: mpsc::Sender<()>) -> io::Result<()> {
    let mut interrupt = Listener::new(SIGINT)?;
    let mut terminate = Listener::new(libc::SIGTERM)?;
    let mut suspend = Listener::new(libc::SIGTSTP)?;
    let _ = ready.send(());
    let suspending = Arc::new(AtomicBool::new(false));
    let number = loop {
        tokio::select! {
            () = interrupt.recv() => break SIGINT,
            () = terminate.recv() => break libc::SIGTERM,
            // One that comes before the process has stopped asks for the
            // same stop, not for another one after `fg`.
            () = suspend.recv() => if !suspending.swap(true, Ordering::AcqRel) {
                let (shared, suspending) = (shared.clone(), suspending.clone());
                // On a thread, so that Ctrl+C works meanwhile.
                let _ = std::thread::Builder::new().spawn(move || {
                    match shared.upgrade() {
                        Some(shared) => shared.suspend(stop_process),
                        None => stop_process(),
                    }
                    suspending.store(false, Ordering::Release);
                });
            },
        }
    };
    close_on_interrupt(&shared);
    terminate_by_signal(number)
}

/// Receives a signal, unless the process was started with it ignored, as a
/// script does with SIGINT for its background jobs. Then it stays ignored.
#[cfg(unix)]
struct Listener(Option<tokio::signal::unix::Signal>);

#[cfg(unix)]
impl Listener {
    fn new(number: i32) -> io::Result<Self> {
        // SAFETY: `sigaction` gets a valid pointer and changes nothing.
        let ignored = unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(number, std::ptr::null(), &mut now) == 0
                && now.sa_sigaction == libc::SIG_IGN
        };
        if ignored {
            return Ok(Self(None));
        }
        let kind = tokio::signal::unix::SignalKind::from_raw(number);
        tokio::signal::unix::signal(kind).map(|signal| Self(Some(signal)))
    }

    async fn recv(&mut self) {
        match &mut self.0 {
            Some(signal) => drop(signal.recv().await),
            None => std::future::pending().await,
        }
    }
}

/// Do what an unhandled SIGTSTP does. Returns when the process goes on.
#[cfg(unix)]
fn stop_process() {
    // SAFETY: `sigaction` gets valid pointers and puts back the handler it
    // replaced. `raise` has no preconditions.
    unsafe {
        let mut handler: libc::sigaction = std::mem::zeroed();
        let mut default: libc::sigaction = std::mem::zeroed();
        default.sa_sigaction = libc::SIG_DFL;
        libc::sigaction(libc::SIGTSTP, &default, &mut handler);
        libc::raise(libc::SIGTSTP);
        libc::sigaction(libc::SIGTSTP, &handler, std::ptr::null_mut());
    }
}

#[cfg(not(unix))]
async fn watch_signals(shared: Weak<Shared>, ready: mpsc::Sender<()>) -> io::Result<()> {
    let _ = ready.send(());
    tokio::signal::ctrl_c().await?;
    close_on_interrupt(&shared);
    terminate_by_signal(SIGINT)
}

#[cfg(test)]
#[path = "denoising_output_tests.rs"]
mod tests;
