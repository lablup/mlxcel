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

//! Capture of what a test logs, for tests that assert on it.
//!
//! `tracing` caches for each log call whether any subscriber is interested.
//! While only one subscriber is registered in the process, `tracing-core` does
//! not ask that one: it asks the default subscriber of the thread that reaches
//! the call first. If that is another test's thread, which has none, the call
//! is cached as "never" and the capturing thread does not see its own event
//! either. The failure is rare and needs tests on several threads (issue
//! #4404).
//!
//! [`LogCapture::new`] therefore keeps a second subscriber registered for the
//! life of the process. With two of them `tracing-core` asks every registered
//! subscriber, whichever thread gets there first, and the capture is one. The
//! second one is a [`NoSubscriber`]: it takes no event and is never the default
//! of any thread. It gives no level hint, so the maximum level of the process
//! rises to TRACE; what a capture takes is still up to its own filter.
//!
//! Used by: the decision worker and route tests, the OpenXLA image and audio
//! preprocessor tests, the panic report tests, the incremental tool-call
//! streamer tests, and the scheduler's quantized-snapshot tests.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock};

use tracing::Dispatch;
use tracing::subscriber::{DefaultGuard, NoSubscriber};

static SECOND_SUBSCRIBER: OnceLock<Dispatch> = OnceLock::new();

thread_local! {
    /// Holds the default set by [`LogCapture::attach_current_thread`] until
    /// the thread ends.
    static ATTACHED: RefCell<Option<DefaultGuard>> = const { RefCell::new(None) };
}

#[derive(Clone, Default)]
struct LogBuffer(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("log buffer").extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The log lines, at INFO and above, of the threads and closures it is
/// attached to. Clones share one buffer.
#[derive(Clone)]
pub(crate) struct LogCapture {
    buffer: LogBuffer,
    dispatch: Dispatch,
}

impl LogCapture {
    pub(crate) fn new() -> Self {
        SECOND_SUBSCRIBER.get_or_init(|| Dispatch::new(NoSubscriber::default()));
        let buffer = LogBuffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        Self {
            buffer,
            dispatch: Dispatch::new(subscriber),
        }
    }

    /// Run `f` with what it logs on this thread captured.
    pub(crate) fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        tracing::dispatcher::with_default(&self.dispatch, f)
    }

    /// Capture what the calling thread logs from here until it ends. For a
    /// worker thread the test does not run itself, called from a closure the
    /// worker runs, such as its loader.
    pub(crate) fn attach_current_thread(&self) {
        let guard = tracing::dispatcher::set_default(&self.dispatch);
        ATTACHED.with(|attached| {
            let previous = attached.borrow_mut().replace(guard);
            assert!(previous.is_none(), "this thread is already captured");
        });
    }

    /// Everything captured so far.
    pub(crate) fn text(&self) -> String {
        let bytes = self.buffer.0.lock().expect("log buffer").clone();
        String::from_utf8(bytes).expect("UTF-8 log")
    }

    /// Assert that the capture holds one line, an error that contains `text`.
    #[track_caller]
    pub(crate) fn assert_one_error_line(&self, text: &str) {
        let log = self.text();
        assert_eq!(log.lines().count(), 1, "{log}");
        assert!(log.contains("ERROR") && log.contains(text), "{log}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Another thread without a subscriber reaches the log call first, while
    /// the capture is active. The capturing thread still sees its own event.
    #[test]
    fn a_call_first_reached_by_an_uncaptured_thread_is_still_captured() {
        fn log_once() {
            tracing::warn!("event behind a shared callsite");
        }
        let capture = LogCapture::new();
        capture.run(|| {
            std::thread::spawn(log_once).join().expect("thread joins");
            log_once();
        });
        let log = capture.text();
        assert_eq!(
            log.matches("event behind a shared callsite").count(),
            1,
            "{log}"
        );
    }

    /// An attached thread is captured, and its neighbours are not.
    #[test]
    fn an_attached_thread_is_captured_until_it_ends() {
        let capture = LogCapture::new();
        let attached = capture.clone();
        std::thread::spawn(move || {
            tracing::info!("before attaching");
            attached.attach_current_thread();
            tracing::info!("after attaching");
        })
        .join()
        .expect("thread joins");
        tracing::info!("on the test thread");
        let log = capture.text();
        assert_eq!(log.lines().count(), 1, "{log}");
        assert!(log.contains("after attaching"), "{log}");
    }
}
