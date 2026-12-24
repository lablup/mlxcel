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

use std::sync::{Arc, Mutex};

use super::*;

/// What a test panics with to show that the text stays out of an error.
pub(crate) const MARKER: &str = "internal detail [2, 4096] at src/decode.rs";

/// The `JoinError` of a blocking task that panicked with [`MARKER`].
pub(crate) async fn panicked_task() -> JoinError {
    let err = tokio::task::spawn_blocking(|| panic!("{MARKER}"))
        .await
        .expect_err("the task panicked");
    assert!(err.to_string().contains(MARKER), "{err}");
    err
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("log buffer").extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Run `f` and return its result with what it logged.
fn logged<T>(f: impl FnOnce() -> T) -> (T, String) {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let out = tracing::subscriber::with_default(subscriber, f);
    let bytes = log.0.lock().expect("log buffer").clone();
    (out, String::from_utf8(bytes).expect("UTF-8 log"))
}

fn assert_one_error_line(log: &str, text: &str) {
    assert_eq!(log.lines().count(), 1, "{log}");
    assert!(log.contains("ERROR") && log.contains(text), "{log}");
}

#[test]
fn panic_text_reads_both_string_payloads() {
    assert_eq!(panic_text(&"literal"), "literal");
    assert_eq!(panic_text(&"formatted".to_string()), "formatted");
    assert_eq!(panic_text(&7_u32), "unknown panic");
}

#[test]
fn a_panic_is_logged_once_and_its_text_is_not_returned() {
    let (message, log) = logged(|| report_panic("image request", &MARKER));
    assert_eq!(message, "the image request failed");
    assert_one_error_line(&log, MARKER);
}

#[tokio::test]
async fn a_failed_task_is_logged_once_and_its_text_is_not_returned() {
    let err = panicked_task().await;
    let (message, log) = logged(|| report_join_error("model load", &err));
    assert_eq!(message, "the model load failed");
    assert_one_error_line(&log, MARKER);
}

#[tokio::test]
async fn a_cancelled_task_gets_the_same_message() {
    let task = tokio::spawn(std::future::pending::<()>());
    task.abort();
    let err = task.await.expect_err("the task was aborted");
    assert!(err.is_cancelled());
    let (message, log) = logged(|| report_join_error("model load", &err));
    assert_eq!(message, "the model load failed");
    assert_one_error_line(&log, "cancelled");
}
