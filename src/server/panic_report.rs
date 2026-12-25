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

//! The one place that turns a caught panic or a failed task into error text.
//!
//! A panic message is written for developers, so it goes to the server log. The
//! client gets a fixed message built from a label the call site chooses. A
//! tokio [`JoinError`] is handled the same way, because its `Display` includes
//! the panic message.
//!
//! Used by: the embedding, rerank, image, audio, decision and realtime worker
//! threads, the batch output thread, the OpenXLA image and audio preprocessors,
//! the media HTTP client, the incremental tool-call streamer, and the routes
//! that wait on a blocking task.

use std::any::Any;

use tokio::task::JoinError;

/// The message a panic payload carries. For logs and for startup messages to
/// the operator, not for a client.
pub(crate) fn panic_text(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown panic")
}

/// The fixed client message for `what`, a label from the call site and never
/// request input.
pub(crate) fn failure_text(what: &str) -> String {
    format!("the {what} failed")
}

/// Log a caught panic and return the client message for it.
pub(crate) fn report_panic(what: &str, payload: &(dyn Any + Send)) -> String {
    tracing::error!("{what} panicked: {}", panic_text(payload));
    failure_text(what)
}

/// Log a task that did not return (it panicked or was cancelled) and return
/// the client message for it.
pub(crate) fn report_join_error(what: &str, err: &JoinError) -> String {
    tracing::error!("{what} did not complete: {err}");
    failure_text(what)
}

#[cfg(test)]
#[path = "panic_report_tests.rs"]
pub(crate) mod tests;
