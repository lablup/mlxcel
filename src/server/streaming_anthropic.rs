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

//! SSE encoder for the Anthropic Messages API (`POST /v1/messages`).
//!
//! Mirrors [`crate::server::streaming_responses`]: each on-wire frame carries
//! an `event:` header (the event name) plus a typed `data:` payload. The
//! channel pattern matches [`crate::server::streaming::sse_channel`] —
//! generation runs on a blocking task that calls
//! [`AnthropicStreamSender::send_event`]; the receiver maps each frame into
//! an [`axum::response::sse::Event`].
//!
//! [`AnthropicBlockEmitter`] owns the Anthropic content-block index state
//! machine ported from the upstream `open_block` / `close_open_block`
//! closures in `server/anthropic.py`: there is at most one open block at a
//! time, and `index` increments each time a block closes.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use axum::response::sse::{Event, KeepAlive};
use futures::Stream;
use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::server::anthropic_translator::parsed_call_to_tool_use;
use crate::server::streaming::IntoKeepAlive;
#[cfg(test)]
use crate::server::streaming::SSE_KEEPALIVE_INTERVAL_SECS;
use crate::server::streaming_disconnect::DisconnectCancel;
use crate::server::tool_calls;
use crate::server::tool_calls::incremental::{IncrementalToolCallStreamer, ToolCallStreamEvent};
use crate::server::types::anthropic_response::{AnthropicMessageResponse, AnthropicResponseBlock};
use crate::server::types::anthropic_stream::{AnthropicBlockDelta, AnthropicStreamEvent};
use crate::server::types::request::Tool;

/// Cancellation token shared with the scheduler for client-disconnect detection.
pub(crate) type CancellationToken = Arc<AtomicBool>;

/// One frame on the wire: the SSE `event:` header value plus the
/// JSON-serialised payload.
struct AnthropicFrame {
    name: &'static str,
    data: String,
}

/// Blocking sender used by the generation task.
#[derive(Clone)]
pub struct AnthropicStreamSender {
    tx: mpsc::Sender<Result<AnthropicFrame, Infallible>>,
    /// Sets the request's cancellation token when a send finds the client
    /// gone. The response stream holds a clone that does the same on drop.
    disconnect: DisconnectCancel,
    /// Resumable-stream tee (#1444): frames are also appended, in their
    /// on-wire `event:`/`data:` framing, to the conversation's session
    /// buffer for replay via `GET /v1/stream`. While attached, a client
    /// disconnect does not flip the cancellation token; only
    /// `DELETE /v1/stream` or session replacement does.
    tee: Option<Arc<crate::server::stream_session::ResumeTee>>,
}

impl AnthropicStreamSender {
    /// Send a typed Anthropic SSE event. Silently drops the event when the
    /// client disconnected; while the generation runs, that also flips the
    /// cancellation token so the scheduler can abort the underlying sequence.
    pub fn send_event(&self, event: &AnthropicStreamEvent) -> Result<(), serde_json::Error> {
        let payload = serde_json::to_string(event)?;
        let frame = AnthropicFrame {
            name: event.event_name(),
            data: payload,
        };
        if let Some(ref tee) = self.tee {
            tee.write_event(frame.name, &frame.data);
        }
        if self.tx.blocking_send(Ok(frame)).is_err() {
            self.disconnect.client_gone();
        }
        Ok(())
    }

    /// The generation is over: a client leaving from here on has nothing left
    /// to abort, so it must not turn a finished response into a cancelled one.
    /// See [`DisconnectCancel::generation_finished`].
    pub(crate) fn generation_finished(&self, ran_to_end: bool) {
        self.disconnect.generation_finished(ran_to_end);
    }
}

/// Newtype wrapping the keepalive configuration.
pub struct AnthropicSseKeepAlive(Option<KeepAlive>);

impl AnthropicSseKeepAlive {
    /// Anthropic clients accept `ping` events; the axum keepalive comment
    /// frame is also tolerated. We use the standard keepalive comment to
    /// match the Responses-API encoder. `None` disables the pings
    /// (`--sse-ping-interval -1`, #1432).
    fn from_interval(interval: Option<Duration>) -> Self {
        Self(interval.map(|d| KeepAlive::new().interval(d)))
    }
}

impl IntoKeepAlive for AnthropicSseKeepAlive {
    fn into_keep_alive(self) -> Option<KeepAlive> {
        self.0
    }
}

/// Construct an Anthropic-API SSE channel.
///
/// Returns `(sender, stream, cancelled, keepalive)`. The pair is handed to
/// [`crate::server::streaming::sse_response`], which attaches the keepalive.
/// The cancellation token flips when the returned stream is dropped before
/// [`AnthropicStreamSender::generation_finished`], so the scheduler can abort
/// orphaned sequences.
pub fn anthropic_sse_channel(
    buffer: usize,
    ping_interval: Option<Duration>,
) -> (
    AnthropicStreamSender,
    impl Stream<Item = Result<Event, Infallible>>,
    CancellationToken,
    AnthropicSseKeepAlive,
) {
    anthropic_sse_channel_resumable(buffer, ping_interval, None)
}

/// [`anthropic_sse_channel`] with an optional resumable-stream session
/// attached (#1444). With `Some`, the cancellation token is the session's
/// own (client disconnect no longer aborts the sequence; `DELETE
/// /v1/stream` does) and every frame is teed into the session buffer.
pub(crate) fn anthropic_sse_channel_resumable(
    buffer: usize,
    ping_interval: Option<Duration>,
    session: Option<Arc<crate::server::stream_session::StreamSession>>,
) -> (
    AnthropicStreamSender,
    impl Stream<Item = Result<Event, Infallible>>,
    CancellationToken,
    AnthropicSseKeepAlive,
) {
    let (disconnect, tee) = DisconnectCancel::for_session(session);
    let cancelled = disconnect.token();
    let (tx, rx) = mpsc::channel::<Result<AnthropicFrame, Infallible>>(buffer);
    let stream = disconnect.watch(
        ReceiverStream::new(rx)
            .map(|frame| frame.map(|f| Event::default().event(f.name).data(f.data))),
    );
    let sender = AnthropicStreamSender {
        tx,
        disconnect: disconnect.clone(),
        tee,
    };
    (
        sender,
        stream,
        cancelled,
        AnthropicSseKeepAlive::from_interval(ping_interval),
    )
}

/// The kind of content block currently open in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    Text,
    Thinking,
    ToolUse(usize),
}

/// Stateful emitter that drives the Anthropic content-block index machine.
///
/// At most one block is open at a time. `block_index` is the index assigned
/// to the current (or next) block and is bumped on each close.
pub struct AnthropicBlockEmitter {
    block_index: usize,
    open: Option<OpenBlock>,
}

impl Default for AnthropicBlockEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicBlockEmitter {
    pub fn new() -> Self {
        Self {
            block_index: 0,
            open: None,
        }
    }

    /// The index of the currently open (or next) block.
    pub fn current_index(&self) -> usize {
        self.block_index
    }

    /// Close the open block (if any), emitting `content_block_stop` and
    /// advancing the index. No-op when no block is open.
    pub fn close_open_block(&mut self, sender: &AnthropicStreamSender) {
        if self.open.is_none() {
            return;
        }
        let _ = sender.send_event(&AnthropicStreamEvent::ContentBlockStop {
            index: self.block_index,
        });
        self.open = None;
        self.block_index += 1;
    }

    /// Ensure a text block is open, closing any differently-typed block
    /// first. Emits `content_block_start` for a freshly opened block.
    pub fn open_text(&mut self, sender: &AnthropicStreamSender) {
        self.open_kind(sender, OpenBlock::Text, || AnthropicResponseBlock::Text {
            text: String::new(),
        });
    }

    /// Ensure a thinking block is open, closing any differently-typed block
    /// first. Emits `content_block_start` for a freshly opened block.
    pub fn open_thinking(&mut self, sender: &AnthropicStreamSender) {
        self.open_kind(sender, OpenBlock::Thinking, || {
            AnthropicResponseBlock::Thinking {
                thinking: String::new(),
                signature: String::new(),
            }
        });
    }

    fn open_kind(
        &mut self,
        sender: &AnthropicStreamSender,
        kind: OpenBlock,
        block: impl FnOnce() -> AnthropicResponseBlock,
    ) {
        if self.open == Some(kind) {
            return;
        }
        self.close_open_block(sender);
        let _ = sender.send_event(&AnthropicStreamEvent::ContentBlockStart {
            index: self.block_index,
            content_block: block(),
        });
        self.open = Some(kind);
    }

    /// Emit a text delta on the currently open text block.
    pub fn emit_text_delta(&self, sender: &AnthropicStreamSender, text: String) {
        let _ = sender.send_event(&AnthropicStreamEvent::ContentBlockDelta {
            index: self.block_index,
            delta: AnthropicBlockDelta::TextDelta { text },
        });
    }

    /// Emit a thinking delta on the currently open thinking block.
    pub fn emit_thinking_delta(&self, sender: &AnthropicStreamSender, thinking: String) {
        let _ = sender.send_event(&AnthropicStreamEvent::ContentBlockDelta {
            index: self.block_index,
            delta: AnthropicBlockDelta::ThinkingDelta { thinking },
        });
    }

    /// Start a tool block after closing the preceding content block. The
    /// streamer's call ordinal is independent of the Anthropic block index.
    pub(crate) fn start_tool(
        &mut self,
        sender: &AnthropicStreamSender,
        ordinal: usize,
        id: String,
        name: String,
    ) {
        self.open_kind(sender, OpenBlock::ToolUse(ordinal), || {
            AnthropicResponseBlock::ToolUse {
                id,
                name,
                input: serde_json::json!({}),
            }
        });
    }

    pub(crate) fn tool_delta(
        &self,
        sender: &AnthropicStreamSender,
        ordinal: usize,
        partial_json: String,
    ) {
        if self.open == Some(OpenBlock::ToolUse(ordinal)) && !partial_json.is_empty() {
            let _ = sender.send_event(&AnthropicStreamEvent::ContentBlockDelta {
                index: self.block_index,
                delta: AnthropicBlockDelta::InputJsonDelta { partial_json },
            });
        }
    }

    /// Emit an unstreamed call in one shot.
    pub fn emit_tool_use(
        &mut self,
        sender: &AnthropicStreamSender,
        id: String,
        name: String,
        input_json: &str,
    ) {
        self.close_open_block(sender);
        let ordinal = self.block_index;
        self.start_tool(sender, ordinal, id, name);
        self.tool_delta(sender, ordinal, input_json.to_string());
        self.close_open_block(sender);
    }
}

/// Messages has no way to retract a tool block. Keep the original argument
/// fragments until the same parse used by a non-streaming reply confirms them.
pub(crate) struct AnthropicToolStream<'a> {
    tools: &'a [Tool],
    primed: bool,
    allow_parallel_calls: bool,
    parser: IncrementalToolCallStreamer,
    fragments: std::collections::HashMap<usize, Vec<String>>,
}

impl<'a> AnthropicToolStream<'a> {
    pub(crate) fn new(tools: &'a [Tool], primed: bool, allow_parallel_calls: bool) -> Self {
        Self {
            tools,
            primed,
            allow_parallel_calls,
            parser: IncrementalToolCallStreamer::inkling_only(tools, primed),
            fragments: Default::default(),
        }
    }

    pub(crate) fn feed(
        &mut self,
        token: &str,
        controls: Option<&crate::server::qwen4_output_markers::ThinkControls>,
        token_id: Option<i32>,
    ) {
        let events = match controls {
            Some(c) => c.feed_streamer(&mut self.parser, token, token_id),
            None => self.parser.feed(token),
        };
        for event in events {
            if let ToolCallStreamEvent::ArgsDelta { index, delta } = event {
                self.fragments.entry(index).or_default().push(delta);
            }
        }
    }

    pub(crate) fn finish(
        mut self,
        shaping: &crate::server::qwen4_output_markers::ShapingText<'_>,
        finish_reason: &str,
        message_id: &str,
        sender: &AnthropicStreamSender,
        emitter: &mut AnthropicBlockEmitter,
    ) -> Result<(bool, bool), String> {
        let output = shaping.text.as_ref();
        let complete_prefix = tool_calls::inkling_output_at_limit(output, finish_reason);
        let _scope = shaping.parse_scope();
        let (mut parsed, origins) = tool_calls::parse_tool_calls_only(
            complete_prefix.unwrap_or(output),
            &tool_calls::ReplyFilterConfig::new(Some(self.tools), self.primed),
        );
        shaping.unmask_parsed(&mut parsed);
        let origins: Vec<_> = origins
            .into_iter()
            .map(|origin| shaping.raw_offset(origin))
            .collect();
        if parsed.failed(finish_reason) {
            return Err(parsed.errors.into_iter().next().unwrap());
        }
        let mut calls = parsed.tool_calls;
        if !self.allow_parallel_calls {
            calls.truncate(1);
        }
        let plan = self.parser.plan_buffered(&mut calls, &origins, message_id);
        for entry in plan.calls {
            let AnthropicResponseBlock::ToolUse { id, name, input } =
                parsed_call_to_tool_use(&calls[entry.parsed_index])
            else {
                continue;
            };
            if entry.streamed.is_some()
                && let Some(rest) = entry.remainder
            {
                emitter.start_tool(sender, entry.index, id, name);
                for fragment in self.fragments.remove(&entry.index).unwrap_or_default() {
                    emitter.tool_delta(sender, entry.index, fragment);
                }
                emitter.tool_delta(sender, entry.index, rest);
                emitter.close_open_block(sender);
            } else {
                emitter.emit_tool_use(sender, id, name, &input.to_string());
            }
        }
        Ok((!calls.is_empty(), complete_prefix.is_some()))
    }
}

/// The `message_start` event of one streamed reply, sent at most once.
///
/// `message_start` must be the first event of the stream, and its
/// `usage.input_tokens` should be the prompt length the reply is billed for.
/// For a body with media that length exists only once the worker has expanded
/// each placeholder into its soft tokens (issue #2337), so the route can hold
/// the event until the worker reports it. Every path that could send another
/// event first calls [`send`](Self::send) with the best figure it has; the
/// first call wins and later ones are no-ops, so the event goes out exactly
/// once and ahead of everything else.
pub(crate) struct AnthropicMessageStart {
    sender: AnthropicStreamSender,
    message: std::sync::Mutex<Option<AnthropicMessageResponse>>,
}

impl AnthropicMessageStart {
    /// Hold `message` (an empty, `stop_reason: null` reply) until
    /// [`send`](Self::send).
    pub(crate) fn new(sender: AnthropicStreamSender, message: AnthropicMessageResponse) -> Self {
        Self {
            sender,
            message: std::sync::Mutex::new(Some(message)),
        }
    }

    /// Send the held `message_start` with `input_tokens`, unless it already
    /// went out.
    pub(crate) fn send(&self, input_tokens: usize) {
        let held = self
            .message
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(mut message) = held {
            message.usage.input_tokens = input_tokens;
            let _ = self
                .sender
                .send_event(&AnthropicStreamEvent::MessageStart { message });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn message_start_goes_out_once_with_the_first_figure() {
        let (sender, stream, _cancelled, _keepalive) = anthropic_sse_channel(8, None);
        let task = tokio::task::spawn_blocking(move || {
            let start = AnthropicMessageStart::new(
                sender.clone(),
                AnthropicMessageResponse::new(
                    "msg_1".to_string(),
                    vec![],
                    "m".to_string(),
                    None,
                    None,
                    crate::server::types::anthropic_response::AnthropicUsage {
                        input_tokens: 0,
                        output_tokens: 0,
                    },
                ),
            );
            start.send(275);
            start.send(16);
            sender
                .send_event(&AnthropicStreamEvent::MessageStop)
                .expect("send");
        });
        task.await.expect("task");
        let frames: Vec<_> = stream.collect().await;
        assert_eq!(frames.len(), 2, "one message_start, then message_stop");
    }

    #[tokio::test]
    async fn channel_round_trips_event_with_header() {
        let (sender, stream, _cancelled, _keepalive) =
            anthropic_sse_channel(8, Some(Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS)));
        let send_task = tokio::task::spawn_blocking(move || {
            sender
                .send_event(&AnthropicStreamEvent::MessageStop)
                .expect("send");
            drop(sender);
        });
        send_task.await.expect("blocking task");
        let collected: Vec<_> = stream.collect().await;
        assert_eq!(collected.len(), 1);
        let _ = collected.into_iter().next().unwrap().unwrap();
    }

    #[tokio::test]
    async fn emitter_block_index_machine() {
        // Drive the emitter and collect the produced frames to confirm the
        // open/close/advance index machine matches the Anthropic protocol.
        let (sender, stream, _cancelled, _keepalive) =
            anthropic_sse_channel(64, Some(Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS)));
        let task = tokio::task::spawn_blocking(move || {
            let mut em = AnthropicBlockEmitter::new();
            // Open text, emit a delta.
            em.open_text(&sender);
            em.emit_text_delta(&sender, "hi".to_string());
            assert_eq!(em.current_index(), 0);
            // Switch to thinking (closes text → index 1).
            em.open_thinking(&sender);
            assert_eq!(em.current_index(), 1);
            em.emit_thinking_delta(&sender, "r".to_string());
            // Close the thinking block (→ index 2).
            em.close_open_block(&sender);
            assert_eq!(em.current_index(), 2);
            // Tool use opens+closes in one shot (→ index 3).
            em.emit_tool_use(&sender, "toolu_1".to_string(), "f".to_string(), "{\"a\":1}");
            assert_eq!(em.current_index(), 3);
            drop(sender);
        });
        task.await.expect("task");
        let frames: Vec<_> = stream.collect().await;
        // Expected on-wire frames:
        //  start(0,text), delta(0), stop(0),
        //  start(1,thinking), delta(1), stop(1),
        //  start(2,tool_use), delta(2,input_json), stop(2)
        assert_eq!(frames.len(), 9);
        for f in frames {
            let _ = f.unwrap();
        }
    }

    #[test]
    fn inkling_tool_blocks_only_replay_confirmed_frames() {
        let tools = [serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "lookup"}
        }))
        .unwrap()];
        let header = "<|message_model|>lookup<|content_invoke_tool_json|>";
        let close = "<|end_message|>";
        let valid = r#"{"name":"lookup","args":{"city":"Paris"}}"#;
        let malformed = r#"{"name":"lookup","args":{"ignored":1}} trailing"#;
        for (raw, reason, expected_calls, truncated) in [
            (
                format!("{header}{malformed}{close}{header}{valid}{close}"),
                "stop",
                1,
                false,
            ),
            (format!("{header}{valid}"), "length", 0, true),
            (
                format!("{header}{valid}{close}{header}{valid}"),
                "length",
                1,
                true,
            ),
        ] {
            let (tx, mut rx) = mpsc::channel(128);
            let sender = AnthropicStreamSender {
                tx,
                disconnect: DisconnectCancel::new(Arc::default()),
                tee: None,
            };
            let mut emitter = AnthropicBlockEmitter::new();
            let mut stream = AnthropicToolStream::new(&tools, false, true);
            for character in raw.chars() {
                stream.feed(&character.to_string(), None, None);
            }
            assert_eq!(
                stream.finish(
                    &crate::server::qwen4_output_markers::ShapingText::from_control_ranges(
                        None,
                        &raw,
                        &[]
                    ),
                    reason,
                    "msg_test",
                    &sender,
                    &mut emitter
                ),
                Ok((expected_calls != 0, truncated))
            );
            drop(sender);
            let mut starts = 0;
            let mut stops = 0;
            let mut fragments = Vec::new();
            while let Some(frame) = rx.blocking_recv() {
                let frame = frame.unwrap();
                let data: serde_json::Value = serde_json::from_str(&frame.data).unwrap();
                assert_eq!(data["index"], 0);
                match frame.name {
                    "content_block_start" => {
                        assert_eq!(data["content_block"]["name"], "lookup");
                        starts += 1;
                    }
                    "content_block_delta" => {
                        fragments.push(data["delta"]["partial_json"].as_str().unwrap().to_owned())
                    }
                    "content_block_stop" => stops += 1,
                    other => panic!("unexpected frame: {other}"),
                }
            }
            assert_eq!((starts, stops), (expected_calls, expected_calls));
            if expected_calls == 0 {
                assert!(fragments.is_empty());
            } else {
                assert!(fragments.len() > 1);
                assert_eq!(fragments.concat(), r#"{"city":"Paris"}"#);
            }
        }

        // Spaced Inkling JSON must also retain multi-delta fragments when
        // reconciled against the compactly re-serialized final parse.
        let spaced_raw = concat!(
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            r#"{"name":"lookup","args":{"city": "Paris"}}"#,
            "<|end_message|>"
        );
        let (tx, mut rx) = mpsc::channel(128);
        let sender = AnthropicStreamSender {
            tx,
            disconnect: DisconnectCancel::new(Arc::default()),
            tee: None,
        };
        let mut emitter = AnthropicBlockEmitter::new();
        let mut stream = AnthropicToolStream::new(&tools, false, true);
        for character in spaced_raw.chars() {
            stream.feed(&character.to_string(), None, None);
        }
        assert_eq!(
            stream.finish(
                &crate::server::qwen4_output_markers::ShapingText::from_control_ranges(
                    None,
                    spaced_raw,
                    &[]
                ),
                "stop",
                "msg_spaced",
                &sender,
                &mut emitter
            ),
            Ok((true, false))
        );
        drop(sender);
        let mut fragments = Vec::new();
        while let Some(frame) = rx.blocking_recv() {
            let frame = frame.unwrap();
            if frame.name == "content_block_delta" {
                let data: serde_json::Value = serde_json::from_str(&frame.data).unwrap();
                fragments.push(data["delta"]["partial_json"].as_str().unwrap().to_owned());
            }
        }
        assert!(fragments.len() > 1);
        assert_eq!(fragments.concat(), r#"{"city": "Paris"}"#);
    }

    #[test]
    fn incremental_tool_deltas_use_block_indices_not_call_ordinals() {
        let (tx, mut rx) = mpsc::channel(16);
        let sender = AnthropicStreamSender {
            tx,
            disconnect: DisconnectCancel::new(Arc::default()),
            tee: None,
        };
        let mut emitter = AnthropicBlockEmitter::new();
        emitter.open_text(&sender);
        emitter.start_tool(&sender, 0, "toolu_a".into(), "first".into());
        emitter.tool_delta(&sender, 0, "{".into());
        emitter.tool_delta(&sender, 0, "}".into());
        emitter.start_tool(&sender, 1, "toolu_b".into(), "second".into());
        emitter.tool_delta(&sender, 1, "{}".into());
        emitter.close_open_block(&sender);
        drop(sender);

        let mut ids = Vec::new();
        let mut deltas = Vec::new();
        let mut stops = Vec::new();
        while let Some(frame) = rx.blocking_recv() {
            let frame = frame.unwrap();
            let data: serde_json::Value = serde_json::from_str(&frame.data).unwrap();
            let index = data["index"].as_u64().unwrap();
            match frame.name {
                "content_block_start" if data["content_block"]["type"] == "tool_use" => {
                    ids.push(data["content_block"]["id"].as_str().unwrap().to_owned());
                }
                "content_block_delta" => {
                    deltas.push((
                        index,
                        data["delta"]["partial_json"].as_str().unwrap().to_owned(),
                    ));
                }
                "content_block_stop" => stops.push(index),
                _ => {}
            }
        }
        assert_eq!(ids, ["toolu_a", "toolu_b"]);
        assert_eq!(stops, [0, 1, 2]);
        assert_eq!(
            deltas,
            [
                (1, "{".to_owned()),
                (1, "}".to_owned()),
                (2, "{}".to_owned())
            ]
        );
    }

    #[tokio::test]
    async fn emitter_idempotent_open_same_kind() {
        let (sender, stream, _cancelled, _keepalive) =
            anthropic_sse_channel(16, Some(Duration::from_secs(SSE_KEEPALIVE_INTERVAL_SECS)));
        let task = tokio::task::spawn_blocking(move || {
            let mut em = AnthropicBlockEmitter::new();
            em.open_text(&sender);
            em.open_text(&sender); // no-op, same kind
            em.emit_text_delta(&sender, "x".to_string());
            assert_eq!(em.current_index(), 0);
            drop(sender);
        });
        task.await.expect("task");
        let frames: Vec<_> = stream.collect().await;
        // Only one start + one delta — the second open_text is a no-op.
        assert_eq!(frames.len(), 2);
    }
}
