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

//! Incremental tool-call emission for the streaming Chat Completions and
//! Responses routes (#2396).
//!
//! Chat holds argument boundaries until the final parse confirms the calls.
//! Responses emits provisional items while tokens arrive and reconciles them
//! at the end, when it can mark an unconfirmed item incomplete.
//!
//! Used by: routes/chat, routes/responses

use crate::server::qwen4_output_markers::ThinkControls;
use crate::server::responses_translator::{ToolNames, short_uuid};
use crate::server::streaming_responses::ResponseStreamEmitter;
use crate::server::tool_calls::incremental::{IncrementalToolCallStreamer, ToolCallStreamEvent};
use crate::server::tool_calls::{self, ParsedToolCall};
use crate::server::types::request::Tool;
use crate::server::types::responses_response::{
    ResponseFunctionCallOutput, ResponseItemStatus, ResponseOutputContent, ResponseOutputItem,
    ResponseOutputMessage, ResponseReasoningOutput, ResponseReasoningPart,
};
use crate::server::types::responses_stream::ResponseStreamEvent;
use crate::server::types::stream::ChatCompletionChunk;

/// Chat Completions: tool-call deltas in `choices[0].delta.tool_calls`.
#[derive(Debug)]
pub(crate) struct ChatToolCallStream {
    streamer: IncrementalToolCallStreamer,
    specific_function: Option<String>,
    fragment_ends: std::collections::BTreeMap<usize, Vec<usize>>,
}

impl ChatToolCallStream {
    pub(crate) fn new(
        tools: &[Tool],
        specific_function: Option<&str>,
        primed_open_thinking: bool,
    ) -> Self {
        Self {
            streamer: IncrementalToolCallStreamer::new(
                tools,
                specific_function,
                primed_open_thinking,
            ),
            specific_function: specific_function.map(str::to_string),
            fragment_ends: Default::default(),
        }
    }

    /// Feed one decoded token; appends live tool-call chunks for non-Inkling
    /// formats (#2396) while holding Inkling argument boundaries privately
    /// until the final parser confirms the call.
    pub(crate) fn feed(
        &mut self,
        token: &str,
        controls: Option<&ThinkControls>,
        token_id: Option<i32>,
        request_id: &str,
        model: &str,
        out: &mut Vec<ChatCompletionChunk>,
    ) {
        let events = match controls {
            Some(controls) => controls.feed_streamer(&mut self.streamer, token, token_id),
            None => self.streamer.feed(token),
        };
        for event in events {
            if self.streamer.is_inkling() {
                if let ToolCallStreamEvent::ArgsDelta { index, delta } = event {
                    let ends = self.fragment_ends.entry(index).or_default();
                    ends.push(ends.last().copied().unwrap_or(0) + delta.len());
                }
                continue;
            }
            out.push(match event {
                ToolCallStreamEvent::Start { index, name, id } => {
                    ChatCompletionChunk::tool_call_start(
                        request_id.to_string(),
                        model.to_string(),
                        index,
                        id,
                        name,
                    )
                }
                ToolCallStreamEvent::ArgsDelta { index, delta } => {
                    ChatCompletionChunk::tool_call_arguments(
                        request_id.to_string(),
                        model.to_string(),
                        index,
                        delta,
                    )
                }
            });
        }
    }

    pub(crate) fn finish(
        &self,
        parsed: &mut [ParsedToolCall],
        origins: &[usize],
        request_id: &str,
        model: &str,
    ) -> Vec<ChatCompletionChunk> {
        let mut out = Vec::new();
        if self.streamer.is_inkling() {
            let plan = self.streamer.plan_buffered(parsed, origins, request_id);
            for entry in plan.calls {
                let call = &parsed[entry.parsed_index];
                if self
                    .specific_function
                    .as_deref()
                    .is_some_and(|name| name != call.name)
                {
                    continue;
                }
                out.push(ChatCompletionChunk::tool_call_start(
                    request_id.to_string(),
                    model.to_string(),
                    entry.parsed_index,
                    call.id
                        .clone()
                        .unwrap_or_else(tool_calls::generate_tool_call_id),
                    call.name.clone(),
                ));
                let mut start = 0;
                let mut emit = |end| {
                    if end > start {
                        out.push(ChatCompletionChunk::tool_call_arguments(
                            request_id.to_string(),
                            model.to_string(),
                            entry.parsed_index,
                            call.arguments[start..end].to_string(),
                        ));
                        start = end;
                    }
                };
                if entry.remainder.is_some()
                    && let Some(ends) = self.fragment_ends.get(&entry.index)
                {
                    for &end in ends {
                        emit(end);
                    }
                }
                emit(call.arguments.len());
            }
            return out;
        }

        let plan = self.streamer.plan_final(parsed, request_id);
        for entry in plan.calls {
            let call = &parsed[entry.parsed_index];
            if self
                .specific_function
                .as_deref()
                .is_some_and(|name| name != call.name)
            {
                continue;
            }
            if entry.streamed.is_some() {
                if let Some(rest) = entry.remainder.filter(|rest| !rest.is_empty()) {
                    out.push(ChatCompletionChunk::tool_call_arguments(
                        request_id.to_string(),
                        model.to_string(),
                        entry.index,
                        rest,
                    ));
                }
                continue;
            }
            let call_id = call
                .id
                .clone()
                .unwrap_or_else(tool_calls::generate_tool_call_id);
            out.push(ChatCompletionChunk::tool_call_start(
                request_id.to_string(),
                model.to_string(),
                entry.index,
                call_id,
                call.name.clone(),
            ));
            if !call.arguments.is_empty() {
                out.push(ChatCompletionChunk::tool_call_arguments(
                    request_id.to_string(),
                    model.to_string(),
                    entry.index,
                    call.arguments.clone(),
                ));
            }
        }
        out
    }
}

/// Where a streamed `function_call` item lives in the Responses output.
#[derive(Debug, Clone)]
struct StreamedItem {
    fc_id: String,
    output_index: usize,
}

/// Responses: `function_call` output items with
/// `response.function_call_arguments.delta` events.
#[derive(Debug)]
pub(crate) struct ResponsesToolCallStream {
    names: ToolNames,
    streamer: IncrementalToolCallStreamer,
    /// One entry per streamed call, aligned with `streamer.calls()`.
    items: Vec<StreamedItem>,
    /// Text of message items closed because a call started after them.
    closed_message_text: String,
}

impl ResponsesToolCallStream {
    #[cfg(test)]
    pub(crate) fn new(
        tools: &[Tool],
        specific_function: Option<&str>,
        primed_open_thinking: bool,
    ) -> Self {
        Self::with_names(
            tools,
            specific_function,
            primed_open_thinking,
            ToolNames::default(),
        )
    }

    pub(crate) fn with_names(
        tools: &[Tool],
        specific_function: Option<&str>,
        primed_open_thinking: bool,
        names: ToolNames,
    ) -> Self {
        Self {
            names,
            streamer: IncrementalToolCallStreamer::new(
                tools,
                specific_function,
                primed_open_thinking,
            ),
            items: Vec::new(),
            closed_message_text: String::new(),
        }
    }

    /// The whole visible text: messages closed by a tool call, then `tail`
    /// (the message still open at the end).
    pub(crate) fn message_text(&self, tail: &str) -> String {
        format!("{}{tail}", self.closed_message_text)
    }

    /// Feed one decoded token; returns the events to send, in order.
    pub(crate) fn feed(
        &mut self,
        token: &str,
        controls: Option<&ThinkControls>,
        token_id: Option<i32>,
        em: &mut ResponseStreamEmitter,
    ) -> Vec<ResponseStreamEvent> {
        let mut out = Vec::new();
        let events = match controls {
            Some(controls) => controls.feed_streamer(&mut self.streamer, token, token_id),
            None => self.streamer.feed(token),
        };
        for event in events {
            match event {
                ToolCallStreamEvent::Start { name, id, .. } => {
                    // A function-call item follows the items before it: close
                    // the open reasoning and message items first, as the
                    // content path closes reasoning.
                    close_reasoning(em, &mut out);
                    if let Some(text) = close_message(em, &mut out) {
                        self.closed_message_text.push_str(&text);
                    }
                    let fc_id = format!("fc_{}", short_uuid());
                    let output_index = em.output_index();
                    em.advance_output_index();
                    out.push(ResponseStreamEvent::OutputItemAdded {
                        sequence_number: em.next_seq(),
                        output_index,
                        item: function_call_item(
                            &self.names,
                            &fc_id,
                            id,
                            name,
                            String::new(),
                            ResponseItemStatus::InProgress,
                        ),
                    });
                    self.items.push(StreamedItem {
                        fc_id,
                        output_index,
                    });
                }
                ToolCallStreamEvent::ArgsDelta { index, delta } => {
                    let Some(item) = self.item_for(index) else {
                        continue;
                    };
                    out.push(ResponseStreamEvent::FunctionCallArgumentsDelta {
                        sequence_number: em.next_seq(),
                        item_id: item.fc_id.clone(),
                        output_index: item.output_index,
                        delta,
                    });
                }
            }
        }
        out
    }

    fn item_for(&self, index: usize) -> Option<&StreamedItem> {
        self.items.get(self.streamer.call_position(index)?)
    }

    /// The end-of-generation events for `parsed`. Every parsed call ends with
    /// `function_call_arguments.done` and `output_item.done` carrying its
    /// parsed arguments; a streamed call the parse does not confirm is closed
    /// as `incomplete` with the text it streamed. Each call's id is written
    /// back into `parsed` so the final response object carries the same ids.
    pub(crate) fn finish(
        &self,
        parsed: &mut [ParsedToolCall],
        origins: &[usize],
        em: &mut ResponseStreamEmitter,
        response_id: &str,
        truncated_inkling_call: bool,
    ) -> Vec<ResponseStreamEvent> {
        let plan = self
            .streamer
            .plan_final_with_origins(parsed, origins, response_id);
        let mut out = Vec::new();
        for entry in plan.calls {
            let call = &mut parsed[entry.parsed_index];
            let call_id = call
                .id
                .get_or_insert_with(|| format!("call_{}", short_uuid()))
                .clone();
            let (fc_id, output_index) = match entry.streamed.and_then(|pos| self.items.get(pos)) {
                Some(item) => {
                    if let Some(rest) = entry.remainder.filter(|rest| !rest.is_empty()) {
                        out.push(ResponseStreamEvent::FunctionCallArgumentsDelta {
                            sequence_number: em.next_seq(),
                            item_id: item.fc_id.clone(),
                            output_index: item.output_index,
                            delta: rest,
                        });
                    }
                    (item.fc_id.clone(), item.output_index)
                }
                None => {
                    let fc_id = format!("fc_{}", short_uuid());
                    let output_index = em.output_index();
                    em.advance_output_index();
                    out.push(ResponseStreamEvent::OutputItemAdded {
                        sequence_number: em.next_seq(),
                        output_index,
                        item: function_call_item(
                            &self.names,
                            &fc_id,
                            call_id.clone(),
                            call.name.clone(),
                            call.arguments.clone(),
                            ResponseItemStatus::Completed,
                        ),
                    });
                    out.push(ResponseStreamEvent::FunctionCallArgumentsDelta {
                        sequence_number: em.next_seq(),
                        item_id: fc_id.clone(),
                        output_index,
                        delta: call.arguments.clone(),
                    });
                    (fc_id, output_index)
                }
            };
            out.push(ResponseStreamEvent::FunctionCallArgumentsDone {
                sequence_number: em.next_seq(),
                item_id: fc_id.clone(),
                output_index,
                arguments: call.arguments.clone(),
            });
            out.push(ResponseStreamEvent::OutputItemDone {
                sequence_number: em.next_seq(),
                output_index,
                item: function_call_item(
                    &self.names,
                    &fc_id,
                    call_id,
                    call.name.clone(),
                    call.arguments.clone(),
                    ResponseItemStatus::Completed,
                ),
            });
        }
        for pos in plan.orphans {
            let (Some(item), Some(call)) = (self.items.get(pos), self.streamer.calls().get(pos))
            else {
                continue;
            };
            if !truncated_inkling_call {
                out.push(ResponseStreamEvent::FunctionCallArgumentsDone {
                    sequence_number: em.next_seq(),
                    item_id: item.fc_id.clone(),
                    output_index: item.output_index,
                    arguments: call.sent.clone(),
                });
            }
            out.push(ResponseStreamEvent::OutputItemDone {
                sequence_number: em.next_seq(),
                output_index: item.output_index,
                item: function_call_item(
                    &self.names,
                    &item.fc_id,
                    call.id.clone(),
                    call.name.clone(),
                    call.sent.clone(),
                    ResponseItemStatus::Incomplete,
                ),
            });
        }
        out
    }
}

fn function_call_item(
    names: &ToolNames,
    fc_id: &str,
    call_id: String,
    name: String,
    arguments: String,
    status: ResponseItemStatus,
) -> ResponseOutputItem {
    let (namespace, name) = names.resolve(&name);
    ResponseOutputItem::FunctionCall(ResponseFunctionCallOutput {
        namespace,
        id: fc_id.to_string(),
        call_id,
        name,
        arguments,
        status,
    })
}

/// Close the open reasoning item, as the content path does.
fn close_reasoning(em: &mut ResponseStreamEmitter, out: &mut Vec<ResponseStreamEvent>) {
    let Some((id, text)) = em.close_reasoning() else {
        return;
    };
    out.push(ResponseStreamEvent::ReasoningTextDone {
        sequence_number: em.next_seq(),
        item_id: id.clone(),
        output_index: em.output_index(),
        content_index: 0,
        text: text.clone(),
    });
    out.push(ResponseStreamEvent::OutputItemDone {
        sequence_number: em.next_seq(),
        output_index: em.output_index(),
        item: ResponseOutputItem::Reasoning(ResponseReasoningOutput {
            id,
            status: ResponseItemStatus::Completed,
            content: vec![ResponseReasoningPart::ReasoningText { text }],
        }),
    });
    em.advance_output_index();
}

/// Close the open message item, as the end of the stream does; returns its
/// text.
fn close_message(
    em: &mut ResponseStreamEmitter,
    out: &mut Vec<ResponseStreamEvent>,
) -> Option<String> {
    let (id, text) = em.close_message()?;
    out.push(ResponseStreamEvent::OutputTextDone {
        sequence_number: em.next_seq(),
        item_id: id.clone(),
        output_index: em.output_index(),
        content_index: 0,
        text: text.clone(),
    });
    out.push(ResponseStreamEvent::ContentPartDone {
        sequence_number: em.next_seq(),
        item_id: id.clone(),
        output_index: em.output_index(),
        content_index: 0,
        part: ResponseOutputContent::output_text(text.clone()),
    });
    out.push(ResponseStreamEvent::OutputItemDone {
        sequence_number: em.next_seq(),
        output_index: em.output_index(),
        item: ResponseOutputItem::Message(ResponseOutputMessage::new_assistant(
            id,
            vec![ResponseOutputContent::output_text(text.clone())],
        )),
    });
    em.advance_output_index();
    Some(text)
}

#[cfg(test)]
#[path = "tool_call_stream_route_tests.rs"]
mod tool_call_stream_route_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incremental_streamer_ignores_spelled_thinking_markers() {
        let controls = ThinkControls::for_model(
            true,
            &crate::tokenizer::ThinkingMarkers {
                think_start: Some("<think>".into()),
                think_end: Some("</think>".into()),
                think_start_tokens: Some(vec![248068]),
                think_end_tokens: Some(vec![248069]),
                ..Default::default()
            },
        )
        .unwrap();
        let tools = [serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "weather"}
        }))
        .unwrap()];
        let mut chat = ChatToolCallStream::new(&tools, None, true);
        let mut responses = ResponsesToolCallStream::new(&tools, None, true);
        let mut emitter = ResponseStreamEmitter::new();
        let mut chunks = Vec::new();
        let mut events = Vec::new();
        let mut raw = String::new();
        let mut ranges = Vec::new();

        let mut feed = |piece: &str, id| {
            if let Some(range) = controls.marker_range(piece, id, raw.len()) {
                ranges.push(range);
            }
            raw.push_str(piece);
            chat.feed(piece, Some(&controls), id, "request", "model", &mut chunks);
            events.extend(responses.feed(piece, Some(&controls), id, &mut emitter));
            (chunks.len(), events.len())
        };
        let hidden_call =
            r#"<tool_call>{"name":"weather","arguments":{"city":"hidden"}}</tool_call>"#;
        for piece in ["reasoning <", "/think", ">", hidden_call] {
            assert_eq!(feed(piece, Some(361)), (0, 0));
        }

        // The detokenizer can release a literal prefix together with a real close.
        let close_with_prefix = format!("</think>{hidden_call}</think>");
        assert_eq!(feed(&close_with_prefix, Some(248069)), (0, 0));
        for piece in ["visible <", "think", ">"] {
            assert_eq!(feed(piece, Some(361)), (0, 0));
        }
        let (chat_live, responses_live) = feed(
            r#"<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#,
            Some(361),
        );
        assert!(chat_live > 0 && responses_live > 0);
        let chat_has_live_arguments = chunks
            .iter()
            .flat_map(|chunk| chunk.choices[0].delta.tool_calls.iter().flatten())
            .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
            .any(|delta| !delta.is_empty());
        assert!(chat_has_live_arguments);
        assert!(events.iter().any(|event| matches!(
            event,
            ResponseStreamEvent::FunctionCallArgumentsDelta { delta, .. } if !delta.is_empty()
        )));

        let shaping = crate::server::qwen4_output_markers::ShapingText::from_control_ranges(
            Some(&controls),
            &raw,
            &ranges,
        );
        let (mut parsed, origins) =
            tool_calls::parse_tool_calls_for_stream(&shaping.text, Some(&tools), true);
        shaping.unmask_parsed(&mut parsed);
        assert_eq!(parsed.tool_calls.len(), 1);
        let mut response_calls = parsed.tool_calls.clone();
        chunks.extend(chat.finish(&mut parsed.tool_calls, &origins, "request", "model"));
        events.extend(responses.finish(
            &mut response_calls,
            &origins,
            &mut emitter,
            "request",
            false,
        ));

        let chat_arguments: String = chunks
            .iter()
            .flat_map(|chunk| chunk.choices[0].delta.tool_calls.iter().flatten())
            .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
            .collect();
        let response_arguments: String = events
            .iter()
            .filter_map(|event| match event {
                ResponseStreamEvent::FunctionCallArgumentsDelta { delta, .. } => {
                    Some(delta.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(chat_arguments, parsed.tool_calls[0].arguments);
        assert_eq!(response_arguments, parsed.tool_calls[0].arguments);

        let mut chat = ChatToolCallStream::new(&tools, None, true);
        let mut chunks = Vec::new();
        chat.feed(
            "</think>",
            Some(&controls),
            None,
            "request",
            "model",
            &mut chunks,
        );
        chat.feed(
            hidden_call,
            Some(&controls),
            None,
            "request",
            "model",
            &mut chunks,
        );
        assert!(!chunks.is_empty(), "missing ids use text-marker matching");
    }

    #[test]
    fn truncated_inkling_arguments_do_not_emit_done() {
        let tools = [serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "weather"}
        }))
        .unwrap()];
        let raw = concat!(
            "<|message_model|>weather<|content_invoke_tool_json|>",
            r#"{"name":"weather","args":{"city":"Par"#,
        );
        let mut responses = ResponsesToolCallStream::new(&tools, None, false);
        let mut emitter = ResponseStreamEmitter::new();
        responses.feed(raw, None, None, &mut emitter);
        let truncated = tool_calls::inkling_output_at_limit(raw, "length").is_some();
        let events = responses.finish(&mut [], &[], &mut emitter, "request", truncated);
        assert!(
            matches!(events.as_slice(), [ResponseStreamEvent::OutputItemDone {
            item: ResponseOutputItem::FunctionCall(call), ..
        }] if call.status == ResponseItemStatus::Incomplete && !call.arguments.is_empty())
        );
    }

    #[test]
    fn hermes_orphan_still_emits_arguments_done_at_limit() {
        let tools = [serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "weather"}
        }))
        .unwrap()];
        let raw = r#"<tool_call>{"name":"weather","arguments":{"city":"Par"#;
        let mut responses = ResponsesToolCallStream::new(&tools, None, false);
        let mut emitter = ResponseStreamEmitter::new();
        responses.feed(raw, None, None, &mut emitter);
        let truncated = tool_calls::inkling_output_at_limit(raw, "length").is_some();
        let events = responses.finish(&mut [], &[], &mut emitter, "request", truncated);
        assert!(matches!(events.as_slice(), [
            ResponseStreamEvent::FunctionCallArgumentsDone { arguments, .. },
            ResponseStreamEvent::OutputItemDone { item: ResponseOutputItem::FunctionCall(call), .. }
        ] if call.status == ResponseItemStatus::Incomplete && arguments == &call.arguments));
    }

    #[test]
    fn inkling_arguments_reconcile_on_chat_and_responses_wires() {
        let tools = [serde_json::from_value(serde_json::json!({
            "type": "function", "function": {"name": "get_weather"}
        }))
        .unwrap()];
        for expected_args in [r#"{"city":"Paris"}"#, r#"{"city": "Paris"}"#] {
            let raw = format!(
                "<|message_model|>get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{expected_args}}}<|end_message|>"
            );
            let mut chat = ChatToolCallStream::new(&tools, None, false);
            let mut responses = ResponsesToolCallStream::new(&tools, None, false);
            let mut emitter = ResponseStreamEmitter::new();
            let mut chunks = Vec::new();
            let mut events = Vec::new();
            for fragment in raw.as_bytes().chunks(1) {
                let token = std::str::from_utf8(fragment).unwrap();
                chat.feed(token, None, None, "request", "model", &mut chunks);
                events.extend(responses.feed(token, None, None, &mut emitter));
            }
            assert!(
                chunks.is_empty(),
                "Inkling chat frames must stay buffered until finish()"
            );
            let (parsed, origins) =
                tool_calls::parse_tool_calls_for_stream(&raw, Some(&tools), false);
            let mut parsed = parsed.tool_calls;
            assert_eq!(parsed.len(), 1);
            let mut response_calls = parsed.clone();
            chunks.extend(chat.finish(&mut parsed, &origins, "request", "model"));
            events.extend(responses.finish(
                &mut response_calls,
                &origins,
                &mut emitter,
                "request",
                false,
            ));
            let chat_arguments: Vec<_> = chunks
                .iter()
                .flat_map(|chunk| chunk.choices[0].delta.tool_calls.iter().flatten())
                .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                .filter(|delta| !delta.is_empty())
                .collect();
            let response_arguments: Vec<_> = events
                .iter()
                .filter_map(|event| match event {
                    ResponseStreamEvent::FunctionCallArgumentsDelta { delta, .. } => {
                        Some(delta.as_str())
                    }
                    _ => None,
                })
                .collect();
            for fragments in [chat_arguments, response_arguments] {
                assert!(
                    fragments.len() > 1,
                    "expected multi-delta for {expected_args}"
                );
                assert_eq!(fragments.concat(), expected_args);
            }
            assert!(events.iter().any(|event| matches!(event,
                ResponseStreamEvent::FunctionCallArgumentsDone { arguments, .. }
                if arguments == &response_calls[0].arguments)));
        }
    }
}
