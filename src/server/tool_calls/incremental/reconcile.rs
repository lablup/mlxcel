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

//! End-of-generation reconciliation for the incremental streamer (#2396).
//!
//! Used by: tool_calls::incremental

use super::{Family, IncrementalToolCallStreamer};
use crate::server::tool_calls::types::{ParsedToolCall, ToolCallFormat};

/// How the end-of-generation emission handles one parsed call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinalCallPlan {
    /// Position in the parsed call list.
    pub parsed_index: usize,
    /// The `index` / output slot the call is emitted under.
    pub index: usize,
    /// Position in [`IncrementalToolCallStreamer::calls`] when this call was
    /// streamed and agrees with the parse by origin and name.
    pub streamed: Option<usize>,
    /// For a streamed call: the rest of the final `arguments` after what was
    /// already sent, or `None` when the sent text is not a prefix of the final
    /// arguments (the call disagrees; no further delta is sent).
    pub remainder: Option<String>,
}

/// Result of [`IncrementalToolCallStreamer::plan_final`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FinalPlan {
    /// One entry per parsed call, in parsed order.
    pub calls: Vec<FinalCallPlan>,
    /// Streamed calls with no agreeing parsed call (positions in
    /// [`IncrementalToolCallStreamer::calls`]).
    pub orphans: Vec<usize>,
}

impl IncrementalToolCallStreamer {
    /// Reconcile the streamed calls with the authoritative parse.
    ///
    /// Match by index and name. Inkling cannot be matched by index alone:
    /// without frame origins, its starts are treated as orphans.
    pub fn plan_final(&self, parsed: &mut [ParsedToolCall], request_id: &str) -> FinalPlan {
        self.plan_final_with_origins(parsed, &[], request_id)
    }

    /// Inkling origins correspond to the tool-filtered final calls in order.
    /// Matching the frame rather than the parsed ordinal prevents a malformed
    /// frame from claiming a valid sibling's streamed id.
    pub(crate) fn plan_final_with_origins(
        &self,
        parsed: &mut [ParsedToolCall],
        inkling_starts: &[usize],
        request_id: &str,
    ) -> FinalPlan {
        self.reconcile(parsed, inkling_starts, request_id, true, true)
    }

    /// Reconcile buffered Inkling fragments for Chat and Messages against the
    /// authoritative parse, preserving wire spelling when both complete JSON
    /// objects are semantically identical so multi-delta boundaries survive
    /// compact re-serialization.
    pub(crate) fn plan_buffered(
        &self,
        parsed: &mut [ParsedToolCall],
        inkling_starts: &[usize],
        request_id: &str,
    ) -> FinalPlan {
        self.reconcile(parsed, inkling_starts, request_id, true, true)
    }

    /// [`Self::plan_final_with_origins`] without its diagnostics and without
    /// adopting the streamed ids: the binding of a parse to the calls a
    /// stream sent reads the plan before any route does (#4084).
    pub(crate) fn plan_quiet(
        &self,
        parsed: &[ParsedToolCall],
        inkling_starts: &[usize],
    ) -> FinalPlan {
        self.reconcile(&mut parsed.to_vec(), inkling_starts, "", true, false)
    }

    /// The wire index of a start the streamer discarded, if any.
    pub(crate) fn discarded_index(&self) -> Option<usize> {
        self.discarded_index
    }

    /// The format of the family the stream committed to with its first call.
    pub(crate) fn committed_format(&self) -> Option<ToolCallFormat> {
        self.family.map(|family| match family {
            Family::HermesJson => ToolCallFormat::Hermes,
            Family::Inkling => ToolCallFormat::Inkling,
            Family::Qwen3Coder => ToolCallFormat::Qwen3Coder,
            Family::Mistral => ToolCallFormat::Mistral,
            Family::Llama3 => ToolCallFormat::Llama3,
            Family::DeepSeekV4 => ToolCallFormat::DeepSeekV4,
            Family::Granite => ToolCallFormat::Granite,
        })
    }

    fn reconcile(
        &self,
        parsed: &mut [ParsedToolCall],
        inkling_starts: &[usize],
        request_id: &str,
        preserve_wire_spelling: bool,
        log: bool,
    ) -> FinalPlan {
        let mut matched = vec![false; self.calls.len()];
        let reserved = usize::from(self.discarded_index.is_some());
        let mut next_free = (parsed.len() + reserved).max(self.ordinals);
        let mut plan = FinalPlan::default();
        for (i, call) in parsed.iter_mut().enumerate() {
            // A discarded start cannot be retracted or reused. Shift its valid
            // siblings together so their wire indices still reflect parsed order.
            let index = i + usize::from(self.discarded_index.is_some_and(|slot| i >= slot));
            // Inkling omits invalid frames from the final parse. A parsed
            // ordinal (or even matching name and arguments) cannot identify
            // which sibling originally occupied a wire slot.
            let (index, streamed) =
                if !inkling_starts.is_empty() || self.family == Some(Family::Inkling) {
                    let pos = inkling_starts
                        .get(i)
                        .and_then(|start| self.inkling_starts.binary_search(start).ok());
                    if let Some(pos) = pos {
                        (self.calls[pos].index, Some(pos))
                    } else if self.call_position(index).is_some() {
                        next_free += 1;
                        (next_free - 1, None)
                    } else {
                        (index, None)
                    }
                } else {
                    (index, self.call_position(index))
                };
            let entry = match streamed {
                Some(pos) if self.calls[pos].name == call.name => {
                    matched[pos] = true;
                    let sent = &self.calls[pos].sent;
                    call.id = Some(self.calls[pos].id.clone());
                    // Inkling's final parser reserializes the object. Preserve the
                    // exact wire spelling when both complete objects agree.
                    if preserve_wire_spelling
                        && self.family == Some(Family::Inkling)
                        && !call.arguments.starts_with(sent.as_str())
                        && let Ok(wire) = serde_json::from_str::<serde_json::Value>(sent)
                        && serde_json::from_str::<serde_json::Value>(&call.arguments).ok()
                            == Some(wire)
                    {
                        call.arguments.clone_from(sent);
                    }
                    let remainder = call
                        .arguments
                        .strip_prefix(sent.as_str())
                        .map(str::to_string);
                    if remainder.is_none() && log {
                        tracing::warn!(
                            target: "mlxcel::tool_calls",
                            request_id,
                            index = i,
                            name = call.name.as_str(),
                            "streamed tool-call arguments disagree with the final parse; \
                             no further argument deltas for this call"
                        );
                    }
                    FinalCallPlan {
                        parsed_index: i,
                        index,
                        streamed: Some(pos),
                        remainder,
                    }
                }
                Some(pos) => {
                    if log {
                        tracing::warn!(
                            target: "mlxcel::tool_calls",
                            request_id,
                            index = i,
                            streamed_name = self.calls[pos].name.as_str(),
                            parsed_name = call.name.as_str(),
                            "streamed tool-call name disagrees with the final parse; \
                             emitting the parsed call under a new index"
                        );
                    }
                    next_free += 1;
                    FinalCallPlan {
                        parsed_index: i,
                        index: next_free - 1,
                        streamed: None,
                        remainder: None,
                    }
                }
                None => FinalCallPlan {
                    parsed_index: i,
                    index,
                    streamed: None,
                    remainder: None,
                },
            };
            plan.calls.push(entry);
        }
        for (pos, matched) in matched.iter().enumerate() {
            if !matched {
                let call = &self.calls[pos];
                if log && (Some(call.index) == self.discarded_index || call.index >= parsed.len()) {
                    tracing::warn!(
                        target: "mlxcel::tool_calls",
                        request_id,
                        index = call.index,
                        name = call.name.as_str(),
                        parsed_calls = parsed.len(),
                        "streamed tool call is missing from the final parse"
                    );
                }
                plan.orphans.push(pos);
            }
        }
        plan
    }
}
