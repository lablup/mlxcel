# OpenAI Responses API subset (`/v1/responses`)

`mlxcel serve` and `mlxcel-server` expose a substantial subset of OpenAI's
Responses API — synchronous and streaming `client.responses.create(...)`,
background jobs with replayable SSE streams, conversation compaction
(`/v1/responses/compact` and automatic compaction), `input_items`/`input_tokens`,
and a server-side MCP tool loop — when `base_url` points at the mlxcel server,
though it is not a full implementation of every OpenAI Responses feature.

Implementation source map:

| Module | Responsibility |
|--------|----------------|
| `src/server/types/responses_request.rs` | Request types. |
| `src/server/types/responses_response.rs` | Response types. |
| `src/server/types/responses_stream.rs` | SSE event enum. |
| `src/server/responses_translator.rs` | Responses ↔ chat-completions translation. |
| `src/server/responses_store.rs` | In-memory response store. |
| `src/server/conversation_store.rs` | In-memory conversation transcript store. |
| `src/server/routes/responses.rs` | Route handlers. |
| `src/server/routes/responses_run.rs` | One streamed generation, driven into an event sink. |
| `src/server/routes/responses_background.rs` | Background job admission and lifecycle. |
| `src/server/routes/responses_background_sink.rs` | Background event sink and terminal recording. |
| `src/server/responses_background_events.rs` | Replayable event log of a streamed background response. |
| `src/server/routes/responses_background_stream.rs` | SSE readers of that log: the streamed create and `GET ...?stream=true`. |
| `src/server/responses_compaction.rs` | Compaction capsule, replay, selection and summarization core. |
| `src/server/routes/responses_compact.rs` | `POST /v1/responses/compact` handler. |
| `src/server/mcp/` | MCP server configuration, stdio JSON-RPC client, runtime and approval registry. |
| `src/server/routes/responses_mcp.rs`, `responses_mcp_loop.rs`, `responses_mcp_round.rs` | The server-side MCP tool loop on `POST /v1/responses`. |

## Implemented endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/responses` | Create a response: non-streaming, streaming, or as a background job (`background: true`, see [Background mode](#background-mode)). |
| GET | `/v1/responses/{id}` | Retrieve a stored response, or poll a background response. |
| GET | `/v1/responses/{id}/input_items` | List the stored inputs for this turn. Pass the returned `data` array back as `input`. The list has `has_more: false`; `first_id` and `last_id` are null when the corresponding items have no id. |
| GET | `/v1/responses/{id}?stream=true&starting_after=N` | Replay and tail the events of a streamed background response after `sequence_number` `N` (all of them without `starting_after`); see [Streaming and resuming](#streaming-and-resuming). |
| DELETE | `/v1/responses/{id}` | Delete a stored response. A background response that has not finished returns `400`; cancel it first. |
| POST | `/v1/responses/{id}/cancel` | Cancel a background job or an in-flight foreground stream. A background job answers with its full final Response object (`status: "cancelled"`), the same object a following `GET` and a repeated cancel return; see [Background mode](#background-mode). A foreground stream answers with a minimal `{id, object, status: "cancelled"}` envelope and ends with `response.completed` whose `response.status` is `cancelled`; once stored, a repeated cancel returns the stored object. A response that already finished otherwise returns `400 invalid_request_error` and keeps its result. |
| POST | `/v1/responses/compact` | Summarize older turns into a `compaction` item; see [Conversation compaction](#conversation-compaction). |
| POST | `/v1/responses/input_tokens` | Count the prompt tokens a body would prefill; see `docs/llama-server-compat.md`. |

The following aliases are also mounted without `/v1`:
`/responses`, `/responses/{id}`, `/responses/{id}/cancel`,
`/responses/compact`, and `/responses/input_tokens`.

The `input_items` route requires the `/v1` prefix. It returns 404 for an unknown response and 400 when storage is disabled. A `store: true` background response lists its inputs while it is `queued` or `in_progress`; a `store: false` one returns 404. The route always returns every item of the turn in stored order: the OpenAI list parameters `limit`, `order`, `after` and `include` are accepted but ignored.

## Quickstart

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-local")

resp = client.responses.create(
    model="gemma-4-E2B-it-qat-4bit",
    input="Reply with: hello",
    max_output_tokens=64,
)
print(resp.status)
print(resp.output_text)

with client.responses.stream(
    model="gemma-4-E2B-it-qat-4bit",
    input="Count to 5.",
    max_output_tokens=64,
) as stream:
    for event in stream:
        print(event.type, getattr(event, "delta", ""))
    final = stream.get_final_response()
    print(final.usage)
```

## Supported request fields

| Field | Status | Notes |
|-------|--------|-------|
| `model` | required | Must match the loaded model alias/path accepted by the server. |
| `input` | supported | String or typed input item array. |
| `instructions` | supported | Prepended as a system-style message; not inherited through `previous_response_id`. |
| `tools` | function, namespace, `mcp` opt-in | `{"type":"function", ...}` is always accepted. `{"type":"mcp", ...}` is accepted when the server runs with `--mcp-tools`; see [MCP tools](#mcp-tools-server-side-tool-loop). |
| `tool_choice` | supported | `auto`, `none`, `required`, or a named function. `required` and the named form are enforced, not just accepted; see [Tool choice enforcement](#tool-choice-enforcement). |
| `parallel_tool_calls` | accepted | Forwarded to existing tool-call handling. |
| `text.format` | supported subset | `text` and `json_schema` shapes are handled through existing structured-output code. |
| `reasoning` | supported subset | `reasoning.effort` is echoed unchanged and feeds the same template controls as chat-completions `reasoning_effort`: `none`, `off`, `disabled`, `false`, and `0` (case-insensitive after trimming) disable `enable_thinking`; other values enable thinking and are forwarded verbatim as `reasoning_effort`, or as `reasoning_strength` when that is the identifier the loaded template reads. The derived controls override server-wide template defaults per key. For a model that steers by reasoning effort in its weights (Raon-1 mini, see [supported models](supported-models.md)), `reasoning.effort` also reaches the model and must be one of its levels (`none`, `low`, `medium`, `high`, `xhigh`, `max`); any other value returns 400 with that set. `summary` remains model/runtime dependent. |
| `conversation` | supported | String id or `{ "id": "..." }`; uses in-memory conversation store. |
| `previous_response_id` | supported | Rehydrates stored prior input/output items. Mutually exclusive with `conversation`. |
| `store` | supported | Defaults to `true`; `false` skips persistence. A background response needs the response store; with `false` its final object stays readable by polling for `--responses-background-ephemeral-ttl-secs`. |
| `stream` | supported | Streams typed SSE events. |
| `max_output_tokens` | supported | Must be greater than zero. |
| `max_tool_calls` | supported | Soft cap on emitted function-call items. In the MCP tool loop it caps the MCP calls that run; a response that asks for more ends `incomplete` with reason `max_tool_calls`. |
| `temperature`, `top_p`, `top_logprobs` | supported subset | Mapped to chat-completions sampling fields. |
| `metadata` | supported | Maximum 16 entries. |
| `prompt_cache_key` | accepted | Forwarded to prompt-cache plumbing. |
| `cache_salt` | supported | Partitions prompt-prefix reuse by tenant; see [Tenant isolation with `cache_salt`](server-features.md#tenant-isolation-with-cache_salt). Never echoed in the response object. |
| `user`, `safety_identifier` | accepted | `user` is used when both are present; `safety_identifier` is used as a fallback. |
| `background` | supported | `true` returns a `queued` response at once and runs the generation as a job; see [Background mode](#background-mode). With `stream: true` the events are streamed and can be resumed. |
| `truncation` | only `disabled` | Other values, including `auto`, return 400. |
| `service_tier` | accepted | Echoed/ignored; no scheduling tier is implemented. |
| `context_management` | supported subset | `[{"type":"compaction","compact_threshold":N}]` enables automatic compaction; see [Automatic compaction](#automatic-compaction). `[]` or `null` disables it. |

A namespace groups client functions. For example,
`{"type":"namespace","name":"ns","tools":[{"type":"function","name":"a"}]}`
exposes `ns__a` to the model. The returned function call has `name: "a"` and
`namespace: "ns"`, even at the output limit. Preserve both when replaying it.
A non-array `tools` value or two different origins for the same flattened
name yield a 400 error.

## Input items

Phase 1 supports these typed items:

```jsonc
[
  {"type":"message", "role":"user", "content":"hello"},
  {"type":"message", "role":"system", "content":[{"type":"input_text", "text":"sys"}]},
  {"type":"message", "role":"user", "content":[{"type":"input_image", "image_url":"data:image/png;base64,...", "detail":"high"}]},
  {"type":"function_call", "call_id":"call_abc", "name":"f", "arguments":"{}"},
  {"type":"function_call_output", "call_id":"call_abc", "output":"ok"},
  {"type":"function_call_output", "call_id":"call_img", "output":[{"type":"input_text", "text":"captured"}, {"type":"input_image", "image_url":"data:image/png;base64,..."}]},
  {"type":"reasoning", "content":[{"type":"reasoning_text", "text":"..."}]},
  {"type":"compaction", "id":"cmp_...", "encrypted_content":"..."}
]
```

A `compaction` item is the capsule `POST /v1/responses/compact` returns; see [Conversation compaction](#conversation-compaction) for how it replays.

The MCP tool loop adds four more: `mcp_approval_response` (the answer to an approval request, accepted only with `--mcp-tools`), and `mcp_list_tools`, `mcp_call` and `mcp_approval_request`, which are the loop's own output items sent back as history. A replayed `mcp_call` renders as a function call with its stored result and is never run again. See [MCP tools](#mcp-tools-server-side-tool-loop).

`developer` role is treated like `system`. Reasoning input items are accepted and forwarded: the text content is buffered and attached to the parallel `reasoning` field of the following assistant turn. Chat templates that render `message.get('reasoning')` (such as Gemma 4) receive it there. The `preserve_thinking` kwarg controls whether the field survives the rolling-checkpoint strip: `false` (the default, unless the prompt cache is on) drops prior-turn reasoning along with any inline `<think>` blocks; `true` retains it.

Message items and array-valued `function_call_output.output` fields accept the Responses-native part spellings alongside mlxcel's existing chat-completions spellings:

| Part | Fields | Behavior |
|------|--------|----------|
| `input_text` | `text: string` | Mapped to a chat-completions `text` part. |
| `input_image` | `image_url: string`, optional `detail: "auto" \| "low" \| "high"` | Mapped to an `image_url` part; URLs and data URIs use the existing media pipeline. |
| `input_image` with only `file_id` | `file_id: string` | Rejected with 400 because this server has no uploads store; provide `image_url` instead. |
| `input_file` | any Responses file fields | Rejected with a named 400; PDF and document ingestion are not implemented. |
| `text`, `image_url`, `video_url`, `input_audio` | existing chat-completions shapes | Accepted unchanged; execution still depends on the loaded model's media support. |

A string-valued function output is unchanged. In an array-valued function output, text parts are joined with newlines in the tool message, non-text/non-image parts are retained as JSON text, and image parts are emitted in order as an immediately following user image turn. The tool message ends with `[Image output attached in the next message]` when that follow-up is present. Images on user message items remain in place; images on assistant, system, or developer message items are likewise moved to an immediately following user turn because supported chat templates render image placeholders on user turns.

A request with no effective input is rejected with 400 before any model
dispatch: an empty `input` array, a blank/whitespace-only string or `text`
part, and no image/video/audio, tool call, or reasoning content anywhere in
the translated conversation (including history pulled in through
`previous_response_id` / `conversation`) all trigger the same
`invalid_request_error`. A blank `input` combined with non-empty
`instructions` still passes, since `instructions` becomes a real system
message in the rendered conversation. The same check applies to
`/v1/chat/completions`. `/v1/completions` (the raw-prompt legacy endpoint) is
a deliberate exception: it rejects a whitespace-only prompt with the same 400
`invalid_request_error`, but allows a fully empty prompt through, since
unconditional generation from BOS is a legitimate base-model use case on a
route that has no chat-template scaffolding to be empty around (issue #806).

## Response shape

Responses use an OpenAI-like object shape:

```jsonc
{
  "id": "resp_...",
  "object": "response",
  "created_at": 1234.0,
  "completed_at": 1235.0,
  "status": "completed",
  "model": "...",
  "output": [
    {"type":"reasoning", "id":"rs_...", "status":"completed", "content":[...]},
    {"type":"function_call", "id":"fc_...", "call_id":"call_...", "name":"...", "arguments":"{}", "status":"completed"},
    {"type":"message", "id":"msg_...", "role":"assistant", "status":"completed", "content":[...]}
  ],
  "output_text": "...",
  "usage": {
    "input_tokens": 12,
    "output_tokens": 34,
    "total_tokens": 46,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0}
  }
}
```

Several request fields are echoed back when present. Treat this as compatibility
surface, not as proof that every echoed field changes runtime behavior.

## mlxcel extension fields

mlxcel adds a small number of non-OpenAI fields to its response bodies. Each is optional and omitted (`skip_serializing_if`) unless the loaded model produces it. The convention started with `reasoning_content` on Chat Completions (mirroring vLLM), which now also carries an identical `reasoning` alias by default for OpenRouter-style clients. The alias is limited to Chat Completions and can be disabled with `--reasoning-alias-field none` or `MLXCEL_REASONING_ALIAS_FIELD=none`; Responses API reasoning continues to use its native `response.reasoning_text.delta` events and is unchanged. The extension convention also covers:

- A generated Response reports `timings` with prompt, cached and generated
  token counts, durations, rates and MLX `peak_memory` in decimal GB.
  `peak_memory` is the process-wide MLX high-water mark since the server
  started (model load and concurrent requests included), not a
  per-response figure. Draft
  counters appear only when a drafter ran. The stored response preserves
  the block, and `response.completed` also carries it at the event level.
  Queued and initial objects have no timings. The server does not report
  single-generation timings for the server-side MCP tool loop or for
  compaction responses.
- `choices[0].message.florence2_result` on non-streaming
  `POST /v1/chat/completions` (issue #1073): the structured form of a
  Florence-2 task answer, present only when the loaded model is Florence-2.
  `message.content` carries the same answer as the human-readable text the
  CLI prints; this field carries the parsed coordinates as JSON so a client
  does not have to re-parse the formatted string. The object is
  `{"task": "<OD>", "kind": "bboxes" | "text" | "quad_boxes" | "polygons" |
  "bboxes_or_polygons", ...}` with the coordinate arrays under upstream
  mlx-vlm / HuggingFace key names (`bboxes`, `quad_boxes`, `polygons`,
  `labels`, `bboxes_labels`, `polygons_labels`); coordinates are pixels in
  the original image extent. Streaming chat responses and `/v1/responses`
  return the rendered text only; the structured field is a non-streaming
  chat-completions surface.

## Streaming events

SSE frames are typed and include a monotonic `sequence_number` per response.
Phase 1 emits events such as:

- `response.created`
- `response.in_progress`
- `response.output_item.added`
- `response.content_part.added`
- `response.output_text.delta`
- `response.output_text.done`
- `response.content_part.done`
- `response.output_item.done`
- `response.function_call_arguments.delta`
- `response.function_call_arguments.done`
- `response.reasoning_text.delta`
- `response.reasoning_text.done`
- `response.completed` (a stream stopped by a cancel call or a client disconnect also ends with this event: `response.status` is `cancelled` and `completed_at` is null, so clients must check `status`)
- `mlx.compaction.started`, `mlx.compaction.completed` (MLX extension, only after an automatic compaction; see [Automatic compaction](#automatic-compaction))
- `response.mcp_list_tools.in_progress` / `.completed` / `.failed`, `response.mcp_call.in_progress` / `.completed` / `.failed`, `response.mcp_call_arguments.delta` / `.done` (only in the [MCP tool loop](#mcp-tools-server-side-tool-loop))
- failure/incomplete/error events on error paths

Reasoning streams as `response.reasoning_text.delta` events inside a `reasoning` output item, ahead of the message item, and never as `output_text`. This holds when the chat template primes an open thinking block (for example a generation prompt ending in `<think>\n`), where the model writes only the close marker: the stream starts inside the reasoning item, as the non-streaming split does.

Harmony (GPT-OSS) replies surface their `analysis` channel as the same `reasoning` output item, with or without tool calls, and `usage.output_tokens_details.reasoning_tokens` is the token count of that reasoning text, identical for streaming and non-streaming requests. Multiple analysis or `<think>` segments are accumulated through the same streaming filter in both response modes, without parser-added separators or dropped later segments. It is 0 when the reply has no reasoning.

On a request that declares `tools`, a non-streamed reply splits its reasoning with the same bare-call rules as the stream (#4044): a `<think>...</think>` block inside a bare `<function=` or `<invoke name=` call that owns the reply stays in the call's arguments and is not a `reasoning` item, and on a request whose prompt did not prime an open thinking block a lone `</think>` inside a call's arguments is argument text. A request without `tools` uses the same primed-state rule for its close marker (#4067). A bare block the stream suppresses as a call but the parse rejects, such as an undeclared `<function=nope>` before a lone `</think>`, is not a `reasoning` item either (#4072). A `<tool_call>` wrapping a `<function=` block with no `</function>` ends at its `</tool_call>`, so the text after it is part of the output text on both paths, and with `tools` declared the stream drops whitespace in front of the first output text as the non-streamed reply trims it (#4078). A literal `</tool_call>` spelled inside the arguments of a `<tool_call>`-wrapped call (Functionary or Qwen3-Coder body) ends the block on the final parse, as it already did on the stream and for Hermes JSON calls, so such a call is cut where it used to parse (Qwen4 is unaffected, its spelled markers are masked before the parse). Since #4082 the non-streamed output text is the stream's filter run over the whole reply, so it matches the concatenated `response.output_text.delta` events; on a request without `tools` the stream now drops the whitespace in front of the first output text too, as the non-streamed reply trims it. The one exception is an unprimed reply with a lone `</think>` and no call block, whose non-streamed text starts after the close.

Function calls stream while they are generated for the formats `/v1/chat/completions` streams incrementally (Hermes / Qwen JSON, Mistral `[ARGS]` and JSON list, Llama 3 JSON, Granite `<|tool_call|>` lists, Qwen3-Coder XML, DeepSeek-V4 DSML; see `docs/server-features.md`). Once a call's name is complete, any open reasoning or message item is closed and a `function_call` item is added with `status: "in_progress"` and empty `arguments`; `response.function_call_arguments.delta` events then carry the argument fragments. After generation, `response.function_call_arguments.done` and `response.output_item.done` carry the authoritative parsed arguments, and the call keeps its streamed `call_id` in the completed response. For a streamed request that parses tool calls, `response.completed` (and the copy stored for `previous_response_id`) is built from the items the stream sent: same item ids and `output_index` order, each message segment as its own `message` item (prose before and after a call are two items), function calls with their streamed `fc_` id, `call_id` and parsed arguments, and `output_text` as the concatenation of the message segments. If the streamer panics on a fragment, it is contained and the remaining arguments arrive from the final parse. Non-streaming responses are unchanged. A turn cut off at the output limit has status `incomplete`, and a JSON-family call it ended inside is listed with the arguments the stream sent, which may not be valid JSON; the MCP tool loop does not run such a call. For Hermes, Granite, Mistral and Llama 3, object `arguments` are the model's raw JSON text, not a re-serialization. A streamed call that the final parse does not confirm is logged at `warn` with the response id and closed as `incomplete`; the parsed calls are then emitted as separate items. Other formats emit each call as one `output_item.added`, one argument delta, `.done`, and `output_item.done` after generation, as before.

## Background mode

`POST /v1/responses` with `"background": true` returns HTTP 200 at once with a `queued` response and runs the generation as a job on the server. Poll `GET /v1/responses/{id}` until `status` is terminal.

```bash
curl -s http://127.0.0.1:8080/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"local","input":"Write a haiku about rain.","background":true}'
# {"id":"resp_...","status":"queued","background":true,"output":[],...}
curl -s http://127.0.0.1:8080/v1/responses/resp_...
# status: queued -> in_progress -> completed
```

| Status | Meaning |
|--------|---------|
| `queued` | Admitted; generation has not started. Media decoding, automatic compaction and the wait for a generation slot happen here. |
| `in_progress` | The model started prefilling or generating. |
| `completed`, `incomplete` | Finished, with the same `output`, `usage` and `incomplete_details` a foreground response carries. |
| `failed` | `error` holds `{code, message}`. `code` is `server_error`, `server_overloaded` (the queue was full when the job tried to start), or `invalid_prompt` (a media read, the prompt render or automatic compaction refused the request). |
| `cancelled` | `POST /v1/responses/{id}/cancel` stopped the job. |

Every object of a background response carries `"background": true`; a foreground response has no `background` key. Until the job is terminal, `output` is `[]` and `usage` is all zeros: polling does not expose partial output.

What create answers:

- `400 invalid_request_error` for everything a foreground request is refused for before generation (malformed fields, unsupported media, invalid sampling or tool parameters, an invalid schema, an unknown `previous_response_id`), and also when the response store is disabled, when `stream` is `true` and `--responses-background-event-log-bytes` is `0`, or when `--responses-background-max-jobs`, the response store entry limit, or `--responses-store-max-bytes` is `0`. No job is created.
- `429` with `error.code: "rate_limit_exceeded"` when `--responses-background-max-jobs` jobs are already active, or when the active jobs fill `--responses-store-max-bytes`. Retry after a job finishes.
- `503` when the generation queue is full, as for a foreground request.

Cancelling a job: `POST /v1/responses/{id}/cancel` returns the job's final Response object with `status: "cancelled"`, byte for byte what a following `GET` returns, so `client.responses.cancel()` gets a full object.

- A `queued` job is recorded `cancelled` at once with `output: []` and `completed_at: null`, and never starts generating. Work the job had started before generation (automatic compaction, video frame extraction, request preparation) is abandoned, as for a foreground client that disconnects; a compaction summary or video decode that is already running finishes that one step.
- An `in_progress` job stops at its next token. The reply waits up to 5 seconds for it and carries the output generated so far. A job that does not stop in time is recorded `cancelled` with `output: []`; whatever it produces later is discarded.
- A repeated cancel returns the same object.
- A job that finished as `completed`, `incomplete` or `failed` before the cancel took effect returns `400 invalid_request_error` (`response '<id>' has already finished and cannot be cancelled`) and keeps its result. The reply never says `cancelled` for a response that `GET` reports otherwise.
- `store: false` jobs behave the same for as long as the final object is readable.
- An unknown id returns `404`.

A cancelled job stops counting against `--responses-background-max-jobs` when its final object is recorded, which is before the cancel reply.

Interactions:

- Dropping the create connection or a poll cancels nothing. Only the cancel endpoint stops a job.
- `store` omitted or `true`: the final object becomes a stored response and follows `--responses-store-ttl-secs` and LRU eviction like a foreground one.
- `store: false` is allowed. The final object is then readable by polling for `--responses-background-ephemeral-ttl-secs` and cannot be used as `previous_response_id`.
- `previous_response_id` that names a job that has not finished returns `400` with `previous response '<id>' has not finished (status: <status>)`. Once the job is terminal it chains like any stored response.
- `conversation` history is read when the job is created, and the turn is appended when the job finishes with output. A `failed` job appends nothing.
- `context_management` runs inside the job, so a compaction failure ends the job as `failed` instead of failing the create call.
- Media inputs are allowed. Whether the model supports a media kind is checked at create; reading and decoding happen inside the job, so a media file that cannot be read or decoded ends the job as `failed` with `invalid_prompt`.

### Streaming and resuming

`"background": true` with `"stream": true` answers with an SSE stream of the job's events, and the same events stay readable from the server afterwards. Every event carries a `sequence_number` that starts at 0 and increases by one, so a client that lost its connection resumes after the last one it received:

```bash
curl -N http://127.0.0.1:8080/v1/responses -H 'Content-Type: application/json' \
  -d '{"model":"local","input":"Write a haiku about rain.","background":true,"stream":true}'
# event: response.created      (sequence_number 0, status queued; carries the id)
# event: response.queued       (sequence_number 1)
# event: response.in_progress  (when the model starts)
# ... the same item and delta events a foreground stream sends ...
# event: response.completed
curl -N 'http://127.0.0.1:8080/v1/responses/resp_...?stream=true&starting_after=7'
# events 8, 9, ... then the live ones, closing after the terminal event
```

With the OpenAI Python SDK this is `client.responses.create(..., background=True, stream=True)` and `client.responses.retrieve(id, stream=True, starting_after=n)`.

- The stream ends with exactly one terminal event carrying the stored object: `response.completed`, `response.incomplete`, or `response.failed`. A cancelled job ends with `response.completed` whose `response.status` is `cancelled`. The foreground `response.error` event is not used for a job failure.
- After an automatic compaction, `response.in_progress` is followed by the two `mlx.compaction.*` events and the compaction item, as in the foreground.
- Any number of readers can stream the same response, each with its own cursor. Closing a stream ends that reader only; the job keeps running, and only the cancel endpoint stops it. Idle streams get the SSE comment ping (`--sse-ping-interval`).
- `X-Conversation-Id` is ignored on a background create: `starting_after` is the resume cursor.
- `GET /v1/responses/{id}?stream=true` without `starting_after` replays from the first event. `stream=false` or no `stream` returns the JSON object as before.
- The server keeps about `--responses-background-event-log-bytes` of events per response (default 4 MiB) and drops the oldest when the log is full; the terminal event is never dropped. A resume that asks for dropped events (a `starting_after` below the oldest retained `sequence_number` minus one, or no `starting_after` once the first event is gone) returns `400 invalid_request_error` naming the oldest retained `sequence_number`; retrieve the response with a plain GET instead. A reader that falls behind the retained window while streaming receives one `response.error` event with `code: "stream_events_evicted"` and the same message, and its stream ends.
- Other `400` answers: a `starting_after` that is not a non-negative integer, a `starting_after` past the newest `sequence_number` sent so far (on a finished response, past its terminal event), a `stream` that is not a boolean, a response whose event log was dropped for the store budget (the message says it is no longer retained), and a response that has no event log because it was not created with both `background: true` and `stream: true`. An unknown id returns `404`.
- The log lives as long as the response: it is counted in `--responses-store-max-bytes` and is freed when the response is evicted, deleted or expires (after `--responses-background-ephemeral-ttl-secs` for `store: false`), even while a client keeps a stream open without reading it; such a stream then receives the `response.error` event with `code: "stream_events_evicted"` and ends. A log too large to fit the store budget beside its response is dropped when the job finishes; streams waiting on the live tail still receive the terminal event.
- While a job runs, its log is counted in the store's byte accounting but not in the admission budget, so active logs can add up to `--responses-background-max-jobs` times `--responses-background-event-log-bytes` (256 MiB with the defaults) beside `--responses-store-max-bytes`. Size the two flags together on memory-constrained hosts.

`scripts/verify_responses_background.py` checks this behavior end to end with the official OpenAI Python SDK against a running server (create and poll, `store: false`, cancel, streaming, resume after a dropped stream, chaining, the job limit, and an RSS leak bound): `uv run --with openai python scripts/verify_responses_background.py --base-url http://127.0.0.1:8080/v1 --model <name>`. Pass `--expect-max-jobs N` for a server started with `--responses-background-max-jobs N` to include the 429 check, and `--jobs 200 --pid <server pid>` for the leak bound.

Jobs are held in memory. The single-model server does not drain them on exit: stopping or restarting the process loses queued and running jobs, and their ids return `404` afterwards. If the model worker exits while the process keeps running, its jobs end as `failed`.

### Serving roles

A response, running or stored, lives in the memory of the one process and the one loaded model that created it. How retrieve, delete and cancel find it depends on how the server is deployed.

**Single model and pipeline head.** One store serves every request. Nothing to configure.

**Multi-model router (`--models-dir`, `--models-preset`, the model cache).** Every loaded model has its own response store, built from the router's `--responses-store-*` and `--responses-background-*` flags when the model loads, so the limits apply per loaded model. Create selects the model with the JSON `model` field as usual.

Because the limits are per loaded model, the router can retain up to `--models-max` times the single-server amount: `--models-max` x (`--responses-store-max-bytes` + `--responses-background-max-jobs` x `--responses-background-event-log-bytes`). With the defaults (4 models, 256 MiB store, 64 jobs, 4 MiB event log) that is 4 x (256 MiB + 256 MiB) = 2 GiB in the worst case, and up to 4 x 64 = 256 background generation threads. `--models-max 0` (unlimited) removes the model-count factor, so lower the per-store flags when you run an unbounded pool.

- `GET` and `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` and `POST /v1/responses/{id}/cancel` (and the `/responses/...` aliases) need no `model`: the router asks each loaded model's store whether it knows the id and forwards the request to the one that does. This covers every form of retrieve, including `?stream=true` and `starting_after`, and it covers stored foreground responses and a foreground stream being cancelled as well as background jobs. The OpenAI SDK calls `client.responses.retrieve(id)`, `.cancel(id)`, `.delete(id)` and `.input_items.list(id)` therefore work unchanged.
- The lookup is in-process and read-only: it does not refresh a stored response's LRU position, does not load a model, and touches at most the loaded models, which `--models-max` bounds. Ids are random, so two models holding the same id is not expected; if it happens the first model in name order answers.
- An id no loaded model knows returns `404` with `error.type: "not_found"`, the same body the single-model server returns, instead of the router's `model name is missing from the request` 400.
- `?model=<name>` still works and skips the lookup: the named model answers, with `404` if it does not hold the id. On the cancel route the router accepts `?model=` in the query as well as `model` in a JSON body.
- A model with an active background job (`queued` or `in_progress`) is busy for eviction. Loading another model at `--models-max` never unloads it, neither through LRU eviction nor when it is named as the explicit eviction target; the load is refused with the usual capacity error when every loaded model is busy. The model becomes evictable again when its jobs reach a terminal state. Polling with `GET` does not count as use for LRU ordering; create and cancel do.
- `POST /models/unload` (and the WebUI unload action, removing the model, or stopping the router) still unloads a model that has active jobs. Each of those jobs ends at once as `failed` with `error.code: "server_error"` and the message `The model was unloaded before the response finished.`, without the output generated so far; the unload does not wait for them. A job whose cancel was already requested ends `cancelled` instead. Stream readers receive the `response.failed` event and their streams close. The store is dropped with the model, so after the unload every id it held, finished responses included, returns `404`. Reloading the model starts with an empty store. The jobs are ended when the unload starts draining the model, before it waits for in-flight requests: if that wait then times out (a foreground request outlasts the 30-second drain timeout) or the model's state changes underneath it, the unload fails and the model stays loaded in the draining state, refusing new requests, but its jobs have already ended `failed` and are not restarted. Retry the unload once the request finishes.
- Models in a router have no conversation store, so `conversation` is refused there as on a server started with `--conversation-store-max-entries 0`; chain with `previous_response_id` instead.

**Disaggregated front (`--node-role router`).** The front does not serve the Responses API. `POST /v1/responses` and `POST /responses` return `400 invalid_request_error` with `the disaggregated router does not serve /v1/responses; send Responses API requests, including background mode, to a serving node`, for foreground and background requests alike, and create no state. Send Responses requests to a server that runs the model.

**Behind an external load balancer.** Several mlxcel servers behind one address do not share responses. The balancer must send every retrieve, resume, delete and cancel for an id to the node that created it, for example by pinning the client (source address, cookie or a routing header) or by recording the node that answered the create call and routing by response id. A request that reaches another node gets `404`. Jobs do not migrate between nodes and are not written to disk.

## Response and conversation stores

The stores are in memory and are bounded by entry count, approximate retained
JSON bytes, and TTL. In router mode (`--models-dir`, `--models-preset`, the model
cache) the `--responses-*` flags apply to each loaded model's own store; see
[Serving roles](#serving-roles).

| Flag | Default | Env var | Notes |
|------|---------|---------|-------|
| `--responses-store-max-entries` | `1024` | `LLAMA_ARG_RESPONSES_STORE_MAX_ENTRIES` | `0` disables response persistence. |
| `--responses-store-max-bytes` | `268435456` | `MLXCEL_RESPONSES_STORE_MAX_BYTES` | Approximate retained-byte budget; `0` keeps the route enabled but immediately evicts stored responses. |
| `--responses-store-ttl-secs` | `3600` | `LLAMA_ARG_RESPONSES_STORE_TTL_SECS` | `0` disables TTL. |
| `--responses-background-max-jobs` | `64` | `MLXCEL_RESPONSES_BACKGROUND_MAX_JOBS` | Cap on concurrently active `background: true` responses; each holds one generation thread. `0` disables background mode. |
| `--responses-background-ephemeral-ttl-secs` | `600` | `MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS` | How long a finished `background: true` response created with `store: false` stays readable by polling. Must be at least `1`; `0` fails startup. |
| `--responses-background-event-log-bytes` | `4194304` | `MLXCEL_RESPONSES_BACKGROUND_EVENT_LOG_BYTES` | Byte budget of the replayable event log of one `background: true` response created with `stream: true`; the oldest events are dropped when it is full. `0` refuses `stream: true` on background responses. |
| `--conversation-store-max-entries` | `256` | `LLAMA_ARG_CONVERSATION_STORE_MAX_ENTRIES` | `0` disables conversations. |
| `--conversation-store-max-bytes` | `67108864` | `MLXCEL_CONVERSATION_STORE_MAX_BYTES` | Approximate retained-byte budget; `0` keeps the route enabled but immediately evicts transcripts. |
| `--conversation-store-ttl-secs` | `3600` | `LLAMA_ARG_CONVERSATION_STORE_TTL_SECS` | `0` disables TTL. |

Active background jobs are tracked outside the TTL and LRU limits, so a running job is never evicted. Their approximate bytes count against `--responses-store-max-bytes` at admission (a job that would push the active total past the budget is refused) but never evict stored responses. When a job finishes, its final object becomes a stored response. If that object alone is larger than `--responses-store-max-bytes`, a `failed` response with `error.code: "server_error"` and empty output is kept instead, so a poll still gets an answer. The final object of a `store: false` job is kept only for `--responses-background-ephemeral-ttl-secs` and is never usable as `previous_response_id`. Background jobs are in memory only and a restart loses them. Background mode is disabled when the job limit, the entry limit, or the byte budget is `0`.

When response storage is disabled, retrieve/delete/cancel-by-id and
`previous_response_id` chaining return an error. When conversation storage is
disabled, requests using `conversation` return an error.

## Chaining semantics

- `previous_response_id` loads the stored response's input items and output
  items as prior conversation history, then appends the new input.
- `conversation` loads and appends to an in-memory transcript by id.
- The two fields are mutually exclusive.
- `instructions` from the referenced prior response are not carried over.
- A `compaction` item anywhere in the combined history (stored input, stored
  output, or the new input) is expanded after the history is assembled. A
  response whose history held a capsule stores its instructions, that capsule
  and everything after it as its input, so later `previous_response_id` hops
  keep replaying the summary. An automatically compacted response stores its
  instructions as input and the capsule as its first output item, which
  replays the same way.

## Conversation compaction

`POST /v1/responses/compact` (alias `/responses/compact`) replaces older turns
with a model-written summary so a long agent session fits the context window
again. It is non-streaming and stores nothing.

Request body: `model`, `input` (string or item array), and optionally
`instructions`, `tools`, `max_output_tokens` (summary budget, default 1024,
1 to 16384) and `keep_tokens` (budget of the turns kept verbatim, default 1/16
of the per-slot context window, at most 8192). Sampling fields are accepted
as on `/v1/responses`. `stream: true`, `previous_response_id` and
`conversation` return 400: send the full history in `input`.

```jsonc
{
  "id": "resp_...",
  "object": "response.compaction",
  "created_at": 1760000000,
  "model": "...",
  "output": [
    {"type":"message", "role":"system", "content":"..."},
    {"type":"message", "role":"user", "content":"latest question"},
    {"type":"compaction", "id":"cmp_...", "encrypted_content":"eyJ2IjoxLC..."}
  ],
  "usage": {"input_tokens": 1830, "output_tokens": 212, "total_tokens": 2042, ...}
}
```

`output` holds the system and developer messages, the retained turns, and
exactly one `compaction` item. Version 1 also stores retained turns inside the
capsule, so the returned body can be larger than the original media payload.
The server rejects output that cannot fit its replay request limit; leave
additional room for new items. `usage` counts the one summary generation.
Continue the session by sending `[...output, <new items>]` to `/v1/responses`.
The request-level `instructions` applies to the compaction pass; resend it on
continuation if needed, or put persistent instructions in system/developer
input messages.
The retained turns appear in `output` and again inside the capsule, so that
body carries them twice. A client may send only the system and developer
messages plus the `compaction` item, followed by its new items, for the same
replay at a smaller body size.

**Selection.** System and developer messages are always kept in their roles.
The latest user message is always kept. The newest whole turns that fit
`keep_tokens` are kept; the newest turn is kept even when it alone exceeds the
budget. The budget is measured on the rendered kept context, so it also counts
the system and developer messages, `instructions` and template overhead. When
those alone exceed `keep_tokens`, no earlier turn fits and only the newest turn
(plus the latest user message) is kept. The history is split only before a
user message or right after the
output that closes the last open function call, so a `function_call` is never
separated from its `function_call_output`. A history that ends in a call
without an output keeps that whole tool group. Everything before the split is
summarized.

**Summarization.** The summarized prefix (with the system and developer
messages and `instructions`) is rendered through the model's chat template with
a fixed handoff instruction appended as a user turn, and one generation runs on
the same worker path as `/v1/responses`, at temperature 0, with thinking off
and without tools. Token counts use the `/v1/responses/input_tokens` path.
Successfully fetched image URLs are cached per compaction and reused for every
count and for the summary prompt. Media capability and image-count checks run
before prefetch; failed reads are left to the ordinary renderer for its error. A body with media is still counted on the
worker, so each count takes a worker slot as `/v1/responses/input_tokens` does.

**Failures.** None of these replaces any context:

| Condition | Status | Error |
|-----------|--------|-------|
| Input longer than one context window (this route summarizes in one pass; automatic compaction folds such a history, see [Automatic compaction](#automatic-compaction)) | 400 | `type: exceed_context_size_error`, `code: context_length_exceeded` |
| Summary prompt plus `max_output_tokens` exceeds the window | 400 | same |
| Summarized context is not shorter than the input | 400 | same |
| Compacted output exceeds the request body limit on replay | 400 | `invalid_request_error`; reduce retained media or `keep_tokens` |
| No safe split before the latest turn | 400 | `invalid_request_error` |
| Summary empty or stopped at `max_output_tokens` (this route does not retry) | 502 | `server_error` |

The error type matches the server's existing context-overflow error; the code
is OpenAI's, so either kind of client recognizes it.

**Capsule.** `encrypted_content` is base64url (no padding) of
`{"v":1,"summary":"...","retained":[<input items>]}`. Despite the OpenAI field
name it is not encrypted, by design: the client already holds the conversation
it summarizes, so confidentiality adds nothing, and an encryption or HMAC key
would not survive a server restart without new key storage. A capsule is
therefore treated as client data. It is bounded by the request body limit,
its retained items pass the same parser and validation as any `input` item,
and a capsule that nests another capsule is refused. A capsule that does not
decode, or whose `v` is not 1, returns 400 `invalid_request_error`.

**Replay.** When `input` (or chained history) contains a `compaction` item,
everything before the newest one is dropped except system and developer
messages (exact resent duplicates are kept once), and the capsule's summary (as an assistant message) and retained
items take its place, followed by the items after it. This applies to
`/v1/responses`, `/v1/responses/input_tokens`, and `/v1/responses/compact`
itself, so compacting an already compacted session folds the previous summary
into the new one.

Known limits:

- The split may summarize the most recent completed tool group away; upstream mlx-vlm always keeps that group verbatim.
- The summary replays as an assistant turn directly after the system and developer messages, so a chat template that requires the first non-system turn to be a user turn (Gemma, older Mistral) can reject the replayed prompt; upstream mlx-vlm uses the same ordering.

### Automatic compaction

A `/v1/responses` request (also `/responses`) opts in with:

```json
{"context_management": [{"type": "compaction", "compact_threshold": 24000}]}
```

Before generation the server counts the rendered input on the
`/v1/responses/input_tokens` path. The input is the full history: chained
`previous_response_id` or `conversation` items plus `input`, with any capsule
already expanded. When the count reaches `compact_threshold`, or leaves no room
for output in the context window, the history is compacted as
`POST /v1/responses/compact` does (same selection and default `keep_tokens`;
the summary budget and the multi-pass folding below differ), and generation
runs on the compacted context. The summary budget is 1/8 of the context
window, between 256 and 1024 tokens. A summary that reaches it is generated
once more with twice the budget, at most 1/4 of the window (512 and 1024
tokens at a 4096-token window, 1024 and 2048 at 8192 and above), and
fails with 502 `server_error` only if the retry reaches its budget too. Unused
`max_output_tokens` does not count toward the threshold. Compaction never runs
during generation.

Unlike `POST /v1/responses/compact`, automatic compaction also takes a history
longer than the context window. When the summarized prefix does not fit one
summary pass (its prompt plus the retry budget above the window, so a retry
never overflows it), it is folded in at most 8 passes. This also applies to a
history under the window whose prefix leaves no room for that budget. Each
pass summarizes the system and developer messages, the previous pass's
handoff, and the longest run of whole turns at
the front of what is left that fits one pass, split at the same safe points
as the selection above, so a `function_call` never leaves its
`function_call_output`. The last handoff becomes the summary. Every pass must
come out shorter than what it read, and the compacted context must leave room
for output; otherwise the request fails with `context_length_exceeded`, as it
does when a single turn is too long for one pass, when the newest turn alone
fills the window, or when 8 passes are not enough. A history above nine
context windows is refused before any pass runs, since 8 passes cannot fold it.
Each pass is one more
summary generation (two when it retries) before the answer starts; a
streamed request receives no bytes until every pass has finished.

The response `output` then starts with the `compaction` item, followed by the
generated items. `usage` counts the final generation only, not the summary
pass. A stored response keeps the system and developer messages as its input
and the capsule as its first output item, so a `previous_response_id`
continuation replays the summary and the retained turns, and compacts again
only when that continuation reaches the threshold. A `conversation` transcript
appends the new input and the output, capsule included, and replays the same
way. A client that resends its history can append the output normally, or keep
only the newest `compaction` item and everything after it.

For every request that carries `context_management`, compacted or not,
generation is capped at the smaller of the output limit (`max_output_tokens`
or the server default) and the context left after the prompt. A reply that
stops at that cap, or at `max_output_tokens`, returns `status: "incomplete"`
with `incomplete_details: {"reason": "max_output_tokens"}`, no `completed_at`,
and the cut-off message item marked `status: "incomplete"` (streaming ends with
`response.incomplete`). A limited reasoning budget above the capped limit is
lowered to one token below it, so the forced end of thinking still leaves room
for visible output. A server with no free slot answers 503 before any count.
Requests without `context_management` are unchanged:
no extra count, no cap, and a `length` stop still reports `completed`.

A streamed request that was compacted sends two MLX extension events after
`response.in_progress` and before the compaction item's
`response.output_item.added` (at `output_index` 0; generated items follow from
index 1, and `response.completed` lists the same items):

```text
event: mlx.compaction.started
data: {"type":"mlx.compaction.started","sequence_number":2,"response_id":"resp_...","input_tokens":5786}

event: mlx.compaction.completed
data: {"type":"mlx.compaction.completed","sequence_number":3,"response_id":"resp_...","input_tokens_before":5786,"input_tokens_after":854}
```

The counts describe the rendered input before and after compaction. Compaction
finishes before the stream opens, so both events arrive together after it;
they carry the counts, not live progress. No compaction means no events.

**Failures.** A compaction failure returns the same HTTP error as
`POST /v1/responses/compact` (see the table above) before any output is
generated, for streaming requests too, since the stream has not opened yet:
for example 400 `exceed_context_size_error` with code
`context_length_exceeded` for a newest turn that alone fills the window or a
summary that does not shorten the history. Nothing is generated from a context that would overflow. When
the history has no safe split (a single turn, or one unfinished tool group),
the request proceeds uncompacted if the input still leaves room for output, as
upstream mlx-vlm does, and fails with `context_length_exceeded` otherwise. A
malformed `context_management` (not an array, more than one entry, a `type`
other than `compaction`, or a `compact_threshold` that is not an integer from
1 to 100000000) returns 400 `invalid_request_error`.

See [Chat Completions and Messages compaction](#chat-completions-and-messages-compaction) for those routes.

### `compaction_trigger`

A terminal `{"type": "compaction_trigger"}` input item on `/v1/responses`
asks for the history above it to be summarized instead of answered (Codex's
shape). The response carries exactly one `compaction` item and no generated
item, and its `usage` describes the summary pass rather than an answer. Both
arms answer the same object: without `stream` the response is the JSON object,
and with `stream: true` the events are `response.created`,
`response.in_progress`, the item's `response.output_item.added` /
`response.output_item.done`, and `response.completed`, the generation path's
own order with no delta events. Every event names the same response id. The
first two events go out before the summary pass runs, so keepalive pings cover
a long summary; a pass that fails ends the stream with `response.failed`
carrying the error the JSON arm answers with as an HTTP status.

The retained turns live inside the capsule, as in the `/v1/responses/compact`
body, so `output` stays a single item. A trigger takes that route's inputs: the
full history in `input`, so `previous_response_id` and `conversation` return
400, as do an empty history, a trigger that is not the last item, a second
trigger, and `background: true` (the answer is synchronous). Nothing is stored,
matching `POST /v1/responses/compact`, so `store` has no effect. A trigger in
the input of `POST /v1/responses/compact` itself is a 400.

### Chat Completions and Messages compaction

The single-node server also compacts chat histories for
`POST /v1/chat/completions` and `POST /v1/messages`. It counts the rendered
prompt against the loaded model's effective per-request window. A chat
history that leaves no room for output triggers compaction. Either route
accepts the mlxcel request extension below to start earlier, once the input
count reaches the threshold.

```json
{"context_management": [{"type": "compaction", "compact_threshold": 24000}]}
```

Omit the field or send `null` to compact only at the window limit. Send
`"context_management": []` to bypass compaction and use the route's normal
prompt admission. Messages accepts the same array as Chat Completions.
The Responses-specific `compaction_trigger` input item is outside this
extension. On Messages, Anthropic's own object-shaped `context_management`
(the `edits` context editing beta) is ignored, as it was before compaction
existed: it neither fails validation nor disables compaction.

Compaction keeps the system instructions, the latest user turn and recent
whole turns. It preserves tool-call/result groups and uses the same
bounded folding as automatic Responses compaction. Each summary pass must
fit the window, and there can be at most eight passes. A history with no safe
split proceeds unchanged if it still fits. A latest turn that fills the
window or a handoff that fails to reduce the prompt produces an HTTP error
before the stream opens. Chat Completions reports `context_length_exceeded`
for an unfit context. Messages reports an Anthropic `invalid_request_error`
for the same condition. A summary request that does not fit names its figures:
`the summary request needs N prompt tokens plus M output tokens, above the
W-token context window; original context preserved`. A summary prompt with media
is counted after the worker expands it when the scheduler can check expanded
prompts; otherwise the prompt is counted before the summary runs, and the
message is the same.

To check these routes against a running server, start one with a small window and
run `./scripts/server_compaction_smoke.sh --port 8080` (add `--ctx-size 2048` when
`/props` does not report the window). It sends a history of about 1.5 times the
window to both routes, JSON and streaming, and expects a reply; it then repeats
the requests with `"context_management": []` and expects the route's normal 400.

The compacted prompt belongs to that request. Every later request supplies
its own messages. JSON and SSE carry the normal assistant reply and its
usage. The summary completes before the first response byte. On the batch
scheduler, the original generation checks the expanded media length during
admission. A fitting request continues with its prepared media. When compaction
is required, its search may resolve media again. Automatic media admission
depends on batch-scheduler support. Summary generation and final dispatch reuse
the prompts selected during compaction.

After successful compaction, the route caps the output and reasoning budgets
to fit the remaining window. Requests served without compaction use the
route's normal output limits and context-shift behavior. Prompt-inspection
and token-count endpoints count the supplied history.

## Tool choice enforcement

`tool_choice` is forwarded to the chat-completions pipeline unchanged, so the
four modes behave exactly as they do on `/v1/chat/completions`:

| `tool_choice` | tools rendered | prompt instruction | constraint | 400 when |
|---|---|---|---|---|
| absent / `"auto"` | all | none | none | never |
| `"none"` | none | none | none | never |
| `"required"` | all | "You must call one or more of the available functions ..." | forced call on grammar-capable formats | `tools` absent or empty |
| `{"type":"function","function":{"name":"f"}}` | only `f` | "You must call the 'f' function ..." | forced call to `f` on grammar-capable formats | `f` not declared, `type` not `function`, or empty name |

The instruction is appended to the first system message (this includes the
`instructions` field, which becomes the leading system message), otherwise to
the last user message, otherwise inserted as a new leading system message. The
stored request and the echoed fields are not modified.

Grammar-capable formats are the ones whose emitted call is a JSON object in a
fixed wrapper that can be read off the loaded chat template: Hermes / Qwen
(`<tool_call>`), Mistral Nemo (`[TOOL_CALLS]`), and Llama 3 (`<|python_tag|>`
or `"parameters":`). There the call is forced through the structured-output
grammar built from the tool schemas, and the response carries a call to a
declared function with `finish_reason: "tool_calls"` (a `function_call` output
item). Templates without a JSON wire shape (ATEM, Gemma 4, XML dialects such as
Qwen3-Coder and GLM, DeepSeek-V4 DSML, Kimi K2, pythonic) get the instruction and the narrowed
tool list only, and a forced choice that ends without a call is logged at
`warn`. A tool schema the grammar engine cannot express falls back to that same
instruction-only path instead of failing the request.

If the model attempts a tool call but none of its calls decode to a declared
function, the response has `status: "failed"`. Its `error` has
`type: "server_error"`, `code: "tool_call_parse_error"`, and a message describing
the first rejected call. The output retains decoded text, not the rejected
call markup. A stream ends with `response.failed` carrying that response.
If any call decodes, the response keeps the usable calls instead of failing.
If generation reaches the output-token limit on a tool-enabled turn, the
response is `incomplete` with `incomplete_details.reason: "max_output_tokens"`,
even when a complete call was already generated.

A `call_id` the model emitted with the call is passed through to the
`function_call` item (and its streaming events). The server mints a `call_`
id only when the model gave none.

A forced `tool_choice` cannot be combined with `text.format` of type
`json_schema`: the two constraints would each claim the whole generation, so
the request returns 400.

## MCP tools (server-side tool loop)

With `--mcp-tools`, `mlxcel-server` (and `mlxcel serve`) starts the stdio [MCP](https://modelcontextprotocol.io) servers the operator configured and lets a `/v1/responses` request use their tools through OpenAI's built-in `mcp` tool. The server runs the loop itself: model turn, tool calls, tool results, next model turn, until the model answers or a bound stops it. `/v1/chat/completions` is unchanged and never runs a tool.

The feature is off by default. MCP servers are child processes that run with the server's privileges, so read [Security](#security) before enabling it.

### Configuration

```bash
mlxcel-server -m <model> --mcp-tools --mcp-servers-config mcp.json
```

`mcp.json` uses the Cursor-compatible format (the one llama-server accepts for the same two flags):

```json
{
  "mcpServers": {
    "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/data"], "env": {"LOG_LEVEL": "warn"}}
  }
}
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--mcp-tools` | off | Enables the loop. Required: `--mcp-servers-config`, `--mcp-servers-json` or their `LLAMA_ARG_MCP_SERVERS_CONFIG` / `LLAMA_ARG_MCP_SERVERS_JSON` variables without it fail startup, so a variable inherited from a llama.cpp deployment never starts a process. The opt-in has no environment variable. |
| `--mcp-servers-config <PATH>` | none | File with the server set. |
| `--mcp-servers-json <JSON>` | none | The same document inline. Pass one of the two, not both. |
| `--mcp-max-tool-rounds <N>` | 8 | Model turns in one response whose MCP calls are run or refused. A refused call (for example one that needs approval on a `store: false` request) still spends its round. |
| `--mcp-tool-timeout <SECONDS>` | 30 | Limit for one tool call and for one server start. |
| `--mcp-max-output-bytes <BYTES>` | 65536 | Text one tool call may hand to the model. |

The document is parsed strictly at startup, before the model loads. Only stdio servers are accepted: an entry is `command` (required), `args`, `env`, and optionally `"type": "stdio"`. An entry with `url`, `headers`, `transport`, another `type`, or any unknown key fails startup with a message naming the server. Server names are 1 to 64 characters from `A-Z a-z 0-9 _ - .`, and at most 32 servers are accepted.

Each server is started once the model has loaded, and its tools are listed. A server that fails to start or to list its tools does not stop the others or the process: it is logged at `warn`, a request that names it gets an `mcp_list_tools` item with an `error` and no tools from it, and that request starts it again. A child that exited, timed out, or sent an oversized or malformed message is killed and replaced by the next call that needs it. Calls to one server run one at a time; a call that waits longer than `--mcp-tool-timeout` for the server to finish other calls fails without being sent. At most `--max-queue-depth` tool-loop responses run at once (each holds a worker thread while it waits on tools); one more gets a 503.

The loop needs a single loaded chat model on a single node. Router mode (`--models-dir`, `--models-preset`, or `--webui` without a model), `--image-model` or `--music-model` without `-m`, and every distributed launch (`--tp-size` above 1, `--pp-layers`, `--pp-auto`, `--pp-peer`, `--distributed-config`, `--node-role` including `router`, `--peers`, `--prefill-peers`, `--decode-peers`, `--serving-bind`) refuse `--mcp-tools` at startup with a one-line message naming the conflicting flag, because those server paths do not carry the MCP runtime.

### Request

```bash
curl -s http://127.0.0.1:8080/v1/responses -H 'content-type: application/json' -d '{
  "model": "<model>",
  "input": "How many files are in /srv/data?",
  "tools": [{"type": "mcp", "server_label": "files", "allowed_tools": ["list_directory"], "require_approval": "never"}]
}'
```

| `mcp` tool field | Handling |
|------------------|----------|
| `server_label` | Required. Must name a configured server, otherwise 400. A label may appear once per request. |
| `allowed_tools` | Optional array of tool names, or `{"tool_names": [...]}`. Only these tools are offered to the model. Other filter keys (`read_only`) return 400. |
| `require_approval` | `"always"`, `"never"`, or `{"never": {"tool_names": [...]}, "always": {"tool_names": [...]}}`. Omitted means `"always"`, as on OpenAI. In the object form a tool named under neither key, or under both, needs approval. |
| `server_description` | Accepted and ignored. |
| `server_url`, `connector_id`, `headers`, `authorization` | 400. Only servers configured at startup can be used; a stdio server takes its credentials from the `env` of its configuration entry. |

The allowed tools are offered to the model as function tools, with the server's `description` and `inputSchema`. A tool is addressed by name alone, so a name that two declared servers both offer, or that is also a client `function` tool, returns 400; restrict one side with `allowed_tools`. `tool_choice` (including a named function that is an MCP tool) applies to the first model turn only; later turns use `auto`. `max_output_tokens` applies to each model turn.

With `--mcp-tools` off, an `mcp` tool or an `mcp_approval_response` item returns 400 with a message naming the flags. `background: true` and `context_management` cannot be combined with `mcp` tools (400).

### Output items

```jsonc
"output": [
  {"type": "mcp_list_tools", "id": "mcpl_...", "server_label": "files", "tools": [{"name": "list_directory", "description": "...", "input_schema": {...}}]},
  {"type": "mcp_call", "id": "mcp_...", "server_label": "files", "name": "list_directory", "arguments": "{\"path\":\"/srv/data\"}", "output": "a.txt\nb.txt", "error": null, "status": "completed"},
  {"type": "message", "id": "msg_...", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "There are 2 files."}]}
]
```

- `mcp_list_tools` appears once per declared server, unless the chain reached through `previous_response_id` already holds one for that label.
- `mcp_call` reports one call. On success `output` is the tool's text and `status` is `completed`. A call that failed, was refused, or was not run has `output: null`, the reason in `error`, and `status` `failed` (or `incomplete` when a bound stopped it). `approval_request_id` is present on a call that resolved an approval.
- A model turn that calls a client `function` tool produces a `function_call` item and ends the response, as without the loop. MCP calls of the same turn that need no approval have already run; their results are replayed when the client continues with `previous_response_id` and its `function_call_output`.
- `usage` sums every model turn of the response. `usage.mcp` (an mlxcel extension, present only on tool-loop responses) reports what the loop did and the bounds in force: `tool_rounds`, `tool_calls`, `failed_tool_calls`, `truncated_outputs`, `max_tool_rounds`, `tool_timeout_ms`, `max_output_bytes`.

Streaming sends the same items. Each `mcp_call` is `response.output_item.added`, `response.mcp_call.in_progress`, `response.mcp_call_arguments.delta`, `response.mcp_call_arguments.done`, then `response.mcp_call.completed` or `response.mcp_call.failed`, and `response.output_item.done`; a call that is not run skips `in_progress`. Each `mcp_list_tools` is `response.output_item.added`, `response.mcp_list_tools.in_progress`, `.completed` or `.failed`, and `response.output_item.done`. Message and reasoning text stream as usual in every model turn. Arguments arrive in one delta once the model turn has ended (also for `function_call` items in a tool-loop response), and `response.completed` lists exactly the items the stream completed. The non-streamed response is built from the same event sequence.

### Bounds and failures

| Situation | Result |
|-----------|--------|
| The model asks for MCP tools after `--mcp-max-tool-rounds` rounds | The calls are not run (`mcp_call` items with `status: "incomplete"` and an `error`); the response ends `status: "incomplete"`, `incomplete_details.reason: "max_tool_rounds"`. |
| More MCP calls than the request's `max_tool_calls` (approved calls run on resume included) | Same, with reason `max_tool_calls`. |
| One model turn asks for more than 16 MCP calls and the request sets no `max_tool_calls` | The first 16 run; the rest are not run (`mcp_call` items with `status: "incomplete"` and an `error`) and the response ends `incomplete` with reason `max_tool_calls`. The 16-call per-turn cap is fixed and applies only when the request has no `max_tool_calls`. |
| A model turn hits `max_output_tokens` | The turn's calls are not run; `incomplete`, reason `max_output_tokens`. |
| A tool call exceeds `--mcp-tool-timeout` | The child is killed; that `mcp_call` has `error` "MCP server did not answer within N ms". |
| The server is still busy with other calls after `--mcp-tool-timeout` | The call is not sent; that `mcp_call` has `error` "MCP server stayed busy with other calls for N ms". |
| The child exits, or closes its output, during a call | That `mcp_call` has `error` "MCP server exited or closed its output before answering". |
| The child writes a line that is not JSON-RPC 2.0 | The child is killed; that `mcp_call` reports the invalid message. |
| A result's text is longer than `--mcp-max-output-bytes` | The text is cut at the cap and marked `[output truncated at N bytes]`; `usage.mcp.truncated_outputs` counts it. |
| One JSON-RPC message is larger than four times the cap plus 64 KiB | It is refused without being buffered, the child is killed, and that `mcp_call` reports the size limit. |
| The tool returns `isError: true` | That `mcp_call` has the tool's text as `error`. |
| The model's arguments are not a JSON object | The call is not sent; `error` says so. |

In every row but the first three the failure belongs to one call: the model receives `Tool call failed: <error>` as that call's result and the loop continues, so the response still completes. A failed call is not retried. A client disconnect or `POST /v1/responses/{id}/cancel` stops the loop between and during steps.

### Approval

When a call needs approval, the response ends with an `mcp_approval_request` item instead of running it:

```jsonc
{"type": "mcp_approval_request", "id": "mcpr_...", "server_label": "files", "name": "delete_file", "arguments": "{\"path\":\"/srv/data/a.txt\"}"}
```

The client answers in a new request that chains from that response and repeats the `mcp` tool declaration:

```json
{
  "model": "<model>",
  "previous_response_id": "resp_...",
  "tools": [{"type": "mcp", "server_label": "files"}],
  "input": [{"type": "mcp_approval_response", "approval_request_id": "mcpr_...", "approve": true}]
}
```

- On `approve: true` the server runs the call with the arguments it stored when the model produced them. The answer carries no arguments, and nothing the client sends changes what runs. The resulting `mcp_call` item has `approval_request_id` set, and the loop continues.
- On `approve: false` nothing runs; the model is told the call was denied (with the optional `reason`) and continues.
- An approval is single-use. An answer whose id is not a pending request of the response named by `previous_response_id`, an answer sent twice, or an answer without `previous_response_id` returns 400.
- A response with several pending requests must have all of them answered in one request, and it cannot be continued without answering them (400).
- The answering request must declare the `mcp` tool for the same `server_label`, and its `allowed_tools` must still allow the tool (400 otherwise).
- When the answer cannot be collected, the call is refused, not run: with `store: false`, with the response store disabled, or on a request that uses `conversation`, a call that needs approval becomes an `mcp_call` with an `error` and the model continues without it.

Pending approvals live in memory beside the response store. They do not survive a restart, and an approval whose stored response was evicted (by `--responses-store-max-entries`, the byte budget, or the TTL) can no longer be answered.

### Security

- **Off by default, explicit opt-in.** Nothing is started without `--mcp-tools` on the command line.
- **Startup refusal on an open listener.** With `--mcp-tools`, startup fails when the listener is a non-loopback TCP address and no API key is configured (`--api-key`, `--api-key-file`). Loopback addresses and Unix domain sockets are accepted without a key. The check runs before any child starts and before the model loads. Every caller that can reach `/v1/responses` can make the configured servers act, so keep the listener local or authenticated, and configure only servers whose tools you would let those callers use.
- **Keep credentials out of the command line.** `--mcp-servers-json` puts the whole document, including any `env` credentials, in the process arguments, where other local users can read it. Prefer `--mcp-servers-config` with a file readable only by the server's user. `--help` does not print the value of either `LLAMA_ARG_MCP_SERVERS_*` variable.
- **No shell, no inherited secrets.** A server is started from its `command` and `args` directly, never through a shell. Its environment is cleared and rebuilt from a short allowlist (`PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_ALL`, `LC_CTYPE`, `TMPDIR`, `TZ`, `TERM`, and the Windows equivalents) plus the entry's own `env`. API keys, access tokens and every `MLXCEL_*` / `LLAMA_*` variable of the server are not passed on; a server that needs a credential gets it from its `env` entry.
- **Tool output is untrusted text.** It is size-capped and handed to the model as a tool result. The server does not parse it or act on it. A tool result can still steer the model (prompt injection), which is why `require_approval` defaults to `always`.
- **Bounded reads.** A child's stdout is read under a per-message byte cap and its stderr is drained into a 4 KiB ring, so a server cannot grow mlxcel's memory or block on a full pipe.
- **Logs.** Tool arguments and outputs are not logged. Tool name, server label, duration and success are logged at `debug`; a failed child's stderr tail is logged at `debug` only.
- No `/tools` endpoint, generic URL proxy, shell tool or filesystem tool is added by this feature.

### Limitations

- stdio servers configured at startup only. Per-request `server_url`, HTTP and SSE transports are not implemented.
- Approval resume does not survive a restart (in-memory store).
- `background: true` and `context_management` are refused together with `mcp` tools.
- The Responses-specific `tool_choice` form `{"type": "mcp", ...}` is not parsed; use a named function.
- Only tool `text` content reaches the model; image, audio and resource parts are replaced by a placeholder such as `[image content omitted]`.
- Single-model server only (no router mode).

## Unsupported tool types

Function tools are always accepted, and the built-in `mcp` tool is accepted when
the server runs with `--mcp-tools` (see
[MCP tools](#mcp-tools-server-side-tool-loop)); without it an `mcp` tool returns
400 with a message naming the flags. The other built-in/external tool types
(`web_search`, `file_search`, `computer_use_preview`, `code_interpreter`,
`image_generation`, `custom`, `apply_patch`, and `function_shell`) return 400
responses.

## Differences from OpenAI's full API

Notable gaps:

- background responses are lost on restart, and their event streams are retained up to a byte budget rather than in full;
- no input-items pagination endpoint;
- no built-in tools other than `mcp`, which is limited to stdio servers configured at startup (no `server_url`, no connectors);
- no disk-persisted response store;
- no `input_file` ingestion or `file_id` resolution through an uploads store.
