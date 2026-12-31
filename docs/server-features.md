# Server features and deployment guide

This document is the operator-facing map of the `mlxcel-server` and
`mlxcel serve` entry points. It expands the feature summary in the root README
without duplicating the field-by-field compatibility record in
[`llama-server-compat.md`](llama-server-compat.md).

Both entry points start the same HTTP server and keep their server options
aligned. `mlxcel serve` additionally exposes `--estimate-memory` and `--force`
for a one-shot memory preflight before startup.

## Model and store arguments

The meaning of `--models-dir` depends on whether an offline command or a server
entry point owns the flag:

| Surface | Option | Meaning |
| --- | --- | --- |
| `mlxcel generate`, `run`, `inspect`, `download`, `list`, `rm` | `--models-dir PATH` | Override the mlxcel-managed model store. |
| `mlxcel-server`, `mlxcel serve` | `--model-store-root PATH` | Override the mlxcel-managed model store used for repository resolution and downloads. |
| `mlxcel-server`, `mlxcel serve` | `--models-dir PATH` | Start multi-model router mode and discover direct checkpoint subdirectories. |

`MLXCEL_MODELS_DIR` remains the server-side environment override for the model
store. On a server command line, `--models-dir` cannot be combined with
`-m/--model`; use `--model-store-root` when starting a single model from a
non-default store.

Single-model examples:

```bash
mlxcel-server -m gemma-4-E2B-it-qat-4bit --port 8080

mlxcel-server -m mlx-community/gemma-4-E2B-it-qat-4bit \
  --model-store-root /var/lib/mlxcel/models --port 8080
```

Repository ids, bare names under `MLXCEL_DEFAULT_ORG`, and local checkpoint
paths are accepted. `--revision` resolves a HuggingFace revision, but the
mlxcel store is not revision-namespaced; use a separate `--model-store-root`
for deployments that must retain several revisions of the same repository.

## HTTP surfaces

Routes are mounted even when the loaded model cannot serve their modality. In
that case the handler returns a structured capability error rather than making
route discovery depend on the checkpoint.

| Surface | Main routes | Notes |
| --- | --- | --- |
| OpenAI | `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/responses/compact`, `/v1/embeddings`, `/v1/models` | Responses also supports retrieve, delete, and cancel by id, and conversation compaction (explicit through `/v1/responses/compact` or a Codex `compaction_trigger` input item, or automatic through `context_management`, which folds a history longer than the context window in up to 8 summary passes). |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens`, `/api/hello` | `/api/hello` is Claude Code's startup probe (empty 200, API-key protected). Uses the loaded chat template and the shared token accounting path. Claude Code's per-request billing stamp is pinned so its prompts keep their cached prefix; see [Context, batching, and caching](#context-batching-and-caching). |
| Retrieval | `/v1/rerank`, `/v1/reranking` | Cohere/Jina-compatible reranking surface. |
| Audio | `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations` | Kokoro TTS, audio-capable chat models, and Whisper are described in [`audio-api.md`](audio-api.md). |
| Native llama-server | `/completion`, `/completions`, `/embedding`, `/embeddings`, `/tokenize`, `/detokenize`, `/infill`, `/apply-template` | Native response schemas are intentionally distinct from the OpenAI `/v1/...` schemas. |
| Prompt inspection | `/chat/completions/input_tokens`, `/responses/input_tokens` and `/v1` aliases | Renders and tokenizes through the same path as generation. |
| Operations | `/health`, `/props`, `/slots`, `/metrics`, `/lora-adapters` | Some mutation or inspection details are enabled by their corresponding flags. |
| mlxcel extensions | `/v1/cache/stats`, `/v1/cache/reset`, `/v1/internal/mtp-policy` | Prompt-cache and adaptive speculative-decoding state. |

Most non-`/v1` convenience aliases remain available. Two aliases are important
migration exceptions: `/completions` and `/embeddings` now return the native
`llama-server` schemas. Clients expecting OpenAI objects must use
`/v1/completions` and `/v1/embeddings`.

`POST /v1/chat/completions` and `POST /v1/messages` compact a history
that leaves no room in the effective model context. The batch scheduler
checks media prompts after expansion during generation admission. Both accept
`context_management` to set an earlier token threshold or `[]` to opt out.
Compaction finishes before the response opens and uses the normal JSON or SSE
reply schema. See [Chat Completions and Messages compaction](responses-api.md#chat-completions-and-messages-compaction).

`POST /v1/completions` accepts `prompt` as a string or an array containing
exactly one string. For example, `"prompt": ["Hello"]` is handled identically
to `"prompt": "Hello"`, in both streaming and non-streaming requests. Empty
arrays and arrays containing multiple prompts return HTTP 400 with an
`invalid_request_error` JSON body; send one prompt per request. Token-ID
arrays and other JSON types are not supported. An empty string remains a
valid request for unconditional generation; a non-empty, whitespace-only
string is rejected. This policy is shared by the single-node HTTP server,
the disaggregated HTTP router, and `InProcessServer::complete`, including
direct Rust calls. Validation happens before dispatch or streaming setup.
Prompt batching, token-ID input, and multiple choices (`n > 1`) remain
separate follow-up work.

`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and
`/v1/messages/count_tokens`, together with their aliases without `/v1`,
answer a request body they cannot parse the same way `/v1/completions` does:
with an `invalid_request_error` JSON body carrying the parser's message,
truncated to 1 KiB, before
the availability check, dispatch, or streaming setup. Malformed or empty JSON,
and a missing or wrongly typed field such as `model`, return HTTP 400; a
missing or non-JSON `Content-Type` returns HTTP 415. The Anthropic routes use
their own error envelope, `{"type": "error", "error": {...}}`, and
`count_tokens` answers exactly as `/v1/messages` does. The disaggregated HTTP
router's `/v1/chat/completions` behaves the same way, including HTTP 413 for a
body over its size limit. On the single-node server, one server-wide layer
answers every HTTP 413 in the OpenAI envelope, on the Anthropic routes too.

Video input is bounded per request by `--max-video-decode-bytes` (default 4
GiB, env `MLXCEL_VIDEO_MAX_DECODE_BYTES`), the decoded frame bytes summed over
every clip in the request. Native-video families downscale frames larger than
their processor uses while ffmpeg decodes them, and the budget is charged at
that decoded size. A request over the budget gets HTTP 400 with code
`video_decode_budget_exceeded` before any frame is decoded; the message names
the requested and allowed bytes, the frame count, the decoded resolution and
the flag. See [`environment-variables.md`](environment-variables.md) for the
other video limits.

The checked-in llama-server v1.2.0 manifest under `compat/llama-server/b13368/` is the
authoritative compatibility inventory. It classifies every pinned option,
route, and native completion field as supported, aliased, not applicable, or
different by design; no entry is deferred. See
[`llama-server-compat.md`](llama-server-compat.md) for exact schemas,
divergences, and migration notes.

## Context, batching, and caching

`--ctx-size` is the total context budget. The default `0` derives the budget
from the model. `--parallel -1` is automatic and currently resolves to four
slots with unified context budgeting: every slot may use the whole window, and
the scheduler enforces the shared live-token total across all slots. An
explicit positive `--parallel` keeps split per-slot windows unless
`--kv-unified` is also set. `--no-kv-unified` forces split windows even for the
automatic slot count. Families whose cache layout cannot batch are clamped to
one effective decode row after load without reducing the per-request context
window; the post-load whole-window value is what `/props`, `/slots`, and
`/v1/models` report.

```bash
mlxcel-server -m gemma-4-E2B-it-qat-4bit \
  --ctx-size 65536 --parallel 4 --port 8080
```

Continuous batching and prompt-prefix caching are enabled by default. The
native `cache_prompt` request field can opt a request out of both lookup and
donation; send `cache_prompt: false` when greedy output must not depend on the
cache state, since a cache hit prefills in two parts and can round differently
(see [`llama-server-compat.md`](llama-server-compat.md#reproducible-greedy-output-send-cache_prompt-false)). `/v1/cache/stats` reports the cache state, while
`POST /v1/cache/reset` clears it. Context shifting is disabled by default to
match b10621; enable `--context-shift` and configure `--keep` when an
application intentionally wants to retain part of an overlong conversation.

Claude Code starts its system prompt with an `x-anthropic-billing-header` stamp
whose `cch` value changes on every request and whose fourth `cc_version` part
changes on every session. On the Anthropic Messages routes the server replaces
those two values with `f` characters of the same length before rendering, so a
turn can reuse the whole previous prompt rather than stopping at the stamp.
Only top-level `system` text starting with the exact header is touched. Set
`MLXCEL_ANTHROPIC_PIN_BILLING_STAMP=0` to pass the client's text through
unchanged.

See [`CONTINUOUS_BATCHING.md`](CONTINUOUS_BATCHING.md) for scheduler and
disaggregated-serving details and [`turbo-kv-cache.md`](turbo-kv-cache.md) for
KV-cache modes.

### Tenant isolation with `cache_salt`

The prompt-prefix cache is shared by every request an engine serves, so a
caller could time the first token of a guessed prompt and learn whether
another caller recently sent the same prefix. An optional `cache_salt` string
on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, the
Anthropic `/v1/messages` route, and the llama.cpp-style `/completion` and
`/infill` routes closes that channel without turning the cache
off for everyone, and matches vLLM's request field of the same name:

- Requests with the same salt reuse each other's cached prefixes.
- Requests with different salts share nothing, not even the first block.
- A request without a salt behaves as before: it shares with other unsalted
  requests and never reuses a prefix stored under a salt.

The salt partitions every reuse channel: dense and paged KV prefixes, model
state snapshots, state checkpoints, next-turn warm-ups, the external prefix
tier (`--external-prefix-dir`), and the stored reasoning that is echoed into
later turns. `cache_salt` is read at the request root and, on every one of
these endpoints, from a nested `extra_body.cache_salt` (the shape some vLLM callers
send). The two spellings follow one rule everywhere: a non-empty root salt
wins and the nested value is then not read; a root `""` or `null` counts as
absent, so a nested salt applies. An empty string or `null` means no salt. A
non-string value or a salt longer than 256 bytes, at either level, is refused
with a 400, and the error does not quote the value. The
salt is never logged, traced (including `MLXCEL_APC_TRACE`), exported as a
metric label, or echoed in a response. `--no-prompt-cache` and
`cache_prompt: false` still disable reuse whatever the salt says.

The salt partitions the cache; it is not an access-control token. Use a value
that callers cannot choose for each other, such as one a router derives from
the authenticated organization, team, or key.

A request that sends no salt is served from the unsalted pool, which never
reaches a salted prefix, so it cannot probe a salted tenant. The salt does not hide aggregate activity: `/v1/cache/stats` and `/metrics`
report engine-wide hit, entry, and byte counters, so expose them only to
operators.

The salt also partitions the vision feature cache (`--vision-cache-size`), which keeps post-projection image embeddings: a hit there skips the vision tower, so a shared entry would let one tenant detect that another recently sent the same image. Under a salt the cache key is derived from the salt seed and the image identity, so the same image under two salts, or under a salt and none, never shares an entry; unsalted keys are unchanged. This holds whether or not the prompt cache is on and with `cache_prompt: false`. A nested `extra_body.cache_salt` is also redacted when a request struct is formatted with `Debug`.

### External prefix tier

`--external-prefix-dir DIR` (off by default) adds a second tier behind the
prompt cache: full prompt chunks are published to a private directory and
restored by any process that shares the directory, model content, namespace
and KV layout. A prefix then survives local eviction and a server restart, and
a request prefills only what follows the restored prefix. Design:
[ADR 0011](adr/0011-external-prefix-kv.md).

```bash
mlxcel-server -m Qwen2.5-0.5B-Instruct-bf16 --parallel 4 \
  --external-prefix-dir /var/cache/mlxcel-prefix \
  --external-prefix-namespace team-a --metrics
```

The local prompt cache is always probed first and its hit is kept. The store
is asked only when it could cover more block-aligned tokens than the local
hit, and only the chunks past the local boundary are adopted. Storage I/O runs on
its own thread; the scheduler never waits on it. A request waits for its
restore for at most `--external-prefix-restore-timeout-ms` while other
requests keep decoding, then prefills from its local boundary. A waiting
request counts against the prefill queue limit, so it is never rejected as
"queue full" when it returns to the queue. An exact prompt hit still
recomputes the final token, as a local hit does.

Scope: text-only requests on full-attention dense-KV families (Qwen, Llama) with
the paged FP16 KV backend, which a batching server selects by default.
Quantized KV modes, model-owned, recurrent and sliding-window families,
runtime LoRA scales and multimodal prompts are not supported, and an
out-of-scope request simply skips the tier. A configuration known to be
unsupported before the model loads (a quantized KV mode, the dense decode
backend, a disabled prompt cache, a chunk size that is not a multiple of 32)
is a command-line error and the server does not start. A model or setting
that can only be judged after the load (the model family, runtime LoRA, a
prefill-only or decode-only node role) is handled like a failed model load:
the error is logged and the server answers inference requests with an error
instead of serving without the tier.

| Flag | Default | Meaning |
|------|---------|---------|
| `--external-prefix-lmcache-dir DIR` | unset (off) | Optional LMCache bridge socket directory. Also `MLXCEL_EXTERNAL_PREFIX_LMCACHE_DIR`. |
| `--external-prefix-dir DIR` | unset (off) | Private directory of the tier. Also `MLXCEL_EXTERNAL_PREFIX_DIR`. |
| `--external-prefix-namespace NAME` | `default` | Deployment namespace bound into every key. Also `MLXCEL_EXTERNAL_PREFIX_NAMESPACE`. |
| `--external-prefix-chunk-tokens N` | `256` | Tokens per chunk, a multiple of the 32-token KV block. Only full chunks are published. |
| `--external-prefix-quota-bytes N` | `4294967296` | Directory byte quota. Least recently used chunks are evicted first. |
| `--external-prefix-ttl-seconds N` | `86400` | A chunk not looked up for this long expires. |
| `--external-prefix-staging-bytes N` | `268435456` | Host bytes reads and writes may stage at once. |
| `--external-prefix-restore-timeout-ms N` | `1000` | Longest a request waits for a restore. |
| `--external-prefix-max-pending-reads N` | `8` | Restores in flight; further requests skip the tier. |
| `--external-prefix-max-pending-writes N` | `16` | Queued publications; further ones are dropped. |
| `--external-prefix-weights-revision REV` | content hash | Immutable weights revision, for example a hub commit. Unset, the server hashes the weight files once at startup. |

Keys bind the namespace, the content of the weights, tokenizer, chat template
and adapter files, the scales and order of the adapters `--lora-fuse` bakes in,
the settings that change the arithmetic (`MLXCEL_FP4_MODE` and the others a
[precision entry](tuning-profiles.md#what-an-entry-is-bound-to) is bound to),
an applied precision entry, the request's template inputs, the tokens, and the
KV layout including its element type (`float16` or `bfloat16`). A setting counts
as written, so `1` and `true` do not share. The display model
name and the session key are not part of the key, so replicas that share a
directory and namespace share prefixes. Any difference in the bound inputs is
a miss. Chunk digests protect integrity, not authenticity: keep the directory
private to the deployment (it is created `0700`, files `0600`) and use a
separate namespace or directory per tenant. Startup refuses a directory that
belongs to another user or that its group or other accounts can write, and one
with a parent directory (up to `/`) that belongs to an account other than the
serving user or root, or that its group or other accounts can write (a
root-owned sticky directory such as `/tmp` is accepted). A pre-existing
directory keeps its mode; fix a refused one with `chmod go-w`. With these
checks only the serving user or root can swap a path component after startup.
Collection and quota eviction never follow a link found inside the directory.

Publication is optional work: a chunk is dropped, and counted, when staging,
the write queue or the quota is full. On the filesystem tier, files are written to a temporary name,
fsynced and renamed, and a chunk becomes visible only when its manifest is
linked last; a crash before that leaves nothing a reader can hit, and the next
start collects the remains. A graceful shutdown gives queued writes up to ten
seconds to commit.

`/metrics` gains the `mlxcel_external_prefix_*` families and `/v1/cache/stats`
an `external_prefix` object. The ones to watch:

| Metric | Meaning |
|--------|---------|
| `mlxcel_external_prefix_tokens_adopted_total` | Prompt tokens skipped because a restored prefix was attached. This, not a lookup counter, is the measure of reuse. |
| `mlxcel_external_prefix_suffix_tokens_total` | Prompt tokens those requests still prefilled. |
| `mlxcel_external_prefix_fallbacks_total{reason}` | Requests that asked the store and prefilled from their local boundary: `miss`, `timeout`, `cancelled`, `corrupt`, `store_error`, `staging_full`, `read_backpressure`, `no_capacity`, `capacity_lost`, `local_boundary_moved`, `attach_failed`. |
| `mlxcel_external_prefix_chunks_published_total`, `..._publish_dropped_total{reason}` | Chunks committed, and publications dropped by reason. |
| `mlxcel_external_prefix_pending_reads`, `..._pending_writes`, `..._staging_bytes`, `..._reserved_blocks` | Bounded work in flight. |
| `mlxcel_external_prefix_last_manifest_frontier_tokens`, `..._last_verified_frontier_tokens`, `..._last_attached_frontier_tokens` | How far the most recent restore got at each stage. |

### Optional LMCache bridge (Unix)

Use `--external-prefix-lmcache-dir DIR` or `MLXCEL_EXTERNAL_PREFIX_LMCACHE_DIR`
**instead of** the filesystem tier. The directory contains a Unix socket, not
the cache. The model, identity and prompt-cache restrictions above apply.
The only supported chunk size is 256 tokens. Do not set the filesystem TTL or
quota: the manager controls eviction. No Python dependency, subprocess or
network connection is added to default serving.

Use a dedicated, trusted deployment: the gRPC data and HTTP control ports
must not be accessible to untrusted clients, including other local users.
Keep the socket directory private to the serving account (0700), with trusted
ancestors. Checksums detect corruption, not malicious substitutions.

Install the same **LMCache 0.5.9** wheel in both environments. The example
uses Python 3.12 and PyTorch 2.14.0. Run each command in its own terminal:

```bash
lmcache server --transport grpc --host 127.0.0.1 --port 5555 \
  --http-host 127.0.0.1 --http-port 8089 --chunk-size 256 \
  --supported-transfer-mode engine_driven --l1-size-gb 1 \
  --no-l1-use-lazy --eviction-policy LRU
# For file-backed L2, add to the manager command before starting it:
#   --l2-adapter '{"type":"fs","base_path":"/private/lmcache-l2"}'

# Example: 16 global layers, 8 KV heads of dimension 64.
python scripts/lmcache_bridge.py /private/bridge --port 5555 --http-port 8089 \
  --layers 16 --kv-width 512

mlxcel-server -m "$MODEL" --parallel 2 --metrics \
  --external-prefix-lmcache-dir /private/bridge \
  --external-prefix-namespace deployment-a
```

Wait for `ready` from the bridge, not just the socket file. This means that
the version and chunk checks passed and the manager accepted an inline
engine-driven context. A mismatched layout, missing socket, failed RPC or
expired restore leaves the ordinary local prefill path available. Restart
the bridge after changing the deployment geometry. Only one request runs
in the sidecar at once. Use a dedicated manager directory on a volume
with an enforced quota; successful publication is not a disk durability
guarantee.

**Mapping and copies.** For L layers and KV width W, the frame contains
128 + L × (32 + 136 + 1024 × W) bytes: one XPM1 manifest followed by
L complete XPS1 shards. One LMCache object holds one frame, zero padded
to 1024 bytes, as a CPU FP16 tensor [2, 1, 256, ceil(bytes / 1024)].
This is an opaque container, not a numerical conversion or an interchange
format for other engines. The original FP16/BF16 bit patterns and the
layout fingerprint stay intact. The namespace-bound SHA-256 chain key
becomes eight synthetic uint32 IDs padded with zeros to 256 IDs. The
manager hashes those IDs with a fixed salt, avoiding per-prompt metric
labels. No request token IDs leave mlxcel.

The worker serializes full chunks to the socket and waits for inline
commit. This is **not** zero-copy: the sidecar buffers a chunk, gRPC
serializes it, and retrieval copies the tensor before returning it to the
manager. The worker retains at most one staging budget of encoded frames
in addition to the existing queue/staging budget, and verifies every
shard before handing a dense copy to the scheduler. Each frame is capped
at 128 MiB. Allow extra host memory for the SDK, serialization buffers and
the manager's L1 allocation. Put the bridge and manager in separate
memory-limited services.

The first missing chunk stops the chain. Unlike the filesystem tier,
the manager cannot return just the manifest. Checking continuity from the
root therefore transfers complete frames even for chunks already local.
Only the additional verified payload counts towards the worker's bytes
read. The default 256 MiB staging limit fits 31 encoded frames in the
16-layer example, or at most 7,936 tokens before accounting for deadlines.
If that frontier does not extend the local hit, no external tokens are
adopted. The configured restore deadline covers the entire worker lookup,
not each shard. Abandoning a request does not cancel a manager RPC already
in flight.

**Recovery and qualification.** Each SDK wait has a five-second limit;
the sidecar retries registration after a one-second backoff. It logs
`ready <frame bytes> LMCache 0.5.9` only after confirming the HTTP server version, the
gRPC chunk size and inline registration. Use both ports of the same
manager. The bridge checks the engine registration before each transfer
and once per idle second, including after a transparent gRPC reconnect.
A restart can lose the working set; the next successful cold
prefill can repopulate it. Failed checks never bypass the native codec.
The bridge has no per-key delete operation: stale frames may keep missing
until eviction or a namespace change. Check the manager's L2 completion
metrics before clearing L1.

To reproduce with a local Llama 3.2 1B Instruct checkpoint and a new
output directory on a disk volume, run in the bridge environment:

```bash
python scripts/qualify_lmcache.py /path/to/mlxcel-server "$MODEL" ./new-run
```

This starts its own loopback manager and uses a fresh server process per
request. It checks that both L1 and (after clearing L1) filesystem L2
supply 512 of 527 prompt tokens, with zero local hits and 15 prefilled.
All 16 greedy tokens must agree with the disabled run. The selected-token
log-probabilities must agree exactly with a cold run split at 512 tokens
and within 0.5 of a single-pass cold run (different prefill rounding).
It also checks namespace isolation, an invalid frame, a stalled and stopped
manager, and a cold restart followed by reuse. Response JSON, cache stats,
Prometheus snapshots and process logs stay in the new directory. Treat it
as private: the disk tier contains KV data.

## Multi-model router mode

Start router mode without `-m`:

```bash
mlxcel-server --models-dir /srv/models \
  --model-store-root /var/lib/mlxcel/models \
  --models-max 4 --port 8080
```

The registry reconciles three sources in increasing precedence:

1. Cache entries under the model store.
2. Direct checkpoint subdirectories under `--models-dir`.
3. Sections from an optional `--models-preset` INI file.

Requests select an entry with the JSON `model` field, or the `model` query
parameter on GET routes. `--models-max` bounds the resident set with LRU
eviction. Autoload is on by default and can be disabled globally with
`--no-models-autoload` or controlled on a management request with `autoload`.

Responses API calls that address a response by id (`GET` and `DELETE
/v1/responses/{id}`, `POST /v1/responses/{id}/cancel`) need no `model`: the
router finds the loaded model that holds the id. A model with a running
background response is not evicted. See
[`responses-api.md`](responses-api.md#serving-roles).

Router management uses `GET /models` or `/v1/models` for inventory and reload,
`POST /models` for a background download, `DELETE /models?model=...` for a
cache-owned model, and `GET /models/sse` for status events. Model-specific
`/props`, `/slots`, and similar GET routes accept `?model=...`. All management
routes pass through the ordinary API-key middleware.

## LoRA adapters

The default LoRA path keeps adapters unfused so scales can change without a
restart:

```bash
mlxcel-server -m models/base \
  --lora adapters/code,adapters/style \
  --lora-scaled adapters/domain:0.5

curl http://localhost:8080/lora-adapters

curl http://localhost:8080/lora-adapters \
  -H 'Content-Type: application/json' \
  -d '[{"id":0,"scale":0.8},{"id":2,"scale":0.25}]'
```

Each request snapshots its adapter scales at admission, so a live update does
not alter an in-flight generation. Native completion requests may also provide
their own `lora` selection. `--lora-init-without-apply` starts every adapter at
scale zero.

`--lora-fuse` bakes adapters into the base weights and removes their decode
overhead, but the scales then remain fixed for the life of the process. Live
updates and per-request selection are refused in fused mode. Distributed
tensor and pipeline loaders currently imply fused behavior.

An adapter has to map onto the checkpoint it is loaded with, on the fused and
the unfused path alike. Every tensor in `adapters.safetensors` must be one half
of a `<layer>.lora_a` / `<layer>.lora_b` pair whose base weight the model
actually holds. An adapter trained for another architecture, a renamed
projection, or a stray tensor fails the load with every offending name listed,
rather than starting a server that answers from the base weights while
reporting the adapter as loaded. DoRA adapters are refused outright: applying
their low-rank pair without the magnitude vectors would produce weights that
match neither the base model nor the fine-tune. In a pipeline-parallel run a
stage that owns none of the adapter's layers still applies nothing, which stays
a valid load.

The unfused path also checks that the model actually consumes every adapter
layer. A term reaches the forward pass only when the layer is built by one of
the shared linear constructors, or, for an `embed_tokens` pair, by the shared
embedding constructor; a layer a family builds some other way (a hand-built
projection, an embedding table under another name) would keep its base
weights. Such an adapter fails startup with every unclaimed layer listed. On an
unquantized base `--lora-fuse` can serve it instead, since fusion writes the
deltas into the base weights.

On a quantized checkpoint only the unfused path applies adapters. Fusion
(`mlxcel generate --adapter`, `--lora-fuse`, and the pipeline-parallel stage
loader) refuses any pair whose base weight has a `.scales` plane, because it
adds a dense delta and the stored weight is packed; serve the adapter unfused
with `--lora` instead. The unfused path checks every pair against the layer's
real input width, the scales' group count times the group size, when the
layer is built, so an adapter trained for a different width fails startup
with the layer named instead of aborting at the first request.

An `lm_head` pair is refused when the checkpoint ties its output projection to
its input embeddings, either because `config.json` sets `tie_word_embeddings`
or because the checkpoint stores no `lm_head.weight` of its own. The model then
reads its logits through the embedding matrix, so the pair would either never
be applied or silently untie the two projections. A tied mlx-lm model has no
`lm_head` module, so `mlx_lm.lora` never trains such a pair.

A `model.embed_tokens` pair is what `mlx_lm.lora` writes when
`lora_parameters.keys` names the embedding. Its `LoRAEmbedding` stores
`lora_a = [vocab, rank]` and `lora_b = [rank, hidden]`, adds
`scale * lora_a[ids] @ lora_b` to the lookup and, on a tied checkpoint,
`scale * (x @ lora_b.T) @ lora_a.T` to the logits, and `mlx_lm.fuse` writes
`W + scale * lora_a @ lora_b`. mlxcel reads the pair in that layout (a pair
written for the `[hidden] -> [vocab]` projection in the linear orientation is
canonicalized to the same delta) and applies it the same way on every path:
`--lora` adds the lookup term in the embedding and the transposed term in the
tied head, both behind the adapter's one scale handle, so `POST /lora-adapters`
moves them together and scale 0.0 serves the base logits exactly; `--adapter`,
`--lora-fuse` and `--pp-size N --adapter` fold the delta into the one table
both ends read (dense base only). An untied checkpoint adapts the lookup alone,
as mlx-lm does. On a tied checkpoint this is supported for the Llama decoder
(`llama`, `qwen2`) when `config.json` sets `tie_word_embeddings: true`, and
for Qwen3 unless it sets it `false`. A pair on any other tied family, on a
Llama checkpoint that is tied only because it stores no `lm_head.weight`, or
under the `language_model.model.embed_tokens` / `model.language_model.embed_tokens`
VLM spellings is still refused at startup on every load path; merge such an
adapter with `mlx_lm.fuse` and load the merged checkpoint.

Mixture-of-experts expert adapters are not supported on either path. mlx-lm's
`LoRASwitchLinear` stores one low-rank pair per expert as 3-D `lora_a` /
`lora_b` tensors, and an adapter that contains them fails the load with an
error naming the limitation. Leave the expert projections out of the LoRA
target set; pairs on an MoE model's other projections are checked like any
other adapter.

## Sampling, structured output, and reasoning

The server exposes the commonly used llama-server sampling stages, including
top-k/top-p/min-p, typical-p, XTC, DRY, repetition/frequency/presence penalties,
Mirostat, dynamic temperature, adaptive-p, logit bias, and probability reports.
Startup defaults can be overridden on supported request schemas.

`/v1/completions`, `/v1/chat/completions`, `/v1/responses`, and native
`/completion` accept a boolean `ignore_eos` field. `true` suppresses every
end-of-generation token of the model (and any request stop token ids) with a
`-inf` logit bias, so generation runs until the token budget or a stop string.
Omit the field to inherit `--ignore-eos`, or send `false` to restore normal EOS
handling for one request. Without `max_tokens`, the server default budget
applies (`--n-predict`, else the model's generation config, else the per-slot
context window), so set `max_tokens` when a request should produce a fixed
length.
The OpenXLA backend has no token-bias path and fails such a request with an
error, and the disaggregated router returns 400 for an explicit
`ignore_eos: true` because the prefill/decode handoff cannot carry it.

mlxcel also accepts a boolean `p_less` request field (default `false`) on
`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and native
`/completion`. It enables hyperparameter-free p-less truncation: after the
penalties and top-n-sigma, tokens whose probability under the
temperature-scaled softmax is below the collision probability
`sum(p^2)` are masked, so a peaked distribution collapses toward its argmax
and a flat one keeps most of the vocabulary. The most likely token always
survives, greedy requests skip the filter, and there is no server-wide
default. The CLI equivalent is `mlxcel generate --p-less` and
`mlxcel chat --p-less`.

`--grammar`, `--grammar-file`, `--json-schema`, and `--json-schema-file`
constrain output. Native completion and infill requests additionally accept
GBNF lazy-trigger fields. Grammars are parsed and enforced during sampling;
invalid constraints are rejected instead of being accepted as hints.

Reasoning-capable checkpoints support runtime placement through
`--reasoning-format`, optional aliasing, assistant prefill, token budgets, and
the native chat-control endpoint. Model-emitted tool calls can be parsed and
returned to the client, but mlxcel does not execute tools server-side.

### Tool calling and `tool_choice`

`tool_choice` on `/v1/chat/completions`, and on the Responses and Anthropic
Messages translations of it, is enforced rather than echoed:

- absent or `"auto"`: every declared tool is rendered into the prompt.
- `"none"`: no tool is rendered.
- `"required"`: every tool is rendered and an instruction is appended to the
  prompt. The request is rejected with 400 when `tools` is absent or empty.
- `{"type": "function", "function": {"name": "f"}}`: only `f` is rendered and
  the model is instructed to call it. The request is rejected with 400 when `f`
  is not declared, `type` is not `function`, or the name is empty.

The instruction is appended to the first system message, otherwise to the last
user message, otherwise inserted as a new leading system message. The request
object itself is never modified, and the prompt cache keys on the prompt that
was actually rendered.

On templates whose tool-call wire shape is a JSON object inside a fixed wrapper,
the call is additionally forced through the structured-output grammar built from
the tool schemas, so `required` always yields a call to a declared function and
the named form always yields that function, with `finish_reason: "tool_calls"`.
The wrapper is read off the loaded chat template: Hermes / Qwen (`<tool_call>`),
Mistral Nemo (`[TOOL_CALLS]`), and Llama 3 (`<|python_tag|>` or
`"parameters":`). Formats without a JSON wire shape (ATEM, Gemma 4, XML
dialects such as Qwen3-Coder and GLM, DeepSeek-V4 DSML, Kimi K2, pythonic) get the instruction and
the narrowed tool list only, and a forced choice that ends without a call is
logged at `warn` with the format name.

Llama 3.x `<|python_tag|>` calls are held back from streamed `content` as they are from the non-streamed reply, whether the call is a JSON object or closed by `<|eom_id|>`. A `<|python_tag|>` block that does not hold a JSON tool call is dropped from `content` in both modes; text before the tag is kept.

Granite 3.x writes its calls as `<|tool_call|>` followed by a JSON list (`<|tool_call|>[{"name": ..., "arguments": {...}}]`), as its chat template asks. The special token reaches the parser, and the list is returned as `tool_calls`, streamed and non-streamed, with every call of the list. The list is dropped from `content` through its closing bracket in both modes, with or without `tools`; text before and after it stays in `content`. A truncated list keeps its complete calls, and a call it ends inside when that call's arguments have started as an object. When another family's call (a `<tool_call>` block, a bare `<function=`, a MiniMax `<invoke name=`, or a `<|python_tag|>` call) comes before the list, that family owns the reply and the list is only dropped from `content`. A `<|tool_call|>` marker inside another family's call block (for example quoted in a `<tool_call>` argument or in a `<|python_tag|>` JSON value) is part of that call's arguments: it stays in them, in the final parse and in the stream, and only lists outside those blocks are dropped.

Tool-call ids: when the model emits an id with the call (for example the
`id` field of a Mistral `[TOOL_CALLS]` entry), the response returns it as
`tool_calls[].id`. When the model gives none, the server mints a `call_` id.

**Streamed tool-call arguments.** With `stream: true`, `/v1/chat/completions` sends a call's `arguments` as they are generated instead of in one chunk at the end, for Hermes / Qwen JSON (`<tool_call>{...}</tool_call>`), Mistral (`[TOOL_CALLS]name[ARGS]{...}` and the `[TOOL_CALLS] [{...}]` list), Llama 3 JSON (bare or after `<|python_tag|>`), Granite 3.x `<|tool_call|>[{...}]` lists, Qwen3-Coder XML (`<function=...><parameter=...>`), and DeepSeek-V4 DSML (`<｜DSML｜tool_calls><｜DSML｜invoke name="...">`). The first chunk of a call carries `index`, `id` and `function.name` once the name is complete (a JSON-family call, that is Hermes, Granite, Llama 3 and the Mistral list, starts at its arguments object: the name alone does not start it, and neither does an `arguments` value that is not an object, so a call is never streamed that the final parse would drop; Qwen3-Coder starts at the first body character after the name); later chunks carry `function.arguments` fragments. For well-formed calls, concatenating a call's fragments gives exactly the final `arguments` string. For the JSON formats that string is the model's own object text (the non-streamed reply returns the same text), and a string-encoded `arguments` value arrives decoded in one fragment. For Qwen3-Coder it is compact JSON with keys in generation order: a parameter the tool schema types as `string` streams as escaped fragments, any other value is sent once its `</parameter>` arrives. DeepSeek-V4 DSML streams the same compact object: a `string="true"` value as escaped fragments of the text verbatim, any other value once its `</｜DSML｜parameter>` arrives. If a later duplicate DSML parameter invalidates an invoke, Chat cannot retract fragments it already sent. A valid same-name sibling is emitted separately, not appended to the discarded call. Other formats keep the single end-of-stream chunk.

The end-of-generation parse stays authoritative. A call is streamed only after its name passes the declared-tool filter, and a named `tool_choice` keeps the other calls off the stream entirely (they keep their `index` slot, as before). Text inside a thinking block is never streamed. The id in the first chunk is the call's id for the rest of the stream: a model-supplied Mistral list `id` is used only when it precedes `name` (validated and de-duplicated as in the non-streamed parse), otherwise the server mints one at the first chunk and a later model id is ignored. When the final parse disagrees with what was streamed (a different call count, name, or arguments), the server logs a `warn` with the request id, sends no further fragment for that call, and emits the parsed call in one shot, under a new `index` when the streamed call already used its slot. `finish_reason` still follows the parsed calls.

**Thinking markers inside calls** (#4044). On a request that declares `tools`, a `<think>...</think>` block inside a bare `<function=` or `<invoke name=` call that owns the reply is part of the call's arguments, and on a request whose prompt did not open a thinking block a lone `</think>` inside a call's arguments is argument text, in the stream and in the non-streamed reply alike. A request without `tools`, and every Anthropic Messages non-streamed reply, follow the same rule since #4067. A whole reply that is one bare JSON tool call is a call with empty `content` on the stream as well as the final reply. Since #4072 an undeclared bare call before a lone `</think>` never becomes non-streamed reasoning, and whitespace in front of a leading JSON value is dropped on the stream as the final reply trims it. An unprimed reply with a lone `</think>` and no call block still differs on purpose: the final reply cuts at the close, the stream does not. Since #4078 a `<tool_call>` wrapping a `<function=` block that lacks `</function>` ends at its `</tool_call>` on the final parse as on the stream, so the text after it stays in `content`, and with tools declared the stream drops whitespace in front of the first visible text as the final reply trims it. A literal `</tool_call>` spelled inside the arguments of a `<tool_call>`-wrapped call (Functionary or Qwen3-Coder body) ends the block on the final parse, as it already did on the stream and for Hermes JSON calls, so such a call is cut where it used to parse; Qwen4 is unaffected because its spelled markers are masked before the parse. Since #4082 the non-streamed `content` is produced by the stream's filter run over the whole reply, on every route and for every tool-call format, so it is the text a streaming client receives. The stream now also drops the whitespace in front of the first visible text on a request without `tools`, as the non-streamed reply always trimmed it; the CLI's plain-completion rendering is unchanged. A request that continues an assistant prefill with visible text (a trailing assistant message on Chat Completions or Responses, an Anthropic Messages prefill, with or without `echo`, single node, in-process or through the router) has already started its content, so the continuation's leading whitespace is kept on both paths: prefill `"Hello"` gives `" world"`, where the non-streamed reply used to return `"world"`. A prefill that is empty or only whitespace does not count. The unprimed lone `</think>` cut above is the only exception. See `docs/supported-models.md` for the full rules.

**Streamed calls and the final reply** (#4084). A streaming client never receives a tool call the non-streamed reply would not return. The final parse replays the reply through the incremental call streamer once per request, and the same walk supplies the reply's `content` and reasoning; when the format dispatcher drops a call the stream already sent, or reads its complete arguments differently (text after the call hands the reply to another family, for example a Harmony header after a `[TOOL_CALLS]` call), the calls the stream sent are the reply's calls on both paths. A reply written in one format is unaffected. With a named `tool_choice` the stream sends only the chosen function's calls, so only those bind the final parse: a mixed-format reply that names the chosen call in a later format still returns it on both paths. Bare JSON (`{"name": ..., "parameters": ...}` with no marker, as Llama 3.x writes it) is a call only as the whole reply, which is known at the end of generation, so its calls are no longer streamed incrementally: they arrive complete in the final tool-call chunk. `<|python_tag|>` calls still stream. The stream filter holds an undecided `<function=` opener ahead of a header that is still waiting for its `<|message|>`, so `content` no longer depends on where the fragments were cut. An assistant prefill echoed with `echo: true` is literal text on both paths: the reply filter starts after it, as a continuation, where the non-streamed reply used to run the prefill through the filter (trimming it and reading markers in it). After a prefill with visible text, a continuation that is one whole bare JSON call is still a call with no `content`. For Qwen4, a non-streamed reply that spells no marker now keeps control-token provenance, so other families' markup in it is text as on the stream, and a request whose stop strings contain `<` or `>` uses text matching on the non-streamed reply as it already did on the stream. A failed Responses run keeps a prefill continuation's leading whitespace in its message text. The unprimed lone `</think>` cut stays the only content exception. One call exception is known: a streamed call that another family's markup cuts off before its arguments form one JSON value (`<function=f><parameter=a>1</parameter>` followed by a Harmony header) is never a call on either path, but a Chat streaming client already holds its partial `tool_calls` delta, as before; Responses closes that item `incomplete`.

**A call cut off by the output limit** (`finish_reason: "length"`) is returned by the non-streamed reply as well as the stream, for the JSON families above (#4019). Its `arguments` are the same text the stream sent, including any whitespace the reply ends with (#4040), so they may not be valid JSON (`{"city": "Pa`). The server keeps `length` as the `finish_reason` in both modes, so a client should check it before running a call. A call whose arguments never reached an object (`<tool_call>{"name": "get_weather"`) is not returned. The Responses MCP loop does not run a call from a length-capped turn, and the in-process chat turn (the CLI REPL and `mlxcel run`) reports `length` rather than `tool_calls` for such a turn.

For Hermes (and Granite, which parses through it), Mistral and Llama 3, an object-valued `arguments` is the model's raw JSON text everywhere, streamed or not, not a re-serialization: key order, spacing and number forms are kept. This is a change from earlier releases, which re-serialized the parsed object. Clients should parse `arguments` as JSON and not compare it byte for byte with a canonical form. The streamer never panics the request: a scanner panic is caught, that fragment is dropped, the newest call's sent text is rolled back to what the client received, streaming stops for the rest of the reply, and the end-of-generation parse sends the unsent remainder in one chunk.

Tool schemas that the grammar engine cannot express fall back to that same
instruction-only path rather than failing the request: the compile failure is
logged at `warn` and generation runs unconstrained. Only a `response_format`
schema, which the client asked for explicitly, turns a compile failure into a
400.

A forced `tool_choice` cannot be combined with a `response_format` schema (400).
The Anthropic `tool_choice` values `{"type": "any"}` and
`{"type": "tool", "name": "f"}` map to `required` and the named form, so the
same rules apply on `/v1/messages`. A `{"type": "tool"}` without a `name`, or a
`type` other than `auto`, `any`, `none` and `tool`, is rejected with 400.

## Observability, persistence, and resumable streams

- `GET /health` and `/v1/health` provide readiness.
- `GET /props` reports resolved model, modality, cache, context, speculative,
  and endpoint configuration.
- `GET /slots` exposes live request-slot state. `--slot-save-path DIR` enables
  save, restore, and erase actions on `/slots/:id_slot`.
- `--metrics` enables Prometheus output at `GET /metrics`, including the
  b10621 `llamacpp:` families and mlxcel-specific families.

A streaming request with `X-Conversation-Id` is retained for resumable delivery.
`GET /v1/stream?conv_id=...&from=N` replays and follows it,
`POST /v1/streams/lookup` reports known ids, and
`DELETE /v1/stream?conv_id=...` cancels and removes it. Without that header, and
for non-streaming requests, a client disconnect cancels the generation; a
[background response](responses-api.md#background-mode) keeps running. A
speculative burst that is decoding stops within one round, and requests that share its
window keep their output. The same holds for a request that ends on a stop string, a
generation bound or a detected loop (#4403): it runs no round after the one that
completed it, on DFlash and MTP alike, and its tokens stream after every round. In a
batched window it is answered at once, with its finish reason and usage, while the other
requests go on (#4453). An MTP burst that is still prefilling stops before its next
prefill piece on Gemma 4 31B, on Gemma 4 12B with CUDA or Metal, on Gemma 4 26B A4B with
Metal, and on Mellum, Nemotron-H, the Qwen 3.5 family, Qwen3.8-Flash-Next and
Qwen4-35B-A3B. The other Gemma 4 targets, Inkling and GLM-4.7-Flash prefill in one
forward, which runs to its end once it has started. In a batched Gemma 4 MTP window that
prefills row by row, a disconnected request stops only its own prefill; the other
batched windows prefill in one forward, which is skipped only when every request in it
is gone. A DFlash burst that
is still prefilling stops before its next prefill piece on Muse Glimmer, Qwen3, Llama,
Raon-1 mini, Qwen4 and Inkling 2; the other DFlash targets prefill in one forward,
which runs to its end; a window of such requests that are all gone skips it, or ends right
after it (#4403). Raon-1 mini does not follow `--prefill-chunk-size`: its pieces
end only at prompt-cache snapshot points, so by default most or all of a prompt is one
piece. `--checkpoint-min-step N` adds a point every `N` tokens, at most 16 points in
all and the ones nearest the end of the prompt.

`--sleep-idle-seconds N` frees the model worker and prompt cache after the idle
window. Health and inspection routes remain available while sleeping; the next
inference request reloads the model and performs its own prefill. Negative
values disable sleep, which is the default. A shutdown request that arrives
while the worker is sleeping exits it without reloading the model, so process
exit does not wait for a load it will never use.

On exit, the server joins its chat model worker and every side worker (audio,
embedding, image, rerank and realtime) before `main` returns, because a thread
that frees MLX arrays after the C runtime's static destructors run aborts a CPU
build with `pure virtual method called`. The join is bounded by a 120 s
`WORKER_EXIT_TIMEOUT` (150 s for the router's pool drain). Model load has no
cancellation point, so a worker that is still loading when the deadline
expires keeps running: the server logs that the worker is still running and
that a CPU build may abort at exit, rather than reporting a clean exit.

## Live settings

`--settings` opts into authenticated `GET` and `PATCH` on `/v1/settings` and
`/settings`. The endpoint is absent by default. Startup refuses to expose it on
a non-loopback TCP listener without an API key; loopback and Unix-socket
listeners may run it without authentication.

```bash
mlxcel-server -m gemma-4-E2B-it-qat-4bit \
  --host 0.0.0.0 --api-key change-me --settings

curl http://localhost:8080/v1/settings \
  -H 'Authorization: Bearer change-me'

curl -X PATCH http://localhost:8080/v1/settings \
  -H 'Authorization: Bearer change-me' \
  -H 'Content-Type: application/json' \
  -d '{"default_temperature":0.2,"reasoning_budget":1024}'
```

GET returns the typed schema, current values, and a stable fingerprint. A plain
object PATCH performs a merge; the explicit form is
`{"op":"merge|replace","values":{...}}`. Valid independent settings are
published together through one atomic swap, while read-only or invalid names
are returned in `rejected`. Mutable groups include request timeouts, generation
defaults, DRY, language bias, reasoning budget, chat-template kwargs, loop
detection, and diffusion defaults.

Read-only entries report their startup value as plain JSON: an absent value is
`null`, an enum is its CLI spelling (`preemption_policy: "longest-first"`,
`decode_storage_backend: "auto"`, `serving_mode: "hybrid"`), and a structured
value such as `tensor_parallel`, `prompt_cache`, `batch_kv_quant` or
`cors_policy` is a flat object of named fields (schema type `object`, or
`object_or_null` for `gcp`, `pipeline_parallel_runtime` and
`remote_pipeline_stage`). `kv_cache_budget` is the `--kv-cache-budget` spelling
(`auto`, `disabled`, or a byte count) or `null`.

## Transport and access control

Configure API keys with repeatable `--api-key` values, comma-separated values,
or `--api-key-file`. With keys enabled, only `/`, `/health`, and `/v1/health`
are public; model, metrics, settings, router, and generation routes require a
valid bearer key.

The default CORS mode follows b10621 and is permissive. Use
`--allowed-origins` for an explicit list, or the `--cors-*` compatibility flags
when migrating an existing llama-server command. TLS is enabled by supplying
both `--ssl-cert-file` and `--ssl-key-file`. A `--host` ending in `.sock` starts
a Unix-domain-socket listener, and `--api-prefix` nests all routes below a path.

```bash
# API keys from a list or file; both sources are combined.
mlxcel-server -m gemma-4-E2B-it-qat-4bit --api-key alice-key,bob-key
mlxcel-server -m gemma-4-E2B-it-qat-4bit --api-key-file /etc/mlxcel/api-keys

# Restrict browser CORS, or serve HTTPS.
mlxcel-server -m gemma-4-E2B-it-qat-4bit \
  --allowed-origins https://app.example.com,https://admin.example.com
mlxcel-server -m gemma-4-E2B-it-qat-4bit \
  --ssl-cert-file cert.pem --ssl-key-file key.pem

# Serve below a path prefix or on a Unix domain socket.
mlxcel-server -m gemma-4-E2B-it-qat-4bit --api-prefix /llama
mlxcel-server -m gemma-4-E2B-it-qat-4bit --host /run/mlxcel.sock
```

A graceful shutdown removes the server's own socket file (only if the path is
still a socket). A server that was killed (SIGKILL, a crash) leaves it behind, so
a start on the same path replaces a socket nobody listens on any more. It does not replace a socket
another server is still listening on, a socket it cannot probe (no permission to
connect, or a socket of another type), or an entry at that path that is not a
socket (a regular file, a symlink): the start fails and the entry is left as it
is. On macOS a listener whose accept queue is completely full answers like a
socket nobody listens on and is not recognised as in use.

The public set is matched literally against the request path as the client sent
it, prefix included. With `--api-prefix /llama` and keys enabled,
`/llama/health` and `/llama/v1/health` are therefore not public and need a
bearer key, which matches llama-server b10621. The unprefixed `/health` is still
treated as public but is not mounted, so it answers 404. Health probes that
cannot send a key (for example a load balancer) should not be pointed at a
prefixed server with keys enabled. Startup logs a warning when both are set.

With `AIP_MODE=PREDICTION`, the server also honors the Vertex AI custom-container
`AIP_HTTP_PORT`, `AIP_HEALTH_ROUTE`, and `AIP_PREDICT_ROUTE` variables. See
[`environment-variables.md`](environment-variables.md) for the complete
environment map.

## Graceful shutdown

`mlxcel-server` and `mlxcel serve` stop on SIGTERM (`docker stop`, Kubernetes
pod deletion, systemd) and on SIGINT (Ctrl-C) through the same bounded drain.
This matters most in a container, where the server runs as PID 1 and the kernel
would otherwise ignore both signals until the supervisor's SIGKILL.

On the first signal the server logs `shutdown signal received: SIGTERM` (or
`SIGINT`) and:

1. Closes the listener, so a new connection is refused rather than answered.
2. Closes idle keep-alive connections at once and lets every request in
   progress finish, a streaming response included: the client still receives
   its final `data: [DONE]` event. An in-progress TLS handshake counts as in
   flight.
3. Aborts the connections still open after `--shutdown-timeout` seconds
   (`MLXCEL_SHUTDOWN_TIMEOUT`, default `30`) and logs
   `shutdown: drain timeout after N s, aborting M connection(s)`. `0` aborts
   them at once.
4. Removes its Unix socket file, for a `--host` ending in `.sock`.
5. Joins its model workers and exits.

| Outcome | Exit code |
| --- | --- |
| All connections drained | `0` |
| Drain hit `--shutdown-timeout` and aborted connections | `0` |
| A second SIGTERM or SIGINT during the drain (`second shutdown signal; exiting without drain`) | `1` |

On Linux the server takes both signals on a thread of its own and registers no
handler, so a library that installs one, as NVRTC does while it compiles CUDA
kernels, cannot change these outcomes. A signal during a compile waits for the
compile, because the request that needs the kernel is drained like any other.

A signal that arrives while the model is still loading is not lost: the server
does not start serving once the load finishes and exits through the same worker
join. Set the supervisor's grace period above `--shutdown-timeout` plus the
worker join (Kubernetes `terminationGracePeriodSeconds`, `docker stop -t`), so
the drain ends before the SIGKILL. A WebSocket on `/v1/realtime` has left the
HTTP connection once upgraded and is cut when the process exits.

In router mode (`--models-dir`, `--models-preset`) the same drain bounds the
HTTP side; the router then unloads its child models within its own fixed
150-second lifecycle bound. A remote pipeline stage stops on either signal as
well.

A disaggregated prefill or decode node (`--node-role`) also drains the work it
does for other nodes: see
[stopping a role node](distributed.md#stopping-a-role-node).

## Deliberate non-goals

mlxcel does not ship llama-server's embedded Web UI and does not run
llama-server's built-in tools, its `/tools` endpoint, an agent mode, or the UI
CORS proxy. Its own bundled WebUI is a separate, opt-in feature started with
`--webui`; see [`webui/README.md`](webui/README.md). Enabling those
compatibility flags fails at startup instead of silently pretending that the
capability is active. `/tools` and `/cors-proxy` retain the disabled-feature
response shape expected by clients. Client-declared tools and parsed
`tool_calls` remain supported because execution stays with the client.

MCP servers are the one exception, and only as an explicit opt-in:
`--mcp-tools` with `--mcp-servers-config` or `--mcp-servers-json` runs a
server-side MCP tool loop for the built-in `mcp` tool of `/v1/responses`. It is
off by default, refused on a non-loopback listener without API keys, and
unavailable in router mode and on distributed launches (tensor-parallel, pipeline-stage, `--node-role`); without `--mcp-tools` the two server-set flags still
fail startup. See
[`responses-api.md`](responses-api.md#mcp-tools-server-side-tool-loop).

For every llama-server option and native field, including intentional differences
not repeated here, consult [`llama-server-compat.md`](llama-server-compat.md).
