# Continuous batching and disaggregated serving

`mlxcel-server` (and `mlxcel serve`) runs a continuous-batching scheduler: it
admits concurrent requests into a running batch, interleaves prefill and decode,
and streams each request's tokens as they are produced. This document covers the
batching scheduler, how it uses the paged KV cache, and the disaggregated
serving roles that split prefill and decode across processes.

## Contents

- [Continuous batching](#continuous-batching)
  - [Serving-throughput defaults](#serving-throughput-defaults)
  - [Token-exactness: `mlxcel run` and the server](#token-exactness-mlxcel-run-and-the-server)
  - [Seeded sampling does not depend on the batch](#seeded-sampling-does-not-depend-on-the-batch)
  - [One prefill plan, and when a prompt-cache hit reproduces a miss](#one-prefill-plan-and-when-a-prompt-cache-hit-reproduces-a-miss)
  - [When a long prompt answers differently next to other requests](#when-a-long-prompt-answers-differently-next-to-other-requests)
  - [Decode headroom under a tight budget (`--kv-admission-watermark`)](#decode-headroom-under-a-tight-budget---kv-admission-watermark)
  - [How a chunked prefill shares ticks with decode (`--prefill-grant-interval`)](#how-a-chunked-prefill-shares-ticks-with-decode---prefill-grant-interval)
  - [A per-step token budget (`--max-num-batched-tokens`)](#a-per-step-token-budget---max-num-batched-tokens)
  - [Mapping from vLLM and SGLang options](#mapping-from-vllm-and-sglang-options)
  - [Bounding the batched-prefill transient (`--max-batch-prefill-tokens`)](#bounding-the-batched-prefill-transient---max-batch-prefill-tokens)
  - [Paged decode and the prompt-prefix cache](#paged-decode-and-the-prompt-prefix-cache)
  - [Speculative decoding under continuous batching](#speculative-decoding-under-continuous-batching)
  - [Prompt lookup under continuous batching](#prompt-lookup-under-continuous-batching)
  - [A full model as the drafter under continuous batching](#a-full-model-as-the-drafter-under-continuous-batching)
- [Disaggregated serving](#disaggregated-serving)
  - [Multi-node routing, load balancing, and failover](#multi-node-routing-load-balancing-and-failover)
  - [Example: three processes on localhost](#example-three-processes-on-localhost)
  - [Scope and limitations](#scope-and-limitations)
  - [Mixed full/sliding cache families](#mixed-fullsliding-cache-families)

## Continuous batching

The scheduler keeps up to `--parallel` sequences active at once. Each step it
either admits and prefills queued prompts (chunked at 2048 tokens while no other
sequence is decoding and 512 while a decode batch is live, unless overridden)
or advances the active batch by one decode token, then streams the new tokens
out. The scheduler decides what runs; the engine runs it.
`mlxcel_core::engine::Engine` owns the model and the KV pool,
and every model forward, sampler draw and finish step the scheduler needs goes
through `Engine::prefill`, `Engine::step` (one entry for every row count: a
lone request is a batch of one) and the pipelined `submit` / `finish_rows` pair
([ADR 0007](adr/0007-unified-batch-native-engine.md), [ADR 0009](adr/0009-engine-step-api.md)).
A batch of one samples through the per-row chain; a larger batch whose rows
share fused-compatible parameters takes one fused `[B, vocab] -> [B]` draw.
Either way the sampled tokens are evaluated through the fallible MLX boundary
before they are read, so an MLX throw finishes the affected request(s) with an
`inference backend error` instead of aborting the server (#822). Admission, tick policy, preemption, the prompt cache, disaggregated handoff and
the speculative burst generators stay in the scheduler. Relevant flags:

| Flag | Default | Purpose |
|------|---------|---------|
| `--parallel N` | 4 | Maximum active (in-flight) sequences; caps the concurrent decode batch. |
| `--max-batch-size N` | (= `--parallel`) | Maximum sequences decoded together in one batched step. |
| `--max-batch-prefill N` | 4 | Waiting requests taken into one prefill window: one padded forward on families that support it, otherwise one unchunked forward each. With `--max-num-batched-tokens` it is also the largest number of prompts prefilled in one step. Models that pad prompts of different lengths into one forward (Gemma 4, Llama 3 and Qwen 3 among them) raise it to 64, and the token cap to 16384, when both are left at their defaults. It can change greedy text: see [below](#when-a-long-prompt-answers-differently-next-to-other-requests). |
| `--max-batch-prefill-tokens N` | (derived) | Padded-token budget bounding one batched prefill's transient memory. Unset derives `2 * max_batch_prefill * min(prefill_chunk_size, 512)`, or 16384 for a model that raises the `--max-batch-prefill` default; `0` disables the cap. |
| `--max-queue-depth N` | 32, or the slot count when larger | Maximum queued (not yet admitted) requests. Without the flag the queue holds at least one wave of `--parallel` requests. |
| `--prefill-chunk-size N` | 2048 alone; 512 with live decode | Token chunk size for both scheduler states when explicitly set. `--batch-size` / `LLAMA_ARG_BATCH` and `MLXCEL_PREFILL_CHUNK` are equivalent overrides. Without one, the scheduler chooses per tick to preserve single-stream TTFT while bounding admission's effect on active decode latency (#2228), and on Metal an idle tick folds a trailing piece shorter than half a chunk into the piece before it (#3052). An explicit value, `2048` included, keeps the plain split, and so does `--max-num-batched-tokens`. Because the default follows the decode state, it can change greedy text: see [below](#when-a-long-prompt-answers-differently-next-to-other-requests). |
| `--prefill-grant-interval N` | 16 | Decode ticks a parked chunked prefill yields before it is granted one; bounds an admitted long prompt's time to first token. `0` disables the grant (unbounded wait). Ignored while `--max-num-batched-tokens` is set. |
| `--max-num-batched-tokens N` | unset | Per-step token budget (vLLM's `max_num_batched_tokens`, env `MLXCEL_MAX_NUM_BATCHED_TOKENS`). Each step decodes every running row and spends the rest of `N` on chunked prefill and admission in the same tick. Unset keeps the tick alternation. See below. |
| `--kv-admission-watermark F` | 0.01 | Fraction of the paged KV block budget (`0.0` to `0.5`) a prefill admission keeps free while rows are decoding, so they can grow without being preempted. `0` disables it. See below. |
| `--enable-preemption` | off | Allow evicting a lower-priority sequence to admit a waiting one. |
| `--no-batch` | off | Disable batching and serve sequentially (the legacy single worker). |
| `--no-prompt-cache` | off | Disable the prompt-prefix KV cache (it is on by default). |

### Serving-throughput defaults

The shipped defaults are tuned for multi-client serving. Batched decode reads
each weight once per step regardless of how many sequences share the step, so
aggregate throughput scales with concurrency until the batch hits the compute
roofline, while per-request decode rate falls proportionally. The defaults:

- `--parallel 4`: admit a decode batch of up to 4. The worker clamps this to 1
  for families where `supports_batching()` is false, so the default is safe for every
  architecture. When an explicit split configuration is clamped this way, the
  worker restores the whole configured context as the one effective request
  window and publishes that post-load value to `/props`, `/slots`, and
  `/v1/models`.
  The remaining clamps are the epic's class D exclusions: diffusion generation (`diffusion_gemma`, `llada2_moe`, and Nemotron-Labs-Diffusion and MIR in their `diffusion` and `linear_speculative` modes); document/encoder-decoder runtimes (`florence2`, `nemotron_parse`, Falcon OCR text/VLM and `unlimited_ocr`); the session-owned `nemotron_voicechat` speech pipeline; Phi4MM-VL's per-request LoRA selection; NemotronNAS and LongCat Flash/Flash Ngram, which keep one model-owned cache set (#2544; NemotronNAS allocates one cache per attention block rather than per `num_layers()`, so a batch-capable layout is a follow-up); and the loaded-model fallback of `TensorParallelGemma4Model`. The rank-sharded Gemma 4 path and `Gemma4UnifiedModel` already support batching and are not clamped. These exclusions have no batched-decode throughput claim in #2574.
  `supports_batching()` being true does not by itself mean a family runs one
  forward per tick: families with a native decode path include Llama 3,
  Llama 4, Qwen 3, Gemma 3, Gemma 3n text/VLM, Gemma 4 text/VLM/Unified,
  Helium, Qwen3-MoE, Ministral 3, ExaOne 4, Mellum, Laguna, Flint, Step 3.5,
  Step 3.7 VLM text decode, AFMoE (Trinity), Kolibri-1, PLaMo 3, DeepSeek V4,
  IQuestLoopCoder, Inkling text/VLM, and Inkling 2 text/VLM. The latter seven model-owned families batch projections and
  feed-forward operations while retaining sequence-local attention caches;
  Inkling stacks convolution tails and DeepSeek V4 updates pooling per row.
  Inkling 2 (#3377) runs one forward over every row, including Mini's three
  loop passes and their message controllers; only the attention core
  (relative mask, sliding window, sink, log scaling) runs per row, and each
  convolution stacks the rows' histories left-padded to the longest and hands
  each row back the history its own forward keeps, so per-row trims stay
  exact. Inkling 2 also batches a cohort of cold prompts in one padded
  prefill: rows are right-padded and every mask and convolution is causal, and
  a batched forward of more than one token keeps as many convolution rows as
  it appends, so `trim_state` removes any row's padding exactly.
  AFMoE and Kolibri-1 keep their full-fused B=1 expert implementation per row when that
  kernel is active, while unsupported or disabled configurations retain the
  native whole-batch expert graph.
  Other native families include
  Apertus, Cohere, Cohere 2,
  Ernie 4.5 dense, ExaOne, Gemma, Gemma 2, GLM-4, Granite, Hunyuan v1 dense,
  GPT-2, GPT-BigCode, GPT-NeoX, GPT-OSS, InternLM 2/3, MiMo, MiniCPM, MiniMax-M3,
  Nanbeige4.2, NanoChat, Nemotron, OLMo, OLMo 2/3, OpenELM, Phi, Phi-3, Phi-3-small,
  StableLM, BitNet, Seed-OSS, SmolLM3, StarCoder2, Talkie, Lille 130M, and
  TeleChat3, Mixtral, PhiMoE, Phixtral, Qwen2-MoE, OLMoE, DBRX, DeepSeek v1,
  GLM-4 MoE, ERNIE 4.5 MoE, Hunyuan MoE, Bailing MoE, Dots1, MiniMax,
  Klear, Solar Open, Exaone MoE, and Cohere 2 MoE, plus the MLA backbones
  DeepSeek V2/V3/V3.2, MiniCPM3, Mistral 4,
  GLM-4 MoE Lite, Youtu, and the Qwen2-VL/Qwen2.5-VL/Qwen3-VL/
  Qwen3-VL-MoE/Qwen3-Omni text-decode paths. Qwen VL partitions identified
  single-token rows into plain-RoPE and MRoPE groups while preserving row
  order; prefill, missing sequence ids and stored-position rows retain exact
  per-row dispatch. Qwen3 DeepStack state is keyed by sequence id (#2567): a
  row that carries image features leaves the plain group, and decode never
  injects, so no whole-batch fallback remains. GLM-4V (also used by GLM-OCR), GLM-4V
  MoE, Hunyuan-VL, ERNIE-4.5-MoE-VL, PaddleOCR-VL, and Cohere Compass likewise
  group identified decode rows by their plain/MRoPE position mode, execute one
  decoder graph per group, and scatter logits back to scheduler order.
  Distinct per-sequence deltas stay native; stored-position rows, prefill, and
  missing sequence ids retain exact per-row dispatch. Compass preserves its
  sliding/full attention split, and its DeepStack state is keyed by sequence
  id as well (#2567). ERNIE decode always
  uses the text expert bank; its image-token expert dispatch remains prefill
  only. The tensor-parallel Llama, Qwen 3, Qwen 3 MoE, Qwen 3.5,
  Gemma 3, ERNIE 4.5, and
  Hunyuan v1 dense runtimes also share one native decode graph across active
  rows at each rank and layer. Phi-3V, Phi-4-SigLIP, Granite Vision,
  DeepSeek-OCR, OCR-2, GLM MoE DSA, DeepSeek-VL2, Kimi-VL, MiniMax-M3-VL,
  and Youtu-VL delegate text-only decode to their native text tower. Molmo,
  Molmo 2, Molmo-Point, Moondream 2/3, and Jina VLM run their text
  towers natively across active decode rows; their VLM wrappers delegate that
  token-only path without entering the vision tower. DotsOCR and MiniCPM-o
  likewise delegate to their already-native Qwen 2 and Qwen 3 towers. Mllama
  keeps each request's image state (the cross-attention states and the
  per-layer image K/V derived from them) under its sequence id (#2567): rows
  without an image batch natively while their cross-attention layers are
  identities, and rows with an image run one at a time over their own entry,
  scattered back to scheduler order. Baichuan-M1 keys its per-layer K/V
  convolution state by sequence id as well (#2567) and decodes per row through
  the sequence-aware dispatch, so rows never share state, but it does not run
  one fused graph over the batch. The conv state keeps a bounded history of
  its recent appends (prefill tokens included, so the history stays
  contiguous), which lets a pipelined decode lookahead be unwound exactly:
  Baichuan-M1 keeps the pipelined lookahead and rewinds the conv state through
  `rewind_decode_appends` alongside the KV trim. It has no padded prefill,
  because a padding token would become the conv state's "last token" and the
  scheduler's KV trim does not reach that state. Its conv state is not part of
  the scheduler's KV slice
  (`LanguageModel::kv_cache_captures_sequence_state()` is `false`), so it is
  excluded from prompt-cache adopt and donate, from Automatic Prefix Caching,
  and from the disaggregated KV handoff: a restored KV prefix would arrive
  without the conv state of its last token.
  GPT-OSS keeps its mixed full/sliding KV caches under each sequence id.
  Its native decode batches projections, norms, experts, and the output head,
  while attention runs per row to preserve learned sinks and independent
  sliding-window offsets. It disables padded prefill because its rotating
  state cannot trim padding. Prompt-cache reuse and decode lookahead remain
  disabled for this model-owned state.
  Mamba2, Mamba1/Falcon-Mamba, Jamba, LFM2/LFM2-MoE, RecurrentGemma, RWKV7, Z1T, Nemotron-H, GraniteMoeHybrid, Falcon-H1, and PLaMo2 keep recurrent state under each sequence id and run native width-one decode across active rows (#2571, #2573). The existing recurrence runs once over stacked state, then each row receives an independent state copy; attention KV stays row-local, including RecurrentGemma's independently wrapped rotating windows. A batch mixing initialized and absent recurrent state falls back to identified per-row forwarding for that step, as do multi-token or masked calls. LFM2-VL and Nemotron-H Nano Omni delegate text decode and model-owned storage accounting to their towers. Granite 4 Vision keeps `supports_batching()` enabled but deliberately executes identified rows separately: on an Apple M3 Ultra, `mlx-community/granite-4.0-3b-vision-4bit` changed two of three free-form greedy outputs under native B=3 quantized decode, despite a 3/3 exact constrained smoke and an image-conditioned B=1 versus B=4 trace whose 4/64 top-1 changes were all low-margin (largest reference gap 0.125, zero decided-position changes). The per-row wrapper preserves the issue's exact solo-output requirement without disabling concurrent admission; the Granite text tower remains native. Padded-prefill, snapshot-reuse, and paged-attention eligibility are unchanged; growing attention KV lengths are synchronized into server paged accounting, while recurrent and stateless layers reserve no fictitious KV blocks.
  Qwen3-Next, Qwen 3.5, Bailing MoE Linear, Kimi Linear, and Kimi K3 likewise run native single-token decode over stacked gated-delta, GLA, or KDA state while retaining sequence-local full-attention or MLA caches (#2572). Fresh/initialized mixtures and unsupported multi-token or masked calls keep the identified per-row path. Qwen 3.5 preserves its existing batched-prefill policy and resolves MRoPE positions per sequence; batches containing stored or multimodal positions keep full attention per row while the recurrent and feed-forward work remains batched. Qwen 3.5 VLM already delegates identified decode to its text tower, and Kimi K3 VLM now does the same. NemoChonk (Mistral 5 Nano) stacks its Gated DeltaProduct state the same way and keeps its sparse-attention caches per row (#4663).
  Every other batching
  family runs the
  `LanguageModel` default, which calls the single-sequence `forward()` once per
  row and evaluates the B graphs together, so its aggregate scaling comes only
  from overlapping independent single-token graphs. The 2026-09-04 M1 Ultra
  profile
  in `docs/benchmark_results/versions/v0.7.0.md#moe-batched-decode-m1ultra-2026-09-04` measured
  that fallback on `qwen3-30b-a3b-4bit` before the override landed.
  MiniMax-M3 sparse attention keeps its extra index-key head in the cache, but
  passes only the model's value heads to attention. This also corrects the
  prior single-row path, where cache allocation padded values to the
  index-augmented key-head count and could produce a K/V head-shape failure.
  Batched decode projects index keys and queries once for the full batch, then
  slices them by row after each row's cached prefill.
  At startup the worker reports either `decode path: native batched forward` or `decode path: per-row fallback (aggregate decode throughput will not scale with --parallel)` for every batching-capable model. Qwen 4 Exp and Muse Glimmer currently report the fallback because their serving decode-width paths still dispatch identified rows sequentially; an anonymous-batch or batched-prefill override does not make serving decode native. Hy4 (`hy_v4`) reports it as well: its attention sinks rule out the shared batched MLA decode rows, so every attention step is per sequence (#2354).
- `--max-batch-prefill 4`: take up to 4 pending prompts into one prefill window
  (64 on models that raise the default, see the table above). Only families that
  opt into `supports_batched_prefill()`, for example Llama 3, Qwen 3 and Gemma 4,
  run it as one forward. Qwen 3.5 does so only for prompts of equal length. Other
  families take as many prompts and run one forward each.
- Prompt-prefix cache on, bounded to a 2 GiB KV budget (`--prompt-cache-*` to
  retune). A repeated shared prefix (for example a long system prompt) is
  prefilled once and reused.

Exaone MoE has an intentional historical B=1 exception: its former `LanguageModel` adapter discarded K/V on every call and copied back only an offset. The corrected path retains request history and matches the persistent `AnyKVCache` reference across the sliding window, so outputs may differ from that broken baseline even at one request (#2559).

Escape hatches restore the previous single-client behavior: `--parallel 1`
(single decode slot), `--no-batch` (legacy sequential worker: the same scheduler at `max_batch_size=1`),
`--max-batch-prefill 1` (sequential prefill), and `--no-prompt-cache`.

### Token-exactness: `mlxcel run` and the server

`mlxcel run` (with and without `-p`) and its chat REPL are clients of the
server engine since epic #2166 Phase 5 (issue #2173, [ADR 0007](adr/0007-unified-batch-native-engine.md)).
They start the model worker in-process at one slot (`--parallel 1`,
`--max-batch-size 1`, so decode storage resolves to dense) and submit each
turn through the `/v1/chat/completions` request path: the same chat-template
render, the same worker options, the same `StreamFilter` reasoning split, tool
parsing and stop strings. No HTTP listener is opened. The CLI's sampling flags
become that server's options (`mlxcel run --temp 0.7` resolves like
`mlxcel-server --temp 0.7`), and the CLI keeps greedy as its base sampler when
`generation_config.json` is silent.

The contract is an equivalence invariant rather than shared code: for the
same chat request under `MLXCEL_SDPA_DETERMINISTIC=1`, greedy output from
`mlxcel run -p` and from the server is identical. `make engine-parity
MODEL=<dir>` checks it with arm `e:run` (the settings `run -p --temp 0` builds)
against arm `f:server` (the same request on the `mlxcel-server` default
  configuration, four slots, paged storage when the model supports it), prompt
cache off on both. On GB10 both pairs are identical for Qwen3-1.7B 4-bit and
Llama-3.2-1B 4-bit. The same run compares the server at B=1, dense and paged,
with the raw-completion client (arm `d:engine`, `mlxcel_core::engine::DirectEngine`)
and with `mlxcel generate`'s own call of that client (arm `a:cli`, which adds
the one-token warmup `generate` runs), so a divergence can be placed on the
scheduler's policy, the storage, or the engine. Since Phase 6 (#2176) every
front renders the chat template through one function (`server::chat_front`),
so the arms on the harness's render and the `e:run` / `f:server` arms see the
same prompt, `enable_thinking` default included.

Two server features still change near-tie greedy tokens and are tracked as
measured divergences rather than covered by the invariant: a prompt-cache hit
forwards only the suffix of a cached prefix (the chat REPL runs with the cache
on, the server default; `run -p` runs with it off because one request has
nothing to reuse), and continuous batching with other live sequences. To
reproduce the single-request path on the server, use `--max-batch-size 1`
(dense storage) or `--decode-storage-backend dense` while keeping the default
admission width, and `--no-prompt-cache`.

On ROCm the invariant holds without `MLXCEL_SDPA_DETERMINISTIC` (the variable is read only by the CUDA overlay), and the dense-vs-paged pair is a recorded divergence index rather than a gate ([ADR 0007](adr/0007-unified-batch-native-engine.md), "What parity means on ROCm and Metal"). Measured on gfx1151 after the epic (#2192, [results](benchmark_results/versions/v0.8.0.md#rocm-unified-engine-gfx1151-2026-10-08)): on Qwen3-0.6B 4-bit and Llama-3.1-8B 4-bit every pair the harness compares is identical for the greedy and the seeded case, the paged arm included (it ran the HIP paged v2 kernel, 1764 to 2080 launches per run), except the documented seeded prompt-cache miss-vs-hit row; a 128-token teacher-forced decode-step trace of a dense server against a paged server disagrees at TODO_PAGED positions and at TODO_PAGED_DECIDED decided positions. On the Mamba hybrid granite-4.0-h-tiny 4-bit the CLI, `run` and the dense server are identical; paged storage is `n/a` (the worker falls back to dense), and the prompt cache's history-boundary split (`prefill[0..45)+prefill[45..48)` against the cache-off `prefill[0..48)`) is a different partition, so the cache-off and cache-miss arms diverge there, at token 47 greedy and token 0 seeded.

> Backend note (CUDA / Blackwell, e.g. GB10): batched decode used to be a
> throughput wash on CUDA because the `M*B < 8` quantized matmul fell back to
> per-row qmv, re-reading the weights once per sequence (aggregate flat at
> ~45-50 tok/s across B=1/2/4 on llama-3.1-8b-4bit). The multirow qmv path
> (issue #725, `MLXCEL_QMV_MULTIROW`, on by default) amortizes the weight reads
> across the batch, so aggregate decode now scales with concurrency on CUDA
> too: 40.4 / 68.5 / 74.2 tok/s at 1/2/4 clients on llama-3.1-8b-4bit on GB10
> (vs 40.5 / 49.8 / 49.6 with the kill switch off). Scaling stays sublinear
> versus Metal because attention KV reads still grow with B. A decode batch
> `[B, 1, K]` over a shared 2D weight also folds into rows (#2690): from 8 rows,
> and on compute capability 12.1 from 5 rows of a weight of at least 2^24
> elements, it runs one GEMM that reads the weight once. On an RTX Spark N1X that
> lifts 8-client aggregate decode 1.2x to 3.2x across four models
> (`docs/benchmark_results/versions/v0.8.0.md#cuda-qmm-fold-batch-n1x-2026-10-31`). The older
> advice to keep `--parallel` at 7 or below predates the fold, and GB10 has not
> been re-measured with it. See
> `docs/benchmark_results/versions/v0.4.0.md#qmv-multirow-gb10-2026-07-11`. `--max-batch-prefill`
> (large-M, tile-tuned, `docs/benchmark_results/versions/v0.4.0.md#qmm-sm121-tile-tuning-gb10-2026-07-10`)
> and the prompt cache remain independent wins on CUDA.

Memory sizing: the KV footprint grows with the active batch, so budget for up to
`--parallel` concurrent sequences' KV. With auto `--parallel -1`, mlxcel
matches b10621's unified default: four slots are exposed, every slot can use
the whole `--ctx-size` window, and the scheduler enforces that all live
prompt+generated tokens together stay within that shared budget. With an
explicit positive `--parallel` (or explicit `--max-batch-size`) the context is
split across the active slots (`ctx_size / parallel` per slot) unless
`--kv-unified` is also set; `--no-kv-unified` forces split windows. Leave
`--ctx-size` at 0 to use the model default. Admission control
(`--kv-cache-budget`, `--max-kv-size`) still sheds load under pressure, so a
large `--parallel` degrades to queueing rather than OOM.

Measured scaling (Apple M1 Ultra, Metal; `meta-llama-3.1-8b-instruct-4bit`,
512-token prompt, 128 new tokens; `scripts/bench_serving_concurrency.py`).
The baseline column is the previous default `--parallel 1`. The batched column
was measured with `--max-batch-prefill 4` and a batch ceiling high enough to
expose each concurrency level (`--parallel 8`), so the 8-client row reflects a
`--parallel 8` server; the shipped default is `--parallel 4`, whose batch caps
at 4 (the 4-client row is the default at saturation, and 8 clients would run 4
batched plus 4 queued). Aggregate is tokens/sec summed across concurrent
clients; TTFT is time-to-first-token:

| clients | aggregate tok/s (`-p1`) | aggregate tok/s (batched) | TTFT mean ms (`-p1`) | TTFT mean ms (batched) |
|--------:|------------------------:|--------------------------:|---------------------:|-----------------------:|
| 1 | 56.6 | 56.8 | 889 | 783 |
| 2 | 71.5 | 99.9 | 1150 | 114 |
| 4 | 65.6 | 107.9 | 3257 | 189 |
| 8 | 62.8 | 105.1 (`-p8`) | 7514 | 348 (`-p8`) |

At 4 concurrent clients the default delivers 1.90x the single-client aggregate
throughput and cuts mean TTFT under load ~17x (3257 ms to 189 ms), while
single-client throughput is unchanged. On a higher-bandwidth decode target (for
example GB10) the weights-read amortization headroom is larger; that number is
pending a CUDA measurement session.

The batched-decode default is paired with an `auto` paged KV budget
(`--kv-cache-budget auto`, the default): the #122 block-budget admission bounds
KV for the concurrent batch and returns backpressure instead of letting four
full-context sequences run into an OOM abort. On the dense decode backend the
budget is inert. Disable the guard with `--kv-cache-budget none`. Memory-
constrained hosts can also lower `--parallel` or cap `--ctx-size` (see the
context-sizing note in [environment-variables.md](environment-variables.md)).

### Seeded sampling does not depend on the batch

A request that sets `seed` and samples with no truncation filter (temperature above 0, no `top_k`, `top_p` at 1, no `min_p`, and none of top-n-sigma, p-less, typical-p, XTC, mirostat, dynamic temperature or adaptive-p) draws its tokens with Gumbel noise keyed by the seed, the token's absolute position (prompt length plus generated index) and the token id (issue #4135, `mlxcel_core::sampling_keyed`). It does not read MLX's process-global key sequence, so with identical logits the same seed gives the same continuation whether the request decodes alone or shares its steps with other rows (seeded or not), whichever prefill chunking ran, through the lookahead pipeline and replayed decode graphs, and whatever draft count a prompt-lookup or DFlash sampled verify round proposed: a proposal is accepted exactly when it equals the keyed draw at its position. The server's default filters count: a request that omits `top_k`, `top_p` or `min_p` gets the server default, which is the model's `generation_config.json` sampler when it has one and otherwise the llama-server defaults (`--top-k 40`, `--top-p 0.95`, `--min-p 0.05`), so a seeded request is in scope only when its effective values are off (set `top_k: 0`, `top_p: 1` and `min_p: 0` in the request, or start the server with those flags). Token bias, the history penalties and a grammar mask still apply, before the draw. The draw is an exact sample of `softmax(logits / T)` and is built from MLX ops (Threefry with one key per row, then the Gumbel-max transform), so it needs no per-backend kernel; its tests have run on CUDA and Metal, and ROCm has not been measured yet. The seeded alone-versus-concurrent check (`seed` fixed, temperature 0.8, `top_k: 0`, `top_p: 1.0`, `min_p: 0`, classic decode, qwen3-4b-4bit) gave identical tokens on Metal (#4168); CUDA and ROCm have not been measured for that check.

The guarantee holds up to logit numerics. Batched logits are not bit-identical to B=1 without batch-invariant kernels (see above), and a token whose top two scores sit within that rounding can still differ. Unseeded requests, and seeded requests with a filter, keep the global key sequence as before, so their output still depends on batch composition. A seeded request restarts that sequence only when it draws from it (#4403), so a greedy or keyed request with a seed leaves the draws of the unseeded requests beside it alone. The exceptions are the DFlash and MTP windows, where a seeded request with a filter does not depend on the other rows. In a window of Muse Glimmer requests with the assistant drafter (#4306) such a request takes the first token it would take alone, then restarts the key sequence from its seed and the token's position before each later draw, so its text depends on neither the other rows nor on which rounds the window drafted, but it is not the text of the same request alone. A window of equal-length prompts (the Qwen 3.5 DFlash path, #4356) draws the first token the same way; its later tokens are the target's argmax, because that drafter does not sample its verify rows, so they do not depend on the seed. A filtered seeded request that runs alone, with a DFlash or DFlash2 drafter that samples its verify rows, takes one draw per token from the key sequence its seed starts, so it repeats, on the server and in `mlxcel generate --draft-model` alike (offline since #4356), and up to logit numerics it prints classic decode's text. MTP speculative decoding (the `*_mtp_target` models) is keyed the same way (#4154): a keyed request draws its first token at the prompt length and every verify position at that position's own key, so given the same logits it emits the tokens plain keyed decode emits, for any draft count and alone or inside a batched MTP window. Before #4154 an MTP verify took the argmax at every position whatever the sampler, so a sampled MTP request followed the argmax after its first token; a keyed request now samples every token, accepts a draft only when it equals the keyed draw, and so accepts fewer drafts than a greedy request. A keyed request also runs no classic-step fallback (#3425) and no tree round (`MLXCEL_MTP_TREE`), because those steps take the argmax. Three limits remain. Keying holds the draw fixed, not the logits: an MTP verify forward scores the whole block in one pass, and its logits need not equal single-token decode's (on gemma-4-12b-it-4bit they differed by up to 0.44 nats at the first verify position, cause not determined), so on a real model a seeded MTP request can diverge from classic decode of the same request, and from its own run next to other requests, wherever that difference changes the keyed draw's winner. An MTP verify applies the token bias but not the history penalties (also at temperature 0), so a keyed request with a repetition, frequency, presence or DRY penalty matches plain decode only at its first token. An unseeded or filtered MTP request still takes the argmax after its first token (unchanged from before #4154). With a seed, a filtered MTP request repeats (#4377): the burst restarts the key sequence from the seed before the first token, on the server and in `mlxcel generate --draft-model`, so given the same logits that token is classic decode's (on Apple GPU generation 15+ the exactness gate can turn `qmv_wide` off for a server with a drafter, whose prefill logits then differ from a drafter-less server's; against `MLXCEL_QMV_WIDE=0` classic decode the first token was equal for 40 of 40 seeds on gemma-4-12b-it-4bit, qwen3.8-27b-4bit and Qwen3.8-Flash-Next, and for 15, 32 and 32 against the default), and in a batched window each such row takes the first token it would take alone. Its later tokens do not depend on the seed. The MTP drafters' own proposals above temperature 0 still read the global key sequence; they decide which drafts are accepted, never which tokens are emitted. Seeded output changed with this: a seed reproduces the same tokens as before only for the filtered configurations.

### One prefill plan, and when a prompt-cache hit reproduces a miss

Since #2170 the CLI generator and the scheduler prefill through one `PrefillPlan` (`mlxcel_core::prefill_plan`): the adopted prompt-cache prefix is skipped, a snapshot family's chat prompt is split once at its history boundary (#1143, the point the prompt cache snapshots; the span before it is cut into unpadded pieces of at most the chunk size, #3045), the rest is cut into chunk pieces, and a piece is tile-padded on M5+ hardware only where the model opts in. The direct engine and an otherwise idle server use 2048. While another sequence is decoding, the server uses 512; an explicit `--prefill-chunk-size` (or `--batch-size` / `LLAMA_ARG_BATCH`) or `MLXCEL_PREFILL_CHUNK` pins both states. The scheduler runs one piece per tick and rebuilds the continuation from the live cursor, so the chunk may change safely when the decode batch empties or becomes active. The Gemma 4 MTP burst remains on the alone value and takes its row-wise prefill ranges from the same plan. The chunk travels as a `PrefillChunk`, the size together with the short-tail merge decision (`PrefillChunk::decide_on`: Metal, the adaptive default, the default size), so the speculative bursts that rebuild the classic partition (Gemma 4, Qwen 3.5 and Qwen4-Exp MTP, DFlash, Raon-1, Inkling 2) merge exactly where classic decode does (#3052).

Two prefills of the same prompt that forward the same pieces from the same KV state are bitwise identical under `MLXCEL_SDPA_DETERMINISTIC=1`. Two that partition the prompt differently are not: the CUDA quantized matmul routes a forward of fewer than 8 rows to the per-row `qmv` kernel and larger ones to the tiled `qmm` kernel, attention over a short query block tiles differently from the full causal pass, and the two reduce in different orders, so KV and logits differ in the last bit and a greedy stream can flip at a near-tie token. The split at the history boundary, `--prefill-chunk-size`, and a prompt-cache hit (which forwards only the suffix after the adopted prefix) are all partitions.

So a prompt-cache hit reproduces the cold (miss) run of the same prompt exactly when its adopted prefix ends on one of the cold plan's split points (`PrefillPlan::reproduces`): the history boundary of a snapshot family, or a chunk edge. That is the plan half of the condition; the other half is that the adopted rows were themselves written by the same pieces, as a boundary snapshot of an earlier turn or a primed prefix forwarded as one piece are. Rows a donor wrote by decode steps, or inside a longer forward, are a different partition even when the adopted length is a split point. A prefill whose chunk changes with scheduler state is likewise a different partition; prefills that run in the same scheduler states keep the existing reproduction invariant. `make engine-parity` measures both shapes on GB10 (2026-10-07, 64 greedy and seeded tokens, the hit primed with the prompt's history prefix):

| model | miss partition | hit partition | miss vs hit |
|---|---|---|---|
| lfm2-350m-8bit (snapshot family) | `prefill[0..48)+prefill[48..51)` | `adopted[0..48)+prefill[48..51)` | identical, both cases |
| qwen3-1.7b-4bit (dense KV) | `prefill[0..52)` | `adopted[0..45)+prefill[45..52)` | greedy diverges at token 0 (4792 vs 785), seeded at token 11 |
| qwen3-1.7b-4bit, `--server-prefill-chunk 45` | `prefill[0..45)+prefill[45..52)` | `adopted[0..45)+prefill[45..52)` | identical, both cases |
| llama-3.2-1b-instruct-4bit (dense KV) | `prefill[0..75)` | `adopted[0..71)+prefill[71..75)` | greedy identical, seeded diverges at token 25 |
| llama-3.2-1b-instruct-4bit, `--server-prefill-chunk 71` | `prefill[0..71)+prefill[71..75)` | `adopted[0..71)+prefill[71..75)` | identical, both cases |

The dense-KV rows diverge because their cold plan has no split point at 45 or 71: the hit's 7-row and 4-row suffix forwards run through `qmv`, the cold run's 52-row and 75-row forwards through `qmm`. Giving every family the history-boundary split would make those two rows identical, but it would cost every cold chat prefill a second forward launch and make the prompt cache change the output of a single-turn request (off vs miss, today identical for dense-KV families), which the Phase 5 `mlxcel run` versus `mlxcel generate` comparison relies on; it was rejected for #2170. The invariant to rely on is therefore: cache off and a cold prefill with the cache on are identical for every family without a history-boundary split, a split-point hit preserves the cold partition only if both the donor's forwards for the reused prefix and the warm request's forwards for the suffix match the cold pieces, and a hit from inside a piece is a partition change of the #203 / #325 / #326 near-tie class, pinned by the `mlxcel_core::prefill_plan` tests and `scheduler_prompt_cache_plan_tests::cache_hit_reproduces_miss_exactly_from_a_plan_split_point` (the divergence of an inside-a-piece hit is measured in the table above, not asserted numerically by a test).

Gemma 4's default FP16 paged sliding cache shows the same partition effect (#3862). On GB10, a raw 93-token prompt extended an 84-token donor prompt; the warm request adopted 64 tokens (two 32-token blocks, below the model's 1,024-token sliding window). With `mlx-community/gemma-4-12b-it-4bit`, temperature 0 and the default chunk, the one-piece cold prefill chose ` anything` (logprob −1.0) while the warm suffix forward chose ` "` (−1.0); the gap between those candidates moved by 1.125 nats. With `--prefill-chunk-size 64` on both donor and beneficiary, the cold plan was `prefill[0..64)+prefill[64..93)` and the hit was `adopted[0..64)+prefill[64..93)`. Both chose ` anything` (−1.125), and the tokens and top-two logprobs matched at all 16 generated positions. Both results held with and without the Gemma 4 12B assistant drafter.

The same partition rule decides whether a cold server request matches `mlxcel generate` on a snapshot family (Qwen 3.5, `qwen4_exp`, `qwen4_moe`, and the SSM hybrids). Default FP16 Gemma 4 instead records the history boundary as an anchor for its paged sliding cache: it does not split the prefill there, and `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT` has no effect on that path. Gemma 4 uses snapshots when paged sliding is disabled or a non-shared attention layer uses a quantized cache. `mlxcel generate -p` has a single prompt and no history boundary, so it prefills a short prompt as one forward. The batch scheduler renders the chat twice, finds the boundary, and prefills the history segment and the generation-prompt suffix as two forwards, so the two greedy streams can part at the first near-tie token even though neither is wrong. #2920 measured it on M3 Ultra with `MLXCEL_QMV_WIDE=0` and the 70-token "why the sky is blue" chat prompt (256 tokens, temperature 0) on `Qwen3.8-Flash-Next-4bit-mtp`:

| server run | prefill partition | vs `mlxcel generate` |
|---|---|---|
| defaults (`--parallel 1` gives the same) | `prefill[0..65)+prefill[65..70)` | diverges at completion token 98: " when" (-0.875) over " as" (-1.0), where the one-forward prefill ties them at -0.875 |
| `--no-cache-prompt --prefill-chunk-size 65` | `prefill[0..65)+prefill[65..70)` | byte-identical to the defaults run, so the split alone is the cause |
| `--no-cache-prompt` | `prefill[0..70)` | byte-identical |
| `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1` | `prefill[0..70)` | byte-identical, prompt cache still on |
| `--no-batch` | `prefill[0..70)` | byte-identical |

`MLXCEL_PREFILL_CHUNK=65 mlxcel generate` takes the server's partition and produces the server's answer. On `Qwen3.8-Flash-Next-OptiQ-2bit` the defaults run diverges at answer character 205 with the same boundary (65), and `--no-cache-prompt` matches. A speculative server (`--model-draft`) matched `mlxcel generate` in that run because its prefill logged no boundary split. To compare the server with `mlxcel generate` byte for byte on a snapshot family, set `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1`, which keeps the prompt cache but gives up the multi-turn hit the boundary snapshot buys, or compare against `MLXCEL_PREFILL_CHUNK=<boundary> mlxcel generate`.

`qwen4_moe` (Qwen4-35B-A3B, on the `qwen4_exp` implementation) is in the same class. #3794 measured it on M1 Ultra with the 41-token chat prompt "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring." (256 tokens, temperature 0, reasoning and content compared together). The server splits it as `prefill[0..37)+prefill[37..41)`. On `Qwen/Qwen4-35B-A3B-FP8` the defaults run leaves `mlxcel generate` at completion token 93: the split prefill picks " starts" (-0.540) over " is" (-0.910), where the one-forward prefill nearly ties them (" is" -0.7039, " starts" -0.7073). On `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` it leaves at completion token 200: " ``" (-0.75) over " n" (-1.125) split, " n" (-0.625) over " ``" (-1.125) in one forward. On both checkpoints `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1` makes the server byte-identical to `mlxcel generate`, and `MLXCEL_PREFILL_CHUNK=37 mlxcel generate` reproduces the defaults server byte for byte. A shorter prompt that the server does not split ("Write a Python function that checks whether a number is prime.", 34 tokens) matches with default flags.

A chained multi-turn hit is the common case where the plan half of that condition fails. Turn N adopts the history-boundary snapshot of turn N-1, whose rows were written by every earlier turn's pieces (split at each earlier boundary), while a cold run of turn N splits only at its own root and boundary. #2974 measured how far that moves `qwen4_exp` (M3 Ultra, `Qwen3.8-Flash-Next-OptiQ-2bit`, a 19,984-token agent prompt, first completion token):

| prefill of the same prompt | first token (runner-up) |
|---|---|
| cold, split at the history boundary (19,979); the same with the root (4,744) also on | `The` -0.125 (`Not` -2.25) |
| cold, `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1`, chunk 2048, 4096 or one piece | `The` -0.25 (`Not` -1.875), identical across the three |
| cold, `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1`, chunk 512 | `Not` -0.625 (`The` -1.0) |
| chained hit adopting the previous turn's boundary at 17,120 | `The` -0.5 (`Not` -1.625) |

The model's logits are bfloat16, whose spacing at this magnitude is 0.125, so every difference in the table is one to three units in the last place. They come from the partition alone, with no snapshot involved (the chunk 512 row flips the first token), and they move a greedy stream as soon as two candidates are within a few units. `qwen4_exp_snapshot_tests::a_chained_restore_matches_a_cold_run_of_the_same_partition` pins the other half: a restore, a further prefill, a second snapshot and a second restore reproduce a cold run that forwards the same pieces bit for bit, so the chain loses no state. Making chained hits match a cold run exactly would need every turn to adopt and split only on a fixed grid (the periodic checkpoints at a small interval, with the history-boundary snapshot no longer adopted), which re-prefills up to one interval per turn; it is not done.

#3930 measured the same effect on a sliding-window family and separated it from the cache-off comparison. GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` (bf16), `MLXCEL_SDPA_DETERMINISTIC=1`, temperature 0, 64 completion tokens, three chat turns of 2,720, 2,785 and 2,829 tokens with fixed assistant history, the `prefill piece` debug lines of `planned_prefill` read for every request. A `--no-cache-prompt` server has no history-boundary split on any turn (`prefill[0..2048)+prefill[2048..2720)` for turn 1, against the cache-enabled `prefill[0..2048)+prefill[2048..2717)+prefill[2717..2720)`), so it is a different partition from a cache-enabled server on every turn, not only on hits; in this run it already left the cached server on turn 1. The comparison the plan guarantee covers is the chained hit against a cold request on a cache-enabled server:

| turn 2 run | prefill partition | vs cold turn 2, same chunk |
|---|---|---|
| cold, default chunk | `prefill[0..2048)+prefill[2048..2782)+prefill[2782..2785)` | (reference) |
| chained, default chunk | `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`, the donor wrote `[0..2048)+[2048..2717)` | parts at completion token 11: ` would` (-0.75) over ` listed` (-0.875) chained, ` listed` (-0.625) over ` would` (-0.875) cold |
| repeat on the cold server, adopting its own boundary (2,782) | `adopted[0..2782)+prefill[2782..2785)` | identical tokens and top-two logprobs at all 64 positions |
| chained, `--prefill-chunk-size 2717` on donor and beneficiary | `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`, the donor wrote `[0..2717)` | identical tokens and top-two logprobs at all 64 positions against the cold run at chunk 2717 (`prefill[0..2717)+prefill[2717..2782)+prefill[2782..2785)`) |

Turn 1's boundary (2,717) is not a split point of turn 2's cold plan at the default chunk, so the chained hit forwards pieces the cold run never ran, and the flip lands on a one-unit near-tie. Pinning the chunk to the boundary puts it on the cold grid and restores bit identity, and a repeated `--no-cache-prompt` request is identical to itself, so the runs are deterministic and the difference comes from the partition alone. `scheduler_chained_turn_partition_tests` pins both shapes on the tiny fixture. A chained chat turn therefore matches its cold run only by coincidence of partition; this is the accepted difference described above, not a restore defect.

A completion snapshot used to break that guarantee outright (#3040). It was taken at the end of generation, keyed by `prompt + reply`, and its reply rows were written by single-token decode steps, which is a partition no cold prefill uses. With `--live-replies` (the model's own replies fed back) every unedited turn adopted the previous turn's completion snapshot, and 13 of 16 `--verify` requests on `Qwen3.8-Flash-Next-OptiQ-2bit` differed from their cold runs. `qwen4_exp_decode_tail_tests::a_decode_written_tail_differs_from_a_prefill_of_the_same_tokens` pins the cause on the tiny fixture: decode-written state matches neither a prefill split at the prompt boundary nor a one-piece prefill (a rounding-sized gap, the same class as the partition effect above), while restoring the prompt-boundary state and prefilling the reply is bit-identical to the cold split. Keying the snapshot by the prompt alone was not enough: it still lost 13 of 16, because the rows between the history boundary and the prompt end are the generation prompt, forwarded as a piece of about five rows that runs the small-row kernels, and the next turn's cold run forwards those tokens inside its history segment. So a chat turn with a history boundary now stores no completion snapshot, and the next turn resumes from the boundary and prefills the generation prompt, the reply and its new text. A request without a boundary (a raw completion, or `MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1`) stores its completion snapshot at the prompt end when the prefill finishes, after the first token is emitted. The speculative bursts do not finish their prefill through the classic path; a burst chat turn with a history boundary stores no end-of-generation snapshot either (#3934), on every burst arm and whether or not the burst captured the boundary, and a raw-completion burst stores its end-of-generation snapshot keyed by the prompt and the reply rows its state holds, except the B=1 and legacy MTP bursts of a capture family, which store the prompt end as classic serving does (#4228, #4337, below). Before #3934 a burst chat turn stored that end-of-generation snapshot too, and a next turn whose render extended `prompt + reply` adopted it over the boundary (the #3934 reproduction on the tiny Mellum fixture: 23 cached tokens of decode-written rows against the 10-token boundary, logprobs 1 to 2 ULP off a cold run from the first row). `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1` restores the previous behavior for both.

"The next turn resumes from the boundary" holds when no next-turn warm-up (#1144) ran in between. After a chat turn's reply, the route queues the next turn's history (the conversation re-rendered with the reply and no generation prompt, `submit_next_turn_warmup` in `routes/chat.rs`). When the scheduler is idle, `run_next_prompt_cache_warmup` restores the longest stored snapshot of that history, which is the turn's boundary, prefills the rest in one piece, and stores the result as a `Boundary` entry; the next turn then resumes from that entry. Measured live on Qwen 3.5 with debug logs: the warm-up restored the 35-token boundary, prefilled 104 tokens and stored a 139-token entry (`MLXCEL_DISABLE_CACHE_WARMUP=1` leaves only the 35-token one). The warm-up entry is prefill-written, so it does not reintroduce the decode-written rows above, but its partition is `prefill[0..boundary) + prefill[boundary..history)` with the second piece in one forward, not the split a cold run of the next turn makes, so it is the same partition question #3930 asks about classic turn 2 (see the #3930 paragraph above). The chat route skips the warm-up for a request that parses tool calls, and `scripts/bench_prompt_cache_replay.py` sends a tool list by default, so the replay table below ran without the warm-up (read from the script and the route at that commit, not re-measured); `--no-tools` lets it run. Measured with `--no-tools --live-replies --verify --turn-gap 3` on GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` with `--model-draft` pointing at itself, `MLXCEL_ENABLE_MTP_B1=1`, `MLXCEL_SDPA_DETERMINISTIC=1` and thinking off: with the warm-up, 16 warm-ups ran, every unedited turn adopted the warm-up entry (the previous boundary plus 40 tokens), and 14 of 16 requests matched their cold runs; with `MLXCEL_DISABLE_CACHE_WARMUP=1` every unedited turn adopted the previous boundary and 15 of 16 matched. A second chat's turn 2 differs from its cold run in both arms. Its turn 3 differs only with the warm-up, where it adopted the warm-up entry at 7,054 tokens (the warm-up restored the 7,014-token boundary and prefilled 40 tokens) and the other arm adopted that boundary; both are chained hits off the cold run's grid and neither holds decode-written rows (no run stored a `Completion` entry), which is consistent with the partition effect above but was not attributed further.

A speculative (`--model-draft`) chat turn whose B=1 MTP burst runs on Mellum, Nemotron-H (text or Nano Omni) or Qwen 3.5 stores the history-boundary snapshot classic serving stores (#3922), on the tick-cooperative slice and, since #4337, on the legacy run-to-completion burst (`MLXCEL_MTP_TICK_SLICE=0`). Both build the capture only for a pairing the MTP exactness gate (`mtp_capable_target`) admits at a block width of at least 2: a declined pairing, such as Qwen 3.5 off Metal, serves every request classically, and a capture built for it would copy the prompt prefix on every request and be dropped unfilled. The burst runs its prefill inside the drafter target, over the sequence state borrowed from the pool for the whole first slice, so the scheduler hands the target a capture for the history boundary before it borrows the pool: the target copies the state right after the prefill piece that ends at the boundary, and the scheduler stores the copy through the classic insert path, keyed by the history tokens, before the first slice can finish. The next chat turn resumes from it as it does after classic decode. The capture only reads the state, but it needs a piece that ends at the boundary. Mellum (like Gemma 4) already split its burst prefill at the classic plan's snapshot boundaries. Nemotron-H prefilled in chunk pieces only and Qwen 3.5 in one forward, so a chat prompt's burst prefill on those two also splits since #3922 at the system-prompt root, the history boundary and the periodic checkpoints, the boundaries the classic plan splits at. That moves their burst partition onto the classic one. Since #4377 Qwen 3.5 also cuts a segment longer than the prefill chunk into chunk pieces, as the classic plan does, for chat turns and raw completions alike. Measured on GB10 with `MLXCEL_SDPA_DETERMINISTIC=1`, `Mellum2.1-12B-A2.5B-Thinking-MTP` with `--model-draft` pointing at itself and `MLXCEL_ENABLE_MTP_B1=1`, a three-turn chat with a 2,354-token first turn (past the 1,024-token window): turns 2 and 3 cached 2,351 and 2,365 tokens (0 and 0 before), and every turn's reply was byte-identical to a classic server's (#1201). The Qwen4-35B-A3B B=1 DFlash burst off Metal (#4421) runs over the sequence's scheduler-owned layer state and takes the same capture, so it stores the boundary snapshot and resumes and drafts from an adopted prefix. The other speculative paths capture no boundary: the B>1 batched burst, every other DFlash burst (Qwen4 on Metal included) and the other drafter targets. A chat turn with a boundary on a snapshot family stores no end-of-generation snapshot on any of them (#3934), so on those paths the next chat turn resumes only from a boundary snapshot an earlier request stored (a regenerated turn, or a turn first served classically), or prefills cold. Before #3934 they stored the end-of-generation snapshot, and a state whose layers can be cut back restored it truncated to the shared prefix (the same Mellum setup reused 156 and 170 tokens of a 156-token chat before #3922, rows that included decode-written state); that reuse is gone, the same trade #3040 made for classic serving. The B>1 batched burst stores nothing for a raw completion either: neither its MTP nor its DFlash arm is handed the rows' pool state (the adapters build their own caches from the prompts), so a row's pool entry reads offset 0 and the donation is declined as `state_offset_mismatch` (read from the code, not measured). When the thinking budget or a `reasoning_end` request replaces a token of a B=1 MTP burst (#4453), the burst goes on from the token the model produced, so from there on its state does not hold the tokens it returned. A snapshot family then stores no end-of-generation entry, and what its prefill stored stays. Detached KV (Gemma 4 with FP16 caches) is stored under the tokens before the replaced one, so the next turn still resumes from the prompt. A raw `/v1/completions` chain on an MTP target that takes the capture stores its prompt end instead of an end-of-generation entry (next paragraph). The server logs a chat turn that captured no boundary once per process at INFO (`a speculative (--model-draft) chat turn stores no history-boundary snapshot, and no end-of-generation entry either`); a burst that stored its boundary snapshot does not log it, and neither does a turn whose adopted prompt-cache prefix already covers its boundary, such as one that resumed from the #1144 warm-up entry (#4401).

Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4_exp`, #4228) and, since #4337, Mellum, Nemotron-H and Qwen 3.5 use the same capture for the prompt end, on the B=1 slice and on the legacy burst: a request without a history boundary (a first chat turn, a raw completion) stores the state at the prompt end, as `insert_prompt_end_snapshot` does on a classic finish (#3040), and its finish stores no end-of-generation entry. Without this, a two-turn `qwen4_exp` chat on GB10 differed from a classic server on turn 2. The classic turn 1 stored its 34-token prompt end, and the #1144 warm-up restored it and prefilled the 51-token reply delta to the 85-token history of turn 2. The MTP turn 1 stored an 80-token end-of-generation entry written by verify and rollback, the warm-up restored that and prefilled only 5 tokens, and turn 2 adopted the same 85 tokens with different state. A raw completion chain therefore resumes from the previous prompt end and prefills the reply again, as on a classic server. The Qwen4-35B-A3B DFlash burst off Metal (#4421) takes the prompt-end capture too: it prefills the sequence's own pool state. Every other B=1 DFlash burst takes no prompt-end capture, and its finish stores no end-of-generation entry either (#4401). Its prefill does not run through an MTP target adapter: `run_dflash_on_target` prefills and verifies over caches it builds for the burst (`make_dflash_caches_for`, armed for the multi-row verify by `enable_speculative_buffers`), not over the sequence's pool state, and runs the prefill through the target's `prefill_burst` before the round loop starts, with no `PrefillCaptureSink` to hand the state to. So the scheduler builds no `BurstPrefillCapture` for those DFlash bursts (`legacy_burst_takes_prefill_capture` answers false for them, and the tick slice serves MTP only), and at the finish the sequence's pool entry still reads offset 0, so the donation is declined as `state_offset_mismatch`, as on the B>1 batched burst (the B=1 Muse Glimmer case of `a_glimmer_request_cancelled_during_its_prefill_leaves_nothing_behind` asserts it). A request without a boundary therefore leaves nothing in the store where classic serving leaves its prompt end, and `run_dflash_burst` declines an adopted prefix to classic decode for them in any case (`dflash_adopted_prefix_reusable`). Storing the prompt end there needs a sink threaded through `run_dflash_on_target` and every DFlash target's `prefill_burst`, and a copy of each target's own cache type (`Qwen3NextCache`, `MuseCache`, `Lfm2LayerCache` and the rest) into the snapshot layout classic serving restores, which no DFlash target provides yet (read from the code, not measured on a server). Measured on GB10 with `MLXCEL_ENABLE_MTP_B1=1`, no `--ctx-size` and a 3 s pause between turns, a three-turn chat matched a classic server's replies on every turn, on the tick slice and on the legacy burst, for `Mellum2.1-12B-A2.5B-Thinking-MTP` (cached 0, 92 and 147 tokens) and `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` with thinking off (0, 101 and 177), and turn 1 stored the prompt-end entry classic stores (33 and 36 tokens). Mellum with thinking off differed on turn 3 in default mode with the same cached tokens on both servers, and matched with `MLXCEL_SDPA_DETERMINISTIC=1`. Qwen 3.5 MTP declines on CUDA, so `qwen3.8-27b-4bit` ran classic on both servers there.

| Live-replies replay, `--verify` (M3 Ultra, `--turn-tokens 3072 --edit-turn 9 --edit-target 8`, `MLXCEL_PROMPT_CACHE_SYSTEM_ROOT=1`) | match cold | unedited-turn TTFT | TTFT total |
|---|---|---|---|
| `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1` (end-of-generation snapshot) | 3 of 16 | 2.62 to 3.08 s | 70.00 s |
| completion snapshot at the prompt end (intermediate, not shipped) | 3 of 16 | 2.67 to 3.12 s | 70.61 s |
| default: resume from the history boundary | 16 of 16 | 2.62 to 3.13 s | 70.54 s |

Resuming from the boundary re-prefills 33 to 36 more tokens per turn, which costs 0.022 to 0.098 s (mean 0.054 s, about 2%) on the twelve unedited turns that adopt a previous turn; raw rows in [the #3040 replay](benchmark_results/qwen4-exp-completion-snapshot-replay-m3ultra-2026-11-14.md).


Batch shape is a second source of the same near-tie class, independent of the partition and of the prompt cache (#3907). In the measurement below, a decode step over two rows produced logits that differ in the last bit from the same request decoded alone, with or without the prompt cache; the kernel-level cause was not attributed. It does not reach a history-boundary snapshot: that snapshot is taken right after a single-row prefill piece, and Qwen 3.5 and the other families whose `supports_padded_prefill()` is false never pad a prompt of a different length into another row's prefill (an equal-length cohort that shares a padded batched prefill takes no boundary snapshot at all). A boundary snapshot captured while other rows are in the batch therefore holds exactly the state a solo request stores, and a later request that restores it decodes like a solo cold run. Snapshots whose rows were written by decode steps (a raw-completion burst's end-of-generation snapshot, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`) can carry the batch-shape difference and were not measured here. GB10, `SenseNova-Loop-9B` bf16, `MLXCEL_SDPA_DETERMINISTIC=1`, temperature 0, thinking off, a 20-token and a 42-token chat prompt with 96 completion tokens each, sent concurrently and then sequentially (the 42-token prompt's boundary is 35; in the concurrent run its snapshot was taken before the two rows' first shared decode step):

| 42-token request, compared over 96 positions | first logprob difference | first token difference |
|---|---|---|
| solo cold run, three server processes | none | none |
| solo cold run vs. a restore of its own boundary snapshot | none | none |
| solo cold run vs. the sequential rerun that restored the snapshot captured during the concurrent run | none | none |
| solo cold run vs. the concurrent run (decoded at B=2) | position 8 (` invent` -0.375 vs. -0.5) | position 31: alone, ` labor` and ` expensive` tie at -1.0; at B=2 ` expensive` leads (-0.875) |
| `--no-prompt-cache`, concurrent vs. sequential | position 8 | none |

A hash of each of the 126 tensors in the stored 35-token snapshot, taken by a temporary debug build, was identical between the solo capture and the capture from the concurrent run. The 20-token request, which is below the 32-token snapshot minimum, also differs between its concurrent and sequential runs from position 12 on, with and without the prompt cache. The concurrent run's output reproduced across two server processes. So the concurrent output is the one that moves, and the first report of #3907, which compared the restored rerun against the concurrent run, read that B=2 decode difference as a bad restore. `scheduler_concurrent_capture_tests` pins the contract on the two-layer Qwen 3.5 fixture: a boundary snapshot captured while another row is mid-decode is tensor-equal to a solo capture, and restoring it reproduces a cold solo run's tokens and logprobs bit for bit. Making a batched decode match B=1 bit for bit would need batch-invariant kernels; it is not done.

Known limitations of the plan, recorded for the epic's end-of-run measurement:

- PR #2226 measured the tradeoff that the adaptive default resolves: with four Llama-3.2-1B 4-bit streams decoding and an 8192-token request admitted, 2048 produced 127.9–128.9 ms stream ITL p95 during admission and 1903–2060 ms admitted-request TTFT; 512 produced 55.8–56.4 ms ITL p95 and 3768–4067 ms TTFT (three rounds). The scheduler therefore uses 512 only while `active_batch` is non-empty and returns to 2048 when the decode streams finish (#2228).

The shipped policy passed its fresh-release GB10 acceptance run: three
quiet-host admission rounds measured 54.1, 54.8, and 55.2 ms live-stream ITL
p95, below the 62.0 ms limit. Five-round idle-server TTFT comparisons placed
the policy median inside the explicit-2048 null range on both Qwen3-1.7B and
Llama-3.2-1B. See the
[raw results and protocol](benchmark_results/versions/v0.8.0.md#adaptive-prefill-chunk-gb10-2026-10-11).

### When a long prompt answers differently next to other requests

At temperature 0 a prompt of more than about 768 tokens can produce one text when it is sent alone and another when it is sent while other requests decode. With the default chunk sizes the two runs cut the prompt differently (pieces of 2048 alone, 512 next to a decoding row), and a different cut is a different partition in the sense of the section above. The result is repeatable, not a race: the same requests differ at the same character on every run.

#4407 measured it on an M3 Ultra with `--parallel 4 --no-kv-unified -c 140000 --no-cache-prompt`, temperature 0 and 160 new tokens. Twelve chat prompts of 1,095 to 8,777 tokens (the count depends on the tokenizer) were sent in three groups of four, once with each group concurrent and once one at a time. The table counts the requests whose concurrent text equals their own one-at-a-time text at the same setting:

| model and decode path | default chunks | `--prefill-chunk-size 2048` | `--prefill-chunk-size 512` |
|---|---|---|---|
| `muse-glimmer-30b-4bit`, per-row decode, `MLXCEL_GLIMMER_ROW_INVARIANT=always` | 4 of 12 | 12 of 12 | 12 of 12 |
| the same, variable unset | 3 of 12 | 12 of 12 | not run |
| `LFM3-1.7B-MLX-8bit`, per-row decode | 5 of 12 | 12 of 12 | 12 of 12 |
| `gemma-4-12b-it-4bit`, native batched decode | 1 of 12 | 2 of 12 | 7 of 12 |

On Muse Glimmer the three requests that the server cut the same way in both runs had identical top-five logprobs at all 160 positions, so neither the decode steps nor state shared between requests contributes. `--max-batch-prefill 1` changes nothing for these prompts (4 of 12, the same characters): the logs of these runs show each request prefilled on its own, so a padded batched prefill was not tested.

The first operation that differs is the quantized `k_proj` product of layer 0 (then `v_proj`); its input and the layer's Q are bit-identical. For a narrow output MLX's Metal `qmm_splitk` splits the inner dimension into about `512 / (row tiles * column tiles)` parts and adds the partial sums, so the number of parts, and with it the rounding order, follows the number of rows in the piece: four parts for a 512-row piece of Glimmer's 256-wide K and V, one part from 1,025 rows up. In a 3,054-token prompt this changed 0.01% of the elements of layer 0's K, compared after the head norm (relative difference 3e-5). The difference grows through the 52 layers, and where the text parts the logprobs of the two candidates have moved by at most 0.25, a few bfloat16 steps:

| Glimmer request | gap between the two chosen tokens, alone | shift of that gap between the two cuts |
|---|---|---|
| 2,739, 3,278, 5,981 and 8,064 tokens | 0 (tie) | 0.125 |
| 2,679 tokens | 0 (tie) | 0.25 |
| 3,612 tokens | 0.0625 | 0.125 |
| 3,054 tokens | 0.125 | 0.125 |
| 3,695 tokens | 0.125 | 0.25 |

The two chosen tokens are the top two, except in the 3,054-token request, where the top two tie when it runs alone and the concurrent run takes the third token, 0.125 below them. In every case the gap is no larger than the shift, so these are rounding flips at near-ties and neither text is the wrong one. A teacher-forced trace of the 3,054-token request over 150 positions (`examples/logit_trace`, one piece against 512-token pieces) disagrees at 3 positions, all with a gap of at most 0.125, and at none of the 101 positions with a gap of 2 or more.

To make concurrent and one-at-a-time text agree on a model that reports `decode path: per-row fallback` at startup, fix every input to the cut:

- Set `--prefill-chunk-size` to one value. 2048 and 512 were measured, on Metal only. Do not use `0` for this: it turns chunking off, so a long prompt runs as one forward whose memory grows with its length and which holds every decoding stream until it ends.
- Add `--no-cache-prompt`, or send `cache_prompt: false` with the request, since a prompt-cache hit is another cut.
- Add `--max-batch-prefill 1`. When two or more prompts wait together and the first is at most half the `--max-batch-prefill-tokens` budget (2,048 tokens by default, 8,192 on models that raise the cap to 16384), they share one padded forward or each run as one forward, whatever the chunk size. With twelve LFM3 prompts of 1,113 to 2,097 tokens at `--prefill-chunk-size 512`, 9 of 12 concurrent texts matched without this flag and 12 of 12 with it: the three that differed had been prefilled whole while they waited together.
- Leave `--max-num-batched-tokens` unset, since a token budget sizes the pieces by load.

These settings make concurrent and one-at-a-time runs agree with each other; the text can still differ from what the default setting answers. They also cost latency. The adaptive default exists because no single size is best, as PR #2226 (above) measured with four Llama-3.2-1B streams on GB10 and an 8,192-token prompt admitted next to them. Fixed at 2048, the streams' ITL p95 during the admission was about 128 ms instead of 56 ms at 512, while the admitted prompt's time to first token was 1.9 to 2.1 s instead of 3.8 to 4.1 s. Fixed at 512, a prompt admitted next to decoding streams is cut almost as it is by default (the default runs a remainder of up to 768 tokens as one piece), and a prompt sent to an idle server pays: at 8,192 tokens its time to first token was 15% (Llama-3.2-1B) and 23% (Qwen3-1.7B) higher on GB10 ([ADR 0007](adr/0007-unified-batch-native-engine.md)). Without the prompt cache every chat turn prefills its whole prompt, and with `--max-batch-prefill 1` waiting short prompts prefill one after another.

Those ITL figures come from a 1B model, and the pause grows with the model, because no stream gets a token while a piece runs. In the #4407 runs one piece took this long next to decoding rows (median, server log):

| model | 2048 tokens | 512 tokens |
|---|---|---|
| `muse-glimmer-30b-4bit` | 4.6 s | 1.2 s |
| `gemma-4-12b-it-4bit` | 2.2 s | 0.57 s |
| `LFM3-1.7B-MLX-8bit` | 0.28 s | 0.08 s |

One client's long prompt pauses every other client's stream this way, once per piece. On a server with several users, 512 keeps the pauses as short as the default does.

On a model that reports `decode path: native batched forward` a fixed chunk is not enough. On Gemma 4 12B with the chunk fixed at 2048 the top-five logprobs of the first token, which the prefill produces, were identical for all twelve requests, and the logprobs first differed at the second token for nine of them and later for the other three. That is the batch-shape effect of #3907 (above), and the text parted at gaps of at most 0.125 that moved by 0.125 or 0.25. There only a server that runs one sequence at a time keeps other requests out of the answer: `--parallel 1 --max-batch-prefill 1 --no-cache-prompt` (read from the scheduler, not measured). Such a server suits one user or a test: every other request waits until the running one finishes, however long its answer is, and requests beyond `--max-queue-depth` are refused. With four clients, [the M1 Ultra measurement above](#serving-throughput-defaults) (Llama 3.1 8B) had a mean time to first token of 3,257 ms at `--parallel 1` against 189 ms batched.

### Decode headroom under a tight budget (`--kv-admission-watermark`)

When the budget is small relative to the concurrent work, admitting a request
into exactly the free blocks leaves the running rows nowhere to grow. The next
decode ticks then preempt the least-progressed row, which re-prefills from
scratch when it is admitted again. `--kv-admission-watermark F` keeps the
fraction `F` of the block budget free at admission: a request is admitted only
when the free blocks minus `F * budget` cover it. To make that room it evicts
cold prompt-cache prefixes and, for a higher-priority request, preempts
strictly lower-priority rows (as admission already does for the request
itself) before it waits. The watermark applies
only while a decode batch is live, so a request that fits the budget is never
refused; it waits for running rows to finish instead. `0` disables it, and it
is inert without a block budget.

The default, 0.01, is the smallest value on the measured grid that lowered
preemptions without losing a turn. On GB10 with meta-llama-3.1-8b-instruct-4bit,
`--kv-cache-budget 600000000` (4444 blocks), `--max-batch-size 4`, and three
concurrent 3-turn conversations of 600-token generations, each value run twice
with identical results:

| Watermark | Preemptions | Decode reclaim passes | Turns completed | Wall time |
|-----------|-------------|-----------------------|-----------------|-----------|
| 0 | 10 | 43 | 9 / 9 | 103-104 s |
| 0.01 | 6 | 6 | 9 / 9 | 90-91 s |
| 0.02 | 6 | 6 | 9 / 9 | 89-90 s |
| 0.05 | 5 | 5 | 9 / 9 | 89-90 s |
| 0.10 | 1 | 2 | 9 / 9 | 86 s (one run) |
| 0.15 | 1 | 3 | 9 / 9 | 88 s (one run) |

Raise it when a tight budget preempts often and the extra queueing latency
for new requests is acceptable.

Two more rules keep the budget accounting honest (issue #2088). A request
that adopted a cached prefix is charged only for the blocks its suffix will
mint, since the adopted blocks are already in use. When a running row needs a
block and none is free, the reclaim order is: evict a cold prompt-cache
prefix, then drop a queued request's adopted prefix (it re-prefills cold when
admitted), then preempt a running row.

### How a chunked prefill shares ticks with decode (`--prefill-grant-interval`)

The flag table above says `--prefill-chunk-size` "bounds prefill's effect on
decode latency". That is true, and it is worth stating what the tick policy
actually does, because the shape is not what a chunk size usually implies.

A prompt longer than `--prefill-chunk-size` is admitted, runs chunk 0, and is
then parked. From that point the tick policy resolves in favour of decode for as
long as any sequence is active. Before issue #1011 it resolved that way
*forever*: the policy is a pure function of scheduler state, and running a decode
changes none of the state it reads, so the parked prompt made no progress at all
until the last decoding sequence finished. Measured on an M1 Ultra, the prefill
held at chunk 1 of 19 for 20 s while decode advanced 162 to 344 steps. With
requests arriving continuously that wait has no ceiling, so neither does the
admitted request's time to first token.

`--prefill-grant-interval N` (default 16) bounds it. After `N` consecutive
decode ticks the next tick is GRANTED to the parked prefill, which runs one
chunk and resets the count. So:

- **The bound.** The parked prompt advances at least one chunk per `N + 1`
  ticks, so a `C`-chunk prompt reaches its first token within `C * (N + 1)`
  ticks of admission, however long the batch keeps decoding.
- **The price.** Over one grant cycle the decoding streams get `N` tokens per
  `N * D + P` of wall clock, for a decode step `D` and a chunk forward `P`, so
  their mean inter-token latency during the admission window is `D + P / N`.
  Their p95 is a different shape: one gap in `N + 1` carries the chunk, so the
  chunk shows up in p95 whenever `N < 19` and hides above p95 otherwise. The
  hiccup is the same size either way; only its frequency changes, so tuning `N`
  to keep a percentile clean is not the same as making the streams faster.

`N` is therefore the TTFT-versus-ITL dial, on the same frontier
`--prefill-chunk-size` moves from the other direction: a smaller chunk makes
each hiccup smaller, a smaller interval makes them more frequent and the
admitted request faster. `--prefill-grant-interval 0` disables the grant and
restores the pre-#1011 arbitration, unbounded wait included. Measured frontier:
[`docs/benchmark_results/versions/v0.5.0.md#prefill-fairness-m1ultra-2026-08-03`](benchmark_results/versions/v0.5.0.md#prefill-fairness-m1ultra-2026-08-03).

Two further things worth knowing when reading latency numbers:

- With the batch already at `--parallel`, a queued request is not admitted at
  all, so it contributes no prefill and none of the above arises. The scenario
  "a long prompt prefills while others decode" needs `--parallel` strictly above
  the number of active streams.
- At most one chunked prefill is ever parked. The scheduler holds it in a single
  slot and the chunked branch short-circuits above the admission branch, so
  while one prompt is parked no further request is admitted whatever the batch's
  occupancy. Shortening the parked prompt's stay therefore also shortens the
  head-of-line wait of everything queued behind it.

Issue #908 analysed the same branch and decided against fixing it with a fused
ragged forward; see
[ADR 0005](adr/0005-mixed-prefill-decode-step-execution.md). The experimental
`MLXCEL_MIXED_STEP=1` remains as the extreme end of the frontier: every tick
advances both workloads, which minimizes the parked prompt's TTFT and maximizes
what the decoding streams pay. It is a measurement instrument, not a supported
operator knob. `scripts/bench_mixed_step_admission.py` drives the scenario and
attributes each run through `mlxcel_batch_mixed_steps_total` (the #908
prototype) and `mlxcel_batch_prefill_grants_total` (the #1011 grant);
`scripts/bench/starvation_probe.sh` samples the same counters over time.

### A per-step token budget (`--max-num-batched-tokens`)

`--max-num-batched-tokens N` (env `MLXCEL_MAX_NUM_BATCHED_TOKENS`, issue #3670, [ADR 0014](adr/0014-token-budget-scheduling.md)) replaces the alternation above with a step planned against a token budget, the way vLLM and SGLang schedule:

- Every decoding row is scheduled each step and costs one token. Decode never waits for a prefill to finish across ticks.
- The remaining `N - decoding rows` tokens go first to the parked chunked prefill, then to queued prompts in arrival order (priority lane first), each taking `min(remaining prompt, remaining budget, --prefill-chunk-size)` tokens, for at most `--max-batch-prefill` prompts per step and while a batch slot is free. A prompt that does not fit the remaining budget but fits a step of its own waits for the next step instead of being split. A queued prompt is admitted in the same tick even while another prompt is parked, which the alternation never allows.
- The first prompt the step cannot finish ends the plan, so at most one prompt is mid-prefill at a time and arrival order holds. A prompt longer than `N` is chunked over several steps; a prompt that cannot be split (pre-merged VLM embeddings) runs whole when it fits, or as the first prefill of a step.
- Only the uncached suffix of a prompt-cache hit counts against the budget. Image and audio placeholder tokens count like text.
- With `N` at or below the number of decoding rows a step is decode only (startup logs that the budget is below `--parallel`).

Within a step the decode forward runs first (the replayed decode graph on CUDA where it applies), then the prefill pieces back to back; two or more prompts finished whole in one step share one batched prefill forward. The forwards are not fused into one ragged forward: ADR 0014 records the B200 measurement that would decide that. `--prefill-grant-interval` is ignored while a budget is set (startup warns when both are given). The budget does not apply, with a startup warning, at `--parallel 1` or `--no-cont-batching`, with speculative decoding configured, or under the request-memory admission policy.

`N` bounds the tokens a step plans, not every token a step forwards. A planned piece that ends on a prompt-cache snapshot boundary runs together with the piece after it in the same tick, a padded chunk forwards its pad positions, a batched prefill pads its rows to the longest one, and an unsplittable prompt runs whole. Under a tight `--kv-cache-budget` a parked prompt's piece is first given the blocks of spare decode pad rows and cold prompt-cache prefixes, then shortened to what is free; when not even a short piece fits, it reclaims exactly as the alternation's continuation does. `mlxcel_batch_budgeted_prefill_tokens_total` counts the prompt tokens the pieces actually ran. While a budget is set, `MLXCEL_MIXED_STEP` is ignored (startup warns), and `--prefill-chunk-size` caps each piece but `0` no longer means a single pass, because the budget splits the prompt.

`0` is a startup error. A value above `--ctx-size` times `--parallel` is a startup error only when `--ctx-size` is explicitly set above zero. With the model-default context, the worker warns once if the budget exceeds the model context window times `--parallel`. Startup also warns when a budget is set with `--no-batch`, since that mode has no batch scheduler. The flag is unset by default on every backend; a CUDA default waits on the B200 sweep the issue specifies. Attribute a run with `mlxcel_batch_budgeted_steps_total` (zero unless the budget is set), `mlxcel_batch_budgeted_mixed_steps_total` (steps that decoded and prefilled in one tick) and `mlxcel_batch_budgeted_prefill_tokens_total` on `/metrics`.

### Mapping from vLLM and SGLang options

| vLLM / SGLang | mlxcel |
|---|---|
| `max_num_seqs` | `--parallel` / `--max-batch-size` |
| `max_num_batched_tokens` | `--max-num-batched-tokens` (unset by default: the tick alternation with `--prefill-chunk-size` / `-b` (2048, 512 while others decode), `--max-batch-prefill` (4), `--max-batch-prefill-tokens` and `--prefill-grant-interval`) |
| `max_model_len` | `--ctx-size` |
| `gpu_memory_utilization` | `--gpu-memory-utilization` on CUDA (the static memory plan, #3664); `--kv-cache-budget` caps the paged KV pool on every backend |
| `kv_cache_dtype` | `--cache-type-k` / `--cache-type-v` |

### Bounding the batched-prefill transient (`--max-batch-prefill-tokens`)

A batched prefill samples one position per row, and every family that supports it projects only that position through the LM head (#4477). The logits of a cohort are therefore `[B, 1, vocab]`, not `[B, L, vocab]`, and do not grow with the prompt length. What remains is the hidden states and, for some families, the mask described below.

The `--kv-cache-budget` guard above bounds steady-state KV, not the transient a
batched prefill allocates while it runs. When two or more cold prompts share one
padded batched prefill, the path pads every row to the window's longest prompt
`L` and runs a `[B, L, hidden]` forward. A family that needs an explicit mask for
the padding also materializes a stacked `[B, L, L]` FP32 attention mask (Gemma 4,
Llama 3 and Qwen 3 do not). There, `B` long uncapped prompts arriving together
allocate an `O(B*L^2)` mask that ignores `--prefill-chunk-size`: four 8k prompts
build a `[4, 8192, 8192]` FP32 mask, about 1 GiB, a spike far above the working
set of the sequential chunked prefill those prompts take when batched prefill is
off. On the serving path an allocation failure at this eval is now caught at the
fallible `try_eval` FFI boundary and fails just the cohort's requests instead of
aborting the whole server (issue #822); a persistent run of consecutive eval
failures across cohorts still trips a shutdown guard, so the transient itself
remains an availability edge the KV budget does not model.

`--max-batch-prefill-tokens N` caps the drained batched window by total padded
tokens (`rows * L`). Draining stops before a row that would push `rows * L` past
`N`; the remaining rows stay queued and prefill on later ticks (short ones
re-batch, long ones take the chunked single-sequence path). A head prompt too
long to join a two-row batch (`2 * head_len > N`) skips the batched path
entirely and prefills chunked. The bound follows from the token budget: a cohort
of `B >= 2` rows padded to `L` costs `B*L <= N` tokens, and since `L <= (B*L)/2`
the mask stays within `N^2 / 2` elements, i.e. `~N^2` bytes at FP16 and
`~2*N^2` at FP32.

The default budget is derived, not fixed: `2 * max_batch_prefill * min(prefill_chunk_size, 512)`
(the shipped `2 * 4 * 512 = 4096`; the 2x headroom absorbs the padding slop of
real 512-token prompts, whose chat template pushes them slightly over 512), so a
full batch of short prompts stays eligible for batching while a window of longer
prompts spills to the chunked path. The per-row share is capped at 512 so the
ADR 0007 chunk default (2048) does not quadruple the budget and multiply the
worst-case mask sixteen times (#2170). At the default the FP32 mask is bounded to `2 * 4096^2` bytes, about 34 MiB,
negligible beside model activation memory. `0` (the flag, or
`MLXCEL_MAX_BATCH_PREFILL_TOKENS=0`) disables the cap for the pre-#715 unbounded
behavior. The flag takes precedence over `MLXCEL_MAX_BATCH_PREFILL_TOKENS`, which
takes precedence over the derived default (see
[environment-variables.md](environment-variables.md)).

The derived 4096 is not what every model runs with. A model that pads prompts of different lengths into one forward (Gemma 4, Llama 3 and Qwen 3 among them) uses 64 requests and 16384 tokens when neither flag nor the variable is changed from its default; `MLXCEL_PREFILL_COHORT_CAPS=0` keeps the derived budget. The mask bound at 16384 is `2 * 16384^2` bytes, 512 MiB, for a family that builds the mask; Gemma 4, Llama 3 and Qwen 3 do not. The table below compares no cap with a cap of 4096.

The analytic prediction for four concurrent 8k-token prompts on
`meta-llama-3.1-8b-instruct-4bit` (Apple M1 Ultra, Metal). It counts the mask, which
Llama 3 does not build, so it applies to families that do:

| config | prefill mask window | mask transient (analytic) | path |
|--------|--------------------:|--------------------------:|------|
| uncapped (`--max-batch-prefill-tokens 0`) | `[4, 8192, 8192]` FP32 | `4 * 8192^2 * 4 B` = 1024 MiB | single unchunked batched forward |
| `--max-batch-prefill-tokens 4096` | four `[≤2048, 8192]` chunk masks | `2048 * 8192 * 4 B` = 64 MiB (one at a time) | 8k prompts spill to the chunked single-sequence path |

The empirical A/B (server phys-footprint peak: RSS does not capture MLX Metal
buffers on Apple Silicon, so use `/usr/bin/footprint -p <pid>` for
`phys_footprint_peak`) is pending a measurement session. Reproduce with a server
started at `--max-batch-prefill-tokens 0` versus `4096`, driven by four
concurrent 8k-token requests (`scripts/bench_serving_concurrency.py --concurrency 4
--prompt-tokens 8192`, `--max-tokens` small to isolate prefill).

Short-prompt concurrency (the #714 default motivation) is unaffected by
construction: at `--prompt-tokens 512 --concurrency 4` all four rows cost
`4 * 512 = 2048` padded tokens, half the default budget, so they batch with
headroom even when the chat template pushes each prompt slightly past 512; the
`2 * head_len <= budget` admission holds (`2 * 512 <= 4096`). TTFT and aggregate
throughput match the #714 table above (empirical re-run pending the same
session).

### Paged decode and the prompt-prefix cache

Decode state and the cross-request prompt-prefix cache share one refcounted,
copy-on-write block pool (the default for batch-capable pool-backed families;
`--decode-storage-backend dense` opts out). Concurrent requests that share a
prompt prefix store that prefix's KV once and skip re-prefilling it: adoption
is non-consuming (clone-and-pin), so one stored prefix serves any number of
simultaneous borrowers, and Automatic Prefix Caching (on by default, disable
with `--apc-enabled=false`) lets requests that diverge after a shared prefix
reuse the common part. The mechanism, the measured memory and prefill-token
savings, the decode throughput, and `--kv-cache-budget` are documented in
[turbo-kv-cache.md](turbo-kv-cache.md#unified-paged-kv-cache). The paged backend
is covered by `tests/paged_scheduler_parity.rs` for the scheduler-shaped
qwen3/llama3 Fp16 dense-natural-cache path at B=1/B=2, and by a CUDA qwen3 arm
that requires greedy-token equality with bounded logit RMS when TF32 is
disabled. Do not generalize that evidence to VLM front ends, model-owned caches,
Turbo/quantized-KV modes, or all CUDA reduction geometries.

#### Reasoning models whose clients echo only `content`

Some chat templates render an earlier turn differently depending on whether the following assistant message carries `reasoning_content`. AI21 Jamba-Reasoning keeps its thinking instruction on an earlier user turn only in that case, so a client that sends back only `content` (the OpenAI SDK default) re-renders that turn shorter than it was generated and the follow-up misses the prompt cache. While the prompt cache is on, the chat routes remember the exact reasoning they returned for each plain (non-tool-call) reply and put it back into a later content-only assistant turn, as if the client had echoed it: `/v1/chat/completions` (`reasoning_content`, issue #2110), `/v1/responses` (the `reasoning` output item) and `/v1/messages` (the `thinking` block, recorded only when the request enabled extended thinking, since otherwise the client never receives it), streaming and non-streaming (issue #2118). A stored trace is found only by a request with the same model, template signature (template, kwargs, tools), session (`prompt_cache_key`, then `user`), identical preceding messages and identical assistant `content`; any edit misses, a miss changes nothing, and reasoning the client echoed itself (`reasoning_content`, a Responses `reasoning` input item, or an Anthropic `thinking` block) always wins. The store holds only a 32-byte key and the reasoning text, is bounded to 16 MiB and 4096 entries with least-recently-used eviction (`MLXCEL_REASONING_ECHO_MAX_BYTES`, `0` disables), and is empty after a restart. It is not consulted under `cache_prompt: false`, `--reasoning-format none` or `deepseek-legacy` (the trace already travels inline in `content`), or `--skip-chat-parsing`, and it does not cover the prompt-inspection routes. The next-turn warm-up (#1144) on `/v1/chat/completions` renders the reply with its reasoning whenever the store kept it, and renders the request as it was rendered (filled turns included), so the warmed prefix matches what a content-only follow-up renders after its own fill (issue #2118).

#### The fused decode kernel

Since v0.4.4 a batched paged decode step runs as **one fused attention launch
over the whole batch** (issue #899) rather than as a per-sequence loop that
copied each sequence's visible KV out of the pool before attending. The kernel
reads the pool's scattered pages in place through a CSR page table and splits
the KV range across thread blocks, so its parallelism grows with context
instead of saturating. Measured against the previous path on an Apple M1 Ultra:
1.4x to 3.1x at batch 4 across 1K to 32K of context, and 1.3x to 1.5x for a
single sequence at 16K and 32K
(`docs/benchmark_results/versions/v0.5.0.md#paged-decode-v2-m1ultra-2026-07-31`).

What it does *not* serve falls back to the previous gather-then-SDPA path, per
launch, under the same parity limits described above:

| case | why |
|---|---|
| a lone request under 4096 visible KV tokens | measured slower there (0.91x at batch 1 with 1K of context) |
| a multi-request launch under 512 visible tokens per request | below the measured evidence, and gather is trivially cheap at that size |
| a layer whose pool rows span more than one slab | the kernel reads one contiguous buffer per side |
| multi-token steps: batched prefill, speculative / MTP verify | the kernel serves a single query token per sequence |
| logit-softcap families, explicit attention masks | no soft-cap or mask term in the kernel |
| Int8 / Turbo KV modes | those sequences keep dense caches and are never pool-backed |

The floor is two-regime because the measured loss is a property of batch 1, not
of total work: at 1024 tokens of context per request the kernel runs 0.91x at
batch 1 but 1.41x at batch 4 and 1.47x at batch 8, since a batched launch
spreads the same chunk count over more requests and amortizes the merge pass.

#### Startup memory plan on CUDA

On a CUDA server with `--kv-cache-budget auto` (the default) or an explicit `--kv-cache-budget BYTES`, a model that reports per-layer KV geometry (Gemma 4 today) has its memory planned once at startup, the way vLLM and SGLang do it (issue #3664):

1. After the weights load, the worker records the active memory, runs one profile prefill of `min(--prefill-chunk-size, --max-batch-prefill-tokens)` tokens on throwaway caches, and takes the activation peak above the weights, minus the KV and logits the profile itself leaves alive.
2. It reads total and free device memory. On a unified-memory device (GB10, Jetson Thor and Orin) the driver's free figure is free system RAM, so the kernel's `MemAvailable` is used when it is larger (page cache from reading the checkpoint is reclaimable).
3. The KV budget is `--gpu-memory-utilization * total - (weights + max(activation peak, cache limit) + v2 workspace)`, and no more than what is free after a `(1 - utilization)` margin. On a discrete device that margin is `(1 - utilization) * total`. On a unified-memory device the free figure already excludes what the OS and other processes hold, so the margin is `(1 - utilization)` of the memory the server can reach (free plus the weights), and lowering `--gpu-memory-utilization` leaves more headroom without charging the other processes' share a second time. `--gpu-memory-utilization` (`MLXCEL_GPU_MEMORY_UTILIZATION`) defaults to 0.90. The activation peak and the cache limit are not added: the buffers the cache keeps are freed activations the next forward reuses.
4. The KV need is computed per layer: a full-attention layer gets a pool slab of `ceil(per_slot_ctx / block_size) * --parallel` blocks, a sliding layer in the pool `(ceil(window / block_size) + 2) * --parallel`, both plus the rows the prompt cache may pin; a sliding layer kept in a dense ring cache (the CUDA default since #3676) is reserved at `window` tokens per sequence outside the pool. When the need does not fit the budget the worker refuses to serve and logs the weights, activation peak, KV need and free memory in GiB, with the knobs to turn.
5. Unless `MLXCEL_CACHE_LIMIT` is set (including `0`/`none`), MLX's buffer cache is bounded to `1.25 * activation peak` kept within 2 GiB and 8 GiB (the 8 GiB cap is the best bound of the #3664 cache-limit sweep on GB10, where the uncapped 14 GiB trailed it by 6% TPOT at c=32), and the allocator limit is set to the planned total, or to `MLXCEL_MEMORY_LIMIT` when that is lower, so the CUDA allocator releases cached buffers before it reaches the device limit.

The startup log shows the plan, the per-kind slab sizes and the capacity, for example:

```text
Startup memory plan (--gpu-memory-utilization 0.90): weights 20.10 GiB, activation peak 3.20 GiB, ...
Paged KV slabs: 10 full layers x 8192 blocks, 50 dense (outside the pool) layers
KV capacity: 262144 full-attention tokens (32 sequences at 8192 tokens per slot), sliding layers sized for 32 sequences
```

The per-layer slabs are also installed without the plan, on Metal for example, sized by the KV budget. A layer that outgrows its planned slab appends another whole slab and logs one `paged KV planning miss` warning; the fused decode path then declines that layer. With a KV budget, planned slabs (allocated or not) and appended ones together stay within the budget in bytes (issue #4314). The scheduler checks each layer's free rows before every forward, next to the block budget. When a slab is full and the budget has no room for another, it releases what sliding layers keep behind their window for the prompt cache, evicts cached prefixes, preempts running rows, or lets a new prompt wait. A prompt that one layer's slab could never hold is rejected with an error, and so is a request that outgrows it while nothing else can give way. An MTP request decodes without drafting when its prompt and first round do not fit, when only plain decode could reach its token limit, or when it and the MTP requests already running could not all reach theirs, because those cannot be preempted. A round without room waits while another MTP request or a prompt in progress holds it. Appended slabs are never freed, so the budget they take stays with their layer until the server restarts. `paged_appended_slabs` in `GET /v1/cache/stats` and `mlxcel_cache_pool_paged_appended_slabs` in `/metrics` count the misses.

An explicit `--kv-cache-budget BYTES` keeps the plan and caps its KV budget (issue #4313): the budget is the smaller of the planned one and the pool size the same flag gives without the plan (`BYTES` less the v2 workspace, plus the sliding layers kept outside the pool), the buffer-cache bound and the allocator limit are still installed, and the allocator limit shrinks with the budget. Startup refuses when the KV need is above the cap, the same way it refuses when it is above the planned budget. Use it on a shared host to keep the pool from taking the whole planned budget. The KV need includes the rows the prompt cache may pin, so a small cap can also need a smaller `--prompt-cache-capacity-bytes`. `--kv-cache-budget none` skips the plan and leaves the pool unbounded, as does `MLXCEL_PAGED_SLAB_BLOCKS` (a benchmark override), which keeps its uniform slab size. Families without per-layer geometry keep the uniform sizing. Metal and ROCm never run the plan.

With an FP8 pool (`--cache-type-k fp8 --cache-type-v fp8`, or a checkpoint that declares `kv_cache_quant_algo: FP8`; issue #3666) every pooled layer costs one byte per element in the plan, the block budget and the prompt-cache rows, so the same byte budget holds twice the blocks; layers kept in dense ring caches are still reserved at f16, and so is every layer of a model whose caches stay dense on the current path (Gemma 4 with `MLXCEL_PAGED_SLIDING=0`). The `KV capacity` line carries `kv_pool_dtype=fp8_e4m3` when the pool is planned at one byte. See [turbo-kv-cache.md](turbo-kv-cache.md#fp8-paged-kv-pool).

Gemma 4's `attention_k_eq_v` full-attention layers are planned with both K and V stored: they share the raw projection, but the cached K carries `k_norm` and partial RoPE while the cached V is a scale-free `v_norm` without RoPE, so the two stored tensors differ and cannot share one slab.

#### Persistent step inputs and bucket padding on CUDA

A decode step needs a few small integer arrays: token ids, RoPE offsets, the paged page tables and plan arrays, the KV write slots and the token-bias rows (the fused sampler's temperature, top-p, top-k and seed stay scalars passed by value). On CUDA the scheduler writes them once per step into a pinned host staging slot (two slots alternate, because the lookahead pipeline primes step N+1 while step N is in flight) and moves them to one device buffer whose address is fixed for the scheduler's life. The kernels read views of that buffer, so a steady decode step asks the CUDA allocator for no new unified buffer (`mlxcel_core::memory::unified_alloc_count` stays flat, and `mlxcel_cuda_unified_buffer_requests_total` on `/metrics` shows it). A step whose inputs do not fit the buffer, a pool that grows during decode and speculative verify steps use host-built arrays for that step and log once. The buffer is a CUDA-only structure: Metal, ROCm and CPU builds never create it. `MLXCEL_STEP_INPUTS=0` restores the host-built arrays.

When every row of a step keeps its KV in the paged pool, the step is also padded to a bucket size (1, 2, 4, 8, 16, 24, 32, then every 16 up to `--parallel`) with pad rows that run token id 0 into a block no request reads and whose logits are dropped before sampling, so a few batch shapes cover every step. Gemma 4 rows run unpadded, whether their sliding state is paged (the default) or dense (`MLXCEL_PAGED_SLIDING=0`). `MLXCEL_DECODE_PADDING=0` turns padding off. Both variables are in [environment-variables.md](environment-variables.md). With an f16 pool the padded step's real rows match the unpadded step token for token; the fused FP8 kernel is not batch-shape invariant even without padding, so an FP8 pool can drift late in a long generation when the batch composition changes.

#### Decode graphs on CUDA

On CUDA most of a decode step's host time is the evaluation of its lazy MLX graph: every kernel becomes a `cudaGraphAddKernelNode`, and every commit of the encoder (one per 20 to 100 kernels, depending on the device) looks up, updates or instantiates a `cudaGraphExec_t`, launches it and destroys the builder graph. A decode-graph step replaces that with one launch. The first time a step's key comes up the step is evaluated as before, the second time it is captured, and from then on a step with that key launches the captured graph (issue #3668).

**Capture.** The CUDA encoder overlay (`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/device.cpp`) has a step-capture mode: between `begin_step_capture` and `end_step_capture` every commit is deferred, so the kernel nodes and captured child graphs (cuBLAS) of one whole evaluation land in a single `cudaGraph_t`, and nothing is launched. Where MLX builds CUDA graphs per commit (the default), the nodes get the dependencies the encoder derives from buffer addresses. Where it launches kernels directly (`MLX_USE_CUDA_GRAPHS=0`, which mlxcel sets for Gemma 4 because of the graph hazard of issue #688), each node depends on the one encoded before it, so the captured graph runs the kernels in exactly the order the direct launches had and does not rely on the dependency tracker. No input or temporary is released during the capture, so no buffer is reused inside the graph, and the captured graph keeps every buffer its step allocated, plus the small host constants it was keyed by, for as long as it lives. Inputs matched by device address (pool slabs, weights, the step-input buffer) stay owned by their owners and are not held by the graph; a replay only matches while the current step holds a live input at each captured address. Those buffers are the capture's arena: an eager allocation in between can never be handed one of them. `mlxcel_core::step_graph` wraps the primitive and `mlxcel_core::engine::decode_graphs` owns the graphs of one engine.

**What a replayed step still does on the host.** It builds the step's lazy graph, exactly as the eager step does, and does not evaluate it. That build is the step's host plan: it advances the pool's block tables and lengths and writes every per-step value (token ids, RoPE offsets, page tables, plan arrays, KV write slots) into the persistent step-input buffers described above. Because it is the same code the eager step runs, the two cannot diverge. On GB10 the build and the walk that keys it take about 0.2 ms each of a 4.7 ms replayed step for one Llama 3.2 1B row, and 1.0 ms and 1.2 ms of a 74 ms step for four Gemma 4 12B rows. The step then uploads the staged bytes with one `cudaMemcpyAsync`, launches the graph, reads the sampled tokens back with one `cudaMemcpyAsync` and a stream synchronize, and gives every lazy array of the build the buffer the captured step's matching node wrote, so state the model keeps (a pool slab handle replaced by an in-place write) is an evaluated array again.

**What makes a replay sound.** The key of a step is a hash of its lazy graph (the primitive, output shapes and dtypes of every node, and the topology), the device address of every evaluated input (weights, pool slabs, the step-input buffer), the contents of every small host-built constant, the staging layout (the offset and size of every staged array) and the host values kernels take by value that the walk cannot see (the sampler parameters, the slot of a per-row KV write). A step with the same key would hand the GPU the same kernels on the same buffers with the same constants, and only the contents of the step-input buffer and of the pool differ, which is what a replay reads. Anything else changes the key: a pool slab that moved or a layer that grew a second slab, another batch shape, another sampler setting. Such a step is evaluated, and captured if it comes up again. At most 24 graphs and 2 GiB of step buffers are kept per engine, least recently used first out; a graph that alone holds more than 2 GiB is not kept, and steps of its bucket or larger are evaluated from then on. If 24 graphs are evicted within 60 seconds, the steps cycle through more shapes than the cap holds and every capture only displaces another, so decode graphs are suspended for 60 seconds. A step whose key matches a graph is also checked primitive by primitive (`Primitive::is_equivalent`) before the launch, because MLX's own primitives carry parameters the hash does not cover (a slice's bounds, an axis), and the device address of every evaluated input is compared against the captured one directly, so a hash collision cannot launch a graph over other buffers; a mismatch evaluates the step. If 64 eligible steps in a row match no graph, the model's step changes every time: decode graphs are suspended for 60 seconds, so such a model keeps the lookahead pipeline, and `MLXCEL_DECODE_GRAPH_DUMP` shows what changes.

**The step structure.** A decode-graph step is built so that its shape depends on the bucket and a page tier, not on each row's length: it always takes the fused paged read (never the gather path, whose shapes grow with the context), plans the read for the batch's page tier (the smallest power of two that holds the longest row's page count, at least 8) so chunk arrays, grid and partial output shapes are fixed for the tier, stages the page table at the tier's size, writes a row that enters a fresh block through the same batched in-place write as the others, and samples every row of the bucket, pad rows included. A request crossing a tier costs one capture per doubling of its context. A chunk past a row's last page reads no token and is skipped by the merge.

**Eligibility.** Every row keeps its KV in the paged pool (pooled families, and Gemma 4 with its default paged sliding state; `MLXCEL_PAGED_SLIDING=0` keeps Gemma 4 in dense per-sequence caches, whose shapes grow with the context, and so off the graphs; Gemma 3 keeps that dense storage by default on CUDA, because its multi-row ticks run on the lookahead pipeline, where its paged path measured slower, and `MLXCEL_PAGED_SLIDING=1` makes it graph-eligible), all rows share one greedy draw (`temperature 0` or `top_k 1`), and no row needs a penalty or other history sampler, a structured-output mask, a thinking-budget override or logprobs (a token bias, `logit_bias` or the end-of-sequence suppression of `ignore_eos`, is staged data and stays eligible); and no speculative dispatch (MTP, DFlash, a prompt-lookup tick) drives the tick. A stochastic draw is not eligible because its random key is advanced on the host each step. Every other step runs the eager step it ran before, including the lookahead pipeline.

**Pipelined replay (issue #3669).** A replay as #3668 shipped it was synchronous: launch, wait for the tokens, then run the step's host bookkeeping (stop checks, detokenization, streaming, the next step's build) while the GPU idled. On GB10 with Llama 3.2 1B that cost more than replay saved at four and eight rows (pipelined eager 134 and 100 steps/s against 126 and 95 replayed), so multi-row ticks stayed on the eager lookahead pipeline. Now a decode-graph tick that the lookahead pipeline can run is run by the pipeline's state machine with the engine armed for graphs, which changes the two halves of a pipelined step:

- **Submit.** Step n+1 is built in the replayable structure (`Engine::submit_graph_padded`). When it matches a captured graph, the graph is launched and a copy of its sampled tokens into one of the graph's two pinned readback slots is queued behind it on the same stream, followed by an event; nothing waits. The step's arrays are adopted from the graph right away: they hold the step's values once its kernels have run, which every later consumer on the stream waits for, and they are never read on the host. A step that matches no graph yet is evaluated or captured as before, so it has run when the submit returns.
- **Feedback.** Step n+1's input tokens are step n's sampled tokens. They are copied on the device into the token slot of the persistent step-input buffer (`step_inputs::stage_i32_from_device`), after the step's host bytes and before the slot's event, so the staged layout is the one a host-staged step has: the pipelined step keys like the synchronous one and replays the same graph.
- **Collect.** Step n's tokens are read from its pinned copy after its event (`PendingTokens::wait`), while step n+1 runs. Two slots per graph are enough because at most two steps are in flight; a read whose slot a third launch reused is refused rather than answered with later tokens.

The host therefore builds step n+1 while step n runs, and commits step n (stop checks, detokenization, streaming) while step n+1 runs. The rest is the #632 state machine unchanged: a row that finishes at step n (length, end of sequence, a stop string, a cancellation), an admission, a preemption or a changed id set waits for the step in flight, unwinds the speculative appends (`apply_lookahead_trim`) and re-runs the tick synchronously, which for a graph tick is a synchronous replay. Rows whose every layer is pool-backed layer state (Gemma 4 with its default paged sliding state) join the pipeline on these ticks too: the pool's block tables unwind their speculative appends exactly, which the eager pipeline cannot assume for scheduler-owned state, so on the eager path they stay synchronous as before. `verify` and `eager` modes never pipeline. `MLXCEL_DECODE_GRAPH_PIPELINE=0` restores #3668's routing: a replayed step is synchronous, by default a tick of more than one row that the lookahead pipeline can run stays with the eager pipeline, and `MLXCEL_DECODE_GRAPHS=always` replays the multi-row ticks synchronously too. The pipeline engages only where it engages for eager steps: no KV bound that trims, that is `--max-kv-size` or the per-slot context (`--ctx-size / --parallel`, which every split launch sets) together with `--context-shift`, no pending preemption (and, with `MLXCEL_PIPELINE_ADMISSION_JOIN=0`, no pending admission or chunked prefill), and no loop detection. A bound without context shifting (the default) never trims: the finish step stops the row at the bound on every committed token, and the one speculative append past the stopping token stays below it, so such rows keep the pipeline. Before this rule the per-slot bound kept every `--parallel` launch synchronous (Gemma 4 31B NVFP4 on a B200 at one request: 12.32 against 8.58 ms a token).

**Admissions join the pipeline (issue #3669).** An admission no longer tears a pipelined graph tick down. Before a queued prompt's prefill, a parked prefill's next chunk, or the prefill pieces of a budgeted step (`--max-num-batched-tokens`), the stored lookahead's in-flight step is read to the host (the prefill's forward would wait for it anyway, since both run on the generation stream) and kept with its speculative append. Step n+1 has then run with the old membership. On the next decode tick the old rows commit step n+1's tokens and step n+2 is launched over the whole batch, so a newly admitted row joins at the step after next, which forwards the first token its prefill sampled; from the tick after, the steady pipeline runs over the joined batch. Nothing is unwound and no step is run twice. Because a queued prompt or a parked chunked prefill no longer ends the pipeline, a pipelined graph tick keeps priming while requests wait; only a pending preemption stops it. Teardown remains for a preemption (the lookahead is torn down before the victim's caches are released), any finish or cancellation (`finalize_completed`), a lookahead built on the eager path, and a row that stops on step n+1's token (its tick unwinds the old rows' append and runs synchronously). Releasing a decode pad row does not tear the lookahead down: the step in flight read that row's block, so it is read to the host first (`settle_lookahead`) and kept. `MLXCEL_PIPELINE_ADMISSION_JOIN=0` restores the teardown. `/metrics` counts `mlxcel_batch_decode_lookahead_admission_joins_total` and `mlxcel_batch_decode_lookahead_admission_teardowns_total`, which counts only admissions that discard graph lookaheads when the join is disabled or preemption is pending.

**Streaming on an output thread (issue #3669).** On CUDA each worker of the standard serving loop runs one output thread for detokenization and streaming, unless it dispatches speculative decoding; the disaggregated prefill and decode roles (`--node-role`) keep streaming on the scheduler thread. A request is routed to it when it joins the decode batch, if its text cannot decide its next step: no stop strings, no `n_indent` or `t_max_predict_ms` bound, and no token-only drafter (prompt lookup or a full-model `--draft-model`). Its first token is streamed by the prefill as before; from then on the scheduler thread only pushes token ids onto a bounded queue (4096 records), and the output thread runs the incremental detokenizer, sends the pieces, streams the held tail at the end, builds the final result, records its completion telemetry and sends `Done`. Finishes that depend on token ids only (end of sequence, `max_tokens`, the context bound) stay on the scheduler thread. Every other event the scheduler sends for a routed request (an error, a failed forward) goes through the same queue, in the order it was sent, so the client sees exactly the stream the scheduler thread would have sent. A slow client cannot stall the scheduler: the client channel is unbounded, so the output thread never waits on a client, and the queue only fills if detokenization falls behind decode by 4096 tokens. A panic while handling one request answers that request with an error and cancels it; other requests continue. A preempted request takes its client sender back from the output thread before it is re-queued. Detaches taking longer than 100 ms log a warning. The scheduler waits up to 10 seconds for the detach reply, and `mlxcel_batch_output_thread_detach_timeouts_total` counts replies that time out. Requests with stop strings or generation bounds keep the synchronous path, because their text can end the request before the next step. `MLXCEL_OUTPUT_THREAD=0` keeps all streaming on the scheduler thread. Metal, ROCm and CPU builds never start the thread.

**Synchronous host reads left on the decode path (issue #3669).** A pipelined graph tick reads only the pinned copy of the step before (after its event) and, on a teardown, waits for the step in flight without reading it. The reads that remain, and why:

| Where | Read | Why it stays |
|---|---|---|
| `read_lookahead_tokens` (eager lookahead pipeline) | `try_tokens_to_host` on the step's lazy token array | An eager step is not a captured graph, so there is no pinned copy; the read waits for that step only, with the next one already scheduled |
| `Engine::step_padded` (synchronous step, `run_engine_step`) | Evaluation and host read of the sampled tokens | The synchronous step is the fallback for everything the pipeline does not run (stochastic draws, penalties, structured output, logprobs, a teardown re-run); its next step needs the token |
| Synchronous graph replay (`dispatch_sync_decode` armed) | The replay's own readback after a stream synchronize | A tick the pipeline cannot run has no step to overlap with |
| `step_rows.rs` | None | The row hooks read host state only (stop matcher, bounds, structured matcher); the token reaches them already on the host |
| `speculative_finalize.rs` | None directly | Speculative rounds (MTP, DFlash, prompt lookup) verify proposals against the target's tokens on the host inside the speculative drivers; acceptance needs the comparison before the next round, and those ticks are never pipelined |
| `prepare_admission`, `release_decode_pad_rows` (both through `settle_lookahead`) | The pinned copy of the step in flight | Taken before an admission's prefill, which would wait for that step on the shared stream anyway, and before a pad row's block goes back to the pool, since the step in flight reads it |

**Controls and failure.** `MLXCEL_DECODE_GRAPHS=0` switches the feature off and restores the previous step unchanged; `always` replays every eligible step whatever the lookahead pipeline could do; `eager` keeps the step structure but evaluates every step, and `verify` replays and evaluates each step and fails it on a token mismatch (both are diagnostics). `MLXCEL_DECODE_GRAPH_MAX_BS` caps the bucket. A capture that fails before any node could have been marked evaluated leaves the step to be evaluated; a capture that fails after that point is fatal for the step, which fails, and graphs are disabled. Three non-fatal capture failures, or 48 captures with fewer replays than captures, also disable graphs. A CUDA error on a launch or readback fails that step's requests with the error string and disables graphs for that engine (each model engine has its own `DecodeGraphs`) with one error log. Misses, parameter mismatches, evictions, suspensions, capture failures and verify mismatches appear only in the log. Each capture logs `Captured <n> decode graphs (buckets [...]) in <s> s, arena <GiB>`, and `/metrics` carries `mlxcel_batch_decode_graph_replays_total`, `mlxcel_batch_decode_graph_captures_total`, `mlxcel_batch_decode_graphs`, `mlxcel_batch_decode_graph_bytes` and `mlxcel_batch_decode_graph_pipelined_replays_total` (the replays launched before the previous step's tokens were read). A CUDA error while waiting for a pipelined replay's tokens fails that step's rows like a failed synchronous readback and disables graphs for the engine. Metal, ROCm and CPU builds never construct any of this: `mlxcel_core::step_graph::mode_from` returns off for every backend but CUDA whatever the environment says.

**Greedy parity.** Turning graphs off can flip near ties by changing the attention plan shape or, on Gemma 4 12B, by replacing fused KV reads with per-row gathers at the last sliding and full-attention donor layers; use `MLXCEL_DECODE_GRAPHS=eager` to test the same step without replay or `MLXCEL_DECODE_GRAPH_PIPELINE=0` to disable only pipelined replay.

#### Where the dense-versus-paged choice lives

The kernel is picked by the cache, not by the model forward
([ADR 0008](adr/0008-kv-attention-dispatch-in-the-cache.md), issue #2171;
[ADR 0009](adr/0009-engine-step-api.md), issue #2172).
`KVCache::attend` appends the step's K/V and runs attention for the storage
behind that cache, and `cache::attend_batched` does the same for one layer of a
batch. Qwen3, Llama 3 and the families that reuse their attention (Qwen2,
Qwen2.5, Helium, the VLM text backbones) call these; DeepSeek V2's absorbed
decode goes through `MlaLatentCache::attend`. The latent MLA families keep
their compressed latent and positional-key cache representation, batch the
shared projections and MLPs, then update and attend through each request's
ragged cache row. DeepSeek V3.2 and GLM MoE DSA likewise apply the DSA indexer
selection independently to each row after the batched index projections. The model-owned families hold
their per-sequence state in their own cache enums and attend through the same
rule, and so does the scheduler-owned `LayerState` Gemma 3 runs on since #3254
([ADR 0010](adr/0010-scheduler-owned-sequence-state.md)): `LayerState::attend` routes a global layer to `KVCache::attend` and
a sliding layer to `RotatingKVCache::attend` (whose write path stays
`update_and_fetch`, where the #2182 decode undo log records every speculative
write), and Llama 4's `Llama4Cache::attend` routes a chunked layer to
`ChunkedKVCache::attend`. A batch over any of these runs
`cache::attend_batched_rows`, one attention per row through the row's own
cache. No model reads `is_paged_backed()`, and the scheduler no longer builds a
per-step `DecodeBatchContext`: `forward_batched_with_ids` takes the ids and the
caches only (`forward_layer_state` takes the rows' layer state for a
scheduler-owned family), and the storage policy is whatever `CachePool` wired
when the sequence was opened.

- The pooled launch keys on `caches[0].is_paged_backed()` at an unmasked
  single-token step, so every batched caller (the synchronous step, the
  lookahead prime, `forward_batched`) reaches the fused launch the same way. A
  batch that mixes pool-backed and dense rows declines before it writes and
  runs each row through `attend` on its own storage.
- Model-owned state is never pool-backed, and neither is scheduler-owned
  layer state yet, so Gemma 3 and Llama 4 always take
  the dense rows of the table whichever `--decode-storage-backend` the server
  runs. The dense-pointer `paged_decode_attention_dense_compat` and
  `_rotating_compat` routes they used to select on the paged backend were
  per-row C++ loops (block slices, a concat, one SDPA per row); the per-row
  `attend` loop is the same attention without the block concat, not
  bit-identical to it. On the dense backend an FP16 or Int8 Gemma 3 row runs
  the exact ops it ran before; a Gemma 3 global layer in any Turbo mode with a
  dequant-first or compressed decode variant (Turbo4Asym, Turbo4Delegated, and
  sparse-V behind its environment gates) now takes the variant
  `KVCache::attend` selects, as Qwen3 does, instead of `update_and_fetch` plus
  SDPA. Llama 4's RoPE layers run the whole block batched on both backends
  (projections, residuals, the post-attention norm and the MoE feed-forward;
  before #2172 the dense backend ran every row through the single-row block),
  with the per-row attention unchanged. A real-checkpoint check
  (`scheduler_real_batch_parity_tests`, gemma-3-1b-it-4bit under
  `MLXCEL_SDPA_DETERMINISTIC=1`) gives two concurrent greedy requests the
  same token streams as each request alone, on both backends.
- The [2026-10-11 GB10 paired/null storage sweep](benchmark_results/versions/v0.8.0.md#model-owned-storage-gb10-2026-10-11)
  kept `supports_paged_decode_backend()` true for both model-owned families.
  None of the six prompt/concurrency cells per family cleared its rotating
  paged-repeat null spread in either direction. Therefore `auto` on a
  multi-slot server and an explicit `paged` request still select paged
  storage for Gemma 3 and Llama 4, including the pool allocation and
  per-step mirror, while their attention continues through the dense rows
  described above.
- Batched decode over Turbo caches takes the dequant-first variants that
  single-sequence decode already used, instead of a full dequant per step. The
  attention is the same exact math in a different op order, so it is not
  bit-identical to the old batched route.
- The FP16 layers of a non-FP16 paged layout (the Boundary-V layers a Turbo mode
  keeps at FP16, and the last layer under `--kv-skip-last-layer`) hold dense
  caches. They now run a per-row dense update plus SDPA instead of the removed
  `paged_decode_attention_dense_compat` route: the same attention without the
  concat copy, but not bit-identical to it.

#### Seeing which path ran

The server announces the first occurrence of each distinct dispatch outcome at
**info**, with no `RUST_LOG` needed:

```text
INFO ...: paged decode v2: fused v2 launch (batch 4, 3828 visible KV tokens, 16 chunks, merge on)
INFO ...: paged decode v2: gather: the layer spans 3 K / 3 V pool slabs and the fused kernels read one buffer per side (slab_blocks=32); raise --ctx-size or MLXCEL_PAGED_SLAB_BLOCKS so a layer's rows fit one slab
INFO ...: paged decode v2: gather: 1024 visible KV tokens across 1 request(s) is below the 4096-token dispatch floor
INFO ...: paged decode v2: gather: pinned by MLXCEL_PAGED_ATTENTION_NATIVE
INFO ...: paged decode v2: fused v2 cascade launch (batch 4, 4 of them sharing 256 pages / 8192 KV tokens read once; 8 shared-span chunks, 4 suffix chunks)
```

A run that never prints `fused v2 launch` never used the fused kernel, whatever
its throughput looks like. Check for that line before drawing any conclusion
from a before/after comparison.

Two knobs, neither normally needed:

- `MLXCEL_PAGED_ATTENTION_NATIVE=0` is the kill switch. It restores the
  pre-#899 gather behaviour end to end, for bisecting a suspected kernel
  regression. `=1` forces the fused path for every servable shape, bypassing
  the token floor; that is the supported way to benchmark the declined corner.
  The floors themselves move with `MLXCEL_PAGED_V2_MIN_KV_TOKENS` (lone
  request, default 4096) and `MLXCEL_PAGED_V2_MIN_KV_TOKENS_PER_REQUEST`
  (multi-request, default 512).
- `MLXCEL_CASCADE_ATTENTION=1` enables two-level cascade decode (issue #903):
  a whole-page prompt prefix shared by several sequences in the batch is
  attended once for the subgroup and merged into each member's per-request
  suffix state, instead of being re-read once per sequence. Off by default,
  pending a serving measurement. Its own outcome line says when it ran, and
  `/metrics` carries `mlxcel_paged_decode_launches_total{path="cascade"}`
  alongside the flat and gather counts. See
  [Cascade attention](cascade-attention.md).
- `MLXCEL_PAGED_SLAB_BLOCKS` overrides the pool's slab size in blocks. The
  server derives it from `--ctx-size` and `--parallel`, clamped by the KV
  budget, and logs the resolved value at startup (`Paged KV slab size: N blocks
  per layer`). A layer's first write allocates its whole slab, so this
  front-loads exactly the KV bytes the startup memory estimate already reports
  for that batch and context. **Serving contexts longer than `--ctx-size`
  implies makes layers outgrow the slab and silently returns them to the gather
  path**; raise `--ctx-size` or set this variable if the startup line looks too
  small. `0` pins the historical 32-block default.

Recurrent and hybrid SSM / linear-attention families cannot safely reuse
arbitrary KV blocks, so they keep the hybrid-SSM/APC exclusion. Baichuan-M1 is
a dense family that joins this exclusion (#2567): its K/V convolution state is
model-owned per sequence and a restored KV prefix would not carry it, so the
whole-prefix store, APC and the KV handoff all decline it. Since #3341 the
exclusion list (`HYBRID_SSM_MODEL_TYPES`) also names Qwen 3.5 (`qwen3_5`,
`qwen3_5_moe` and their `_text` spellings), Granite 4.0-H (`granitemoehybrid`),
Falcon-H1 (`falcon_h1`) and PLaMo 2 (`plamo2`, `plamo2vl`). On the MLX backend
this only turns APC off at startup: those families already keep their state
outside the KV slice, so they never reached the block-hash store, and their
snapshots and turn-boundary checkpoints do not read the APC flag. On the
OpenXLA backend (`MLXCEL_BACKEND=xla`) a recurrent model gets no prompt-cache
store at all (`Config::has_recurrent_state()` or the same list), because that
engine has no state snapshot to restore. Families that
opt into `supports_snapshot_reuse()` instead use a separate exact-prefix
snapshot bucket: the scheduler copies the model-owned state (at the end of
the prefill since #3040, or not at all for a chat turn whose history-boundary
snapshot already covers the next turn), and on the next turn it restores that state only when the stored token
vector is a whole prefix of the incoming request in the same session. A
speculative burst that finishes partway through a verified batch (a stop
string, generation bound, context bound or repetition loop before the batch's
last token) does not donate, because the model-owned state is already ahead of
the committed tokens. The
unmatched suffix is still prefilled normally, with no recurrent state
truncation or cross-session sharing. The supported snapshot families are
Mamba, Mamba2, Jamba, Nemotron-H, Qwen 3.5 / 3.6 text, MoE, and VLM wrappers,
and Gemma 4 text, VLM, and Unified wrappers.

Two snapshots are captured during prefill rather than at finish. The history boundary (#1143, on by default) stores the state at the end of the conversation rendered without its generation prompt, which is what the next turn of the same chat starts with. The system-prompt root (#2885, opt-in with `MLXCEL_PROMPT_CACHE_SYSTEM_ROOT=1`) stores the state at the end of the system messages and tool list, followed by the first user turn's header, so a new chat that opens with the same system block restores it and prefills only what follows. The root applies to chat prompts of at least 2,048 tokens by default (a number instead of `1` sets the threshold), lives in the request's session bucket like every snapshot, and is kept out of LRU eviction while roots hold at most half of the snapshot budget. Periodic checkpoints (#2885, opt-in with `MLXCEL_PROMPT_CACHE_CHECKPOINT_INTERVAL=1`) add a snapshot at every multiple of 16,384 tokens (a number of at least 256 instead of `1` sets the interval) before the history boundary, so an agent that rewrites or compacts its history deep into a long context resumes from the last checkpoint before the edit instead of from the root. The points are absolute multiples, so any prompt that shares the first `k * interval` tokens splits at the same place. Checkpoints are exempt from the session-chain supersede rule (a conversation keeps its 16K, 32K, ... checkpoints side by side) and are evicted by plain LRU. One plan splits at no more than 16 points; past that, the deepest checkpoints are kept. Each boundary ends one unpadded prefill piece, so a hit that adopts any of them forwards exactly the pieces a cold prefill of the same prompt forwards after it.

The most common history edit, replacing or compacting the last user message, needs neither of those: it needs the state where the previous turn started, which is the snapshot that turn restored from. The session-chain supersede rule removes that snapshot as soon as the previous turn stores its own, and the previous turn's history boundary ends after the edited message, so by default such an edit falls back to the system-prompt root. `MLXCEL_PROMPT_CACHE_KEEP_PREVIOUS_TURN=1` (#3035, opt-in) makes the store remember, per session, the snapshot the latest turn restored from and exempt it from the supersede rule until a later turn restores from something else. A conversation then holds one more snapshot (the previous restore source), and the model-aware default snapshot budget is sized for 9 representative entries instead of 6.

An edit further back needs the history boundary of an older turn, and a whole snapshot per turn does not fit: at 28K tokens one Qwen 3.5 / 3.8 snapshot is 1 to 1.8 GB, almost all of it attention KV. Turn-boundary state checkpoints (#3047, on by default for Qwen 3.5, Qwen3-Next and Qwen4-Exp) keep, at every history boundary, only what a longer snapshot cannot give back: the GatedDeltaNet state and convolution windows (and the PLE window and n-gram contexts on Qwen4-Exp), tens to a few hundred megabytes. The attention KV and the Qwen4-Exp QSA index rows for that prefix are the leading rows of the conversation's newest whole snapshot, so a request that edits an earlier turn restores the newest snapshot, cuts its attention layers back to the checkpoint with the same trim a speculative rollback uses, and installs the checkpoint's recurrent state. A whole snapshot that reaches further always wins. The rebuild is exact only when the newest snapshot's rows over the checkpoint were computed by the same sequences that produced the checkpoint, so every snapshot records which sequence computed each span of its rows (its lineage, inherited through every restore), and a checkpoint is only rebuilt over a snapshot whose lineage agrees over the checkpoint's length. Checkpoints have their own byte budget and LRU, separate from whole snapshots: by default 12 checkpoints of the model's recurrent state, capped at an eighth of the memory left after the model, or `MLXCEL_PROMPT_CACHE_STATE_CHECKPOINT_CAPACITY_BYTES` (`0` turns them off). When a snapshot leaves the store, the checkpoints of its conversation that no remaining snapshot can rebuild are dropped with it; the check looks only at that conversation, so its cost does not grow with other sessions' checkpoints (#3058). If the model still fails to rebuild a checkpoint, that checkpoint is discarded and the lookup is repeated without checkpoints, so the request adopts the best shorter whole snapshot instead of prefilling cold; the failed rebuild is not counted as a hit. Checkpoint bytes count in the store's `bytes` and `entries` (and the prompt-cache gauges), and their growth is refused under the same host-memory guardrail as whole snapshots. `/v1/cache/stats` also reports them separately as `state_checkpoint_*`.

Gemma 3 and Qwen 3.5 are scheduler-owned since #3254 ([ADR 0010](adr/0010-scheduler-owned-sequence-state.md)): their per-sequence state is a `LayerState` vector in the sequence's pool entry, and the snapshot, the truncating restore, the turn-boundary checkpoint and its rebuild are one implementation over that vector (`src/server/prompt_cache/state_snapshot.rs`) with the encoders the model-owned families use, so the tensors stored are the ones these two families stored before. Every other family in this section still copies its state through its own hooks.

The sliding-window families (Gemma 3, Gemma 4, AFMoE) have the same problem in another form (#3255). Their whole snapshot cuts back to a shorter prefix only while every sliding ring is unwrapped (#1145), and past the window the rings have wrapped, so an edit before the end of the newest snapshot is a full miss. Their full-attention layers still truncate, so the part a longer snapshot cannot give back is the rings: a ring checkpoint keeps every sliding layer's ring at a history boundary. A ring captured right after a prefill piece holds the newest `window - 1` rows plus the whole piece, so on `gemma-4-12b-it` at the default 2,048-token chunk a checkpoint is up to 960 MiB (the window alone is 320 MiB), against about 1 GB for a whole snapshot at 14K tokens, and a restore takes the sliding layers from the checkpoint and the full-attention layers from the newest snapshot cut back, under the same donor and lineage rules. No checkpoint is stored while every ring is still unwrapped, since the whole snapshot truncates then. The default budget is 12 such checkpoints, sized from the window plus the prefill chunk and capped at an eighth of the memory left after the model. Ring checkpoints are off by default and turned on with `--ctx-checkpoints N` (`N > 0`), which also keeps the previous turn's restore point and caps each branch of a conversation at `N` state checkpoints (a regenerated turn forks the conversation, and a fork keeps up to `N` per branch, with the checkpoint byte budget as the bound across branches); `--checkpoint-min-step M` sets the periodic checkpoint interval and the minimum spacing between state checkpoints. See [llama-server-compat.md](llama-server-compat.md) for the flags' precedence over the environment switches.

For FP16 Gemma 3 and Gemma 4 (text, VL, and Unified), #3256 replaces the ring-snapshot path with **window-bounded paged sliding-window storage** (`LayerState::PagedSliding`) in the shared `PagedBlockPool` (quantized KV modes keep `RotatingKVCache` and ring snapshots). Every full-attention layer is pool-backed, every sliding layer keeps at most `ceil(window / block_size) + 1` live blocks, and KV-shared layers (`LayerStateKind::None`) allocate nothing. When the prompt cache is enabled, head blocks that leave a sliding window move to the sequence's retired list instead of being freed immediately, counted against `PromptCacheConfig::capacity_bytes`. The request's system-prompt root and history boundary are installed as anchors; under budget pressure, both live retirement and store-level eviction shed unanchored retired blocks oldest-first before anchored ones, releasing evicted block pins back to the pool. On lookup, a stored entry is adopted by clone at the largest block boundary `d` whose full layers hold `[0, d)` and whose sliding layers still hold the blocks covering `[d - window, d)`, allowing edits, regenerations, and cross-session system-prompt reuse past ring wrap without snapshot truncation limits. When a prefix matches in the trie but its sliding window blocks were evicted, the request falls back to cold prefill and increments `reject_sliding_window_evicted`; `/v1/cache/stats` also reports `sliding_retired_blocks` and `sliding_retired_bytes`.

On the live-replies replay (M3 Ultra, `--turn-tokens 3072 --edit-turn 9`), an edit one turn back drops from 17.1 to 1.7 s TTFT on `qwen3.5-4b-4bit` at a 16 GB limit and from 87.0 to 7.9 s on `qwen3.8-27b-4bit` at 32 GB. An edit three turns back drops from 16.8 to 5.2 s and from 85.6 to 25.0 s. The checkpoints hold 151 MB and 449 MB, and the whole-snapshot budget is unchanged. Served completions match a run that held the whole snapshot byte for byte, and on `Qwen3.8-Flash-Next-OptiQ-2bit` all 16 match their cold runs; raw rows in [the #3047 replay](benchmark_results/hybrid-turn-state-checkpoints-replay-m3ultra-2026-11-15.md).

For multimodal servers, `--enable-vlm-prefix-cache` opts image requests into
prompt-prefix reuse across same-session follow-up turns with the same image.
The default stays off for VLM requests, and text-only prompt-cache behavior is
unchanged.

With the default, an image or audio request reports `cached_tokens: 0` on every turn, and the server says why once per process at INFO (`prompt-cache: multimodal request prefilled cold`). Video requests, and Phi-4-multimodal requests, never use the cache, and that line names those reasons too. Text requests to the same server reuse the cache as usual. Measured on `granite-docling-v2-2b` on GB10 (#3898): three chained text-only chat turns reported 0, 176 and 240 cached tokens, and two chained raw completions 528 and 544. The same three turns with one image reported 0, 0 and 0 by default. With `--enable-vlm-prefix-cache`, turn 2 reported 928 of 942. Turn 3 reported 0: a multimodal hit must cover the whole stored entry (#124), and with APC on the store floored every match to a 16-token block (944 of a 955-token entry here), so the hit was declined. Since #3909 a request that extends a whole stored entry also has the entry's partial last APC block verified against the stored block-hash chain, and the store then reports the whole entry; a request whose tokens differ inside that last block keeps the floored match. The same three image turns now report 0, 928 and 955 cached tokens, and with `MLXCEL_SDPA_DETERMINISTIC=1` all three replies equal a `--no-cache-prompt` run of the same messages. Text requests get the same whole-entry match, which changes where a dense-KV hit splits the prompt: with `--decode-storage-backend dense` and the deterministic switch, the three text turns adopted 0, 182 and 244 tokens (0, 176 and 224 before). Turns 1 and 3 equal the cold run. Turn 2 leaves it at completion token 31, a near-tie of the partition class described above: ` in` (-0.8125) over `,` (-0.875) warm, and the same two tokens reversed cold. A cold run with `--prefill-chunk-size 182`, which splits the prompt where the hit did (`prefill[0..182)+prefill[182..197)`), reproduces the warm reply byte for byte. The paged backend floors adoption to its 32-token pool blocks, so its adopted lengths for text requests do not change.

A family whose snapshot cannot drop its last token (a recurrent hybrid such as Nemotron-H, or a sliding-window family whose ring has wrapped, such as Mellum past its 1,024-token window) prefills an exact replay of a stored prompt cold, because a hit has to leave the last prompt token for the prefill to produce a logit. The server logs this once per process at INFO. A request that extends a stored prompt, such as the next turn of a conversation or a raw completion continued with new text, still reuses it.

### Speculative decoding under continuous batching

Supplying a drafter checkpoint (`--draft-model` on `mlxcel serve`,
`--model-draft` on `mlxcel-server`; the spellings are cross-aliased) turns on
server-side speculative decoding. The kind is auto-detected from the drafter's
`config.json` (`--draft-kind mtp|dflash` overrides), and the draft block size
K is resolved at startup (`--draft-block-size` and its two environment
spellings override it): a width the drafter checkpoint declares for itself
wins first, then a measured default for the running compute capability and the
target's quantization mode (issue #1797; a DFlash drafter against an
affine-quantized target on GB10 resolves to 4), then the flat per-kind
constant, 4 for MTP and 16 for DFlash. The resolved width and which of those
produced it are logged at startup on the `speculative=` line.

No speculative burst runs while the scheduler enforces a shared KV budget, which `--kv-unified` with a bounded context sets (the default when `--ctx-size` is given with auto `--parallel`). The burst's prefill and verify rounds append KV outside the scheduler's shared-budget accounting, so every request decodes classically there, B=1 MTP and DFlash included, even when startup logs `Speculative decoding active` and the adaptive policy holds an Enable verdict. The server logs the first such decline once at INFO (`speculative burst declined: a shared KV budget is set`, #4036). `--no-kv-unified` gives split per-slot windows, under which the burst runs.

Whether the singleton (B=1) speculative burst actually runs is decided by an
adaptive policy (issues #333/#736), not by the flag alone. The first 4
qualifying requests of each (target, drafter, hardware, K) pairing are
profiled with speculation forced on; each profiled burst also runs 2
classic-step probe rounds (drafterless single-token verifies that emit real
greedy tokens), so the policy can compare the measured speculative round cost
against the measured classic step time and settle to Enable, Decline, or the
static per-hardware default when the estimate is ambiguous. The verdict is
persisted under `${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/mtp-policy/` and
logged at settle time (`adaptive MTP policy: settled verdict ... est_speedup=...
[measured]`), so a restart skips profiling. Changing K re-profiles. Because
the decision is measured, the same binary enables a pairing where the
speculative round pays for itself (Gemma 4 12B + assistant: 1.90x to 3.14x on
M5 Max depending on how predictable the output is,
~1.5x on GB10 with the multirow qmv verify) and declines it where it does not
(the same pairing on M1 Ultra, or on CUDA with `MLXCEL_QMV_MULTIROW=0`).

`GET /v1/internal/mtp-policy` reports the current pairing's state through a
versioned, supported interface: whether the verdict has settled and which way,
how many qualifying samples a profiling window still needs, and why no policy
is running when there is none. A host application should read it there rather
than parsing the hint files, which are a private on-disk format. See
[Adaptive MTP policy API](mtp-policy-api.md).

Scheduling: for non-batchable targets (the 12B Unified family) an enabled B=1
burst equals their inherent single-slot serialization. For batch-capable
targets, the B=1 MTP arm is served tick-cooperatively by default (issue #734):
the request runs one speculative round per scheduler tick, alternating with
the classic decode/prefill actions, so concurrent classic-decode rows advance
between rounds instead of stalling for the whole request. This bounds the
head-of-line stall a speculative request imposes on concurrent rows to about
one round; the scheduler logs it as the max single-tick `burst_wall_ms` at
finalize (on the validation pairing this dropped a multi-second whole-burst
stall to about one round of steady-state occupancy, roughly 23x faster
time-to-first-token for the concurrent classic rows). The interleaving is not
free: on the validation pairing the strict alternation cost roughly 27% of
the combined two-request aggregate decode throughput, so
`MLXCEL_MTP_TICK_SLICE=0` restores the legacy run-to-completion burst for
deployments that serve speculative requests without concurrent classic traffic
and want raw speculative throughput. The legacy burst checks the same
block-vs-chain exactness gate the slice start does (#4228), so a pairing the
probe declines serves classic decode under either setting. DFlash B=1 and every B>1 batched burst
still run to completion inside one tick regardless of the flag. Concurrent
speculative requests that share a prompt length, `max_tokens`, and sampling
config can instead run as one B>1 batched burst (a Muse Glimmer DFlash window
needs only the same sampling config and no prompt longer than both 4096
tokens and the head's, #4260), but that path is experimental
and stays behind `MLXCEL_ENABLE_MTP_BATCH` (plus
`MLXCEL_ENABLE_MTP_BATCH_RAGGED` for mixed prompt lengths) for MTP. Queued
speculative-eligible requests reach the burst under the default
`--max-batch-prefill` (issue #2442): while no classic rows are decoding, a
head the burst would serve skips the classic batched prefill (with classic
rows active, queued rows keep the batched prefill so a run-to-completion burst
per tick cannot hold their decode off), so equal-length queued DFlash requests
run as one batched DFlash window on a target that runs batched (Qwen 3.5, and Muse Glimmer since issue #4132, whose rows may also differ in prompt length and `max_tokens` since issue #4260 and whose head takes the burst path whenever a window would engage even if its B = 1 burst would not), and a head the
burst would only decline keeps the batched prefill. That window is not bitwise
identical to the same requests served one at a time on Qwen 3.5: the leading
dimension of the verify block changes which quantized-projection and SDPA
kernels run, so a row can pick a different token where two candidates are within
about a quarter logit. The parity gate admits a first mismatch only inside a
calibrated 1.0-logit near-tie margin, and a four-identical-prompts control
shows the divergence is in the batched verify forward rather than the accept
policy (#2851). The round then commits each row's own accept count (#2442):
the attention KV caches are compacted to per-row contiguous valid prefixes,
queries and keys rotate at each row's logical positions with the row's stale
gap masked, and each GDN layer replays its state over that row's accepted
prefix. A row that has ended follows the live row that is furthest along (#4403),
so it does not pull ahead and lengthen the cache the others attend over.
`MLXCEL_DFLASH_PER_ROW_ACCEPTS=0` restores the uniform clamp, which a
quantized or paged KV cache also selects automatically. On an M3 Ultra the
per-row arm measured 1.397x the clamp's B = 4 aggregate throughput (committed
accepts 1.036 against 0.323 per row-round); the drafter's context is still a
shared rectangular prefix, so the walk itself is lower than the clamp arm's,
and per-row drafter context is a follow-up. On the Gemma 4
geometries whose MTP verify runs row by row (the 31B everywhere, the 12B on
CUDA) the batched burst is decode-exact since issue #2190: each row is
prefilled and verified through the B=1 calls and only the cache write is
batched. It runs on CUDA for windows of up to 4 rows short enough that the
sliding cache never compacts under a lagging row, and declines to classic
decode otherwise; see
[the GB10 record](benchmark_results/versions/v0.8.0.md#gemma4-mtp-batched-gb10-2026-10-07).

A row-wise Gemma 4 window needs two sets of conditions. The first decides
whether queued rows are grouped at all. A row that misses one is left out of
the window and runs on its own (as a B=1 burst or classic decode), with no
warning:

- `MLXCEL_ENABLE_MTP_BATCH` is set. Without it a grouped window is declined
  with an INFO line that names the variable.
- No tick-cooperative MTP slice is active or backlogged. The slice slot is
  taken before a window is assembled, so set `MLXCEL_MTP_TICK_SLICE=0` to keep
  B=1 requests from holding it.
- The rows are in the queue together and share prompt length, `max_tokens`,
  sampling config, LoRA adapter scales and priority lane. Equal prompt length
  is dropped when `MLXCEL_ENABLE_MTP_BATCH_RAGGED` is also set.
- Each row qualifies for a speculative burst (no media input, structured output
  or mirostat-style sampler), adopted no prompt-cache prefix, and requests no
  logprobs.

The second set is checked on the assembled window. Missing one sends the whole
window to classic decode, and the first decline for each reason is logged at
WARN with the window facts (`MTP batched dispatch declined for a row-wise
Gemma 4 target`; repeats are DEBUG):

- The host is CUDA. The row-wise batched win was measured there only, so Metal
  and ROCm decline.
- At most 4 rows, and every layer cache is dense FP16 (no quantized or paged
  KV).
- Every prompt fits the target's sliding window.
- `max_prompt_len + block_size * (max_tokens + 1)` stays within the sliding
  window plus the MTP rollback buffer (`clamp(block_size * 8, 32, 128)`). With
  a 1024-token window and block size 4 that is 1056, so a 192-token prompt
  leaves room for `max_tokens` up to 215. A request that omits `max_tokens`
  inherits the server default, which for the default `--n-predict -1` is the
  whole per-slot context window, so set `max_tokens` explicitly: a
  default-budget request does not fit unless the context itself is that small.

A tick-cooperative slice spans the request's whole generation, so the single
speculative slot would otherwise be held for that entire time. Since issue
#746 the slot rotates across concurrent speculative requests instead of
serving only the first one: while a slice is in flight, up to 2 further
tick-slice-eligible requests are parked in a grant backlog (any beyond that
cap fall back to classic decode, the pre-#746 behavior), and once the active
request has run `MLXCEL_MTP_SLICE_GRANT_ROUNDS` slices (default 8, slice 0
included) with the backlog non-empty, it is parked at the next round boundary
and the slot is granted to the next request, priority lane first and FIFO
within a lane, with an anti-starvation floor: an entry passed over by 2 grant
decisions becomes overdue and must be granted next regardless of lane, so a
sustained stream of higher-priority arrivals (priorities are client-assignable
via the `X-Priority` header) can delay a lower-priority request only by a
bounded number of grants, never stall its stream outright. The backlog cap
applies at admission; a park transiently holds cap + 1 backlog entries until
the next promotion, so total live speculative sessions (the active request
plus parked and waiting ones, each holding its per-sequence KV) peak at 3.
A parked request resumes from its saved session state on its
next grant, with the worker's one drafter handle handed over through the same
return/take plumbing the end of a request uses (safe because the MTP
assistant drafter's reset is a no-op and every round re-arms the drafter from
the session's own stored verify output), so the token streams are
byte-identical to uncontended runs. The budget binds only under contention:
a single speculative request never rotates and behaves exactly as under
#734. `MLXCEL_MTP_SLICE_GRANT_ROUNDS=0` disables rotation and restores the
whole-generation hold, including the classic fallback for every concurrent
speculative request.

A finished speculative request donates its state to the prompt cache under the tokens that state holds (#3794); a token the thinking budget or a `reasoning_end` request replaced is not one of them (#4453, described with the speculative chat snapshots above). Whether the last committed token of a burst was forwarded depends on the verify rollback and the finish reason, so both burst arms read the sequence's attention offset before releasing it and key the entry by the prompt plus the committed tokens up to that offset. A state exactly one position past the committed tail (an EOS drafted and forwarded inside the last verify block) still donates under the whole tail on a detached-KV family, because adoption truncates the KV to the matched length; a snapshot family declines it, as it does an offset below the prompt or further past the tail (whose extra rows could hold a rejected draft), and the decline is counted as `state_offset_mismatch` in `GET /v1/cache/stats` and `mlxcel_prompt_cache_reject_total`. A pool entry that holds no state at all keeps the whole-tail key. A family that keeps placeholder caches in the pool while its burst state lives elsewhere (`glm4_moe_lite`'s MTP slot), and the batched burst arm, whose adapters own their caches, read offset 0 there, so their donations are declined and counted rather than stored under a key the state does not back. Before this, a burst whose last committed token was not forwarded was keyed one token past its state, which the `qwen4_exp` snapshot capture refused (so those finishes stored nothing) and which a dense-KV family stored as an entry claiming a token it did not hold. On `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` with the head drafting (`MLXCEL_ENABLE_MTP_B1=1` on M1), three chained 64-token raw completions stored 79 of 79, 146 of 147 and 213 of 214 tokens, the second request adopted 79 and the third 146, and the third request's 64 tokens matched a cold run of it. On `mlx-community/gemma-4-12b-it-4bit` with its assistant drafter the same chain ended on an EOS whose state ran one position past its 106 committed tokens, and that entry is stored.

Operator controls, all env-level (see
[environment-variables.md](environment-variables.md)): `MLXCEL_ENABLE_MTP_B1`
pins the B=1 decision in either direction and suppresses profiling,
`MLXCEL_MTP_ADAPTIVE=0` disables the adaptive policy in favor of the static
per-hardware gates, `MLXCEL_MTP_SLICE_GRANT_ROUNDS` sizes (or disables) the
speculative-slot grant rotation, and `MLXCEL_QMV_MULTIROW=0` restores the
stock per-row CUDA quantized-matmul kernel under the verify.

On CUDA, the same draft/verify shape diversity (multiplied by batch size and
sequence-length bucket) is also what drives MLX's own captured-graph-cache
LRU hardest; mlxcel raises `MLX_CUDA_GRAPH_CACHE_SIZE` to 2000 at startup by
default so a long-lived server does not hit MLX's fatal `Cache thrashing`
abort at its own 400 default (issue #818, `MLX_CUDA_GRAPH_CACHE_SIZE` in
[environment-variables.md](environment-variables.md)).

### Prompt lookup under continuous batching

`--draft-kind prompt-lookup` (on `mlxcel serve` and `mlxcel-server`, with no
drafter checkpoint; a `--draft-model` with it fails startup) offers n-gram
prompt-lookup speculation per request inside the batch scheduler (#2255). It
pays off on replies that copy the prompt (edits, reformatting, quoting). At
prefill completion an eligible request gets a `PromptLookupDrafter`;
`--draft-block-size` sets the largest proposal (default 7) and the backend draft policy is `gated` on CUDA, `graded` elsewhere. The
startup summary includes `max_draft`, `policy`, `max_batch`,
`min_tokens_per_round`, `shadow_confirm_tokens`, and
`plain_rounds_before_pipeline`.

The CUDA server opts into a break-even governor (#2264): after two drafted
rounds, an EMA (weight 0.5) below four emitted tokens per verify round
(accepted proposals plus the bonus), with the latest round also below that
floor, pauses the row. One zero-accept round is exempt if its preceding
accepted-token EMA meets the floor. This grace never extends beyond the first
consecutive low-yield round; pausing still requires the emitted-token EMA to
be below the floor. This preserves isolated misses after strong copy evidence while
partially accepted, unprofitable rounds pause without that grace. It is a
heuristic measured on the workloads in the benchmark report, not a guarantee
for arbitrary prose. A round that already meets the floor can repay startup
EMA debt without pausing. The floor is capped at
`max_draft + 1` for explicitly narrower blocks, so full acceptance keeps
drafting. Paused rows immediately
permit pipelining and continue shadow lookups; seven consecutive proposed
tokens must come true before verification resumes with fresh evidence.
Ordinary proposal-free asks re-prime after the first ask instead of the CLI's
three. Each row keeps its own evidence even at concurrency two; a proposing
peer still makes the shared tick synchronous. The CLI defaults and the graded
policy remain unchanged. The [GB10 break-even report](benchmark_results/versions/v0.8.0.md#server-prompt-lookup-break-even-gb10-2026-10-11) records the final passing matrix: chat −0.275%, short-copy +149–159%, and long-copy 1.52–2.82×. These measurements cover Qwen3-1.7B 4-bit on GB10; the boundary-miss heuristic is not a guarantee for other workloads.

Each decode tick asks the eligible rows for a proposal. A row that proposes
runs one verify round on its own (the round `mlxcel generate --prompt-lookup`
runs), and every other row takes the regular batched step, so concurrent
requests keep getting a token every tick; there is no run-to-completion burst.
Under a paged block budget (`--kv-cache-budget`) a round runs only when the
free blocks cover its whole block plus the next token of every row still to run
in the tick; otherwise the row decodes one plain token that tick.
Ticks where nobody proposes stay on the lookahead pipeline. A proposal found
while a step is in flight commits that step without submitting the next one,
and the following tick verifies synchronously, so the switch costs no forward;
the pipeline resumes once the drafters report a run of rounds without
proposals.

Each proposing row costs one extra forward per tick, so verify rounds run only
while the active decode batch has at most `--prompt-lookup-max-batch` rows
(default 2; at a gate of 8 one chat-template workload lost 13 % at concurrency
4 on GB10). Above that every row decodes plainly, its drafter records no miss,
and it resumes when the batch shrinks. On paged storage a sequence stops
verifying once total context passes 4608 tokens. The original 4096-target
benchmark actually tokenizes to 4099–4102 prompt tokens; with its 256-token
continuation it needs up to 4358 positions. A separate admission diagnostic
found that the old 4096 cutoff suppressed every proposal in that workload.
The 4608 cap is the smallest 512-token boundary covering that envelope; it
keeps 8192-token contexts excluded, where gathered verification previously
lost performance (0.62x on a 59% acceptance prompt). This boundary rationale
does not establish the new configuration's performance; the full same-build
acceptance run is required. See the [context diagnostic](https://github.com/lablup/mlxcel/blob/2dc8ed47b30dc204d892328098e8cc34ec02ddc1/docs/benchmark_results/data/server-prompt-lookup-break-even-gb10-2026-10-11/context-diagnostic.md).
Dense storage has no such limit.

Before the break-even governor, the flag gained on output that copied its
prompt (+53 to +67 % at B=1 on GB10
for a repeat-the-paragraph prompt, up to 2.8x with a long document in front)
but cost 3.5 % on chat whose reply copied little (25 to 45 % of proposed
tokens accepted), because each proposal also ends the lookahead for a tick.
Turn it on for workloads that quote or edit their input. Measurements:
[`docs/benchmark_results/versions/v0.8.0.md#server-prompt-lookup-gb10-2026-10-11`](benchmark_results/versions/v0.8.0.md#server-prompt-lookup-gb10-2026-10-11);
the server break-even governor addresses these low-yield rounds (#2264). Verify rounds also stay off under a unified KV
budget (`--kv-unified`). Requests with images, audio or video, structured
output, per-token logprobs, mirostat, adaptive-p or the extended sampler chain
(dynamic temperature, `min_keep`), and models whose state a cache trim cannot
roll back (recurrent, hybrid and model-owned families), decode plainly; a
`debug` log names the reason. A finished request reports its verify rounds in
the `timings` block with `draft_kind: "prompt-lookup"` (see
[speculative-acceptance.md](speculative-acceptance.md)). `--spec-type none` turns prompt lookup off like any other drafter.

The first eligible prefill, normally the server's startup warmup request, runs
one verify forward at every block width (2 through `--draft-block-size` + 1)
and unwinds each, as `mlxcel generate --prompt-lookup` does before it decodes,
so the first requests do not pay each width's first-use kernel cost
mid-decode.

### A full model as the drafter under continuous batching

`--draft-model <ordinary model>` (auto-detected: a directory with no
DFlash-family marker and no MTP `model_type`; or `--draft-kind full-model`,
which b10621's `--spec-type draft-simple` maps onto) serves an ordinary smaller
checkpoint as a token-only drafter on the same per-row tick as prompt lookup
(#2757). The worker loads the drafter next to the target at startup, so a
checkpoint that cannot load, or a target or drafter whose state a trim cannot
roll back (#2495), fails startup rather than decoding plainly: chat routes
report the worker as unavailable and `/health` never turns ready. The startup
log reports the resident memory after the load. An eligible request gets a
`DraftModelState` at prefill completion that records its prompt and holds no
draft KV. Once gated in it catches the draft model up on the prompt, one chunk
per tick, and every round after that costs `--draft-block-size` (default 4, at most 64; a larger value is refused at startup) draft
forwards plus one verify forward on the target; a rejected block is trimmed from
both. The drafter proposes its argmax
and the target's own draw decides every position, so a sampled stream keeps the
target's distribution. Temperature 0 follows the target's greedy choice at the
token-only loop's bar, which is not byte-identity with plain decode: see
[`docs/speculative-acceptance.md`](speculative-acceptance.md#offline-routing). On Qwen4-Exp the exactness probe decides first, for this drafter and for prompt lookup: a declined pairing loads no drafter and serves classic decode with a startup warning (#4426).

**Batch widths.** Each row drafts and rolls back on its own caches, so no batched
drafter is needed, but verification is per row and serial, not batched.
`--prompt-lookup-max-batch` (default 2) decides how many concurrent rows verify. On a tick
with more active rows than that, every row takes the plain batched step and gets
no speculation at all, and resumes when the batch shrinks. So with the default
a server at a steady B = 4 runs plain decode with the drafter loaded and idle.
The flag can be raised to verify at wider batches; each extra row then adds its
draft forwards and verify forward to every tick, which cost 35 to 68 percent of
throughput at B = 4 and B = 8 in the measurement below. Rows above the gate hold no
draft KV until they are first asked. Verify rounds also stay off under
`--kv-unified`, and the drafter stays loaded there.

**Catch-up.** A gated-in row that owes the draft model more than a steady tail
(its prompt at first, or the tokens it missed while gated out) proposes nothing
and decodes plainly while it catches up, and it proposes once it has caught up.
A tick feeds at most one catch-up chunk, to the first row in the batch that owes
one, whatever `--prompt-lookup-max-batch` is, so catching up costs live rows one
chunk of draft forward per tick. Other rows that owe wait their turn and decode
plainly. The chunk is the server's prefill chunk (`--prefill-chunk-size`, by
default 2048 alone and 512 with other rows decoding), and `0`, which disables
chunking for the target's prefill, takes those defaults here, since the draft has
no prompt cache and a forward of the whole tail could not be interrupted. A row
does not catch up unless its budget repays it: `max_tokens` left, capped by the
context bound, must cover `ticks * (--draft-block-size + 2)`, one plain token and
one full round per catch-up tick, so a request with a short budget decodes
plainly and pays no draft forward at all. A row cancelled during catch-up feeds
nothing further and leaves as any cancelled row does.

Not served by this drafter, with the reason: `--no-batch` (the legacy sequential
worker has no speculative dispatch and warns at startup); disaggregated
`--node-role` rows adopted through a KV handoff (they carry no prefill for the
drafter to record and decode plainly); requests with images, audio, video,
structured output, logprobs or an extended sampler chain (eligibility is prompt
lookup's, decoded plainly with a `debug` log). A vocabulary larger than the
target's, or one either config leaves undeclared, is refused at startup, since a
proposal past the target's embedding table cannot be verified and an undeclared
pair cannot be checked. A row whose context passes `--max-kv-size` stops drafting
and decodes plainly, since the draft caches have no `--context-shift` path. In
router mode (`--models-dir`) each model's worker loads its own copy of the
drafter. A finished request reports `draft_kind: "full-model"` in `timings`.

**No speedup has been measured.** This drafter keeps the capability on the
engine; do not expect it to raise throughput. On an idle M1 Ultra (Metal, 256
tokens, temperature 0) Qwen3-8B 4-bit with a 0.6B 4-bit drafter fell from 93.5 to
56.1 tok/s at B = 1, and Llama 3.1 8B bf16 with a 1B 4-bit drafter held at 40.3.
Acceptance was 0.58 to 0.80, so a high acceptance rate did not repay the draft
forwards. Llama's 34.1 against 25.8 at B = 2 is not counted as a gain, because
plain B = 2 on that checkpoint is unexplainedly slower than plain B = 1. The full
tables and the catch-up cost are in the pull request for #2757.

## Disaggregated serving

Prefill is compute-bound and decode is memory-bound, so a deployment can run them
on separate processes (or machines) with a router in front. `--node-role`
selects the role:

- **`prefill`**: runs prompt prefill, samples the first token, and hands the
  sequence's KV cache off to a decode node over TCP.
- **`decode`**: receives the KV handoff, continues autoregressive decode, and
  returns the continuation.
- **`router`**: a model-free HTTP front (it loads only a tokenizer and chat
  template, not model weights). It tokenizes the client request, routes it to a
  prefill node, and merges the prefill node's first token with the decode node's
  continuation into one SSE stream back to the client.
- **absent (hybrid)**: single-node serving, byte-identical to a server started
  with no distributed flags.

Request flow (topology A): client HTTP request -> router -> prefill node (TCP)
-> decode node (TCP) -> router merges the two halves -> client SSE.

Networking flags:

| Flag | Role | Purpose |
|------|------|---------|
| `--serving-bind <addr>` | prefill, decode, router | This node's own role-transport listener (`host:port`). |
| `--decode-peers <addr,...>` | prefill, router | On a router, the decode pool it balances and the only decode addresses it accepts result frames from; on a prefill node, the static fallback used only when the router does not pick a decode target for a request. |
| `--prefill-peers <addr,...>` | decode, router | On a router, the prefill pool it balances and the only prefill addresses it accepts result frames from; on a decode node, the prefill node(s) it accepts handoffs from. |

On a router, each peer entry must be the address the node connects from: its `--serving-bind` address, with an unspecified bind IP (`0.0.0.0`, `::`) replaced by the IP the router sees the connection come from. A result frame from any other authenticated address is dropped with a `router: dropping result frame` warning and the request fails with the handoff timeout (see `docs/distributed.md`). The router itself may bind `0.0.0.0` or `[::]` when every decode node reaches it under the IP that the prefill node sees ([when a concrete IP is needed](distributed.md#security-and-trust-model)).

### Multi-node routing, load balancing, and failover

With more than one prefill or decode node, the router balances both pools
(issue #201). For each request it picks a prefill node and, independently, a
decode node, both round-robin across the nodes the registry currently considers
online (the router has no live per-node load telemetry, so round-robin is the
strategy that actually spreads load). The chosen decode node travels to the
prefill node in the request frame's `decode_target` field, so the prefill node
hands the KV cache to the router-balanced decode node rather than to its own
`--decode-peers` config. Upgrade routers, prefill nodes and decode nodes
together, mixed versions are not supported (see
[distributed inference](distributed.md)).

As opt-in defense-in-depth (issue #389), a prefill node can validate the
router-chosen `decode_target` against an allowlist before connecting. The
allowlist source is the dedicated `MLXCEL_DECODE_ALLOWLIST` environment variable,
a comma-separated list of numeric `IP:port` values (parsed as `SocketAddr`) set to the full pool of router-selectable decode nodes (the shared cluster config); hostname:port entries are not resolved and are skipped with a warning. It is independent of `--decode-peers`,
which stays the static handoff fallback only, so enabling the allowlist does not
constrain router balancing. When `MLXCEL_DECODE_ALLOWLIST` is unset the prefill
stays permissive and logs a warning rather than rejecting, so balancing is never
silently broken; see [`docs/distributed.md`](distributed.md) for the security
rationale.

The router tracks node health and fails over without wedging:

- A transport error when sending a request to a prefill node marks that node
  unreachable, re-routes its in-flight requests, and retries the request on a
  healthy node. When no prefill node is left, the request fails cleanly with an
  error rather than hanging. A pooled connection to a node that has since exited
  counts as such an error: before reusing an idle connection the transport
  checks, without consuming any bytes, whether the peer closed it, and opens a
  fresh connection instead, so the refused connect drives the failover rather
  than a frame written into a dead socket (issue #2695). The router's transport
  uses the pool's router profile (`PoolConfig::router()`: 2 reconnect attempts
  from a 50 ms base delay, a 2 s connect timeout) instead of the default 5
  attempts from 100 ms, so a refused connect fails over within about 150 ms
  of backoff rather than after 3 s (issue #2712). A node that dies after
  accepting a request still costs that request the full handoff timeout.
- A background health monitor TCP-probes every peer's serving address, once
  when the router starts and then every 3 s (2 s connect timeout). A node that
  stops accepting connections is marked unreachable (so routing skips it,
  including a dead decode node the router never sends to directly), and a node
  that starts accepting again is restored to online.
- Admission control runs before every dispatch: when the prefill queue is full
  or no prefill node is available, the router returns HTTP 503 instead of
  attempting a dispatch that cannot succeed. When no prefill node is available
  and at least one prefill node is marked unreachable, the router first re-probes
  the nodes marked unreachable
  with a 500 ms connect timeout, restores any that accept, and admits the
  request if one did (issue #2763). The re-probe is single-flight and runs at
  most once per 250 ms router-wide: concurrent requests wait for the running
  one and reuse its result, so a pool that is really down costs at most one
  500 ms probe timeout per 250 ms window (a refused connect returns at once, a
  host that silently drops packets takes the full timeout). A full queue is
  refused without probing.

`GET /router/stats` reports the per-node dispatch counts for both pools, the
registered nodes with their current health status, and the routing-metrics
snapshot, so an operator can confirm the spread and see which nodes are down.

The handoff transfers the paged block contents (not just metadata) over the
transport, so the decode node reconstructs the exact KV the prefill node built;
see `src/distributed/kv_cache_serde/`. The disaggregated output is byte-identical
to a single-node run, verified end to end by `tests/disaggregated_router_e2e.rs`
(three real processes) and at the cache level by `tests/paged_handoff_parity.rs`.

Implementation entry points: `src/server/router_front.rs` (the router front),
`src/distributed/disaggregated/{coordinator,handoff_impl,serving_protocol}.rs`
(the role loops and wire protocol), and `src/server/batch/` (the scheduler
serving-role entries).

### Example: three processes on localhost

Every role process needs the shared cluster secret (issue #2655; see
[cluster authentication](distributed.md#cluster-authentication) for the
precedence of `--cluster-secret-file`, `MLXCEL_CLUSTER_SECRET_FILE`,
`MLXCEL_CLUSTER_SECRET`, and the cluster TOML). A role started without one
exits at startup naming every source.

```bash
# One secret, shared by all three processes (copy it to every host in a
# multi-host deployment).
openssl rand -hex 32 > cluster.secret && chmod 600 cluster.secret

# Decode node: receives KV handoffs on :8304.
mlxcel-server -m models/<ckpt> --port 8302 \
    --parallel 2 --max-batch-size 2 --decode-storage-backend paged \
    --node-role decode --serving-bind 127.0.0.1:8304 \
    --cluster-secret-file cluster.secret

# Prefill node: prefills, hands off to the decode node.
mlxcel-server -m models/<ckpt> --port 8301 \
    --parallel 2 --max-batch-size 2 --decode-storage-backend paged \
    --node-role prefill --serving-bind 127.0.0.1:8305 \
    --decode-peers 127.0.0.1:8304 \
    --cluster-secret-file cluster.secret

# Router: model-free HTTP front on :8300.
mlxcel-server -m models/<ckpt> --port 8300 \
    --node-role router --serving-bind 127.0.0.1:8306 \
    --prefill-peers 127.0.0.1:8305 --decode-peers 127.0.0.1:8304 \
    --cluster-secret-file cluster.secret

# Client talks only to the router.
curl http://127.0.0.1:8300/v1/chat/completions \
    -H 'content-type: application/json' \
    -d '{"model":"m","messages":[{"role":"user","content":"What is 2 + 2?"}],"stream":true,"temperature":0}'
```

### Scope and limitations

- Pool-backed Fp16 families only (the dense-natural backends such as qwen3 and
  llama3). Model-owned-state families, recurrent/hybrid SSM models and
  Baichuan-M1 (conv state outside the KV slice, #2567) are
  excluded from the paged handoff; the exact-prefix snapshot cache described
  above is a single-node prompt-cache optimization and is not serialized across
  disaggregated prefill/decode roles.
- The KV of one prompt may take up to 16 GiB and has 55 seconds to reach the
  decode node, so the link speed bounds the prompt length too. KV above 256 MiB,
  about 2,300 tokens on Qwen3 0.6B, is sent in parts and needs a decode node of
  the same release or later (issue #4304). See
  [handoff size limits](distributed.md#handoff-size-limits).
- Text-only. The router serves `POST /v1/chat/completions` and `POST /v1/completions`; multimodal requests are rejected.
- On `/v1/completions`, three option groups are rejected with HTTP 400 because the disaggregated wire protocol does not carry the data they require: `logprobs`, any `response_format` other than `{"type": "text"}`, and explicit reasoning/thinking budgets. Requests without those fields work normally, and so does `response_format: {"type": "text"}`, which requests no constraint. The same `response_format` rule applies on `/v1/chat/completions`.
- A forced `tool_choice` (`"required"` or a named function, #1319) is accepted on `/v1/chat/completions` rather than rejected the way `response_format` is: the router still narrows the declared tools and injects the same prompt instruction the single-node path uses, but the disaggregated wire protocol cannot carry a compiled grammar constraint to the decode node, so the call is enforced through the prompt only and is logged once at `warn`. Combining a forced `tool_choice` with a `response_format` schema on the same request still 400s, matching single-node.
- `stop` sequences are not forwarded to the worker nodes by the router. This is a pre-existing limitation shared with the chat path.
- `completion_tokens` in the usage block uses the worker's authoritative generated-token count carried over the disaggregated wire protocol (issue #387), so it is exact for both byte-level BPE tokenizers (Qwen, Llama) and byte-fallback tokenizers (Gemma `<0xXX>` byte sequences), and `finish_reason` matches single-node. All nodes must run the same version (see [disaggregated serving](distributed.md)).
- `/v1/chat/completions` reports the same `usage` shape as `/v1/completions` (`prompt_tokens`, `completion_tokens`, `total_tokens`): the non-streaming response always carries it, and the streaming response sends it as a trailing chunk with empty `choices` when the request sets `stream_options.include_usage`, matching single-node (issue #398).
- On both routes, `usage.prompt_tokens_details` follows the single-node rule, applied to the worker that served the request: present when that prefill node has its prompt cache enabled (the default) and absent when it is disabled. The prefill node reports its setting on the first-token result frame (issues #2695, #2715). Its `cached_tokens` is always `0`, which is exact: the handoff prefill does not use a prompt cache.
- The non-streaming `/v1/chat/completions` reply is shaped with the same helper as the single-node no-tools reply, so `content` and `reasoning_content` match single node byte for byte (issue #2715). Since #4082 that helper is the stream's filter run over the whole reply, so the non-streamed `content` also matches the concatenated stream: a SentencePiece leading space is trimmed on both, where the streamed deltas used to keep it.
- Decode nodes stop on the checkpoint's configured EOS (`config.json`) as well as the model's built-in EOS ids, like single node, so a checkpoint whose EOS only `config.json` declares (MiniCPM-2B in llama format) stops at `</s>` instead of running to `max_tokens` (issue #2695).
- The router stream filter suppresses model-specific structural markers (`<think>`, tool-call delimiters) and routes thinking content to `reasoning_content` plus the default identical `reasoning` alias, matching the single-node Chat Completions path; `--reasoning-alias-field none` suppresses the duplicate. Tool-call parsing is not yet supported on the router path: only `content` and the configured reasoning fields are emitted.
- Co-locating the roles on one machine adds transport hops without the scaling
  benefit of separate prefill and decode hardware, so a single-machine setup is
  for validation. The throughput case for disaggregation is separate prefill and
  decode pools under load.

### Mixed full/sliding cache families

Ministral 3, ExaOne 4, Mellum, Laguna, Flint, and Step 3.5 keep separate model-owned
caches for each sequence. Their single-token decode shares projections, norms,
feed-forward blocks and the LM head across rows; attention uses each row's own
KV history and position. Step 3.7 VLM delegates text decode and embedding-prefill
sequence ownership to Step 3.5. These families no longer clamp `--parallel` to 1.
They disable padded prefill because their rotating caches do not implement pad
trimming. Laguna's independent DFlash caches are unchanged.
