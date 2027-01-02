# Block-diffusion generation

Four model families decode blocks of tokens instead of, or besides, one token
at a time. This page starts with DiffusionGemma; see
[Nemotron-Labs-Diffusion](#nemotron-labs-diffusion) and [MIR](#mir) for the
families that also decode autoregressively.

| Model | Modes | `"stream": true` | `"stream": true, "diffusing": true` |
|-------|-------|------------------|-------------------------------------|
| DiffusionGemma | block diffusion | committed blocks | previews |
| MIR, `--generation-mode diffusion` | block diffusion | committed blocks | previews |
| MIR, `--generation-mode linear_speculative` | self-speculation | verified tokens of each round | previews |
| MIR, `ar` (default) | autoregressive, batched | tokens | ignored |
| Nemotron-Labs-Diffusion, `diffusion` or `linear_speculative` | block diffusion, self-speculation | committed blocks, verified tokens | ignored |
| Nemotron-Labs-Diffusion, `ar` (default) | autoregressive, batched | tokens | ignored |
| LLaDA-2 MoE | block unmasking | committed blocks | ignored |

Where `diffusing` is ignored the stream is the ordinary append-only one. See
[Server mode](#server-mode) for the preview contract and
[Streaming with `curl`](#streaming-with-curl) for both forms.

## DiffusionGemma

DiffusionGemma (`google/diffusiongemma-26B-A4B-it`) is a text generation model
that uses block-diffusion rather than left-to-right autoregressive decoding. This
page explains the generation mechanism, the CLI flags that control it, measured
throughput, and current limitations.

## How it works

Autoregressive models predict one token at a time, each conditioned on all
previous tokens. DiffusionGemma decodes a *canvas* of tokens at once through
iterative denoising: the canvas starts as uniformly random token ids, and the
model refines the whole block each step until tokens reach stable, high-confidence
predictions and the step loop stops early or exhausts the step budget.

The generation loop works as follows. First, the prompt is encoded into a
read-only prefix stored in dense FP16 KV caches. Then, for each output block:

1. A canvas is initialized from random token ids (seeded by `--seed` for
   reproducibility) with length `min(max_canvas, max(remaining, min_canvas))`.
2. Up to `--max-denoising-steps` denoising steps run. Each step embeds the
   current canvas with a learned self-conditioning signal, attends bidirectionally
   within the canvas while attending causally to the prefix, and uses the sampler
   to accept new token predictions.
3. After each step the stable-and-confident early stop checks whether the canvas
   contents have been unchanged for `stability_threshold` consecutive steps. If
   so, the block is committed and the loop moves on.
4. The committed canvas is appended to the prefix and, if any output remains,
   the next canvas block begins.

### Samplers

Two per-step acceptance samplers are available via `--diffusion-sampler`:

- **`entropy-bound`** (default): For each canvas position, compute a per-token
  entropy. Sort positions by ascending entropy. Accept positions in that order
  until the running prefix sum of entropies exceeds `entropy_bound` (read from
  the checkpoint's `generation_config`). At least one position is always accepted.
  This reproduces the mlx-vlm reference `(cumsum - cummax) <= bound` rule.

- **`confidence-threshold`**: Accept all unrevealed positions where the top-1
  token probability exceeds `--diffusion-threshold` (default 0.9). If no
  position qualifies, the highest-confidence unrevealed position is accepted
  unconditionally so the loop always makes progress.

## CLI flags

All diffusion flags appear in the `mlxcel generate --help` output under the
`Diffusion Options` heading. Autoregressive models ignore the DiffusionGemma
flags; the flags of the [Nemotron-Labs-Diffusion](#nemotron-labs-diffusion)
and [MIR](#mir) decode modes are refused for every other model.

| Flag | Default | Notes |
|------|---------|-------|
| `--max-denoising-steps N` | checkpoint `generation_config` (typically 48) | Maximum denoising iterations per canvas block. Lower values trade quality for speed. MIR defaults to its block length, plus 2 with editing. |
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | Per-step token acceptance strategy. See above. |
| `--diffusion-threshold FLOAT` | `0.9` | Confidence threshold for `confidence-threshold` sampler. Also the threshold of MIR block diffusion. Nemotron-Labs-Diffusion takes its checkpoint's `default_diffusion_threshold` before the 0.9. |
| `--diffusion-min-canvas-length N` | `64` | Shortest canvas for the generation tail. Prevents tiny final blocks. |
| `--diffusion-max-canvas-length N` | model `canvas_length` (typically 256) | Cap on the per-block canvas length. |
| `--diffusion-full-canvas` | off | Always allocate the model's full `canvas_length` per block. |
| `--seed N` | unset (nondeterministic) | Seeds MLX's global RNG, which also controls canvas initialization. Two runs with the same seed and temperature 0 produce identical output. |
| `--generation-mode ar\|diffusion\|linear_speculative` | checkpoint `default_generation_mode` (`ar` when absent) | Nemotron-Labs-Diffusion and [MIR](#mir), whose default is `ar`. Other models refuse `diffusion` and `linear_speculative`. |
| `--diffusion-transfer-sampler NAME`, `--diffusion-min-threshold FLOAT`, `--diffusion-scaling-factor FLOAT`, `--diffusion-num-to-transfer N`, `--diffusion-max-transfer-per-step N`, `--ar-weight FLOAT` | checkpoint, then reference defaults | Nemotron-Labs-Diffusion block diffusion only; see [Samplers](#samplers). |
| `--diffusion-block-length 6\|8\|16\|32` | 16; for `linear_speculative` on Apple GPUs 8, or 6 when the checkpoint is quantized | MIR's `diffusion` and `linear_speculative` modes only; 6 is for `linear_speculative` only. |
| `--diffusion-edit-threshold FLOAT` | off | MIR block diffusion only; see [MIR](#mir). |
| `--diffusing`, `--diffusing-interval N` | off, `1` | Show the open block in the terminal; see [Watching the denoising in the terminal](#watching-the-denoising-in-the-terminal). |

### Watching the denoising in the terminal

`--diffusing` on `mlxcel generate`, and on `mlxcel run` with `-p`, redraws the
block being denoised in place after the final text. Characters that changed
since the last frame are underlined and colored; `NO_COLOR` keeps the underline
only. The answer and its token ids are the ones of a run without the flag.

```bash
mlxcel generate -m models/mir-11b-preview -p "Write a binary search in Python." \
  --generation-mode diffusion --diffusing
```

| Model | `--diffusing` in the terminal |
|-------|-------------------------------|
| DiffusionGemma | the canvas after each denoising step |
| MIR, `--generation-mode diffusion` | the block after each denoising step |
| MIR, `--generation-mode linear_speculative` | the draft of each round, then its verified tokens |
| MIR in `ar`, Nemotron-Labs-Diffusion, LLaDA-2 MoE, autoregressive models, interactive chat | a notice on stderr, then ordinary output |

- `--diffusing-interval N` updates the block every N denoising steps, or every
  N rounds of self-speculation, like the server option of the same name.
- At most about 30 frames per second are drawn. States in between are skipped,
  so a slow terminal does not slow generation.
- A block taller than the window shows the rows that fit. The rest appears once
  it is final. In a window of one row, or of fewer than 8 columns, only final
  text is printed.
- Control characters in the answer are shown as symbols such as `␛`, and tabs
  as spaces.
- Ctrl+C, SIGTERM and Ctrl+Z remove the open block and keep the final text;
  `fg` draws the block again. After `bg` only final text is printed, as without
  the flag.
- Where Ctrl+Z cannot stop the process, for example when it is the only process
  of an `ssh` or container session, it leaves one line break in the answer on
  the screen.
- Keys typed meanwhile are echoed by the terminal until the next frame.
- When stdout is not a terminal, or `TERM=dumb`, the output is the same as
  without the flag.

## Throughput

Per-step cost dominates throughput. The stable-and-confident early stop fires
earlier when the model converges quickly, so tokens/sec varies with prompt and
output difficulty.

Measured on M1 Ultra with `diffusiongemma-26B-A4B-it-4bit`:

- ~20 tok/s for short answers (64-token canvas, converging in about 12 of 48 steps)
- ~8 tok/s for longer outputs requiring most of the 48-step budget on a 256-token canvas

Per-step time on the same hardware: 254 ms/step for a 64-token canvas (103% of
the mlx-vlm Python reference at 261 ms/step) and 651 ms/step for a 256-token
canvas (96% of the reference at 626 ms/step).

Model load: 13.5 GiB resident (4-bit quantized checkpoint, M1 Ultra).

## Reproducibility

Canvas noise is the main source of nondeterminism. Pass `--seed N` to seed MLX's
global RNG before generation begins. Two runs with the same seed, same prompt, and
`--max-tokens` produce the same commit stream at temperature 0. The seed also
affects the autoregressive sampling path, so it is useful for both model families.

The environment variable `MLXCEL_DIFFUSION_DEBUG_CANVAS=1` replaces all random
canvas initialization with a fixed deterministic pattern. This is intended for
cross-implementation parity testing against the Python reference; output is not
useful for normal generation. See [Environment variables](environment-variables.md)
for details.

## Image input

Pass one or more `--image <path>` flags to include images in the prompt. The flag is repeatable for multi-image prompts.

```
mlxcel generate -m google/diffusiongemma-26B-A4B-it \
  --image photo.jpg \
  -p "Describe what you see." \
  --max-tokens 256 \
  --seed 42
```

Preprocessing reuses the Gemma 4 vision pipeline: images are resized and padded to 768x768, then projected into 256 soft tokens per image. Each image block receives bidirectional attention during prefill, matching the same overlay used by Gemma 4 Unified. The image tokens are inserted into the prompt sequence between the `boi` and `eoi` sentinel tokens.

Video and audio inputs are not supported and are rejected with a clear error message.

## Usage example

```
mlxcel generate -m google/diffusiongemma-26B-A4B-it \
  -p "Why is the sky blue?" \
  --max-tokens 256 \
  --seed 42
```

For a 4-bit quantized snapshot in the model store:

```
mlxcel generate -m diffusiongemma-26B-A4B-it-4bit \
  -p "Explain TCP vs UDP in one paragraph." \
  --max-tokens 512 \
  --diffusion-sampler entropy-bound \
  --max-denoising-steps 32
```

## Server mode

`mlxcel-server --model <diffusion-model>` (or `mlxcel serve -m <diffusion-model>`) loads the checkpoint and serves `/v1/chat/completions` and `/v1/completions`. Both streaming (SSE) and non-streaming responses are supported. Requests are served serially: DiffusionGemma cannot join the batch scheduler, so the server queues them in arrival order and processes one at a time. The pending request queue still honors `--max-queue-depth` and returns the same overloaded response as batched serving when full. That is the intended design, not a temporary limitation.

Serve-level flags that affect diffusion models:

| Flag | Default | Notes |
|------|---------|-------|
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | Per-step token acceptance strategy. |
| `--diffusion-threshold FLOAT` | `0.9` | Confidence threshold; validated to `[0, 1]` at startup. |
| `--max-denoising-steps N` | checkpoint default (typically 48) | Maximum denoising iterations per canvas block. |
| `--generation-mode`, `--diffusion-transfer-sampler`, `--diffusion-min-threshold`, `--diffusion-scaling-factor`, `--diffusion-num-to-transfer`, `--diffusion-max-transfer-per-step`, `--ar-weight` | checkpoint, then reference defaults | Nemotron-Labs-Diffusion only; see [its server section](#server). |
| `--diffusion-block-length`, `--diffusion-edit-threshold` | 16 (for `linear_speculative` on Apple GPUs 8, or 6 when the checkpoint is quantized), off | MIR only; see [MIR](#mir). |
| `--diffusing-interval N` | `1` | Emit a provisional snapshot every N denoising steps, or every N rounds of MIR's self-speculation (positive integers only). |

On both OpenAI endpoints, `max_denoising_steps` (positive integer),
`diffusion_sampler`, and `diffusion_threshold` may override the server defaults
for a single request. The server clamps the step count to its configured limit
(or the checkpoint default when no server limit is set).

With `"stream": true, "diffusing": true`, each SSE update replaces the previous
text rather than appending to it. On chat streams, replace both
`choices[0].delta.reasoning_content` and `choices[0].delta.content`; on raw
completions, replace `choices[0].text`. A chat preview always carries both
fields, an empty string for an empty one, while an append-only delta has text in
one of them. A provisional canvas can shrink or move text between reasoning and
answer. Identical previews are skipped. The chunk
with a non-null `finish_reason` carries the committed result, even if no
preview was due. Omit `diffusing` for ordinary append-only streaming;
non-streaming requests and autoregressive models ignore it.

Every preview carries the whole text so far, so the bytes sent grow with the
square of the answer's length; raise `--diffusing-interval` to send fewer. A
client that reads slowly receives the newest preview, not every one: the server
queues two, and a newer preview replaces one that is still waiting behind them.

The [WebUI chat](webui/chat.md#denoising-previews) asks for previews when the
model supports them, and marks what changed in each one.

A stop string ends the generation in the block that completes it. The answer
and every preview end before the stop string.

Image input follows the standard OpenAI `image_url` content part format. Requests that include video or audio are rejected with a clear error; the connection stays open and the next request is served normally.

### Operational caveats

The checkpoint is a thinking-channel model. The assistant fills a `reasoning_content` channel before writing the visible reply. A few practical consequences:

- **Give requests enough `max_tokens`.** With a budget of 64 tokens a simple question may produce only reasoning, leaving `content` empty with `finish_reason: "length"`. A budget of 256 produces the full answer for most short prompts.
- **Reasoning is surfaced on both paths.** Streaming responses carry it as `delta.reasoning_content` and an identical `delta.reasoning` alias; non-streaming `/v1/chat/completions` responses include both fields on the assistant message. They are omitted when the model produces no reasoning, and `--reasoning-alias-field none` suppresses only the `reasoning` duplicate.
- **`/v1/completions` works but raw prompts degrade.** The endpoint accepts un-templated text mechanically, but the model depends on its chat structure, so output quality degrades significantly. Prefer `/v1/chat/completions`.
- **Cancellation resolution.** A cancelled request is aborted within at most one denoising step, not instantaneously.

### Streaming with `curl`

The examples assume a server that previews, for instance `mlxcel serve -m models/mir-11b-preview --generation-mode diffusion`; the [table above](#block-diffusion-generation) lists which models and modes do.

Append-only, committed text (`choices[0].delta.content` is added to what came
before):

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "mir", "stream": true, "max_tokens": 256,
       "messages": [{"role": "user", "content": "Write a haiku about rain."}]}'
```

Replacement previews (`choices[0].delta.content` replaces what came before,
until the chunk with a `finish_reason` carries the final text):

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "mir", "stream": true, "diffusing": true, "max_tokens": 256,
       "messages": [{"role": "user", "content": "Write a haiku about rain."}]}'
```

## Remaining limitations

- **Tensor parallelism**: The TP planner has a placeholder arm for this family.

## Nemotron-Labs-Diffusion

`nvidia/Nemotron-Labs-Diffusion-3B` (`model_type: nemotron_labs_diffusion`)
is trained for left-to-right, block-diffusion and self-speculative decoding,
and its checkpoint defaults to the first. Its encoder is a Ministral 3
decoder stack, so mlxcel loads it as one and runs the default mode through
the ordinary engine: `mlxcel generate`, `mlxcel run`, `mlxcel chat` and
`mlxcel-server` decode it autoregressively, and the server batches it like
any text model.

`--generation-mode` picks one of the three modes for a `generate` run or for
a whole server. Without it the checkpoint's `default_generation_mode` applies.

| Mode | What runs |
|------|-----------|
| `ar` | The ordinary engine. Batched in the server. |
| `diffusion` | Block diffusion, a port of mlx-vlm's `generate_blocks`. |
| `linear_speculative` | Self-speculative decoding, a port of mlx-vlm's `linear_spec_generate`. |

### Block diffusion

`--generation-mode diffusion` runs with the settings `mlx_vlm.generate` uses:

1. The prompt is prefilled causally and the head picks the next token.
2. Each block of 32 positions holds that token followed by `mask_token_id`
   (the last block is cut to the remaining `--max-tokens`). Up to
   `--max-denoising-steps` steps (default: the checkpoint's
   `default_diffusion_steps`, 32), clamped to the block length, run the block
   bidirectionally against the cached prefix, score the still-masked
   positions, and reveal the ones the sampler keeps, always including the
   most confident one. The last step reveals the rest.
3. The block is appended to the KV caches and the head picks the token that
   opens the next block.
4. Generation stops after the block holding the first `<|im_end|>`, or at
   `--max-tokens`.

The probability and every sampler comparison stay in the logits' dtype, as
in the reference, so on the bf16 checkpoint the threshold is
`bf16(0.9) = 0.8984375`. `--temp`, `--top-k` and `--top-p` apply to each
sampled position, with the probability taken under the filtered logits as in
the reference; the other sampling flags, `--diffusion-sampler` and the
canvas-length flags do not apply to this mode.

`--diffusion-threshold` defaults to the checkpoint's
`default_diffusion_threshold`: 0.9 when the key is absent, and 0.95 when it
is an explicit `null` (the reference then passes no threshold and falls to
its own default).

### Samplers

`--diffusion-transfer-sampler NAME` picks the reveal rule (default: the
checkpoint's `default_diffusion_sampler`, `native` when absent). Each step
sorts the masked positions by descending confidence `c`; rank `k` counts from
0, and equal confidences rank by block position. Rank 0 is always revealed.

| Sampler | Aliases | Reveals rank `k` when |
|---------|---------|-----------------------|
| `native` | `hf`, `upstream`, `confidence_threshold`, `threshold` | `c >= threshold` |
| `fixed` | | `k < limit` and `c >= threshold` |
| `confidence_threshold_ref` | `threshold_ref`, `ref` | every rank up to `k` has `c >= threshold` and `c >= pos_thr`, and `k < limit` |
| `confidence_threshold_bound` | `optimized`, `threshold_bound`, `bound` | `c >= threshold`, or `c >= min_threshold` and `c >= pos_thr`; and `k < limit` only when a per-step cap is set |
| `cumulative_error` | `cumulative` | the product of the confidences up to `k` is at least `threshold`, and `k < limit` |

`pos_thr` is `1 - factor / (k + 2)`. `limit` is the number of masked
positions, `--diffusion-num-to-transfer` for `fixed`, and at most
`--diffusion-max-transfer-per-step` when that is set. `default` names the
checkpoint's sampler.

| Flag | Default | Applies to |
|------|---------|------------|
| `--diffusion-min-threshold FLOAT` | checkpoint `default_diffusion_min_threshold`, else 0.45 | `confidence_threshold_bound` |
| `--diffusion-scaling-factor FLOAT` | checkpoint `default_diffusion_sampling_scaling_factor` (2.0) for `confidence_threshold_bound`, else 1.0 | the two samplers with `pos_thr`; a finite number above 0 (checked at startup) |
| `--diffusion-num-to-transfer N` | 1 | `fixed` |
| `--diffusion-max-transfer-per-step N` | none | every sampler but `native`; clamped to `[1, 32]` |
| `--ar-weight FLOAT` | 0 | every sampler |

`native` runs every forward with the reference's f32 eager attention (f32
scores and softmax, weights cast back to the activation dtype before the
value product), as the reference does for that sampler only. The other
samplers use MLX's scaled-dot-product attention in the activation dtype.

Prefill is chunked to bound memory: 512 tokens per forward for `native`'s eager
attention and 2048 for the other samplers and self-speculative decoding.
Prompts up to 2048 tokens (every parity-test prompt) still run in one pass.

`confidence_threshold_bound` reveals many positions below 0.9 (its positional
threshold is at most 0.5 for the first three ranks), so it takes far fewer
steps than `native`: 31, 27 and 18 against 50, 50 and 56 on three of the
validation prompts.

`--ar-weight w` (0 to 1) adds one causal forward per denoising step and
scores `(1 - w) * h + w * shift(h_causal)`: the causal hidden states moved
one position right, with the opening token keeping its bidirectional state.
At 0 no extra forward runs.

The six flags apply in `diffusion` mode only. `ar` and `linear_speculative`
refuse them, as does every other model family, before loading.

### Self-speculative decoding

`--generation-mode linear_speculative` drafts several tokens with one forward
and verifies them with another:

1. The prompt is prefilled causally and the head picks the first token.
2. A window of up to 8 positions (the last accepted token followed by mask
   tokens) runs bidirectionally with the checkpoint's `linear_spec_lora`
   adapter added to every `o_proj`. Its head fills the window.
3. A causal forward without the adapter reads the drafted window. The round
   accepts the causal head's first token, plus one for every leading draft
   token it reproduced. The KV caches are trimmed back to the accepted
   positions.
4. The window doubles (up to 32) after a fully accepted round and halves
   (down to 8) after a round that accepted at most half.

Every emitted token is the causal head's own choice, so at `--temp 0` the
output is the autoregressive output up to floating-point rounding. With
`--temp` above 0 the round compares two independent samples, as the reference
does, so the output distribution is not exactly the autoregressive one.

The adapter is `linear_spec_lora/adapter_model.safetensors` in the checkpoint
directory (a PEFT LoRA, `r = 128`, `lora_alpha = 512`, target `o_proj`). It is
loaded on the first self-speculative generation (a `linear_speculative`
server loads it at startup and refuses to start when it is missing or
invalid) and never fused into the weights. A missing adapter is an error that
names the expected path; the reference drafts without it instead. `--profile` prints the rounds, the draft
and verify forwards, and the mean tokens accepted per round.

### Server

`mlxcel serve --generation-mode diffusion` (or `linear_speculative`, also on
`mlxcel-server`) serves the checkpoint in that mode for every request. The
mode is fixed at startup; there is no per-request mode field. Without the
flag the checkpoint's `default_generation_mode` applies, and `ar` keeps the
batched scheduler.

In the two model-owned modes requests are served one at a time, in arrival
order, on the same single-stream loop as DiffusionGemma and LLaDA-2 MoE.
`--max-queue-depth` applies and a full queue returns the standard overloaded
response. A cancelled request stops within one denoising step or one
self-speculative round.

- Per request, on both OpenAI endpoints: `max_denoising_steps` and
  `diffusion_threshold` override the serve flags, which override the
  checkpoint's defaults. `temperature`, `top_k`, `top_p`, `seed`,
  `max_tokens` and `stop` apply.
- The six sampler flags above are serve-level and apply to every request.
- `diffusion_sampler` names DiffusionGemma's samplers and is ignored.
  `diffusing: true` is ignored: committed tokens stream append-only.
- Requests with image, audio or video input are rejected; the model is
  text-only.

Startup refuses a non-`ar` mode for any other model family, with tensor or
pipeline parallelism, with a draft model, and on a non-hybrid `--node-role`.
It also refuses `--generation-mode` and the sampler flags together with
`--no-batch`: the legacy sequential worker serves the checkpoint in its own
default mode with the engine defaults and does not read them.

### `run` and `chat`

`mlxcel run <model> -p "..." --generation-mode diffusion` (or
`linear_speculative`, or any sampler flag) takes the `generate` path. The
interactive REPL (`mlxcel run` without `-p`) refuses them, because it chats
through an in-process server that fixes its mode at startup.

Not supported: per-request mode or sampler fields, canvas previews
(`diffusing`) for this family, the reference's `threshold=None` step
schedule and chunked head scoring, and tensor or pipeline parallelism.

```
mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode diffusion

mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode diffusion \
  --diffusion-transfer-sampler confidence_threshold_bound

mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode linear_speculative --profile

mlxcel serve -m nvidia/Nemotron-Labs-Diffusion-3B --generation-mode diffusion
```

## MIR

MIR is a model trained from scratch whose one set of weights decodes three ways.
The checkpoint mlxcel supports,
[`lablup/MIR-11B-preview`](https://huggingface.co/lablup/MIR-11B-preview), uses
the DeepSeek-V4 architecture but is not derived from DeepSeek's weights. Its
config says `model_type: deepseek_v4`, which names that architecture, and nothing
about diffusion, so mlxcel recognizes the checkpoint by its vocabulary:
`vocab_size` 151936 and `[MASK]` at id 151669 in the tokenizer. Other checkpoints
with that `model_type` refuse the two extra modes.

| Mode | What runs |
|------|-----------|
| `ar` (default) | The ordinary engine, batched in the server. |
| `diffusion` | Block diffusion. |
| `linear_speculative` | Self-speculation: a drafted block, verified autoregressively. |

Both extra modes run a block of `--diffusion-block-length` slots (8, 16 or 32,
and 6 for `linear_speculative` only) after the committed text. The default is
16; for `linear_speculative` on Apple GPUs it is 8, or 6 when the checkpoint is
quantized; see [Speed of the MIR modes](#speed-of-the-mir-modes). In a
denoising pass the slots see each other in both directions, the committed text
inside the sliding window, and the compressed entries that closed before the
block. Such a pass writes nothing to the caches. A mask id is never predicted,
shown or returned.

**Block diffusion.** The block starts as one mask id per slot. Each pass fills
every slot whose best token reaches `--diffusion-threshold` (0.9), and always
the most confident one. `--diffusion-edit-threshold 0.9` also lets a pass
replace a token it already placed when the new prediction reaches that
confidence, and adds up to two passes once the block is full. Leaving the flag
unset, or setting it to 0, turns editing off.
`--max-denoising-steps` caps the passes per block; the last one fills every
slot. A finished block is written to the caches by one causal pass.

**Self-speculation.** One denoising pass drafts the tokens after the last exact
one, a block less one. One causal pass reads the draft and keeps the longest
prefix it would have produced itself, plus its own next token, so a round emits
between 1 token and a full block. Every token is the causal argmax, so the output is that of
`--generation-mode ar --temp 0`, except where the two best tokens are within
floating-point rounding of each other. `--diffusion-threshold`,
`--diffusion-edit-threshold` and `--max-denoising-steps` have no effect here.

Both modes are greedy. An unset temperature decodes greedily whatever the
server default is; an explicit non-zero one is an error, on the command line,
at startup (`--temp`) and per request. The other sampling fields have no
effect, apart from the loop detection described below, nor does the reasoning
budget.

```bash
mlxcel generate -m models/mir-11b-preview -p "Write a binary search in Python." \
  --max-tokens 256 --generation-mode linear_speculative --profile

mlxcel generate -m models/mir-11b-preview -p "Write a binary search in Python." \
  --max-tokens 256 --generation-mode diffusion --diffusion-edit-threshold 0.9

mlxcel serve -m models/mir-11b-preview --generation-mode diffusion
```

`--profile` prints the block length, the passes and the tokens per pass.

**Repetition.** `diffusion` can settle into repeating one token, whitespace
included, until the token limit. A repetition the prompt asked for has the same
tokens, so nothing stops by default. `mlxcel generate` prints a note on stderr
after a `diffusion` answer with 32 or more identical tokens in a row. To end
such answers early in either mode, set `MLXCEL_LOOP_DETECTION`, for example to
`1,20,32`. A request to `/v1/chat/completions`, `/v1/completions` or
`/v1/responses` can override it with `max_pattern_size`, `min_pattern_size` and
`min_count`; see [Generation loop
detection](environment-variables.md#generation-loop-detection-issue-432). Only
final tokens are checked. A block that is still being denoised often shows one
token in many slots before later passes replace it, and is left alone.

### Speed of the MIR modes

In `linear_speculative` the block length changes the speed, not the answer: a
longer block costs more per pass and pays only when more of the draft is
accepted. The best length therefore depends on the device and on the text.
Measured on an M3 Ultra with the bf16 checkpoint, greedy, 128 tokens, one run
per cell, in tokens per second:

| Prompt | `ar` | Mode | block 8 | block 16 | block 32 |
|--------|-----:|------|--------:|---------:|---------:|
| Code | 23.9 | `linear_speculative` | 47.1 | 39.6 | 38.9 |
| | | `diffusion` | 19.7 | 15.0 | 14.5 |
| English | 24.6 | `linear_speculative` | 33.6 | 24.5 | 22.4 |
| | | `diffusion` | 19.1 | 15.0 | 14.5 |
| Korean | 24.5 | `linear_speculative` | 29.5 | 22.6 | 20.9 |
| | | `diffusion` | 19.2 | 14.9 | 14.9 (repeats) |

`linear_speculative` returned the token ids of `ar` in every cell. `diffusion`
writes its own answer, and at the default threshold it settled about one token
per pass, so it was slower than `ar` on all three prompts.

A block of 6 is not a length MIR was trained with, so only `linear_speculative`,
where the verification decides every token, accepts it. On Apple GPUs it is the
default there for a checkpoint with any quantized weight, and 8 is for any
other. Measured on the same machine over 24 other prompts (eight of each kind,
greedy, 128 tokens, one run each), in tokens per second:

| Prompts | bf16, block 8 | bf16, block 6 | 4-bit, block 8 | 4-bit, block 6 |
|---------|--------------:|--------------:|---------------:|---------------:|
| Code | 47.7 | 44.2 | 50.4 | 52.9 |
| English | 28.3 | 29.5 | 30.1 | 34.4 |
| Korean | 32.5 | 33.3 | 36.2 | 39.1 |
| All | 34.6 | 34.8 | 37.3 | 41.0 |
| Prompts where 6 is faster | | 13 of 24 | | 22 of 24 |

On bf16 the two lengths are level over all prompts and code is 7% slower at 6,
so bf16 keeps 8. The 4-bit checkpoint is an mlx-vlm conversion with MXFP4
experts and MXFP8 attention. Other quantizations have not been measured.

On Apple GPUs the first pass over more than 16 tokens (a block of 32, or more
than 16 `ar` requests in one batch) makes an f32 copy of the vocabulary matrix
and keeps it, which adds 2.3 GB with this checkpoint.

On an [M5 Max](benchmark_results/mir-modes-m5max-2026-12-30.md) with bf16,
`linear_speculative` is also fastest overall at 8. Its
[NVFP4 export](benchmark_results/mir-modes-m5max-2026-12-30.md#quantized-checkpoints)
is fastest at 6 on code and Korean. CUDA has one
[GB10 comparison](benchmark_results/mir-modes-gb10-2026-12-30.md) at 16. Other
Apple GPUs and ROCm have not been measured. CUDA and ROCm keep 16. To measure a
device, build mlxcel for it and run:

```bash
python3 scripts/bench_mir_modes.py ./target/release/mlxcel models/mir-11b-preview --reps 3
```

It times `ar`, then self-speculation and block diffusion at every block length
each accepts, and prints the tokens per pass, whether the token ids match those
of `ar`, and the share of distinct 4-token windows, which falls when an answer
repeats itself. On a laptop, add `--cooldown 60`: sustained load slows the modes
unequally.

For a fixed-length comparison against another AR model, build
`mlxcel-bench-decode` with the same backend features and use `--bench-decode`. On a GB10 host, run the suite under
the GPU lock as shown here.

```bash
gpu-lock run --tag mir-modes -- python3 scripts/bench_mir_modes.py \
  ./target/release/mlxcel-bench-decode models/mir-11b-preview --bench-decode \
  --baseline models/gemma-4-12b-it-bf16 --blocks default --tokens 384 --reps 3 \
  --prompt "Write a Python class for an LRU cache with short comments." \
  --csv mir-modes.csv
```

Each repetition loads the model once, warms up with 20 tokens, then generates
the full budget with EOS suppressed, greedy decoding and no preview. The table
reports medians and the CSV records each run. The rates exclude prompt
processing and model loading. AR and self-speculation produce the first token
during prefill, so their decode window counts 383 tokens here. Block diffusion
counts all 384. Only committed tokens count, and the time includes denoising,
drafting and verification where applicable. The ratio uses MIR AR as the denominator.
Token IDs are compared only within MIR. A prefix of 20 means the first 20
tokens matched. Different tokenizers can produce different token counts for
the same text.

### Time to the first token

Every mode reads the prompt causally, so a long prompt takes about the same
time in all three: 4.5 to 4.6 s for 3,643 tokens with the bf16 checkpoint on an
M3 Ultra. `ar` and `linear_speculative` then show the first token almost at
once. `diffusion` first has to settle a whole block, which took 1.2 s more for
16 slots; with `diffusing` the draft of that block is visible earlier.

### MIR in the server

The mode is fixed at startup for every request. `ar` is batched like any text
model. The rest of this section is about `diffusion` and `linear_speculative`,
which serve one request at a time in arrival order. A cancelled request stops
before the next forward pass. Reasoning and tool calls are parsed as in `ar`.
The startup log names the block length in use.

- `diffusing: true` previews the committed text followed by the model's current
  prediction for every slot of the block, so edits are visible. In
  `linear_speculative` each round previews its draft and then its verified
  text.
- `max_denoising_steps` and `diffusion_threshold` override the serve flags for
  one request. `max_tokens`, `stop`, `ignore_eos` and the loop detection fields
  apply.
- `--ctx-size` and `--max-kv-size` bound a request as in `ar`: a prompt that
  does not fit is refused, and an answer that reaches the bound ends with
  `finish_reason: "length"`.
- A request for constrained output (`response_format`, a grammar, or a forced
  tool call) is refused; use `ar` for it.
- Startup refuses the two modes with tensor or pipeline parallelism, a draft
  model, `--max-batch-size` above 1, `--no-batch`, a non-hybrid `--node-role`,
  or a non-zero `--temp`.

### Tokens per pass

Tokens settled per forward pass for one greedy request, with the bf16
checkpoint, blocks of 16, a threshold of 0.9 and 512 new tokens (400 for the
long prompt). `--profile` prints this number.

| Prompt | `ar` | `linear_speculative` | `diffusion` | `diffusion`, editing |
|--------|-----:|---------------------:|------------:|---------------------:|
| English chat | 1.00 | 2.15 | 1.07 | 1.00 |
| Korean chat | 1.00 | 1.55 | 2.31 (repeats) | 2.26 (repeats) |
| Python code | 1.00 | 3.16 | 1.06 | 1.02 |
| 5615-token document | 1.00 | 2.00 | 2.00 | 1.34 |

`linear_speculative` returns the same tokens as `ar` up to near ties, so the
choice is about speed: see [the measured speeds](#speed-of-the-mir-modes).
Prefer `ar` for concurrent requests, which the canvas modes serve one at a
time.

`diffusion` settled about one token per pass on the prompts it answered
properly: the two Korean runs reached more because they fell into a repetition
loop. It also drops and doubles words. The model card reports
repetition loops in chat and lower quality than `ar` for this mode too, and
says that only `ar` is validated on the bf16 weights.
Editing does not repair this on the bf16 weights: at a slot that is already
filled the model sometimes predicts the following word, with high confidence,
and the edit then doubles it.

The `nvfp4/` export in the MIR repository loads directly: pass its directory
as the model. Its FP8 layers run as `mxfp8` and its routed expert as `nvfp4`.
Only the weights are quantized; the activation quantization the export declares
is not applied, so the upstream speed and quality numbers, which use it, do not
carry over. Block diffusion repeats itself on this export too.
