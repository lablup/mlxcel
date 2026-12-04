# Block-diffusion generation (DiffusionGemma)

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
`Diffusion Options` heading. Autoregressive models ignore them entirely.

| Flag | Default | Notes |
|------|---------|-------|
| `--max-denoising-steps N` | checkpoint `generation_config` (typically 48) | Maximum denoising iterations per canvas block. Lower values trade quality for speed. |
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | Per-step token acceptance strategy. See above. |
| `--diffusion-threshold FLOAT` | `0.9` | Confidence threshold for `confidence-threshold` sampler. |
| `--diffusion-min-canvas-length N` | `64` | Shortest canvas for the generation tail. Prevents tiny final blocks. |
| `--diffusion-max-canvas-length N` | model `canvas_length` (typically 256) | Cap on the per-block canvas length. |
| `--diffusion-full-canvas` | off | Always allocate the model's full `canvas_length` per block. |
| `--seed N` | unset (nondeterministic) | Seeds MLX's global RNG, which also controls canvas initialization. Two runs with the same seed and temperature 0 produce identical output. |
| `--generation-mode ar\|diffusion` | checkpoint `default_generation_mode` (`ar` when absent) | Nemotron-Labs-Diffusion only; see [below](#nemotron-labs-diffusion). Other models refuse `diffusion`. |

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

## Server mode

`mlxcel-server --model <diffusion-model>` (or `mlxcel serve -m <diffusion-model>`) loads the checkpoint and serves `/v1/chat/completions` and `/v1/completions`. Both streaming (SSE) and non-streaming responses are supported. Requests are served serially: DiffusionGemma cannot join the batch scheduler, so the server queues them in arrival order and processes one at a time. The pending request queue still honors `--max-queue-depth` and returns the same overloaded response as batched serving when full. That is the intended design, not a temporary limitation.

Serve-level flags that affect diffusion models:

| Flag | Default | Notes |
|------|---------|-------|
| `--diffusion-sampler entropy-bound\|confidence-threshold` | `entropy-bound` | Per-step token acceptance strategy. |
| `--diffusion-threshold FLOAT` | `0.9` | Confidence threshold; validated to `[0, 1]` at startup. |
| `--max-denoising-steps N` | checkpoint default (typically 48) | Maximum denoising iterations per canvas block. |
| `--diffusing-interval N` | `1` | Emit a provisional snapshot every N denoising steps (positive integers only). |

On both OpenAI endpoints, `max_denoising_steps` (positive integer),
`diffusion_sampler`, and `diffusion_threshold` may override the server defaults
for a single request. The server clamps the step count to its configured limit
(or the checkpoint default when no server limit is set).

With `"stream": true, "diffusing": true`, each SSE update replaces the previous
text rather than appending to it. On chat streams, replace both
`choices[0].delta.reasoning_content` and `choices[0].delta.content`; on raw
completions, replace `choices[0].text`. A provisional canvas can shrink or move
text between reasoning and answer. Identical previews are skipped. The chunk
with a non-null `finish_reason` carries the committed result, even if no
preview was due. Omit `diffusing` for ordinary append-only streaming;
non-streaming requests and autoregressive models ignore it.

Image input follows the standard OpenAI `image_url` content part format. Requests that include video or audio are rejected with a clear error; the connection stays open and the next request is served normally.

### Operational caveats

The checkpoint is a thinking-channel model. The assistant fills a `reasoning_content` channel before writing the visible reply. A few practical consequences:

- **Give requests enough `max_tokens`.** With a budget of 64 tokens a simple question may produce only reasoning, leaving `content` empty with `finish_reason: "length"`. A budget of 256 produces the full answer for most short prompts.
- **Reasoning is surfaced on both paths.** Streaming responses carry it as `delta.reasoning_content` and an identical `delta.reasoning` alias; non-streaming `/v1/chat/completions` responses include both fields on the assistant message. They are omitted when the model produces no reasoning, and `--reasoning-alias-field none` suppresses only the `reasoning` duplicate.
- **`/v1/completions` works but raw prompts degrade.** The endpoint accepts un-templated text mechanically, but the model depends on its chat structure, so output quality degrades significantly. Prefer `/v1/chat/completions`.
- **Cancellation resolution.** A cancelled request is aborted within at most one denoising step, not instantaneously.

## Remaining limitations

- **Tensor parallelism**: The TP planner has a placeholder arm for this family.

## Nemotron-Labs-Diffusion

`nvidia/Nemotron-Labs-Diffusion-3B` (`model_type: nemotron_labs_diffusion`)
is trained for both left-to-right and block-diffusion decoding, and its
checkpoint defaults to the first. Its encoder is a Ministral 3 decoder stack,
so mlxcel loads it as one and runs the default mode through the ordinary
engine: `mlxcel generate`, `mlxcel run`, `mlxcel chat` and `mlxcel-server`
decode it autoregressively, and the server batches it like any text model.

`mlxcel generate --generation-mode diffusion` runs block diffusion instead,
ported from mlx-vlm's `generate_blocks` with the settings `mlx_vlm.generate`
uses:

1. The prompt is prefilled causally and the head picks the next token.
2. Each block of 32 positions holds that token followed by `mask_token_id`
   (the last block is cut to the remaining `--max-tokens`). Up to
   `--max-denoising-steps` steps (default: the checkpoint's
   `default_diffusion_steps`, 32), clamped to the block length, run the block
   bidirectionally against the cached prefix, score the still-masked
   positions, and reveal every one whose chosen-token probability is at least
   `--diffusion-threshold` (0.9), plus the most confident one. The last step
   reveals the rest.
3. The block is appended to the KV caches and the head picks the token that
   opens the next block.
4. Generation stops after the block holding the first `<|im_end|>`, or at
   `--max-tokens`.

The probability and the threshold comparison stay in the logits' dtype, as
in the reference, so on the bf16 checkpoint the threshold is
`bf16(0.9) = 0.8984375`. Every forward in this mode uses the reference's f32
eager attention: f32 scores and softmax, weights cast back to the activation
dtype before the value product. `--temp`, `--top-k` and `--top-p` apply to
each sampled position, with the probability taken under the filtered logits
as in the reference; the other sampling flags, `--diffusion-sampler` and the
canvas-length flags do not apply to this mode.

`mlxcel run <model> -p "..." --generation-mode diffusion` takes the same
`generate` path. The interactive REPL (`mlxcel run` without `-p`) refuses the
flag, because it chats through the server, which decodes autoregressively.

Not supported in this mode yet: the reference's self-speculative
`linear_speculative` mode (the `linear_spec_lora` adapter), its alternative
samplers, the server (which always decodes autoregressively), and tensor or
pipeline parallelism.

```
mlxcel generate -m nvidia/Nemotron-Labs-Diffusion-3B \
  -p "Explain why the sky is blue in two sentences." \
  --max-tokens 96 --temp 0 --generation-mode diffusion
```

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
