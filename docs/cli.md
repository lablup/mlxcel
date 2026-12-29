# Running models from the command line

How `mlxcel run`, `mlxcel generate` and `mlxcel inspect` resolve models, generate text and estimate memory. For a first run, see the [README quick start](../README.md#run-a-model). Use `mlxcel <command> --help` for every flag.

## Which command to use

| Command | Use it for |
|---|---|
| `mlxcel run` | Interactive chat, or one reply with `-p` that matches the server's output |
| `mlxcel generate` | One-shot generation directly on the engine, without the server request path |
| `mlxcel inspect` | A read-only memory estimate before loading a model |

## Model names

`run` takes the model as its first argument. `generate`, `serve` and `inspect` take it through `-m`. All of them accept:

- a local checkpoint directory;
- a Hugging Face `owner/name` repository ID;
- a bare name, which resolves under `mlx-community`. Set `MLXCEL_DEFAULT_ORG` to use another organization.

`mlxcel run` without a model uses `mlx-community/gemma-4-e2b-it-4bit`.

## Output length and reasoning

Without `-n` (`--max-tokens`), generation continues until EOS or the effective context limit.

`run` and `generate` hide the reasoning of thinking-capable checkpoints. Pass `--show-reasoning` to display it without the raw marker tokens. See [CLI reasoning display](supported-models.md#cli-reasoning-display---show-reasoning).

## `mlxcel run`

`run` is a client of the server engine. It starts the `mlxcel-server` model worker in-process (one slot, no HTTP listener) and sends each turn through the `/v1/chat/completions` request path, so `mlxcel run -p` and the server give the same output for the same request.

### Chat commands

| Input | Effect |
|---|---|
| `/clear` | Start a new conversation |
| `/image <path>` | Attach an image to the next message |
| Ctrl-C | Stop the current reply; press it again to quit |

The whole conversation is sent again every turn. `/image` and `--image` therefore refuse an image that would take the conversation over the server's per-request image cap (16 by default). Use `/clear` to start over.

### Sampling

Sampling flags map to the server options of the same name, such as `--temp`, `--top-k`, `--repeat-last-n`, `--frequency-penalty`, `--dry-sequence-breaker` and `--stop`. With none given, sampling is greedy unless the checkpoint's `generation_config.json` sets a sampler.

## `mlxcel generate`

`generate` is the raw-completion client of the same batch-native engine (`mlxcel_core::engine::DirectEngine`). The rendered prompt goes straight to prefill and decode, with the same sampler, finish step and lookahead pipeline as the server's single-sequence row. `MLXCEL_FORCE_SYNC` turns the pipeline off.

On DiffusionGemma and in MIR's `diffusion` and `linear_speculative` modes, `--diffusing` redraws the block being denoised in place, and `--diffusing-interval N` updates it every N steps. `mlxcel run -p` takes both flags too. See [Watching the denoising in the terminal](block-diffusion.md#watching-the-denoising-in-the-terminal).

## Speculative decoding

| Command | Flag | Drafts with |
|---|---|---|
| `run` | `--draft-model` | A drafter served through the server's DFlash and MTP paths; add `--draft-kind dflash` or `mtp` when the drafter does not declare its kind |
| `generate` | `--draft-model` | An MTP drafter, a DFlash drafter on a target with an offline round loop, or an ordinary smaller checkpoint that shares the target's tokenizer (`--draft-kind full-model`, auto-detected) |
| `generate` | `--prompt-lookup` | Earlier text in the context; needs no drafter and works with any model |

`mlxcel-server` also serves the smaller-checkpoint pairing. See [Speculative-decoding acceptance](speculative-acceptance.md) for the acceptance rules and routing.

To split the GLM-4.7-Flash MTP block out of a raw checkpoint into a standalone 4-bit drafter and pair it with a `glm4_moe_lite` target:

```bash
mlxcel split-mtp -m models/glm-4.7-flash-bf16 -o models/glm-4.7-flash-mtp-4bit --q-bits 4
mlxcel generate -m models/glm-4.7-flash-4bit --draft-model models/glm-4.7-flash-mtp-4bit -p "Hello"
```

## Runtime modifiers

`mlxcel generate` also supports load-time and decode-time modifiers shared with the server:

- `--surgery <file.yaml>` (or `MLXCEL_SURGERY`): apply YAML-defined weight edits at load time. See [Runtime model surgery](model-surgery.md).
- `--adapter <dir>`: fuse a LoRA adapter at load time. See [LoRA adapters](lora.md).
- `--lang-bias <entries>` / `--lang-bias-config <file.yaml>`: suppress or promote language token sets during sampling. See [Language bias](lang-bias.md).

## Memory estimates

```bash
# Estimate without loading the model.
mlxcel inspect -m gemma-4-E2B-it-qat-4bit --max-tokens 32768

# The same estimate as JSON, in bytes.
mlxcel inspect --json -m gemma-4-E2B-it-qat-4bit --max-tokens 32768

# Stop before generation if the model and KV cache are not expected to fit.
mlxcel generate -m gemma-4-E2B-it-qat-4bit -p "Hello" -n 32768 --estimate-memory
```

`inspect --json` prints one JSON object with:

- sizes in bytes: `weights_bytes`, `kv_bytes_total`, `activation_bytes`, `backend_inflight_bytes` (ROCm builds only, otherwise 0), `headroom_bytes`, `budget_bytes` and `total_bytes`;
- the verdict, `fits`;
- the input flags;
- per-token FP16 and INT8 KV rates, when the model config exposes KV geometry. TurboQuant per-token sizes are `null` because the estimator does not model them yet.
