# Verify-block rows on the decode step's kernels, GB10 CUDA (2026-12-24)

Issue #4324. `ernie-4.5-0.3b-4bit` drafting for itself at temperature 0 gave other text than plain decode, although `MLXCEL_SDPA_DETERMINISTIC=1` was set. This page names the ops that made the target's logits depend on the block width, and records the shared change that removes the dependence under that switch.

## Host

NVIDIA GB10 (sm_121), driver 580.196.07, CUDA 13.0, `--features cuda`, on main at `b88613f00`. Every GPU command ran under `gpu-lock`. Metal and ROCm were not run; the change does nothing there.

## Where a block parts from single-token decode

`models::speculative_exactness_survey_tests` compares one verify forward with the single-token chain, byte for byte, with the switch on. Prompts of 8, 250, 600, 1020 and 2100 tokens; the verdict and the first differing stage are the same at every length. ERNIE 4.5 captures both norms, each projection, both RoPE outputs, attention, the MLP, the layer output and the head.

| Width | Before | First differing op | After |
|---|---|---|---|
| 2, 3 | equal | none | equal |
| 4, 7 | differs from row 0 | layer 0 attention (`sdpa`) | equal |
| 8, 9, 16 | differs from row 0 | layer 0 `q_proj`, the first quantized product | equal |

Nine more 4-bit dense checkpoints, same widths and prompt lengths:

| Checkpoint | Before: equal at widths | After: equal at widths |
|---|---|---|
| `ernie-4.5-0.3b-pt-4bit`, `qwen3-0.6b-4bit`, `llama-3.2-1b-4bit`, `smollm3-3b-4bit`, `phi-3.5-mini-instruct-4bit`, `qwen3-vl-4b-instruct-4bit`, `ministral-3-3b-instruct-2512-4bit` | 2, 3 | all |
| `gemma-2-2b-it-4bit`, `minicpm3-4b-4bit` | none | all |

- **4 rows, attention:** `sdpa_vector` takes fewer than 4 query rows. A wider block over a longer cache runs MLX's unfused fallback.
- **8 rows, quantized products:** `QuantizedMatmul` runs `qmv` below 8 rows and `qmm_sm80` from there.
- **RMSNorm and RoPE are not involved.** Their outputs match the chain wherever their inputs do, and after the change the logits are equal at every width, with ERNIE's `traditional` RoPE too.

## The change

With `MLXCEL_SDPA_DETERMINISTIC=1`, `Engine::verify` opens a `mlxcel_core::row_invariant::DecodeRowsScope`. Inside it:

- Quantized projections run in chunks of at most 7 rows, which stay on `qmv`. That includes a quantized tied head, the fused SwiGLU MLP, the fused GELU MLPs of Gemma and Gemma 2, and the fused QKV launchers of Gemma 2 and Phi-3.
- Causal attention whose keys are all inside the window runs one row at a time, over the keys that row's decode step reads.
- The shared mask builders return no mask, so a family that builds its causal mask once per forward (Gemma 2, MiniCPM3) reaches that attention too.

Plain decode never enters the scope, and without the switch nothing changes.

Text at `-n 64 --temp 0`, `--draft-block-size 8`, the model drafting for itself:

| Prompt | Switch | Before: drafted equals plain | After: drafted equals plain |
|---|---|---|---|
| "Say hello." | on | no | yes |
| "Write a short story about a cat." | on | no | yes |
| both | off | no | no, output unchanged |

Plain text is the same before and after in all four cells. Through `mlxcel-server` with the switch on and the same model, three chat replies of up to 200 tokens were also the same with and without the drafter. The server was not checked with a model that uses pool-backed paged attention.

## Cost

`mlxcel generate -n 512 --temp 0` with the switch on, 12 runs per binary in the order before, after, after, before, in one lock session. Other builds were running on the host (load average 7.4 to 12.8), and the first round, at the highest load, holds the slowest runs.

| Route | Before, median (range) tok/s | After, median (range) tok/s |
|---|---|---|
| Full-model drafter, block 8 | 309.5 (207.7 to 328.8) | 302.8 (206.2 to 320.3) |
| Prompt lookup | 551.3 (339.4 to 572.4) | 573.7 (350.0 to 593.8) |
| Plain decode | 567.1 (328.7 to 583.7) | 571.6 (302.9 to 580.4) |

The drafter's median is 2.2% lower, well inside the spread. The binaries generate different text on the drafted routes, with acceptance 0.885 before and 0.909 after for the drafter, so part of the cost per round is hidden by better acceptance, and the prompt-lookup gain is not a kernel speedup. A model drafting for itself is slower than plain decode in either case; the pair tests exactness and is not a useful setup. Long contexts were not timed.

## Not covered

These still differ at every width with the switch on:

- **Unquantized products.** One row runs gemv and several run gemm. `llama-3.2-1b-instruct-bf16` parts in layer 0. In `gemma-2b-4bit` and `qwen3-8b-nvfp4` every captured layer stage is equal and only the logits differ, which come from an unquantized head (the Gemma capture points were temporary and are not in the tree). Unfused LoRA adapters add unquantized products too.
- **Mixture-of-experts layers.** `ernie-4.5-21b-a3b-pt-4bit` differs. Its model has no capture points, so the op was not located.

Attention past a sliding window or with sinks, and quantized KV cache modes, keep their block kernels and were not surveyed. The token-only round refuses families that own their caches, such as Gemma 3 and Granite 4 hybrid.

## Phi-3 blocks across the LongRoPE threshold (#4371)

Phi-3.5 and PhiMoE have two rotation tables: a short one for positions below 4096 and a long one from there. A block that crossed position 4096 used the long table for all its rows, while single-token decode picks the table per position. The switch made no difference. #4371 splits such a block at the threshold.

Largest difference between block and single-token logits after a 4092-token prompt, over the rows below position 4096 (4 rows, widths 8 and 16 agree unless noted). At 3000 tokens, the control, the results are the same before and after.

| Checkpoint | Switch | Before: max difference, KL, changed top tokens | After |
|---|---|---|---|
| `phi-3.5-mini-instruct-4bit` | on | 12.1, 1.69, 3 of 4 | 0, 0, none; the whole block is byte-identical |
| `phi-3.5-mini-instruct-4bit` | off | 12.1, 1.69, 3 of 4 | up to 0.09, 0.0001, one at width 16 |
| `phi-3.5-vision-instruct-4bit`, text only, width 8 | on | 6.7, 1.00, 2 of 4 | 0, 0, none; the whole block is byte-identical |
| `phi-3.5-moe-instruct-4bit` | on | 8.3, 2.7, 4 of 4 | 0.10, 0.0003, none |
| `phi-3.5-moe-instruct-4bit` | off | 8.3, 2.8, 4 of 4 | up to 0.08, 0.0002, none |

What remains is the ordinary width effect: with the switch off, near-tie tokens can still flip, and mixture-of-experts layers are not covered by the switch.

`--prompt-lookup` against plain text with `phi-3.5-mini-instruct-4bit`, switch on, `-n 128 --temp 0`, prompts of 4040 to 4092 tokens (two kinds, five lengths): 8 of 10 differed before, none after. Both 3000-token controls were equal throughout, and plain text did not change.

On all 10 of these prompts plain decode itself breaks down at about position 4096, into punctuation, blank lines or repeated `if`, while the 3000-token controls stay coherent. That fits the known difference from transformers: decode past the threshold reads short-table keys with long-table queries, as described in [supported-models.md](../supported-models.md#phi-3--phi-4-longrope-position-scaling). A verify block now reproduces that text; it does not repair it.

**Update (#4381):** plain decode now encodes the sequence again with the long table at the threshold, and verify blocks stop there. The text stays coherent on all 10 prompts, and `--prompt-lookup` still equals plain decode. See [longrope-crossing-gb10-2026-12-24.md](longrope-crossing-gb10-2026-12-24.md).

Per-row values and text hashes are in `longrope-crossing-logits.tsv` and `longrope-crossing-texts.tsv` in the data directory below. Reproduce the verdicts with `EXACTNESS_SURVEY_MODEL=models/phi-3.5-mini-instruct-4bit EXACTNESS_SURVEY_PROMPTS=3000,4092 EXACTNESS_SURVEY_WIDTHS=8,16` in the survey command below.

## Reproduce

```bash
export MLXCEL_SDPA_DETERMINISTIC=1
EXACTNESS_SURVEY_MODEL=models/ernie-4.5-0.3b-4bit EXACTNESS_SURVEY_PATH=engine EXACTNESS_SURVEY_DIAG=1 \
EXACTNESS_SURVEY_WIDTHS=2,3,4,7,8,9,16 EXACTNESS_SURVEY_PROMPTS=250,600,1020,2100 \
  cargo test --profile test-fast --features cuda --lib models::speculative_exactness_survey_tests -- --ignored --nocapture --test-threads=1
cargo test --profile test-fast --features cuda --test cuda_verify_block_rows -- --test-threads=1
```

Raw survey lines, the plain against drafted text comparison (lengths, first difference, hashes) and per-run throughput are in [data/verify-block-rows-gb10-2026-12-24](data/verify-block-rows-gb10-2026-12-24/).
