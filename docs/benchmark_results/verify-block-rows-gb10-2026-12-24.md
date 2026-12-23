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

`ernie-4.5-0.3b-pt-4bit`, `qwen3-0.6b-4bit` and `llama-3.2-1b-4bit` part at the same widths, and are equal at all of them after the change. Qwen3 names the same two ops; Llama records only whole layers, so it shows layer 0.

- **4 rows, attention:** `sdpa_vector` takes fewer than 4 query rows. A wider block over a longer cache runs MLX's unfused fallback.
- **8 rows, quantized products:** `QuantizedMatmul` runs `qmv` below 8 rows and `qmm_sm80` from there.
- **RMSNorm and RoPE are not involved.** Their outputs match the chain wherever their inputs do, and after the change every stage is equal at every width, with ERNIE's `traditional` RoPE too.

## The change

With `MLXCEL_SDPA_DETERMINISTIC=1`, `Engine::verify` opens a `mlxcel_core::row_invariant::DecodeRowsScope`. Inside it the shared layers split quantized projections (a quantized tied head included) into chunks of at most 7 rows, which stay on `qmv`, and run unwindowed causal attention one row at a time over the keys that row's decode step reads. No model code takes part. Plain decode never enters the scope, and without the switch nothing changes.

Text at `-n 64 --temp 0`, `--draft-block-size 8`, the model drafting for itself:

| Prompt | Switch | Before: drafted equals plain | After: drafted equals plain |
|---|---|---|---|
| "Say hello." | on | no | yes |
| "Write a short story about a cat." | on | no | yes |
| both | off | no | no, output unchanged |

Plain text is the same before and after in all four cells. Through `mlxcel-server` with the switch on, three chat replies of up to 200 tokens were also the same with and without the drafter.

## Cost

`mlxcel generate -n 512 --temp 0` with the switch on, 12 runs per binary in the order before, after, after, before, in one lock session. Other builds were running on the host (load average 6.2 to 7.4).

| Route | Before, median (range) tok/s | After, median (range) tok/s |
|---|---|---|
| Full-model drafter, block 8 | 309.6 (300.5 to 319.7) | 299.5 (290.4 to 314.6) |
| Prompt lookup | 558.1 (541.0 to 575.3) | 579.3 (546.5 to 598.7) |
| Plain decode | 571.7 (543.5 to 584.5) | 569.0 (552.9 to 583.6) |

The drafter's median is 3.3% lower and the ranges overlap. The two binaries generate different text on the drafted routes, with acceptance 0.885 before and 0.909 after for the drafter, so the prompt-lookup gain is not a kernel speedup. A model drafting for itself is slower than plain decode in either case; the pair is a test of exactness, not a useful setup.

## Not covered

The switch does not make these blocks exact. They differed at every width measured (2, 4, 8 and 9) after the change:

- **Unquantized products.** One row runs gemv and several run gemm. `llama-3.2-1b-instruct-bf16` parts in layer 0. `qwen3-8b-nvfp4` is equal through its last layer at every width and differs only in the logits, which come from its unquantized head.
- **Mixture-of-experts layers.** `ernie-4.5-21b-a3b-pt-4bit` differs. Its MoE model has no capture points, so the op was not located.

Attention with an explicit mask or past a sliding window, and quantized KV cache modes, keep their block kernels and were not surveyed.

## Reproduce

```bash
export MLXCEL_SDPA_DETERMINISTIC=1
EXACTNESS_SURVEY_MODEL=models/ernie-4.5-0.3b-4bit EXACTNESS_SURVEY_PATH=engine EXACTNESS_SURVEY_DIAG=1 \
EXACTNESS_SURVEY_WIDTHS=2,3,4,7,8,9,16 EXACTNESS_SURVEY_PROMPTS=250,600,1020,2100 \
  cargo test --profile test-fast --features cuda --lib models::speculative_exactness_survey_tests -- --ignored --nocapture --test-threads=1
cargo test --profile test-fast --features cuda --test cuda_verify_block_rows -- --test-threads=1
```

Raw survey lines and per-run throughput are in [data/verify-block-rows-gb10-2026-12-24](data/verify-block-rows-gb10-2026-12-24/).
