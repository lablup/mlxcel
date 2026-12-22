# Exact Muse Glimmer DFlash verify on M3 Ultra (2026-12-21)

Issue #4172. The B = 1 and batched DFlash verify of Muse Glimmer 1.0 and 1.5 now reproduce the single-token decode chain byte for byte on Metal, so the exactness gates pass without `MLXCEL_MTP_ALLOW_INEXACT` and the speculative paths engage by default.

Update (issue #4185): the cost below came from `qmv` giving every verify row its own threadgroup. Glimmer 1.0's speculative forwards now run a row-invariant `qmv_mma` product with `qmv_wide` on, the drafter is faster than classic decode at B = 1, 2 and 4, and the startup warm takes 187 s. See `muse-glimmer-row-invariant-verify-m3ultra-2026-12-22.md`.

## What was inexact

- **Attention, widths 3 and up.** Glimmer 30B has 32 query heads over 2 KV heads (GQA 16). Metal MLX serves a query block with `sdpa_vector` only while rows times the GQA factor stay at or below 32, so a 1- or 2-row block matches decode and a 3- or 4-row block runs another kernel. Measured on the checkpoint at width 3 with `qmv_wide` off: layer 0 K and V are byte-equal between the block and the chain, the layer-0 output differs with the fused attention and is equal with row-wise attention. The verify now attends each row on its own over exactly the keys its decode step sees (`src/models/speculative_verify_attention.rs`, shared with Gemma 4).
- **Past the sliding window.** The sliding caches are armed with their speculative buffer before the prompt prefill. The ring cursor then assumed the prompt had been decoded row by row, while the unbuffered decode cache stores a prefill as one chronological block (next write slot 0 once the window is full). The cursor is now re-anchored after a multi-row prefill (`RotatingKVCache::reanchor_speculative_ring_after_prefill`).
- **Batched blocks over 8 rows.** MLX runs a quantized product on `qmv` (each row reduced on its own) below `get_qmv_batch_limit` (12 for Glimmer's 6656-wide products on M3 Ultra) and on `qmm` past it. A 4-row window at width 4, or a B = 1 block at width 12 or 16, is 16 rows. Verify projections now run in chunks of at most 8 rows (`src/models/muse_glimmer_verify_products.rs`).
- `qmv_wide` still has to be off for `M >= 2` products to equal `M = 1`; the gate's existing retry switches it off for the process.

## Probe verdicts (no `MLXCEL_MTP_ALLOW_INEXACT`, no `MLXCEL_QMV_WIDE`)

| Model | Path | Widths | Verdict |
|---|---|---|---|
| 1.0 (`muse-glimmer-30b-4bit`) | B = 1, short draws and the 2080-token draw | 2, 3, 4, 5, 6, 7, 8, 12, 16 | equal at every width |
| 1.0 | batched, 2 and 4 rows, plus each row against its own one-row block | 2, 3, 4 | equal at every width |
| 1.0 | server startup warm (the full gate, past-window batched draws included) | 2, 3, 4 at 2, 3 and 4 rows | every window size verifies at width 4 |
| 1.5 (`muse-glimmer-1.5-30b-int4`, Q4 global-layer KV) | B = 1, short draws and the 2080-token draw | 2, 3, 4, 5, 6, 7, 8, 12, 16 | equal at every width |

Before this change the same probes differed at widths 3 and 4 (and at every width on the long draw, and DFlash2 at 4 to 16).

## Cost of the exact verify

Median wall time of one verify forward from a 512-token prefill, `qmv_wide` off in both arms (`real_checkpoint_cost_of_the_exact_verify`):

| Rows x width | Fused (previous verify) | Exact | Change |
|---|---|---|---|
| 1 x 2 | 29.2 ms | 29.8 ms | +2% |
| 1 x 4 | 45.6 ms | 44.2 ms | -3% |
| 1 x 8 | 80.0 ms | 83.0 ms | +4% |
| 1 x 16 | 104.0 ms | 157.7 ms | +52% (two 8-row chunks) |
| 2 x 4 | 80.6 ms | 77.8 ms | -3% |
| 4 x 4 | 108.6 ms | 148.4 ms | +37% (two 8-row chunks) |

Row-wise attention costs nothing measurable. What costs is `qmv` itself: with `qmv_wide` off every extra row of a quantized product adds about 6 to 8 ms on this 30B dense model, so the verify is 2 to 3 times a decode step at width 4 to 8. The inexact runs in the earlier records ran with `qmv_wide` on.

## Throughput and greedy equality

`mlxcel generate`, two 256-token reasoning prompts (the DFlash2 record's p1 and p2), `--temp 0`, tok/s:

| Model | Drafter | Width | p1 | p2 | Text equals classic |
|---|---|---|---|---|---|
| 1.0 | classic | | 37.39 | 37.44 | |
| 1.0 | DFlash2 | 4 | 46.47 | 47.20 | yes, both |
| 1.0 | DFlash2 | 8 (default) | 34.15 | 40.76 | yes, both |
| 1.5 | classic | | 24.54 | 24.56 | |
| 1.5 | DFlash2 (INT4 assistant) | 4 | 36.29 | 34.56 | yes, both |
| 1.5 | DFlash2 (INT4 assistant) | 8 (default) | 30.44 | 27.74 | yes, both |

`mlxcel-server --parallel 4 --no-kv-unified -c 8192`, 1.0 with the v1 assistant, B simultaneous `/v1/completions` (four prompts padded to 15 tokens, 128 tokens, `temperature 0`, `top_k 1`), aggregate tok/s, median of three after a warm-up, no environment overrides:

| Arm | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic decode (no drafter) | 36.43 | 42.75 | 46.93 |
| v1 assistant, default (B = 1 burst, batched window at width 4) | 33.84 | 45.64 | 38.89 |

Every B = 2 and B = 4 request group logged `DFlash batched diagnostics` (width 4). Rows 1 to 3 equal the drafter-less classic server's text. Row 0 (the lighthouse prompt) diverges from the drafter-less server after about 100 tokens, at B = 1 as well, and equals a classic server started with `MLXCEL_QMV_WIDE=0`: the gate's `qmv_wide` retry, which is process-wide, also changes that server's classic text for this prompt. The speculative output equals classic decode under the same kernel switch.

Startup of the drafter server warms every gate the request path reads: B = 1 at 4 and 16, then 2-, 3- and 4-row windows at widths 2 to 4, 318 s in all on this host (most of it the batched past-window draws). Requests never probe.

## Reading the numbers

Exactness holds everywhere measured. The speedup does not survive it everywhere: with `qmv_wide` off the verify of a dense 30B 4-bit model costs nearly a decode step per extra row on M3 Ultra, so DFlash2 at width 4 gains 1.25x (1.0) and 1.4x (1.5), width 8 gains little, the v1 assistant's adaptive B = 1 burst runs at 0.93x classic, the 2-row window at 1.07x and the 4-row window at 0.83x. A row-invariant multi-row quantized matvec (each weight read once for all rows, each row reduced in `qmv`'s order) would recover the gap; an attempt that kept `qmv_fast`'s per-row arithmetic in one threadgroup was bit-exact but no faster, because the per-row unpack and multiply, not memory, bound it.

## Commands

```bash
MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_survey_of_batched_verify_exactness -- --ignored --nocapture
MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-1.5-30b-int4 MLXCEL_GLIMMER_Q4_KV=1 \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_survey_of_wide_verify_exactness -- --ignored --nocapture
MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_cost_of_the_exact_verify -- --ignored --nocapture
mlxcel generate -m models/muse-glimmer-30b-4bit -p "<prompt>" -n 256 --temp 0 --show-reasoning \
  --draft-model models/Muse-Glimmer-30B-DFlash2 --draft-block-size 4
mlxcel-server -m models/muse-glimmer-30b-4bit --model-draft models/Muse-Glimmer-30B-assistant \
  --port 18464 --parallel 4 --no-kv-unified -c 8192
```
