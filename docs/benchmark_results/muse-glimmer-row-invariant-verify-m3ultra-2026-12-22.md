# Row-invariant Muse Glimmer verify on M3 Ultra (2026-12-22)

Issue #4185. After #4172 the exact DFlash verify of Muse Glimmer 1.0 made the drafter slower than classic decode at B = 1 and B = 4 and added a 318 s startup warm. This record attributes the verify step, names the cause, and measures the fix: a row-invariant quantized product for the speculative forwards, and memoized probe chains for the warm.

Host: Mac Studio, M3 Ultra, 512 GB. Glimmer 1.0 is `muse-glimmer-30b-4bit` (affine 4-bit, group 64), Glimmer 1.5 is `muse-glimmer-1.5-30b-int4` (`fractional_q4`, group 256, FP32 scales). Every run is temperature 0 with no `MLXCEL_MTP_ALLOW_INEXACT` and no `MLXCEL_QMV_WIDE`. "Before" is the same binary with `MLXCEL_GLIMMER_ROW_INVARIANT=0`, which restores the #4172 route.

## Where the verify step spent its time

Median wall time of one forward from a 512-token prefill (`real_checkpoint_profile_of_the_verify_step`), the #4172 route: `qmv` per verify row, `qmv_wide` off. "Fused" is the old inexact verify (fused attention), "exact" the shipped one.

| Rows x width | Fused | Exact | Exact, prefill 2304 |
|---|---|---|---|
| 1 x 1 | 27.83 ms | 27.95 ms | 28.58 ms |
| 1 x 4 | 48.31 ms | 47.63 ms | 50.93 ms |
| 1 x 8 | 79.21 ms | 82.23 ms | 89.03 ms |
| 2 x 4 | 79.77 ms | 77.75 ms | 84.44 ms |
| 4 x 1 | 44.78 ms | 44.85 ms | 47.69 ms |
| 4 x 4 | 108.92 ms | 149.20 ms | 156.99 ms |
| 4 x 8 | 108.69 ms | 292.11 ms | 308.56 ms |

Fused and exact cost the same up to 8 rows, so attention and the ring reorder are not the cost. Measured alone over 52 layers (`profile_of_the_verify_attention`), row-wise attention costs 2.4 ms at 1 x 1, 5.3 ms at 1 x 4, 10.1 ms at 1 x 8 and 23.6 ms at 4 x 8 (fused: 1.2, 6.3, 7.1, 19.1 ms). Each extra verify row costs 6.7 to 7.4 ms of a 28 ms decode step, and past 8 rows the second product chunk doubles it.

The products explain it. With `qmv_wide` off, `qmv` gives every activation row its own threadgroup, and the per-row unpack and multiply, not the weight read, bind it (one product, `MLXCEL_QMV_WIDE=0`, each sample includes about 170 us of eval round trip):

| Product (K x N) | 1 row | 2 rows | 4 rows | 8 rows |
|---|---|---|---|---|
| gate_up (6656 x 19968) | 248 us | 300 us | 393 us | 556 us |
| down (19968 x 6656) | 257 us | 301 us | 393 us | 547 us |
| lm_head (6656 x 202048) | 1286 us | 2318 us | 4378 us | 5265 us |

In the DFlash2 CLI runs below, graph construction is about 1 ms per round and the drafter 7 to 17 ms; the rest of the round is the verify's GPU time (`verify_sync_ms`).

## The fix

`qmv_mma`, the MMA kernel MLX already ships for 3 to 16 affine rows, reduces each row along K in 8-row tiles that the other rows never touch. On every Glimmer projection shape, at group 64 and 128, row r of an M-row product is byte-equal to the one-row product for M = 1 to 33 (`row_invariant_qmv_glimmer_rows_match_one_row_products`, past 16 rows in 16-row chunks). Its cost is nearly flat in the row count (row-invariant product against MLX's own dispatch with `qmv_wide` on):

| Product | 1 row | 2 rows | 4 rows | 8 rows | 16 rows |
|---|---|---|---|---|---|
| q_proj (6656 x 4096) | 233 / 212 us | 235 / 221 us | 233 / 236 us | 253 / 245 us | 282 / 286 us |
| o_proj (4096 x 6656) | 226 / 202 us | 222 / 210 us | 216 / 218 us | 201 / 196 us | 220 / 223 us |
| gate_up (6656 x 19968) | 307 / 242 us | 304 / 274 us | 311 / 338 us | 336 / 340 us | 439 / 437 us |
| down (19968 x 6656) | 362 / 274 us | 367 / 306 us | 367 / 368 us | 368 / 370 us | 476 / 476 us |
| lm_head (6656 x 202048) | 1307 / 1286 us | 1352 / 1336 us | 1350 / 1355 us | 1379 / 1361 us | 2165 / 2165 us |

The product is a custom primitive (`RowInvariantQmv`, `src/lib/mlxcelverse/kernels/row_invariant_qmv.cpp`) that picks `qmv_mma` from the weight alone (`qmv_wide` when `qmv_mma` cannot read it), so the `qmv_wide` switch and MLX's row thresholds keep serving every other product. Once a drafter asks for the exactness gate, the target's speculative forwards (verify blocks, a burst's one-row steps, the probes' chains) take it. Classic decode keeps `qmv`. With the row-invariant products the probe passes with `qmv_wide` on, so the gate's process-wide retry no longer fires.

Five multi-row kernels that kept `qmv`'s per-row arithmetic (registers, threadgroup memory, eight simdgroups, half-precision unpack) were bit-exact against `qmv` and no faster, so a verify block that equals MLX's own one-row decode is not available at this cost. The row-invariant product's one row costs about 4 ms per 52-layer step more than `qmv` (33.2 against 29.0 ms at 1 x 1), which is why it serves only the speculative forwards by default.

Verify step after the fix, prefill 512, exact:

| Rows x width | Before | After | Change |
|---|---|---|---|
| 1 x 1 | 27.95 ms | 33.23 ms | +19% |
| 1 x 4 | 47.63 ms | 35.57 ms | -25% |
| 1 x 8 | 82.23 ms | 42.52 ms | -48% |
| 2 x 4 | 77.75 ms | 35.85 ms | -54% |
| 4 x 4 | 149.20 ms | 57.90 ms | -61% |
| 4 x 8 | 292.11 ms | 108.62 ms | -63% |

Choosing `qmv_wide` for the attention projections and `qmv_mma` for the MLP and the LM head saves 1.6 ms at 1 x 1 and costs 4.5 ms at 1 x 8 and 19 ms at 4 x 8, so every shape takes `qmv_mma`.

Glimmer 1.5's group-256 FP32-scale weights are not taken (no `qmv_mma` instantiation reads them); 1.5 keeps the #4172 route.

## Exactness

- `real_checkpoint_survey_of_wide_verify_exactness` (1.0, `qmv_wide` on as served): byte-identical at widths 2 to 8, 12 and 16, short draws and the 2080-token draw.
- `real_checkpoint_survey_of_batched_verify_exactness` (1.0): 2 and 4 rows at widths 2 to 4, batched against chain and against one-row blocks, all byte-identical.
- Server startup gate: every probe passes on the first try, `qmv_wide` stays on.

Speculative output equals the decode chain of an armed target, which differs from MLX's one-row `qmv`. Greedy text therefore matches `MLXCEL_GLIMMER_ROW_INVARIANT=always` classic decode, and can differ from a target served without a drafter after a few hundred characters (both are exact greedy decodes; they round one kernel differently). Measured:

| Comparison | Result |
|---|---|
| CLI DFlash2 1.0, widths 4 and 8, p1 and p2, against `always` classic | equal, 4 of 4 |
| Server drafter B = 1, 2, 4 against `always` classic server | equal, 15 of 15 row comparisons |
| CLI DFlash2 1.0 against classic without `always` | differs after 332 (p1) and 378 (p2) characters |
| Server drafter against classic server without `always` | 1 of 4 prompts equal; the others differ after 107 to 471 characters |
| CLI DFlash2 1.5, widths 4 and 8 | equal to classic, 4 of 4 (1.5 is unchanged) |
| Before (`MLXCEL_GLIMMER_ROW_INVARIANT=0`), CLI and server | equal to classic everywhere measured |

`always` makes classic decode of Glimmer 1.0 slower: 32.2 against 37.6 tok/s in the CLI, 30.4 against 34.7 (B = 1), 33.6 against 41.0 (B = 2) and 35.1 against 46.4 (B = 4) on the server, because Glimmer's batched decode runs one-row forwards per sequence.

## Server

`mlxcel-server -m models/muse-glimmer-30b-4bit --port <p> --parallel 4 --no-kv-unified -c 8192`, drafter arms add `--model-draft models/Muse-Glimmer-30B-assistant`. B simultaneous greedy requests, aggregate completion tok/s.

Equal-length prompts (four non-echo prose prompts cut to 25 tokens, `/v1/completions`, 128 tokens, `top_k 1`, median of three rounds after a warm-up), so the batched window forms:

| Arm | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic decode (no drafter) | 34.71 | 41.04 | 46.35 |
| v1 assistant, before | 31.36 | 30.69 | 27.34 |
| v1 assistant, after | 41.52 | 58.26 | 66.82 |
| After against classic | 1.20x | 1.42x | 1.44x |

Chat prompts of different lengths (eight non-echo questions, `/v1/chat/completions`, 256 tokens, mean of two rounds); the window does not form, so B = 2 and 4 run B = 1 bursts in turn:

| Arm | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic decode (no drafter) | 36.14 | 40.47 | 46.89 |
| v1 assistant, before | 37.03 | 36.09 | 36.71 |
| v1 assistant, after | 49.44 | 47.16 | 48.51 |

The drafter is faster than classic decode at every greedy batch size measured, so no scheduler decline was added. Sampled requests (equal-length prompts, temperature 0.7, top-k 40, best of two rounds) accept 14 to 18% of the drafts: the drafter ran 33.27 tok/s against 34.80 classic at B = 1 (0.96x) and 52.17 against 45.59 at B = 4 (1.14x). Classic decode in a drafter server keeps `qmv` (only `forward_speculative` is armed), so it runs the drafter-less kernels.

Startup warm (B = 1 gate at 4 and 16, then 2-, 3- and 4-row windows at widths 2 to 4): 318 s before (#4172 record), 186.5 s after (`DFlash exactness warm finished elapsed_ms=186540`). Every probe's decode chain is now computed once per prompt and kernel state and shared by the B = 1 gate, every width and every window size (row r of a batched draw uses the same prompt and block at every row count, and a block is a prefix of every wider block from the same salt). What remains is the block arm's per-row prefill of the 2080-token draw, repeated per width and window size; the warm stays under 200 s on this host.

## CLI DFlash2

`mlxcel generate -n 256 --temp 0 --show-reasoning`, the #4172 record's two reasoning prompts (p1: an ISO 8601 day-of-week function, p2: three paragraphs on why the sky is blue), tok/s. 1.5 runs with `--kv-cache-mode q4`.

| Model | Arm | p1 | p2 | Verify per round (p1) |
|---|---|---|---|---|
| 1.0 | classic | 37.64 | 37.70 | |
| 1.0 | width 4, before | 46.07 | 44.51 | 54.3 ms |
| 1.0 | width 4, after | 50.62 | 52.98 | 39.8 ms |
| 1.0 | width 8, before | 35.07 | 35.71 | 89.8 ms |
| 1.0 | width 8, after | 72.15 | 58.96 | 46.7 ms |
| 1.5 | classic | 24.47 | 24.49 | |
| 1.5 | width 4 (unchanged route) | 37.38 | 36.04 | 74.9 ms |
| 1.5 | width 8 (unchanged route) | 33.35 | 31.18 | 113.0 ms |

## Commands

```bash
MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_profile_of_the_verify_step -- --ignored --nocapture
MLXCEL_QMV_WIDE=0 MLXCEL_GLIMMER_ROW_INVARIANT=0 MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit \
  cargo test --features metal,accelerate --profile test-fast --lib \
  real_checkpoint_profile_of_the_verify_step -- --ignored --nocapture
cargo test --features metal,accelerate --profile test-fast --lib \
  row_invariant_qmv_glimmer -- --ignored --nocapture --test-threads=1
mlxcel-server -m models/muse-glimmer-30b-4bit --model-draft models/Muse-Glimmer-30B-assistant \
  --port 18452 --parallel 4 --no-kv-unified -c 8192
mlxcel generate -m models/muse-glimmer-30b-4bit -p "<prompt>" -n 256 --temp 0 --show-reasoning \
  --draft-model models/Muse-Glimmer-30B-DFlash2 --draft-block-size 8
```
