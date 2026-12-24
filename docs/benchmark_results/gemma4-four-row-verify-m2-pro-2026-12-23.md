# Gemma 4 block-4 verification on M2 Pro

The proposed four-row threshold in [#3401](https://github.com/lablup/mlxcel/issues/3401) failed the MTP byte check on M2 Pro. Keep the existing five-row threshold. The unmodified dispatcher on this GPU also fails when pinned to `MLXCEL_QMV_WIDE=1`, so I measured the rows kernel separately from the earlier `qmv_mma` branch. These measurements cover this generation-14 Pro device. The M1 Ultra in the issue skipped the earlier MMA branch when it was measured (2026-11-24). Since the MLX pin of #3517, `use_qmv_mma` admits this model's larger affine products from four rows on M1 and M2 Ultra, so four-row dispatch on that device has changed since the issue. I did not test it.

## Setup

- Apple M2 Pro, 19 GPU cores, 32 GB unified memory, macOS 27.2.1.
- mlxcel [c22371931](https://github.com/lablup/mlxcel/commit/c22371931dcfad153671977b4269ba34a3bc591b), `metal,accelerate`. Release CLI for generation, `test-fast` for `logit_trace`.
- [Gemma 4 12B 4-bit](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) and [BF16 assistant](https://huggingface.co/mlx-community/gemma-4-12B-it-assistant-bf16/tree/f36a4c8077baaeca534c5eb38a287fc3b2178ad3).

I varied only the affine dispatcher in [quantized.cpp](../../src/lib/mlxcelverse/overlays/metal/mlx/backend/metal/quantized.cpp). These edits were local experiments.

| Build | Four-row change |
|---|---|
| Stock | None |
| Floor | Change `M >= 5` to `M >= 4` in `use_mlxcel_qmm_rows` |
| Rows | Floor plus bypass the first `qmv_mma` branch in `dispatch_qmm_t` for `M == 4 && qmode == QuantizationMode::Affine` |
| MLP | Same bypass, admit four rows only for `K == 3840 && (N == 15360 || N == 30720)` alongside the original 5–8 range |
| Reverted | Same bypass, restore the original 5–8 range for all projections |

## Exactness and dispatch

I pinned `MLXCEL_QMV_WIDE=1` to prevent a narrow retry and requested 20 enumeration tokens. Stock and all three candidates refused speculative generation with exit code 1. The first mismatch was in layer 0. Reverted passed immediately, as did Rows with the switch set to `0`.

| Pinned build | Different logit bytes at position 0 (of 524,288) | First divergent output | Four-row calls to the rows kernel |
|---|---:|---|---:|
| Stock | 239,323 | Attention, position 2 | 0/2,303 |
| Floor | 219,742 | Attention, position 2 | 56/2,303 |
| Rows | 227,268 | Attention, position 0 | 2,303/2,303 |
| MLP | 238,829 | MLP, position 0 | 672/2,303 |
| Reverted | 0 | None | 0/2,961 |

The counts come from separate instrumented runs including the probe and five generation rounds. For the four refused builds I enabled the inexact override only for those counts and diagnostic timings. The byte comparisons above ran without the override. In Floor, `qmv_mma` still took 2,247 calls before the new row check. In MLP, the 1,631 remaining calls went to `qmv`.

## Teacher-forced comparison

The reference ran single-token decode with `MLXCEL_QMV_WIDE=0`. All other arms ran the actual Gemma 4 verify adapter on the same 256 tokens in 64 consecutive blocks, starting at token 1,536 of `docs/architecture.md`. The context pass includes the BOS anchor. The last column restricts the comparison to reference positions where the top two logits were at least 2 apart.

| Verify build | Switch | `qmv` | `qmv_mma` | `mlxcel_affine_qmm_t_rows` | Top-1 changes | At gap ≥ 2 |
|---|---|---:|---:|---:|---:|---:|
| Stock | `1` | 512 | 20,544 | 0 | 28/256 | 3/128 |
| Floor | `1` | 0 | 20,544 | 512 | 26/256 | 1/128 |
| Rows | `1` | 0 | 0 | 21,056 | 28/256 | 3/128 |
| MLP | `1` | 14,912 | 0 | 6,144 | 19/256 | 0/128 |
| Reverted | `1` | 21,056 | 0 | 0 | 0/256 | 0/128 |
| Rows | `0` | 21,056 | 0 | 0 | 0/256 | 0/128 |
| Stock | `0` | — | — | — | 0/256 | 0/128 |

The counts cover four-row affine products only. I counted dispatches at the kernel calls in a separate instrumented build. The final stock control ran without counters. The reverted and both disabled traces match every data row of the reference, including the recorded logits. With just the large MLP projections changed, the widest reference gap at a flipped token was 1.828. That still fails the stricter byte-level requirement for greedy MTP.

With the switch pinned to `1`, Floor and Stock disagree on 26 of 256 picks, including 4 of 128 decided by Stock. Comparing Rows directly against Reverted changes 28 of 256, including 3 of 128 decided by Reverted. This second comparison isolates the rows kernel with no four-row `qmv_mma` in either arm.

## Generation

I interleaved three runs per build and setting for each prompt, reversing the order on alternate passes. Each run generated 400 tokens at temperature 0 with a requested block size of 4. The CLI reported effective widths 4–4 for enumeration and 2–4 for prose, which can end on a short block. I divided the round loop's `verify_forward_ms` by its actual round count. Times and throughput are medians. Spread is the range of the three decode rates divided by their median. Timed binaries had no counters.

- **unset** means the standard probe retried and passed on narrow kernels. These rows measure the fallback.
- **1** means the probe passed with `MLXCEL_QMV_WIDE=1` and no retry.
- **override** means the probe failed with `1` and I set `MLXCEL_MTP_ALLOW_INEXACT=1` to time that path for diagnosis. These runs give up the greedy-output guarantee.

| Prompt | Build | Setting | Rounds | Acceptance | Verify ms/round | Decode tok/s | Spread |
|---|---|---|---:|---:|---:|---:|---:|
| Enumeration | Stock | unset | 100 | 0.997 | 118.95 | 28.56 | 3.3% |
| Enumeration | Floor | unset | 100 | 0.997 | 121.19 | 27.99 | 1.8% |
| Enumeration | Rows | unset | 100 | 0.997 | 120.34 | 28.64 | 1.6% |
| Enumeration | Reverted | 1 | 100 | 0.997 | 121.15 | 28.46 | 3.2% |
| Enumeration | Floor | override | 100 | 0.997 | 76.21 | 42.20 | 2.6% |
| Enumeration | Rows | override | 100 | 0.997 | 122.85 | 28.18 | 2.4% |
| Prose | Stock | unset | 152 | 0.547 | 119.33 | 18.96 | 0.8% |
| Prose | Floor | unset | 152 | 0.547 | 120.12 | 18.85 | 0.3% |
| Prose | Rows | unset | 152 | 0.547 | 120.14 | 18.75 | 2.2% |
| Prose | Reverted | 1 | 152 | 0.547 | 119.81 | 18.78 | 2.4% |
| Prose | Floor | override | 152 | 0.545 | 75.48 | 28.20 | 2.2% |
| Prose | Rows | override | 160 | 0.502 | 123.25 | 17.55 | 3.0% |

All enumeration runs produced the same 400 token IDs. On prose both overridden arms first differed from Stock (unset) at generated token 31, counting from one. The other prose arms matched Stock throughout. Override timings on prose therefore cover different continuations.

The Floor override still uses `qmv_mma` for most products. To isolate the cost of the rows kernel, compare Rows (override) with Reverted on enumeration. The token IDs and round counts agree there. The rows kernel took 122.85 ms per round versus 121.15 ms for the reverted build. This run does not establish a speedup.

The host stayed busy. The quiet gate timed out after 50 seconds, and the [contention watch](../../scripts/lib/bench_quiet.sh) found another process at or above 15% CPU in 230 of 247 samples. Decode spread stayed under 3.3% before rounding. Verify-time spread reached 4.07% for Reverted on enumeration, larger than the difference between those two medians. Treat the times as diagnostic.

## Reproduction

Set `TARGET` and `ASSISTANT` to the local checkpoint directories. Build each variant above separately. Keep a copy of each binary before rebuilding. To reproduce the dispatch counts, use a separate build that increments a counter for each four-row affine call to `qmv`, `qmv_wide`, `qmv_mma` or `mlxcel_qmm_rows` in `dispatch_qmm_t`.

```bash
cargo build --locked --release --features metal,accelerate --bin mlxcel
cargo build --locked --profile test-fast --features metal,accelerate --example logit_trace

# Use the stock trace binary for chain. Repeat verify for each build.
trace() {
  MLXCEL_TRACE_GEMMA4="$1" MLXCEL_QMV_WIDE="$2" \
  MLXCEL_TRACE_START_TOKEN=1536 MLXCEL_TRACE_CONTIGUOUS=1 \
    "$3" "$TARGET" docs/architecture.md 4 64 8 1536
}
trace chain 0 "$STOCK_TRACE" > chain.tsv
trace verify 1 "$VARIANT_TRACE" > verify.tsv
python3 scripts/compare_logit_traces.py chain.tsv verify.tsv --decided 2

# Repeat for each prompt, with MLXCEL_QMV_WIDE unset and pinned.
unset MLXCEL_QMV_WIDE MLXCEL_MTP_ALLOW_INEXACT
for prompt in \
  "Count from 1 to 200, one number per line, with no other text." \
  "Explain how speculative decoding accepts or rejects draft tokens."
do
  RUST_LOG=info MLXCEL_PRINT_TOKEN_IDS=1 "$CLI" generate -m "$TARGET" \
    -p "$prompt" -n 400 --temp 0 --draft-model "$ASSISTANT" \
    --draft-kind mtp --draft-block-size 4
done
```

For pinned runs, export the chosen settings after the `unset` line. Use the enumeration prompt with `-n 20` and `MLXCEL_QMV_WIDE=1` to check for refusal without a retry. For diagnostic timings of a refused path only, also set `MLXCEL_MTP_ALLOW_INEXACT=1`. This override can change generated tokens.
