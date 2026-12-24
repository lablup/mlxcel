# Gemma 4 block-4 verification on M2 Pro

Keep the generation-15 threshold for affine `qmv_wide` ([#3402](https://github.com/lablup/mlxcel/issues/3402)). The MTP startup probe compares a four-token block's logits byte for byte with four single-token steps. On this M2 Pro, the default passed after a narrow retry. Forcing wide failed the probe, including when all four-row affine products ran on `qmv_wide`.

Measured on 2026-12-23 with Apple M2 Pro (`applegpu_g14s`, 19 GPU cores, 32 GB), macOS 27.2.1, [mlxcel 3c683309a](https://github.com/lablup/mlxcel/commit/3c683309ac840f91915f610442e9d3e868e3f3cc) and [MLX 6371f1ce](https://github.com/ml-explore/mlx/commit/6371f1ce724c2b48928fe5e2c32d5d16266d8c45).

## Release CLI results

Each completed MTP run generated 400 tokens at temperature 0 in 100 rounds, accepting 299 of 300 drafts. The table reports medians (min–max) over three runs per completed setting. Verify time is `verify_forward_ms` from the round-loop diagnostics. The override is `MLXCEL_MTP_ALLOW_INEXACT=1`.

| `MLXCEL_QMV_WIDE` | Exactness probe | Verify ms / 100 rounds | Decode tok/s |
|---|---|---:|---:|
| unset | Passed on narrow retry | 11,601 (11,481–12,346) | 29.34 (27.07–29.84) |
| `0` | Passed immediately | 11,716 (11,546–11,926) | 29.14 (28.50–29.73) |
| `1` | Failed, MTP declined | — | — |
| `force` | Failed, MTP declined | — | — |
| `force` + override | Failed, continued | 7,546 (7,105–7,930) | 41.20 (39.18–44.19) |
| `1` + override (control) | Failed, continued | 7,530 (7,069–7,982) | 40.82 (38.83–44.74) |

With `1` and `force` the first difference was in layer 0's sliding-attention output at position 2. Pinning the switch skips the narrow retry. The CLI exited 1 on each decline, so neither row has a decode rate. A separate classic run without a drafter gave 22.38 tok/s. Every completed run produced the same 400 token IDs as classic on this enumeration prompt, even when the probe detected different logits.

**Timing caveat.** Another process used at least 15% CPU in 78 of 85 samples during the two stock sweeps. Decode spreads (range divided by median) were 4.2–14.5%, above the 4% limit in `scripts/bench_speculative.sh`. These are diagnostic readings only. The decision rests on the reproducible exactness failure.

## What ran on the GPU

`MLXCEL_QMV_WIDE=force` changes only the decision between `qmv` and `qmv_wide`. For an eligible four-row product on this chip, `dispatch_qmm_t` tries `qmv_mma` first. The `mlxcel_affine_qmm_t_rows` path starts at five rows.

I counted four-row affine dispatches at the call sites in `quantized.cpp` in a separate build with the same prompt and a 20-token limit. All three runs in the table used `MLXCEL_MTP_ALLOW_INEXACT=1` to continue past the failed probe. The counts include the probe and five generation rounds. The reported timings come from builds without counters.

| Setting | `qmv` | `qmv_mma` | `qmv_wide` | `mlxcel_affine_qmm_t_rows` |
|---|---:|---:|---:|---:|
| `1` | 56 | 2,247 | 0 | 0 |
| `force` | 0 | 2,247 | 56 | 0 |
| `force`, four-row affine MMA bypassed locally | 0 | 0 | 2,303 | 0 |

For a separate control, I added `&& !(M == 4 && qmode == QuantizationMode::Affine)` to the `qmv_mma` branch in `dispatch_qmm_t` locally. This lets the same four-row projections reach the vector branch. With counters removed, I ran the narrow, forced, forced and narrow settings in that order. Forced wide still failed the probe, first at layer 0 attention position 0, so timing it required the override.

| Local control | Verify ms / 100 rounds, both runs | Decode tok/s, both runs |
|---|---:|---:|
| `0` | 11,679 / 11,825 | 29.17 / 28.62 |
| `force` + override | 15,576 / 15,664 | 22.94 / 22.77 |

## Reproduce the five settings

Use [the 4-bit target at 73bcf09](https://huggingface.co/mlx-community/gemma-4-12B-it-4bit/tree/73bcf09092aa277861d5a191b989b666f7f32e8f) and [the bf16 assistant at f36a4c8](https://huggingface.co/mlx-community/gemma-4-12B-it-assistant-bf16/tree/f36a4c8077baaeca534c5eb38a287fc3b2178ad3). Place them in the two model directories below. The prompt and output limit come from the enumeration case in `scripts/bench_speculative.sh`.

```bash
cargo build --locked --release --features metal,accelerate --bin mlxcel
unset MLXCEL_QMV_WIDE MLXCEL_MTP_ALLOW_INEXACT
export RUST_LOG=info MLXCEL_PRINT_TOKEN_IDS=1
base=(target/release/mlxcel generate -m models/gemma-4-12b-it-4bit
      -p "Count from 1 to 200, one number per line, with no other text."
      -n 400 --temp 0)
mtp=("${base[@]}" --draft-model models/gemma-4-12b-it-assistant-bf16
     --draft-kind mtp --draft-block-size 4)

"${base[@]}"
"${mtp[@]}"
MLXCEL_QMV_WIDE=0 "${mtp[@]}"
# A declined probe exits 1. Run these commands individually.
MLXCEL_QMV_WIDE=1 "${mtp[@]}"
MLXCEL_QMV_WIDE=force "${mtp[@]}"
MLXCEL_QMV_WIDE=force MLXCEL_MTP_ALLOW_INEXACT=1 "${mtp[@]}"
# Extra control for the earlier MMA dispatch.
MLXCEL_QMV_WIDE=1 MLXCEL_MTP_ALLOW_INEXACT=1 "${mtp[@]}"
```
