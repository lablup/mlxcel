# Technical Report: PR #3776 - Load the Qwen4-35B-A3B FP8 checkpoint on the qwen4_exp path

**Date**: 2026-12-04
**Status**: Merged (`7a066edc4`, closes #3768)
**Languages**: Rust (`qwen4_exp` FP8 pass, sanitize, PLE lookup, MTP drafter, expert streaming, prepare commands, shared vendor FP8 route), Markdown (docs)
**Risk Level**: Medium. A wrongly scaled n-gram table or a mis-reconstructed expert would load without error and degrade output, so the decisions are pinned by unit tests and a negative-control trace. Every path that would read the FP8 bytes directly (expert streaming, `prepare-expert-stream`, `prepare-external-ple`) is refused by name. Non-FP8 checkpoints are unaffected except that `apply_ngram_weight_scale` now refuses a non-unit scale it has nowhere to apply.

## Summary

`Qwen/Qwen4-35B-A3B-FP8` (revision `7e689cc8`) stores every routed expert as a per-expert E4M3 tensor with an F32 `weight_scale_inv` per 128x128 block, and the PLE n-gram table as 128 E4M3 row shards with one per-tensor `ngram_embedding.weight_scale`. Everything else is bf16. After #3772 the `qwen4_moe` path refused any `weight_scale_inv` checkpoint by name.

This PR loads that build at about its FP8 size. Experts are requantized to MLX-native mxfp8 one projection at a time through the vendor block route shared with the Qwen3.5 FP8 loaders. The n-gram table is requantized to mxfp8 from its unscaled values, and the per-tensor scale is multiplied into the looked-up rows instead of folded into the table. The embedded MTP head goes through the same pass.

## 1. Problem statement

- **Expert layout.** The existing vendor block FP8 route (`requantize_block_fp8_weights`) converts a whole weight map at once. Applied to 256 experts x 3 projections x 40 layers of per-expert tensors before stacking, the per-expert planes and the stacked `switch_mlp` plane would be resident together for each layer, which defeats the point of loading at FP8 size.
- **n-gram table scale.** The table's `weight_scale` is not a power of two (about 0.0051 in the released build). Folding it into the E4M3 values before requantizing to mxfp8 would round every element a second time. The pre-existing `apply_ngram_weight_scale` (#3772) also silently skipped table tensors that were not float, so it would have loaded raw FP8 rows unscaled.
- **Byte readers.** SSD expert streaming, `prepare-expert-stream` and `prepare-external-ple` read checkpoint bytes directly. For this build those bytes are E4M3, not packed experts or float rows.

## 2. Change summary

| Area | Change |
|---|---|
| Detection | `qwen4_exp::fp8::detect` reads the `quantization_config` (`quant_method: fp8`, E4M3, `weight_block_size: [128, 128]`) before any tensor is read; other block sizes or formats are refused by name. `text_config_source` merges an mxfp8 `quantization` block into the text config only; the vision tower stays dense. |
| Experts | `requantize_block_fp8_pair` is split out of `requantize_block_fp8_weights` in `src/models/fp8_block.rs`. `requantize_expert_projection` converts one projection's experts, then `realize_stacked` evaluates the stacked plane before the next projection starts. |
| n-gram table | `convert_ngram_tables` decodes each E4M3 part, quantizes it to mxfp8 and realizes it before the next; the table's `weight_scale` is consumed and written as a loader-internal `.fp8_row_scale`, which `ShardedEmbedding::lookup` multiplies into the gathered rows. |
| Leftover check | `reject_raw_fp8` refuses any `.weight_scale_inv` or `uint8` `.weight` without `.scales` left after sanitize. |
| MTP head | `Qwen4ExpMtpDrafter::sanitize_weights` takes the config's `fp8_block`, runs the same expert pass and then `reject_raw_fp8`. |
| Refusals | `MLXCEL_EXPERT_STREAM=1` is a load error on an FP8 build and `auto` stays resident; the memory preflight never counts it as streaming; `prepare-expert-stream` and `prepare-external-ple` refuse FP8. |
| Diagnostic | `MLXCEL_QWEN4_SKIP_NGRAM_SCALE=1` (warns when set) loads the FP8 table without its scale, for the negative-control trace arm. |
| Shared fix | `apply_ngram_weight_scale` now returns `WeightScaleNotApplied` when a non-unit scale finds no float tensor to scale, instead of skipping. |
| Docs | `docs/supported-models.md` replaces "FP8 is refused" with an FP8 item; `docs/environment-variables.md` gains the skip switch row and notes that FP8 never streams. |

## 3. Technical decisions

### 3.1 One projection at a time through the shared vendor route

Reusing the Qwen3.5 vendor route keeps one reconstruction (`reconstruct_block_fp8_tensor`) and one mxfp8 quantizer (`quantize_reconstructed_fp8_to_mxfp8`) for every vendor block FP8 checkpoint. The split-out `requantize_block_fp8_pair` drops the E4M3 bytes and sidecar before quantizing, so the f32 reconstruction is the only transient per pair. Realizing the stacked plane after each projection bounds the per-layer peak. The recorded load peaks at 58.05 GB (MLX) against 56.71 GB resident, which the security review judged did not justify batching the roughly 31k per-projection evaluations at the cost of a larger transient.

### 3.2 Requantize the table unscaled, apply the scale per row

mxfp8 stores an E8M0 (power-of-two) scale per group of 32, and MLX rounds that group scale up. An E4M3 value divided by a power of two is again representable in E4M3, so requantizing the unscaled values preserves the vendor's rounding exactly. Folding in a non-power-of-two scale first would not. The scale is therefore applied once per lookup in `ShardedEmbedding::lookup`, the only reader of the table shards, reached through the single `PleRowStore` impl. External `ple_storage` tables still refuse a non-unit scale, and the MTP head has no PLE.

Because the FP8 pass consumes the scale, `apply_ngram_weight_scale` never sees it. That function was hardened in the same PR so that any non-unit scale left without a float tensor is a named error rather than a silently unscaled table.

### 3.3 Refuse byte readers instead of teaching them FP8

Expert streaming reads packed experts from the checkpoint into slot arenas; for this build those bytes would be E4M3. Rather than add a streaming requantizer, FP8 builds are always resident: `=1` is refused by name and `auto` resolves to resident. `prepare-expert-stream` and `prepare-external-ple` are refused for the same reason (the row files also cannot carry the per-tensor scale).

### 3.4 Scope the diagnostic switch to the FP8 table

The first version of `MLXCEL_QWEN4_SKIP_NGRAM_SCALE` stripped every n-gram `weight_scale` after the FP8 pass, so it also unscaled dense and affine tables and, with `ple_storage`, bypassed the non-unit-scale refusal. `560cec5` removed that `retain`; the switch now affects only the FP8 table, and two tests fail with the `retain` restored. Any value other than `1`, `0` or unset is a load error.

## 4. Validation (from the PR body and review comments)

M1 Ultra 128 GB, release build, `Qwen/Qwen4-35B-A3B-FP8` at `7e689cc8`.

- `mlxcel generate -p "The capital of France is" -n 64 --temp 0` answers `Paris.`; with `--reasoning-effort off`, `The capital of France is **Paris**.`. Load 53.4 s, resident 56.71 GB, MLX peak during load 58.05 GB, process peak footprint 67.5 GB, about 19 tok/s decode.
- Re-run after the review fixes: same answer, load 58.9 s, resident 56.71 GB, MLX load peak 58.33 GB, footprint 67.5 GB, 17.8 tok/s; the main trace arm reproduced 35 / 467 exactly.
- Embedded MTP head as drafter (`--draft-model` set to the same directory, `--draft-kind mtp`, `--temp 0`): answers `Paris`, acceptance 0.778 (7 of 9 drafted tokens), process peak footprint 74.7 GB.
- Teacher-forced logit trace over `docs/architecture.md`, 1024 positions in 256-wide forwards, reference `mlx-community/Qwen4-35B-A3B-4bit-text` (perplexity 16.437):

| Candidate | Decided disagreements (gap >= 2) | Perplexity |
|---|---|---|
| FP8 | 35 / 467 (7.5%) | 9.669 |
| FP8, `MLXCEL_QWEN4_SKIP_NGRAM_SCALE=1` | 460 / 467 (98.5%) | 1.67e6 |

The reference is another quantization, so the main arm measures the 4-bit build's loss as much as FP8 correctness; FP8 perplexity 41% lower is consistent with FP8 being the closer model. The skip arm shows that the table scale is load-bearing. The bf16 trace on the issue's acceptance list is still pending because the bf16 checkpoint was not downloaded.

Unit tests run through `sanitize_weights_with`: an FP8 MoE block against the dequantized reference block (forward within mxfp8 tolerance, dense router and shared expert), F32 sidecars reconstructing bit-exactly, the n-gram scale applied once with the skip control failing, the MTP head pass, the refusals, `prepare-external-ple`, streaming, and the memory estimate pinned at shard bytes. The `qwen4_exp` suite was 274 tests at the implementation review and 279 after `560cec5`; clippy (lib and tests) and fmt are clean.

## 5. Technical review findings

The review record is in PR comments (an implementation review, a second pass, and a security and performance review); there are no GitHub review objects.

| Finding | Severity | Status at merge |
|---|---|---|
| `env var docs` and `python tooling tests` CI jobs failed: `MLXCEL_QWEN4_SKIP_NGRAM_SCALE` undocumented | HIGH | Fixed (`eb60ec5`) |
| The `MLXCEL_EXPERT_STREAM=1` refusal lost its string continuations and printed runs of spaces | LOW | Fixed and pinned in a test (`eb60ec5`) |
| `Used by:` comments on `fp8_block` and `require_native_mxfp8` did not name the Qwen4-Exp callers | LOW | Fixed (`eb60ec5`) |
| The skip switch also stripped dense and affine table scales and bypassed the external-table refusal | MEDIUM | Fixed (`560cec5`) |
| `.fp8_row_scale` was not reserved; a checkpoint tensor with that suffix would rescale the table, and a multi-element one reached a scalar reshape | LOW | Fixed: refused at sanitize entry, `ngram_row_scale` validates a finite non-zero scalar (`560cec5`) |
| The per-expert pass probed every configured expert; an expert missing only its sidecar failed with a stacking shape error | LOW | Fixed: stops at the first absent expert, names a missing sidecar (`560cec5`) |
| The per-expert pass did not check native mxfp8 support | LOW | Fixed: checked before the first expert (`560cec5`) |
| The VLM loader's quantized check looks only for a `quantization` key, so this build takes the non-quantized path and its dense bf16 tensors, including the BF16 n-gram `weight_scale`, are cast to f16 at load | MEDIUM | Open by design: pre-existing on the Qwen3.5 FP8 VLM route, and changing it moves the numbers. The released scale is exact in f16; an out-of-range scale is a named load error |
| `reconstruct_block_fp8_tensor` computes padded extents in i32 | LOW | Open: only a dimension within 127 of `i32::MAX` overflows, which safetensors cannot back |
| About 31k separate expert-projection evaluations at load | LOW | Open, informational |

## 6. Known limits

- The memory estimate counts shard bytes, about 3% low because the mxfp8 scale planes (one byte per 32 values) are left to the runtime headroom.
- The load prints the generic "bf16 weights" note, a side effect of the non-quantized path noted above.
- No bf16 reference trace; the only trace reference is the 4-bit build.
- FP8 builds cannot use SSD expert streaming, so the resident footprint (about 57 GB) is the floor.

## 7. Learning points

- When a per-tensor scale is not a power of two and the target format's group scales are, keep the stored values unscaled and apply the scale at the read site. That rounds once instead of twice and keeps a single place where the scale is applied.
- A loader-internal key convention (`.fp8_row_scale`) is an input surface too. Reserve the suffix on checkpoint input, or a crafted checkpoint can inject a value the loader trusts.
- A diagnostic switch should be scoped to the one decision it controls. A switch that reaches unrelated paths becomes a way around a refusal.
