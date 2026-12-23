# Technical Report: PR #4052 - Refuse DFlash drafters with wrong tensor shapes at load

**Date**: 2026-12-15
**Status**: Complete (closes #4048)
**Languages**: Rust, Markdown
**Risk Level**: Medium (the loader is stricter, so a drafter that contradicts its own config is now refused)

## Executive Summary

The generic DFlash loader built its layers from whatever shapes the file held. A drafter with a wrong shape loaded, the server answered `/health`, and the first drafted request ended the process with an uncaught MLX exception. The loader now checks every tensor the forward uses against the drafter's config and returns an error that names the tensor. Nine published drafters were compared with the new rules and all of them fit.

## 1. Problem

MLX throws while it builds a graph with shapes that do not match, and the exception is not caught at the bridge, so the process aborts. #3975 added a check for the ACE-Music drafter, but it accepts only dense, self-contained DSpark files. The generic loader also serves plain DFlash, quantized matrices, tables bound from the target and reduced draft vocabularies.

## 2. Technical Decisions

- **One list of backbone tensors.** `tensors.rs` holds name, shape and accessor once. The ACE-Music check and the generic check both read it. ACE-Music's rules and messages are unchanged.
- **Check after the layers are built.** Only the loaded layer knows how a packed matrix is read (bits, group size, mode), so the generic check works on the model and not on the file.
- **Config values count too.** Head counts that do not divide, an odd `head_dim`, sizes outside i32 and empty taps are refused by field name.
- **`intermediate_size` is enforced**, although the forward never read it. The alternative was to compare the MLP matrices only with each other. The strict form follows the issue, and no published drafter contradicts its config (section 4).
- **The error path is unchanged.** The drafter loads lazily. A refused drafter leaves the server running, and each request that would be drafted gets a 500 with the message, as for every other drafter load error.

## 3. Found During Review

| Finding | Fix |
|---|---|
| Complex tensors of the right shape still aborted | Tensors must be f16, bf16 or f32 |
| A packed table whose scales and biases differ in type made the lookup read past the biases | Refused |
| A drafter's own table without a row for `mask_token_id` was read out of bounds on every draft (older than this PR) | Refused in `DFlashDrafter::load` |
| Tables packed as NVFP4 or MXFP8 are read as MXFP4 and throw at the first lookup | Refused |

## 4. Verification

**Reproduction** (M3 Ultra, debug server, `MLXCEL_MTP_ALLOW_INEXACT=1`, reported by the implementing agent):

| Drafter | Before | After |
|---|---|---|
| `qwen3.5-4b-dflash` | 231 drafted, 47 accepted | the same |
| The same with a wrong `q_proj` shape | empty reply, exit 134 | HTTP 500 with the tensor's name, server stays up |

**Published drafters** (orchestrator). Config and safetensors headers were fetched without the weights, and the name and shape of every backbone tensor were compared with the new rules. There was no mismatch, and every tensor is bf16: `LiquidAI/LFM2.5-2.6B-DSpark`, `LiquidAI/LFM2.5-8B-A1B-DSpark`, `LiquidAI/LFM2.5-1.2B-Instruct-DSpark`, `RedHatAI/Qwen3-4B-speculator.dspark`, `openbmb/MiniCPM5-2B-DSpark`, and `z-lab/Qwen3.5-{4B,9B,27B,35B-A3B}-DFlash`.

**Checks** (orchestrator, at 2cd8ba435, which is the branch merged with main 5ea9a112c): mlxcel-core `drafter::` 377 and `layers` 141 tests pass, as do `musicgen::ace_music::stages` 58, `models::dense_speculative` 12, `models::lfm2` 46 and `models::deepseek_v41_dspark` 6, clippy with `-D warnings`, fmt, five CI scripts and the contract tests. After main 3291f33b0 was merged in, which changes none of the same files, the crate compiles and the `drafter::dflash` tests pass again. Nine of the ten new tests fail without the fix (checked by the implementing agent); the tenth covers the forms that must still load.

Not run: a real quantized or DSpark drafter (synthetic tests only), the offline `mlxcel generate` path with a broken file, CUDA, the full suite.

## 5. Known Limits

- A plain DFlash drafter paired with a target of another hidden size still reaches an MLX throw. The pairing check skips plain DFlash. Found by reading, not run.
- A plain drafter's own table with fewer rows than the target's vocabulary can be read out of range when the target emits a higher id.
- `UnifiedEmbedding::from_weights` reads NVFP4 and MXFP8 tables as MXFP4 for every model family.
