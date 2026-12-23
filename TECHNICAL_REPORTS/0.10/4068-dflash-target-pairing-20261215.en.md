# Technical Report: PR #4068 - Refuse DFlash drafters that do not fit their target

**Date**: 2026-12-15
**Status**: Complete (closes #4061; no real NVFP4 or MXFP8 embedding table was loaded)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new refusals for drafters, and a loader change that every model family uses)

## Executive Summary

A plain DFlash drafter (one without a Markov head) made for a target of another hidden size passed every check, and the first drafted request ended the server process. Such a request now gets an error that names both sizes, and the server keeps running. The same check keeps token ids inside the embedding tables. Separately, embedding tables without biases are now read in the layout their shapes describe, for every model family.

## 1. Problem

PR #4052 compares a drafter with its own config, not with the target. Three gaps remained:

- **Width and depth.** Only DSpark drafters were compared with the target. A plain one of another width reached an MLX exception, and one that taps a layer the target does not have drafted from zeros.
- **Token ids.** A drafter's own table could be shorter than the target's vocabulary, and a padded drafter head could propose an id the target has no row for. MLX does not check the range of positive indices.
- **Table layout.** The loader chose the mode of a table without biases from the declared group size and bits. With a declaration of 64/4, NVFP4 and MXFP8 tables were taken for MXFP4, which MLX rejects at the first lookup.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Where the check runs | One function in `pairing.rs`, called by `validate_target_compat` and by `bind`, so no path can skip it |
| Target vocabulary | The width of the target's logits. Config and tokenizer counts can differ from it because of padding |
| Extra rows in the drafter | Allowed. Its logits are cut to the target's width before sampling |
| Missing rows in the drafter | Refused, with both counts |
| `num_target_layers` | Not compared. It defaults to 32 when a config omits it, so a valid pairing could be refused |
| Table layout | The inference `UnifiedLinear` already uses, now also in `QuantizedEmbedding` and `QuantizedMultiLinear`. The declared pair is the fallback |

DSpark, Laguna, Muse and DFlash2 drafters keep their own checks. Affine tables are not touched.

## 3. Verification

**Checks** (orchestrator, on the branch merged with main b43b3511b): core `drafter::` and `layers` 524 tests pass (3 ignored), the related tests of the main crate 1,379 (21 ignored) and the `generate_dflash` test 1. Clippy with `-D warnings`, fmt, five CI scripts and the contract tests pass.

**Server run** (orchestrator, M3 Ultra, `qwen3.5-4b-4bit`):

| Drafter | Before (implementing agent) | After |
|---|---|---|
| Synthetic, 1280 wide | Process exits with 134 | HTTP 500 with "hidden_size is 1280 but the target's is 2560"; `/health` answers 200 |
| `qwen3.5-4b-dflash` | 657 proposed, 154 accepted | Same text and same counts |

**Failing first** (implementing agent): with the fix switched off, the seven pairing tests, both layout tests and the block-float draft test fail, and none of them aborts the test process.

Not run: a real NVFP4 or MXFP8 embedding table, `mlxcel generate` with a real Qwen3 or Llama checkpoint (a unit test covers its loader), CUDA, Linux, the workspace-wide suite.

## 4. Known Limits

- Two kinds of drafter that used to run are now refused: one that taps a layer past the target's depth, and one whose own table is shorter than the target's logits.
- The server does not fall back to running without the drafter. Every request that would be drafted gets the error.
- A drafter bound to a second target keeps the first target's table. No current caller does this.
- `QuantizedMultiLinear::from_weights` does not compare the leading axes of scales and weight, so a malformed checkpoint loads and may be read past its scales. Found in the security review, older than this PR and not fixed here.
- `QuantizedEmbedding` accepts a packed weight that is not uint32, and MLX throws at the first lookup. Also older than this PR.
