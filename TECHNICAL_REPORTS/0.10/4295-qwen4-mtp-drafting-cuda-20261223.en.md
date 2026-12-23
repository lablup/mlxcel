# PR #4295 - Run Qwen4 (qwen4_exp) MTP drafting on CUDA

**Date**: 2026-12-23
**Status**: Needs Follow-up (closes #4228; a follow-up chat turn that resumes from an MTP turn's prompt-cache entry is not yet byte-identical on GB10; Qwen4 DFlash on CUDA stays with #4291)
**Languages**: Rust (models, server scheduler, CLI, bench, tests), Markdown
**Risk Level**: Medium (verify, rollback and the server MTP prefill change on every backend for `qwen4_exp`; classic decode and prefill keep their calls, and Metal keeps its precise kernel and single-call projections)

## Executive Summary

Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4_exp`) MTP drafting and prompt lookup ran only on Metal. They now run on CUDA under the Metal contract: at temperature 0 the reply is byte-identical to classic decode, and the block-vs-chain exactness probe gates every block width. Review found that the server's MTP prefill was cut differently from classic serving's prefill, which changed a temperature-0 reply on GB10, and that the legacy MTP burst never consulted the probe. Both are fixed in the PR. A follow-up chat turn that resumes from the prompt-cache entry an earlier MTP turn stored still differs from classic on GB10 and is left open.

## 1. Problem

- Five Metal preconditions kept Qwen4 MTP off CUDA: `mtp_exactness_allows`, the CLI `--draft-model` and `--prompt-lookup` refusals, the server burst decline and the bench.
- Off Metal a verify block ran the GatedDeltaNet recurrence as a chunked scan, whose float32 state rounds differently from T single decode steps. A block was not byte-identical to the chain.
- CUDA's quantized matmul keeps the per-row-exact multirow `qmv` only while `M * B < 8` on GB10 (sm_121); a wider call takes `qmm_sm80`. A dense projection over K rows takes one `gemm` call where decode takes `gemv`.
- Found in review: the classic scheduler cuts a chat prompt at its prompt-cache snapshot boundaries (system root, history boundary, checkpoints), but the Qwen4 MTP adapter prefilled the suffix in one piece. Off Metal each piece is its own chunked scan, so the two prompt states differed.

## 2. Technical Decisions

| Topic | Decision | Reason |
|-------|----------|--------|
| Recurrence on verify and rollback | `gated_delta_update_chain_parity_with_options` with `preserve_precision` when the forward is decode-equivalent (`capture.is_some()`) | On the ops fallback a block of up to 32 rows runs the fused single steps decode runs. On Metal the precise kernel is taken first and the flag is not read. Prefill keeps `gated_delta_update_precise`. |
| Widths above 32 | The probe returns `NotRun` off Metal | The sequential route stops at 32 rows and wider blocks take the chunked scan, so dispatch declines them. |
| Quantized verify projections | Groups of at most 7 rows off Metal (`verify_rows_projection`) | Measured on sm_121. Other CUDA GPUs dispatch differently (`qmm_sm90` from 2 rows on 9.x, `affine_qmv_tc` on 10.x), so the probe alone decides there. |
| Dense verify projections | One row per call off Metal, the dense tied LM head included | Matches decode's `gemv`; the NVFP4 pack keeps every non-expert projection dense. |
| Server MTP prefill | `with_prefill_boundary(snapshot_splits)` at the tick-slice start and the legacy burst, planned with `PrefillPlan::with_prefix` | The same convention the Qwen 3.5, Nemotron-H, Mellum and Gemma 4 adapters follow (#2160, #3922). |
| Legacy burst | `run_mtp_burst` checks `mtp_capable_target` for every family and declines to classic decode | The slice start already checked it; the legacy path only warmed the probe and ignored the result. |
| DFlash on Qwen4 | `metal_is_available() && mtp_exactness_allows(..)` | DFlash on CUDA is #4291; the explicit check keeps it declined off Metal. |

## 3. Review Findings

| Finding | Severity | Status |
|---------|----------|--------|
| Server MTP prefill not cut at the classic snapshot boundaries; temperature-0 code-rewrite reply differed from classic on GB10 under both dispatches | High | Fixed (`79e5d93a1`) |
| Legacy burst (`MLXCEL_MTP_TICK_SLICE=0`) never checked the exactness gate | High | Fixed (`cb5f8725f`) |
| Tests asserted sm_121 measurements on every CUDA GPU | Medium | Fixed (`cb5f8725f`, `verify_row_groups_measured_exact`) |
| NVFP4 section still said MTP drafting was Metal-only | Medium | Fixed (`cb5f8725f`) |
| Classic s = 1 decode went through the verify-row helper in the fused GDN branch | Low | Fixed (`cb5f8725f`) |
| Dense tied LM head ran as one call off Metal (also raised by the Codex review) | Low | Fixed (`cb5f8725f`) |
| Doc scoping of the 7-row claim, `MLXCEL_GDN_CHAIN_PARITY`, the legacy burst and `Used by` comments | Low | Fixed (`cb5f8725f`, `79e5d93a1`) |
| No tests for the tied head rows, the DFlash precondition or the split prefill | Low | Fixed (`cb5f8725f`, `79e5d93a1`) |
| A follow-up chat turn on the same server, resuming from the prompt-cache entry the earlier MTP turn stored, differs from the classic server's follow-up turn | High | Open (prompt-cache donation and capture for Qwen4 MTP turns, outside this PR's change) |

## 4. Verification

All on GB10 (sm_121), release profile, `MLX_CUDA_ARCHITECTURES=121`.

- Lib tests filtered to `qwen4_exp`, `gated_delta`, `speculative_burst`, `dflash_target` and `speculative_exactness`, `--test-threads=1`, `MLX_ENABLE_TF32=0`: 458 passed, 0 failed, 15 ignored.
- `mtp_prefill_splits_at_the_classic_snapshot_boundaries`: after a 10-token adopted prefix, a suffix cut at position 23 runs 2 pieces and its last logits equal the classic pieces byte for byte. On the fixture an uncut prefill gives different logits on CUDA (printed, not asserted).
- Server, prompt cache on (the default), an English prompt and a code-rewrite prompt (73 tokens):

| Run | English | Code rewrite |
|-----|---------|--------------|
| oQ4e tick-slice MTP, before the partition fix | identical | different |
| oQ4e legacy burst MTP, before the partition fix | identical | different |
| oQ4e classic with `--no-cache-prompt` against MTP with `--no-cache-prompt` | identical | identical |
| oQ4e tick-slice MTP, after (53 rounds, acceptance 0.477 on the code prompt) | identical | identical |
| oQ4e legacy burst MTP, after | identical | identical |
| NVFP4 tick-slice MTP, after (44 rounds, acceptance 0.651) | identical | identical |
| oQ4e legacy burst at `--draft-block-size 33` | identical (declined, logged) | identical (declined) |
| oQ4e `--draft-kind prompt-lookup` (probe passes at block 8) | identical | identical |

- Two-turn conversation on oQ4e (turn 1 the English prompt, turn 2 adds its reply and the code-rewrite prompt), tick-slice MTP against classic:

| Run | Turn 2 prompt | Turn 2 reply |
|-----|---------------|--------------|
| Same server for both turns, prompt cache on | 142 tokens, 85 adopted on both sides | different |
| Same server for both turns, `--no-cache-prompt` | 127 tokens, cold | identical |
| Turn 2 alone on a fresh server, prompt cache on | 127 tokens, cold, cut at the history boundary | identical |

  The cold classic reply with the cache off differs from the cold classic reply with the cache on (the history-boundary cut), and MTP matches classic in each configuration. Turn 1 is identical everywhere.
- CLI `mlxcel generate --draft-model` on the code-rewrite prompt matched the classic CLI run before the fix as well, because the CLI classic prefill has no prompt cache and no snapshot boundaries.
- `cargo clippy --release --features cuda --lib --tests --bin speculative_bench -- -D warnings`, `cargo fmt --check`, `check_used_by.py` and `check_env_var_docs.py` pass.

## 5. Known Limits

- A follow-up chat turn that resumes from the prompt-cache entry an earlier MTP turn stored is not byte-identical to classic on GB10 (table above). The MTP turn stores a different set of snapshots than a classic turn: its prefill captures no prompt-end or history-boundary snapshot (the Qwen 3.5 adapter does this with `with_prefill_capture`, #3922), and it donates an end-of-generation entry written by verify and rollback. Whether the gap comes from the snapshot set or from the bytes of the verify-written state was not isolated.
- Nothing was run on Metal. The Metal paths keep the precise kernel and single-call projections, but the widened rollback tests, the bench's new probe and the server prefill partition (which now matches the cut classic serving makes) need an Apple Silicon run.
- The 7-row grouping was measured only on sm_121. On other CUDA GPUs the probe decides per width.
- The legacy burst gate is covered by the real-model width-33 run, not by a unit test.
- The prompt-lookup server run shows that replies match and the probe passed; no log line shows a verify round was taken on those two prompts.
