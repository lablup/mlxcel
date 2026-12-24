# PR #4295 - Run Qwen4 (qwen4_exp) MTP drafting on CUDA

**Date**: 2026-12-23
**Status**: Complete (closes #4228; Qwen4 DFlash on CUDA stays with #4291)
**Languages**: Rust (models, server scheduler, CLI, bench, tests), Markdown
**Risk Level**: Medium (verify, rollback and the server MTP prefill change on every backend for `qwen4_exp`; classic decode and prefill keep their calls, and Metal keeps its precise kernel and single-call projections)

## Executive Summary

Qwen3.8-Flash-Next and Qwen4-35B-A3B (`qwen4_exp`) MTP drafting and prompt lookup ran only on Metal. They now run on CUDA under the Metal contract: at temperature 0 the reply is byte-identical to classic decode, and the block-vs-chain exactness probe gates every block width. Review found that the server's MTP prefill was cut differently from classic serving's prefill, which changed a temperature-0 reply on GB10, and that the legacy MTP burst never consulted the probe. Both are fixed in the PR. A second review found that a follow-up chat turn on the same server still differed, because an MTP turn left the prompt cache a different snapshot set than a classic turn; the MTP prefill now captures the snapshots classic serving stores. A security and performance review then found two low-severity costs, pairwise concatenation of the split pieces and a prompt-prefix copy the legacy burst made for targets that never use it, both fixed.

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
| Prompt-cache snapshots of an MTP turn | The prefill takes a `PrefillCapture` at the history boundary (#3922) and, for a request without a boundary, at the prompt end; a prompt-end capture is stored as the classic `Completion` entry and the finish donates no end-of-generation entry. Qwen4 only for the prompt end, on the tick slice and the legacy burst | Classic serving stores the prompt end of such a request and no end-of-generation entry (#3040). An end-of-generation entry written by verify and rollback was the longest prefix the #1144 warm-up found, so the next turn resumed from different state. The other capture families keep their #3934 behaviour. |
| Joining split pieces | The verify row groups, the MoE shared-expert verify loop and the split MTP prefill collect their pieces and call `concatenate_many` once (`5ee03250c`) | Pairwise joins built K-1 ops that each copied everything gathered so far. The joined bytes are unchanged. |
| Legacy burst capture | Built only when `legacy_burst_takes_prefill_capture` holds: a Qwen4 target under MTP dispatch (`3ddf5661e`) | No other legacy arm hands the capture to an adapter, so it copied the prompt prefix on every request and was never filled, and a DFlash request without a history boundary was recorded as having had its prompt end stored. The tick slice is unchanged. |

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
| A follow-up chat turn on the same server, resuming from the prompt-cache entry the earlier MTP turn stored, differs from the classic server's follow-up turn | High | Fixed (`ecc29432f`) |
| Verify row groups, the shared-expert verify loop and the split MTP prefill joined pieces pairwise (K-1 ops, O(K^2) row copies) | Low | Fixed (`5ee03250c`) |
| The legacy burst built a prefill capture for every capture family, though only the Qwen4 MTP arm takes it | Low | Fixed (`3ddf5661e`) |
| No unit test for the legacy burst gate | Low | Fixed (`legacy_mtp_burst_declines_a_failing_exactness_verdict_before_drafter_io`) |
| `MLXCEL_GDN_CHAIN_PARITY=0` off Metal runs a Qwen4 verify block as the chunked scan while the probe declines by dispatch only above 32 rows | Low | Not changed: documented diagnostic escape hatch (#4228 and `docs/environment-variables.md` state that `0` forfeits exactness) |
| `Qwen4ExpModel::forward_layer_state` joins multi-row batch logits pairwise | Low | Not changed: pre-existing classic batched decode path, needs its own A/B |

## 4. Verification

All on GB10 (sm_121), release profile, `MLX_CUDA_ARCHITECTURES=121`.

- Lib tests filtered to `qwen4_exp`, `gated_delta`, `speculative_burst`, `dflash_target` and `speculative_exactness`, `--test-threads=1`, `MLX_ENABLE_TF32=0`: 458 passed, 0 failed, 15 ignored. After the follow-up-turn fix, `qwen4_exp` (313 passed), `gated_delta`, `dflash_target`, `speculative_exactness`, `speculative_burst`, `speculative_slice`, `mtp_prefill_capture`, `scheduler_burst_chat_turn`, `scheduler_burst_snapshot`, `prompt_end` and `burst_donation` pass with 0 failures.
- Final state, after `5ee03250c`, `3ddf5661e` and the legacy burst gate test: lib tests filtered to `qwen4_exp`, `gated_delta`, `speculative_burst`, `speculative_slice`, `mtp_prefill_capture`, `scheduler_burst`, `burst_prefill_capture`, `dflash_target`, `speculative_exactness`, `prompt_end` and `burst_donation`: 508 passed, 0 failed, 15 ignored. With the gate in `run_mtp_burst` disabled, `legacy_mtp_burst_declines_a_failing_exactness_verdict_before_drafter_io` fails. The server runs below were not repeated after `5ee03250c` and `3ddf5661e`.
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

- Follow-up turns. Before the fix, a two-turn conversation on oQ4e (turn 1 the English prompt, turn 2 adds its reply and the code-rewrite prompt) differed on turn 2 with the prompt cache on, while both servers adopted 85 of 142 tokens; with `--no-cache-prompt`, or turn 2 alone on a fresh server, it matched. Debug logs isolated the cause. The classic turn 1 stored its 34-token prompt end (`origin=Completion`), and the #1144 warm-up restored it and prefilled the 51-token delta to the 85-token history (`restored=34 delta=51`). The MTP turn 1 stored an 80-token end-of-generation entry written by verify and rollback, and the warm-up restored that (`restored=80 delta=5`). The two 85-token entries held different state.
- After the fix (`ecc29432f`), multi-turn chats, MTP against classic, prompt cache on, `max_tokens` 128:

| Run | Turns | Cached tokens per turn (both sides) | Replies |
|-----|-------|-------------------------------------|---------|
| oQ4e tick-slice, conversation A | 3 | 0, 85, 138 | identical on every turn |
| oQ4e tick-slice, conversation B (same server) | 3 | 0, 32, 181 | identical on every turn |
| oQ4e tick-slice, warm-up off on both sides (`MLXCEL_DISABLE_CACHE_WARMUP=1`) | 3 | 0, 34, 138 | identical on every turn |
| NVFP4 tick-slice, conversation A | 3 | 0, 62, 115 | identical on every turn |
| oQ4e legacy burst against classic with the warm-up off | 3 | 0, 34, 138 | identical on every turn (two runs) |
| Paced client (3 s between turns), oQ4e tick-slice, conversations A and B | 3 + 3 | A: 0, 85, 275; B: 0, 32, 273 | identical on every turn |
| Paced client, oQ4e legacy burst, conversations A and B | 3 + 3 | A: 0, 85, 275; B: 0, 32, 273 | identical on every turn |

  Every MTP server logged `Speculative burst completed` for each turn, and its debug log shows the snapshot set the classic server stores (prompt end at 34, warm-up `restored=34 delta=51`, boundary at 138). With the paced client every warm-up ran before the next turn on all three servers, and turn 3 resumed from a 275-token warm-up entry built on the boundary snapshot the MTP prefill captured. Without pacing, the legacy burst's turn 2 resumed from the 34-token prompt end instead of the 85-token warm-up entry (the warm-up was submitted 2 ms before turn 2 was admitted and runs only when the server is idle), so its reply differed from the classic turn 2 whose warm-up had run; it matches the classic server with the warm-up off.
- New tests: `qwen4_exp_prefill_capture_reads_the_boundary_state` and `qwen4_exp_prefill_capture_reads_the_prompt_end_state` (the copy equals the state after exactly the captured prefix, and the capture changes nothing the prefill produces, chunked or not), and `prompt_end_capture_burst_stores_the_prompt_end_and_no_end_of_generation_entry` (a scheduler burst under the prompt-end rule stores the prompt end and no prompt-plus-reply entry).
- CLI `mlxcel generate --draft-model` on the code-rewrite prompt matched the classic CLI run before the fix as well, because the CLI classic prefill has no prompt cache and no snapshot boundaries. After the follow-up-turn fix, the CLI MTP and `--prompt-lookup` text on oQ4e is still byte-identical to classic on three prompts (`[MTP acceptance: rounds=46 proposed=138 accepted=73 ...]` on the first).
- `cargo clippy --release --features cuda --lib --tests --bin speculative_bench -- -D warnings`, `cargo fmt --check`, `check_used_by.py` and `check_env_var_docs.py` pass.

**Merge gate (orchestrator, after merging main).** Main had added a batched DFlash row context (`dflash_rows.rs`, #4322) without the new `prefill_capture` field; it now passes `None`, as for every batched burst. On that head: the four contract checks, fmt and clippy (`--lib --tests --bin speculative_bench -D warnings`) pass; a 128-token code prompt is byte-identical to classic under MTP on oQ4e (35 rounds, acceptance 0.876) and NVFP4 (39 rounds, 0.761) and under prompt lookup on oQ4e (17 drafted rounds); the lib filters `qwen4_exp gated_delta speculative mtp_prefill_capture scheduler_burst burst_prefill_capture dflash` with ignored tests pass 681 of 684. The three failures are opt-in tests: two need their own checkpoint variables (the NVFP4 pack test then passes), and the Muse Glimmer batched-verify survey from #4322 exercises code this PR does not change.

## 5. Known Limits

- Which cached prefix a follow-up turn resumes from depends on whether its #1144 warm-up ran before the turn arrived, on a classic server too (unpaced, classic conversation B's turn 2 resumed from the prompt end and every turn 3 from its own boundary). Replies matched classic whenever both servers resumed from the same prefix. Unpaced, the legacy burst lost that race on turn 2 while the classic server won it, so the replies differed there.
- Metal: both capture predicates admit `qwen4_exp` on every backend, so Metal Qwen4 MTP turns now store the classic snapshot set too. Argued from code, not run: `insert_prompt_end_snapshot` and the burst donation have no backend condition, the warm-up restores the longest stored prefix of any origin, and #3040 measured decode-written rows diverging from a cold run on `Qwen3.8-Flash-Next-OptiQ-2bit` on M3 Ultra (`qwen4_exp_decode_tail_tests::a_decode_written_tail_differs_from_a_prefill_of_the_same_tokens` pins it), so the end-of-generation entry gap exists on Metal as well.
- The other prefill-capture families (Mellum, Nemotron-H, Qwen 3.5) still store the end-of-generation entry of a request without a history boundary (#3934), so after a first chat turn the warm-up restores verify-written rows there. Read from the code, not measured; the same mechanism as the gap fixed here for Qwen4.
- Nothing was run on Metal. The Metal paths keep the precise kernel and single-call projections, but the widened rollback tests, the bench's new probe, the server prefill partition (which now matches the cut classic serving makes) and the MTP turn's prompt-cache snapshot set need an Apple Silicon run.
- The 7-row grouping was measured only on sm_121. On other CUDA GPUs the probe decides per width.
- `MLXCEL_GDN_CHAIN_PARITY=0` off Metal gives up Qwen4 verify exactness; the probe declines by dispatch only above 32 rows. It is a diagnostic escape hatch.
- The prompt-lookup server run shows that replies match and the probe passed; no log line shows a verify round was taken on those two prompts.
