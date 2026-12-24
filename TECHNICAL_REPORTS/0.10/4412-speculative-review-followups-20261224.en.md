# PR #4412 - Resolve the speculative serving follow-ups from the #4388 to #4395 reviews

**Date**: 2026-12-24
**Status**: Complete (closes #4401)
**Languages**: Rust, Markdown
**Risk Level**: Low (one policy classification, one cache key, log behavior and a file split; no kernel or decode path changes)

## Executive Summary

Six minor findings from the reviews of #4388, #4389 and #4395 are resolved in one PR: a ModelOpt NVFP4 pack is now classified as NVFP4 by the draft block policy, the speculative exactness cache key carries the model family, a false history-boundary notice and a repeated Qwen 3.5 WARN are gone, the DFlash end-of-generation rule is documented as it behaves, and `mtp_policy.rs` is split into a directory module. Item 5 is a documentation correction, not a behavior change.

## 1. The six items

| # | Problem | Change | Test |
|---|---|---|---|
| 1 | The startup log called `Qwen4-35B-A3B-NVFP4` "a target quantized neither affine nor NVFP4": the ModelOpt export has no `format` in its config groups. | `classify_one_scope` falls back to `quantization_config.quant_algo`, then to `quantized_layers.*.quant_algo`. Any NVFP4 layer classifies the target as NVFP4, and `mode_name_to_quantization` stays the only string mapper. | `a_modelopt_mixed_precision_export_with_nvfp4_layers_classifies_as_nvfp4`, `a_modelopt_root_quant_algo_is_read_when_no_layers_are_listed` |
| 2 | `ProbeKey` held only block width, hidden size and layer count, so two architectures with equal dimensions shared a memoized verdict. | New `ProbeFamily` field, filled at all 15 construction sites (dense targets through `DenseSpeculativeBackbone::PROBE_FAMILY`). | `targets_of_different_families_with_equal_dimensions_do_not_share_a_verdict` |
| 3 | The once-per-process notice "stores no history-boundary snapshot" fired for a turn that had adopted the #1144 warm-up entry. | Admission records a turn whose adopted prefix covers its boundary (`prompt_cache_boundary_adopted`, cleared at release), and `burst_misses_history_boundary` returns false for it. | A new case in `burst_misses_history_boundary_only_for_snapshot_chat_turns`, `a_turn_whose_adopted_prefix_covers_its_boundary_is_recorded` |
| 4 | Off Metal, every legacy-burst Qwen 3.5 request logged WARN, and the fallback decline omitted Mellum and Nemotron-H. | WARN once per process, DEBUG afterwards. The accepted families are listed in `MTP_BURST_TARGETS`. | `qwen35_off_metal_decline_warns_once_for_consecutive_requests`, `mtp_burst_fallback_decline_names_every_accepted_family` |
| 5 | The issue asked DFlash bursts to store the prompt end, as MTP bursts do. | Documented, not implemented (section 2). | Existing Glimmer donation test |
| 6 | `mtp_policy.rs` was 1,539 lines, past the 1,500 mark in `docs/code-guidelines.md`. | Pure move to `mtp_policy/mod.rs` (1,014 lines), `hint.rs` (318) and `status.rs` (250), with glob re-exports keeping every path. | `mtp_policy` tests unchanged |

## 2. Why DFlash stores no prompt end

`run_dflash_on_target` prefills and verifies over caches it builds for the burst, not over the sequence's pool state, and runs the prefill through the target's `prefill_burst` with no `PrefillCaptureSink`. At the finish the pool entry reads offset 0, so the donation is declined as `state_offset_mismatch`: a request without a history boundary leaves nothing in the prompt cache, where classic serving leaves its prompt end. Storing it needs a sink threaded through every DFlash target's `prefill_burst` and a conversion of each target's cache type into the classic snapshot layout. That is too large for this PR and overlaps the DFlash files #4400 is rewriting. The reason is recorded in `docs/CONTINUOUS_BATCHING.md`.

## 3. Real-checkpoint evidence for item 1

On GB10, `mlxcel-server -m models/Qwen4-35B-A3B-NVFP4 --model-draft models/Qwen4-35B-A3B-NVFP4` logged `block_size=4, block_size_from=per-kind default, no measurement for sm_121 with an NVFP4 target`. With the DFlash2 drafter the width comes from the drafter's measured verify width, so the policy line does not appear there. The only measured table entry is `(sm_121, Affine)`, so the reclassification changes the log line and no resolved width.

## 4. Review findings fixed

Implementation review ([comment](https://github.com/lablup/mlxcel/pull/4412#issuecomment-8029845892)):

- The first version of the item 5 paragraph, and the `donate_finished_burst_cache` doc comment, said a B=1 DFlash burst keeps an end-of-generation entry for a request without a boundary. It stores none. Both were corrected (section 2).
- The admission wiring of item 3 had no test. `a_turn_whose_adopted_prefix_covers_its_boundary_is_recorded` covers a cold turn, a turn whose adopted prefix ends before its boundary, a regenerated turn that adopts its boundary snapshot, and the clear at release.
- `decline_reason`'s doc cited a `ProbeKey` premise that item 2 removed.

Security and performance review ([comment](https://github.com/lablup/mlxcel/pull/4412#issuecomment-8030847864)), no critical or high finding:

- A compressed-tensors `mixed-precision` export took the first group's format, so an FP8 group sorting ahead of an NVFP4 group gave `Other`. Any NVFP4 group now decides, matching the ModelOpt rule. Test: `a_compressed_tensors_mixed_export_with_an_nvfp4_group_classifies_as_nvfp4`.
- The `ProbeKey` and `decline_reason` comments said a server process serves one target. Router mode loads several, and the comments now state the limits.

## 5. Verification

GB10 (sm_121), CUDA release build, `MLX_ENABLE_TF32=0`, `--test-threads=1`, under `gpu-lock`: `cargo clippy --release --features cuda --lib --tests` clean; filtered lib runs of 129 and 153 tests at implementation time and 157 passed, 1 ignored (`survey_block_vs_chain`, needs a checkpoint) after the implementation review, all with 0 failures. `cargo fmt --check`, `make verify-used-by` and `check_cross_repo_refs.py` pass. Full CUDA gate: see PR body.

Not run: Apple Silicon.

## 6. Open follow-ups

- `ProbeKey` does not identify the weights. Same-family, same-dimension checkpoints with different quantization (for example `Qwen4-35B-A3B-NVFP4` and `qwen4-35b-a3b-oq4e-mtp`) share a verdict although it depends on the quantized kernel. Router mode reaches this, because `--model-draft` applies to every routed model. A weight-identity field has to be filled at every construction site, two of them in files #4400 is editing.
- `decline_reason` is keyed by block width, so in router mode `/v1/internal/mtp-policy` can show another target's reason. This predates the PR.
- A burst turn whose prefix was attached from an external prefix is not recorded as having adopted its boundary, so the notice of item 3 can still fire for it.
- DFlash bursts fall back to classic decode on any adopted prefix (`prefill_start_offset > 0`).
- `src/server/batch/mtp_policy_tests.rs` is 1,535 lines. Item 6 required the tests unchanged, and a split would rename their test paths.
