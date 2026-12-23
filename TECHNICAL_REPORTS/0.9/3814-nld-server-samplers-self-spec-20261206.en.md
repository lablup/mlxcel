# Technical Report: PR #3814 - Nemotron-Labs-Diffusion server modes, samplers, self-speculative decoding and ar_weight

**Date**: 2026-12-06
**Status**: Completed
**Languages**: Rust, C++, Python, TypeScript
**Risk Level**: Low

## Summary

Nemotron-Labs-Diffusion (NLD) ran block diffusion with the `native` sampler in `mlxcel generate` only. This PR ports the rest of mlx-vlm 0.8.1's `generate_blocks` surface and serves it. It adds four more transfer samplers (`fixed`, `confidence_threshold_ref`, `confidence_threshold_bound`, `cumulative_error`), `ar_weight` mixing, `linear_speculative` decoding with a LoRA draft, and `mlxcel serve --generation-mode ar|diffusion|linear_speculative` (also `mlxcel-server`). `ar` keeps the batched scheduler. The other two modes serve one request at a time on a new single-stream worker loop. Everything is checked against a fixture recorded from the mlx-vlm reference on a real 3B checkpoint. Two deviations were accepted by the maintainer and are recorded below: an own-gap token tolerance and block-commit cancel latency.

## Problem Statement

PR #3759 shipped the `native` sampler only, in the CLI only. The server could not choose a mode, the reference's other samplers and its self-speculative path had no mlxcel equivalent, and a checkpoint's `default_diffusion_threshold` never reached the engine. The issue also asked for evidence against the reference, not just plausible output. That needed a fixture with the reference's own confidences and a test that could separate a real defect from bf16 rounding noise.

## Change Summary

- Attention modes (`forward.rs`, `mod.rs`): `NldAttention { Eager, Fast }` and a third cache mode `ReadOnlyCausal` in the block forwards. `Eager` (f32 parity attention) stays for `native`. Everything else uses MLX's SDPA and prefills in one pass up to 2,048 tokens (`FAST_PREFILL_CHUNK`); `Eager` keeps the 512-token chunk.
- Samplers (`sampler.rs`, `sampling.rs`, `options.rs`): the four new samplers with the reference aliases and parameters. Threshold comparisons run on device in the confidence dtype, and ranks come from a stable host sort so ties order by position as the reference's `argsort` does.
- `ar_weight`: mixes the shifted causal hidden states into each denoising step.
- Self-speculative (`linear_spec.rs`, `lora.rs`): LoRA draft, causal verify, adaptive window. The `linear_spec_lora` adapter is loaded once and never fused. A missing or invalid adapter is an error naming its path. A `linear_speculative` server loads it before the worker starts and exits with that error instead of starting healthy and failing every request.
- Defaults: `--diffusion-threshold` has no flag default, so the checkpoint's `default_diffusion_threshold` reaches the engine (absent 0.9, explicit `null` 0.95). DiffusionGemma still resolves an unset flag to 0.9.
- Server (`nld_serve.rs`, `diffusion_worker_nld.rs`, `model_worker.rs`, `startup.rs`, `mlx_server.rs`, `main.rs`, `commands/serve.rs`): `--generation-mode` fixes the mode at startup. `diffusion` and `linear_speculative` run on `run_nld_worker_loop`, with queue admission following the resolved mode. Six NLD-only flags on `generate` and `serve`: `--diffusion-transfer-sampler`, `--diffusion-min-threshold`, `--diffusion-scaling-factor`, `--diffusion-num-to-transfer`, `--diffusion-max-transfer-per-step`, `--ar-weight`.
- Startup validation: refuses `--generation-mode` and the sampler flags on non-NLD checkpoints, with a draft model, `--tp-size`, `--node-role decode`, `--pp-auto`, `--pp-peer`, `--distributed-config`, and `--no-batch` (the legacy worker would drop them silently). A WebUI next-load profile runs the same validation and reports the reason.
- In-process server (`run.rs`, `in_process_client.rs`): `mlxcel run -p` and `mlxcel chat` pin NLD to `ar`, so a checkpoint whose `default_generation_mode` is not `ar` no longer makes the REPL decode by diffusion. One-shot `run -p --generation-mode diffusion|linear_speculative` stays on the `generate` flow.
- Input hardening: `--diffusion-scaling-factor` must be finite and positive at parse time. The LoRA loader rejects a rank that does not fit `i32`, a non-finite or non-positive `lora_alpha`, and a quantized `o_proj` with zero bits.
- Settings and WebUI: `ServerConfig` gained `nld_generation_mode` and `nld_diffusion`, classified read-only in the runtime-settings schema, with startup labels in en and ko.
- Oracle and tests: `scripts/nld_oracle_trace.py` writes the 650 KB fixture `testdata/mlx_vlm_reference_followups.json`. `tests_followups.rs` (synthetic) and `tests_real_followups.rs` (real checkpoint, ignored by default) cover the new surface. `docs/block-diffusion.md` documents the modes and flags.

## Technical Decisions

- One PR, as the issue prefers. The server part is about 700 of roughly 3,000 non-test lines, and the server tests need the same engine options as the sampler tests.
- Teacher-forced parity instead of free-running equality. Free-running comparison diverges at the first bf16 near-tie and says nothing after that. Teacher-forcing each step on the reference's own tokens scores every position, so 16,832 positions are compared instead of a prefix.
- Reveal rule on the reference's own confidences. All 1,040 comparing steps reproduce the reference's reveals exactly, so no tie-order allowance was needed. Steps that differ only appear when mlxcel's own confidence differs by a bf16 level.
- Fixture recorded with `MLX_ENABLE_TF32=0`. With MLX's CUDA default (TF32 on) the reference's own default run leaves the PR #3759 recorded tokens after 58, 8 and 10 tokens on prompts 2 to 4. The oracle script sets the variable and first requires those recorded tokens. Only the oracle depends on it: mlxcel's two real-model tests gave identical tallies with it at 0 and unset.
- Self-speculative drafts never overwrite a window's opening token. The reference fills every mask position, which also replaces an opening token equal to the mask id. The deviation is deliberate: that overwrite loses a committed token.
- An explicit `null` `default_diffusion_min_threshold` resolves to 0.5 as `generate_blocks` does (absent 0.45).
- Refuse at startup instead of dropping flags silently (`--no-batch`, parallelism flags). The legacy worker serves the checkpoint's default mode with engine defaults, as the issue specifies, so accepting the flags would lie.

## Accepted deviations

### Token tolerance (own-gap)

The issue allows a differing token only at a reference near-tie (margin at most 0.25). Merging `main` brought the CUDA RoPE kernel change (#3813), which shifted bf16 rounding and flipped one position (prompt 1, past the EOS) whose reference margin is 0.375. The test therefore also accepts a token when mlxcel's own logits put the reference's token within 0.25 of its pick, under these limits:

- Verify rows and accepted draft rows stay strict (reference near-tie only).
- The own-gap allowance applies to diffusion tokens, head picks and unaccepted draft rows.
- Each run and prompt has a cap of the measured count plus 2.
- Differing head picks are attributed (tie, own gap, unexplained).

Measured: 5 of 16,832 scored positions (that one position in five runs, an exact tie in mlxcel's logits), 1 of 412 draft rows (gap 0.25, not accepted), 0 verify rows, 0 accepted draft rows. The one differing head pick is at a reference near-tie. Float32 stayed identical across the merge. Attribution is an A/B on this branch: with `rope.cu` restored to its pre-#3813 version (`b2cf2a567`) the prompt 1 position is off a near-tie in none of the five runs, and with #3813 restored it is off a near-tie in all five.

### Cancel latency

The issue asks that a cancelled request stop within one denoising step. The worker checks for cancellation at every step, but the server only notices a client disconnect when it next writes tokens, which happens at a block commit. A cancel therefore takes effect at the next block boundary. A short request sent after a cancel was answered 1.07 s later in `diffusion` mode (0.33 s when run alone) and 0.28 s later in `linear_speculative` mode (0.48 s alone). This is the same disconnect plumbing LLaDA-2 uses. Per-step cancel would need a disconnect signal independent of token writes.

## Verification

GB10 (sm_121), CUDA, bf16 `nvidia/Nemotron-Labs-Diffusion-3B` at `0d51902d`, reference mlx-vlm 0.8.1 on MLX 0.32.4 with `MLX_ENABLE_TF32=0`.

- Reveal rule: all 1,040 comparing steps reproduce the reference's reveals exactly.
- Teacher-forced token differences: 602 of 16,832 scored positions, 597 at reference near-ties and 5 under the own-gap allowance. Confidences: 11,046 of 16,792 bit-identical, the rest within 0.252 in log space. The head's token after prefill and every reference commit matches in 52 of 53 picks, the other at a reference near-tie.
- `confidence_threshold_bound` takes 31, 27 and 18 reference steps on prompts 2 to 4, against `native`'s 50, 50 and 56.
- Self-speculative, per round: accepted counts differ in 0 rounds on all four prompts. Free-running output equals the reference and mlxcel greedy AR up to the first near-tie on every prompt.
- Float32 cross-check (`real_model_followups_match_mlx_vlm_end_to_end_in_f32`): all 28 runs identical end to end before and after the merge, and `mlxcel generate` on the float32 copy gives the same tokens and counts.
- Server, by hand on `mlxcel-server` at `786f8d74a`, temperature 0, text compared with `mlxcel generate --no-chat-template`: 4/4 equal in `diffusion` and `linear_speculative`; two concurrent requests serialize and both match the sequential text; `--max-queue-depth 1` with four concurrent gives 200, 200, 503, 503 (`server_busy`); without the flag the `BatchScheduler` starts and concurrent requests overlap; a missing `linear_spec_lora/` exits at worker start naming the adapter path; a checkpoint `default_diffusion_threshold` of 0.0 decodes prompt 2 in 3 steps against 51 with `--diffusion-threshold 0.9`; 16 startup refusal cases pass on the real binaries.
- Local gates on `786f8d74a`: fmt, workspace clippy with `-D warnings` on CUDA, and the NLD, `diffusion_worker`, `nld_serve`, `runtime_settings`, `cli_input`, `model_provider`, `startup` and `load_profile` lib tests plus the `generate_nld`, `run`, `serve` and `cli_server` bin tests.
- Orchestrator re-verification on the final head `786f8d74a` (which already contains current `main`): `check_env_var_docs.py` and `check_used_by.py` OK; `mlx_test_guard_coverage` 6/6; `models::nemotron_labs_diffusion` lib tests 59 passed against the real checkpoint; DiffusionGemma `generate` with no threshold flag still decodes correctly (the unset flag still resolves to 0.9).

## Not verified

- The full lib suite.
- The WebUI vitest suite (`startup-labels.test.ts`): no `node_modules` on the host. The Rust fixture test and `check_webui_contract.py` pass.
- The float32 end-to-end test was not rerun by the orchestrator, because it needs the float32 checkpoint copy, which was deleted. Its result is the author's, from before and after the merge.
- Metal, the 8B and 14B checkpoints, and quantized exports.
- Per-step cancel, which is the accepted deviation above.

## Learning Points

- When two implementations differ at bf16, teacher-force the candidate on the reference's tokens and score every position. Free-running comparison stops being informative at the first near-tie.
- A tolerance needs the logit scale and an attribution experiment. The own-gap allowance was justified by restoring the pre-#3813 `rope.cu` and watching the flip disappear in all five runs, not by the size of the gap.
- A reference fixture can depend on a numeric mode the reference does not advertise. Here TF32 changed the reference's own tokens, so the oracle script asserts the recorded tokens first.
- Reject unsupported flag combinations at startup. A worker that silently ignores a sampler flag produces plausible but wrong output.
- A cancel that is checked per step is still only as fast as the signal that reaches the worker. Here the disconnect is observed on token writes.
