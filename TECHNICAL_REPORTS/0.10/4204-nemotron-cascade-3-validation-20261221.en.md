# Technical Report: PR #4204 - Nemotron-Labs-Cascade-3-30B-A3B on nemotron_h, and load-time expert stacking

**Date**: 2026-12-21
**Status**: Complete (closes #4161)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes how every unstacked Nemotron-H checkpoint stacks its experts at load; pre-stacked packs are unchanged)

## Executive Summary

Cascade-3 is a post-train of the Nemotron-3-Nano-30B-A3B base, and it was expected to run on the existing `nemotron_h` path with no code change. The 4-bit pack did. The upstream bf16 checkpoint did not: it loaded to 58.8 GB resident and then ran the 121 GB GB10 host out of memory on its first token. The cause was lazy expert stacking, which on CUDA ran inside the first forward and left a second copy of the expert weights in MLX's buffer cache. Stacking is now evaluated plane by plane at load. The PR also adds a gated real-checkpoint test, config and template fixture tests, and a docs entry.

## 1. Technical Decisions

- **Validation first, code only where a check failed.** Every 4-bit item (CLI greedy in thinking and instruct modes, server reasoning split streamed and non-streamed, a two-call tool round trip, a 32K needle prompt, EOS `[2, 11]`, the `time_step_limit` default, float32 SSM state) passed on the existing code, so no runtime change was made for them.
- **Third-party 4-bit pack.** mlxcel has no conversion tool, so `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` at `5f78366d` (plain affine 4-bit, group 64) was used and recorded in the docs.
- **Stack eagerly, per plane.** `NemotronHModel::sanitize_weights` now evaluates each `switch_mlp.fc1/fc2` plane right after `drain_numbered_expert_planes` builds it and clears the MLX cache once at the end. A plane's 128 per-expert sources are freed before the next plane is read, so their buffers are reused and the peak stays one plane above the weights. The lazy form had relied on a load-time eval that runs only on Metal.
- **Hypotheses ruled out.** The config's `"dtype": "float32"` key is read by nothing, and bf16 `A_log` does not promote the residual stream, which stays bf16 through Mamba, MoE and attention.

## 2. Changes during review

The first handback covered only the 4-bit pack. The orchestrator's bf16 vs 4-bit run then OOM-killed the host twice, so the unit was reopened. The developer reproduced the doubling with a real-dimension probe (10.22 GB of cache after the first forward for four MoE layers, 0.17 GB with the fix), added the fix and a CUDA regression test with a lazy control arm, and then ran the bf16 comparison under a memory guard. `pr-reviewer` found no CRITICAL or HIGH issue; its two MEDIUM findings (parity through the real chat route functions, and named sources for memory figures) were fixed.

## 3. Verification

- 4-bit on GB10: 16.56 GB resident, about 87 tok/s greedy decode, and a 32,822-token needle answered correctly in 146 s with a process peak of 18,986 MiB (Nano: same 146 s).
- bf16 after the fix: load 73.9 s, 58.82 GB resident, process peak about 70 GB, with the minimum free memory during load; generation coherent. bf16 and 4-bit share the first greedy token and then diverge, which is recorded as quantization drift.
- Tests: `cascade3` (16) and `nemotron_h` (125) filters, the other `sanitize_weights` users (`nemotron_h_mtp`, `nano_omni`, `nemotron_voicechat`), `switch_layers`, and `tests/cascade3_real.rs` under `MLXCEL_REQUIRE_MODELS=1`, all on CUDA. Clippy with `-D warnings`, `cargo fmt --check` and the report, used-by and env-var contract checks pass on the branch merged with main.

## 4. Known Limits

- Only a 32K prompt was run; the 1M `max_position_embeddings` is not validated. It sets the default per-request token budget and sizes no allocation.
- No MTP head ships in either checkpoint.
- Other families that stack experts lazily can hit the same doubling with unstacked bf16 checkpoints on CUDA. #4211 tracks a shared fix and a correction to the doc comment in `weight_materialize.rs`.
- The Nano 4-bit pack's bare `Infinity` in `config.json` makes the server fall back to a 4096-token default context. That is #4207 and does not affect Cascade-3.
