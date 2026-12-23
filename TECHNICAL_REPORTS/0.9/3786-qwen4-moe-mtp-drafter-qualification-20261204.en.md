# Technical Report: PR #3786 - Qualify the Qwen4-35B-A3B embedded MTP head as a drafter

**Date**: 2026-12-04
**Status**: Open draft (closes #3769)
**Languages**: Rust (config guards, new test modules), Markdown (docs)
**Risk Level**: Low. No decode path changed. Two new config refusals fire only on a head configuration that no released checkpoint uses. The MTP gate behavior for the family is pinned by a test, not changed.

## Summary

After #3767 and #3768 the embedded MTP head of Qwen4-35B-A3B (`qwen4_moe`) already loaded through the `qwen4_exp` drafter: auto-detection, the index-filtered head load, the derived config and the `NoEmbeddedMtpHead` refusal worked on the first real run. The gap was qualification, not a runtime bug. Nothing proved that the head config derived from the target equals what the target itself resolves, nothing exercised the real public layouts, the B=1 gate for this family was unpinned, and the docs still called the head "detected but not qualified".

This PR adds the tests, two config refusals, a log tweak, docs, and real-checkpoint evidence. Correctness is byte-identical to classic decoding on both builds tested. Throughput was measured on one host only and is indicative.

## 1. What changed

- **Config tests** (`src/models/qwen4_moe_mtp_config_tests.rs`). The head config is derived from the committed `Qwen/Qwen4-35B-A3B` `config.json`. Experts, top-k, `hc_lowrank`, the indexer shape, `norm_topk_prob` and rope must equal the target's own resolution, and each must move when the config is perturbed. The FP8 `quantization_config` yields block 128 with mxfp8 experts, and a 64 block is refused. The oQ `mtp.*` overrides keep their stripped names, the `mode` key and group 128 on the shared expert.
- **Two refusals** (`qwen4_exp_mtp_config.rs`). The head refuses `mtp_use_dedicated_embeddings: true` and a non-null `mtp.mtp_use_hidden_state_from_layer` by name, because either would feed the head the wrong embedding or hidden state. Absent, `false` and `null` are still accepted. The check runs inside `Qwen4ExpMtpConfig::from_json`, so both the split-directory path and the embedded-head path reach it, and it fails closed for any other value, including the string `"true"`. Every released config (`Qwen/Qwen4-35B-A3B`, `-FP8`, `-oQ4e-mtp`, `-4bit`, `-4bit-text`, and the Qwen3.8-Flash-Next target and drafters) passes.
- **Checkpoint tests** (`src/models/qwen4_moe_mtp_checkpoint_tests.rs`, ignored by default). They load the head alone from each public layout and check that the `-4bit` builds are refused as `NoEmbeddedMtpHead`. They run with `MLXCEL_REQUIRE_MODELS=1` so a missing checkpoint fails instead of skipping.
- **GPU generation gate test.** The `qwen4_exp` / `qwen4_moe` target is batch-capable, so the B=1 MTP gate (#1217) defaults off on Apple GPU generations 13 and 14 (M1, M2) and on from generation 15 (M3). An ambiguous adaptive profile falls back to that default. Without `--draft-model` no drafter is resolved, so a default run never drafts. An explicit `--draft-model` on `generate`, or `MLXCEL_ENABLE_MTP_B1=1` on the server, still forces MTP. The gate is generic: `MtpPolicy::initialize` and `mtp_b1_should_run` read `supports_batching()` from the loaded model.
- **Text.** The auto-detect log names the `model_type`. The `--draft-model` help in `src/main.rs` and `src/bin/mlx_server.rs`, a new MTP row in `docs/supported-models.md` and a sentence in `docs/mtp-policy-api.md` cover `qwen4_moe`. The "detected but not qualified" clause is removed from the refused-or-out-of-scope line, which is the only edit there, to stay clear of the concurrent #3785 rewrite of that sentence. Neither doc has a Korean counterpart in the repository.

## 2. Validation matrix

All runs: M1 Ultra, 128 GB (Apple GPU generation 13). `mlxcel generate -m <dir> --draft-model <dir> -n 256 --temp 0 --show-reasoning`, no `--draft-kind`, compared byte for byte with a standalone classic run on an English, a code and a Korean prompt.

| Build | Probe | Acceptance en / code / ko | MTP tok/s | Classic tok/s | Head as stored |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B-FP8` | passes at block 4 | 0.354 / 0.569 / 0.346 | 11.97 / 15.84 / 12.11 | 19.28 / 20.32 / 20.59 | 1565 tensors, 912,139,776 B |
| `oQ4e-mtp` | fails under `qmv_wide`, passes without it | 0.424 / 0.622 / 0.390 | 41.13 / 55.14 / 41.21 | 45.11 / 44.54 / 44.61 | 76 tensors, 510,062,208 B |

- Output is byte-identical to classic on all three prompts for both builds.
- The tok/s columns are M1-only and indicative. M1 is a known MTP-unfavorable host: Qwen 3.8 27B with its own head runs at 0.98x there against 1.63x on M5 Max and 1.67x on M3 Ultra at the same acceptance (`docs/benchmarks.md`). The MoE expert union of a 4-wide verify adds to that cost. Another build shared the host during the matrix, so this is not a quiet-host benchmark. This PR makes no claim about M3 or M5, in either direction.
- `oQ4e-mtp` was run with the FP8 build's `tokenizer-compat` tokenizer, whose `tiktoken.model` is identical modulo CRLF.
- Peak footprint: FP8 75.5 GB against 68.0 GB classic; oQ4e 36.0 GB against 35.2 GB.
- Head-only load of the official bf16 build: 31 tensors, 1,717,249,536 B, with the fused `gate_up_proj` split at load.
- Server: `mlxcel-server --model-draft <dir>` with streaming chat reproduces the classic `generate` bytes (reasoning and content) on all three prompts for both builds, for the responses where the head drafted.
- Adaptive policy: it settles to DECLINE after 4 profiling requests. FP8 measured a verify round of 141.3 ms against a 52.7 ms classic step, estimated speedup 0.73, decline zone. oQ4e estimated 1.14, ambiguous zone, which falls back to the static default (off).
- `--draft-kind mtp` on `Qwen4-35B-A3B-4bit-text` is refused with the `NoEmbeddedMtpHead` message. Without a kind the directory resolves to the default fallback.

## 3. Negative control

An uncommitted patch that zeroes the target streams fed to the head drops English acceptance from 0.354 to 0.007 (FP8) and from 0.424 to 0.005 (oQ4e), while the output stays identical. That shows the acceptance numbers depend on the head receiving the target's real streams, and that a wrong head input costs speed, never correctness, because verification is exact.

## 4. Tests

- `cargo test --profile test-fast --features metal,accelerate --lib qwen4_moe -- --test-threads=1`: 23 passed, 2 ignored.
- `--lib qwen4_exp_mtp`: 20 passed, including the gate test.
- The two ignored head-load tests pass with `MLXCEL_REQUIRE_MODELS=1`.
- Clippy and fmt are clean.

## 5. Review outcome

The implementation review found no blocking issues. Fixed in the PR: the gate test comment grouped M1 and M2 as one generation (they are 13 and 14), a comment that read as a throughput claim for M3 and M5 was reworded to the decline-zone rule, and the PR body now says "no decode path changed" because two refusals are new. The security and performance review found no CRITICAL, HIGH or MEDIUM items. Two LOW items were left: the refusal messages interpolate the offending JSON value unbounded, as the neighboring `mtp_num_hidden_layers` and `block_size` errors already do, and a non-object `text_config.mtp` skips the hidden-state check, a shape no released config has.

## 6. Pending

- The `oQ4e-mtp` build needs the FP8 build's tokenizer because it ships only a tiktoken model; a native tokenizer is tracked in #3770.
- A full bf16 target run (93 GB on a shared 128 GB host). Only the head was loaded from the bf16 build.
- Throughput on Apple GPU generation 15 and later (M3, M4, M5). Until it is measured, the docs state the M1 numbers as M1-only.

## 7. Follow-ups

- A classic `mlxcel-server` with no drafter differs from offline classic `generate` on the code prompt for both builds, while the MTP server matches `generate`. The difference is independent of MTP, was not re-run here, and deserves its own look at the classic server path.
- The prompt-cache snapshot donation is skipped after MTP bursts. Not changed here.
