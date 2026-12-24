# PR #4395 - Batch the Qwen4-Exp dense verify rows and decline slow NVFP4 MTP

**Date**: 2026-12-24
**Status**: Complete (closes #4336)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes the CUDA verify path of Qwen4-Exp and the server's MTP policy for one checkpoint layout)

## Executive Summary

On GB10 the ModelOpt NVFP4 pack of Qwen4-35B-A3B ran MTP at about 0.6x classic decode. Its dense bf16 projections and LM head were multiplied one row at a time in the verify block. They now go through the `gemv_rows` kernel, which reads each weight once per block and keeps decode's bytes. MTP rises to about 0.91x classic. That is still not a gain, so the server declines MTP for this layout at startup without profiling, and `mlxcel generate` warns.

## 1. Problem

PR #4295 measured the NVFP4 pack as a net slowdown with MTP (paired deltas -9.83, -7.47 and -11.90 tok/s at acceptance 0.726) and did not profile why. The pack quantizes only the routed experts. Off Metal, a verify block ran every dense projection, the shared expert and the LM head one row per call to keep the bytes of the single-row `gemv`, so a block of K rows read each weight K times.

## 2. Cost breakdown

GB10 (CUDA sm_121), `MLX_ENABLE_TF32=0`, 77-token prompt, median of 5. One verify forward with one eval, in classic decode steps (classic step 41.16 ms before, 40.65 ms after):

| Width | Before (`MLXCEL_GEMV_ROWS=0`) | After |
|---|---|---|
| 2 | 1.92 (79.15 ms) | 1.49 (60.56 ms) |
| 4 | 3.17 (130.47 ms) | 1.80 (72.98 ms) |
| 8 | 5.53 (227.79 ms) | 2.52 (102.53 ms) |

Stage times at width 4, in ms. Each category is evaluated on its own for all 40 layers, so the rows sum to more than the single forward.

| Stage | Before | After |
|---|---|---|
| GatedDeltaNet dense projections | 39.18 | 10.29 |
| Hyper-connection dense projections | 20.29 | 7.16 |
| LM head | 18.04 | 5.02 |
| QSA dense projections (still per row) | 10.91 | 11.06 |
| Routed experts (NVFP4) | 11.24 | 10.95 |

The dense rows grew linearly with the width while the routed experts stayed nearly flat. What still grows after the change is the per-position QSA attention and the GatedDeltaNet recurrence. The full split is in the [issue comment](https://github.com/lablup/mlxcel/issues/4336#issuecomment-8020484634).

## 3. Throughput: null arm and paired deltas

CLI, code prompt, 256 tokens, temperature 0. The arms (classic A, classic B, MTP) are interleaved with a rotating order, one `gpu-lock` hold per set, with sibling builds on the host. Acceptance is 0.615 at block 4. Set 1 (rounds 1 to 3) used the branch before the decline was added, set 2 (rounds 4 to 7) the branch with it.

| Round | Classic A | Classic B | MTP | Null (A - B) | MTP - classic mean | MTP on main |
|---|---|---|---|---|---|---|
| 1 | 25.85 | 26.39 | 23.69 | -0.54 | -2.43 | 15.18 |
| 2 | 27.33 | 23.60 | 24.74 | +3.73 | -0.73 | 16.09 |
| 3 | 21.26 | 25.80 | 23.30 | -4.54 | -0.23 | 18.68 |
| 4 | 26.51 | 27.97 | 22.06 | -1.46 | -5.18 | - |
| 5 | 26.19 | 14.85 | 23.37 | +11.34 | +2.85 | - |
| 6 | 27.06 | 26.03 | 22.41 | +1.03 | -4.13 | - |
| 7 | 21.73 | 24.71 | 22.77 | -2.98 | -0.45 | - |

The issue comment and PR body list +0.28 for round 2; the arm values give -0.73, which is what this table shows. The null arm spans -4.54 to +3.73 tok/s (excluding the round 5 host outlier). MTP never beats the faster classic arm of its round. Means: MTP 23.19 tok/s against classic 25.42 with the outlier excluded, about 0.91x. Against MTP on main the branch gains 8.51, 8.65 and 4.62 tok/s.

## 4. Decision

- **Keep the batched dense verify.** `decode_equivalent_projection` and `verify_rows` use `gemv_rows::try_linear` / `try_tied_head` on CUDA and fall back to one row per call where the kernel declines (Metal, other backends, more than 16 rows, mismatched dtypes, active LoRA, `MLXCEL_GEMV_ROWS=0`). The shared expert takes the same path.
- **Decline where MTP cannot win.** `Qwen4ExpModel::mtp_verify_slower_than_decode` is set off Metal when every layer's mixer projection is dense and its routed experts are quantized at 4 bits or fewer. The adaptive policy settles to a `KnownSlower` decline: no profiling, no hint read or written, `samples: 0` with the reason in `decline_detail`. The static gate (`MLXCEL_MTP_ADAPTIVE=0`) declines too, the CLI warns, and `MLXCEL_ENABLE_MTP_B1=1` still forces the burst.
- **Not extended to other layouts.** The FP8 build (8-bit experts) and the bf16 build (dense experts) were not measured and keep adaptive profiling.

## 5. Exactness

The family-path probe passes at drafter widths 2 to 8 at three prompt lengths on `Qwen4-35B-A3B-NVFP4` (21 of 21) and `qwen4-35b-a3b-oq4e-mtp` (21 of 21). All 24 CLI logs behind section 3 (classic, MTP on the branch, MTP on main) have the same generated text once the stats and warning lines are removed.

## 6. Review and security changes

Implementation review ([comment](https://github.com/lablup/mlxcel/pull/4395#issuecomment-8023595369)): the decline key was narrowed to routed experts of 4 bits or fewer; the LoRA and bias logic copied from `gemv_rows` was replaced by `try_linear` / `try_tied_head`; a duplicate projection helper was removed; a known-slower pairing now gets no hint store; the CLI warning claims byte identity only once the probe has passed; a test that depended on the probe outcome was fixed; the decline key moved to `qwen4_exp_verify_cost.rs`. Security and performance review ([comment](https://github.com/lablup/mlxcel/pull/4395#issuecomment-8024489529)): no critical, high or medium finding; docs were scoped to CUDA and to the LM head (the pack's head is not tied), and the ignored profiling test no longer panics on bad environment values.

## 7. Verification

**Server check of the final binary (head `828d3aa14`).** `mlxcel-server -m models/Qwen4-35B-A3B-NVFP4 --model-draft models/Qwen4-35B-A3B-NVFP4` on GB10 with a fresh `MLXCEL_CACHE_DIR`, no `--ctx-size`, two temperature-0 chat requests (both HTTP 200). The exactness probe passed at block 4 and the log then reports `declining ... without profiling`. `/v1/internal/mtp-policy` gave `state: settled`, `verdict: decline`, `mtp_enabled: false`, `samples: 0` and the reason in `decline_detail`, both before and after the requests. No speculative burst ran (0 burst lines) and the cache directory holds no `mtp-policy` hint.

GB10, CUDA release build, `--test-threads=1`, `MLX_ENABLE_TF32=0`: the filtered lib run of the security review (`qwen4_exp gated_delta speculative_exactness mtp_policy scheduler_mtp_known_slower gemv_rows --skip honest`) gave 450 passed, 0 failed, 16 ignored. At finalization, `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `make verify-used-by` and `make verify-env-var-docs` are clean.

Not run: Apple Silicon (the Metal paths are unchanged and both the kernel and the decline are gated off there), the FP8 checkpoint (only its MoE block test), server throughput, bins test suites and integration tests.

## 8. Follow-ups

- Batching the QSA projections out of the per-position loop, then the GatedDeltaNet recurrence, is the next lever for verify cost.
- `src/server/batch/mtp_policy.rs` is 1,539 lines, past the 1,500 mark in `docs/code-guidelines.md`; splitting it is a separate refactor.
