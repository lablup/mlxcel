# Technical Report: PR #3924 - Batch dense projections in the MTP block verify

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; closes #3912; measured on GB10 sm_121 only, `mlxcel-server --model-draft` not rerun)
**Languages**: Rust, C++ (CUDA custom kernel through MLX `fast::cuda_kernel`), Python and shell (one CI check)
**Risk Level**: Medium (a new CUDA kernel produces the logits of every Mellum and Nemotron-H block verify; the startup byte-identity probe still decides per checkpoint and `MLXCEL_GEMV_ROWS=0` restores the previous plan)

## Executive Summary

Issue #3912 assumed MLX's NVFP4 `fp_qmv` was not row-invariant and asked for a row-invariant overlay so the Nemotron-H MTP block verify could batch its projections. The PR found the premise wrong: the Nemotron 3.5 Super NVFP4 pack keeps its Mamba, attention, latent, router and LM head projections in BF16 (only the experts are NVFP4), and the new `fp_qmv_multirow_matches_per_row_bitwise` passes on the stock kernel. The real divergence on both checkpoints is the dense `matmul`, where `M == 1` takes MLX's `gemv_single` and `M > 1` takes cuBLASLt. Instead of an `fp_qmv` overlay the PR adds `mlxcel_core::gemv_rows`, a CUDA custom kernel that reads each weight row once for up to 16 input rows and reproduces `gemv_single`'s arithmetic per row, and routes the Nemotron-H and Mellum verify forwards' dense projections, router gate product and LM head through it. On GB10 the gate now serves the fully batched plan on both checkpoints, a Nemotron-H verify of 4 rows costs 1.61 classic decode steps (3.43 before, 4.00 for the chain), and the Nemotron-H drafter at block 4 decodes at 1.64 to 1.71 times classic on a code prompt and 1.30 to 1.39 times on a prose prompt. Mellum block 2 is level with classic decode (inside the null arm's spread), not a win.

---

## 1. Problem Statement

### 1.1 Background

PR #3911 (#3878) added a block verify for the Mellum and Nemotron-H bundled MTP heads, guarded by a per-width probe that serves only plans byte-identical to classic decode (#1201). On GB10 only the norms and the routed-expert gathers batched exactly, so the gate served `ROW_PROJECTIONS` and both drafters stayed below classic decode (Nemotron-H block 4: 11.4 to 11.7 tok/s against 13.3 to 13.7). The fully batched but inexact verify cost 1.68 steps at block 4 against 3.42 for the exact plan, which would have put the drafter about 1.5 times above classic. #3911's report attributed the Nemotron-H divergence to the NVFP4 `fp_qmv` kernel, and #3912 was filed against that kernel.

### 1.2 Existing Issues

- **The attribution was wrong.** The safetensors headers of the Nemotron 3.5 Super NVFP4 pack store every Mamba `in_proj` / `out_proj`, attention q/k/v/o, latent projection, router gate and the LM head as BF16 `[N, K]`. The only packed tensors are `switch_mlp.fc1` / `fc2` and `shared_experts.up_proj` / `down_proj`, the rows #3878 had already measured as equal. The survey's `KIND` lines on the loaded model report `dense` for the projections.
- **`fp_qmv` is row-identical.** It offsets each row inside one launch and picks `n_per_thread` from `K` and the base pointers, so its rows share one reduction order. The new test confirms it at the shared expert's shapes.
- **The dense product is not.** `Matmul::eval_gpu` sends `M == 1` to `gemv_single` and `M > 1` to cuBLASLt, which sum in different orders: 80 to 115 differing bytes for a Nemotron-H `in_proj` block, 220 to 454 for its LM head, 81 to 168 for the Mellum LM head.
- **Per-row projections double the weight traffic.** With projections per row the verify reads every dense weight once per row, and dense weights are most of a Nemotron-H step's traffic.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| The new kernel's rows differ from `gemv_single` on a shape, dtype or alignment the tests did not cover | High | Low (the startup probe compares the plan with classic decode steps on the loaded checkpoint and falls back to the next rung on any difference) |
| An MLX pin bump changes `gemv_single`'s lane width, walk or reduction | Medium | Low today (the kernel copies `mlx/backend/cuda/gemms/gemv.cu` at pin `6371f1ce`; a change makes the probe decline the batched plans, which costs speed, not correctness) |
| Users read Mellum as faster | Low | Medium (the record, the PR body and this report say level with classic) |
| The fast path is not reached on `mlxcel-server` | Medium | Medium (the server declines the B = 1 MTP burst on this host unless `MLXCEL_ENABLE_MTP_B1=1`; see 8) |

---

## 2. Technical Review

### 2.1 Locating the divergence

Three checks replaced the issue's step-1 hypothesis:

| Check | Result |
|---|---|
| Safetensors headers of the Nemotron 3.5 Super NVFP4 pack | Projections, router gate and LM head are BF16; only routed and shared experts are NVFP4 |
| `fp_qmv_multirow_matches_per_row_bitwise` (`ffi_tests.rs`), random NVFP4 weights at 4096 to 5376 and 5376 to 4096, group 16, BF16 activations, 2 to 4 rows, with and without the per-tensor scale | Rows bit-identical on the unmodified kernel |
| `block_matmul_differs_from_single_row_matmul` (`gemv_rows_tests.rs`) at the `in_proj` shape | Block and one-row `matmul` differ, which pins the cause |

No `qmm/fp_qmv.cu` overlay was written. The fix moved to the dense side.

### 2.2 The kernel

`gemv_rows.cpp` launches one warp per weight row with `blockDim = (32, 8)`, as `gemv_single` does, and keeps one fp32 accumulator per input row. Each point that fixes the bytes is taken from `gemv_single` at the pinned MLX:

- Elements per lane step: 4 when `K % 128 == 0` and both pointers are 4-element aligned, else 2 when `K % 64 == 0` and both are 2-element aligned, else 1. MLX picks it on the host; a custom kernel's launcher runs before inputs have device pointers, so the kernel body tests alignment. Row `m` of `x` starts `m * K` elements after row 0, and `n > 1` implies `K % 64 == 0`, so every row is aligned as the first.
- Summation order: lane `l` walks columns `n * l + 32 * n * i + j` in ascending order with `acc += (float)w * (float)x`, which NVRTC contracts to an FMA as nvcc does in MLX.
- Reduction: the `__shfl_xor_sync` butterfly from 16 down to 1, the same as `cg::reduce` on a float.
- One cast of the fp32 total to the output dtype.

The body is JIT-compiled per dtype and per row count through MLX's custom kernel port, so the first call at each width pays a compile.

Sub-operation survey on the real checkpoints, block against rows, K = 2, 3, 4, `MLXCEL_SDPA_DETERMINISTIC=1`:

| Sub-operation | Mellum | Nemotron-H |
|---|---|---|
| Attention q/k/v/o through `gemv_rows` | equal | equal |
| Attention `q_proj` through `matmul` | differs (5 to 15 bytes) | differs (8 to 24) |
| Mamba `in_proj` / `out_proj` through `gemv_rows` | n/a | equal |
| MoE latent projections through `gemv_rows` | n/a | equal |
| Router gate through `gemv_rows` | equal | indices and scores equal |
| LM head through `gemv_rows` | equal | equal |
| LM head through `matmul` | differs (81 to 168) | differs (220 to 454) |
| Routed experts and every other sub-operation | equal | equal |

### 2.3 Performance

Kernel time against cuBLASLt on the same products (Nemotron-H, 4 rows): LM head 5.11 ms against 5.26 ms, Mamba `in_proj` 1.01 against 1.05; four one-row products take 20.2 ms and 4.10 ms.

Probe verdicts with `MLXCEL_SDPA_DETERMINISTIC=1`: every rung (everything batched, everything but the router, the new everything-but-RoPE-and-router rung, norms and routed experts only) is equal at K = 2, 3, 4 on both checkpoints, so the gate serves everything batched.

Verify cost, one verify forward after a 64-token prompt, in classic decode steps (medians of 9, interleaved arms, `MLXCEL_SDPA_DETERMINISTIC=1`):

| Plan | Mellum K=2 | K=3 | K=4 | Nemotron-H K=2 | K=3 | K=4 |
|---|---|---|---|---|---|---|
| Decode-step chain | 1.65 | 2.35 | 3.30 | 2.00 | 2.99 | 4.00 |
| Norms and routed experts only (before this PR) | 1.62 | 2.16 | 2.81 | 1.82 | 2.63 | 3.43 |
| Everything batched (byte-identical) | 1.43 | 1.85 | 2.29 | 1.22 | 1.43 | 1.61 |

`speculative_bench`, B = 1, temperature 0, default attention (not the deterministic switch), three interleaved rounds of five arms, one process per arm, one `gpu-lock` for the sweep, tok/s per round. Nemotron 3.5 Super, block 4:

| Arm | `Write a quicksort in Python.` (152 tokens) | Default bench prompt (101 tokens) |
|---|---|---|
| Classic | 13.5, 13.7, 13.5 | 13.5, 13.5, 13.3 |
| Classic again (null arm) | 13.5, 13.5, 13.8 | 13.7, 13.2, 13.7 |
| Drafter, decode-step chain (`MLXCEL_MTP_VERIFY_BLOCK=0`) | 10.3, 10.2, 10.2 | 8.1, 8.2, 7.8 |
| Drafter, plan before this PR (`MLXCEL_GEMV_ROWS=0`) | 11.7, 11.6, 11.6 | 8.8, 9.3, 8.8 |
| Drafter, batched verify | 23.1, 22.4, 22.5 | 18.0, 17.5, 18.5 |

The code prompt reproduces #3878's rows (acceptance 79.3 percent, 2.38 accepted drafts per round), and the batched verify is 1.64 to 1.71 times classic round by round. On the prose prompt acceptance is 57.0 percent (1.71 per round) and the ratio is 1.30 to 1.39. The null arm moves at most 0.4 tok/s, and acceptance is identical in every drafter run of a prompt.

Mellum 2.1 12B, block 2, quicksort prompt, 256 tokens, acceptance 88.9 percent:

| Arm | tok/s |
|---|---|
| Classic | 44.8, 46.6, 45.8 |
| Classic again (null arm) | 46.2, 45.0, 46.4 |
| Drafter, decode-step chain | 42.0, 41.3, 41.5 |
| Drafter, plan before this PR | 43.9, 43.0, 43.0 |
| Drafter, batched verify | 46.5, 45.8, 46.6 |

The batched verify leads the old plan by 2.6 to 3.6 tok/s in every round, which is the established Mellum result. Against classic it is inside the null arm's 1.6 tok/s spread: level, not faster. A block of 2 emits about 1.9 tokens for 1.43 steps of verify plus the head step and the round loop, and the routed experts, which two tokens route separately, dominate a Mellum step.

Caveats: the numbers were taken on the branch on top of `53da2a7ec`, before merge commit `91cbcea53` brought main in; other build jobs shared the host (the null arms measure that); GB10 single-run decode is bimodal, so the tables give direction and round-by-round ratios, not a fixed speed-up.

### 2.4 Output identity

`mlxcel generate --temp 0 --show-reasoning` with `MLXCEL_SDPA_DETERMINISTIC=1`, generated text compared byte for byte:

- Nemotron-H, `-n 200`, `Write a quicksort in Python.`: classic, batched verify at block 4 (137 of 187 drafts accepted in 63 rounds, 50 rejected drafts rolled back) and the chain at block 4 are identical.
- Nemotron-H, a 3,360-character prompt: two classic runs and two batched runs at block 4 are identical (140 of 179 drafts accepted in 60 rounds).
- Mellum, `-n 256`: classic and the batched verify at blocks 2 (119 of 137) and 4 (155 of 299) on the short prompt, and classic and block 2 (108 of 147) on the long one, are identical.

### 2.5 Compatibility & Dependencies

- **Breaking Changes**: none. Decode keeps calling `matmul`; no MLX overlay changed.
- **New Dependencies**: none. The kernel is a `mlxcelverse` custom kernel with a CUDA port only (`.metal` and `.rocm` are null).
- **Kernel contract**: 2 to 16 rows for `gemv_rows::product` (the C++ entry takes 1 to 16), `x` and `w` the same dtype among bf16, f16 and f32, input rows laid out contiguously as a buffer of their own (the alignment condition in `gemv_rows.h`). Outside it `product` returns `None` and the caller uses `matmul` or the layer's own forward.
- **Fallbacks**: a quantized layer, a dense layer with an active LoRA term (`Linear::has_active_lora`, new) and a tied embedding with an active runtime LoRA keep their own forward. `gemv_rows_available()` is false off a CUDA GPU default device and with `MLXCEL_CUDA_DISABLE_GEMV=1`, which removes the gemv being reproduced.
- **Kill switch**: `MLXCEL_GEMV_ROWS=0` (also `false`, `no`, `off`), read once per process; documented in `docs/environment-variables.md`. With it off the forwards form dense block products with `matmul` and the probe falls back to the per-row plan.
- **Not run**: Metal and ROCm builds, CPU, CUDA parts other than sm_121 (the probe decides per checkpoint there), `mlxcel-server --model-draft`.

### 2.6 Code Quality

- **Test Coverage**: `gemv_rows_tests.rs` (233 lines) adds bitwise comparisons of every block row against one-row `matmul` at every dense projection shape of both checkpoints in BF16 at 2 to 16 rows (including the 131072-row head), at widths covering each lane step in bf16, f16 and f32, a test that pins the `matmul` divergence, a contract test (`product_declines_outside_its_contract`) and `linear_matches_the_layer_row_by_row`; these six are gated behind the `cuda` feature (`172c97dd8`), and `unavailable_off_cuda` runs on other builds. The LoRA fallback has no dedicated test. `mtp_block_verify_tests.rs` moves the existing inline tests out and adds `the_ladder_runs_from_most_to_least_batched`. The survey modules gain `gemv_rows` rows.
- **Technical Debt**: a hand copy of MLX's `gemv_single` arithmetic that must track the MLX pin; the CI dtype-key check counts it (12 kernels in scope, was 11).

---

## 3. Technical Decisions

### 3.1 Fix the dense product, not `fp_qmv`

**Context:** The issue prescribed an `fp_qmv` overlay. Step 1 showed `fp_qmv` already row-identical and the divergent products dense.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| `qmm/fp_qmv.cu` overlay as the issue asked | Matches the issue text | Fixes a kernel that is already correct; the divergence stays |
| Route `M == 1` through cuBLASLt as well, or a row-invariant kernel for both decode and verify (the Metal `mlxcel_core::row_invariant` contract) | One kernel for both paths | Changes classic decode bytes and speed on every model |
| **Chosen: a block kernel that reproduces `gemv_single` per row** | Decode untouched; verify reads each weight once | A hand copy of MLX's kernel arithmetic |

**Rationale:** The byte-identity contract is relative to classic decode, so the cheapest exact route is to make the block match the decode kernel that already runs. The PR records the deviation from the issue in the PR body and in an issue comment, and corrects the attribution in the benchmark record.

**Trade-offs:** Tied to the pinned MLX kernel; the probe turns drift into a slowdown rather than wrong output.

### 3.2 A JIT custom kernel with alignment tested in the body

**Context:** `gemv_single` chooses its lane width on the host from pointer alignment. An MLX custom kernel's launcher runs before device pointers exist.

**Rationale:** The kernel tests `K` and alignment in the body and instantiates per dtype and row count (`T`, `Rows` template arguments), so the accumulators stay in registers and the walk matches. Contiguous rows guarantee every row has row 0's alignment when `n > 1`.

**Trade-offs:** One NVRTC compile per dtype and width on first use; up to 16 rows.

### 3.3 Add a `ROW_ROPE` rung to the ladder

**Context:** MLX's CUDA RoPE uses a different kernel for one row than for several (#2191), so a host where RoPE batches inexactly could otherwise lose every batched projection.

**Rationale:** `ROW_ROPE` batches everything except RoPE and the router, between `ROW_ROUTER` and `ROW_PROJECTIONS`. On GB10 it probes equal but is not what runs: the gate serves `BATCHED`. Nemotron-H has no RoPE, so the rung matters for Mellum on other hosts.

**Trade-offs:** One more probe walk at startup when the higher rungs fail.

### 3.4 Form the router gate product outside `NemotronHMoEGate::forward`

**Context:** The Nemotron-H gate computes `matmul(x, w_t)` and then routes inside one method.

**Rationale:** `forward` is split into the product and a new `select(&gates)`, so the verify forms the product through `block_dense` and reuses the family's own routing. The decode path still calls `forward`, which now calls `select`.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
verify block, plan ROW_PROJECTIONS on GB10:
  norms, expert gathers over [1, K, ..]
  dense projections, router gate, LM head: K x one-row matmul (gemv_single), K weight reads

[After]
verify block, plan BATCHED on GB10:
  block_projection / block_dense / block_tied_head
    -> gemv_rows::linear / product / tied_head
         CUDA, dense, 2..16 rows, bf16/f16/f32 -> gemv_rows kernel: one weight read, gemv_single bytes per row
         otherwise (quantized, LoRA, MLXCEL_GEMV_ROWS=0, non-CUDA) -> layer forward / matmul
  cache writes, attention, Mamba conv/SSM: per position (unchanged)
decode step: matmul (unchanged)
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/lib/mlxcelverse/kernels/gemv_rows.cpp`, `gemv_rows.h`, `CMakeLists.txt`, `README.md` | The CUDA custom kernel and its launcher, contract and `gemv_rows_available()` |
| `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.{h,cpp}`, `src/lib/mlxcel-core/src/lib.rs`, `build.rs` | FFI `gemv_rows`, `gemv_rows_available`; build and rerun lines |
| `src/lib/mlxcel-core/src/gemv_rows.rs` | `available()` with the kill switch, `product`, `linear`, `tied_head`, `MAX_ROWS = 16` |
| `src/lib/mlxcel-core/src/layers.rs` | `Linear::has_active_lora` |
| `src/models/mtp_block_verify.rs` | `ROW_ROPE` rung, `block_projection`, `block_dense`, `block_tied_head`; module docs corrected |
| `src/models/nemotron_h_mtp_block_verify.rs`, `nemotron_h.rs` | Projections, gate product and LM head through the new helpers; `NemotronHMoEGate::select` |
| `src/models/mellum_mtp_block_verify.rs` | Projections, router gate and LM head (dense or tied) through the new helpers |
| `src/lib/mlxcel-core/src/ffi_tests.rs`, `gemv_rows_tests.rs`, `src/models/mtp_block_verify_tests.rs`, survey modules | Tests and survey rows |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`, `docs/environment-variables.md`, `docs/supported-models.md` | Corrected attribution, "After issue #3912" section, `MLXCEL_GEMV_ROWS`, updated family rows |
| `scripts/ci/check_kernel_dtype_keys.py`, `_test.sh` | Register the new kernel (12 in scope) |

### 4.3 Data Model Changes

None.

---

## 5. Learning Points

### 5.1 Check the weights before blaming a kernel

**Concept:** A quantized checkpoint is rarely quantized everywhere. Which kernel a layer takes depends on the tensor's stored dtype.

**Application in this PR:** "NVFP4 pack" led #3911 and #3912 to blame `fp_qmv`. Reading the safetensors headers and the loaded layers' `KIND` showed the divergent layers were BF16, which turned a kernel overlay into a different fix. This also corrects #3911's report (its 2.1 table, 5.1 and the `fp_qmv` key term), which this PR does not edit.

### 5.2 Reproduce the reference kernel instead of replacing it

**Concept:** Byte identity is relative. When the reference path (decode) must not change, the new path can copy the reference's arithmetic: lane width, walk order, FMA contraction, reduction tree and final cast.

**Application in this PR:** `gemv_rows` gives every block row `gemv_single`'s bytes while sharing the weight read, the opposite contract from the Metal `row_invariant` module, where decode and block both move to a new kernel.

### 5.3 A probe turns a fragile copy into a safe one

**Concept:** A hand copy of another library's kernel can drift.

**Application in this PR:** The per-width startup probe compares the served plan with classic decode on the loaded checkpoint, so drift (an MLX pin bump, another GPU) declines to a slower rung instead of producing different text.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `gemv_single` | MLX's CUDA kernel for a one-row dense product | The decode reference the new kernel reproduces |
| cuBLASLt | NVIDIA's GEMM library, used by MLX for `M > 1` | Sums in another order; the source of the divergence |
| `gemv_rows` | The new multi-row kernel and its Rust wrapper | Lets the verify batch dense projections exactly |
| `BlockVerifyPlan::ROW_ROPE` | New rung: everything but RoPE and the router batched | Fallback for hosts where RoPE batches inexactly |
| `MLXCEL_GEMV_ROWS=0` | Kill switch | A/B and rollback to the per-row plan |
| `MLXCEL_SDPA_DETERMINISTIC=1` | Deterministic decode SDPA on CUDA | Needed for long-prompt byte comparisons (#3898) |

### Related PRs/Issues
- Issue #3912: this work; closed by the PR, with step 1's result recorded in an issue comment.
- Issue #3878, PR #3911: the block verify, plan ladder and probe this PR builds on, and the `fp_qmv` attribution it corrects.
- Issue #1201: MTP byte-identity contract.
- Issue #725: the affine `qmv` multi-row overlay the issue cited as a model.
- Issue #1289: the Metal affine analogue.
- Issue #2191: CUDA RoPE one-row versus multi-row rounding.
- Issue #3898, PR #3908: cuDNN decode SDPA non-determinism.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 25 |
| Lines added | +1205 |
| Lines deleted | -109 |
| Tests added | `gemv_rows_tests.rs` (233 lines: 6 CUDA tests, 1 non-CUDA test), `fp_qmv_multirow_matches_per_row_bitwise` in `ffi_tests.rs`, `the_ladder_runs_from_most_to_least_batched`, new survey rows |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | `mlxcel_core::gemv_rows` kernel, wrapper and kill switch |
| Performance | 1 | Batched verify on both checkpoints; Nemotron-H drafter 1.3 to 1.7 times classic |
| Correctness record | 1 | `fp_qmv` attribution corrected in the benchmark record, env docs and module docs |
| Tests | 1 | Bitwise kernel tests, `fp_qmv` multi-row test, ladder test, survey rows |
| Documentation | 3 | Benchmark record section, `MLXCEL_GEMV_ROWS`, supported-models rows |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `dea879817` | update | batch dense projections in the MTP block verify |
| `afad5aa40` | docs | record the batched MTP verify result on GB10 |
| `172c97dd8` | test | gate the gemv_rows comparisons behind the cuda feature |
| `91cbcea53` | merge | origin/main into the branch |

---

## 8. Follow-up Actions

### Required
- [ ] Rerun `mlxcel-server --model-draft` for both families: byte identity against a server without a drafter, and throughput.
- [ ] Re-measure the `MLXCEL_ENABLE_MTP_B1` default for the server. The adaptive policy declines the B = 1 burst on this host unless it is set (#3878 record), which was right while the drafters lost to classic; Nemotron-H drafting now beats classic.

### Monitoring Required
- On an MLX pin bump, rerun `gemv_rows_matches_single_row_matmul_bitwise` and the probe; a change to `gemv_single` shows up as the gate declining `BATCHED`.
- Drafter tok/s against classic with n >= 3 interleaved rounds and a null arm before recommending Mellum drafting for speed.

### Future Improvements
- Not run: Metal and ROCm builds, CPU, CUDA parts other than sm_121.
- Mellum's limit is expert traffic per token, not projections; a further gain there needs shared expert reads across the block.

---

## Appendix

### A. Test Results
- From the PR body, on GB10: `fp_qmv_multirow` and `gemv_rows` 7 passed; `nemotron_h`, `mellum`, `mtp_block_verify`, `speculative_exactness` filters 181 passed, 8 ignored, under `gpu-lock`; clippy `-D warnings` (cuda), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, kernel dtype-key and port-dispatch checks clean.
- CLI byte identity as in 2.4.
- Final gate on the head merged with main: passed on 91cbcea53 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): kernel dtype-key, port-dispatch and NVRTC header checks green; clippy `-D warnings` (mlxcel and mlxcel-core, lib and tests) clean; mlxcel-core `fp_qmv_multirow gemv_rows qmv_multirow row_invariant` 15 passed plus 1 in mlxcel; mlxcel filters nemotron_h, mellum, mtp_block_verify, speculative_exactness, mtp_prefill_capture, scheduler_burst_snapshot_tests, speculative_burst 274 passed, 0 failed, 8 ignored (the `mtp_verify_subop` filter matched no lib test); contract checks and `cargo fmt --check` green
- CI at merge: branch runs cancelled by design; the merge gates on the local run.

### B. Performance Benchmarks
See 2.3 and `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` ("After issue #3912"). Single shared host; direction and round-by-round ratios.

### C. References
- Issue #3912 and its comment, the PR body of #3924, the benchmark record above, and the #3911 report (`TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.en.md`).
