# Technical Report: PR #4015 - Correct the fp_qmv attribution and the cuDNN decode arm comment

**Date**: 2026-12-14
**Status**: Needs Follow-up (draft at the time of writing; closes #3963; the CUDA build of the comment-only `.cpp` edit is left to the orchestrator gate)
**Languages**: Markdown, C++ (comment only)
**Risk Level**: Low (documentation and one source comment; no code change)

## Executive Summary

Two statements that later work disproved are corrected. The PR #3911 report (en and ko) blamed MLX's NVFP4 `fp_qmv` for the batched-verify row variance and called the Nemotron-H `in_proj` and LM head products NVFP4. PR #3924 showed those projections are BF16 in the pack, `fp_qmv` is row-identical, and the divergence is the dense `matmul` (`gemv_single` for `M == 1`, cuBLASLt for `M > 1`). The report now says so and cites #3924, while the lines that quote #3912 as filed keep their text and gain a note. The comment above `sdpa_deterministic_keeps_cudnn_decode` in the CUDA SDPA overlay no longer says the cuDNN decode arm was slower "wherever it was measured"; it now matches `docs/environment-variables.md`, including the 2.8K-key, 32/4/128 op-level exception.

---

## 1. Problem Statement

### 1.1 Background

The #3911 report explained why the MTP block verify could not beat classic decode on GB10: some products were not row-invariant between `M = 1` and `M = K`. It attributed this to NVFP4 `fp_qmv`. PR #3924 (closing #3912) found the premise wrong and shipped a dense-GEMV kernel instead. The #3911 report was left stating the earlier finding.

### 1.2 Existing Issues

- The #3911 `.en.md` and `.ko.md` named `fp_qmv` as the cause at lines 11, 56, 88, 200 and 224, and called the Nemotron-H `in_proj` and LM head NVFP4.
- The SDPA comment added by PR #3949 said `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE` "was slower than the vector route wherever it was measured". At op level one stream-K-off engine beat the vector route at 2.8K keys on the 32/4/128 shape (100 vs 148 us, `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`), and that was not followed up end to end. `docs/environment-variables.md` had already been corrected; the comment had not.

### 1.3 Risk Assessment

A reader of the #3911 report would look for a row-invariant `fp_qmv` and miss the dense `matmul`. A reader of the SDPA comment would skip a measured op-level win. Neither affects runtime behavior.

---

## 2. Technical Review

### 2.1 Report corrections

In both language files the executive summary, the sub-operation survey paragraph, the ceiling paragraph, the learning point and the key-terms row now name dense BF16 `matmul` as the cause, say `fp_qmv` is row-identical, and cite #3924. The survey paragraph states that the `in_proj` and LM head are BF16 and only the experts are NVFP4. The related-issues entry and the required follow-up for #3912 are kept as filed and gain a note that #3924 found the `fp_qmv` premise wrong.

### 2.2 SDPA comment

The comment now says the arm was slower end to end at every measured cell and at op level at 15.6K keys, and names the 2.8K-key 32/4/128 exception with its 100 vs 148 us figures and that it was not followed up end to end. The edit is inside `//` comment lines; no token outside a comment changed.

### 2.3 Compatibility

No behavior, API or build input changes. The `.cpp` file is an MLX overlay compiled in CUDA builds, so a comment-only edit still needs a CUDA compile as a safeguard.

---

## 3. Technical Decisions

### 3.1 Keep the as-filed quotes

The #3912 text in the Related PRs entry and the Required follow-up is what the issue said when filed. Rewriting it would hide the history, so it is kept and annotated.

### 3.2 Correct in place instead of adding an erratum

The #3911 report is the document readers consult for the verify cost model, so the claims are fixed where they appear, with the first-version error stated once in the executive summary.

---

## 4. Implementation Details

| File | Change |
|------|--------|
| `TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.en.md` | 7 lines corrected |
| `TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.ko.md` | same 7 lines corrected |
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp` | comment above `sdpa_deterministic_keeps_cudnn_decode` |

---

## 5. Learning Points

### 5.1 Check the weights before blaming a kernel

The #3911 attribution rested on the assumption that NVFP4 checkpoints use quantized kernels everywhere. Mixed packs keep some projections in BF16, so the dispatched kernel has to be confirmed from the loaded tensors. This is the same lesson #3924 recorded.

### 5.2 Corrections propagate to every copy

A finding corrected in one place (`docs/environment-variables.md`) was still wrong in a code comment and in the older report. A grep for the quoted phrase is the cheap check.

---

## 6. Further Learning

### Related PRs/Issues
- Issue #3963: this work; closed by the PR.
- PR #3911: the report corrected here.
- Issue #3912 and PR #3924: the `fp_qmv` premise and its refutation.
- PR #3949: added the SDPA comment and corrected the environment-variable doc.

---

## 7. Change Summary

3 files changed, 20 insertions, 18 deletions (report pair 7 lines each, one comment block).

---

## 8. Follow-up Actions

### Required
- [ ] Orchestrator gate: CUDA build confirming the comment-only `.cpp` edit compiles.

---

## Verification

- `grep -rn "wherever it was measured" src` returns nothing.
- No em dashes in the edited files.
- `cargo fmt --check`, `check_used_by.py` and `check_cross_repo_refs.py` pass.
- `check_env_var_docs.py` fails on `MLXCEL_KV_SCATTER_FP8_ENCODE` and `MLXCEL_SDPA`, in files this PR does not touch.

### Orchestrator gate

Orchestrator gate on 57ce0b6b9 (main merged in): `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, `check_technical_reports_layout.py` and `cargo fmt --check` pass. `check_env_var_docs.py` passes now because main fixed both variables in PR #4016 and PR #4029. The edited `scaled_dot_product_attention.cpp` was compiled with `cargo build --profile test-fast --features cuda -p mlxcel --lib` on GB10 (exit 0); the change is comment-only.

## Appendix

### C. References
- `TECHNICAL_REPORTS/0.10/3924-mtp-verify-dense-gemv-rows-20261213.en.md`
- `docs/environment-variables.md`
- `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`
