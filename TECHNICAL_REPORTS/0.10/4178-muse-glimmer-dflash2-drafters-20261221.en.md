# Technical Report: PR #4178 - DFlash2 drafters for Muse Glimmer

**Date**: 2026-12-21
**Status**: Complete (closes #4133, part of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new drafter family on Glimmer, new server and CLI routes, startup refusals replaced by acceptance rules; the drafter engages only where the exactness probe passes)

## Executive Summary

Muse Glimmer 1.0 and 1.5 now run `DFlash2DraftModel` drafters from SafeTensors: the z-lab 1.0 drafter (bf16), Meta's 1.5 INT4 assistant (`fractional_q4`), and MLX affine conversions. Under `MLXCEL_MTP_ALLOW_INEXACT=1` on M3 Ultra, 1.0 decodes at 76 to 83 tok/s with 3.3 to 3.6 accepted drafts per round, against 37 tok/s classic and 46 to 51 tok/s with the v1 assistant; 1.5 decodes at 42 to 58 tok/s against 24.5 classic. By default the drafter does not engage on this host, because the block-versus-chain exactness probe declines at every width.

## 1. Problem

Meta's 1.5 assistant is a DFlash2 drafter (one row per target tap, non-causal block), not the v1 assistant mlxcel already ran, so 1.5 had no speculative decoding and #4170 refused the drafter at startup.

## 2. Technical Decisions

- **Built on `raon_dflash2`**, not a parallel implementation. `output_multiplier` and `final_logit_softcapping` are applied in the target's order (`cap * tanh(x * m / cap)`), and an MLX affine `quantization` block threads a `DFlash2WeightQuant` to every linear.
- **`fractional_q4` drafter** (`src/loading/muse_glimmer_dflash2.rs`) reuses #4170's converter to load the 1.5 assistant as affine group 128.
- **Target hook.** `LanguageModel::feeds_dflash2_layer_outputs()` is true on both Glimmer wrappers; compatibility checks the tap depth, hidden size and vocabulary. The drafter runs its trained 16-row block and keeps the first n-1 proposals, as the ExecuTorch reference does. Default verify width is 8, the fastest measured.
- **B = 1 only.** `Drafter::drafts_batched()` is false for DFlash2, so these drafters stay out of #4171's batched windows.
- **Startup rules.** Main's blanket refusals are replaced by acceptance of the v1 assistant or a DFlash2 drafter on the VLM and text-only paths, with one refusal kept: the 1.0 v1 assistant on a 1.5 target.
- **1.5 runs through the VLM path** (#4177) with Q4 global-layer KV (#4175); the verify and rollback caches build from the same per-layer KV table.

## 3. Review Findings

- **Security, HIGH, fixed.** Sanitize now refuses checkpoints that would throw inside MLX and abort the process: wrong dtypes for quantized weights, scales, biases, norms or codebooks, a stray `.bias`, or a `.global_scale`.
- **Security, MEDIUM, fixed.** Packed-width arithmetic moved to i64; the server reads the DFlash2 flag once per drafter slot instead of re-reading `config.json` per queued head; every DFlash2 config read is bounded to 16 MiB regular files.
- **Review, LOW, fixed.** A drafter config read for every target family in the exactness check.

## 4. Verification (M3 Ultra, Metal)

- Exactness probe: declines at widths 4 and 8 (215958 of 404096 logit bytes differ), 12 and 16 (130173), and on 1.5 at width 8. Without the override the server falls back to classic decode and `mlxcel generate` exits with the verdict.
- Greedy equality under the override: 1.0 matches classic at widths 12 and 16 and diverges at near ties at widths 3 to 8; 1.5 diverges at every width. Emitted tokens are always the target's verify argmaxes, so divergence is verify numerics (#4172), not the drafter.
- Throughput, 256 tokens, two prompts: 1.0 width 8, 76.0 / 80.6 tok/s CLI and 77.2 / 82.7 server; 1.5 on the VLM path with Q4 KV, 58.3 / 42.2 CLI and 59.4 / 42.9 server (3.05 / 1.91 accepted). Record: `docs/benchmark_results/muse-glimmer-dflash2-m3ultra-2026-12-21.md`.
- Tests on the final merged tree: `server::batch` 790, `muse_glimmer` 182, `server::startup` 128, `loading::muse_glimmer` 13, `models::drafter_loader` 5, core `drafter::raon_dflash2` 31, `muse_glimmer_cli` 3, `mlx_test_guard_coverage` 6, `check_used_by.py`, fmt, clippy `-D warnings` on both crates.

## 5. Known Limits

- The drafter does not engage by default on M3 Ultra until the verify numerics are exact (#4172).
- Prefill captures every prompt row at the 5 taps although the drafter keeps only 2048 (the v1 path does the same).
- The 1.5 drafter binds the target's raw `lm_head` without the INT8 activation fake quant, which affects draft quality only.
- No numerics cross-check against the GGUF or ExecuTorch drafter was run; CUDA and Linux were not run.
