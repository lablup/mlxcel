# Technical Report: PR #4116 - Check MLA per-head planes against config dims at load

**Date**: 2026-12-19
**Status**: Complete (closes #4115; ten real checkpoints loaded, none for Bailing or Omoikane)
**Languages**: Rust, Markdown
**Risk Level**: Medium (load-time checks across twelve model families; a wrong expected shape would refuse a real checkpoint)

## Executive Summary

MLA models load per-head projection planes (`embed_q`, `unembed_out`, and DeepSeek V4 `wo_a` / V4.1 `o_a_proj`) whose shapes nothing compared with the model config. A plane that was consistent with its own scales but had the wrong head count or width loaded, then MLX threw inside `quantized_matmul` or `matmul` at the first forward pass, which ends the process. These planes are now checked against the config at load. Dense planes must be 3-D floating point, and the MLA absorb fold reuses the packed-plane checks from the core loader.

## 1. Problem

Found in the security review of PR #4114 and filed as #4115. None of the three items is an out-of-bounds read; each is a process abort from a malformed checkpoint.

- **Config dims (MEDIUM).** No check of the planes against `num_attention_heads`, `kv_lora_rank`, `qk_nope_head_dim`, `v_head_dim` in any MLA family. Only `decompose_kv_b_proj` checked, and only on its own path.
- **Dense planes (MEDIUM).** A 1-D or integer `embed_q.weight` loaded and aborted in `swap_axes` or `matmul`.
- **Absorb fold (LOW).** `quantized_fold` built `QuantizedMultiLinear::new` from `kv_b_proj` slices without the uint32 and width checks.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Where the check runs | After loading, on the stored layer, in one free function in `layers_mla_plane.rs` that the core `MultiLinear` and kimi's private `MultiLinear` both call |
| Quantized width | Unpacked at the bits the loader resolved, so per-path overrides (Xing4.0 8-bit MLA planes under a 4-bit default) keep loading |
| Expected shapes | Derived per call site from the forward code: `[heads, kv_lora_rank, qk_nope]` and `[heads, v_head, kv_lora_rank]` for most families; `[o_groups, o_lora_rank, heads / o_groups * head_dim]` for DeepSeek V4 and V4.1; GLM-5 Next uses its whole query head as `qk_nope` |
| Bailing | Already validated before load in `validate_weights`; the reviewer removed a second check the first draft added |
| Arithmetic | i64 throughout, `bits <= 0` refused before the division, so hostile config values cannot wrap or divide by zero |

## 3. Verification

**Developer:** every new refusal test fails with the checks stubbed out; honest dense, 4-bit and 8-bit-override pairs load and run.

**Reviewer:** loaded and generated from ten real checkpoints with the PR binary (Raon nano, GLM-4.7 Flash, two Xing4.0 variants, Kimi Linear 48B, LongCat Flash Lite, DeepSeek V4 Flash, GLM-5.3 Flash, DeepSeek V4.1 Flash 2-bit, DeepSeek V3.2). No false refusal. Also removed the duplicate Bailing check and hardened the Omoikane `kv_b_proj` split against a non-matrix or integer source.

**Security checker:** no CRITICAL or HIGH finding; overflow, check ordering and load cost reviewed. **Finalizer:** added the `quantized_fold` row-guard test and moved its arithmetic to i64.

**Orchestrator:** fmt, clippy with `-D warnings` on both crates, five CI scripts, `mlx_test_guard_coverage`, core `layers::` and `mla::`, and the lib tests of every touched family pass on Metal.

Not run: CUDA, Linux, the workspace-wide suite, Bailing or Omoikane checkpoints.

## 4. Known Limits

- `UnifiedLinear` has no uint32 packed-weight check. A float-packed `kv_b_proj` still aborts at the first DeepSeek V2 forward, now on the unfused path rather than in the fold. MLX refuses it before any kernel runs, so it is an abort, not an out-of-bounds read. The fix belongs in the shared loader every linear uses.
- The test-only `bailing_mla_parity_oracle` loader is unchecked.
- In the reviewer's 4-token load check, DeepSeek V3.2 repeated "Hello". This PR changes no forward code; the output was not compared with main.
