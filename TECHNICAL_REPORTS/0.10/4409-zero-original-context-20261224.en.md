# PR #4409 - Reject a zero original context in Ministral scaling

**Date**: 2026-12-24
**Status**: Complete (closes #4402)
**Languages**: Rust
**Risk Level**: Low (a load-time check; valid configs compute the same values)

## Executive Summary

A Ministral 3 or Mistral 4 config with `original_max_position_embeddings: 0` loaded without an error and computed NaN. It is now a load error that names the key. No published checkpoint is known to have this value.

## 1. Problem

Both models multiply queries by `1 + beta * ln(1 + floor(pos / original_max_position_embeddings))`. With 0 in the divisor, position 0 gives NaN and every later position gives infinity. On Ministral 3 this happened even with a beta of 0, since zero times infinity is NaN. The Llama 3 route behind the Mistral 3 VLM already refused such a config (#4358).

## 2. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Where to check | The `from_weights_with_prefix` constructor of each model | Every load route passes through it, including Nemotron embedding, decision and diffusion and the ERNIE-Image text encoder |
| What to check | `Llama4QueryScale::check`, shared with the Llama 3 route | The routes refuse the same configs |
| Beta of 0 | The factor is exactly 1, and 0 is accepted for a plain rope | The value is unused there |
| YaRN on Ministral 3 | 0 is refused even with a beta of 0 | YaRN takes the logarithm of the original context |
| Mistral 4 formula | Its private copy is gone | The two were identical |

**Not changed**: a config with both a flat `rope_scaling` and `rope_parameters`. The report for PR #4378 lists its dropped beta as a known limit. That was a misjudgment: transformers' `convert_rope_params_to_dict` also replaces the nested block as a whole, and mlxcel follows it on purpose (#4245).

## 3. Verification

- The three new tests failed before the fix: the scale was `[NaN, NaN, NaN]`, and both models loaded.
- The full local ROCm gate passed on gfx1151 (ROCm 10.0.0), run one step at a time: static checks, clippy, smoke tests, and 231 test binaries with 22,086 passed, 0 failed and 700 ignored. Tests whose checkpoint is not on this host skip, including those for Nemotron Decision 8B.
- Not run: Metal and CUDA. The change is host-side Rust with no backend code.
