# Technical Report: PR #4212 - YaRN and generalized LongRoPE scaling in the OpenXLA emitter

**Date**: 2026-12-21
**Status**: Complete (closes #4195, part of epic #4202)
**Languages**: Rust (`mlxcel-core`, OpenXLA StableHLO emitter, MLX model RoPE helpers, tests)
**Risk Level**: Medium (new RoPE tables enter compiled graphs for previously refused checkpoints; the MLX path keeps its arithmetic but now calls it from a shared module)

## Executive Summary

The OpenXLA emitter accepted plain RoPE, llama3 scaling and the Phi4MM always-long LongRoPE table, and refused everything else by name. OLMo 3.1 (yarn) and Phi-3.5-mini (longrope with a short and a long table) were refused on RoPE alone. This PR adds `RopeScaling::Yarn`, generalizes `RopeScaling::LongRope` to carry an optional short table, lifts transformers 5 `rope_parameters` blocks before reading RoPE keys, and moves the `rope_scaling` reader into its own module. The YaRN and LongRoPE table arithmetic now lives in one MLX-free module, `mlxcel_core::rope_scaling_math`, which both the MLX models and the emitter call, so the two backends no longer carry two derivations of the same formulas. Phi-3.5-mini 4-bit is token-exact against the HF fp32 oracle on GB10 IREE CUDA, and an injected aggressive YaRN config on Qwen3-0.6B is token-exact as well. OLMo 3.1 32B now parses and builds its YaRN tables but stops in the IREE weight loader on a cross-shard quantization companion, which is tracked in #4191.

## 1. Problem

`Config::from_json_str` in `emitter/config.rs` matched `rope_type` inline and returned an error for `yarn` ("yarn is a follow-up"). LongRoPE existed only in the Phi4MM shape: one `long_factor` table, used at every context, with the default `sqrt(1 + ln(M/L) / ln(L))` amplitude. Three gaps followed from that:

- YaRN checkpoints (OLMo 3.1, DeepSeek-style `mscale` configs, ministral-3) could not be emitted.
- Phi-3.5-mini declares `short_factor`, `long_factor` and `short_mscale` / `long_mscale`. Treating it as Phi4MM would use the long table at short contexts, which diverges from HF.
- transformers 5 configs can keep RoPE keys under `rope_parameters` (flat, or one block per layer type). The emitter read only top-level `rope_theta` / `rope_scaling`, so ministral-3 looked like plain RoPE with the wrong base.

The MLX side already had YaRN (`rope_utils::yarn_rope_setup`, `arcee::transformers_yarn_attention_factor`) and LongRoPE (`phi3::SuRopeTable`, `phi3::default_su_scale`). Writing a second copy of each formula inside the emitter would have created two implementations that could drift independently.

## 2. Change Summary

| File | Change |
|---|---|
| `src/lib/mlxcel-core/src/rope_scaling_math.rs` (new) | MLX-free YaRN and LongRoPE arithmetic: `yarn_get_mscale`, `transformers_yarn_attention_factor`, `yarn_find_correction_dim`, the clamped and optionally truncated correction band, `YarnTableParams` + `yarn_divisors` (ramp and extrapolation mix), `longrope_divisors`, `longrope_default_scale`. Values are frequency divisors, as the MLX RoPE kernels take them. |
| `src/lib/mlxcel-core/src/rope_scaling_math_tests.rs` (new) | Pins the shared arithmetic. |
| `src/models/rope_utils.rs`, `src/models/arcee.rs`, `src/models/phi3.rs` | Delete their local copies and call or re-export the shared functions. The arithmetic and precision (f32 for YaRN, f64 for LongRoPE then cast to f32) are unchanged. |
| `src/lib/mlxcel-xla/src/emitter/rope_config.rs` (new) | `rope_scaling_from_json(scaling, &RopeContext)`, moved out of `Config::from_json_str`, plus `yarn_from_json`, `longrope_from_json` and `phi4mm_longrope_from_json`. Field-level validation with named errors. |
| `src/lib/mlxcel-xla/src/emitter/config.rs` | New `RopeScaling::Yarn { factor, orig_ctx, beta_fast, beta_slow, truncate, attention_factor }`, `LongRope` gains `short: Option<LongRopeShort>`. Lifts `rope_parameters` into a cloned config before reading RoPE keys. Refuses yarn or longrope combined with M-RoPE sections. |
| `src/lib/mlxcel-xla/src/emitter/rope.rs` | `inv_freq_for(rope, d, theta, capacity)` dispatches on the scheme and takes reciprocals of the shared divisors. `longrope_table` picks short or long by compiled capacity, and `attention_factor_for` replaces the LongRoPE-only amplitude branch, so YaRN's attention factor scales the cos/sin tables the same way. `llama3_inv_freq` takes explicit width and base instead of `&Config`. |
| `src/lib/mlxcel-xla/src/emitter/rope_hf_reference.rs`, `rope_tests.rs` (new) | transformers 5.12.1 reference values computed from local checkpoints' `config.json`, and tests against them. |
| `src/lib/mlxcel-xla/src/emitter/mod.rs`, `validation.rs` | Module registration; the OLMo3 refusal test becomes `from_json_accepts_yarn_olmo3`; a doc comment drops "OLMo3 yarn" from the follow-up list. |

## 3. Technical Decisions

### Shared divisors, reciprocals at the emitter boundary

The MLX RoPE kernels take frequency divisors (`freqs`); the emitter builds `inv_freq` and evaluates cos/sin tables at compile time. The shared module returns divisors because that is what the MLX path already produced, so its call sites change by a function call and nothing else. The emitter maps `1 / divisor`. The alternative, sharing `inv_freq`, would have changed the MLX path's floating-point sequence and put its existing goldens at risk for no gain.

The YaRN table is computed in f32 inside the shared function, as transformers and the MLX path do, and only widened to f64 for the emitter. Computing it natively in f64 in the emitter would have been more precise but would differ from the HF oracle in the last bits, and the tests compare against HF values.

### HF fallback semantics, reproduced literally

`yarn_from_json` follows `_compute_yarn_parameters`: `factor` falls back to `max_position_embeddings / original`, the original context falls back to `max_position_embeddings`, `beta_fast` / `beta_slow` default to 32 / 1, and an explicit `0.0` also maps to the default because Python's `beta_fast or 32` treats zero as unset. The attention factor is a declared `attention_factor`, else the `mscale` / `mscale_all_dim` ratio when both are non-zero, else `0.1 ln(factor) + 1`. A config that relies on a fallback therefore emits the same table HF would build.

### LongRoPE: short or long by compiled capacity

HF switches LongRoPE tables per forward pass on the live sequence length. The emitter's tables are graph constants, so the choice has to be made at compile time. The PR keys it on the graph's context capacity: the short table while `capacity <= original_max_position_embeddings`, the long one beyond. The vmfb cache key already includes the capacity, so a short-table and a long-table artifact are never confused. The default serve buckets stop at 4096, which keeps Phi-3.5 (original context 4096) on the short table, the table HF uses for every sequence that fits it. Phi4MM keeps its always-long table and amplitude, because that is what its reference does.

The consequence: a graph compiled above the original context uses the long table even for a short prompt, where HF would still use the short one. Switching in-graph would need both tables and a select on position, which is a larger change than the issue asked for.

### `rope_parameters` lift on a copy

The lift reuses `mlxcel_core::rope_parameters::lift_rope_parameters`, the function the MLX configs already use, on a cloned JSON value. The early family readers (Falcon-H1, Qwen3-Next, the recurrent families) run before the lift and still see the original config; they parse their own blocks and changing their input was outside the issue's scope.

### Refuse M-RoPE plus YaRN or LongRoPE

The M-RoPE path builds its angles in the graph and does not apply an attention factor. Accepting yarn or longrope next to `mrope_section` would silently drop the factor, so the reader refuses the combination by name.

### Reader in its own module

Moving `rope_scaling` parsing into `emitter/rope_config.rs` is a preparation for #4203, which moves config reading into the backend-neutral model spec crate. The module takes a small `RopeContext` (model type, rotary width, the two context sizes, a Phi4MM flag) rather than the whole `Config`, so it can move as one unit.

### f32 overflow checks where tables are built

`positive` rejects values that are finite in f64 but overflow f32, because the YaRN table is computed in f32. Without that check a huge `factor` would pass validation and produce non-finite table entries instead of a config error naming the field.

## 4. Verification

- `emitter::rope_tests` compares `inv_freq` and the attention factor against transformers 5.12.1 for olmo-3.1-32b (yarn, declared attention factor), deepseek-v2-lite (yarn over the 64-wide rotary head, `mscale_all_dim`), ministral-3 (`rope_parameters` only) and phi-3.5-mini (short table at capacities 256 and 4096, long at 8192). It also covers the per-layer `rope_parameters` lift, LongRoPE without `short_factor`, the YaRN factor fallback and the named refusals.
- `cargo test -p mlxcel-xla --profile test-fast --lib`: 645 passed after merging main, including the byte-exact `validation::tests` goldens. The MLX `rope_utils`, `arcee`, `phi3`, `yarn`, `k2_horizon`, `rope_overrides`, `phimoe`, `longrope` filters: 230 passed on CUDA.
- GB10, IREE CUDA: `phi-3.5-mini-instruct-4bit` passes `scripts/xla/validate_arch.sh` gates 1 and 2 (token-exact against the HF fp32 oracle over 40 tokens; every batched request equals its single-sequence reference). `mlxcel generate` and `mlxcel-server` chat completions on `MLXCEL_BACKEND=xla` give coherent answers.
- YaRN end to end: `qwen3-0.6b-4bit` with an injected `{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32}` block (attention factor 1.139, most pairs interpolated) is token-exact against the HF fp32 oracle over 40 tokens, and its text differs from the unscaled checkpoint, which shows the scaling is applied.

## 5. Known Limits

- **OLMo 3.1 does not load yet.** `olmo-3.1-32b-think-4bit` parses and builds its YaRN tables, then fails in `upload_weights_with_sink` (`src/lib/mlxcel-xla/src/iree.rs`): `model.layers.37.mlp.up_proj.biases` is stored in shard 3 while its `.weight` and `.scales` are in shard 2, and the IREE loader looks up quantization companions only in the weight's own shard. `olmo3-32b-4bit` has the same layout. The MLX loader resolves through the index and is unaffected. This is tracked as a scope addition in #4191, with acceptance criteria for both checkpoints and a unit test for a companion in another shard. No real checkpoint has exercised YaRN through IREE beyond the injected Qwen3 config until that lands.
- **LongRoPE table choice is per graph, not per position.** A graph compiled above the original context uses the long table for short prompts too (see section 3).
- **Early family readers do not see `rope_parameters`.** Falcon-H1, Qwen3-Next and the recurrent families read RoPE from the unlifted config.
- **M-RoPE with yarn or longrope is refused**, not supported.
