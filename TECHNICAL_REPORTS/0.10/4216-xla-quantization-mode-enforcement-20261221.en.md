# Technical Report: PR #4216 - Read and enforce the quantization mode on OpenXLA

**Date**: 2026-12-21
**Status**: Complete, report recorded before merge (closes #4193, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA config, emitter and weight loader, MLX core wrappers), Python (HF oracle script)
**Risk Level**: Medium (every quantized OpenXLA load now goes through a new per-tensor resolver and a header scan; MLX behaviour is unchanged by construction, since its functions become thin wrappers over the moved code)

## Executive Summary

The OpenXLA loader treated every quantized checkpoint as MLX affine 4-bit or 8-bit. `QuantConfig` held only `bits` and `group_size`, so `olmoe-1b-7b-0924-nvfp4-gs` (`mode: nvfp4`) loaded without error and was decoded with the affine formula into wrong weights, mixed-bit exports such as `dots.llm1.inst-mixed-4-6bit` could not express their 6-bit modules, and ModelOpt / fp8 checkpoints failed late on a weight dtype instead of naming the method.

This PR moves the quantization descriptor into the backend-neutral `mlxcel-model-spec` crate (`QuantSpec`, `QuantPlan`), makes OpenXLA resolve every packed tensor against it from the safetensors headers before any weight loads, and adds load-time dequantization for mxfp4 and nvfp4 plus affine at 2, 3, 4, 5, 6 and 8 bits. Unsupported schemes (`quant_method`, `mxfp8`, unknown modes) are refused by name in about a second. The packed in-graph paths are now gated to a top-level affine plan at a word-aligned width; everything else takes the dequant-at-load path.

## 1. Problem Statement

### 1.1 Background

mlx-lm writes a `quantization` block into `config.json`: a top-level `{bits, group_size, mode}` and one override entry per module that differs (an object, or `false` for a module left in floating point). Hugging Face checkpoints instead carry `quantization_config.quant_method` (ModelOpt, fp8, GPTQ). The MLX backend already handled all of this: absent `mode` means affine, per-module bits are solved from tensor shapes, and block-float layout is read off the `uint8` scale plane. The OpenXLA backend, added later, implemented none of it.

### 1.2 Existing Issues

- **Silent wrong weights**: an nvfp4 checkpoint was accepted and decoded as affine. Nothing failed; generation was garbage.
- **Mixed-bit exports**: the dequantizer accepted only 4-bit and 8-bit, and the per-module overrides were never read, so a 4/6-bit export had no correct path.
- **Late, unhelpful failures**: ModelOpt and fp8 checkpoints failed when a weight dtype did not match, deep in the load, with no mention of the quantization method.
- **Duplicated knowledge**: the MLX rules lived in `mlxcel-core/src/layers.rs` and `src/models/sanitize.rs`, tied to `MlxArray`, so OpenXLA could not reuse them.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A block-float or mixed-bit checkpoint produces wrong output without an error | High | High (it happened in the GB10 sweep) |
| A user waits for a large checkpoint to load only to hit a dtype error | Medium | High |
| The MLX and OpenXLA backends drift on what a checkpoint means | Medium | Medium |

## 2. Technical Review

### 2.1 Security

The new header scan (`quant_plan::checkpoint_header` over `recurrent_checkpoint::header_tensors`) reads only the safetensors header, is size-capped and checks offsets, instead of mapping and deserializing every shard. `QuantPlan::for_tensor` converts shapes to `i32` with `try_from`, checks the MLX packing invariant `words * 32 == bits * groups * group_size` with checked arithmetic, and the block-float decoder checks buffer lengths with `checked_mul` before indexing. A malformed checkpoint fails with the tensor name rather than panicking or reading out of bounds. No issues found.

### 2.2 Performance

- Fail-closed latency, whole process: `gemma-4-31b-it-nvfp4` 1.39 s, `qwen3-30b-a3b-nvfp4` 0.92 s, `qwen3.8-27b-fp8` 0.83 s (re-run on the final head: 1.23 s, 0.87 s, 0.81 s).
- Block-float and odd-width affine models load through the dequant-at-load path, so their weights are resident as f32/f16 rather than packed. This costs memory and load time compared to a native packed kernel, which is out of scope.
- Affine 4-bit/8-bit models that were packed before stay packed: the gate only adds a header check. No throughput measurement was taken in this PR.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none for users. Internally `QuantConfig` is no longer `Copy` (it holds an `Arc<QuantPlan>`), so call sites use `QuantConfig::affine(b, g)` and `Option<&QuantConfig>`.
- **New Dependencies**: none. `mlxcel-model-spec` stays a leaf crate on `serde_json`.
- **Behaviour change**: OpenXLA now refuses checkpoints it previously accepted and mis-decoded. That is the intended fix.

### 2.4 Code Quality

- 25 `#[test]` functions in the diff (some moved with their code from `mlxcel-core`): spec-crate plan, layout and decoder tests, XLA `quant_plan` tests, block-float tests including a real-checkpoint comparison, and 3/5/6-bit bit-stream tests.
- Code moved rather than copied: `infer_quantization_bits`, `LOADABLE_AFFINE_BITS`, the E2M1 / E4M3 decoders. `layers.rs` lost 95 lines and `sanitize.rs` 52.
- Technical debt decreased: one source of truth for quantization rules across both backends.

## 3. Technical Decisions

### 3.1 Put the descriptor in the shared spec crate

**Context:** OpenXLA needed the same rules MLX applies, and those rules were written against `MlxArray`.

| Option | Pros | Cons |
|--------|------|------|
| A: Reimplement the rules in `mlxcel-xla` | No cross-crate change | Two copies that drift; the original defect was exactly such drift |
| B: Depend on `mlxcel-core` from `mlxcel-xla` | Reuse as is | Pulls MLX into the XLA build |
| **Chosen: move a shape/dtype-only form into `mlxcel-model-spec`** | One source, no MLX dependency, MLX keeps calling it through wrappers | MLX code paths are touched, so their tests must stay green |

**Rationale:** the rules need only shapes, dtypes and the config JSON, so they fit the backend-neutral crate added in #4209. MLX results are unchanged because MLX now calls the same functions.

### 3.2 Resolve per tensor from the header, not from the config alone

**Context:** mlx-lm overrides can be incomplete (an override without `mode` is affine; declared bits can disagree with the stored shape), and MLX itself picks the mode from the scale plane.

**Decision:** `QuantPlan::for_tensor(name, weight_shape, scales_shape, scales_dtype, has_biases)` treats a bias-free `uint8` scale plane as block-float and reads the mode from the word-to-group ratio, solves affine bits from the shapes, allows `global_scale` only on nvfp4, and errors on any inconsistency with the tensor name.

**Trade-off:** a header scan per load. It is header-only and shared between the packed-path check and `validate_checkpoint_quantization`, so it is paid once.

### 3.3 Dequantize at load, gate the packed paths

**Context:** the in-graph `Builder::dequant_affine` splits each u32 into `32 / bits` lanes and implements affine only.

| Option | Pros | Cons |
|--------|------|------|
| A: Native packed nvfp4 / mxfp4 kernels in the graph | Memory and speed | Large, kernel work; not needed for correctness |
| **Chosen: dequantize block-float and 3/5/6-bit affine at load; keep packed only for top-level affine at 2/4/8 bits with every packed tensor matching the top-level spec** | Correct for every listed checkpoint now | Those models are resident unpacked |

`packed_parts_match_top_level` returns an error when a tensor the packed path would keep packed has a different spec (a 6-bit override in a 4-bit export, an mxfp4 expert bank). `packed_scale_dtype` propagates that error, and its callers already fall back to the dequant-at-load path on error, so no new fallback branch was needed.

### 3.4 Refuse early, by name

`Config::from_json_str` calls `parse_quantization` before any family reader, so a `quant_method`, `mxfp8`, or unknown mode fails with a message naming it and pointing at the MLX backend. `mxfp8` is refused because there is no load-time decoder for it yet.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
config.json -> QuantConfig {bits, group_size} -> dequantize_affine (4/8-bit only)

[After]
config.json -> QuantPlan::from_config (mlxcel-model-spec)
            -> refuse_unsupported (quant_method / mxfp8 / unknown)      [from_json_str]
            -> validate_checkpoint_quantization (header scan)            [from_json]
            -> per tensor: QuantPlan::for_tensor -> QuantSpec
                 affine 2/3/4/5/6/8  -> dequantize_affine (bit stream for 3/5/6)
                 mxfp4 / nvfp4       -> dequantize_block_float[_stacked]
            -> packed in-graph path only if top-level affine, 32 % bits == 0,
               and every packed tensor resolves to the top-level spec
```

### 4.2 Key Code Changes

**File: `src/lib/mlxcel-model-spec/src/quant/plan.rs`** (new). `QuantPlan::from_config` reads `quantization` from `text_config` then the root, falls back to `quantization_config`, and records a `quant_method` with no top-level spec so every packed tensor is refused by name. `for_tensor` applies the rules in 3.2.

**File: `src/lib/mlxcel-xla/src/weights.rs`.** 3-, 5- and 6-bit values straddle u32 words; MLX packs them as one little-endian bit stream per row. The decoder reads a two-byte window at `i * bits`:

```rust
let bit = i * bits;
let byte = bit / 8;
let mut window = u32::from(row[byte]);
if byte + 1 < row.len() {
    window |= u32::from(row[byte + 1]) << 8;
}
let q = ((window >> (bit % 8)) & mask) as f32;
```

Two bytes suffice because `bit % 8 + bits <= 7 + 6 = 13`.

**File: `src/lib/mlxcel-xla/src/weights_block_float.rs`** (new). E2M1 nibbles through a 16-entry LUT times the group scale (E8M0 for mxfp4 group 32, E4M3 for nvfp4 group 16). For nvfp4 the scale is multiplied by `global_scale / (448 * 6)`, matching MLX; stacked expert banks apply each expert's own global scale.

**File: `src/lib/mlxcel-xla/src/emitter/config.rs`.** `supports_packed_quant`, `supports_packed_experts` and `native_qmv_supported` now require `QuantConfig::is_affine`.

**File: `spike/openxla/oracle_continuation.py`.** The HF oracle used by `scripts/xla/validate_arch.sh` follows the same per-tensor rules and unstacks `switch_mlp` banks into per-expert HF tensors, so the gate compares against a correct reference for block-float checkpoints.

## 5. Learning Points

### 5.1 MLX block-float layouts are identified by the scale plane

MLX does not trust the declared mode for block-float tensors. A `uint8` scale plane with no `.biases` is block-float, and the ratio of packed u32 words to scale groups picks the layout: 4-bit values with group 16 (nvfp4) give 2 words per group, group 32 (mxfp4) give 4, 8-bit group 32 (mxfp8) give 8. Reading the plane instead of the config is what lets gpt-oss-20b-mxfp4 mix mxfp4 experts with affine overrides in one checkpoint.

### 5.2 Odd affine widths are a bit stream, not lanes

For widths that divide 32, each u32 holds `32 / bits` lanes. For 3, 5 and 6 bits MLX packs a row as one continuous little-endian bit stream, so 32 values fill exactly `bits` words. Any in-graph code that unpacks by lanes is wrong at those widths, which is why `check_packed_width` keeps them off the packed path.

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `E2M1` | 4-bit float, 1 sign, 2 exponent, 1 mantissa bit | Value format of mxfp4 and nvfp4 |
| `E8M0` | 8-bit exponent-only scale (power of two, 0xFF is NaN) | mxfp4 group scale |
| `E4M3` | 8-bit float, max 448 | nvfp4 group scale |
| `global_scale` | Per-tensor (per-expert) nvfp4 scale, folded in as `g / (448 * 6)` | Required for nvfp4 checkpoints converted from ModelOpt |

### Related PRs/Issues

- Issue #4193: the defect this PR closes.
- Epic #4202: OpenXLA correctness work this belongs to.
- PR #4209: added `mlxcel-model-spec`, the crate the descriptor moves into.
- Issue #4189: olmoe generation dependency for the end-to-end check.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 27 |
| Lines added | +2652 |
| Lines deleted | -465 |
| Tests added | 25 `#[test]` functions in the diff |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Correctness | 4 | Per-tensor resolution, block-float and odd-width affine decode, packed-path gate, early refusal |
| Refactor | 3 | Rules and decoders moved to `mlxcel-model-spec`; MLX wrappers; one shared header scan |
| Tooling | 1 | HF oracle follows the same rules |
| Documentation | 1 | `docs/architecture.md` describes the `quant` module |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `14395d835` | fix | fix(xla): read and enforce the quantization mode |
| `fba05c66d` | fix | fix(xla): satisfy clippy and rustfmt on the quant-mode loader |
| `b8dd4f2e7` | fix | fix(xla): keep odd affine widths off the packed path, share one header scan |
| `729c488f0` | test | test(xla): cover 3- and 5-bit affine bit-stream decoding |

## 8. Follow-up Actions

### Required

- None for this issue; all acceptance criteria of #4193 are checked.

### Future Improvements

- Native packed nvfp4 / mxfp4 in the graph, to avoid resident unpacked weights for block-float models.
- An mxfp8 load-time decoder, so `mxfp8` stops being refused.
- A throughput and memory comparison of dequant-at-load against packed for affine models, measured once on a quiet box.
- The MLX CUDA `quantized_matmul` gap seen while running MLX tests (problem shapes 3x64x32x2 group 32 and 1x4x64x3 group 64) is unrelated to this PR and was not investigated here.

## Appendix

### A. Test Results

All on spark-102 (GB10), release `--features cuda,xla-iree`, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`.

- `olmoe-1b-7b-0924-nvfp4-gs` greedy 64 tokens: coherent on `mlxcel generate` and on `mlxcel-server` `/v1/completions`.
- `validate_arch.sh` gates for that model: gate 1 `xla_oracle_check` TOKEN-EXACT PASS, gate 2 `xla_batch_bench` (B=4, N=8) REFERENCE-EXACT PASS. The gate binaries were run directly on the `cuda,xla-iree` build rather than through the script's own `cargo run`.
- `real_gpt_oss_mxfp4_expert_matches_mlx_dequantize`: expert 0 of `model.layers.0.mlp.experts.down_proj` is bit-identical to `mlxcel_core::dequantize(..., "mxfp4")`.
- `cargo test -p mlxcel-model-spec quant`: 16 tests pass. Full `mlxcel-xla` lib suite 655 passed before the review fixes; after them the `quant` filter (37) and the new tests pass.
- MLX side: `mlxcel-core` `layers::` 145 passed, root `models::sanitize` 109 and root `quant` filter 472 passed, expectations unchanged. Forward tests that hit the MLX CUDA `quantized_matmul` gap were skipped.
- `cargo clippy ... -D warnings` and `cargo fmt --all --check` clean.

### B. Unverified

- No end-to-end generation run for `dots.llm1.inst-mixed-4-6bit` or `gpt-oss-20b-mxfp4` on OpenXLA; both are covered by header-shape and single-tensor tests only.
