# Technical Report: PR #4222 - OpenXLA MoE family readers on the shared MoE and routing primitives

**Date**: 2026-12-22
**Status**: Needs Follow-up, report recorded before merge (closes #4196, part of epic #4202)
**Languages**: Rust (OpenXLA emitter config and readers, weight specs, IREE loader, shared spec crate, MLX GraniteMoE loader), Python (HF oracle script), MLIR goldens
**Risk Level**: Medium (five new families on the OpenXLA backend and one new routing primitive; existing families keep byte-identical goldens, but the decode compile-flag rule now also moves GLM-4.5 and Kimi-Linear ragged decodes off aggressive fusion, and dots.llm1 is not runnable on its real checkpoint)

## Executive Summary

The OpenXLA backend refused GLM-4.5 (`glm4_moe`), dots.llm1 (`dots1`) and ERNIE-4.5-MoE (`ernie4_5_moe`) with stale `#501` messages, treated GraniteMoE (`granitemoe`) as an unknown model type, and failed to read the Qwen3.5-MoE wrapper (`qwen3_5_moe`). This PR adds config readers that map all five onto the existing `MoeConfig`, MoE FFN, packed expert bank and router, adds one routing primitive (`MoeScoring::SoftmaxCorrected` for ERNIE), and refuses Qwen4-MoE by name. GraniteMoE, ERNIE-4.5-MoE, GLM-4.5-Air and Qwen3.5-35B-A3B produce coherent output on GB10 through `generate` and `serve`. The smallest checkpoint of each routing kind passes the `validate_arch.sh` gates against the HF fp32 oracle, either in full or as a truncated copy. dots.llm1 passes on a truncation but its released mixed 4/6-bit checkpoint is refused at load.

## 1. Problem Statement

### 1.1 Background

Epic #4202 tracks OpenXLA model-family coverage. After #4220 (closing #4191) moved checkpoint-layout facts into `mlxcel-model-spec` and gave the IREE loader a cross-shard `Shards` index and a `CheckpointRoot` name rewrite, the remaining MoE gap was in the config readers: the emitter could already build every MoE graph these families need (softmax top-k, grouped sigmoid `noaux_tc`, shared experts, packed banks), but no reader produced a `MoeConfig` for them.

### 1.2 Existing Issues

- **Refused families**: `glm4_moe`, `dots1` and `ernie4_5_moe` were refused with `#501` citations that no longer described the work left.
- **Unknown family**: `granitemoe` was an unknown `model_type`; its HF checkpoint fuses gate and up into one `[E, 2I, H]` `input_linear` tensor, which no `WeightSpec` could split.
- **Qwen3.5-MoE wrapper**: wrapper detection did not accept `qwen3_5_moe`, and the Qwen3-Next reader required a dense `intermediate_size`, which an all-MoE config omits ("config.json missing integer `hidden_size`" on main).
- **ERNIE routing**: HF `Ernie4_5_MoeTopKRouter` ranks experts by softmax plus `moe_statics.e_score_correction_bias` but weights them by the uncorrected scores. No existing `MoeScoring` variant computes that.
- **Hard-coded tensor names**: `weights::weight_specs` assumed `switch_mlp` banks, `shared_expert` / `shared_experts` stems and a `gate.e_score_correction_bias` name.
- **Compile time**: with `--iree-dispatch-creation-enable-aggressive-fusion`, the CUDA compile of GLM-4.5-Air's ragged B=4 decode ran for more than 25 minutes without finishing.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A family reader mis-maps a routing field and produces plausible but wrong text | High | Medium (covered by oracle gates on truncations) |
| A malformed config wraps a width product into a wrong shape (release) or panics (debug) | Medium | Low |
| `serve` hangs at startup compiling a wide top-k ragged decode | High | High without the flag rule |
| An existing MoE family changes behavior through the shared spec code | High | Low (`SWITCH_MLP` defaults keep goldens byte-identical) |

## 2. Technical Review

### 2.1 Security

The changes touch input validation for untrusted `config.json` values:

- `n_shared_experts * moe_intermediate_size` (GLM-4.5, dots.llm1, ERNIE) and `2 * intermediate_size` (GraniteMoE) are computed with checked arithmetic, and an overflow is refused by name while the config is read (commit `d56f45e41`).
- `Config::dequantized_expert_bank_bytes` is computed in `u128` with saturating operations, so an absurd config reads as too big and the host-memory guard refuses it rather than letting a wrapped small value pass.
- `slice_expert_rows` returns an error for an empty per-expert band or a buffer whose length is not `E * rows * cols`, instead of panicking in `chunks_exact`.
- The IREE upload path for `WeightSpec::ExpertRows` re-derives the gate/up split from the checkpoint shape through `split_fused_gate_up` and refuses a band that is neither half.

| Issue | Severity | Status |
|-------|----------|--------|
| Width products could wrap on malformed configs | Medium | Fixed |
| Bank-size estimate could wrap below the host-memory limit | Medium | Fixed |
| Empty expert band panicked | Low | Fixed |
| Host-memory guard is skippable (see 8) | Low | Open |

### 2.2 Performance

No throughput claims are made; the PR's GB10 runs are correctness runs. The measurable change is compile time on the ragged decode:

| Case (IREE 3.14.0, CUDA, GLM-4.5-Air 3-layer graph) | With aggressive fusion | Default flags |
|------|--------|-------|
| top-k 7 or 8, batch 2 to 8 | did not finish in 170 s | about 6 s |
| top-k 6, batch 8 | 10 s | about 6 s |
| top-k 8, single row | 2 s | about 6 s |

A bisect on the real graph showed that top-k alone decides this; qkv bias, RoPE, shared experts, packing and layer count do not matter. `Config::multi_row_decode_needs_default_fusion(rows)` therefore drops the flag only when `rows > 1` and top-k exceeds 6. Single-row decodes and top-6 families (Nemotron-H, dots.llm1) keep it. The rule reads top-k only, so GLM-4.5 (top-8) and Kimi-Linear (top-8 sigmoid) ragged decodes also move to the default flags; their runtime cost under the default flags was not measured.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none for checkpoints that loaded before. Existing families use `MoeTensorNames::SWITCH_MLP`, so their weight specs and goldens are unchanged. `resolve_packed_experts` now returns `Result`, which turns the unfittable-dequant case into a load error instead of an attempted 500+ GB allocation.
- **New Dependencies**: none. `mlxcel-model-spec` gains a `fused_gate_up` module.
- **MLX backend**: `src/models/granitemoe.rs` now splits `input_linear` with `mlxcel_model_spec::fused_gate_up`, so both backends take the gate from the first half and the up projection from the second. Results are unchanged.
- **Qwen3.5-MoE default**: `norm_topk_prob` defaults to `true` for the Qwen3.5 flavor and stays `false` for Qwen3-Next, matching MLX `qwen3_5.rs` and `qwen3_next.rs`. The released Qwen3.5-MoE configs omit the key, so on main the XLA reader would have used the unnormalized top-k weights.

### 2.4 Code Quality

- **Tests**: five new tiny-config golden fixtures (four MLIR graphs each) registered in `validation_moe_families.rs`. All five fail on main. Per-family parse and tensor-name tests, the corrected-router structure, ERNIE bias adoption (all, none, partial refused), `moe_norm_min` refusal, the fusion rule, `fused_gate_up` row splits, `slice_expert_rows`, and `refused_moe_configs_fail_fast_by_name`. `moe_compile_tests` now runs F16 `iree-compile` on llvm-cpu and CUDA for the ERNIE, GraniteMoE and Qwen3.5-MoE fixtures.
- **Expectation change**: `from_json_defers_unsupported_moe_families` loses its `glm4_moe`, `dots1` and `ernie4_5_moe` rows (they parse now) and gains `("qwen4_moe", "hyper-connections")`. The `decode_compile_flags` tests only gained the row-count argument.
- **Technical Debt**: slightly increased. Two tensor-name facts (the dots.llm1 `experts` stem and the ERNIE bias name) live in the XLA reader rather than in the spec crate; see section 8.

## 3. Technical Decisions

### 3.1 Readers on the existing primitives, one new scoring variant

**Context:** five families with three routing kinds needed a path to the emitter.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Per-family emitter arms | Free to follow each HF module exactly | Duplicates the MoE FFN, router and packed bank five times; new goldens for every existing path |
| **Chosen: readers that fill `MoeConfig`, plus `MoeScoring::SoftmaxCorrected`** | Every family runs the graph code the existing MoE families already validated; one primitive added | Family quirks have to be expressed as config fields (`rope_interleaved`, layer schedules, multipliers) |

**Rationale:** GLM-4.5 and dots.llm1 are the DeepSeek-V3 `noaux_tc` router (`MoeScoring::Sigmoid` with correction bias, `routed_scaling_factor`, `first_k_dense_replace`, ungated shared experts). GraniteMoE is the dense Granite arm with a renormalized softmax top-k. Qwen3.5-MoE is Qwen3-Next behind a VLM wrapper. Only ERNIE needed new math: select by `softmax + bias`, weight by the uncorrected softmax divided by `max(sum, 1e-12)`.

**Trade-offs:** a `moe_norm_min` other than the HF default `1e-12` is refused rather than threaded through as a parameter, since no released checkpoint uses another value.

### 3.2 Tensor names as data (`MoeTensorNames`)

**Context:** the families keep the router, bank, shared experts and correction bias under different names.

**Chosen:** a `MoeConfig.names` field (`router`, `bank: ExpertBank::{Stacked, FusedGateUp}`, `shared`, `correction_bias`) that `weights::weight_specs` reads. `MoeTensorNames::SWITCH_MLP` reproduces the old hard-coded names, so existing families emit the same specs.

**Reuse of #4191 / #4220:** the readers add no XLA-only alias. Upload still goes through `checkpoint_shards::Shards`, so per-expert checkpoints whose bank is stacked as `switch_mlp` are restacked by `mlxcel_model_spec::expert_layout::per_expert_sources`, and Qwen3.5-MoE tensors under `language_model.model.layers.*` resolve through the shared `CheckpointRoot` rule.

### 3.3 GraniteMoE fused bank split at upload

**Context:** `input_linear` is `[E, 2I, H]` with gate rows first.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Emit a fused matmul and split in the graph | One upload | New graph shape for one family; packed-bank path would need a fused variant |
| **Chosen: `WeightSpec::ExpertRows` slicing at upload, rule in the spec crate** | The graph sees ordinary gate/up/down banks; MLX and XLA share one split rule | Only the unquantized fused bank is read; quantized GraniteMoE is refused |

**Rationale:** placing the rule in `mlxcel_model_spec::fused_gate_up` makes it impossible for one backend to take the gate from the first half and the other from the second.

### 3.4 ERNIE correction bias adopted from the checkpoint

**Context:** HF always applies `moe_statics.e_score_correction_bias`, but mlx-community conversions drop it.

**Chosen:** the reader selects `SoftmaxCorrected`; `adopt_ernie_correction_bias` probes the checkpoint header and falls back to plain `Softmax` when no MoE layer ships the bias (identical to a zero bias), and refuses a checkpoint that ships it on only some MoE layers.

**Trade-offs:** the probe checks one name at one root; see section 8.

### 3.5 Refuse, do not dequantize, an unfittable bank

**Context:** dots.llm1's mixed 4/6-bit export cannot stay packed (the packed bank runs one affine width), and the dequantize-at-load fallback would need about 540 GB of f32 on a 121 GB host.

**Chosen:** `refuse_unfittable_dequant` compares the saturating bank-size estimate to `/proc/meminfo` `MemTotal` and returns a load error naming the mixed-width tensor and suggesting the MLX backend or a single-width re-export.

## 4. Implementation Details

### 4.1 Architecture Changes

```
config.json
  -> Config::from_json
       moe_families.rs: glm4_moe | dots1 | ernie4_5_moe | granitemoe readers
       qwen3_next_config.rs: qwen3_5_moe wrapper, all-MoE layers, norm_topk_prob default
       qwen4_moe -> refused by name
  -> MoeConfig { scoring, names: MoeTensorNames, ... }
  -> weights::weight_specs (reads names, emits Stacked or ExpertRows specs)
  -> IREE upload via checkpoint_shards::Shards + CheckpointRoot (#4220)
       ExpertRows -> split_fused_gate_up check -> slice_expert_rows
  -> emitter: existing MoE FFN / router / packed bank
       moe_routing.rs: + SoftmaxCorrected
  -> decode_compile_flags(cfg, decode_rows, ...)
       multi_row_decode_needs_default_fusion: rows > 1 && top_k > 6 -> no aggressive fusion
```

### 4.2 Key Code Changes

- `src/lib/mlxcel-xla/src/emitter/moe_families.rs` (new, 429 lines): the four readers, `MoeTensorNames`, `ExpertBank`, `ERNIE_CORRECTION_BIAS`, `adopt_ernie_correction_bias`, width overflow refusals.
- `src/lib/mlxcel-xla/src/emitter/moe_routing.rs`: `SoftmaxCorrected` selection and weighting.
- `src/lib/mlxcel-xla/src/weights.rs`: `WeightSpec::ExpertRows`, name-driven MoE specs, `slice_expert_rows`.
- `src/lib/mlxcel-xla/src/iree_packed_experts.rs`: host-memory refusal of the dequantize fallback.
- `src/lib/mlxcel-xla/src/iree.rs`: `ExpertRows` upload, `decode_rows` threaded into `compile_bundle` (1 for the single-sequence engine, `b_max` for the ragged engine).
- `src/lib/mlxcel-model-spec/src/fused_gate_up.rs` (new): `split_fused_gate_up`, `fused_gate_up_rows`, stem constants.
- `spike/openxla/oracle_continuation.py`: unstacks dots.llm1's `mlp.experts.*` bank and reads bf16 scale planes through torch.

## 5. Learning Points

### 5.1 Separate selection from weighting in a router

ERNIE and DeepSeek-V3-style routers use a bias only to choose experts; the mixture weights come from the unbiased scores. A gate that checks only "which experts were picked" cannot tell a correct implementation from one that also weights by the biased scores. The PR shows this: the real ERNIE bias is nearly constant (62.850 to 62.856), so it changes nothing, and the gate passed. Only after the bias was replaced with a seeded N(0, 0.02) draw in both the HF and XLA copies did HF's first token change. The gate still passed, which shows that both the corrected selection and the uncorrected weighting are implemented.

### 5.2 Compile-time cliffs are a function of one parameter

The GLM-4.5-Air hang looked like a graph-size problem. Bisecting on the real 3-layer graph showed it depended on top-k alone, so the fix is a rule keyed on top-k and row count, not a family list.

### 5.3 Near-ties are not regressions

dots.llm1 at f16 matched HF for 25 tokens, then picked HF's runner-up at a top-2 logit gap of 0.00011, and was token-exact over all 40 tokens at `MLXCEL_XLA_PRECISION=f32`. Checking the gap and re-running at higher precision separates a near-tie from a real divergence.

## 6. Further Learning

### Related PRs/Issues

- Issue #4196: this PR's issue.
- Epic #4202: OpenXLA model family coverage.
- Issue #4191 / PR #4220: shared checkpoint-layout resolution (`checkpoint_shards`, `expert_layout`, `CheckpointRoot`) that these readers rely on.
- Issue #3585: packed MoE expert bank.
- Issue #3411: sigmoid routing with a single-result argmax.
- Issues #4197 (DeepSeek MLA) and #4198 (gpt-oss): now cited by refusal text in place of `#501`.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 49 |
| Lines added | +14516 (12,720 of them in the 20 golden MLIR files) |
| Lines deleted | -118 |
| New golden fixtures | 5 (glm4-moe, dots1, ernie4-5-moe, granitemoe, qwen3-5-moe tiny) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 5 families | GLM-4.5, dots.llm1, ERNIE-4.5-MoE, GraniteMoE, Qwen3.5-MoE readers; `SoftmaxCorrected` routing |
| Correctness | 1 | Qwen3.5-MoE `norm_topk_prob` defaults to true |
| Safety | 4 | Overflow refusals, saturating bank size, host-memory guard, empty-band error |
| Performance | 1 | Wide top-k multi-row decodes compile without aggressive fusion |
| Refusals | 3 | Qwen4-MoE by name; `#501` citations replaced by #4197, #4198 and sparsemixer |
| Documentation | 2 | `docs/supported-models.md`, `mlxcel-xla/README.md` |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `2e423a2e0` | feat | MoE family readers on the shared MoE and routing primitives |
| `2337951e8` | fix | compile wide top-k MoE batch decodes without aggressive fusion |
| `0a68bd7db` | fix | refuse an MoE bank whose f32 dequantization cannot fit |
| `04c902815` | fix | renormalize Qwen3.5-MoE top-k weights by default |
| `d56f45e41` | fix | refuse overflowing MoE family widths by name |
| `a51deee09` | test | cover the MoE family reader refusals |
| `b4c3c7823` | docs | state the MoE reader support and GraniteMoE quantization limit |

## 8. Follow-up Actions

### Required

- [ ] **dots.llm1 mixed-width bank.** 29 layers store `experts.down_proj` at 6 bits, the packed bank runs only the top-level width (32 is not a multiple of 6), and the dequantize fallback needs about 540 GB. Serving the released checkpoint needs a mixed-width packed bank.
- [ ] **dots.llm1 host-memory guard is skippable.** `refuse_unfittable_dequant` runs only inside the packed path of `resolve_packed_experts`. `MLXCEL_XLA_QUANT_EXPERTS=dequant` (which the fallback warning itself suggests), a device whose packed default is off, or a host without `/proc/meminfo` (`host_bytes = None`) reach the dequantize-at-load path with no size check.
- [ ] **MLX `glm4_moe` RoPE.** `src/models/glm4_moe.rs` applies `traditional = true` RoPE, while HF `Glm4MoeAttention` and mlx-lm use the half-split form that this XLA reader follows. The MLX backend may be computing GLM-4.5 attention with the wrong rotation; not fixed here.
- [ ] **Quantized GraniteMoE on XLA.** Every quantized GraniteMoE checkpoint is refused, including the `switch_mlp` layout `mlx_lm.convert` writes, which the MLX backend accepts.
- [ ] **ERNIE bias probe and alias divergence.** `adopt_ernie_correction_bias` looks only for `model.layers.{i}.mlp.moe_statics.e_score_correction_bias`. The MLX loader (`src/models/ernie4_5_moe.rs`) also accepts `mlp.e_score_correction_bias`. A checkpoint that uses the short name, or a non-`model.` root, gets the plain router on XLA and the corrected router on MLX. The name belongs in the spec crate so both backends probe the same aliases.
- [ ] **dots.llm1 stem outside `expert_layout`.** The dots.llm1 bank is `ExpertBank::Stacked("experts")`, which `expert_layout::split_switch_mlp_prefix` does not recognize, so a per-expert dots.llm1 export would not be restacked at upload. The stem is also hard-coded in the XLA reader rather than recorded in the spec crate.

### Monitoring Required

- Ragged-decode throughput for GLM-4.5 and Kimi-Linear, which now compile without aggressive fusion.
- ERNIE outputs on checkpoints from other converters, given the bias probe.

## Appendix

### A. Test Results

Unit tests (all pass, per the PR): `cargo test -p mlxcel-xla --profile test-fast --lib` for `validation::` (byte-exact goldens), `emitter::` (398 passed), `weights::`, `emitter::moe_compile_tests`, and `cargo test -p mlxcel-model-spec`. Clippy with `-D warnings` is clean on `mlxcel-xla` (with and without `iree`) and `mlxcel-model-spec`.

Real checkpoints on GB10 (`MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy):

| family | checkpoint | generate | serve |
|---|---|---|---|
| qwen3_5_moe | qwen3.5-35b-a3b-4bit | reasoning names Paris; 64 greedy tokens identical to the MLX backend | coherent Rayleigh-scattering reasoning |
| granitemoe | granite-3.1-1b-a400m-instruct (bf16) | "The capital of France is Paris." | coherent two-sentence answer |
| ernie4_5_moe | ernie-4.5-21b-a3b-pt-4bit | coherent Chinese answer naming 巴黎, same text as MLX up to a late near-synonym | coherent Chinese explanation |
| glm4_moe | GLM-4.5-Air-4bit | coherent reasoning that names Paris | coherent reasoning on Rayleigh scattering |
| dots1 | dots.llm1.inst-mixed-4-6bit | refused at load (host-memory guard) | refused |

`validate_arch.sh` gates (token-exact vs HF fp32 oracle, then serve reference-exact at B=4, N=8):

| Routing kind | Checkpoint under test | Gate 1 | Gate 2 |
|---|---|---|---|
| Softmax top-k | granite-3.1-1b-a400m-instruct, full | PASS | PASS |
| Softmax + correction bias | ernie-4.5-21b-a3b-pt bf16, 4-layer truncation (real bias and seeded N(0, 0.02) bias) | PASS | PASS |
| Sigmoid grouped | GLM-4.5-Air-4bit, 3-layer truncation (also `n_group=4`, `topk_group=2` variant, token-exact) | PASS | PASS |
| Sigmoid grouped | dots.llm1, 3-layer truncation, dequantized | 25/40 at f16 (near-tie, gap 0.00011); 40/40 at f32 | PASS |

Merged-build smoke at `04c902815` after merging main (including #4220 and #4224): GraniteMoE, ERNIE-4.5 4-bit and Qwen3.5-35B-A3B repeat the outputs above on `generate` and `serve`. The later commits change no valid-config path.
