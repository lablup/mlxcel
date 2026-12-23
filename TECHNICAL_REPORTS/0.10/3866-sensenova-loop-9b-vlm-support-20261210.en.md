# Technical Report: PR #3866 - Add SenseNova-Loop-9B (sensenova_loop) support

**Date**: 2026-12-10
**Status**: Open draft at the time of writing (closes #3217); quantized arm, literal left-padded batch and video not validated
**Languages**: Rust, Markdown
**Risk Level**: Medium (touches the shared Qwen 3.5 decoder loop, but the identity plan is bit-identical to the old loop and is tested as such)

## Executive Summary

SenseNova-Loop-9B is a Qwen 3.5 dense VLM whose decoder re-runs a range of layers several times (a loop) and routes the residual through a multi-stream mHC block. This PR makes `Qwen35Model` execute a per-visit plan instead of walking physical layers, adds the mHC router with a float32 Sinkhorn, and wires a `sensenova_loop` loader, server path and sizing. On the bf16 checkpoint, 128 of 128 greedy text tokens match mlx-vlm 4a59281a, a server image reply (45 tokens) is identical, and a tool call is parsed. Teacher-forced traces show 0/47 image and 2/3298 text decided disagreements. Decode runs at 2.7 to 4.0 tok/s and that is uninvestigated.

## 1. Problem Statement

### 1.1 Background

Issue #3217 asks for `sensenova_loop`. The released config (`loop_settings`, `mhc`) runs 32 physical layers as 56 visits: some layers execute more than once per token, and layers 4..28 carry 2 residual streams mixed by a learned router. Of the 56 visits, 14 are full-attention visits and 42 are gated-delta (linear) visits.

### 1.2 Existing Issues

- **Per-layer state assumed one visit per layer.** Every per-sequence cache, KV-mode table, state-kind list and `num_layers` in `Qwen35Model` was indexed by physical layer. A layer visited twice needs two independent caches.
- **Full-attention position was derived arithmetically.** Five sites used `full_attention_interval - 1` to find full-attention layers, which is wrong once visits repeat.
- **Sizing undercounted.** The KV estimate would size 8 full-attention slots (physical) instead of 14 (visits), and prompt-cache snapshots would size 24 gated-delta states instead of 42.
- **Speculative and parallel modes cannot work.** MTP, DFlash, draft models, prompt lookup, tensor and pipeline parallelism assume one pass per layer.
- **Untrusted config sizes.** A crafted `config.json` could request an enormous plan or a Sinkhorn graph that never finishes.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Regression in existing Qwen 3.5 checkpoints from the refactor | High | Medium |
| Silent wrong output from a wrong loop or mHC detail (looks fluent) | High | Medium |
| Startup stall or memory blowup from a hostile config | Medium | Low |

## 2. Technical Review

### 2.1 Security

A config-driven plan builder is a denial-of-service surface. The security fix caps counts read at load and at sizing:

| Input | Cap | Behavior |
|-------|-----|----------|
| `num_hidden_layers` | 1,024 | refused by name |
| total visits | 4,096 | overflow-checked, refused by name |
| `mhc.iterations` | 1,000 | refused by name |
| `pre_scale` | must stay finite and nonzero in f32 | refused if it rounds to 0 or inf |
| echoed config values in errors | truncated | bounded error length |

The Jamba and Qwen3-Next branches of `count_attention_layers` in `src/execution/kv_arch.rs` were rewritten as closed-form counts so a huge layer count cannot stall startup sizing.

### 2.2 Performance

No throughput comparison was made. Decode on GB10 ran at 2.7 to 4.0 tok/s on the bf16 checkpoint (56 visits per token, 2-stream routing on 24 layers). The spread and the absolute level were not investigated, and no kernel-level profile exists. Load took 31 s at 16.69 GB resident.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none intended. For every existing Qwen 3.5 checkpoint the plan is the identity.
- **New dependencies**: none. `NOTICE` gained a section for the ported mlx-vlm logic.
- **Refused by name**: speculative decoding (MTP, DFlash, draft model, prompt lookup), tensor parallelism and pipeline parallelism, in `mlxcel generate` before load and at `mlxcel-server` and WebUI load-profile startup; the model's own speculative entry points; adapters via `model_metadata`.

### 2.4 Code Quality

34 `sensenova` tests were added, plus guards on the existing suites listed in the appendix. The identity-plan test compares the new loop with a test-only copy of the old physical-layer loop bit for bit.

## 3. Technical Decisions

### 3.1 Execution plan inside `Qwen35Model`

**Context:** the looped model reuses the Qwen 3.5 layer implementations, weights and caches.

| Option | Pros | Cons |
|--------|------|------|
| A: separate looped model type | no risk to Qwen 3.5 | duplicates layers, YaRN, batching, chunked prefill, sizing |
| B: per-visit plan inside `Qwen35Model` | reuses all state machinery | edits a hot shared loop |
| **Chosen: B** | one code path for chunked prefill and batched decode | needs the identity-equivalence test |

**Rationale:** the caches, KV-mode tables, state-kind lists and `num_layers` are indexed by visit, and `fa_visit` replaces the five `full_attention_interval - 1` sites. The identity plan reproduces the old loop exactly, which the test proves bit for bit.

**Trade-offs:** the shared loop is now plan-driven; `Qwen35Model::is_looped` is cached at `install_loop` so plain Qwen 3.5 pays no per-call scan in the speculative guards.

### 3.2 mHC router and Sinkhorn in float32

**Context:** the router mixes 2 or 4 streams with a Sinkhorn-normalized doubly stochastic matrix.

**Rationale:** log-space Sinkhorn runs in float32 and `mhc_attn` / `mhc_ffn` are kept out of the bf16 to f16 cast and cast straight to f32 (f16 subnormals included, bit-equal to f32(bf16)). A quantized router is refused. `loop_gate.logits` is dropped as unused by inference.

**Trade-offs:** f32 router weights cost a little memory and bandwidth; reproducing mlx-vlm's precision was preferred over speed.

### 3.3 YaRN reused per visit

The #3215 path (`Qwen35Config::yarn`, `set_mrope`) is attached to every full-attention visit, in chunked prefill and batched decode alike (factor 1.0693147180559945 for the released config).

### 3.4 Refuse, do not emulate

Speculative and parallel modes are refused by name rather than approximated, because verified drafting and layer sharding both assume one pass per layer.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]  Qwen35Model: for layer in 0..L { cache[layer] }
[After]   Qwen35Model: for visit in plan { layer = plan[visit]; cache[visit] }
          sensenova_loop.rs  parses loop_settings + mhc into a validated plan
          qwen3_5_visits.rs  visit-indexed state and fa_visit
          qwen3_5_mhc.rs     Sinkhorn, pre collapse, 2*sigmoid post spread, merge,
                             enter-broadcast, leave-mean
```

Fixture plan from the upstream cases: `[0,1,2,1,2,3]` with cache types L/A/L/A/L/A.

### 4.2 Key Code Changes

- `src/models/sensenova_loop.rs`: config parsing with named load errors (missing `loop_settings`, `eval_count` below 1, `counts` other than `[eval_count]`, out-of-range or phase-crossing ranges, `streams` other than 2 or 4, `iterations` below 1, unknown fields, unknown or disagreeing `layer_types`, missing `vision_config`).
- `src/loading/vlm_qwen.rs`: `load_sensenova_loop_vlm`, wrapped as `LoadedModel::SenseNovaLoopVLM`, served via `VlmRuntimeRef::Qwen`.
- `src/execution/kv_arch.rs`: `kv_visit_view` sizes 14 KV slots; closed-form layer counts.
- `src/server/prompt_cache/snapshot_sizing.rs`: `linear_state_count` (42, not 24).
- `src/server/sensenova_startup_guard.rs`, `src/commands/generate.rs`: early refusals.

### 4.3 Data Model Changes

None.

## 5. Learning Points

### 5.1 Visits versus layers

**Concept:** with looped decoding, a physical layer is a weight set and a visit is an execution with its own recurrent or KV state.

**Application:** anything that is per-sequence state, or sized from layer count, must be keyed by visit. Anything that is weights stays keyed by layer.

### 5.2 Distinguishing a small effect from a bf16 gap

A negative-control arm can pass a top-1 gate when its true effect is the size of the implementation noise. The paired 2x2 below is the pattern to reuse.

## 6. Further Learning

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| mHC | multi-stream residual routing with a doubly stochastic mix | the routed block |
| Sinkhorn | iterative row and column normalization | f32, log space |
| YaRN | RoPE interpolation scaling | reused from #3215 |

Related: issue #3217; PR #3215 (YaRN for Qwen 3.5); PR #3865 (parity-check approach for another VLM).

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 28 |
| Lines added | +2753 |
| Lines deleted | -90 |
| Tests added | 34 `sensenova` tests plus startup, sizing and detection tests |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 | looped plan, mHC, loader, server path |
| Security | 1 | config caps, closed-form layer counts |
| Correctness | 2 | snapshot sizing by visit, prompt lookup refusal |
| Documentation | 2 | `docs/supported-models.md`, `NOTICE` |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `54dae779a` | feat | add SenseNova-Loop-9B support |
| `aeb80807e` | fix | refuse parallel and speculative flags before load |
| `77a10ec33` | fix | size snapshots by visit, refuse prompt lookup |
| `45c9d0d7f` | test | detection and mlxcel arch listing |
| `e282ef66a` | fix | cap config counts at load and sizing |
| `ad99d1909` | docs | list config limits in the supported models row |

## 8. Follow-up Actions

### Required
- [ ] None blocking.

### Monitoring Required
- Decode throughput: 2.7 to 4.0 tok/s is uninvestigated; the spread may be the GB10 bimodal launch-bound noise or something specific to 56 visits.

### Future Improvements
- A quantized (mlx-vlm converted) arm: only bf16 was run, and a quantized router is refused.
- A literal left-padded batch: the batched check used equal-length rows, not left-padded ones.
- Video input is out of scope.
- Decode profiling of the looped path.

## Appendix

### A. Test Results

`cargo test --profile test-fast --features cuda -p mlxcel --lib`, `--test-threads=1`: `sensenova` 34; `qwen3_5` 62; `qwen35` 38; `llama_runtime` 61; `models::detection` 124; `models::registry` 23; `model_metadata` 8; `execution::kv_arch` 69; `execution::config_fields` 8; `execution::memory_estimate` 78; `snapshot_sizing` 28; `loading::vlm` 346; `batched_decode_coverage` 14; `loaded_model` 12; `webui::load_profile` 5; `muse_glimmer_startup` 8. All passed. Clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py` and `check_env_var_docs.py` are clean. Sinkhorn 2x2 and 4x4 match mlx-vlm to 1e-6.

### B. Real checkpoint validation

Checkpoint `sensenova/SenseNova-Loop-9B` (bf16, 19 GB), GB10 (sm_121), reference mlx-vlm `4a59281a`. mlx-vlm cannot load the `auto_map` remote code without torch, so the reference used a scratch checkpoint copy with symlinked shards and `auto_map` removed.

- **CLI text**: 18-token prompt ids equal; 128 of 128 greedy tokens match (thinking on).
- **CLI image**: visible answer matches up to the 96-token cap.
- **Server**: image reply (45 tokens, thinking off) identical to mlx-vlm; a `get_weather` tool call parsed with `finish_reason: tool_calls`; two concurrent requests equal the sequential outputs.
- **Refusals**: `--draft-kind mtp`, `--draft-model`, `--draft-kind prompt-lookup`, `--image ... --draft-kind dflash`, `--tp-size 2`, `--pp-size 2` and the server equivalents exit with the family message.

### C. Teacher-forced traces

Negative arms are scratch checkpoint copies: identity (`eval_count` 1, `counts` [1]) and no-YaRN (`rope_type` default, `factor` and `original_max_position_embeddings` removed). "Decided" means a position whose top-2 logit gap is at least 2.0.

Image arm, 128 positions, 277-token identical prompt:

| arm vs mlx-vlm | top-1 disagreement | decided | perplexity |
|---|---|---|---|
| real config | 1 / 128 | 0 / 47 | -0.51% |
| identity plan | 35 / 128 | 1 / 47 | |
| no YaRN | 4 / 128 | 0 / 47 | +0.25% |

Text arm, 8,192 positions, up to 6,144 tokens of context:

| arm vs mlx-vlm | top-1 disagreement | decided | perplexity | mean abs dNLL |
|---|---|---|---|---|
| real config | 413 / 8192 | 2 / 3298 | +0.41% | 0.0953 |
| identity plan | 2475 / 8192 | 182 / 3298 | +62.5% | 0.8334 |
| no YaRN | 514 / 8192 | 2 / 3298 | +0.89% | 0.1155 |

The identity plan fails clearly. The no-YaRN arm does NOT fail the decided-position gate: at this context length the YaRN effect is about the size of the bf16 gap between the two implementations, so the trace gate cannot prove the YaRN path is exercised. Only a paired 2x2 distinguishes it, adding mlx-vlm run on the no-YaRN config:

| mlxcel arm | dNLL vs mlx-vlm YaRN | dNLL vs mlx-vlm no-YaRN | closer to YaRN / no-YaRN |
|---|---|---|---|
| YaRN | 0.0953 | 0.1133 | 4746 / 3400 |
| no YaRN | 0.1155 | 0.0966 | 3393 / 4753 |

Each mlxcel arm is closer to the mlx-vlm run with the same rope setting (sign test over 8,146 non-tied positions, about 15 sigma). The real arm's mean abs dNLL grows with context, 0.060 at context 0 to 0.133 at 6,144, and the no-YaRN pairing grows the same way (0.061 to 0.136), so the growth is not YaRN-specific. It looks like ordinary bf16 accumulation over recurrent and attention state, but this PR does not prove that.

### D. References

mlx-vlm `4a59281a189a9c01ca8c4570436bbb8881829ff7`; `examples/logit_trace`; `scripts/mlx_vlm_image_logit_trace.py`; `scripts/compare_logit_traces.py`.
