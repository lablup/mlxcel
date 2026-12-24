# Technical Report: PR #3612 - Kimi-Linear on OpenXLA: KDA delta mixer, MLA, and sigmoid MoE

**Date**: 2026-12-01
**Status**: PR open (closes #3354, epic #564). Pre-merge report, committed under `.keep-reports`. Validated on IREE `local-task` and `hip` against a committed synthetic checkpoint. There is no real-checkpoint gate: only the 48B-A3B checkpoint exists and it does not fit the 31 GiB host. The production-width prefill also does not fit today (section 5).
**Languages**: Rust, StableHLO, Python
**Risk Level**: Medium

## Executive Summary

This PR makes `model_type = "kimi_linear"` load, emit, and batch on the OpenXLA/IREE backend. A Kimi-Linear block is one of two token mixers followed by a dense or sigmoid-routed MoE FFN: KDA (Kimi Delta Attention, the per-channel gated delta rule) on the 1-based layers listed in `linear_attn_config.kda_layers`, and MLA on every other layer. The KDA mixer runs three short causal convs, a per-channel log decay built from `A_log` and `dt_bias`, `beta = sigmoid(b_proj(x))`, the gated delta-rule primitive landed in #3352 in `PerChannel` mode, and a gated RMSNorm output projection. The MLA layer reuses the existing DeepSeek-V3 attention path with a direct query projection and the split per-head `embed_q` / `unembed_out` expansion, at the layer's compact KV-cache row. The FFN is the sigmoid grouped router from #3345.

The KDA layers thread two f32 state tensors through the recurrent ABI that already carries Mamba and RWKV7 state: `delta_s [L_delta, Hv, Dk, Dv]` and `delta_conv [L_delta, K-1, 3*Hv*Dk]`. The three q/k/v short convs share one concatenated channel axis in the carried tail, which makes them one grouped depthwise conv in the graph. Prefill, single-token decode, and ragged continuous-batching decode all carry both tensors, and the ragged path does so per slot.

The evidence is a seeded synthetic checkpoint (4 layers, 3 KDA + 1 MLA, 8 experts top-2, `hidden 32`) and its greedy continuation recorded from mlxcel's own MLX eager model, committed under `spike/openxla/kimi_linear_reference/`. On `hip` the 40-token oracle gate prints `TOKEN-EXACT PASS`, and the `B=4, N=8` batch gate prints `REFERENCE-EXACT PASS` at 2115.331 tok/s. On `local-task` the same two gates pass at 2812.906 tok/s. The per-channel KDA probe is within 3.87e-7 of the fp32 reference at the synthetic geometry and within 2.68e-7 at the 48B geometry, against a 5e-5 bar. Four new goldens are registered and every pre-existing golden re-emits byte-identically.

Two limits are load-bearing and are not softened below. First, the synthetic checkpoint is the entire evidence for this family: there is no real-checkpoint gate, and the oracle is mlxcel's own MLX implementation, not an independent HF implementation. Second, at the 48B KDA geometry one per-channel prefill plans 798.1 MiB of transient at capacity 256 and 12,739.5 MiB (12.4 GiB) at capacity 4096, which cannot coexist with the 48B weights on 31 GiB. The wiring keeps MLX's chunk 64 and records chunk reduction or `Dk` blocking as the follow-up.

## 1. Problem Statement

### 1.1 Background

Epic #564 brings SSM, hybrid, and recurrent families to the OpenXLA/IREE backend. Kimi-Linear is the first family that combines a delta-rule recurrence with MLA attention and a routed MoE in one stack. Its KDA layer is the Kimi variant of the gated delta rule: the state is a per-head matrix `S [Hv, Dk, Dv]`, decayed by a per-key-channel log gate rather than one scalar per head, corrected by a rank-one key/value delta, and read through a per-head L2-normalized query. The delta primitive itself, including its chunked prefill and one-step decode, already existed from #3352, but no model layer used its `PerChannel` mode, and nothing wired the surrounding Kimi block.

The attention layers are MLA in the DeepSeek-V3 shape, with two layout differences from the existing Youtu-VL path: the query is a direct `[n_q * q_head_dim, hidden]` projection with `q_lora_rank = 0`, and the latent-to-key/value expansion ships as a per-head `embed_q` / `unembed_out` pair instead of a fused `kv_b_proj`. The FFN is the sigmoid grouped router with a per-expert correction bias and stacked `switch_mlp` experts, which #3345 introduced for other families.

### 1.2 Existing Issues

- **No config reader.** `Config::from_json_str` had no `kimi_linear` branch, so the checkpoint could not be parsed at all, and the `linear_attn_config` block (1-based KDA layers, separate KDA head geometry, short-conv width) had no representation in `Config`.
- **No KDA model layer.** The delta primitive in `emitter/delta.rs` could express the recurrence, but nothing built the three q/k/v short convs, the `A_log` / `dt_bias` log decay, the sigmoid beta, the per-head L2 normalization, the gated RMSNorm output, or the block's residual and FFN.
- **The MLA path assumed one checkpoint layout.** `MlaLayerW` required a q-LoRA pair (`q_a`, `q_a_norm`, `q_b`) and a fused `kv_b`, so neither the direct query projection nor the split per-head expansion could be expressed without a second attention path.
- **No delta state in the recurrent ABI.** `RecurrentLayers` knew the Mamba, RG-LRU, and RWKV7 state flavors. Kimi-Linear needs one delta-rule matrix plus a conv tail whose column count is the concatenated `[q|k|v]` width, not the Mamba conv width.
- **No checkpoint contract.** The MLX-converted layout flattens `A_log` and `dt_bias`, names the three convs separately, and stacks experts. Nothing checked those shapes, so a wrong layout would have failed deep in the loader or produced a silently wrong model.
- **No golden or numeric gate.** The structural registry had no Kimi-Linear fixture, so a graph change could not be caught byte-exactly, and no probe covered `PerChannel` at production head geometry.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Kimi-Linear stays unrunnable on the OpenXLA backend | High | Certain |
| A hand-written KDA block drifts from the MLX reference in the log gate, beta, or output gate, producing fluent but wrong text | High | High without a gate |
| The MLA layout is forced into the q-LoRA / fused-`kv_b` shape, silently mis-loading the checkpoint or dropping the RoPE slice | High | Medium |
| The conv tail is dropped or shared incorrectly between prefill and decode, so a batched request diverges after the first decode step | High | Medium |
| A checkpoint with the raw HF layout loads and generates nonsense instead of failing at shape check time | High | Medium |
| The synthetic-only evidence is read as production validation | High | Medium, if the limit is not stated |

## 2. Change Summary

| Area | Files | Change |
|---|---|---|
| Config reader and checkpoint check | `src/lib/mlxcel-xla/src/emitter/kimi_linear_config.rs` (new, 376 lines) | `from_json`, the KDA / MLA / MoE schedule, `validate_checkpoint` for every KDA, MLA, and MoE tensor |
| KDA mixer and weight order | `src/lib/mlxcel-xla/src/emitter/kimi_linear_emit.rs` (new, 413 lines) | `KdaMixerW`, `take_layer_weights`, `emit_kda_prefill`, `emit_kda_step`, `emit_kda_mixer`, the concatenated conv, the per-channel log gate, the gated RMSNorm output |
| Model wiring | `emitter/model.rs`, `emitter/model_recurrent.rs`, `emitter/model_rwkv7.rs` | `MixerKind::Kda` dispatch, `DeltaLayerState` in `RecurrentLayers` with split / split_rows / join / join_rows, optional MLA weight fields, compact KV row lookup |
| Emitter seams | `emitter/config.rs`, `emitter/mod.rs`, `emitter/recurrent_config.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/delta.rs` | `WeightScheme::KimiLinear`, `Config::delta`, `state_tensors`, checkpoint dispatch, `projection_dim` / `conv_dim` |
| Weights | `src/weights.rs`, `src/weight_names.rs` | `push_kimi_layer_specs_for`, the `KimiLinear` scheme names, the packed / shared expert branches |
| Goldens | `src/lib/mlxcel-xla/assets/kimi_linear/` | `config.json` plus `decode`, `prefill`, `prefill_logits`, and `decode_ragged_logits_b4` MLIR, registered in `validation.rs` |
| Tests | `emitter/kimi_linear_tests.rs` (new, 275 lines) | Schedule and state ABI, weight order, checkpoint shapes, graph structure, rejected variants, opt-in golden freeze |
| Reference and evidence | `examples/xla_kimi_linear_oracle.rs` (new), `spike/openxla/kimi_linear_reference/` | Seeded synthetic checkpoint generator, MLX eager greedy oracle, gate logs, probe JSON, provenance |
| Docs and tooling | `src/lib/mlxcel-xla/README.md`, `spike/openxla/FINDINGS_ssm.md`, `spike/openxla/delta_oracle.py`, `scripts/ci/check_env_var_docs.py` | Family section, the production-geometry measurement, the `kimi_prod` probe dims, the `MLXCEL_FREEZE_KIMI_LINEAR` allowlist |

40 files, +9596 / -18. Most of the line count is the four committed goldens (963 + 2723 + 2707 + 978 lines) and the oracle generator.

### 2.1 The KDA mixer

`emit_kda_prefill` and `emit_kda_step` are the same pipeline at two ranks. Given the normalized block input `hn`:

1. Project q, k, v separately with `[Hv*Dk, hidden]` weights, concatenate them on the channel axis to `[rows, 3*proj]`, prepend the carried conv tail `[K-1, 3*proj]`, and run one depthwise causal conv with the three checkpoint convs concatenated to `[3*proj, 1, K]`. SiLU follows. The prefill recovers the new tail from the last live row with `tail_of_left_context`, so padded rows do not poison it.
2. Split the conv output back into q, k, v at `[rows, Hv, Dk]`. The primitive applies per-head L2 normalization to q and k (`use_qk_l2norm: true`) and scales q by `1/sqrt(Dk)`.
3. Build the per-channel forget gate: `f = f_b(f_a(hn))`, reshaped to `[rows, Hv, Dk]`, then `g = -exp(A_log) * softplus(f + dt_bias)`. `A_log` is the flattened `[Hv]` tensor and `dt_bias` the flattened `[Hv*Dk]` tensor; both are reshaped in the graph. The primitive exponentiates `g`, so this is the log-decay form, matching the MLX `compute_g` split where the model returns the log gate and the recurrence applies the outer `exp`.
4. Build `beta = sigmoid(b_proj(hn))` at `[rows, Hv]`.
5. Run `delta_prefill` (chunked, with the intra-chunk triangular system solved by forward substitution) or `delta_step`, returning the advanced `s`.
6. Gate the output: `y = o_proj(reshape(rms_norm(o, o_norm) * sigmoid(g_b(g_a(hn))), [rows, proj]))`. The RMSNorm is over the last axis with the `[Dk]` weight, applied per head before flattening.

The three conv weights are never applied as three separate convolutions. Concatenating them on the channel axis and running one depthwise conv over the concatenated q/k/v stream is exactly a grouped depthwise conv, and it lets the state keep one tail instead of three.

### 2.2 The MLA layer

The attention layers take a new weight shape in the same emitter path. `MlaLayerW` gains optional fields: `q` for a direct query projection, and `embed_q` / `unembed_out` for the split expansion. `emit_mla_attention` takes the compact KV row from `Config::attn_layer_index(li)` instead of using the block index, which is what a hybrid model needs: the tiny fixture's single MLA block is block 3 but KV row 0, so the cache is `[1, capacity, 1, 20]` rather than four empty rows.

`mla_split_expand_latent` contracts the cached latent `[S, R]` (or `[B, S, R]`) against `embed_q [n_q, R, qk_nope]` on the rank axis to produce keys `[..., n_q, qk_nope]`, and against `unembed_out [n_q, v_head, R]` to produce values `[..., n_q, v_head]`. The RoPE tables are built at `qk_rope_head_dim`, not at the full query head width, because Kimi rotates only the decoupled slice. `Config.head_dim` is set to `qk_nope + qk_rope`, so the attention scale is `q_head_dim^-0.5`.

### 2.3 The MoE FFN

The router is `MoeScoring::Sigmoid` with `correction_bias: true`, `n_group` / `topk_group`, `moe_renormalize`, and `routed_scaling_factor`, feeding `ExpertAct::SwiGlu` experts stacked as `[E, mi, h]` / `[E, h, mi]`. `first_k_dense_replace` and `moe_layer_freq` produce the layer mask. The checkpoint names are the MLX-converted ones: `mlp.gate.weight`, `mlp.e_score_correction_bias`, `mlp.switch_mlp.{gate,up,down}_proj.weight`. A non-sigmoid router activation is rejected at parse time, as is an out-of-range `top_k` or a group count that does not divide the expert count.

### 2.4 The config, weight, and checkpoint contract

`kimi_linear_config::from_json` reads `linear_attn_config.kda_layers` as 1-based layer numbers and rejects duplicates and out-of-range entries. Every other layer becomes `MixerKind::Attention`. It builds a `DeltaConfig` with `n_k_heads = n_v_heads = linear_attn_config.num_heads`, `head_k_dim = head_v_dim = linear_attn_config.head_dim`, `DeltaGate::PerChannel`, the MLX chunk 64, the configured short-conv kernel (default 4), and q/k L2 norm on. It rejects `mla_use_nope`, an odd `qk_rope_head_dim`, zero MLA dims, and a non-sigmoid router.

`validate_recurrent_checkpoint` dispatches `WeightScheme::KimiLinear` to `kimi_linear_config::validate_checkpoint`, which reads every safetensors header and compares each tensor to the shape the config implies. That includes the block norms, all KDA projections and convs, `A_log`, `dt_bias`, `o_norm`, every MLA tensor including the per-head pair, and the stacked expert bank. A missing tensor or a wrong shape fails the load. The reader accepts only the MLX-converted layout; a raw per-expert HF checkpoint fails on the missing `switch_mlp` tensors.

On the emitter side, `weights::push_kimi_layer_specs_for` and `kimi_linear_emit::take_layer_weights` are two hand-written lists in the same order, and `kimi_linear_weight_order_matches_the_checkpoint` asserts the exact sequence for all four layers (20 tensors per KDA layer, 13 for the MLA layer including the MoE bank). `weight_names::scheme_names` names the shared block norms and the `mlp.*` dense names; the KDA and MLA mixer names come from the two lists above.

### 2.5 State ABI

`Config::state_tensors()` returns exactly two specs for a Kimi-Linear config, in graph-argument order:

| Index | Name | Dims (tiny fixture) | Element |
|---|---|---|---|
| 0 | `delta_s` | `[3, 4, 16, 16]` | F32 |
| 1 | `delta_conv` | `[3, 3, 192]` | F32 |

`RecurrentLayers::split` and `split_rows` slice one row per KDA layer and reshape it to the unbatched `[Hv, Dk, Dv]` / `[K-1, conv_dim]` (prefill) or the batched `[B, Hv, Dk, Dv]` / `[B, K-1, conv_dim]` (decode). `join` and `join_rows` write each advanced row back with `dynamic_update_slice`. The single-sequence decode keeps both tensors in `util.global`s seeded by `@state_import`, exactly as the Mamba path does. Because `has_kv_cache()` is true and `has_recurrent_state()` is true, the config also pins f32 precision on every device.

### 2.6 The bug the gates caught

The first prefill graph was rejected by `iree-compile`: `per_channel_log_gate` multiplied the `A_log` term at `[rows, Hv, 1]` by the softplus term at `[rows, Hv, Dk]` and relied on implicit broadcast. StableHLO's elementwise multiply requires matching shapes, and the importer refused the graph. The fix is an explicit broadcast in the emitter before the multiply:

```rust
let a_log = b.reshape(&w.a_log, vec![hv, 1]);
let a_log = b.exponential(&a_log);
let a_log = b.negate(&a_log);
// The primitive wants one log-decay per key channel [rows, Hv, Dk], so
// expand the size-1 key axis here instead of emitting an elementwise
// multiply that mixes [rows, Hv, 1] with [rows, Hv, Dk].
let a_log = b.broadcast(&a_log, &[a_shape.len() - 2, a_shape.len() - 1], a_shape);
```

The goldens were re-frozen after this change, so the committed bytes are the post-fix graphs. This is the one instance in the PR where the structural and runtime gates did the job they exist for: the shape error is invisible in Rust and would have surfaced only as a compile failure at load time.

## 3. Technical Decisions

### 3.1 Reuse the gated delta-rule primitive instead of writing a KDA kernel

**Context.** #3352 landed a chunked gated delta rule with two gate modes. KDA is the per-channel mode of that recurrence plus model-level projections.

**Alternatives Considered:**

| Option | Pros | Cons |
|---|---|---|
| New KDA-specific kernel | Could specialize the conv and gate fusion | Duplicates the triangular solve, padding masks, and chunk scan that #3607 already gated |
| **Chosen: `DeltaGate::PerChannel` on the existing primitive** | The recurrence, padding, and state shapes are already probe-gated on `local-task` and `hip` | The primitive has no chunk knob and its shape-driven transient is the production limit recorded below |
| Lower KDA to a sequence of scalar gates | Reuses only the scalar path | Changes the math: KDA's decay is per key channel |

**Rationale.** The recurrence is identical; only the model-level projections and the gate shape differ. Reusing the primitive keeps one implementation of the delta rule and one set of probe gates across Qwen3-Next / Qwen3.5 and Kimi-Linear. The Kimi layer adds only code that the other families do not have: three short convs, the `A_log` / `dt_bias` log decay, beta, and the gated RMSNorm output.

**Trade-offs.** The primitive's prefill form is the chunk-64 substitution with a `[chunks, Hv, chunk, chunk, Dk]` decay-ratio tensor. That is exactly the tensor that makes production width unaffordable at `Dk = 128` (section 4.4). A KDA-specific kernel could have chosen a different blocking, but the PR deliberately does not add one because the primitive exposes no chunk control.

### 3.2 Three short convs become one grouped depthwise conv and one tail

**Context.** The reference applies a separate causal depthwise conv to each of q, k, and v, each with a `[proj, K, 1]` weight.

**Alternatives Considered:**

| Option | Pros | Cons |
|---|---|---|
| Three conv calls with three tails | Mirrors the reference literally | Three carried state slices; three graph nodes; more state rows |
| **Chosen: concatenate weights and streams, one depthwise conv, one `[K-1, 3*proj]` tail** | One tail, one conv, exactly equivalent | The tail is a single concatenated tensor, so per-stream debugging needs slicing |
| Fold the conv into the projections | Fewer nodes | Changes the arithmetic: the conv is causal over the projected stream, not over the input |

**Rationale.** A depthwise conv over a concatenated channel axis with concatenated weights is a grouped depthwise conv; the arithmetic is identical. The concatenated tail is `3*Hv*Dk` wide and is also what the state spec declares. `conv1d_over_left_context` and `conv1d_causal_step` already handle the left context and the tail, so the mixer does not add a new conv implementation.

**Trade-offs.** The state tensor is a single row per layer, which is simpler for the ABI but means the three streams cannot be reset independently. Nothing in the family needs that.

### 3.3 Make the per-channel broadcast explicit

**Context.** The log gate has a `[Hv, 1]` factor and a `[Hv, Dk]` factor. Rust's type system carries shapes, but StableHLO elementwise ops require equal shapes.

**Decision.** Reshape `A_log` to `[Hv, 1]`, then broadcast it to the full `[rows, Hv, Dk]` shape before the multiply. `dt_bias` is broadcast to the same trailing shape. This is also what the commit message records, because the first version failed `iree-compile`.

**Trade-offs.** One extra broadcast op per KDA layer per graph. That is negligible against the delta-rule chunk work, and it removes a class of shape error that the compiler otherwise reports without a source location.

### 3.4 Widen `MlaLayerW` with optional fields rather than add a second MLA path

**Context.** The existing MLA path supports Youtu-VL's DeepSeek-V3 checkpoint: a q-LoRA down/up pair with a norm, and a fused `kv_b_proj`. Kimi ships a direct q projection and the per-head expansion.

**Alternatives Considered:**

| Option | Pros | Cons |
|---|---|---|
| A second `emit_kimi_mla` function | Keeps each path simple | Duplicates masking, RoPE splicing, cache read and write, and the output projection |
| **Chosen: optional fields on `MlaLayerW` and one branch at each site** | One attention path, one set of cache and mask tests | Every access to `q_a` / `kv_b` becomes an `expect`, and a malformed config can only fail at emit time |
| Convert `embed_q` / `unembed_out` to a fused `kv_b` at load | Keeps the emitter unchanged | Changes the tensor layout on load, and `decompose_kv_b_proj` is a lossy direction for this pair |

**Rationale.** The shared parts (RoPE, causal mask, cache layout, output projection) are the majority of the function and are already gated by other families. Two optional branches are less code and less test surface than a parallel function. The optional fields are `Option`, so the Youtu-VL path is unchanged.

**Trade-offs.** The mismatch between a config that sets neither pair and a model that needs one is caught by an `expect` at emit time, not at parse time. `validate_checkpoint` catches the missing-tensor case earlier, so this is a defense-in-depth gap, not the primary check.

### 3.5 Accept only the MLX-converted layout, and check every shape

**Context.** The upstream HF checkpoint stores per-expert tensors and a different KDA tensor spelling. The MLX implementation already sanitizes to a flattened, stacked layout.

**Decision.** The reader and the spec lists name the MLX-converted layout only. `validate_checkpoint` compares every declared tensor to the safetensors header, so a raw HF checkpoint fails on the missing `switch_mlp.*` names, and a partially converted one fails on the first shape mismatch. The `kimi_linear_checkpoint_check_accepts_exact_shapes` test asserts both a wrong shape and a missing `dt_bias` fail.

**Trade-offs.** A user with a raw HF checkpoint must convert it first. That is the same contract the MLX backend uses, and it avoids maintaining two tensor-name mappings and a conversion at load.

### 3.6 A synthetic checkpoint plus the MLX eager model as the whole evidence

**Context.** Only the 48B-A3B checkpoint is published, and it does not fit the 31 GiB host. HF's `modeling_kimi_linear.py` cannot run its chunked KDA path on CPU, so there is no HF oracle available here either.

**Alternatives Considered:**

| Option | Pros | Cons |
|---|---|---|
| Wait for a smaller real checkpoint | Strongest evidence | Blocks the family indefinitely |
| Port HF's Triton KDA to CPU for the oracle | Independent implementation | A second implementation of the exact math under test; large and error-prone |
| **Chosen: seeded synthetic checkpoint plus mlxcel's MLX eager model** | Reproducible from the repo alone, exercises both mixers, the MoE, and all three layouts | Shares the reference implementation with the port; does not prove production geometry |
| Synthetic checkpoint plus an independent float64 oracle | Independent operator check | Not written in this PR; see follow-up |

**Rationale.** The example `xla_kimi_linear_oracle.rs` owns both halves: it writes the checkpoint from an LCG seeded `0x5eed3354`, reloads the written safetensors, runs `KimiLinearModel::from_weights` greedily for 40 tokens with no EOS stop, and writes the `oracle_continuation.py` JSON that `xla_oracle_check` and `xla_batch_bench` already consume. The fixture has 4 layers (3 KDA + 1 MLA), 4 KDA heads of width 16, MLA with `kv_lora_rank 16`, `qk_nope 8`, `qk_rope 4`, `v_head 8`, 8 experts top-2, and tied embeddings. The prompt is ids 1 through 8. The recorded continuation is `[53,49,1,107,26,26,61,49,49,101,98,90,81,72,57,92,21,21,82,86,61,61,61,61,33,32,32,32,3,3,106,71,24,43,111,54,62,64,64,97]`.

**Trade-offs.** This is the central limitation, not a detail. A shared semantic error between `src/models/kimi_linear.rs` and the emitter would pass both gates. The fixture is `hidden 32` with 3 KDA layers, so it does not exercise the production `Hv = 32`, `Dk = 128` geometry in a whole-model run, and it does not exercise a real tokenizer, real weights, or a long prompt. The separate per-channel probe covers the primitive at the 48B dims, but only at the operator level.

## 4. Verification

### 4.1 Unit, emit, and golden tests

`kimi_linear_tests.rs` adds six test functions: the schedule and state ABI (three KDA layers then one attention layer, one KV row, two state specs, f32 pinning, sigmoid router with correction bias), the exact weight order against the four-layer checkpoint, the checkpoint shape check including a wrong shape and a missing tensor, the graph structure for decode / prefill / ragged (KDA weights on linear layers, MLA weights on the attention layer, both state tensors threaded, no `ssm_h` / `ssm_conv`, one compact KV row `1x32x1x20`, the router bias and stacked experts), the rejected variants (`mla_use_nope`, a softmax router, an out-of-range or duplicate `kda_layers` entry, `top_k` above the expert count), and the opt-in golden freeze under `MLXCEL_FREEZE_KIMI_LINEAR`.

The PR body reports `cargo test -p mlxcel-xla --lib` at 608 passed, with every pre-existing golden byte-identical; clippy `-D warnings` clean; `cargo fmt --check` clean; and `make verify-env-var-docs`, `make verify-versions`, `make verify-kernel-dtype-keys`, and `make verify-used-by` passing. No test log is committed, so those counts are the PR body's report rather than an artifact in the tree.

The four new goldens are registered in `validation::REGISTERED` as `KIMI_LINEAR` and emitted at the default context capacity 256:

| Golden | Lines | `stablehlo.*` ops | `dot_general` |
|---|---|---|---|
| `decode.mlir` | 963 | 928 | 62 |
| `prefill.mlir` | 2723 | 2716 | 104 |
| `prefill_logits.mlir` | 2707 | 2702 | 104 |
| `decode_ragged_logits_b4.mlir` | 978 | 973 | 62 |

They pin graph identity at tiny shapes, not performance. The sample / non-sample split matches the other families: `decode` and `prefill` return sampled ids, and `prefill_logits` and `decode_ragged_logits_b4` return logits.

### 4.2 The per-channel KDA probe

`delta_lowering_measure.py` and the probe JSON cover the primitive at two geometries: the synthetic KDA dims (`Hk = Hv = 4`, `Dk = Dv = 16`, conv 4) and the 48B geometry (`Hk = Hv = 32`, `Dk = Dv = 128`, conv 4). The reference is the naive fp32 recurrence in `delta_oracle.py`. Tolerance is 5e-5.

| Device | Probe | Input | o max-abs | s max-abs | Worst |
|---|---|---|---|---|---|
| local-task | prefill | rows 256, real_len 200 | 2.68e-7 | 3.87e-7 | 3.87e-7 |
| local-task | decode | rows 3, real_len 1 | 4.47e-8 | 1.79e-7 | 1.79e-7 |
| hip | prefill | rows 256, real_len 200 | 1.64e-7 | 3.58e-7 | 3.58e-7 |
| hip | decode | rows 3, real_len 1 | 4.47e-8 | 1.19e-7 | 1.19e-7 |
| hip, 48B geometry | prefill | rows 256, real_len 200 | 3.73e-8 | 2.68e-7 | 2.68e-7 |
| hip, 48B geometry | decode | rows 3, real_len 1 | 7.45e-9 | 1.19e-7 | 1.19e-7 |

The `s` column is the state and `o` the output. Every row passes. The synthetic-geometry prefill error is 3.87e-7 on `local-task` and 3.58e-7 on `hip`; at the 48B geometry it is 2.68e-7. The state error dominates the output error in every row, which is expected: the output is read after a decayed state update.

### 4.3 Whole-model gates

`hip`, committed `hip-oracle-check.log` and `hip-batch-b4-n8.log`:

```
device = hip, prompt = 8 tokens, reference = 40 tokens
RESULT: TOKEN-EXACT PASS (OpenXLA greedy == HF oracle)
```

```
phase 2: 46 pump steps, 8 requests served, 170 tokens
throughput: 2115.33 tok/s batched (vs 1605.15 tok/s sequential baseline, 1.3x)
RESULT: REFERENCE-EXACT PASS (every request matches its single-seq reference)
BENCH	device=hip	B=4	N=8	tok_s=2115.331	pass=true
```

`local-task`, committed `local-task-oracle-check.log` and `local-task-batch-b4-n8.log`:

```
device = local-task, prompt = 8 tokens, reference = 40 tokens
RESULT: TOKEN-EXACT PASS (OpenXLA greedy == HF oracle)
```

```
phase 2: 46 pump steps, 8 requests served, 170 tokens
throughput: 2812.91 tok/s batched (vs 1859.77 tok/s sequential baseline, 1.5x)
RESULT: REFERENCE-EXACT PASS (every request matches its single-seq reference)
BENCH	device=local-task	B=4	N=8	tok_s=2812.906	pass=true
```

The batch run uses `B_max = 4`, `N = 8`, a full prompt of 8, no buckets, and per-request capacities from 12 to 24. Both runs serve 170 tokens in 46 pump steps. The label in `xla_oracle_check` says "HF oracle"; the reference file is the MLX eager continuation described above.

The `local-task` batch engine load took 14.66 s, against 0.19 s on `hip`. That is a compile/load-time difference of the CPU backend, not a throughput result.

### 4.4 Production geometry, measured

`delta_lowering_measure.py --dims kimi_prod` (the 48B KDA geometry, `Hk = Hv = 32`, `Dk = Dv = 128`, conv 4), `llvm-cpu` compile. Raw rows are in `spike/openxla/kimi_linear_reference/delta-production-geometry.json`.

| Capacity | stablehlo ops | MLIR KiB | Compile s | Peak RSS MiB | Dispatches | Transient MiB | Worst error | Run s |
|---|---|---|---|---|---|---|---|---|
| 256 | 601 | 58.3 | 4.4 | 181.6 | 116 | 798.1 | 3.58e-7 | 0.2265 |
| 4096 | 1921 | 200.6 | 17.01 | 265.3 | 476 | 12,739.5 | 5.36e-7 | 2.6525 |

The transient is the `[chunks, Hv, chunk, chunk, Dk]` decay-ratio tensor. It grows about linearly with capacity: 16 times the capacity costs about 16 times the transient. Correctness holds at both capacities, so the problem is memory, not numerics. 12,739.5 MiB is 12.4 GiB for one layer's prefill, and it cannot coexist with the 48B weights on a 31 GiB host.

`FINDINGS_ssm.md` records the sanctioned fallbacks: a smaller chunk, which would land near 6.2, 3.1, and 1.5 GiB at 32, 16, and 8 by the same roughly linear ratio, or blocking the `Dk` axis of the ratio tensor. Neither is implemented or validated in this PR. The primitive's probe has no `chunk` knob, so the Kimi-Linear wiring keeps MLX's chunk 64 and the limitation is recorded rather than worked around.

### 4.5 Reproducibility inputs

| Item | Value |
|---|---|
| Checkpoint | Seeded synthetic, `LCG 0x5eed3354`, 4 layers (3 KDA + 1 MLA), 8 experts top-2 |
| Generator | `cargo run --example xla_kimi_linear_oracle -- --out spike/openxla/kimi_linear_reference` |
| Oracle | `mlxcel` MLX eager `KimiLinearModel::from_weights`, greedy temperature 0, no EOS stop, f32 |
| Prompt | ids `[1,2,3,4,5,6,7,8]`, 40 recorded greedy tokens |
| Device | IREE `hip` (gfx1151) and IREE `local-task` (llvm-cpu) |
| Base commit | `b70cce44b` (the PR commit) |

`provenance.json` records the arch, issue, generator, oracle, checkpoint layout, dims, seed, and the synthetic-only note. The `hip` logs name `models/hf/kimi-linear-tiny`, a separate path from the committed fixture directory, and no hash ties the two in the committed evidence.

## 5. Limits

- **The synthetic checkpoint is the entire evidence for this family.** Only the 48B-A3B checkpoint exists and it does not fit the 31 GiB host, so no real KDA, MLA, or MoE weight has run through this emitter. There is no real-checkpoint token-exact gate, no real tokenizer, and no real long prompt. Everything in section 4.3 is a `hidden 32`, 4-layer fixture.
- **The oracle is not independent.** `KimiLinearModel` is mlxcel's own MLX implementation, and the emitter follows it. A shared semantic error in the log gate, beta, output gate, or MLA expansion would pass both whole-model gates. The `PerChannel` probe compares against a separate naive recurrence, but only at the operator level, and `delta_oracle.py` was written from the same reference.
- **Production width does not fit today.** At the 48B KDA geometry one per-channel prefill plans 12,739.5 MiB of transient at capacity 4096 (798.1 MiB at 256). That cannot sit beside the 48B weights on 31 GiB. Chunk reduction and `Dk` blocking are proposed but not implemented, and the primitive has no chunk knob.
- **The memory numbers are compile-time plans, not a runtime measurement.** They are `llvm-cpu` compile and run rows from `delta_lowering_measure.py`, not a 48B model run on a GPU. They bound the transient tensor, not the total model footprint.
- **No CUDA run.** `hip` and `local-task` are the only devices. The CUDA path is untested for this family.
- **No server-path gate.** The gates use `xla_oracle_check` and `xla_batch_bench`. No `mlxcel-server` request was served, so the worker integration, `/metrics`, streaming, and stop strings were not exercised for Kimi-Linear.
- **The fixture does not exercise the production geometry in a whole model.** It has 4 KDA heads of width 16. The 48B model has 32 heads of width 128 and about 48B parameters. The probe covers the primitive's dims, not the full stack.
- **The goldens are tiny-shape artifacts.** They pin graph bytes at context capacity 256 and the fixture dims, not performance or production shapes.
- **One-shot throughput.** 2115.331 tok/s and 2812.906 tok/s are single runs of `xla_batch_bench` at `B=4`, `N=8`, each against its own sequential baseline. No repeats or variance are reported, and the `local-task` number is a CPU result.
- **The shared-expert branch is unexercised.** The spec list names `mlp.shared_experts.*` when `num_shared_experts > 0`, but the fixture sets it to 0 and `validate_checkpoint` does not check those tensors.
- **No quantized or narrow path was gated.** The reader forwards a `quantization` block, but every run here is unquantized f32. Nothing validated a quantized Kimi-Linear checkpoint, packed or otherwise.
- **The `hip` fixture path is not hashed.** The log loads `models/hf/kimi-linear-tiny`; the committed oracle and probe were generated in the reference directory. The two are presumably the same checkpoint, but the committed evidence does not prove it with a hash.
- **The per-channel probe has no HF chunk reference.** HF has no chunked per-channel reference, so the probe uses the naive fp32 recurrence. That is a correct but slow oracle, and it does not cover the inter-chunk carry at production dims beyond two capacities.

## 6. Learning Points

- **A model family is mostly wiring, and the wiring is where the bugs live.** The delta rule, the MLA expansion, and the MoE router all existed. What this PR adds is the projection algebra around them, and the one failure the gates caught was a shape mismatch in a broadcast, not a math error.
- **Concatenating per-stream depthwise convs is a grouped conv, and a grouped conv wants one state tail.** Three convs with three tails is three state rows and three graph nodes for identical arithmetic. The concatenated form is also what makes the KDA state spec two tensors instead of four.
- **Explicit broadcasts are part of the StableHLO contract, not a style choice.** Rust carries shapes in the emitter, but the importer requires equal elementwise shapes. Relying on rank promotion produced a graph `iree-compile` rejects; a `broadcast` to the full trailing shape makes the intent and the bytes agree.
- **A hybrid model's KV row is not its block index.** `attn_layer_index` already existed for Jamba-style models, and the MLA path had to start using it. A single attention layer at block 3 with a four-slot cache would otherwise allocate three empty layers of cache and write the wrong row.
- **MLA checkpoints come in more than one layout.** Optional weight fields are enough to support both the fused `kv_b` form and the split `embed_q` / `unembed_out` form without a second attention function. The cost is emit-time `expect`s, which the checkpoint validator backs up.
- **An oracle shares its bugs with the port when it is the same codebase.** Recording the oracle from mlxcel's MLX model is the only CPU-runnable option here, and it proves the two implementations agree. It does not prove the reference is right. The honest response is a stated limit and a follow-up, not a stronger claim.
- **Measure the tensor that the production dims multiply.** The primitive was already correct at `Dk = 8` with a 107 MiB transient. At `Dk = 128` the same graph plans 12.4 GiB, and no amount of correctness evidence changes that the shape does not fit.

## 7. Related Work

- #3352 / PR #3607 and `TECHNICAL_REPORTS/0.9/3607-gated-delta-rule-xla-20261201.en.md`: the chunked gated delta-rule primitive this PR reuses in `PerChannel` mode.
- #3345 / PR #3411 and `TECHNICAL_REPORTS/0.9/3411-sigmoid-grouped-moe-routing-20261125.en.md`: the sigmoid grouped router and correction bias.
- #3340: the per-slot recurrent state carry and the `[B, ...]` ragged state ABI. Kimi-Linear's `delta_s` / `delta_conv` use the same threading.
- #3356 / PR #3606: the RecurrentGemma work that generalized the state threading from `SsmConfig` slices to `Config::state_tensors()`.
- #3355 / PR #3609: RWKV7, the other family that adds a new state flavor to `RecurrentLayers` in this series.
- #3354: the issue. The PR closes it.
- #564: the epic for SSM, hybrid, and recurrent families on OpenXLA.
- `spike/openxla/FINDINGS_ssm.md`: the production-geometry measurement and the chunk / `Dk`-blocking follow-up.
- `src/models/kimi_linear.rs`: the MLX eager reference the emitter follows, and the model the oracle is recorded from.
- `spike/openxla/kimi_linear_reference/provenance.json`: the fixture's provenance record.

## 8. Follow-up

- Add a chunk control to the gated delta-rule primitive (or a `Dk`-blocked form) and measure it at `Hv = 32`, `Dk = 128`. The 12.4 GiB prefill transient blocks production width, and the estimates (about 6.2 / 3.1 / 1.5 GiB at chunk 32 / 16 / 8) are projections, not measurements.
- Run a real-checkpoint gate when a Kimi-Linear checkpoint that fits the host exists, or on a host with more memory. Until then the synthetic fixture is the only evidence.
- Write an independent float64 operator oracle for the KDA layer, as RWKV7 has, so the emitter is not only checked against the MLX reference it mirrors.
- Add a `mlxcel-server` end-to-end gate for the family, covering the worker path, streaming, stop strings, and `/metrics`.
- Add a CUDA run when a CUDA target is available.
- Exercise the shared-expert branch or remove it: the spec list names `mlp.shared_experts.*`, the fixture sets `num_shared_experts = 0`, and the checkpoint validator does not check those tensors.
- Record a whole-model logit-delta gate at a geometry closer to production, not only the operator probe.
- Validate a quantized Kimi-Linear checkpoint, or reject quantization at parse time so the supported set is explicit.
