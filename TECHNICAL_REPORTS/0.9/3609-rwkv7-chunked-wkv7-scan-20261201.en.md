# Technical Report: PR #3609 - RWKV7 on the OpenXLA backend, with a chunked WKV7 scan and token-shift state

**Date**: 2026-12-01
**Status**: PR open (closes #3355, epic #564). Pre-merge report, committed under `.keep-reports`. Validated on IREE `hip` (gfx1151) with the real checkpoint and on IREE `local-task` with the committed synthetic fixture. No CUDA run.
**Languages**: Rust, Python, Bash
**Risk Level**: Medium

## Executive Summary

RWKV7 (`model_type: "rwkv7"`) is attention-free. Its token mixer is a per-head matrix state advanced by the WKV7 generalized delta rule, plus two token-shift vectors and a layer-0 value residual that every later layer mixes back in. The OpenXLA emitter had no way to express any part of that, and `from_json_str` rejected the family. This PR adds the whole path: `MixerKind::Rwkv7` and `WeightScheme::Rwkv7` on every block, a fla-hub config reader, the WKV7 kernel (`emitter/ssm_rwkv7.rs`), the layer plumbing (`emitter/model_rwkv7.rs`), weight-name lock-step, committed byte-exact goldens, and two numeric gates.

The prefill does not unroll one recurrence step per prompt row. One step is the affine map `S -> S M_t + v_t k_t^T` with `M_t = diag(w_t) + a_t b_t^T`, so a chunk of rows is an inclusive scan of affine pairs composed as `(A1 A2, B1 A2 + B2)`. A chunk of 32 costs `log2(32) = 5` doubling steps, two batched `[rows, heads, head_dim, head_dim]` products each, instead of 32 sequential steps. Padded rows compose the identity `(I, 0)` and leave both the state and the token shifts untouched, which is what lets one graph serve every `real_len`. The state ABI is three f32 tensors in a fixed order: `wkv_s [L, H, hd, hd]`, `shift_attn [L, hidden]`, `shift_ffn [L, hidden]`.

On `hip` with `fla-hub/rwkv7-0.1B-g1` at revision `7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8`, `scripts/xla/validate_arch.sh` exited 0: the structural gate passed, gate 1 printed `RESULT: TOKEN-EXACT PASS` on 40 of 40 oracle ids, and gate 2 printed `RESULT: REFERENCE-EXACT PASS` with `BENCH device=hip B=4 N=8 tok_s=85.367 pass=true`. The shared CLI/server harness reported `CLI/HF ORACLE: 40/40 TOKEN-EXACT PASS` and `SERVER/CLI: 8/8 EXACT-TEXT AND TOKEN-COUNT PASS (['nonstream', 'sse'])`. The repo-local float64 operator gate prints `synthetic: tokens exact; worst ragged |logit delta| 1.192e-7` against a `3e-4` tolerance and needs neither a GPU nor a checkpoint.

What this does not establish is in section 5: the real-checkpoint gate never crosses a WKV7 chunk boundary (the prompt is 5 tokens, the chunk is 32), there is no CUDA or Apple-silicon run, the ignored original-checkpoint test was not run separately, and the oracle is the MLX eager model, not HF's Triton path.

## 1. Problem Statement

### 1.1 Background

Epic #564 brings SSM, hybrid and recurrent families to the OpenXLA/IREE backend. #3340 established the per-slot recurrent state carry that lets a recurrent family batch; #3338 and #3339 covered Mamba2 and its chunked scan. RWKV7 is a different recurrence. Per head, with `S` a `[head_dim, head_dim]` matrix:

```
S_t = S_{t-1} diag(w_t) + (S_{t-1} a_t) b_t^T + v_t k_t^T
y_t = S_t r_t
```

`w` is the decay `exp(-0.606531 * sigmoid(w_lora(tanh(...))))`, `a` is `-l2norm(k * k_k)`, `b` is that same normalized key times the vector-valued in-context learning rate `iclr = sigmoid(a_lora(...))`, and `r` is the receptance. The block also carries a token-shift state: the previous token's normed time-mix input and channel-mix input, each mixed through six and one learned vectors respectively. Layer 0 additionally seeds `v_first`, and every later layer mixes it into its own value through `v_lora`.

The state is not a KV cache, and it is not the Mamba2 `[H, P, N]` state either. It is a matrix per head advanced by a rank-one plus diagonal update, and the contract is that a chunked prefill produces exactly the same state and output rows as a per-token recurrence in f32.

### 1.2 Existing gaps

- **No matrix-valued recurrence with a vector learning rate.** `emitter/ssm.rs` and `ssm_scan.rs` implement the selective scan over `[T, H, P, N]`. They cannot express a state updated by `S a b^T` and read through `r`, and the `a` / `b` operands are per-token `[heads, head_dim]` vectors, not scalars.
- **No token-shift state in the recurrent ABI.** Every existing recurrent family threads one or two state tensors derived from its mixer. RWKV7 needs the previous token's normalized inputs for two different blocks, which no other family keeps.
- **The config reader rejected the family.** `Config::from_json` had no `model_type == "rwkv7"` branch, and the fla-hub layout has two traps: the WKV head count is `hidden_size / head_dim` (12 for the 0.1B checkpoint), while HF's `num_heads` field is 32 and is a different quantity; and the checkpoint's norm tensors carry biases (`norm_bias: true`) that the MLX eager reference never reads.
- **No usable HF oracle on CPU.** HF's `modeling_rwkv7.py` routes the time mix through `fla` Triton kernels. They cannot run on the CPU-only oracle environment, so the whole-model reference has to come from mlxcel's own MLX eager model, which the issue's user decisions permit.
- **bf16 checkpoint versus f32 graphs.** The XLA loader widens bf16 to f32 exactly, but the oracle has to be recorded on the same f32 values for a token-exact comparison to mean anything.

### 1.3 Risk of not addressing it

| Risk | Impact | Likelihood |
|------|--------|------------|
| RWKV7 remains unrunnable on the OpenXLA backend | High | Certain |
| Later family work (the blocking issues) invents its own recurrence and diverges from the MLX reference | High | High without a gated kernel |
| A per-row unrolled recurrence makes the prefill graph grow with the prompt and the context capacity | High | High without the chunked form |
| Token-shift state is dropped or recomputed inconsistently between prefill and decode, producing fluent but wrong continuations | High | Medium |
| Chunk-boundary or padding bugs pass a short-prompt gate and fail at longer prompts | High | Medium |

## 2. Change Summary

| Area | Files | Change |
|---|---|---|
| Kernel | `src/lib/mlxcel-xla/src/emitter/ssm_rwkv7.rs` (new) | `wkv7_step`, `wkv7_prefill` (chunked affine scan), `project_time_mix`, `group_norm`, `finish_time_mix`, `channel_mix`, `prefill_block`, `step_block`, and the two `Rwkv7MixerW` / `LoraW` weight structs |
| Config | `src/lib/mlxcel-xla/src/emitter/rwkv7_config.rs` (new) | `Rwkv7Config`, `from_json`, `validate_checkpoint`, the decay / L2 / group-norm constants, `RWKV7_DEFAULT_CHUNK = 32` |
| Model plumbing | `src/lib/mlxcel-xla/src/emitter/model_rwkv7.rs` (new) | `Rwkv7LayerState` / `Rwkv7State` (`split`, `split_rows`, `join`, `join_rows`), `take_layer_weights`, `emit_block` |
| Emitter seams | `emitter/config.rs`, `emitter/mod.rs`, `emitter/model.rs`, `emitter/recurrent_config.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/model_recurrent.rs` | `WeightScheme::Rwkv7`, `MixerKind::Rwkv7`, `Config::rwkv7`, state-tensor specs, checkpoint validation, dispatch into the new module |
| Weights | `src/weights.rs`, `src/weight_names.rs`, `src/iree.rs` | `push_rwkv7_layer_specs`, the `Rwkv7` scheme names, and the loader squeeze of `x_*` from `[1,1,H]` to `[H]` |
| Goldens | `src/lib/mlxcel-xla/assets/rwkv7/` | `config.json`, `decode.mlir`, `prefill.mlir`, `decode_ragged_logits_b4.mlir`, registered in `validation.rs` |
| Tests | `emitter/rwkv7_tests.rs`, `tests/xla_rwkv7.rs` | 8 unit/emit tests and 2 ignored end-to-end gates |
| Oracles | `spike/openxla/rwkv7_oracle.py`, `spike/openxla/rwkv7_mlx_oracle.py` | Independent float64 reference that writes the synthetic fixture; recorder for the MLX eager 40-token oracle |
| Evidence | `spike/openxla/rwkv7_reference/` | `mlx-eager-oracle.json`, `synthetic-fixture/`, `local-task-synthetic.log`, `hip-validate-arch.log`, `hip-cli-server.log`, `hip-cli-server/` (39 files) |
| Tooling and docs | `scripts/ci/check_env_var_docs.py`, `docs/supported-models.md` | Allowlist `MLXCEL_FREEZE_RWKV7` as fixture authoring; document RWKV7 on the XLA backend |

68 files, +8977 / -5. The large line count is mostly the three committed goldens (671 + 1326 + 638 lines) and the `hip-cli-server/` request/response captures.

### 2.1 The math the emitter reproduces

**One step.** `wkv7_step` casts the state and every operand to f32, then builds `S diag(w)` by broadcasting `w` over the column axis, `v k^T` and `(S a) b^T` by broadcasting the corresponding per-head vectors, and reads `y = S' r`. `S'` is the state after the update, matching `src/models/rwkv7.rs`. `mm4`, `mv4` and `mm3` all go through `dot_general_keep_f32`, so a narrow graph cannot demote the recurrence.

**Prefill.** `wkv7_prefill` slices the prompt into static chunks of `chunk_size`. For each chunk it forms the pair `(M_t = diag(w_t) + a_t b_t^T, B_t = v_t k_t^T)`, then runs an inclusive scan: pairing an earlier `(A1, B1)` with a later `(A2, B2)` gives `(A1 A2, B1 A2 + B2)`. The scan is `log2(rows)` doubling steps, each two batched `[rows, heads, hd, hd]` products. The output uses the prefix matrix and the accumulated `B` separately, `y_t = S_in (A_t r_t) + B_t r_t`, which is two matvecs instead of materializing each row's state. The inter-chunk carry is one `mm3` per chunk, `S <- S M_last + B_last`.

**Padding.** A row at or past `real_len` gets `M = I` and `B = 0` through `select`, so it composes the identity and leaves the state unchanged. The returned token shifts come from row `real_len - 1` via `dynamic_slice`, with a `select` that keeps the caller's inputs when `real_len == 0`. That is why one prefill graph serves every live length without a second masking pass over the state.

**The rest of the block.** `project_time_mix` follows the reference op for op: token shift, `x + (prev - x) * x_*` for the six mix vectors, the four projections, `a_lora` with no activation, `g_lora` with sigmoid, `w_lora` with tanh, the `exp(-0.606531 * sigmoid(.))` decay, the L2-normalized key with `eps 1e-7`, the `k_k` scaling and the `k_a` key adjustment. `finish_time_mix` applies `LayerNormPerHead` with `eps 6.4e-4`, the `r_k` term, the sigmoid gate and `o_proj`. The channel mix is the token-shifted `value(relu(key(xx))^2)`. Layer 0 has a bias-free `pre_norm`, seeds `v_first`, and has no `v_lora`; every later layer requires `v_first` and mixes it with `sigmoid(v_lora(...))`.

### 2.2 Config and weight contract

`rwkv7_config::from_json` reads the fla-hub spelling: `decay_low_rank_dim`, `a_low_rank_dim`, `v_low_rank_dim`, `gate_low_rank_dim`, `head_dim`, `norm_eps`, `tie_word_embeddings`, and the optional non-HF `xla_chunk_size`. It sets `n_q = n_kv = 0`, so `has_kv_cache()` is false, and `WeightScheme::Rwkv7` on every layer. It rejects three variants at parse time instead of guessing: any affine quantization (no validated packed path), a `hidden_act` other than `sqrelu` / `relu2` (the channel mix is `relu^2`), and a `xla_chunk_size` that is not a positive power of two (the scan shifts by powers of two). `validate_checkpoint` then checks every tensor shape against the safetensors headers, including the two accepted shift-vector spellings `[1,1,H]` and `[H]`, the layer-0-only `pre_norm`, and the absent layer-0 `v_lora`.

`weights::push_rwkv7_layer_specs` and `rwkv7::take_layer_weights` are two hand-written lists that must stay byte-for-byte in the same order. `rwkv7_weight_order_is_lock_step_with_the_checkpoint_names` asserts the full sequence, so a reorder fails a unit test rather than a model load. The unused `*.bias` norm tensors are never read, because the MLX reference never reads them either.

### 2.3 State ABI

`Config::state_tensors()` returns exactly three specs, in graph-argument order:

| Index | Name | Dims | Element |
|---|---|---|---|
| 0 | `wkv_s` | `[L, H, hd, hd]` | F32 |
| 1 | `shift_attn` | `[L, hidden]` | F32 |
| 2 | `shift_ffn` | `[L, hidden]` | F32 |

Prefill takes and returns the three after the (absent) KV results. Single-sequence decode keeps them in `util.global`s seeded by `@state_import`, which the emit test asserts, along with the absence of `@kv_import` and `kcache`. Ragged decode takes and returns them at `[B, ...]`; `step_block` runs over `[B, H]` rows and each row advances its own state, so continuous batching needs no per-slot special case. `RecurrentLayers` gained an `rwkv7: Option<Rwkv7State>` field and dispatches split/join to it, leaving the Mamba paths untouched.

## 3. Technical Decisions

### 3.1 A chunked affine scan instead of a per-row recurrence

**Context.** The issue requires a chunked prefill and warns that the numeric target may force a smaller chunk.

**Alternatives considered:**

| Option | Pros | Cons |
|---|---|---|
| One recurrence step per prompt row | Simplest code, exact by construction | Cost grows with capacity; a 4096-row prompt is 4096 unrolled steps per layer |
| Chunk with a triangular solve, as the gated delta rule does | Reuses the #3352 machinery | WKV7's update here is already an affine map, so a solve adds work without removing any |
| **Chosen: inclusive scan of affine pairs inside a static chunk** | `log2(chunk)` doubling steps per chunk, two batched `[rows, heads, hd, hd]` products each; padded rows are the identity | Chunk size is part of the artifact identity; a `real_len` that does not fill the chunk pays for the padded rows |

**Rationale.** `(S a) b^T` equals `S (a b^T)`, so the whole step is affine in `S`, and an affine map composes associatively. The prefix property also gives each row its own transition matrix without materializing per-row states, so the output read is two matvecs. The chunk is static because the scan's shift-by-powers-of-two structure has to be unrolled, and a static chunk keeps the artifact byte-addressable under the existing golden/cache identity rules. The default 32 keeps 5 doubling steps and 11 batched products per chunk (10 scan products plus the carry) bounded.

**Trade-offs.** A 5-token prefill pads to a 32-row chunk and does 11 products for 5 useful rows. `xla_chunk_size` is the escape hatch, but changing it changes the graph bytes and therefore the cache key. The issue's recorded fallback is a smaller chunk if the numeric target were missed; the measured `1.192e-7` worst logit delta at chunk 4 never needed it.

### 3.2 Token shifts as threaded state, not a recomputation

**Context.** The time mix and the channel mix both need the previous token's normalized input, and a decode step cannot reconstruct it from the current token.

**Alternatives considered:**

| Option | Pros | Cons |
|---|---|---|
| Recompute from a token-window cache | No new state tensor | Requires retaining the previous token's pre-norm activation per layer, which is more state, not less |
| Derive from the current activation with the `x_*` vectors only | Cheapest ABI | Wrong by construction: the shift is the previous token's normed value, not a function of the current one |
| **Chosen: two explicit `[L, hidden]` f32 state tensors** | Exact, one row per layer, no extra dependency | Three tensors total; the prefill has to write the last live row |

**Rationale.** The MLX reference keeps the last normed row per block, so the port keeps the same quantity. Writing it from row `real_len - 1` with `dynamic_slice` and keeping the input when `real_len == 0` makes a padded prefill idempotent for a slot that has no new tokens. Ragged decode carries it per slot, which is what makes slot recycling correct.

**Trade-offs.** The budget per layer is `2 * hidden` f32 on top of the WKV matrix state, and the 8-tensor `XLA_MAX_STATE` budget still has room. Three tensors also means three `dynamic_update_slice` calls per layer in `join`, which shows up in the graph but not in correctness.

### 3.3 The MLX eager model as the whole-model oracle, with a float64 operator oracle underneath

**Context.** HF's RWKV7 remote code requires `fla` Triton kernels and cannot run in the CPU oracle environment. The issue's user decisions allow mlxcel's own MLX eager model as the oracle for exactly this case.

**Alternatives considered:**

| Option | Pros | Cons |
|---|---|---|
| HF remote code on CPU | Most independent | Needs Triton kernels; does not run |
| mlxcel MLX eager only | Reproducible on the project's own build | Shares the reference implementation with the port, so a reference bug is invisible |
| **Chosen: MLX eager for the real checkpoint, plus an independent float64 re-implementation for the operator gate** | The real-checkpoint gate uses a model the project trusts; the fixture gate checks the emitter against a separate implementation | The float64 oracle was written from `src/models/rwkv7.rs`, so it is independent code but not an independent specification |

**Rationale.** `rwkv7_mlx_oracle.py` runs the production CLI with `MLXCEL_BACKEND=mlx`, temperature 0, `--no-chat-template`, and records `prompt_ids` / `ref_token_ids` in the existing `oracle_continuation.py` shape, so `xla_oracle_check` and `xla_batch_bench` consume it unchanged. `rwkv7_oracle.py` is the second layer: it re-implements the forward in float64 from the MLX reference, writes a tiny checkpoint under the literal fla-hub tensor names, and records seven greedy trajectories with per-step logits. The fixture deliberately uses `num_heads: 5` while `hidden/head_dim` is 2, so the reader's "ignore HF's `num_heads`" rule is exercised, and it includes a 5-row prompt against `chunk_size: 4`, so the recurrence crosses a chunk boundary.

**Trade-offs.** A shared semantic misunderstanding between the emitter and the MLX reference would pass both whole-model gates; only the float64 oracle's independent code is a partial check, and it was written from the same source. This is recorded as a limit rather than papered over. The synthetic fixture also anchors only the tiny shapes, not the 12-head, 64-wide production geometry.

### 3.4 f32 pinning and an exact bf16-to-f32 widening for the oracle

**Context.** The checkpoint is bf16 and the XLA loader widens to f32 exactly; the MLX oracle must run on the same values for a token comparison to be meaningful.

**Decision.** `Config::pins_f32_precision()` is true for RWKV7. Every contraction uses `dot_general_keep_f32`, and the state tensors are f32. The oracle was recorded on `models/hf/rwkv7-0.1b-f32`, a byte-identical bf16-to-f32 widening, not on the bf16 checkpoint.

**Trade-offs.** A bf16 or f16 resident-weight path is not available for RWKV7. Quantization is rejected at parse time because there is no validated packed path for this weight layout. Narrower graphs are a follow-up, not a hidden assumption.

### 3.5 Reject the variants the reference cannot vouch for

**Context.** The fla-hub layout contains fields the reference does not use and variants the emitter does not implement.

**Decision.** The reader ignores HF's `num_heads` (as the reference does), ignores the `*.bias` norm tensors (as the reference does), rejects quantization, rejects a non-`sqrelu` activation, rejects a non-power-of-two chunk, and rejects zero dims, a `hidden_size` that is not a multiple of `head_dim`, and a non-positive `norm_eps`. The checkpoint validator then cross-checks every tensor it will read, including the layer-0-only `pre_norm` and the layer-0-absent `v_lora`.

**Trade-offs.** A checkpoint that would run under a future quantized or f16 path fails loudly today. That is the intended behavior: a silent wrong-FFN or wrong-decay failure is much more expensive to diagnose than a parse error.

### 3.6 Keep the weight list and the emitter list in lock-step by test

**Context.** The emitter declares weight arguments by position; the loader must push exactly the same tensors in the same order.

**Decision.** `push_rwkv7_layer_specs` and `rwkv7::take_layer_weights` are separate functions (so the loader stays testable without the IREE runtime), and a unit test asserts the full name sequence for the tiny checkpoint. The `x_*` shift vectors are squeezed from `[1,1,H]` to `[H]` in `iree.rs::whole_graph_shape`, because the graph declares a rank-1 argument while the fla-hub export stores a rank-3 tensor with identical contiguous bytes.

**Trade-offs.** The squeeze is name-pattern based, like the existing conv1d and SSM transposes. It is narrow (`model.layers.*.attn.x_*`) and covered by the checkpoint validator, but it is still a shape rule at the loader edge rather than a declared spec.

## 4. Verification

### 4.1 Unit, emit and golden tests

`emitter/rwkv7_tests.rs` adds 8 tests: the schedule and state ABI (three mixers, no KV cache, three state specs, the recurrent-graph rejections), the fla-hub spelling (12 heads from `hidden/head_dim`, HF's `num_heads: 32` ignored), the rejection cases, the full weight-order sequence, the three state tensors threaded through prefill / decode / ragged with no `scatter`, `stablehlo.while` or `custom_call`, the chunk-size effect on op count, the packed-spec refusal, and the gated golden re-freeze. `tests/xla_rwkv7.rs` adds two ignored end-to-end gates (synthetic parity, original-checkpoint oracle).

The PR body reports `cargo test -p mlxcel-xla --lib` at 602 passed, 0 failed, 23 ignored, with every pre-existing golden byte-identical; `cargo clippy -p mlxcel-xla --all-targets --features iree -- -D warnings` at exit 0; `cargo fmt --check` clean; and `make verify-env-var-docs` (15 unittest cases), `make verify-versions`, `make verify-kernel-dtype-keys` passing. The committed `hip-validate-arch.log` shows the structural gate itself: `10 passed; 0 failed; 0 ignored; 0 measured; 615 filtered out` and `[structural] PASS`. The 10 and the 615 sum to the same 625 tests as the full lib run.

The committed goldens are tiny-shape artifacts, not production graphs: the synthetic config has `hidden 8`, `inter 16`, 3 layers, `head_dim 4`, `vocab 40` and `xla_chunk_size 128`, emitted at context capacity 256, so two chunks. Counted from the files: `decode.mlir` 671 lines / 663 `stablehlo.*` ops / 47 `dot_general`; `prefill.mlir` 1326 lines / 1340 ops / 149 `dot_general`; `decode_ragged_logits_b4.mlir` 638 lines / 654 ops / 47 `dot_general`. They pin graph identity, not performance.

### 4.2 Repo-local float64 gate

```
python spike/openxla/rwkv7_oracle.py --out /tmp/rwkv7-synthetic-fixture
MLXCEL_RWKV7_FIXTURES=/tmp/rwkv7-synthetic-fixture \
MLXCEL_XLA_PRECISION=f32 \
cargo test --features xla-iree,test-utils --test xla_rwkv7 -- --ignored rwkv7_synthetic_parity
```

The committed log (`local-task-synthetic.log`) ends:

```
synthetic: tokens exact; worst ragged |logit delta| 1.192e-7
test rwkv7_synthetic_parity ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 0.04s
```

The test tolerates `3e-4` per logit (`TOL` in `tests/xla_rwkv7.rs`) and also asserts argmax equality on every step. The fixture covers prompt lengths 1, 2, 3, 4, 5, 2 and 7 with `chunk_size 4`, so one case crosses the chunk boundary, and runs both single-sequence and ragged-prefill-plus-decode paths, with a slot-recycling pass at the end. This gate needs neither a GPU nor a checkpoint.

### 4.3 Real-checkpoint gates on `hip`

`scripts/xla/validate_arch.sh --model models/hf/rwkv7-0.1b --device hip --oracle spike/openxla/rwkv7_reference/mlx-eager-oracle.json --batch 4 --requests 8 --maxcap 24` exited 0. Both binaries under test were rebuilt from the branch, and the later rebuild after the fixture re-freeze produced the same hashes:

```
aed05e626031c5a71cbd5b24c88b3fa7bd15572aa07ab93264dce54bf878af56  target/release/mlxcel
8ddc85656ad240c4da111a7a4914f5cc7bf8bab729ad086b981edea364b5e89f  target/release/mlxcel-server
```

Gate 1:

```
device = hip, prompt = 5 tokens, reference = 40 tokens
RESULT: TOKEN-EXACT PASS (OpenXLA greedy == HF oracle)
```

The oracle prompt is `The capital of France is`, ids `[510, 5347, 273, 6181, 310]`, and all 40 continuations match exactly:

```
[3600, 1704, 3600, 1704, 35985, 1704, 1704, 43241, 53792, 1704, 1704, 1704,
 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704,
 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704, 1704,
 1704, 1704, 1704, 1704]
```

Gate 2 (`xla_batch_bench`, slots `B_max = 4`, requests `N = 8`, full prompt 5, `eos = [0]`):

```
phase 2: 46 pump steps, 8 requests served, 170 tokens
throughput: 85.37 tok/s batched (vs 66.01 tok/s sequential baseline, 1.3x)
RESULT: REFERENCE-EXACT PASS (every request matches its single-seq reference)
BENCH	device=hip	B=4	N=8	tok_s=85.367	pass=true
```

The script closes with `structural (byte-exact) : PASS`, `token-exact single-seq : PASS`, `serve reference-exact : PASS`, `RESULT: PASS (both execution gates)`.

The symbols in gate 1's message say "HF oracle" because `xla_oracle_check` labels its reference argument that way; the file is the MLX eager oracle, which the issue's user decision requires. That label is cosmetic but worth knowing when reading the log.

### 4.4 CLI and concurrent server

The shared `spike/openxla/falcon_h1_cli_server_check.py` harness (also used for Falcon-H1 and Jamba) reported:

```
CLI/HF ORACLE: 40/40 TOKEN-EXACT PASS
...
SERVER/CLI: 8/8 EXACT-TEXT AND TOKEN-COUNT PASS (['nonstream', 'sse'])
```

Four non-streaming and four SSE completions were issued concurrently, and every one matched its separate CLI reference in displayed text and token count. `provenance.json` records `head 45ee31712`, `device hip`, `precision f32`, `server_ctx_size 2048`, `context_capacity_override 256`, `max_batch_size 4`, the checkpoint revision, and the two binary hashes above. The 39 files under `hip-cli-server/` keep the request and response bodies, the server log and the exit records.

### 4.5 Reproducibility inputs

| Item | Value |
|---|---|
| Checkpoint | `fla-hub/rwkv7-0.1B-g1`, revision `7450ee04eb9c66baa7161b7a5c0fe09e5b2817d8`, bf16, 399 tensors |
| Oracle recording model | `models/hf/rwkv7-0.1b-f32`, a byte-identical bf16-to-f32 widening |
| Tokenizer | `tokenizer.json` from `SmerkyG/RWKV7-Goose-0.1B-Pile-HF`, because the checkpoint ships none; used by both sides so the id sequences are comparable |
| Base commit | `45ee31712` (both binary provenance and the evidence directory) |
| Device | ROCm gfx1151 (Strix Halo), IREE `hip` |

## 5. Limits

- **No CUDA run.** `hip` is the required target for this issue and is the only device the real-checkpoint gates ran on. There is no CUDA, Metal or Apple-silicon result, and the `local-task` result covers only the tiny synthetic fixture.
- **The real-checkpoint gate never crosses a WKV7 chunk boundary.** The gate-1 prompt is 5 tokens and the default chunk is 32, so the real checkpoint exercises one partial chunk. Chunk-boundary composition is covered by the synthetic fixture (`chunk_size 4`, 5-row prompt), the slot-recycling pass and the emit test, not by the 0.1B checkpoint. The 40 generated tokens are 40 sequential decode steps, not a chunked prefill.
- **The ignored original-checkpoint test was not run separately.** `rwkv7_original_checkpoint_oracle_tokens` is ignored and needs `MLXCEL_RWKV7_MODEL` and `MLXCEL_RWKV7_ORACLE`. The 40-of-40 evidence comes from `validate_arch.sh` gate 1 (`xla_oracle_check`), a different harness that consumes the same oracle. No separate run of the ignored test on the ROCm host is recorded.
- **`cargo test -p mlxcel-xla --lib --features iree` cannot link in this environment.** That is a pre-existing condition of the local toolchain, not a failure of this PR. The tests that were run are the default-feature lib tests and the feature-gated `xla_rwkv7` integration test.
- **The goldens were re-frozen once.** They were regenerated after IREE verifier shape fixes, so the committed bytes are the post-fix graphs. A later rebuild produced the same binary hashes, so the recorded runs pin the code that produced them; but the freeze history means the goldens are evidence for the final graph form only.
- **The tokenizer is third-party.** The checkpoint ships no `tokenizer.json`; the RWKV world tokenizer from `SmerkyG/RWKV7-Goose-0.1B-Pile-HF` was added. The gates compare token id sequences, so a tokenizer mismatch would have failed them, but the tokenizer is not part of the checkpoint's own provenance.
- **The whole-model oracle is the MLX eager model.** HF's Triton path cannot run on CPU. A shared semantic error between the MLX reference and the XLA emitter would pass gate 1, gate 2 and the CLI/server comparison. The float64 operator oracle is independent code but was written from the same reference.
- **The production geometry is not gated numerically.** The float64 fixture is `hidden 8`, `head_dim 4`; the goldens are the same tiny shapes. The 0.1B checkpoint (`hidden 768`, `head_dim 64`, 12 heads, 12 layers) is gated on tokens only, with no logit-delta measurement.
- **One-shot measurements.** The `85.367 tok/s` figure is a single `xla_batch_bench` run at `B=4`, `N=8`, and the `1.3x` is against that run's own sequential baseline. No repeats, warmups or variance are reported, so no regression or scaling claim should be read into it.
- **No narrow or quantized path.** f32 is the only supported precision, and quantization is rejected at parse time. An f16 or packed-weight path would need its own numeric gate.
- **Chunk size is artifact identity.** Changing `xla_chunk_size` changes the emitted bytes and the cache key. The 32 default was not tuned against the 0.1B checkpoint; the only chunk-size variation measured is the synthetic fixture's 4.

## 6. Learning Points

- **An affine recurrence composes, so a prefix scan replaces a sequential loop.** `S -> S M + B` is closed under composition: `(A1, B1)` then `(A2, B2)` is `(A1 A2, B1 A2 + B2)`. That turns a per-token loop into `log2(chunk)` doubling steps of batched `[rows, heads, hd, hd]` products. The prerequisite is that the state update is affine, which holds here because `(S a) b^T = S (a b^T)`.
- **The identity element is what makes padding free.** A padded row contributes `(I, 0)`, so it is a no-op in the scan, and a `select` on `iota < real_len` is enough. No separate masked state update is needed.
- **Token shifts are state, and a decode step cannot reconstruct them.** The previous token's normalized activation is not a function of the current token. Once a block keeps it, prefill and decode share one definition, and slot recycling becomes a state reset rather than a special case.
- **A per-token value residual is not state.** `v_first` is threaded within one graph build from layer 0 to the last layer and reset every call. Modeling it as state would leak values across requests; the implementation keeps it in `Rwkv7State.v_first` as a build-time value.
- **When the HF path cannot run, layer the oracle.** One oracle for tokens (MLX eager, consumed by the existing harness) and one for logits (independent float64, consumed by a repo-local test) separates "the model produces the right tokens" from "the operator is arithmetically right", and the second one runs without a GPU.
- **Compare like with like across dtypes.** The XLA loader widens bf16 to f32 exactly, so the oracle was recorded on an f32 widening of the same checkpoint. Recording the oracle on bf16 would have compared two different roundings and made a token-exact gate meaningless.
- **Two hand-written weight lists need a test, not discipline.** The emitter's argument order and the loader's tensor order are separate code paths with no type-level link; a single ordered-name assertion catches a reorder that would otherwise surface as a model that loads and generates nonsense.

## 7. Related Work

- #3352 / PR #3607 and `TECHNICAL_REPORTS/0.9/3607-gated-delta-rule-xla-20261201.en.md`: the chunked gated delta-rule primitive. RWKV7's recurrence is also a matrix-valued delta rule, but its update is already affine, so this PR uses an affine scan rather than a triangular solve.
- #3340: the per-slot recurrent state carry and the `[B, ...]` ragged state ABI this PR reuses.
- #3338 / #3339: the Mamba2 mixer and the chunked SSD scan, the closest existing precedent for a static-chunk recurrence and the probe/oracle pattern.
- #3355: the issue. Every acceptance criterion is checked off there with the numbers quoted above.
- #3357, #3358: the issues this one blocks.
- `spike/openxla/SSM_HYBRID_DESIGN.md`: the epic-level design record.
- `src/models/rwkv7.rs`: the MLX eager reference the emitter follows op for op.

## 8. Follow-up

- Run `rwkv7_original_checkpoint_oracle_tokens` on the ROCm host as its own recorded run, so the ignored gate has evidence separate from `validate_arch.sh`.
- Add a long-prompt real-checkpoint gate (more than 32 tokens, ideally more than 64) so the production geometry crosses at least one chunk boundary and the inter-chunk carry is exercised on the real weights.
- Record a logit-delta gate on the real checkpoint, not only token equality, so a near-miss recurrence cannot hide behind greedy argmax.
- Add a CUDA run when a CUDA target is available; today `hip` is the only validated device.
- Decide whether RWKV7 needs an f16 or packed-weight path, and give it its own numeric gate if it does.
- Measure `xla_chunk_size` on the 0.1B checkpoint (16, 32, 64) before treating 32 as more than a safe default.
- Keep the prompt-cache guard from #3341 attached: no recurrent model may use the prompt cache or APC on the XLA path, and RWKV7 is no exception.
