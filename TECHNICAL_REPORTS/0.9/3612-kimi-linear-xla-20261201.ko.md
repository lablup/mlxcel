# PR #3612: OpenXLA용 Kimi-Linear: KDA delta mixer, MLA, sigmoid MoE

**작성일**: 2026-12-01
**리뷰어**: -
**상태**: PR open (closes #3354, epic #564). `.keep-reports`에 따라 커밋되는 pre-merge 리포트. 커밋된 합성 체크포인트로 IREE `local-task`와 `hip`에서 검증했다. 실제 체크포인트 게이트는 없다. 48B-A3B 체크포인트만 존재하고 31 GiB 호스트에 들어가지 않기 때문이다. production 폭의 prefill도 현재로는 들어가지 않는다(5절).
**언어**: Rust, StableHLO, Python
**위험도**: Medium

## 요약

이 PR은 `model_type = "kimi_linear"`를 OpenXLA/IREE 백엔드에서 로드, emit, batching 가능하게 만든다. Kimi-Linear block은 두 token mixer 중 하나와 dense 또는 sigmoid-routed MoE FFN으로 구성된다. KDA(Kimi Delta Attention, per-channel gated delta rule)는 `linear_attn_config.kda_layers`에 1-based로 나열된 layer에, MLA는 나머지 layer에 붙는다. KDA mixer는 세 개의 short causal conv, `A_log`와 `dt_bias`로 만드는 per-channel log decay, `beta = sigmoid(b_proj(x))`, #3352에서 landed된 gated delta-rule primitive의 `PerChannel` 모드, gated RMSNorm 출력 투영을 실행한다. MLA layer는 기존 DeepSeek-V3 attention 경로를 direct query projection과 split per-head `embed_q` / `unembed_out` 확장으로 재사용하며, layer의 compact KV cache row에 놓인다. FFN은 #3345의 sigmoid grouped router다.

KDA layer는 Mamba와 RWKV7 state를 이미 나르는 recurrent ABI에 f32 state tensor 두 개를 추가로 흘려보낸다. `delta_s [L_delta, Hv, Dk, Dv]`와 `delta_conv [L_delta, K-1, 3*Hv*Dk]`다. 세 q/k/v short conv는 carried tail에서 하나의 concatenated channel axis를 공유하므로 그래프에서는 하나의 grouped depthwise conv가 된다. prefill, single-token decode, ragged continuous-batching decode가 모두 두 tensor를 나르고, ragged 경로는 slot별로 나른다.

증거는 seeded 합성 체크포인트(4 layer, 3 KDA + 1 MLA, 8 expert top-2, `hidden 32`)와 mlxcel 자체 MLX eager 모델에서 기록한 greedy continuation이며 `spike/openxla/kimi_linear_reference/`에 커밋되어 있다. `hip`에서 40-token oracle 게이트는 `TOKEN-EXACT PASS`를, `B=4, N=8` 배치 게이트는 2115.331 tok/s로 `REFERENCE-EXACT PASS`를 출력한다. `local-task`에서도 같은 두 게이트가 2812.906 tok/s로 통과한다. per-channel KDA probe는 합성 geometry에서 fp32 reference 대비 3.87e-7 이내, 48B geometry에서 2.68e-7 이내이며 허용 기준은 5e-5다. 새 golden 네 개가 등록되었고 기존 golden은 모두 byte-identical로 다시 emit된다.

두 가지 한계는 완곡하게 쓰지 않고 그대로 적는다. 첫째, 이 family의 증거 전체가 합성 체크포인트다. 실제 체크포인트 게이트가 없고 oracle은 독립 HF 구현이 아니라 mlxcel 자체 MLX 구현이다. 둘째, 48B KDA geometry에서 per-channel prefill 하나가 capacity 256에서 798.1 MiB, capacity 4096에서 12,739.5 MiB(12.4 GiB)의 transient를 계획하므로 31 GiB에서 48B weight와 함께 존재할 수 없다. 배선은 MLX의 chunk 64를 유지하고 chunk 축소 또는 `Dk` blocking을 후속으로 기록한다.

## 1. 문제 정의

### 1.1 배경

epic #564는 SSM, hybrid, recurrent family를 OpenXLA/IREE 백엔드로 가져온다. Kimi-Linear는 delta-rule recurrence와 MLA attention, routed MoE를 한 stack에 결합한 첫 family다. KDA layer는 gated delta rule의 Kimi 변형이다. state는 per-head 행렬 `S [Hv, Dk, Dv]`이고, head당 scalar 하나가 아니라 key channel별 log gate로 감쇠하며, rank-one key/value delta로 보정되고, per-head L2 정규화된 query로 읽힌다. chunked prefill과 one-step decode를 포함한 delta primitive 자체는 #3352에서 이미 존재했지만, 어떤 model layer도 그 `PerChannel` 모드를 쓰지 않았고 Kimi block 주변을 배선하는 코드도 없었다.

attention layer는 DeepSeek-V3 형태의 MLA인데 기존 Youtu-VL 경로와 layout이 두 가지 다르다. query는 `q_lora_rank = 0`인 direct `[n_q * q_head_dim, hidden]` 투영이고, latent-to-key/value 확장은 fused `kv_b_proj` 대신 per-head `embed_q` / `unembed_out` 쌍으로 온다. FFN은 per-expert correction bias와 stacked `switch_mlp` expert를 가진 sigmoid grouped router이며, 이는 #3345가 다른 family에 도입한 것이다.

### 1.2 기존 문제점

- **config reader 부재.** `Config::from_json_str`에 `kimi_linear` 분기가 없어 체크포인트를 아예 파싱할 수 없었고, `linear_attn_config` block(1-based KDA layer, 별도 KDA head geometry, short-conv 폭)을 `Config`에 표현할 자리도 없었다.
- **KDA model layer 부재.** `emitter/delta.rs`의 delta primitive는 recurrence를 표현할 수 있었지만 세 q/k/v short conv, `A_log` / `dt_bias` log decay, sigmoid beta, per-head L2 정규화, gated RMSNorm 출력, block residual과 FFN을 만드는 코드가 없었다.
- **MLA 경로가 한 layout을 가정했다.** `MlaLayerW`가 q-LoRA 쌍(`q_a`, `q_a_norm`, `q_b`)과 fused `kv_b`를 요구했으므로 direct query projection도 split per-head 확장도 두 번째 attention 경로 없이는 표현할 수 없었다.
- **recurrent ABI에 delta state 부재.** `RecurrentLayers`는 Mamba, RG-LRU, RWKV7 state만 알았다. Kimi-Linear는 delta-rule 행렬 하나와, Mamba conv 폭이 아니라 concatenated `[q|k|v]` 폭인 conv tail이 필요하다.
- **체크포인트 계약 부재.** MLX-converted layout은 `A_log`와 `dt_bias`를 flatten하고 세 conv를 따로 이름 붙이며 expert를 stack한다. 그 shape을 검사하는 코드가 없어서 잘못된 layout은 loader 깊은 곳에서 실패하거나 조용히 틀린 모델이 될 수 있었다.
- **golden과 수치 게이트 부재.** 구조 registry에 Kimi-Linear fixture가 없어 그래프 변경을 byte-exact로 잡을 수 없었고, production head geometry의 `PerChannel`을 덮는 probe도 없었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| Kimi-Linear가 OpenXLA 백엔드에서 계속 실행 불가 | High | Certain |
| 직접 작성한 KDA block이 log gate, beta, output gate에서 MLX reference와 어긋나 유창하지만 틀린 텍스트를 생성 | High | 게이트 없으면 High |
| MLA layout이 q-LoRA / fused-`kv_b` 형태로 강제되어 체크포인트를 조용히 잘못 로드하거나 RoPE slice를 누락 | High | Medium |
| conv tail이 prefill과 decode 사이에서 유실되거나 잘못 공유되어 batched request가 첫 decode step 이후 발산 | High | Medium |
| raw HF layout 체크포인트가 shape 검사 시점에 실패하지 않고 로드되어 nonsense를 생성 | High | Medium |
| 합성 전용 증거가 production 검증으로 읽힘 | High | 한계를 명시하지 않으면 Medium |

## 2. 변경 요약

| 영역 | 파일 | 변경 |
|---|---|---|
| Config reader와 체크포인트 검사 | `src/lib/mlxcel-xla/src/emitter/kimi_linear_config.rs` (신규, 376줄) | `from_json`, KDA / MLA / MoE schedule, 모든 KDA, MLA, MoE tensor용 `validate_checkpoint` |
| KDA mixer와 weight 순서 | `src/lib/mlxcel-xla/src/emitter/kimi_linear_emit.rs` (신규, 413줄) | `KdaMixerW`, `take_layer_weights`, `emit_kda_prefill`, `emit_kda_step`, `emit_kda_mixer`, concatenated conv, per-channel log gate, gated RMSNorm 출력 |
| 모델 배선 | `emitter/model.rs`, `emitter/model_recurrent.rs`, `emitter/model_rwkv7.rs` | `MixerKind::Kda` dispatch, `RecurrentLayers`의 `DeltaLayerState`와 split / split_rows / join / join_rows, optional MLA weight field, compact KV row 조회 |
| emitter seam | `emitter/config.rs`, `emitter/mod.rs`, `emitter/recurrent_config.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/delta.rs` | `WeightScheme::KimiLinear`, `Config::delta`, `state_tensors`, 체크포인트 dispatch, `projection_dim` / `conv_dim` |
| 가중치 | `src/weights.rs`, `src/weight_names.rs` | `push_kimi_layer_specs_for`, `KimiLinear` scheme 이름, packed / shared expert 분기 |
| Golden | `src/lib/mlxcel-xla/assets/kimi_linear/` | `config.json`과 `decode`, `prefill`, `prefill_logits`, `decode_ragged_logits_b4` MLIR, `validation.rs`에 등록 |
| 테스트 | `emitter/kimi_linear_tests.rs` (신규, 275줄) | schedule과 state ABI, weight 순서, 체크포인트 shape, graph 구조, 거부되는 변형, opt-in golden freeze |
| Reference와 증거 | `examples/xla_kimi_linear_oracle.rs` (신규), `spike/openxla/kimi_linear_reference/` | seeded 합성 체크포인트 generator, MLX eager greedy oracle, gate log, probe JSON, provenance |
| 문서와 도구 | `src/lib/mlxcel-xla/README.md`, `spike/openxla/FINDINGS_ssm.md`, `spike/openxla/delta_oracle.py`, `scripts/ci/check_env_var_docs.py` | family 절, production geometry 측정, `kimi_prod` probe dims, `MLXCEL_FREEZE_KIMI_LINEAR` allowlist |

40개 파일, +9596 / -18. 줄 수의 대부분은 커밋된 golden 네 개(963 + 2723 + 2707 + 978줄)와 oracle generator다.

### 2.1 KDA mixer

`emit_kda_prefill`과 `emit_kda_step`은 같은 pipeline을 서로 다른 rank에서 실행한다. 정규화된 block 입력 `hn`이 주어지면 다음과 같다.

1. q, k, v를 각각 `[Hv*Dk, hidden]` weight로 투영하고 channel axis에서 `[rows, 3*proj]`로 concatenate한 뒤, carried conv tail `[K-1, 3*proj]`을 앞에 붙이고, 세 체크포인트 conv를 `[3*proj, 1, K]`로 concatenate한 weight로 depthwise causal conv를 한 번 실행한다. 이어서 SiLU를 적용한다. prefill은 `tail_of_left_context`로 마지막 live row에서 새 tail을 얻으므로 padding row가 tail을 오염시키지 않는다.
2. conv 출력을 다시 q, k, v `[rows, Hv, Dk]`로 나눈다. primitive가 q와 k에 per-head L2 정규화를 적용하고(`use_qk_l2norm: true`), q를 `1/sqrt(Dk)`로 scaling한다.
3. per-channel forget gate를 만든다. `f = f_b(f_a(hn))`을 `[rows, Hv, Dk]`로 reshape한 뒤 `g = -exp(A_log) * softplus(f + dt_bias)`를 계산한다. `A_log`는 flatten된 `[Hv]`, `dt_bias`는 flatten된 `[Hv*Dk]`이며 둘 다 그래프에서 reshape한다. primitive가 `g`를 지수화하므로 이것은 log-decay 형태이고, 모델이 log gate를 반환하고 recurrence가 바깥 `exp`를 적용하는 MLX `compute_g` 분할과 일치한다.
4. `beta = sigmoid(b_proj(hn))`을 `[rows, Hv]`로 만든다.
5. `delta_prefill`(chunked, intra-chunk triangular system을 forward substitution으로 해결) 또는 `delta_step`을 실행하고 갱신된 `s`를 받는다.
6. 출력을 gate한다. `y = o_proj(reshape(rms_norm(o, o_norm) * sigmoid(g_b(g_a(hn))), [rows, proj]))`이다. RMSNorm은 마지막 axis에 `[Dk]` weight로 적용하고, flatten 전에 per-head로 수행한다.

세 conv weight는 절대 세 개의 별도 convolution으로 적용되지 않는다. channel axis에서 concatenate하고 concatenated q/k/v stream에 depthwise conv 하나를 실행하는 것은 정확히 grouped depthwise conv이며, state가 세 개 대신 tail 하나를 유지하게 한다.

### 2.2 MLA layer

attention layer는 같은 emitter 경로에서 새 weight 형태를 받는다. `MlaLayerW`에 optional field가 추가된다. direct query projection용 `q`, split expansion용 `embed_q` / `unembed_out`이다. `emit_mla_attention`은 compact KV row를 block index 대신 `Config::attn_layer_index(li)`에서 가져온다. hybrid 모델에 필요한 동작이다. 작은 fixture의 단일 MLA block은 block 3이지만 KV row 0이므로 cache는 네 개의 빈 row가 아니라 `[1, capacity, 1, 20]`이 된다.

`mla_split_expand_latent`는 cached latent `[S, R]`(또는 `[B, S, R]`)을 rank axis에서 `embed_q [n_q, R, qk_nope]`와 contraction해 key `[..., n_q, qk_nope]`를, `unembed_out [n_q, v_head, R]`와 contraction해 value `[..., n_q, v_head]`를 만든다. RoPE table은 full query head 폭이 아니라 `qk_rope_head_dim`에서 만든다. Kimi는 decoupled slice만 회전시키기 때문이다. `Config.head_dim`은 `qk_nope + qk_rope`로 설정되므로 attention scale은 `q_head_dim^-0.5`다.

### 2.3 MoE FFN

router는 `MoeScoring::Sigmoid`이고 `correction_bias: true`, `n_group` / `topk_group`, `moe_renormalize`, `routed_scaling_factor`를 가지며 `ExpertAct::SwiGlu` expert를 `[E, mi, h]` / `[E, h, mi]`로 stack해 사용한다. `first_k_dense_replace`와 `moe_layer_freq`가 layer mask를 만든다. 체크포인트 이름은 MLX-converted 형태다. `mlp.gate.weight`, `mlp.e_score_correction_bias`, `mlp.switch_mlp.{gate,up,down}_proj.weight`다. sigmoid가 아닌 router activation은 parse 시점에 거부되고, 범위를 벗어난 `top_k`나 expert 수를 나누지 못하는 group 수도 거부된다.

### 2.4 config, weight, 체크포인트 계약

`kimi_linear_config::from_json`은 `linear_attn_config.kda_layers`를 1-based layer 번호로 읽고 중복과 범위 밖 항목을 거부한다. 나머지 layer는 `MixerKind::Attention`이 된다. `DeltaConfig`는 `n_k_heads = n_v_heads = linear_attn_config.num_heads`, `head_k_dim = head_v_dim = linear_attn_config.head_dim`, `DeltaGate::PerChannel`, MLX chunk 64, 설정된 short-conv kernel(기본 4), q/k L2 norm on으로 만든다. `mla_use_nope`, 홀수 `qk_rope_head_dim`, 0인 MLA dim, sigmoid가 아닌 router는 거부한다.

`validate_recurrent_checkpoint`는 `WeightScheme::KimiLinear`를 `kimi_linear_config::validate_checkpoint`로 dispatch하고, 이 함수는 모든 safetensors header를 읽어 각 tensor를 config가 함의하는 shape과 비교한다. block norm, 모든 KDA projection과 conv, `A_log`, `dt_bias`, `o_norm`, per-head 쌍을 포함한 모든 MLA tensor, stacked expert bank가 포함된다. tensor가 없거나 shape이 틀리면 load가 실패한다. reader는 MLX-converted layout만 받는다. raw per-expert HF 체크포인트는 `switch_mlp` tensor 누락으로 실패한다.

emitter 쪽에서 `weights::push_kimi_layer_specs_for`와 `kimi_linear_emit::take_layer_weights`는 같은 순서의 손으로 쓴 두 목록이고, `kimi_linear_weight_order_matches_the_checkpoint`가 네 layer 전체의 정확한 순서를 단언한다(KDA layer당 20개, MoE bank를 포함한 MLA layer 13개). `weight_names::scheme_names`는 공유 block norm과 `mlp.*` dense 이름을 정하고, KDA와 MLA mixer 이름은 위 두 목록에서 온다.

### 2.5 State ABI

`Config::state_tensors()`는 Kimi-Linear config에 대해 graph 인자 순서로 정확히 두 spec을 반환한다.

| Index | 이름 | Dims (작은 fixture) | Element |
|---|---|---|---|
| 0 | `delta_s` | `[3, 4, 16, 16]` | F32 |
| 1 | `delta_conv` | `[3, 3, 192]` | F32 |

`RecurrentLayers::split`과 `split_rows`는 KDA layer마다 row 하나를 slice해 unbatched `[Hv, Dk, Dv]` / `[K-1, conv_dim]`(prefill) 또는 batched `[B, Hv, Dk, Dv]` / `[B, K-1, conv_dim]`(decode)로 reshape한다. `join`과 `join_rows`는 갱신된 각 row를 `dynamic_update_slice`로 되쓴다. single-sequence decode는 Mamba 경로와 마찬가지로 두 tensor를 `@state_import`가 seed하는 `util.global`에 유지한다. `has_kv_cache()`와 `has_recurrent_state()`가 모두 true이므로 이 config는 모든 device에서 f32 precision을 고정한다.

### 2.6 게이트가 잡은 버그

첫 prefill 그래프는 `iree-compile`이 거부했다. `per_channel_log_gate`가 `A_log` 항을 `[rows, Hv, 1]`로, softplus 항을 `[rows, Hv, Dk]`로 곱하면서 암묵적 broadcast에 의존했기 때문이다. StableHLO elementwise multiply는 shape이 같아야 하고 importer가 그래프를 거부했다. 수정은 곱하기 전에 emitter에서 명시적으로 broadcast하는 것이다.

```rust
let a_log = b.reshape(&w.a_log, vec![hv, 1]);
let a_log = b.exponential(&a_log);
let a_log = b.negate(&a_log);
// The primitive wants one log-decay per key channel [rows, Hv, Dk], so
// expand the size-1 key axis here instead of emitting an elementwise
// multiply that mixes [rows, Hv, 1] with [rows, Hv, Dk].
let a_log = b.broadcast(&a_log, &[a_shape.len() - 2, a_shape.len() - 1], a_shape);
```

이 변경 뒤 golden을 다시 freeze했으므로 커밋된 byte는 수정 후 그래프다. 이 PR에서 구조 게이트와 런타임 게이트가 존재 이유대로 동작한 유일한 사례다. shape 오류는 Rust에서는 보이지 않고 load 시점의 compile 실패로만 드러난다.

## 3. 기술적 선택과 그 이유

### 3.1 KDA kernel을 새로 쓰지 않고 gated delta-rule primitive를 재사용

**컨텍스트.** #3352가 두 gate 모드를 가진 chunked gated delta rule을 landed했다. KDA는 그 recurrence의 per-channel 모드에 model-level projection을 더한 것이다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| KDA 전용 kernel 신규 작성 | conv와 gate fusion을 특화할 수 있음 | #3607이 이미 게이트한 triangular solve, padding mask, chunk scan을 복제 |
| **선택: 기존 primitive의 `DeltaGate::PerChannel`** | recurrence, padding, state shape이 이미 `local-task`와 `hip`에서 probe 게이트됨 | primitive에 chunk knob이 없고 shape에서 오는 transient가 아래에 기록한 production 한계 |
| KDA를 scalar gate의 연속으로 lower | scalar 경로만 재사용 | 수학이 바뀐다. KDA의 decay는 key channel별이다 |

**선택 이유.** recurrence는 동일하고 model-level projection과 gate shape만 다르다. primitive를 재사용하면 delta rule 구현이 하나, Qwen3-Next / Qwen3.5와 Kimi-Linear에 공통인 probe 게이트가 하나로 유지된다. Kimi layer는 다른 family에 없는 코드만 추가한다. 세 short conv, `A_log` / `dt_bias` log decay, beta, gated RMSNorm 출력이다.

**트레이드오프.** primitive의 prefill 형태는 `[chunks, Hv, chunk, chunk, Dk]` decay-ratio tensor를 쓰는 chunk-64 substitution이다. 바로 그 tensor가 `Dk = 128`에서 production 폭을 감당할 수 없게 만든다(4.4절). KDA 전용 kernel이라면 다른 blocking을 택할 수 있었지만, primitive가 chunk 제어를 노출하지 않으므로 이 PR은 의도적으로 새 kernel을 추가하지 않는다.

### 3.2 세 short conv를 하나의 grouped depthwise conv와 tail 하나로

**컨텍스트.** reference는 q, k, v 각각에 `[proj, K, 1]` weight로 별도 causal depthwise conv를 적용한다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| tail 세 개를 가진 conv 세 번 | reference를 그대로 반영 | carried state slice 세 개, graph node 세 개, state row 증가 |
| **선택: weight와 stream을 concatenate하고 depthwise conv 한 번, `[K-1, 3*proj]` tail 하나** | tail 하나, conv 하나, 수학적으로 동일 | tail이 concatenated tensor 하나라 stream별 debug에는 slicing 필요 |
| conv를 projection에 fold | node 감소 | 산술이 바뀐다. conv는 입력이 아니라 투영된 stream에 causal이다 |

**선택 이유.** concatenated channel axis와 concatenated weight에 대한 depthwise conv는 grouped depthwise conv이고 산술이 동일하다. concatenated tail은 `3*Hv*Dk` 폭이며 state spec이 선언하는 값이기도 하다. `conv1d_over_left_context`와 `conv1d_causal_step`이 left context와 tail을 이미 처리하므로 mixer가 새 conv 구현을 추가하지 않는다.

**트레이드오프.** state tensor가 layer당 row 하나라 ABI가 단순해지지만 세 stream을 독립적으로 reset할 수 없다. 이 family에서 필요한 동작은 아니다.

### 3.3 per-channel broadcast를 명시적으로

**컨텍스트.** log gate에는 `[Hv, 1]` factor와 `[Hv, Dk]` factor가 있다. Rust 타입은 shape을 나르지만 StableHLO elementwise op은 같은 shape을 요구한다.

**선택.** `A_log`를 `[Hv, 1]`로 reshape한 뒤 곱하기 전에 full `[rows, Hv, Dk]` shape으로 broadcast한다. `dt_bias`도 같은 trailing shape으로 broadcast한다. 첫 버전이 `iree-compile`에서 실패했으므로 commit message에도 이 내용을 기록했다.

**트레이드오프.** 그래프의 KDA layer마다 broadcast op 하나가 늘어난다. delta-rule chunk 작업에 비하면 무시할 수 있고, compiler가 source location 없이 보고하는 부류의 shape 오류를 제거한다.

### 3.4 두 번째 MLA 경로 대신 `MlaLayerW`에 optional field 추가

**컨텍스트.** 기존 MLA 경로는 Youtu-VL의 DeepSeek-V3 체크포인트를 지원한다. norm이 붙은 q-LoRA down/up 쌍과 fused `kv_b_proj`다. Kimi는 direct q projection과 per-head 확장을 제공한다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| 별도 `emit_kimi_mla` 함수 | 각 경로가 단순 | masking, RoPE splicing, cache read/write, output projection을 복제 |
| **선택: `MlaLayerW`의 optional field와 각 지점의 분기 하나** | attention 경로 하나, cache와 mask 테스트 한 벌 | `q_a` / `kv_b` 접근이 모두 `expect`가 되고 잘못된 config는 emit 시점에만 실패 |
| load 시 `embed_q` / `unembed_out`을 fused `kv_b`로 변환 | emitter 무변경 | load에서 tensor layout을 바꾸고, `decompose_kv_b_proj`는 이 쌍에 손실 방향 |

**선택 이유.** 공유 부분(RoPE, causal mask, cache layout, output projection)이 함수의 대부분이고 다른 family가 이미 게이트한다. 분기 두 개가 병렬 함수보다 코드와 테스트 면이 작다. field가 `Option`이므로 Youtu-VL 경로는 그대로다.

**트레이드오프.** 어느 쌍도 설정하지 않은 config와 그중 하나가 필요한 모델의 불일치는 parse가 아니라 emit 시점 `expect`로 잡힌다. `validate_checkpoint`가 tensor 누락을 더 일찍 잡으므로 이는 주 검사가 아니라 defense-in-depth의 빈틈이다.

### 3.5 MLX-converted layout만 받고 모든 shape을 검사

**컨텍스트.** upstream HF 체크포인트는 per-expert tensor와 다른 KDA tensor 표기를 쓴다. MLX 구현은 이미 flatten되고 stack된 layout으로 sanitize한다.

**선택.** reader와 spec 목록은 MLX-converted layout만 이름 붙인다. `validate_checkpoint`는 선언된 모든 tensor를 safetensors header와 비교하므로 raw HF 체크포인트는 `switch_mlp.*` 이름 누락으로, 일부만 변환된 체크포인트는 첫 shape 불일치로 실패한다. `kimi_linear_checkpoint_check_accepts_exact_shapes` 테스트는 잘못된 shape과 `dt_bias` 누락이 모두 실패함을 단언한다.

**트레이드오프.** raw HF 체크포인트 사용자는 먼저 변환해야 한다. MLX 백엔드와 같은 계약이고, tensor 이름 mapping 두 벌과 load 시 변환을 유지하지 않아도 된다.

### 3.6 합성 체크포인트와 MLX eager 모델을 증거 전체로

**컨텍스트.** 공개된 체크포인트는 48B-A3B 하나뿐이고 31 GiB 호스트에 들어가지 않는다. HF `modeling_kimi_linear.py`는 chunked KDA 경로를 CPU에서 실행할 수 없으므로 여기서 HF oracle도 쓸 수 없다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| 더 작은 실제 체크포인트를 기다림 | 가장 강한 증거 | family를 무기한 막음 |
| HF Triton KDA를 CPU로 port해 oracle로 사용 | 독립 구현 | 검증 대상 수학을 다시 구현, 크고 오류 가능성 큼 |
| **선택: seeded 합성 체크포인트와 mlxcel MLX eager 모델** | repo만으로 재현 가능, 두 mixer와 MoE, 세 layout을 모두 실행 | port와 reference 구현을 공유, production geometry를 증명하지 않음 |
| 합성 체크포인트와 독립 float64 oracle | 독립 연산자 검사 | 이 PR에서 작성되지 않음, 후속 참조 |

**선택 이유.** `examples/xla_kimi_linear_oracle.rs`가 두 절반을 모두 소유한다. LCG seed `0x5eed3354`로 체크포인트를 쓰고, 쓴 safetensors를 다시 읽고, `KimiLinearModel::from_weights`로 EOS stop 없이 40 token을 greedy 생성하고, `xla_oracle_check`와 `xla_batch_bench`가 그대로 소비하는 `oracle_continuation.py` JSON을 쓴다. fixture는 4 layer(3 KDA + 1 MLA), 폭 16의 KDA head 4개, MLA `kv_lora_rank 16`, `qk_nope 8`, `qk_rope 4`, `v_head 8`, 8 expert top-2, tied embedding이다. prompt는 id 1부터 8이다. 기록된 continuation은 `[53,49,1,107,26,26,61,49,49,101,98,90,81,72,57,92,21,21,82,86,61,61,61,61,33,32,32,32,3,3,106,71,24,43,111,54,62,64,64,97]`다.

**트레이드오프.** 이것이 세부 사항이 아니라 핵심 한계다. `src/models/kimi_linear.rs`와 emitter가 같은 의미 오류를 공유하면 두 게이트를 모두 통과한다. fixture는 KDA layer 3개를 가진 `hidden 32`이므로 production `Hv = 32`, `Dk = 128` geometry를 whole-model로 실행하지 않고, 실제 tokenizer, 실제 weight, 긴 prompt도 다루지 않는다. 별도 per-channel probe가 48B dims에서 primitive를 덮지만 operator 수준에 그친다.

## 4. 검증

### 4.1 단위, emit, golden 테스트

`kimi_linear_tests.rs`는 테스트 함수 여섯 개를 추가한다. schedule과 state ABI(KDA layer 3개 뒤 attention layer 1개, KV row 하나, state spec 두 개, f32 pinning, correction bias를 가진 sigmoid router), 4-layer 체크포인트에 대한 정확한 weight 순서, 잘못된 shape과 누락 tensor를 포함한 체크포인트 shape 검사, decode / prefill / ragged의 graph 구조(linear layer의 KDA weight, attention layer의 MLA weight, 두 state tensor threading, `ssm_h` / `ssm_conv` 부재, compact KV row `1x32x1x20` 하나, router bias와 stacked expert), 거부되는 변형(`mla_use_nope`, softmax router, 범위 밖 또는 중복 `kda_layers`, expert 수를 넘는 `top_k`), `MLXCEL_FREEZE_KIMI_LINEAR` 아래의 opt-in golden freeze다.

PR 본문은 `cargo test -p mlxcel-xla --lib`가 608 passed이고 기존 golden이 모두 byte-identical라고 보고한다. clippy `-D warnings` clean, `cargo fmt --check` clean, `make verify-env-var-docs`, `make verify-versions`, `make verify-kernel-dtype-keys`, `make verify-used-by` 통과도 함께 보고한다. 커밋된 테스트 log는 없으므로 이 수치는 tree 안의 artifact가 아니라 PR 본문의 보고다.

새 golden 네 개는 `validation::REGISTERED`에 `KIMI_LINEAR`로 등록되고 기본 context capacity 256에서 emit된다.

| Golden | 줄 | `stablehlo.*` op | `dot_general` |
|---|---|---|---|
| `decode.mlir` | 963 | 928 | 62 |
| `prefill.mlir` | 2723 | 2716 | 104 |
| `prefill_logits.mlir` | 2707 | 2702 | 104 |
| `decode_ragged_logits_b4.mlir` | 978 | 973 | 62 |

작은 shape에서 graph identity를 고정할 뿐 성능을 고정하지 않는다. sample / non-sample 구분은 다른 family와 같다. `decode`와 `prefill`은 sampled id를, `prefill_logits`와 `decode_ragged_logits_b4`는 logits를 반환한다.

### 4.2 per-channel KDA probe

`delta_lowering_measure.py`와 probe JSON은 두 geometry를 덮는다. 합성 KDA dims(`Hk = Hv = 4`, `Dk = Dv = 16`, conv 4)와 48B geometry(`Hk = Hv = 32`, `Dk = Dv = 128`, conv 4)다. reference는 `delta_oracle.py`의 naive fp32 recurrence다. 허용 기준은 5e-5다.

| Device | Probe | 입력 | o max-abs | s max-abs | Worst |
|---|---|---|---|---|---|
| local-task | prefill | rows 256, real_len 200 | 2.68e-7 | 3.87e-7 | 3.87e-7 |
| local-task | decode | rows 3, real_len 1 | 4.47e-8 | 1.79e-7 | 1.79e-7 |
| hip | prefill | rows 256, real_len 200 | 1.64e-7 | 3.58e-7 | 3.58e-7 |
| hip | decode | rows 3, real_len 1 | 4.47e-8 | 1.19e-7 | 1.19e-7 |
| hip, 48B geometry | prefill | rows 256, real_len 200 | 3.73e-8 | 2.68e-7 | 2.68e-7 |
| hip, 48B geometry | decode | rows 3, real_len 1 | 7.45e-9 | 1.19e-7 | 1.19e-7 |

`s` 열은 state, `o` 열은 출력이다. 모든 row가 통과한다. 합성 geometry prefill 오차는 `local-task`에서 3.87e-7, `hip`에서 3.58e-7이고 48B geometry에서는 2.68e-7이다. 모든 row에서 state 오차가 출력 오차보다 크며, 이는 예상된 결과다. 출력은 감쇠된 state 갱신 뒤에 읽힌다.

### 4.3 whole-model 게이트

`hip`, 커밋된 `hip-oracle-check.log`와 `hip-batch-b4-n8.log`:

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

`local-task`, 커밋된 `local-task-oracle-check.log`와 `local-task-batch-b4-n8.log`:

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

배치 실행은 `B_max = 4`, `N = 8`, full prompt 8, bucket 없음, request별 capacity 12에서 24를 쓴다. 두 실행 모두 46 pump step에서 170 token을 처리한다. `xla_oracle_check`의 label은 "HF oracle"이라고 찍히지만 reference 파일은 위에서 설명한 MLX eager continuation이다.

`local-task`의 batch engine load는 14.66 s였고 `hip`은 0.19 s였다. CPU 백엔드의 compile/load 시간 차이이며 throughput 결과가 아니다.

### 4.4 production geometry 측정

`delta_lowering_measure.py --dims kimi_prod`(48B KDA geometry, `Hk = Hv = 32`, `Dk = Dv = 128`, conv 4), `llvm-cpu` compile. raw row는 `spike/openxla/kimi_linear_reference/delta-production-geometry.json`에 있다.

| Capacity | stablehlo op | MLIR KiB | Compile s | Peak RSS MiB | Dispatch | Transient MiB | Worst error | Run s |
|---|---|---|---|---|---|---|---|---|
| 256 | 601 | 58.3 | 4.4 | 181.6 | 116 | 798.1 | 3.58e-7 | 0.2265 |
| 4096 | 1921 | 200.6 | 17.01 | 265.3 | 476 | 12,739.5 | 5.36e-7 | 2.6525 |

transient는 `[chunks, Hv, chunk, chunk, Dk]` decay-ratio tensor다. capacity에 거의 선형으로 증가한다. capacity가 16배면 transient도 약 16배다. 두 capacity 모두 정확도가 유지되므로 문제는 수치가 아니라 메모리다. 12,739.5 MiB는 12.4 GiB이고 layer 하나의 prefill이며, 31 GiB 호스트에서 48B weight와 함께 존재할 수 없다.

`FINDINGS_ssm.md`는 허용된 대안을 기록한다. chunk를 줄이면 같은 선형 비율로 32, 16, 8에서 각각 약 6.2, 3.1, 1.5 GiB가 되고, 또는 ratio tensor의 `Dk` axis를 blocking할 수 있다. 둘 다 이 PR에서 구현되거나 검증되지 않았다. primitive의 probe에 `chunk` knob이 없으므로 Kimi-Linear 배선은 MLX의 chunk 64를 유지하고 한계를 우회하지 않고 기록한다.

### 4.5 재현 입력

| 항목 | 값 |
|---|---|
| 체크포인트 | seeded 합성, `LCG 0x5eed3354`, 4 layer(3 KDA + 1 MLA), 8 expert top-2 |
| Generator | `cargo run --example xla_kimi_linear_oracle -- --out spike/openxla/kimi_linear_reference` |
| Oracle | `mlxcel` MLX eager `KimiLinearModel::from_weights`, greedy temperature 0, EOS stop 없음, f32 |
| Prompt | id `[1,2,3,4,5,6,7,8]`, 기록된 greedy token 40개 |
| Device | IREE `hip`(gfx1151), IREE `local-task`(llvm-cpu) |
| Base commit | `b70cce44b` (PR commit) |

`provenance.json`은 arch, issue, generator, oracle, checkpoint layout, dims, seed, 합성 전용 주석을 기록한다. `hip` log는 커밋된 fixture directory와 다른 경로인 `models/hf/kimi-linear-tiny`를 지목하고, 커밋된 증거에는 둘을 묶는 hash가 없다.

## 5. 한계

- **이 family의 증거 전체가 합성 체크포인트다.** 48B-A3B 체크포인트만 존재하고 31 GiB 호스트에 들어가지 않으므로 실제 KDA, MLA, MoE weight는 이 emitter를 통과한 적이 없다. 실제 체크포인트 token-exact 게이트도, 실제 tokenizer도, 긴 실제 prompt도 없다. 4.3절의 모든 결과는 `hidden 32`, 4-layer fixture다.
- **oracle은 독립적이지 않다.** `KimiLinearModel`은 mlxcel 자체 MLX 구현이고 emitter는 그것을 따른다. log gate, beta, output gate, MLA 확장의 의미 오류를 두 구현이 공유하면 두 whole-model 게이트를 모두 통과한다. `PerChannel` probe는 별도 naive recurrence와 비교하지만 operator 수준이며, `delta_oracle.py`도 같은 reference에서 작성되었다.
- **production 폭은 현재 들어가지 않는다.** 48B KDA geometry에서 per-channel prefill 하나가 capacity 4096에서 12,739.5 MiB(capacity 256에서 798.1 MiB)의 transient를 계획한다. 31 GiB에서 48B weight 옆에 둘 수 없다. chunk 축소와 `Dk` blocking은 제안되었지만 구현되지 않았고 primitive에 chunk knob이 없다.
- **메모리 수치는 compile 시점 계획이지 런타임 측정이 아니다.** `delta_lowering_measure.py`의 `llvm-cpu` compile 및 run row이고, GPU에서 48B 모델을 실행한 결과가 아니다. transient tensor를 한정할 뿐 전체 model footprint를 한정하지 않는다.
- **CUDA 실행이 없다.** `hip`과 `local-task`만 사용했다. 이 family의 CUDA 경로는 검증되지 않았다.
- **server 경로 게이트가 없다.** 게이트는 `xla_oracle_check`와 `xla_batch_bench`를 쓴다. `mlxcel-server` request를 처리하지 않았으므로 worker 통합, `/metrics`, streaming, stop string은 Kimi-Linear에서 실행되지 않았다.
- **fixture가 production geometry를 whole model로 실행하지 않는다.** 폭 16의 KDA head 4개다. 48B 모델은 폭 128의 head 32개와 약 48B parameter다. probe는 primitive의 dims를 덮을 뿐 전체 stack을 덮지 않는다.
- **golden은 작은 shape artifact다.** context capacity 256과 fixture dims에서 graph byte를 고정할 뿐 성능이나 production shape를 고정하지 않는다.
- **단일 실행 throughput.** 2115.331 tok/s와 2812.906 tok/s는 `B=4`, `N=8`에서 `xla_batch_bench`를 한 번씩 실행한 값이고 각 실행 자체의 sequential baseline과 비교한다. 반복이나 분산이 보고되지 않았고 `local-task` 수치는 CPU 결과다.
- **shared-expert 분기가 실행되지 않았다.** spec 목록은 `num_shared_experts > 0`일 때 `mlp.shared_experts.*`를 이름 붙이지만 fixture는 0으로 설정하고 `validate_checkpoint`도 그 tensor를 검사하지 않는다.
- **quantized 또는 narrow 경로가 게이트되지 않았다.** reader는 `quantization` block을 전달하지만 여기의 모든 실행은 unquantized f32다. quantized Kimi-Linear 체크포인트는 packed 여부와 무관하게 검증되지 않았다.
- **`hip` fixture 경로에 hash가 없다.** log는 `models/hf/kimi-linear-tiny`를 load하고, 커밋된 oracle과 probe는 reference directory에서 생성되었다. 같은 체크포인트일 것으로 보지만 커밋된 증거가 hash로 증명하지 않는다.
- **per-channel probe에는 HF chunk reference가 없다.** HF에는 chunked per-channel reference가 없으므로 probe는 naive fp32 recurrence를 쓴다. 정확하지만 느린 oracle이고, 두 capacity를 넘어 production dims의 inter-chunk carry를 덮지는 않는다.

## 6. 학습 포인트

- **model family 작업의 대부분은 배선이고 버그도 배선에서 나온다.** delta rule, MLA 확장, MoE router는 이미 존재했다. 이 PR이 추가한 것은 그 주변의 projection 대수이고, 게이트가 잡은 유일한 실패는 수학 오류가 아니라 broadcast의 shape 불일치였다.
- **stream별 depthwise conv를 concatenate하면 grouped conv가 되고, grouped conv는 tail 하나를 원한다.** tail 세 개를 가진 conv 세 번은 동일한 산술에 state row 세 개와 graph node 세 개를 쓴다. concatenated 형태는 KDA state spec을 네 개가 아니라 두 개로 만든다.
- **명시적 broadcast는 스타일이 아니라 StableHLO 계약의 일부다.** Rust는 emitter에서 shape을 나르지만 importer는 elementwise shape이 같기를 요구한다. rank promotion에 의존하면 `iree-compile`이 거부하는 그래프가 나오고, full trailing shape으로 `broadcast`하면 의도와 byte가 일치한다.
- **hybrid 모델의 KV row는 block index가 아니다.** `attn_layer_index`는 Jamba 계열을 위해 이미 있었고 MLA 경로가 그것을 쓰기 시작해야 했다. block 3의 attention layer 하나가 4-slot cache를 쓰면 빈 layer 세 개를 할당하고 틀린 row에 쓴다.
- **MLA 체크포인트는 layout이 하나가 아니다.** optional weight field만으로 fused `kv_b` 형태와 split `embed_q` / `unembed_out` 형태를 두 번째 attention 함수 없이 지원할 수 있다. 비용은 emit 시점 `expect`이고, 체크포인트 validator가 이를 뒷받침한다.
- **oracle이 같은 codebase면 버그도 공유한다.** mlxcel MLX 모델에서 oracle을 기록하는 것은 여기서 CPU로 실행 가능한 유일한 선택이고, 두 구현이 일치함을 증명한다. reference가 옳다는 것을 증명하지는 않는다. 정직한 대응은 더 강한 주장이 아니라 명시적 한계와 후속 조치다.
- **production dims가 곱하는 tensor를 측정하라.** primitive는 `Dk = 8`에서 107 MiB transient로 이미 정확했다. `Dk = 128`에서 같은 그래프는 12.4 GiB를 계획하고, 정확도 증거가 아무리 많아도 shape이 들어가지 않는다는 사실은 바뀌지 않는다.

## 7. 관련 작업

- #3352 / PR #3607 및 `TECHNICAL_REPORTS/0.9/3607-gated-delta-rule-xla-20261201.en.md`: 이 PR이 `PerChannel` 모드로 재사용하는 chunked gated delta-rule primitive.
- #3345 / PR #3411 및 `TECHNICAL_REPORTS/0.9/3411-sigmoid-grouped-moe-routing-20261125.en.md`: sigmoid grouped router와 correction bias.
- #3340: per-slot recurrent state carry와 `[B, ...]` ragged state ABI. Kimi-Linear의 `delta_s` / `delta_conv`가 같은 threading을 쓴다.
- #3356 / PR #3606: state threading을 `SsmConfig` slice에서 `Config::state_tensors()`로 일반화한 RecurrentGemma 작업.
- #3355 / PR #3609: 이 series에서 `RecurrentLayers`에 새 state flavor를 추가한 다른 family인 RWKV7.
- #3354: 이슈. 이 PR이 닫는다.
- #564: OpenXLA의 SSM, hybrid, recurrent family epic.
- `spike/openxla/FINDINGS_ssm.md`: production geometry 측정과 chunk / `Dk` blocking 후속.
- `src/models/kimi_linear.rs`: emitter가 따르는 MLX eager reference이자 oracle을 기록한 모델.
- `spike/openxla/kimi_linear_reference/provenance.json`: fixture의 provenance 기록.

## 8. 후속 조치

- gated delta-rule primitive에 chunk 제어(또는 `Dk`-blocked 형태)를 추가하고 `Hv = 32`, `Dk = 128`에서 측정한다. 12.4 GiB prefill transient가 production 폭을 막고, chunk 32 / 16 / 8의 약 6.2 / 3.1 / 1.5 GiB 추정은 측정이 아니라 projection이다.
- 호스트에 들어가는 Kimi-Linear 체크포인트가 생기거나 메모리가 더 큰 호스트를 쓸 수 있을 때 실제 체크포인트 게이트를 실행한다. 그 전까지 합성 fixture가 유일한 증거다.
- RWKV7처럼 KDA layer용 독립 float64 operator oracle을 작성해, emitter가 그대로 모방하는 MLX reference만 상대로 검증되지 않게 한다.
- worker 경로, streaming, stop string, `/metrics`를 포함한 `mlxcel-server` end-to-end 게이트를 이 family에 추가한다.
- CUDA target을 쓸 수 있을 때 CUDA 실행을 추가한다.
- shared-expert 분기를 실행하거나 제거한다. spec 목록은 `mlp.shared_experts.*`를 이름 붙이고, fixture는 `num_shared_experts = 0`이며, 체크포인트 validator는 그 tensor를 검사하지 않는다.
- operator probe만이 아니라 production에 더 가까운 geometry에서 whole-model logit-delta 게이트를 기록한다.
- quantized Kimi-Linear 체크포인트를 검증하거나, parse 시점에 quantization을 거부해 지원 범위를 명시한다.
