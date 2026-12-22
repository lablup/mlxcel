# PR #4237 - OpenXLA에서 LFM2, LFM2-MoE, GraniteMoeHybrid용 short-conv mixer

**날짜**: 2026-12-22
**상태**: 완료, 머지 전에 보고서 기록 (#4200 해결, 에픽 #4202의 일부)
**언어**: Rust (OpenXLA emitter, 로더와 체크포인트 검증기, 공유 spec 크레이트, MLX 모델 한 줄), Python (fp32 오라클 리매핑), MLIR 골든
**위험도**: 중간 (세 패밀리가 OpenXLA에서 서빙 가능해짐; F32 affine 메타데이터 규칙이 Dense 경로 전체 패밀리에 대해 바뀜; Granite `dt` 기본값이 두 백엔드 사이에서 달라짐)

## 요약

이 PR 이전에는 OpenXLA emitter가 `lfm2`, `lfm2_moe`, `granitemoehybrid`를 model type 이름으로 거부했습니다. 이 PR은 LFM2의 gated short convolution을 위한 다섯 번째 recurrent mixer인 `MixerKind::ShortConv`를 추가하고, GraniteMoeHybrid의 Mamba2 층과 NoPE attention 층을 Nemotron-H가 이미 쓰는 hybrid 루프에 올리며, 두 MoE 변형을 #4222의 공유 router와 expert bank에 매핑합니다. short-conv mixer는 Mamba conv 헬퍼로 구성되고 유일한 state는 conv tail `short_conv [L_conv, K-1, hidden]`입니다. 따라서 새 state 경로 없이 기존 recurrent state ABI(prefill 출력, decode 전역, continuous batching용 slot별 행)를 그대로 탑니다.

GB10에서 네 체크포인트(lfm2-350m-8bit, lfm2-8b-a1b-4bit, granite-4.0-h-350m-4bit, granite-4.0-h-tiny-4bit) 모두 `validate_arch.sh`의 두 실행 게이트를 통과합니다. 하나는 HF fp32 오라클 대비 40개 greedy 토큰 token-exact, 다른 하나는 batched serving 결과가 단일 시퀀스 결과와 같다는 것입니다. Granite 체크포인트를 통과시키려면 한 가지 의도적인 선택이 필요했습니다. OpenXLA reader는 mlx-lm의 0.001 하한 대신 transformers의 `time_step_limit` 기본값 `(0, inf)`를 따르며, 그 결과 같은 Granite 체크포인트에서 OpenXLA와 MLX가 서로 다른 토큰을 낼 수 있습니다. 로더 변경 두 가지는 이 패밀리들 밖까지 영향을 줍니다. fused projection을 행 구간(row band)으로 업로드할 수 있게 되었고, F32 affine scale과 bias를 Gemma3n을 제외한 모든 패밀리에서 받아들입니다.

## 1. 문제 정의

### 1.1 배경

에픽 #4202는 OpenXLA 패밀리 지원 범위를 MLX 백엔드 수준으로 넓히는 작업입니다. LFM2(Liquid AI)는 full attention과 gated depthwise short convolution을 교차 배치합니다. `in_proj(x)`가 `[B, C, x]`를 만들고, conv가 `B * x` 위에서 돌며, 층은 `out_proj(C * conv(B * x))`를 반환합니다. LFM2-MoE는 같은 스케줄에서 뒤쪽 dense FFN을 sigmoid 라우팅 expert bank로 바꿉니다. GraniteMoeHybrid(IBM Granite 4.0-H)는 Mamba2 mixer와 NoPE attention을 교차 배치하고, 네 개의 스칼라 multiplier(embedding, attention, residual, logits)를 적용하며, 모든 블록을 dense SwiGLU 또는 softmax top-k bank와 항상 켜진 `shared_mlp`로 끝냅니다. 이 `shared_mlp`의 gate와 up projection은 한 텐서로 fused되어 있습니다.

### 1.2 기존 문제

- **이름으로 거부**: `Config::from_json`이 세 model type을 모두 거부해서 `MLXCEL_BACKEND=xla`로 로드할 수 없었습니다.
- **conv만 가진 recurrent state 부재**: OpenXLA의 모든 recurrent mixer는 텐서 두 개(recurrent state와 conv tail) 또는 RWKV7 세트를 넘겼습니다. conv tail만 가진 mixer를 위한 split과 join이 `RecurrentLayers`에 없었습니다.
- **fused shared expert**: shared expert 로더는 MoE prefix 아래 분리된 `gate_proj` / `up_proj` / `down_proj`만 알았습니다. Granite의 `shared_mlp.input_linear`는 양자화 여부와 상관없이 gate 행과 up 행을 `[2 * I, H]` 한 텐서에 담습니다.
- **F32 양자화 메타데이터**: `dequantize_affine_tensor`는 F32 scales/biases 쌍을 Molmo2의 rank 2에서만 받았습니다. lfm2-8b-a1b-4bit 변환본은 `.scales` 텐서 155개를 모두 F32로 저장합니다(이 보고서를 위해 로컬 헤더에서 확인했고, lfm2-350m-8bit와 두 Granite 체크포인트는 BF16입니다). rank 3 expert bank는 항상 2바이트 메타데이터 stride로 디코딩했습니다.
- **conv weight 레이아웃**: LFM2의 MLX 변환본은 `conv.conv.weight`를 `[C, K, 1]`로 저장하지만 그래프는 torch 레이아웃 `[C, 1, K]`를 선언합니다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 공유 층 루프에 residual scaling이 추가되어 기존 hybrid 그래프가 바뀜 | 높음 | 낮음 (`residual_multiplier`가 없으면 `scale_residual`은 아무것도 emit하지 않음; Nemotron-H, Mamba2, Jamba 및 등록된 모든 골든이 바이트 단위로 동일) |
| 넓어진 conv reshape가 다른 패밀리의 conv를 잡음 | 높음 | 실제로 있었고 리뷰에서 수정 (3.6절) |
| F32 메타데이터 규칙이 잘못 디코딩되는 체크포인트를 받아들임 | 중간 | 낮음 (F32는 손실 없이 확장되고, stacked stride는 텐서 바이트 길이로 검증) |
| Granite 토큰이 OpenXLA와 MLX 사이에서 다름 | 중간 | 설계상 일부 프롬프트에서 확실 (3.5절) |
| 악의적인 `conv_L_cache`가 conv state 크기를 제한 없이 키움 | 중간 | 낮음 (저장된 conv weight로 상한, 2.1절) |

## 2. 기술 검토

### 2.1 보안

conv tail `[L, K-1, hidden]`은 `config.json`을 보고 할당되므로 `conv_L_cache` 하나로 임의로 큰 state를 요구할 수 있습니다. `emitter/short_conv_checkpoint.rs`는 `validate_recurrent_checkpoint`에서 실행되며, 모든 short-conv 층의 `conv.conv.weight`가 `[C, 1, K]` 또는 `[C, K, 1]`이고 `in_proj` / `out_proj`와 선택적 bias가 config와 맞는지 요구합니다. 헤더 shape는 이미 파일 크기와 대조되므로(`header_shapes`), state 크기는 체크포인트가 실제로 저장한 바이트로 제한됩니다. Mamba의 `conv_kernel`이 기대는 논리와 같습니다.

보안 리뷰가 확인한 다른 검사: 층 개수는 `check_layer_count`를 거치고, `full_attn_idxs` 항목은 범위 검사를 받으며 `layer_types` 길이는 층 수와 같아야 합니다. `lfm2_ffn_dim`, Mamba 폭, fused shared expert 폭은 checked 산술을 씁니다. MoE 개수는 `check_counts`를 거칩니다. `QuantRawRows`와 `StoredRows` 구간은 자르기 전에 `start < end <= rows`로 경계 검사합니다.

LOW로 남긴 것: `ShortConvConfig::validate`는 `SsmConfig::validate`와 달리 `3 * channels`나 `(K - 1) * channels`의 overflow를 검사하지 않습니다. 체크포인트 교차 검사가 `3 * channels`를 `checked_mul`로 계산하고 `Config::from_json(model_dir)`에서 먼저 실행되므로 로드 경로에서는 걸러집니다.

### 2.2 성능

처리량은 측정하지 않았습니다. 이후 작업에 중요한 성질은 다음과 같습니다.

- short-conv step과 state split/join은 그래프 연산이라 토큰마다 새 호스트 작업이나 복사가 생기지 않습니다.
- lfm2-8b-a1b-4bit는 dequant-at-load 경로로 로드됩니다. `packed_scale_dtype`가 F16과 BF16 메타데이터만 해석하기 때문에 F32 scale을 만나면 packed expert 경로가 물러나고 모든 projection이 로드 시 f32로 확장됩니다. 동작하고 게이트도 통과하지만 모델이 4-bit 대신 f32 폭으로 상주합니다.
- fused `shared_mlp.input_linear`는 한 번만 확장되어 두 행 구간이 공유하므로 분할에 두 번째 읽기가 들지 않습니다.

### 2.3 호환성 및 의존성

- **로더 동작 변경 (Dense 경로 전체 패밀리)**: 일치하는 F32 scales/biases 쌍을 이제 모든 `RuntimeConfig::Dense` config에서 rank 2와 rank 3 모두 받아들입니다. 예전에는 Molmo2의 rank 2에서만 받았습니다. `RuntimeConfig`는 변형이 둘뿐이므로 "Gemma3n을 제외한 모든 패밀리"는 정확히 Dense 경로입니다. 전에는 "expected a matching F16/BF16 pair or Molmo2 F32 pair"로 로드에 실패하던 체크포인트가 이제 로드되며, 오류 문구는 "expected a matching F16, BF16 or F32 pair"로 바뀌었습니다.
- **MLX 동작**: 변화 없음. `src/models/granitemoehybrid.rs`는 `(0.001, 100.0)` 기본값을 `mlxcel_model_spec::hybrid_layers::GRANITE_HYBRID_TIME_STEP_LIMIT`에서 읽게 되었고 값과 기존 테스트는 그대로입니다.
- **Granite에서 백엔드 간 차이**: OpenXLA는 `time_step_limit` 기본값을 `(0, inf)`(`GRANITE_HYBRID_HF_TIME_STEP_LIMIT`)로 두고 MLX는 mlx-lm 하한을 유지합니다. `docs/supported-models.md`와 mlxcel-xla README에 이를 적었습니다.
- **CI**: 골든 동결 스위치 `MLXCEL_FREEZE_HYBRID_FAMILIES`를 다른 동결 변수 옆 env-var 문서 allowlist에 추가했습니다.
- **새 의존성**: 없음.

### 2.4 코드 품질

- `ssm_short_conv.rs`(132줄)가 작은 이유는 두 번째 conv를 새로 쓰지 않고 `ssm.rs`의 `conv1d_over_left_context`, `tail_of_left_context`, `conv1d_causal_step`을 조합했기 때문이며, 그래서 prefill과 decode의 반올림이 Mamba와 같습니다.
- `moe_families.rs`는 `Fields`와 `check_counts`를 `pub(super)`로 열어 `moe_families_hybrid.rs`가 같은 타입 reader로 config 필드를 읽습니다.
- Mamba2 체크포인트 검증기는 `pre_ff_layernorm`과 `feed_forward.*`를 하드코딩하는 대신 `scheme_names`에서 FFN 텐서 이름을 가져옵니다. Jamba와 Falcon-H1에서는 `scheme_names`가 정확히 같은 이름을 돌려주므로 검사가 바뀌지 않습니다.
- 열린 채로 남은 리뷰 메모(LOW): `granite_hybrid_moe`가 헬퍼를 공유하지 않고 `granitemoe`의 필드 읽기를 반복하며, `lfm2_attention_layers` 문서 주석은 "every other name a conv layer"라고 쓰지만 코드는 `conv`와 `full_attention` 외의 `layer_types` 항목을 거부합니다.

## 3. 기술적 선택과 그 이유

### 3.1 conv tail만 state로 가진 recurrent mixer로서의 short conv

**맥락:** LFM2의 conv는 커널 `K = conv_L_cache`(릴리스에서는 3)의 causal conv이므로, 토큰 하나를 디코딩하려면 마지막 `K - 1`개의 conv 입력만 있으면 됩니다.

**결정:** `MixerKind::ShortConv`는 f32 state 텐서 `short_conv [L_conv, K-1, hidden]` 하나를 가진 recurrent mixer입니다. `short_conv`가 설정되면 `Config::state_tensors`는 그 spec 하나만 돌려줍니다. `RecurrentLayers`에 `split_conv_tails`와 `join_conv_tails`가 추가되었습니다. prefill은 `[K-1, C]` 행을, 단일 decode는 `[1, K-1, C]`를, ragged decode는 slot별 `[B, L, K-1, C]`에서 자른 `[B, K-1, C]`를 받고, join은 각 층의 tail을 `dynamic_update_slice`로 되써 넣습니다. 행은 `MixerLayerState::Conv`가 담습니다.

**새 state 경로를 만들지 않은 이유:** 기존 ABI로 tail을 넘기면 `@state_import`, slot별 continuous batching, prefill에서 decode로의 handoff가 추가 코드 없이 따라옵니다. handoff는 실제 IREE에서 `tests/xla_short_conv_single_seq.rs`로 확인합니다(출력이 프롬프트 이력에 의존하는 합성 3층 LFM2에서, 프롬프트 토큰 1개, 2개 또는 마지막 하나를 뺀 전부를 prefill하고 decode를 이어간 결과가 전체 프롬프트 prefill과 같음).

### 3.2 `mlxcel_model_spec::hybrid_layers`의 백엔드 중립 규칙

**결정:** 새 spec 모듈은 다른 백엔드가 다시 유도해야 할 규칙을 담습니다. `lfm2_attention_layers`(인덱스가 `full_attn_idxs`에 있으면 attention, 아니면 `layer_types[i] == "full_attention"`일 때 attention), `lfm2_ffn_dim`(레퍼런스 auto-adjust `int(2 * ff / 3)`, 선택적 multiplier, `block_multiple_of`로 올림; LFM2-350M에서 6656이 4608이 됨), `short_conv_in_proj_rows`(`[B, C, x]` 분할), `granite_hybrid_mamba_layers`, LFM2 기본값들, 그리고 Granite `time_step_limit` 상수 두 개입니다.

**출시 시점의 범위:** OpenXLA reader가 이 함수들을 호출합니다. MLX GraniteMoeHybrid 모델은 `GRANITE_HYBRID_TIME_STEP_LIMIT`를 읽고, MLX LFM2 모델은 여전히 타입이 있는 `ModelArgs`에서 같은 규칙을 직접 파싱합니다. 모듈 문서의 초기 버전은 MLX LFM2 모델이 이 헬퍼를 읽는다고 적었는데 구현 리뷰에서 바로잡았습니다.

### 3.3 공유 primitive 위의 세 reader

| 패밀리 | Reader | 층 | FFN |
|---|---|---|---|
| `lfm2` | `emitter/lfm2_config.rs` | `ShortConv` 또는 head별 q/k RMSNorm이 있는 attention | dense SwiGLU (`feed_forward.w1` / `w3` / `w2`) |
| `lfm2_moe` | 같음 | 같음 | 처음 `num_dense_layers`개는 dense, 이후 `moe_families_hybrid::lfm2_moe` |
| `granitemoehybrid` | `emitter/nemotron_h_config.rs`의 `granite_hybrid_from_json` | Mamba2 (`mamba.*`, 전체 폭 gated RMSNorm) 또는 NoPE attention | `shared_intermediate_size`의 dense, 또는 `moe_families_hybrid::granite_hybrid_moe` |

셋 모두 `emit_transformer_layer`의 같은 분기를 지납니다. `x + mixer(norm(x))` 다음에 따로 정규화된 FFN이 옵니다. 이 분기는 이제 mixer 출력과 FFN 출력 모두에 `scale_residual`을 호출합니다. Granite에서는 두 분기에 `residual_multiplier`가 적용되고, 다른 모든 패밀리는 `residual_multiplier`가 없어서 `scale_residual`이 입력을 그대로 돌려주므로 기존 골든이 바이트 단위로 같습니다.

**라우팅:** LFM2-MoE는 공유 sigmoid router의 그룹 없는 형태(`n_group = topk_group = 1`)를 씁니다. `expert_bias`는 top-k 선택에만 영향을 주고, 결합 가중치는 bias 없는 score에서 가져와 `norm_topk_prob`이면 재정규화하고 `routed_scaling_factor`로 곱합니다. GraniteMoeHybrid는 router `router.layer`로 재정규화된 softmax top-k(`MoeScoring::Softmax`, `norm_topk_prob: true`)를 씁니다.

### 3.4 fused shared expert를 위한 행 구간

**맥락:** Granite의 `shared_mlp.input_linear`는 `[2 * I, H]`이고 gate 행이 먼저, up 행이 다음입니다.

**결정:** `MoeTensorNames`에 `shared_layout`이 생겼습니다. `SharedExpertLayout::LayerFusedGateUp { gate_up, down }`이면 `weight_specs_q`가 fused 텐서의 행 구간 두 개(범위는 `mlxcel_model_spec::fused_gate_up::fused_gate_up_rows`)와 down projection을 넣습니다. bank가 역양자화되면 구간은 `WeightSpec::StoredRows`(행을 f32로 확장해 저장된 그대로 업로드)이고, bank가 packed로 남으면 `WeightSpec::QuantRawRows` spec 세 개(packed, scales, biases)입니다. packed 구간이 동작하는 이유는 U32 weight와 그 scales, biases가 `out` 행 축을 공유하기 때문에 각 부분의 바이트 범위 자르기가 같은 행이 되기 때문입니다. `WeightSpec::quant_raw_part()`가 두 변형 모두에 대해 "raw 양자화 업로드인가"를 답하고, `QuantRaw`를 직접 매칭하던 호출 지점들(packed scale dtype 탐색, top-level packing 검사, 업로드 루프)이 이를 씁니다.

**배제한 대안:** 로드 시 텐서를 체크포인트 수준의 두 텐서로 나누는 방식(MLX sanitize가 하는 방식)은 체크포인트를 다시 쓰거나 로더에 두 번째 이름 계층을 둬야 합니다. 구간 방식은 배포된 체크포인트를 그대로 두고, emitter의 인자 목록도 이미 선언한 shared expert 형태로 유지합니다.

### 3.5 Granite `dt`: mlx-lm이 아니라 transformers를 따름

**맥락:** Mamba2 mixer는 `dt = softplus(dt_raw + dt_bias)`를 계산하고 `time_step_limit`으로 clamp합니다. Granite 4.0-H config는 이 값을 설정하지 않습니다. transformers `GraniteMoeHybridConfig`의 기본값은 `(0, inf)`라서 HF 레퍼런스(와 `mamba_ssm` 커널)는 clamp하지 않습니다. mlx-lm은 `ssm_update`에 limit을 넘기지 않으며 그 기본값은 `(0.001, 100.0)`입니다.

**근거:** 첫 게이트 실행은 기본 프롬프트에서 HF 오라클과 갈라졌습니다(350m은 3번째 step, tiny는 32번째 step). HF fp32 오라클을 mlx-lm 하한을 넣고 다시 돌리자 OpenXLA 궤적이 토큰 단위로 재현되었으므로, 원인은 f32 오차가 아니라 하한이었습니다. 이 보고서를 위해 체크포인트 헤더를 읽어 보니 입력 기여 이전에 이미 하한에 걸리는 head 수는 granite-4.0-h-350m-4bit에서 1344개 중 23개, granite-4.0-h-tiny-4bit에서 1728개 중 69개였고(`softplus(dt_bias) < 0.001`), 최솟값은 각각 4.2e-7과 4.3e-11입니다.

**결정:** `granite_hybrid_from_json`의 기본값은 `GRANITE_HYBRID_HF_TIME_STEP_LIMIT = (0.0, f32::INFINITY)`이며 config에 명시된 값이 있으면 그것이 우선합니다. granitemoehybrid-tiny 골든은 floor와 ceiling 연산 없이 다시 동결했습니다. MLX 모델은 mlx-lm 기본값으로 두었는데, OpenXLA 이슈에서 MLX 수치를 바꾸는 것은 범위 밖이었기 때문입니다. 그 결과 이 체크포인트들에서 두 백엔드 사이의 차이가 문서화된 채로 남습니다(8절).

### 3.6 conv reshape가 Kimi Linear를 잡으면 안 됨

**맥락:** IREE 업로드는 `whole_graph_shape`에서 이름으로 MLX 레이아웃 depthwise conv `[C, K, 1]`을 그래프의 `[C, 1, K]`로 reshape합니다. 첫 버전은 LFM2를 위해 `name.ends_with("conv.conv.weight")`를 추가했습니다.

**문제:** Kimi Linear의 `self_attn.q_conv.conv.weight`(와 `k_conv`, `v_conv`)도 `conv.conv.weight`로 끝나고, Kimi Linear 그래프는 이 conv들을 `[C, K, 1]`로 선언합니다. Kimi Linear의 MLX 변환본은 `[C, 1, K]`로 잘못 표시되어 업로드에 실패했을 것입니다. 보안 리뷰는 이를 HIGH로 평가했습니다.

**수정 (`e2b62d7c3`):** 매칭을 `.conv.conv.weight`로 바꿨습니다. LFM2의 `model.layers.{i}.conv.conv.weight`에는 `.conv` 구간이 있고 `q_conv.conv.weight`에는 없습니다. `whole_graph_shape_tests`에 LFM2 이름을 추가하고 Kimi Linear 단언은 유지했습니다. 이 테스트는 `iree` feature로만 컴파일되는 `iree.rs`에 있어서 CI에서 돌지 않습니다(8절).

### 3.7 Gemma3n을 제외한 모든 곳에서 F32 affine 메타데이터 허용

**결정:** `dequantize_affine_tensor`는 모든 `RuntimeConfig::Dense` config에서 일치하는 F32 쌍을 받습니다. F32 메타데이터는 손실 없이 확장되며, 예전 규칙은 당시 이를 필요로 한다고 알려진 유일한 패밀리(Molmo2의 8-bit export)로 범위를 좁혀 둔 것이었습니다. rank 3 bank는 `dequantize_affine_stacked_f32`를 쓰는데, 16-bit 변형과 `dequantize_affine_stacked_with_metadata` 본문을 공유하고 4바이트 메타데이터 stride를 씁니다. 다른 `RuntimeConfig` 변형인 Gemma3n은 16-bit 전용 규칙을 유지합니다. PR은 범위 외의 이유를 밝히지 않으며, F32 메타데이터를 가진 Gemma3n 체크포인트는 시험하지 않았습니다.

**결과:** LFM2만이 아니라 Dense 경로 전체 패밀리에 대한 로더 동작 변경입니다. 로드 가능한 범위를 넓힐 뿐이며, 전에 로드되던 체크포인트는 같은 방식으로 디코딩됩니다.

## 4. 구현 세부사항

### 4.1 아키텍처 변경

```
[이전]
config.json -> Config::from_json
   lfm2 / lfm2_moe / granitemoehybrid -> model_type으로 거부

[이후]
config.json -> Config::from_json
   lfm2 | lfm2_moe   -> lfm2_config::from_json
        layer_mixers: ShortConv | Attention      (hybrid_layers::lfm2_attention_layers)
        short_conv: ShortConvConfig { kernel, channels = hidden, bias }
        moe: moe_families_hybrid::lfm2_moe       (sigmoid, expert_bias는 선택에만)
   granitemoehybrid  -> nemotron_h_config::granite_hybrid_from_json
        layer_mixers: Mamba2 | Attention (NoPE)  (hybrid_layers::granite_hybrid_mamba_layers)
        ssm.time_step_limit 기본값 (0, inf)
        moe: moe_families_hybrid::granite_hybrid_moe (softmax top-k + LayerFusedGateUp shared_mlp)
Config::from_json(model_dir) -> validate_recurrent_checkpoint
        short_conv -> short_conv_checkpoint::validate_checkpoint
        Granite    -> Mamba2 검증기 (모듈별 양자화 폭, fused shared_mlp)

emit_transformer_layer (recurrent 분기):
   x1 = x + scale_residual(mixer(norm(x)))
   y  = x1 + scale_residual(ffn(norm(x1)))      residual_multiplier가 없으면 scale_residual은 항등
emit_recurrent_mixer:
   ShortConv -> ssm_short_conv::{short_conv_mixer_prefill, short_conv_mixer_step}
                 (ssm::conv1d_over_left_context / tail_of_left_context / conv1d_causal_step)
state: short_conv [L_conv, K-1, hidden] f32   (RecurrentLayers::split_conv_tails / join_conv_tails)

loader: WeightSpec::{StoredRows, QuantRawRows}; whole_graph_shape += ".conv.conv.weight"
        dequantize_affine_tensor: 모든 Dense config에서 F32 쌍, rank 2와 3
```

### 4.2 체크포인트 검증

- `short_conv_checkpoint.rs`는 `conv.in_proj` `[3C, H]`, `conv.out_proj` `[H, C]`(plain 또는 affine-packed, 메타데이터 포함), 두 방향 중 하나의 conv weight, 그리고 `conv_bias`가 설정된 경우에만 bias를 검사하며, conv 층을 하나도 선언하지 않은 short-conv config는 거부합니다.
- Mamba2 검증기는 `WeightScheme::GraniteMoeHybrid`를 받아들이고, router를 `moe.names.router`에서, correction bias를 `moe.names.correction_bias`에서 검사하며, fused `shared_mlp`를 `2 * I` 행으로 검사하고, 각 projection을 `config.json`이 해당 모듈에 선언한 양자화 폭으로 검사합니다. Granite 4-bit export는 router를 8-bit로 양자화하므로, 전역 폭 하나로 검사했다면 거부되었을 것입니다.

### 4.3 골든과 오라클

- `assets/{lfm2,lfm2-moe,granitemoehybrid}-tiny`: config와 prefill, prefill-logits, decode, ragged-decode(B=4) MLIR이며, `validation_hybrid_families.rs`에 등록되고 `MLXCEL_FREEZE_HYBRID_FAMILIES=1`에서 동결됩니다. reader가 이 model type을 거부하는 main에서는 실패합니다. PR이 추가한 9,314줄 중 6,782줄이 이 골든입니다.
- `spike/openxla/oracle_continuation.py`는 세 패밀리의 mlx-lm 텐서를 transformers 모듈 트리로 되돌립니다. depthwise conv는 `[C, 1, K]`로, LFM2-MoE dense FFN은 `w1` / `w3` / `w2`로, 그 stacked bank는 `experts.gate_up_proj` / `experts.down_proj`로, Granite의 분리된 dense MLP는 fused `shared_mlp.input_linear` / `output_linear`로, 그 bank는 `block_sparse_moe.input_linear` / `output_linear`로 바꿉니다.

### 4.4 테스트 기대값

기존 기대값은 하나도 바뀌지 않았습니다. 새 `short_conv_tests.rs` 안의 단언 하나가 `dt` 수정(3.5절)과 함께 `(0.001, 100.0)`에서 `(0.0, f32::INFINITY)`로 바뀌었는데, 이 PR이 추가한 것입니다.

## 5. 학습 포인트

### 5.1 오라클과 그래프가 다르면 그래프의 가정을 넣어 오라클을 다시 돌린다

Granite의 차이는 긴 recurrence에서의 f32 오차처럼 보였습니다. mlx-lm `dt` 하한을 넣어 HF fp32 오라클을 다시 돌리자 OpenXLA 토큰이 정확히 재현되었고, 끝이 보이지 않던 수치 추적이 config 기본값 한 줄로 정리되었습니다. 일반적인 방법은 이렇습니다. 후보가 레퍼런스에 없는 기본값을 담고 있다면, 그 기본값을 레퍼런스에 넣어 차이가 닫히는지 확인합니다.

### 5.2 mlx-lm과 transformers는 명시되지 않은 기본값에서 다를 수 있다

두 Granite 4.0-H config 모두 `time_step_limit`을 설정하지 않습니다. 두 레퍼런스가 그 빈칸을 다르게 채우고, 배포된 weight에는 mlx-lm 하한보다 훨씬 작은 head가 있습니다(약 4e-11까지). 한 레퍼런스에서 기본값을 가져오고 다른 레퍼런스로 검증하는 포팅은 실패하며, 그 실패는 기본값이 아니라 산술을 가리킵니다. 설정되지 않은 config 키도 설정된 키만큼 살펴봐야 합니다.

### 5.3 텐서 이름 suffix 매칭에는 구간 경계가 필요하다

`ends_with("conv.conv.weight")`가 다른 패밀리의 텐서를 잡았습니다. 구분자에 고정하는 것(`.conv.conv.weight`)이 최소 수정입니다. 오래 가는 규칙은, 이름 기반 레이아웃 규칙마다 같은 코드 경로를 공유하는 모든 패밀리의 이름으로 테스트해야 한다는 것이며, `whole_graph_shape_tests`가 실행될 때 하는 일이 바로 그것입니다.

### 5.4 state 경로를 새로 만들기보다 state ABI를 재사용한다

short conv를 "state가 conv tail뿐인 recurrent mixer"로 표현하는 데에는 `RecurrentLayers`의 작은 헬퍼 두 개가 들었고, 그 대가로 prefill-decode handoff, `@state_import`, slot별 batching이 새 코드 없이 동작했습니다. 이 재사용이 가정이 아니라 실제로 옳다는 것을 확인해 주는 것은 실제 IREE handoff 테스트입니다.

## 6. 추가 학습

### 관련 PR/이슈

- 이슈 #4200: short-conv mixer와 세 패밀리 (이 PR).
- 에픽 #4202: OpenXLA 패밀리 지원 범위.
- PR #4222: 이 PR이 두 MoE 변형을 매핑한 MoE 패밀리 reader와 공유 router 및 bank.
- PR #4223, #4231, #4232: `cabc12e7c`에서 브랜치에 머지됨; 머지된 head에서 네 체크포인트를 다시 실행함.
- ml-explore/mlx-lm#1354: `Lfm2MoeSparseMoeBlock` 라우팅 레퍼런스.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 44 |
| 추가 줄 | +9,314 (6,782줄이 골든 fixture 세 개) |
| 삭제 줄 | -99 |
| 추가된 테스트 | `emitter/short_conv_tests.rs` 12개, `hybrid_layers` 4개, `dequantize_affine_stacked_f32_concatenates_expert_slabs`, `whole_graph_shape_tests`의 LFM2 이름, 골든 fixture 3개, `tests/xla_short_conv_single_seq.rs` (실제 IREE, 기본적으로 ignore) |

### 범주별 변경

| 범주 | 요약 |
|------|------|
| Mixer | `MixerKind::ShortConv`, `ssm_short_conv.rs`, conv tail state split/join |
| Reader | `lfm2_config.rs`, `granite_hybrid_from_json`, `moe_families_hybrid.rs` |
| Spec 크레이트 | `mlxcel_model_spec::hybrid_layers` |
| 로더 | `StoredRows` / `QuantRawRows` 행 구간, 모든 Dense 패밀리의 F32 affine 메타데이터, `.conv.conv.weight` reshape |
| 검증 | `short_conv_checkpoint.rs`, Mamba2 검증기의 Granite 레이아웃과 모듈별 양자화 폭 |
| 오라클 | 세 패밀리의 mlx-lm에서 transformers로의 리매핑 |
| 문서 | `docs/supported-models.md`, mlxcel-xla README 절, env-var allowlist |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `a04b9b53e` | feat | short-conv mixer for LFM2, LFM2-MoE and GraniteMoeHybrid |
| `fbca24622` | update | oracle remaps and docs for the short-conv hybrids |
| `8ffc3855e` | fix | widen F32 affine scales and biases for every family |
| `2a96ab6d4` | update | LFM2 and GraniteMoeHybrid on the OpenXLA backend (docs) |
| `0250fb7bd` | merge | merge origin/main |
| `975473ce7` | test | real-IREE short-conv prefill to decode handoff |
| `7d5b8113b` | fix | use the transformers dt limit for GraniteMoeHybrid |
| `e2b62d7c3` | fix | keep Kimi Linear short convs out of the LFM2 conv reshape |
| `be7314aa4` | merge | merge origin/main (`cabc12e7c`) |
| `e4c469d63` | fix | allowlist the hybrid family golden freeze variable |
| `9bb7a778f` | test | cover the GraniteMoeHybrid checkpoint checks |

## 8. 후속 조치

### 필수

- [ ] MLX GraniteMoeHybrid `dt` 하한: MLX 모델은 `dt`를 0.001에서 clamp하고(mlx-lm), HF와 이제 OpenXLA는 clamp하지 않습니다. Granite 4.0-H에는 하한보다 한참 작은 head가 있으므로(3.5절) MLX 경로는 같은 체크포인트에서 HF와 다르고, mlxcel의 두 백엔드가 서로 다른 결과를 낼 수 있습니다. MLX가 어느 기본값을 따를지 정하려면 별도의 parity 실행이 필요하며, 현재 값은 `time_step_limit_defaults_to_ssm_update_default` 테스트가 고정하고 있습니다.
- [ ] LFM2-8B packed 경로: lfm2-8b-a1b-4bit는 F32 affine 메타데이터를 저장하고 `packed_scale_dtype`는 F16과 BF16만 해석하므로, 모델 전체가 f32로 역양자화되어 로드됩니다. packed 경로가 F32 메타데이터를 다루게 하거나(또는 충분히 정확하면 로드 시 F16으로 좁히면) 4-bit bank를 그대로 상주시킬 수 있습니다.
- [ ] iree 게이트 테스트의 CI 커버리지: Kimi Linear와 LFM2 conv 레이아웃 단언이 있는 `whole_graph_shape_tests`는 `iree` feature에서만 컴파일되어 CI에서 돌지 않고, `tests/xla_short_conv_single_seq.rs`는 `xla-iree,test-utils` 뒤에서 `#[ignore]`입니다. 3.6절의 Kimi Linear 회귀는 실행되는 테스트가 아니라 리뷰가 잡았습니다.

### 모니터링 필요

- LFM2-MoE 재정규화 epsilon: 공유 sigmoid router는 top-k 합을 `1e-20`으로 보호하고 레퍼런스는 `1e-6`을 더합니다. `num_experts_per_tok`개의 sigmoid score 합은 두 값보다 훨씬 크므로 가중치 차이는 상대 `1e-6 / sum` 수준이며 게이트는 통과합니다. 선택된 score의 합이 0에 가까운 config에서만 의미가 있습니다.

### 향후 개선

- `ShortConvConfig::validate`가 체크포인트 교차 검사가 먼저 실행된다는 점에 기대지 않고 `SsmConfig::validate`처럼 `3 * channels`와 `(K - 1) * channels`의 overflow를 검사할 수 있습니다.
- `granite_hybrid_moe`가 `granitemoe`의 필드 reader를 공유할 수 있습니다.
- `lfm2_attention_layers` 문서 주석에 `conv`와 `full_attention` 외의 `layer_types` 항목은 거부된다고 적어야 합니다.

## 부록

### A. 테스트 결과

PR 본문 기준, 머지된 트리에서:

- `cargo test -p mlxcel-xla --profile test-fast --lib emitter`: 461개 통과; `--lib validation`: 19개; `--lib weights`: 55개; `emitter::short_conv_tests`: 12개; `cargo test -p mlxcel-model-spec`: 85개.
- `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests -- -D warnings`와 `--release --features iree`로 같은 명령: 경고 없음. `cargo fmt --all --check`: 깨끗함.
- Nemotron-H, Mamba2(`mamba-tiny`), Jamba 및 등록된 다른 모든 골든: 바이트 단위 동일.
- 실제 IREE(CUDA)에서 `tests/xla_short_conv_single_seq.rs`: 통과.

GB10의 실제 체크포인트, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, release `cuda,xla-iree`, transformers 5.12.1의 HF fp32 오라클로 40개 greedy 토큰, `gpu-lock` 아래 미리 빌드한 바이너리. 게이트 1은 `xla_oracle_check`(token-exact), 게이트 2는 `xla_batch_bench --batch 4 --requests 8 --maxcap 24`(모든 batched 요청이 단일 시퀀스 출력과 같음)입니다.

| 체크포인트 | 게이트 1 | 게이트 2 | `mlxcel generate` | `mlxcel serve` |
|---|---|---|---|---|
| lfm2-350m-8bit | PASS | PASS | 일관됨 | 일관됨, 동시 요청 2개 |
| lfm2-8b-a1b-4bit | PASS | PASS | 일관됨 | 일관됨, 동시 요청 2개 |
| granite-4.0-h-350m-4bit | 프롬프트 3개에서 PASS | PASS | 일관됨 | 일관됨, 동시 요청 2개 |
| granite-4.0-h-tiny-4bit | 프롬프트 2개에서 PASS | PASS | 일관됨 | 일관됨, 동시 요청 2개 |

기본 프롬프트 외의 Granite 프롬프트는 "In computer science, a linked list is"(두 체크포인트)와 "The history of the Roman Empire began"(350m)입니다. `cabc12e7c`에서 main을 머지한 뒤 기본 프롬프트로 두 게이트를 다시 실행해 네 체크포인트 모두 통과했고, `mlxcel generate`는 넷 모두 일관되며, `mlxcel serve`는 lfm2-8b-a1b-4bit와 granite-4.0-h-tiny-4bit에서 동시 chat 요청 두 개에 일관되게 답했습니다.

### B. 이 보고서를 위해 수집한 체크포인트 사실

로컬 safetensors 헤더에서 읽음 (GPU 작업 없음):

| 체크포인트 | `.scales` dtype | `softplus(dt_bias) < 0.001`인 head | 최소 `softplus(dt_bias)` |
|---|---|---|---|
| lfm2-350m-8bit | BF16 (텐서 93개) | 해당 없음 | 해당 없음 |
| lfm2-8b-a1b-4bit | F32 (텐서 155개) | 해당 없음 | 해당 없음 |
| granite-4.0-h-350m-4bit | BF16 | 1344개 중 23개 | 4.2e-7 |
| granite-4.0-h-tiny-4bit | BF16 | 1728개 중 69개 | 4.3e-11 |

PR 본문은 "the LFM2 MLX conversions store them as F32"라고 쓰지만, 로컬 체크포인트 중에서는 LFM2-MoE 변환본만 그렇고, 이는 커밋 `8ffc3855e`의 문구와 일치합니다.
