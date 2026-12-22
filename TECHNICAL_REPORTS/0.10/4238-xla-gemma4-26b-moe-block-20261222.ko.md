# PR #4238 - OpenXLA의 Gemma 4 26B-A4B 병렬 dense + routed MoE block

**날짜**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (#4233을 닫음, epic #4202의 일부)
**언어**: Rust (OpenXLA emitter, MoE routing과 dispatch, config reader와 weight 목록, 공유 spec crate, MLX Gemma 4 모델), MLIR golden
**위험도**: 중간 (공유 MoE block에 선택적 router 입력, 새 router, 새 expert activation이 추가됨. 다른 family는 모두 `None`을 넘기고 golden이 바이트 단위로 동일하며, Gemma 4 26B-A4B는 4-bit bank를 device에 packed 상태로 둔 채 OpenXLA에서 서빙 가능해짐)

## 요약

이 PR 이전에는 OpenXLA Gemma 4 reader가 `enable_moe_block = true`를 거부하고 26B-A4B checkpoint를 MLX backend로 보냈습니다(#4236이 남겨 둔 거부). 26B-A4B layer는 dense GeGLU MLP와 routed GeGLU expert bank를 나란히 실행하고, expert 입력이 아니라 attention 이후의 raw residual로 routing하며, 기존 어떤 family에도 없던 router(raw logit에서 top-k, 선택된 k개에 대한 softmax, expert별 scale)를 씁니다. 이 PR은 Gemma 전용 경로 대신 공유 MoE 구성 요소로 이 block을 만듭니다. 새 `MoeScoring::TopKSoftmax`, `moe_block`의 선택적 `router_in`, 공유 `expert_activation`의 `ExpertAct::GeGlu`, 그리고 decoder layer의 `MoeConfig::parallel_dense`와 `emit_parallel_moe_ffn`입니다.

GB10(IREE CUDA, `--temp 0`)에서 gemma-4-26b-a4b-it-4bit와 gemma-4-26b-a4b-it-qat-4bit는 generate와 serve 모두에서 일관된 텍스트를 생성하고, f16 기본값과 `MLXCEL_XLA_PRECISION=f32`가 같은 텍스트를 냅니다. XLA와 MLX는 한 prompt에서 약 9번째 token, 다른 prompt에서 약 40번째 token에서 갈라지며, 이 차이는 조사하지 않았습니다. 이 branch의 MLX 출력은 main과 바이트 단위로 동일합니다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 OpenXLA family 지원 범위를 MLX backend가 서빙하는 수준으로 넓힙니다. #4236이 layer별 attention 테이블과 dense Gemma 4 디코더(31B, 12B)를 추가하면서 26B-A4B MoE block을 #4233으로 분리했습니다. 공개된 26B-A4B text config는 30 layer, 폭 2816의 디코더이고 `intermediate_size = 2112`, `num_experts = 128`, `top_k_experts = 8`, `moe_intermediate_size = 704`이며 모든 layer가 MoE layer입니다. attention 이후 residual `x`에 대한 FFN은 다음과 같습니다.

```
h1  = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(x)))
h2  = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x)))   routed on x
ffn = post_feedforward_layernorm(h1 + h2)

router(x):
  s   = proj(rms_norm(x) * scale * hidden^-0.5)
  idx = top_k(s, top_k_experts)
  w   = softmax(s[idx]) * per_expert_scale[idx]
```

### 1.2 기존 문제

- **Load 시 거부**: `gemma4_config::gemma4`가 `enable_moe_block = true`에 대해 #4233과 MLX backend를 명시한 오류를 반환했습니다.
- **맞는 router가 없음**: 기존 `MoeScoring` variant는 모든 expert에 대해 softmax(또는 sigmoid)를 먼저 하고 고릅니다. Gemma 4는 raw logit에서 고르고 선택된 k개만 softmax한 뒤 학습된 `[E]` scale을 곱합니다.
- **Router 입력이 expert 입력으로 고정됨**: `moe_block`은 항상 expert에 dispatch하는 정규화된 `hn`을 projection했습니다. Gemma 4는 자체 weightless RMS norm과 `[H]` scale을 거친 `x`로 routing하고, expert는 `pre_feedforward_layernorm_2(x)`를 읽습니다.
- **GeGLU expert가 없음**: `ExpertAct`에는 SwiGLU, relu2, gpt-oss의 clamped SwiGLU만 있었습니다.
- **MoE layer가 dense MLP를 대체함**: `take_layer_weights`와 `weight_specs_q`는 모든 MoE layer에서 `down` / `gate` / `up`을 뺐고, `emit_ffn_body`에는 둘을 함께 실행하는 분기가 없었습니다.
- **MoE tensor가 prefix를 가정함**: weight 이름을 `{p}{weight_prefix}.{...}`로 만들었지만, Gemma 4의 `router.proj`와 `experts.switch_glu.*`는 layer 바로 아래에 있습니다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| `moe_block`에 router 입력이 생기면서 다른 MoE family의 graph가 바뀜 | 높음 | 낮음 (다른 호출자는 모두 `None`을 넘겨 기존 `linear_seq(hn, router)` 분기를 탐. `emit_all_reproduces_registered_goldens`가 golden 재생성 없이 통과) |
| emit된 인자 순서가 weight 목록과 어긋남 | 높음 | 낮음 (review가 tiny decode graph의 모든 `params[...]`를 `weight_specs_q`와 짝지음: f32 bank 47/47, packed bank 59/59) |
| OpenXLA와 MLX가 다른 Gemma 4 MoE 필드나 tensor 이름을 읽음 | 높음 | 낮음 (둘 다 `mlxcel_model_spec::gemma4_moe`를 읽음) |
| f32 expert bank가 메모리에 들어가지 않음 | 높음 | 회피됨 (affine bank는 packed로 유지. 4-bit checkpoint의 f32 bank는 약 91 GB: 30 x 128 x 3 x 704 x 2816 x 4 bytes) |
| routed expert 선택이 뒤바뀌어 작은 수치 차이를 증폭함 | 중간 | 미확인 (5절: XLA와 MLX가 시퀀스 중간에서 갈라짐, 조사 안 함) |

## 2. 기술 검토

### 2.1 보안

`config.json`과 safetensors는 신뢰할 수 없는 입력으로 다뤘습니다. 구현 review와 보안 및 성능 review 모두 CRITICAL이나 HIGH 문제를 찾지 못해 코드 변경은 없었습니다. 남은 항목은 8절에 있습니다. MEDIUM 두 건은 모두 이 PR 이전부터 있었거나 모든 MoE family가 공유하는 문제입니다.

| 발견 사항 | 심각도 | 상태 |
|---|---|---|
| MLX `validate_text_config`는 세 MoE 필드의 존재만 확인하고 범위는 확인하지 않음. `top_k_experts`가 0이거나 `num_experts`보다 크거나 `moe_intermediate_size`가 0이어도 `Router`까지 도달함(`gemma4.rs`가 `top_k_experts as i32`로 cast). PR 이전과 동작이 같고, XLA reader는 `check_counts`로 범위를 확인함 | MEDIUM | 미해결 |
| `check_counts`에 상한이 없음. `topk_onehots`는 `top_k`번의 argmax를 graph에 펼치므로, 매우 큰 `top_k_experts`와 `num_experts`는 weight를 읽기 전에 emitter를 멈추게 하거나 메모리를 소진시킴. 모든 MoE family 공통 | MEDIUM | 미해결 |

XLA reader는 잘못된 필드를 이름으로 거부합니다. `top_k_experts` 누락, `top_k_experts`가 0이거나 129(expert 128개 초과), `moe_intermediate_size`가 0인 경우가 각각 거부됩니다(`malformed_moe_fields_are_refused_by_name`).

### 2.2 성능

처리량은 측정하지 않았고, 이 PR은 성능 작업을 하지 않습니다. 알려진 비용은 다음과 같습니다.

- packed bank의 prefill은 routing된 expert만이 아니라 모든 expert chunk를 계산합니다.
- dense MLP와 routed bank가 모든 layer에서 실행되는 것은 모델 설계이며 emitter의 비용이 아닙니다.

packed affine bank는 device에 그대로 남으므로(`Config::packed_expert_bank`) 상주 weight 메모리는 4-bit 크기입니다. `router.proj`는 `WeightSpec::Whole`이고 공유 tensor별 dequant plan을 거치며, QAT export의 8-bit `router.proj`와 `mlp.*` override가 이 경로로 load됩니다.

### 2.3 호환성 및 의존성

- **Breaking change**: 유효한 config에서는 없음. `enable_moe_block = true`이지만 expert 필드가 없는 Gemma 4 config(flag만 켠 31B config)는 여전히 거부되며, 이제 사유는 `num_experts` 누락입니다.
- **MLX 동작**: 변화 없음. `src/models/gemma4.rs`는 router, expert, norm 이름을 `gemma4_moe`에서 가져오고 `validate_text_config`에서 `Gemma4Moe::from_fields`를 호출합니다. 64-token prompt 두 개에 대한 greedy 출력이 main으로 빌드한 binary와 이 branch에서 바이트 단위로 같습니다.
- **다른 OpenXLA family**: 모든 `MoeConfig` literal에 `parallel_dense: false`가 추가되고, Gemma 4 경로 밖의 모든 `moe_block` 호출자는 `router_in = None`을 넘기며, golden은 변하지 않습니다.
- **문서**: mlxcel-xla README의 Gemma 4 절이 이 block을 설명하고, `docs/supported-models.md`가 OpenXLA의 26B-A4B(와 QAT export)를 나열합니다.
- **새 의존성**: 없음.

### 2.4 코드 품질

- Gemma 전용 expert 경로가 없습니다. routing, dispatch, activation은 공유 함수이고 각각 arm이 하나씩 늘었습니다.
- `emit_mlp_body`는 `emit_mlp_core`(MLP의 `down` 출력)와 `post_feedforward_layernorm`을 적용하는 wrapper로 나뉘어, 병렬 분기가 그 norm 없이 MLP를 재사용합니다.
- `MoeTensorNames` literal은 `..MoeTensorNames::SWITCH_MLP`를 spread하므로, struct에 다음 필드가 추가되어도 모든 family reader를 고칠 필요가 없습니다.
- 추가된 테스트: `gemma4_config_tests.rs`의 3개(26B-A4B config 읽기, weight 목록 이름, 잘못된 필드), spec crate `gemma4_moe` 모듈의 4개, `gemma4-moe-tiny` decode와 prefill golden. 기존 기대값 하나가 바뀌었습니다(4.7절).

## 3. 기술적 선택과 그 이유

### 3.1 공유 MoE 구성 요소로 block을 조립

**컨텍스트:** Gemma 4는 router, router 입력, activation, 병렬 dense 분기에서 기존 family와 다르지만, dispatch(masked-dense, packed decode, packed prefill), top-k primitive, bank 레이아웃은 다른 family가 이미 쓰는 것과 같습니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 별도 모듈의 Gemma 4 expert 경로 | 공유 코드 변경 없음 | #3585의 packed bank, CUDA top-k 정확성 수정과 계속 맞춰야 하는 두 번째 dispatch |
| **선택: 공유 요소마다 arm 하나 추가(`MoeScoring::TopKSoftmax`, `ExpertAct::GeGlu`, `router_in`, `parallel_dense`)** | 모든 dispatch가 하나의 `expert_activation`에서 GeGLU를 얻음. router는 expert 32개 이상에서 CUDA 정확성이 보장되는 `topk_onehots`를 재사용 | 공유 signature가 바뀌어 모든 호출자를 고침(전부 `None` / `false`) |

**이유:** 이 특성(scale된 router 입력, top-k 후 softmax, GeGLU expert, bank 옆의 dense 분기) 중 하나라도 가진 이후 family는 설정만으로 그것을 얻습니다.

### 3.2 두 번째 block 대신 선택적 router 입력

**컨텍스트:** router는 `x`를 읽고, expert는 `pre_feedforward_layernorm_2(x)`를 읽습니다.

**선택:** `moe_block(..., hn, router_in: Option<&Val>, ...)`. `router_in`이 `None`이고 layer에 `router_scale`이 없으면 router는 이전과 정확히 같은 `linear_seq(dot_operand(hn), router)`이므로 다른 graph는 바뀌지 않습니다. 그렇지 않으면 `router_input`이 `last_axis_rms_norm(x, scale * hidden^-0.5)`를 계산합니다. MLX가 하나의 `fast_rms_norm` weight로 합치듯, scale과 제곱근을 하나의 weight로 합친 weightless RMS norm입니다.

### 3.3 Raw logit에서 top-k, 선택된 값에 softmax

`topk_softmax_route`는 `[N, E]` logit에 `topk_onehots`를 적용하고, 선택된 k개 값을 모은 뒤, 첫 선택값(행의 최댓값)을 안정화 shift로 써서 softmax합니다. `per_expert_scale`이 있으면 `[E]` scale을 `[N, E]`로 broadcast하고 같은 one-hot으로 모읍니다. 선택값에 대한 softmax의 합이 이미 1이므로 `norm_topk_prob`은 `false`, `routed_scaling_factor`는 1.0입니다. 정확히 같은 값은 낮은 index로 결정되며, 다른 곳의 `topk_onehots`와 같습니다. review가 이 계산을 MLX `Router::forward`(`argpartition` 후 `softmax(take_along_axis(...))`)와 대조했습니다.

### 3.4 `MoeConfig` flag로 표현한 병렬 dense

**컨텍스트:** 이전에는 MoE layer가 dense MLP를 대체했습니다.

**선택:** `MoeConfig::parallel_dense`와 `Config::is_parallel_moe_layer`, 그리고 `layer_has_ffn(li) && (!is_moe_layer(li) || is_parallel_moe_layer(li))`인 `Config::layer_has_dense_mlp(li)`. `take_layer_weights`와 `weight_specs_q`가 `has_ffn && !moe_layer` 대신 `layer_has_dense_mlp`를 쓰므로, "이 layer가 MLP weight를 받는가"를 정하는 predicate가 emitter와 loader에서 하나의 함수입니다. `emit_ffn_body`는 이제 residual `x`를 받고, 병렬 layer는 모든 `AttnLayout` rank(`Single`, `Ragged`, `Prefill`)에서 동작하는 `emit_parallel_moe_ffn`으로 갑니다. #4236의 layer scalar와 residual 처리는 decoder layer에 그대로 있습니다.

### 3.5 Gemma 4 이름을 `SWITCH_MLP` 기본값에서 제외

`MoeTensorNames`에 `router_input_scale`, `per_expert_scale`, `parallel_norms`가 추가됩니다. 첫 commit(`56dec8766`)은 `SWITCH_MLP`가 Gemma 4 이름을 기본값으로 갖게 했고, review는 이후 `TopKSoftmax { scaled_input }` family가 그 이름을 조용히 물려받는다고 지적했습니다. 두 번째 commit(`605b63b1b`)이 `SWITCH_MLP`의 세 필드를 비우고 이름을 Gemma 4 reader의 literal로 옮겼습니다. 따라서 이 review 항목은 branch에서 해결되었습니다.

### 3.6 Spec crate의 필드 읽기

`mlxcel_model_spec::gemma4_moe`는 tensor stem(`router`, `router.proj`, `router.scale`, `router.per_expert_scale`, `experts`, `switch_glu`, `experts.switch_glu`, 추가 norm 세 개)과 `Gemma4Moe::from_fields` / `from_text_config`를 가지며, `enable_moe_block`이 없으면 `None`, 아니면 처음 빠진 필드를 명시한 오류를 반환합니다. MLX `src/models/gemma4.rs`와 XLA reader `moe_families::gemma4_parallel_moe`가 같은 사본을 읽으며, #4236의 `gemma4_layout` 선례를 따릅니다. 범위 확인은 reader 몫입니다(XLA는 `check_counts`). MLX는 범위를 확인하지 않습니다(2.1절).

## 4. 구현 세부사항

```
config.json (gemma4 wrapper) -> text_config (gemma4_text, enable_moe_block)
  -> gemma4_config::gemma4
       -> moe_families::gemma4_parallel_moe  <- mlxcel_model_spec::gemma4_moe (src/models/gemma4.rs도 읽음)
       -> DenseSettings::moe -> Config::moe (model_type match의 `_ => family_moe` arm)
  -> weights::weight_specs_q: dense mlp.*, router.proj, router.scale, router.per_expert_scale,
     experts.switch_glu.{gate,up,down}_proj, 그 다음 병렬 norm 세 개
  -> emitter/model.rs emit_transformer_layer
       -> emit_ffn_body(x1, hn2) -> emit_parallel_moe_ffn
            -> emit_mlp_core(hn2)                       -> post_feedforward_layernorm_1
            -> pre_feedforward_layernorm_2(x1) -> emit_moe_rows(router_in = x1)
                 -> moe_block -> router_input -> TopKSoftmax route -> GeGLU dispatch
                                                        -> post_feedforward_layernorm_2
            -> 합 -> post_feedforward_layernorm
```

### 4.1 Routing (`emitter/moe_routing.rs`, `emitter/config.rs`)

`MoeScoring::TopKSoftmax { scaled_input, per_expert_scale }`는 `topk_softmax_route`로 갑니다(3.3절). flag가 켜져 있으면 `take_moe_weights`가 router 바로 뒤에 `moe_router_scale` `[H]`와 `moe_per_expert_scale` `[E]`를 선언하고, `weight_specs_q`도 같은 위치에 `router.scale`과 `router.per_expert_scale`을 나열합니다.

### 4.2 Router 입력 (`emitter/moe.rs`)

`moe_block`에 `router_in: Option<&Val>`이 추가되고, `MoeLayerW`에 `router_scale`, `per_expert_scale`, `parallel_norms`(`Option<[Val; 3]>`)가 추가됩니다. 단일 token decode 레이아웃에서 `emit_moe_rows`는 `hn`과 함께 `router_in`도 `[1, H]`로 reshape합니다. `emit_decode_batched_impl`(대체된 uniform batched decode)과 `emit_moe_probe`는 `None`을 넘깁니다.

### 4.3 Expert activation

`ExpertAct::GeGlu`는 `expert_activation`에서 `gelu_tanh(gate) * up`을 계산합니다. masked-dense, packed decode, packed prefill dispatch와 shared expert가 모두 이 함수 하나를 호출합니다. dense MLP의 `gelu_tanh`를 재사용하며, 이 함수는 `pub(super)`가 되었습니다. `has_gate()`가 true이므로 bank는 gate, up, down으로 읽힙니다.

### 4.4 병렬 block (`emitter/model.rs`)

3.4절에서 설명했습니다. 추가 norm 세 개는 MoE 인자 중 마지막에 선언되고(`moe_post_dense_ln`, `moe_pre_experts_ln`, `moe_post_experts_ln`) MoE weight 중 마지막에 나열되며, layer prefix 아래 `{p}{norm}.weight`로 읽힙니다.

### 4.5 Weight와 빈 prefix (`weights.rs`)

`weight_specs_q`는 MoE prefix를 한 번 계산합니다. `weight_prefix`가 비어 있으면 `p`, 아니면 `{p}{weight_prefix}.`입니다. 이후 모든 MoE 이름은 `{mp}{stem}`이므로 Gemma 4는 `layers.N.router.proj.weight`와 `layers.N.experts.switch_glu.*`로 풀리고 다른 family의 이름은 변하지 않습니다. `recurrent_checkpoint.rs`는 이 규칙으로 옮기지 않았고 여전히 `{p}{weight_prefix}.`를 만듭니다(8절).

### 4.6 Fixture (`assets/gemma4-moe-tiny/`)

sliding layer 하나와 full K=V layer 하나로 된 2-layer toy(hidden 64, expert 4개, top-2, expert 폭 32, group size 32의 4-bit affine)이며 `decode.mlir`과 `prefill.mlir`을 가집니다. 실제 checkpoint가 쓰는 dispatch인 `packed_experts: true`로 `MOE_FAMILY_FIXTURES`와 `REGISTERED`에 등록됩니다. `freeze_moe_family_goldens`는 이제 emit 전에 각 fixture의 config를 parse하고 `packed_experts` flag를 설정합니다. 다른 family fixture 6개는 flag가 꺼져 있고 golden이 바뀌지 않았습니다.

### 4.7 바뀐 기대값

`gemma4_config::tests::layouts_not_served_yet_are_refused_by_name`: `enable_moe_block = true` 사례는 expert 필드가 없는 31B config를 씁니다. 여전히 거부되지만 새 reader가 거부하므로, assertion이 `err.contains("MLX backend")`에서 `err.contains("num_experts")`로 바뀌었습니다. 이 테스트는 이 issue가 없애는 동작(일괄 거부)을 검증했으므로 기대값도 함께 바뀌어야 했고, 이 사례는 여전히 불완전한 MoE config가 이름으로 거부됨을 보여 줍니다.

## 5. 검증

PR 본문에 보고된 내용이며, GB10, IREE CUDA, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`입니다.

| Checkpoint / 확인 | 결과 |
|---|---|
| gemma-4-26b-a4b-it-4bit, generate, 프랑스 수도를 묻는 짧은 질문 | "The capital of France is Paris.", 7 token 후 end-of-turn에서 정지 |
| gemma-4-26b-a4b-it-4bit, "Write a short paragraph about the history of Paris." (64 token) | 일관된 출력. f16 기본값과 `MLXCEL_XLA_PRECISION=f32`가 같은 텍스트 |
| gemma-4-26b-a4b-it-4bit, serve | 짧은 prompt에 `finish_reason: stop`. "List three benefits of regular exercise."는 XLA generate와 같은 텍스트 |
| gemma-4-26b-a4b-it-qat-4bit (8-bit `mlp.*`와 `router.proj` override) | 공유 descriptor로 load되고 같은 방식으로 응답 |
| 변경 전후 MLX backend | 64-token prompt 두 개의 greedy 출력이 바이트 단위로 동일(main 빌드 binary 대 이 branch) |

**XLA 대 MLX.** 이 host에는 HF oracle 환경이 없어 `scripts/xla/validate_arch.sh --device cuda`를 실행하지 않았고, MLX backend를 독립 기준으로 썼습니다. 운동 prompt에서 둘은 약 40 token까지 일치하다가 MLX는 "high blood pressure", XLA는 "many types of cancer"를 씁니다. Paris prompt에서는 약 9번째 token에서 갈라집니다("evolving from" 대 "beginning as"). XLA f16과 f32가 서로 일치하므로 차이는 MLX bf16 쪽에 있거나 near-tie이며, routed expert 선택이 바뀌면 어느 쪽이든 증폭됩니다. logit이나 후보 집합 비교는 하지 않았으므로 near-tie인지 routing 차이인지는 확정되지 않았습니다.

보고된 단위, golden, lint 실행: `cargo test -p mlxcel-xla --profile test-fast --lib` 762개 통과(`emit_all_reproduces_registered_goldens`와 `registered_fixtures_are_byte_exact` 포함, 다른 golden 재생성 없음), `cargo test -p mlxcel-model-spec --profile test-fast` 100개 통과, `validate_arch.sh --model models/gemma-4-26b-a4b-it-4bit --structural-only` PASS, clippy `-D warnings`를 `mlxcel-xla`와 `mlxcel-model-spec`(lib와 tests), `mlxcel --lib --features cuda`, `mlxcel-xla --release --features iree`에서 통과.

## 6. 학습 포인트

- **기존 식으로 기본 처리되는 `Option` 인자는 golden을 회귀 테스트로 유지시킵니다.** `router_in = None`이고 `router_scale`이 없으면 PR 이전과 정확히 같은 분기를 타므로, 다른 등록 fixture의 golden이 바이트 단위로 같다는 것이 공유 변경이 그 family들을 움직이지 않았다는 증거가 됩니다.
- **"이 layer가 dense MLP weight를 받는가"는 predicate 하나로.** emitter의 인자 선언과 loader의 weight 목록이 모두 `layer_has_dense_mlp`를 쓰면 인자 순서 버그의 한 부류가 사라집니다. review의 47 / 59 parameter 짝짓기가 tiny fixture에서 이를 확인했습니다.
- **범용 기본값에 한 family의 이름을 넣지 않습니다.** `SWITCH_MLP`의 기본값이 비어 있으면, router scale을 요구하는 새 family는 Gemma 4의 tensor를 조용히 읽는 대신 tensor를 찾지 못해 실패합니다.
- **XLA precision 간 일치는 차이의 위치를 알려 줄 뿐 해소하지 않습니다.** f16과 f32가 같으므로 MLX와의 중간 갈라짐 원인에서 XLA precision은 배제되지만, near-tie인지 routing flip인지는 갈라지는 지점의 logit margin 확인으로만 정해집니다.

## 7. 변경 요약

| 영역 | 파일 | 변경 |
|---|---|---|
| Routing과 block | `emitter/moe_routing.rs`, `emitter/moe.rs`, `emitter/config.rs` | `MoeScoring::TopKSoftmax`, `ExpertAct::GeGlu`, `MoeConfig::parallel_dense`, `router_in`, `router_input`, `is_parallel_moe_layer`, `layer_has_dense_mlp` |
| Decoder layer | `emitter/model.rs`, `emitter/model_plamo2.rs` | `emit_ffn_body`가 residual을 받음. `emit_moe_rows`, `emit_parallel_moe_ffn`, `emit_mlp_core` 분리. 병렬 layer에서 dense MLP weight 유지. router scale과 norm 선언 |
| Family reader | `emitter/moe_families.rs`, `emitter/gemma4_config.rs`, `emitter/dense_family.rs`, `jamba_config.rs`, `kimi_linear_config.rs`, `nemotron_h_config.rs`, `qwen3_next_config.rs`, `moe_families_hybrid.rs`, `emitter/mod.rs` | `gemma4_parallel_moe`, `DenseSettings::moe`, 새 `MoeTensorNames` 필드, `..SWITCH_MLP` spread, 나머지는 모두 `parallel_dense: false` |
| Weight | `weights.rs`, `emitter/recurrent_checkpoint.rs` | 빈 prefix MoE 이름, router scale, 병렬 norm, GeGLU bank |
| Spec crate | `mlxcel-model-spec/src/gemma4_moe.rs`, `lib.rs` | 두 backend가 공유하는 필드 읽기와 tensor 이름, 테스트 4개 |
| MLX | `src/models/gemma4.rs` | `gemma4_moe`의 이름 사용, `validate_text_config`에서 `Gemma4Moe::from_fields` |
| Fixture와 테스트 | `assets/gemma4-moe-tiny/*`, `validation.rs`, `validation_moe_families.rs`, `gemma4_config_tests.rs`, `moe_packed_tests.rs` | packed decode와 prefill golden, freeze가 `packed_experts`를 따름, reader 테스트 3개 추가, 기대값 하나 변경 |
| 문서 | `mlxcel-xla/README.md`, `docs/supported-models.md` | OpenXLA에 26B-A4B와 QAT export 등재 |

28개 파일, +2566 / -93 (추가 중 1665줄은 MLIR golden 두 개).

| Hash | 유형 | 메시지 |
|------|------|--------|
| `56dec8766` | feat | feat(xla): Gemma 4 26B-A4B parallel dense and routed MoE block |
| `605b63b1b` | refactor | refactor(xla): keep Gemma 4 names out of the switch_mlp defaults |

## 8. 후속 조치

- **XLA 대 MLX 갈라짐** (MEDIUM, review): Paris prompt의 9번째 token과 운동 prompt의 40번째 token에서 logit margin이나 후보 집합을 비교해 near-tie와 routing flip을 구분합니다. HF oracle이 있는 host에서 `validate_arch.sh --device cuda`를 실행하면 이 PR이 실행하지 못한 acceptance criterion도 닫힙니다.
- **Masked-dense GeGLU와 `TopKSoftmax` 커버리지** (LOW): tiny fixture는 packed bank만 다룹니다. masked-dense `ExpertAct::GeGlu` 경로와 router에는 golden도 수치 단위 테스트도 없습니다.
- **MLX 범위 확인** (MEDIUM, PR 이전부터): `check_counts`를 `Gemma4Moe`로 옮겨 두 backend가 범위를 벗어난 count를 같은 방식으로 거부하게 합니다.
- **`check_counts` 상한** (MEDIUM, 모든 MoE family): `topk_onehots`가 graph를 펼치기 전에 `num_experts`와 `top_k_experts`를 제한합니다.
- **Uniform batched decode가 `parallel_dense`를 무시함** (LOW): `emit_decode_batched_impl`은 `router_in = None`을 넘기고 dense 분기가 없습니다. Gemma 4가 여기 도달하지 않는 것은 `layer_attn_table` 거부가 먼저 실행되기 때문입니다. 그 검사 옆에 `parallel_dense` 거부를 두면 순서가 바뀌어도 안전합니다.
- **`recurrent_checkpoint.rs`의 prefix 결합** (LOW): 여전히 `{p}{weight_prefix}.`를 만들어 빈 prefix에서 `..`가 됩니다. 현재 사용자는 Nemotron-H뿐입니다.
- **`emit_moe_probe`가 `hn`으로 routing** (LOW): Gemma 4 probe는 인자 schema만 확인하고 raw residual에 대한 routing은 확인하지 않습니다.
- **성능**: packed prefill은 모든 expert chunk를 계산하며 측정은 하지 않았습니다. epic의 성능 단계로 미룹니다.
- Branch에서 해결됨: `SWITCH_MLP` 기본값의 Gemma 4 이름(`605b63b1b`, 3.5절).
