# PR #4232 - OpenXLA 백엔드의 gpt-oss 지원: attention sink, bias가 있는 clamped SwiGLU expert, mxfp4

**날짜**: 2026-12-22
**상태**: 후속 작업 필요, 머지 전에 기록한 보고서 (#4198 종료, epic #4202의 일부)
**언어**: Rust (OpenXLA emitter의 attention 코어, MoE FFN과 packed bank, config reader, weight spec, IREE loader, 공유 spec crate, MLX gpt-oss 모델), Python (HF oracle 스크립트), MLIR golden
**위험도**: 중간 (모든 attention과 MoE 그래프가 지나가는 공유 emitter 조각 두 개를 추가함. 다른 family의 golden은 바이트 단위로 같지만, 전체 모델 검사는 응답 일관성 확인뿐이고, mxfp4 bank는 로드 시 f32로 역양자화됨)

## 요약

OpenXLA 백엔드는 gpt-oss(`gpt_oss`)를 이름으로 거부했습니다. emitter에 없는 두 가지가 필요했기 때문입니다. softmax에 들어가는 head별 학습된 attention sink, 그리고 router와 모든 expert projection에 bias가 붙는, clamp와 alpha 스케일이 적용된 SwiGLU expert 활성화입니다. 이 PR은 둘을 공유 조각(`Config::attn_sinks`, `ExpertAct::ClampedSwiGlu`, `MoeConfig::expert_bias`)으로 추가하고, gpt-oss 상수를 새 spec crate 모듈로 옮겨 MLX 모델도 같은 값을 읽게 하며, config를 이 조각들에 매핑하는 reader를 추가합니다. gpt-oss-20b-mxfp4의 4-layer truncation은 HF fp32 oracle과 token-exact이고 `serve`에서도 reference-exact이며, 128-token sliding window를 넘는 218-token 프롬프트도 포함합니다. 전체 gpt-oss-20b-mxfp4와 gpt-oss-120b-4bit 체크포인트는 `generate`와 `serve`에서 일관된 출력을 냅니다. 보안 점검에서 HIGH 하나가 나왔습니다. mxfp4 bank 로드가 #4222의 호스트 메모리 가드를 건너뛰어 OOM으로 죽을 수 있었습니다. 이제 f32 bank가 `MemTotal`을 넘으면 이름을 밝혀 거부합니다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 OpenXLA 모델 family 지원 범위를 추적합니다. #4222(#4196 종료)가 MoE family reader와 로드 시 역양자화 fallback의 호스트 메모리 가드를 추가했고, #4216이 혼합 양자화를 위한 tensor별 QuantPlan을 추가했습니다. YaRN은 #4195에서 왔습니다. 그 뒤로 막힌 이유가 배관이 아니라 수식인 MoE family는 gpt-oss만 남았습니다. 거부 메시지도 그렇게 적고 있었습니다: "gpt-oss uses attention sinks and a clamped, alpha-scaled gated-SwiGLU expert activation, neither in the shared attention core nor the MoE FFN primitive yet (#4198)".

### 1.2 gpt-oss에 필요한 것

- **Attention sink.** 각 attention layer에 query head마다 logit 하나인 `self_attn.sinks` `[n_q]`가 있습니다. HF는 이것을 score 행렬의 추가 열로 이어 붙여 softmax한 뒤 value 곱 전에 그 열을 버립니다. 따라서 sink는 분모만 키웁니다.
- **Clamped SwiGLU.** `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`, 출력 `(g * sigmoid(alpha * g)) * (u + 1)`. `alpha = 1.702`, `limit = swiglu_limit`(기본 7.0).
- **Bias.** router에 bias `[E]`가 있고, 모든 expert에 gate, up, down bias(`[E, I]`, `[E, I]`, `[E, H]`)가 있습니다. attention에는 q/k/v와 o_proj bias(`attention_bias`)가 있습니다.
- **번갈아 나오는 attention.** `layer_types`가 `sliding_attention`과 `full_attention`을 나열하며, 공개 체크포인트는 sliding부터 번갈아 나옵니다.
- **mxfp4 expert.** gpt-oss-20b는 affine인 attention, router, embedding 옆에 mxfp4 expert를 담고 있습니다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 세 score layout 중 하나에서 sink의 head 매핑이 틀림 | 높음 (그럴듯하지만 틀린 텍스트) | 중간 (layout별 손계산 테스트, truncation에서 oracle gate) |
| 공유 활성화 리팩터가 다른 family의 그래프를 바꿈 | 높음 | 낮음 (다른 모든 golden이 바이트 단위로 같음) |
| 공유 장비에서 mxfp4 bank 역양자화가 호스트 메모리를 소진 | 높음 | 수정 전에는 높음 (HIGH 지적) |
| config 값이 그래프에 들어가는 f32로 좁혀지며 잘못된 값이 됨 | 중간 | 낮음 (LOW 지적, 수정됨) |

## 2. 기술 검토

### 2.1 보안

| 이슈 | 심각도 | 상태 |
|------|--------|------|
| mxfp4 bank 로드가 #4222 호스트 메모리 가드를 건너뜀 | High | 수정 (`af38dbd5e`) |
| `swiglu_limit`을 f64로 검사하고 f32로 넣음 | Low | 수정 (`740ff2c49`, `af38dbd5e`) |
| stacked가 아닌 bank에 붙은 expert bias가 로드 시 panic | Low | 수정 (`8164c1da3`, config를 읽을 때 거부) |
| head / kv-head 나눗셈 가능 여부를 검사하지 않음 | Low | 미해결, main에 원래 있던 문제 (8절) |
| `prefill_chunk_experts` 바이트 추정이 overflow 가능 | Low | 미해결, main에 원래 있던 문제 (8절) |

**HIGH: mxfp4 bank가 호스트 메모리 가드를 우회함.** #4222는 `refuse_unfittable_dequant`를 `resolve_packed_experts`의 packed 경로 안에 두었습니다. 최상위 양자화 mode가 affine이 아닌 MoE 체크포인트는 그 경로를 타지 않습니다. packed bank는 affine 공식만 계산하므로 `supports_packed_experts`가 false이고 함수가 일찍 반환했습니다. 그 뒤 bank 전체가 크기 검사 없이 f32로 역양자화되었습니다. gpt-oss-20b는 이 방식으로 약 71.2 GiB가 필요하고, gpt-oss-120b mxfp4 export는 약 458 GB가 필요해 OOM으로 죽으며, 공유 호스트라면 다른 작업까지 함께 죽일 수 있었습니다. 이제 `resolve_packed_experts`는 weight를 하나도 읽기 전에, `MLXCEL_XLA_PACKED_EXPERTS` 값과 상관없이 이런 config를 먼저 검사합니다. `refuse_unfittable_non_affine_bank`가 `Config::dequantized_expert_bank_bytes()`(#4222의 saturating `u128`)를 `/proc/meminfo`의 `MemTotal`과 비교합니다. 오류 메시지는 양자화 mode를 밝히고, packed bank는 affine 공식만 계산한다고 말하고, 필요한 GiB와 호스트 GiB를 보여 주고, MLX 백엔드를 안내합니다. 호스트 크기를 모르면 affine 경로처럼 그대로 로드합니다. 테스트 `an_unfittable_mxfp4_bank_is_refused_by_name`은 실제 20b 형상(24 layer, 32 expert, 2880 x 2880 projection 3개)을 씁니다. 64 GiB에서는 거부, 121 GiB와 호스트 크기를 모를 때는 로드됩니다.

**LOW: `swiglu_limit`을 f32로 검사함.** limit은 JSON f64이지만 그래프에는 f32 상수로 들어갑니다. 처음 검사(f64에 대한 `is_finite() && > 0`)는 f32 범위를 넘는 값을 무한대 clamp로 만들었고, `1e-50` 같은 아주 작은 값은 0으로 underflow되어 모든 expert를 0으로 만들었습니다. 이제 reader는 먼저 좁힌 뒤 `limit_f32.is_finite() && limit_f32 > 0.0`을 검사합니다. 두 경우 모두 `gpt_oss_tests`에 있습니다.

### 2.2 성능

처리량 주장은 없습니다. GB10 실행은 정확성 확인용입니다. PR이 밝힌 구조적 비용은 두 가지입니다.

- **로드 시 mxfp4 역양자화.** 20b bank가 메모리에서 약 71 GiB의 f32가 됩니다. affine인 120b-4bit bank는 packed로 남습니다.
- **Masked-dense dispatch.** 역양자화된 bank는 masked-dense MoE 경로를 타며, 토큰마다 32개 expert를 모두 계산한 뒤 top-k weight로 합칩니다. packed decode는 선택된 expert만 계산하지만, packed bank는 affine 체크포인트가 필요합니다.

sink softmax는 행마다 `maximum`, `subtract`, `exponential`, `add`를 하나씩 더할 뿐, 추가 열을 만들지 않습니다.

### 2.3 호환성 및 의존성

- **호환성 깨짐**: 없음. `attn_sinks`와 `expert_bias`의 기본값은 `false`이므로 다른 모든 family는 같은 그래프를 냅니다. 다른 family의 golden은 바이트 단위로 같습니다.
- **새 의존성**: 없음. `mlxcel-model-spec`에 `gpt_oss` 모듈이 생깁니다.
- **MLX 백엔드**: `src/models/gpt_oss.rs`와 `gpt_oss_common.rs`가 이제 `SWIGLU_ALPHA`, `DEFAULT_SWIGLU_LIMIT`, 기본 layer 스케줄을 spec crate에서 읽습니다. 값은 이전과 같으므로(1.702, 7.0, sliding부터 번갈아) MLX 출력은 바뀌지 않습니다.
- **Uniform batched decode**: `emit_decode_batched_with`는 자체 attention을 유지하고 sink config를 이름으로 거부하며 ragged decode를 안내합니다. 이 decode는 대체된 경로라 확장하지 않았습니다.
- **정지 토큰**: 두 전체 모델 모두 `<|end|>`에서는 생성이 멈추지 않고 `<|return|>`에서 멈춥니다. gpt-oss의 harmony 형식이 의도한 동작입니다.

### 2.4 코드 품질

- **테스트**: `emitter::gpt_oss_tests`(9개)가 reader의 필드와 기본값, 거부(지원하지 않는 스케줄, 잘못된 `layer_types` 길이, 모르는 kind, `1e-50`을 포함한 잘못된 `swiglu_limit`, expert 수보다 큰 top-k, 0인 window, uniform batched decode), 인자 순서대로의 weight 이름, 모든 그래프 종류의 sink와 bias 인자, packed bank의 bias gather와 slice, sink softmax(ragged와 prefill layout의 head별 sink)와 clamped SwiGLU의 손계산 값을 다룹니다. 테스트 전용 f32 evaluator(`emitter/hlo_eval_tests.rs`)가 emit된 op을 구체적인 입력으로 실행하므로, 손계산 값은 재구현이 아니라 그래프 자체를 검사합니다. `mlxcel-model-spec`에는 `gpt_oss` 테스트 4개가 추가됩니다. `moe_compile_tests`는 gpt-oss fixture 둘을 포함한 MoE fixture 9개를 모두 IREE로 컴파일합니다.
- **Fixture**: `assets/gpt-oss-tiny`(sliding/full layer, YaRN, bias, untied)는 golden 네 개와 함께 바이트 단위 검증 세트에 들어갑니다. `assets/gpt-oss-packed-tiny`(같은 모델, affine 4-bit bank)는 bias가 있는 packed decode와 prefill을 위해 컴파일 sweep에 들어갑니다.
- **기대값 변경**: 이 이슈가 없애는 거부를 확인하던 테스트 두 개에서 gpt-oss 행만 지웠습니다. `from_json_defers_unsupported_moe_families`의 `("gpt_oss", "attention sinks")`, 그리고 `refused_moe_configs_fail_fast_by_name`의 `gpt_oss` / `#4198` 행입니다.
- **기술 부채**: 줄었습니다. expert 활성화 사본 세 개(masked-dense, packed, shared expert)가 하나가 되었습니다.

## 3. 기술적 선택과 그 이유

### 3.1 세 score layout을 다루는 하나의 sink helper

**맥락:** 공유 attention 코어에는 score layout이 세 가지 있습니다. single-token decode `[n_q, S]`, ragged decode `[B, n_q, S]`, prefill `[n_kv, Lp, g, Lp]`(KV head별로 묶임).

**검토한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| sink 열을 이어 붙이고 softmax 후 잘라냄 (HF 방식) | 레퍼런스와 글자 그대로 같음 | 모든 layout에서 추가 열을 만들고 잘라야 함. prefill의 묶인 layout은 별도의 concat 축이 필요 |
| **선택: `m = max(max_k s_k, sink)`로 `attn_softmax_with_sinks`를 계산하고 분모에 `exp(sink - m)`을 더함** | 같은 수식, 추가 열 없음. 모든 그래프 종류에 helper 하나(`attention_probs`) | head 매핑을 layout마다 적어야 함 |

**이유:** `p = exp(s - m) / (sum exp(s - m) + exp(sink - m))`는 정확히 `softmax([s, sink])[..., :-1]`이고, sink까지 포함해 max를 잡으면 sink가 큰 경우에도 안정적입니다. `AttnLayout::sink_logits`는 query head `h = kv * g + j`를 각 layout에 매핑합니다. single은 그대로, ragged는 batch 축으로 broadcast, prefill은 `[n_kv, g]`로 reshape한 뒤 query 위치 축으로 broadcast합니다. layout별 손계산 테스트는 head마다 다른 sink를 써서 매핑이 틀리면 실패합니다.

### 3.2 모든 dispatch에 하나의 expert 활성화

**맥락:** masked-dense bank, packed decode, packed prefill, shared expert가 각자 `ExpertAct`에 대한 `match`를 가지고 있었습니다.

**선택:** 이제 `moe::expert_activation(act, gate, up)`이 유일한 활성화입니다. packed 모듈의 비공개 사본은 지워졌고, weight 선언, bank 크기 계산, prefill chunk 크기 계산의 `== SwiGlu` 검사는 `ExpertAct::has_gate` / `projections`로 바뀌었습니다.

**이유:** `ClampedSwiGlu`를 사본 네 곳에 추가했다면 한 경로가 따로 어긋날 여지가 남습니다. 함수가 하나이면 새 활성화가 모든 dispatch에 한 번에 들어갑니다. `ExpertAct`는 `f32` 필드를 가지게 되어 `Eq`를 잃었습니다.

### 3.3 bias는 별도의 선택적 weight 묶음

**선택:** `MoeConfig::expert_bias`가 `MoeBiasW { router, gate, up, down }`을 추가합니다. 항상 f32이고, layer의 마지막에 `weights::weight_specs`가 나열하는 순서대로 선언됩니다. router bias는 routing 전에 logit에 더해집니다. expert bias는 masked-dense bank에서는 expert별로 더하고(`add_bank_bias`), packed decode에서는 expert id로 gather하고(`gather_rows_nd`), packed prefill에서는 chunk별로 slice합니다. stacked가 아닌 bank에 expert bias가 있는 config는 config를 읽을 때 거부됩니다.

**트레이드오프:** packed bank 옆에 bias를 f32로 두면 device 메모리를 조금 더 쓰지만, 양자화된 bias 형식이 필요 없습니다.

### 3.4 gpt-oss 사실은 spec crate에

**선택:** `mlxcel_model_spec::gpt_oss`가 `SWIGLU_ALPHA`, `DEFAULT_SWIGLU_LIMIT`, tensor 이름(`self_attn.sinks`, `router`, `experts`), 그리고 검증을 포함한 `layer_types` 스케줄을 가집니다. XLA reader와 MLX 모델이 모두 이것을 읽습니다. #4220이 체크포인트 layout 사실에 대해 세운 패턴을 따른 것이어서, 두 백엔드가 이 상수에서 어긋날 수 없습니다.

### 3.5 공개된 스케줄만 받고 나머지는 거부

**맥락:** emitter에는 layer별 attention 표가 아니라 `sliding_pattern`(주기)만 있습니다.

**선택:** `gpt_oss_attention_schedule`은 번갈아 나오는 스케줄(짝수 layer sliding, 홀수 full)을 `sliding_pattern = 2`로 받거나, 전부 full인 목록을 window 없이 받고, 그 밖의 스케줄은 layer별 attention 표가 공유될 때까지 이름으로 거부합니다. 공개된 체크포인트는 모두 번갈아 나오는 스케줄을 씁니다.

### 3.6 mxfp4: 로드 시 역양자화, 가드 포함

**맥락:** packed bank는 affine 공식만 계산합니다.

**선택:** mxfp4 bank는 로드 시 f32로 역양자화하고, 맞지 않으면 위의 HIGH 수정이 거부합니다. mxfp4를 packed로 유지하는 일(packed dispatch 안의 mxfp4 in-graph 역양자화)은 후속 작업입니다.

## 4. 구현 세부사항

### 4.1 구조 변경

```
config.json (model_type = gpt_oss)
  -> Config::from_json
       attention: attention_bias에서 qkv / o bias, attn_sinks = true, untied
       moe_families::gpt_oss_attention_schedule -> (sliding_window, sliding_pattern = 2)
       moe_families::gpt_oss -> MoeConfig { Softmax, norm_topk_prob, ClampedSwiGlu { limit, alpha },
                                             names: router / Stacked("experts"), expert_bias = true }
  -> weights::weight_specs: + self_attn.sinks, + router / expert bias
  -> iree_packed_experts::resolve_packed_experts
       affine이 아닌 최상위 mode -> refuse_unfittable_non_affine_bank (MemTotal)
  -> emitter
       emit_attention -> attention_probs -> attn_softmax_with_sinks (AttnLayout::sink_logits)
       moe_block -> router logit + bias -> route
                 -> masked-dense | packed decode | packed prefill
                      add_bank_bias / gather_rows_nd / slice
                      -> moe::expert_activation (ClampedSwiGlu)
```

### 4.2 주요 코드 변경

- `src/lib/mlxcel-xla/src/emitter/model.rs`: `LayerW::sinks`, `AttnLayout::sink_logits`, `attn_softmax_with_sinks`, `attention_probs`, uniform batched decode 거부, `MoeBiasW` 선언.
- `src/lib/mlxcel-xla/src/emitter/moe.rs`: `expert_activation`, `clamped_swiglu`, `add_bank_bias`, router bias, 공유 활성화를 쓰는 shared expert.
- `src/lib/mlxcel-xla/src/emitter/moe_packed.rs`: 비공개 활성화 제거, decode의 bias gather와 prefill의 chunk별 slice.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: `ExpertAct::ClampedSwiGlu`, `has_gate`, `projections`, `MoeConfig::expert_bias`, `Config::attn_sinks`, `gpt_oss` 분기, stacked가 아닌 bank의 bias 거부.
- `src/lib/mlxcel-xla/src/emitter/moe_families.rs`: `gpt_oss`와 `gpt_oss_attention_schedule`, f32 `swiglu_limit` 검사.
- `src/lib/mlxcel-xla/src/iree_packed_experts.rs`: `refuse_unfittable_non_affine_bank`, 공유 `gib`.
- `src/lib/mlxcel-model-spec/src/gpt_oss.rs` (신규, 204줄).
- `spike/openxla/oracle_continuation.py`: `_fuse_gpt_oss_experts`가 MLX의 분리된 bank를 HF의 `gate_up_proj`(gate는 짝수 열, up은 홀수 열)로 다시 합치고 `down_proj`를 전치해, fp32 oracle이 gpt-oss를 로드할 수 있게 합니다.

## 5. 학습 포인트

### 5.1 sink는 분모의 한 항이다

이어 붙인 뒤 버리는 방식은 추가 토큰처럼 보이지만, 버려진 열은 value 곱에 닿지 않습니다. 효과는 분모의 `exp(sink - m)` 하나뿐이며, head가 확률 질량을 "어디에도 두지 않게" 해 줍니다. 그렇게 구현하면 추가 열이 필요 없고, 행 max에 sink를 포함하면 sink가 클 때도 softmax가 안정적입니다.

### 5.2 한 분기에 둔 가드는 다른 분기를 막지 못한다

#4222의 호스트 메모리 가드는 bank를 packed로 유지하려는 분기에 있었습니다. affine이 아닌 체크포인트는 그 분기를 절대 타지 않아서 역양자화되었고, 가드는 그것을 보지 못했습니다. 자원에 대한 가드는 자원을 쓰는 곳, 또는 그곳에 이르는 모든 경로에 두어야 합니다.

### 5.3 값은 실제로 쓰이는 타입에서 검증한다

`swiglu_limit`은 f64 검사를 통과한 뒤 그래프의 f32 상수로 바뀌며 `inf`나 `0`이 되었습니다. 해결책은 좁힌 뒤에 검사하는 것입니다.

## 6. 추가 학습 자료

### 관련 PR/이슈

- 이슈 #4198: 이 PR의 이슈.
- Epic #4202: OpenXLA 모델 family 지원 범위.
- 이슈 #4196 / PR #4222: MoE family reader와 HIGH 수정이 확장한 호스트 메모리 가드.
- PR #4216: tensor별 QuantPlan. affine인 attention, router, embedding 옆의 mxfp4 expert를 로드합니다.
- 이슈 #4195: gpt-oss가 쓰는 YaRN.
- 이슈 #4191 / PR #4220: 백엔드 중립적인 체크포인트 사실을 spec crate에 두는 패턴.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 36 |
| 추가 줄 | +3318 (그중 1738줄이 golden MLIR 파일 네 개) |
| 삭제 줄 | -156 |
| 새 fixture | 2 (golden 네 개가 있는 `gpt-oss-tiny`, 컴파일 sweep용 `gpt-oss-packed-tiny`) |

### 범주별 변경

| 범주 | 수 | 요약 |
|------|----|------|
| 기능 | family 1개 | OpenXLA 백엔드의 gpt-oss reader |
| 공유 primitive | 3 | `Config::attn_sinks`, `ExpertAct::ClampedSwiGlu`, `MoeConfig::expert_bias` |
| 리팩터 | 1 | `moe::expert_activation`이 유일한 expert 활성화 |
| Spec crate | 1 | MLX 모델도 읽는 `mlxcel_model_spec::gpt_oss` |
| 안전성 | 3 | mxfp4 호스트 메모리 가드 (HIGH), f32 `swiglu_limit`, stacked가 아닌 bank의 bias 거부 |
| Oracle | 1 | `oracle_continuation.py`의 HF fused layout 재결합 |
| 문서 | 2 | `docs/supported-models.md`, `mlxcel-xla/README.md` |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `1505ba7b2` | feat | gpt-oss on shared attention sinks and clamped SwiGLU experts |
| `2cae25168` | update | document gpt-oss and test the packed expert biases |
| `8164c1da3` | update | compile the packed gpt-oss bank and refuse unstacked biases |
| `740ff2c49` | fix | refuse a gpt-oss swiglu_limit that overflows f32 |
| `af38dbd5e` | fix | refuse an unfittable mxfp4 MoE bank dequant by name |

## 8. 후속 조치

### 필수

- [ ] **mxfp4를 packed로 유지.** packed bank는 affine 공식만 계산하므로 gpt-oss-20b의 mxfp4 bank는 약 71 GiB의 f32로 역양자화되고, 토큰마다 32개 expert를 모두 계산하는 masked-dense dispatch를 탑니다. packed dispatch 안의 mxfp4 in-graph 역양자화가 두 비용을 모두 없앱니다.
- [ ] **전체 모델 oracle gate.** token-exact와 serve-exact gate는 4-layer truncation에서만 돌았습니다. 전체 20b의 fp32 HF oracle은 역양자화된 체크포인트에 더해 약 84 GB의 호스트 메모리가 필요해, 호스트의 다른 작업 옆에서는 들어가지 않았습니다. 전체 모델은 응답 일관성만 확인했습니다.
- [ ] **head / kv-head 나눗셈 가능 여부 (main에 원래 있던 LOW).** `Config::group()`은 `n_q.checked_div(n_kv).unwrap_or(0)`이며, `n_kv`의 배수가 아닌 `n_q`를 거부하는 곳이 없습니다. sink 매핑 `h = kv * g + j`(prefill에서 `[n_q]`를 `[n_kv, g]`로 reshape)는 grouped attention이 이미 그랬듯 나눗셈이 된다고 가정합니다. 이 검사는 config reader에 있어야 합니다.
- [ ] **`prefill_chunk_experts` overflow (main에 원래 있던 LOW).** `per_expert = 4 * (projections * i * h + n * ((projections - 1) * i + h))`가 config 값에 대해 검사 없는 `usize` 연산을 합니다. 잘못된 config이면 release에서는 값이 감기고 debug에서는 panic합니다. checked나 saturating 연산이 필요합니다.
- [ ] **layer별 attention 표.** 번갈아 나오는 스케줄(또는 전부 full) 외의 `layer_types`는 표가 공유될 때까지 거부됩니다.

### 모니터링 필요

- 공유 GB10 호스트에서 gpt-oss-20b-mxfp4를 서빙할 때의 메모리 여유 (약 71 GiB의 f32 bank).
- 호스트 크기를 모르면(`/proc/meminfo` 없음) affine 경로와 마찬가지로 크기 검사 없이 역양자화된 bank를 로드합니다.

## 부록

### A. 테스트 결과

단위 테스트(PR과 커밋 기준): `cargo test -p mlxcel-xla --lib emitter::gpt_oss_tests`(9개 통과), `cargo test -p mlxcel-model-spec gpt_oss`(4개 통과), IREE를 쓰는 `emitter::moe_compile_tests`(fixture 9개 컴파일), 기존 emitter, MoE, validation, weights 테스트는 지운 두 행 외에 변경 없음. `mlxcel-xla`는 `--features iree` 유무 모두 `-D warnings` clippy가 깨끗합니다. `iree_packed_experts` 거부 테스트 두 개는 crate의 테스트 바이너리가 로컬에서 IREE runtime과 링크되지 않아 따로 떼어 실행했습니다.

GB10의 실제 체크포인트(CUDA, `MLXCEL_BACKEND=xla`):

| 체크포인트 | 검사 | 결과 |
|---|---|---|
| gpt-oss-20b-mxfp4, 4-layer truncation (sliding 2, full 2) | 5-token 프롬프트, 40 token, HF fp32 oracle (`GptOssForCausalLM`, sink가 있는 eager attention) 대비 | token-exact PASS, serve reference-exact PASS (B=4, 요청 8개) |
| gpt-oss-20b-mxfp4, 4-layer truncation | 218-token 프롬프트 (128-token window 너머), 40 token | token-exact PASS, serve reference-exact PASS |
| gpt-oss-20b-mxfp4, 전체 (bank를 로드 시 역양자화) | chat template을 쓴 `generate` | analysis channel 다음 "The capital of France is Paris." |
| gpt-oss-20b-mxfp4, 전체 | `serve` `/v1/chat/completions` | 두 문장짜리 Rayleigh 산란 답변, analysis channel은 `reasoning_content`로 분리, `finish_reason: stop` |
| gpt-oss-120b-4bit, 전체 (packed affine bank, packed bias 경로) | `generate` | analysis channel 다음 "Paris is the capital city of France." |
| gpt-oss-120b-4bit, 전체 | `serve` | 일관된 두 문장 답변, reasoning 분리, `finish_reason: stop` |

두 전체 모델 모두 `<|end|>`에서는 생성이 멈추지 않고 `<|return|>`에서 멈춥니다.
