# 기술 보고서: PR #4311 - OpenXLA에서 mxfp4 expert bank를 packed로 유지

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4249를 닫음, epic #4242의 일부)
**언어**: Rust와 C (mlxcel-xla), Markdown (OpenXLA 문서)
**위험도**: 중간 (Metal이 아닌 환경에서 모든 mxfp4 MoE checkpoint의 기본 load 경로가 바뀜)

## 요약

OpenXLA backend는 mxfp4 MoE expert bank를 load할 때 f32로 dequantize했고, 그래서 gpt-oss는 token 하나를 decode할 때마다 expert 32개를 모두 실행했다. 이제 bank는 device에서 packed 상태를 유지하며, decode는 router가 고른 expert 4개만 모아 복원한다.

GB10에서 gpt-oss-20b mxfp4의 device 메모리 최대 사용량은 77.4에서 14.9 GiB로 줄었고, 참고용 decode 속도는 1.21에서 3.40 tok/s로 올랐다. f32 bank가 약 458 GB에 이르는 gpt-oss-120b mxfp4도 이제 load되어 최대 62.8 GiB로 정상적인 답을 낸다.

## 1. 문제 정의

### 1.1 배경

bank가 f32이면 모든 expert를 계산하는 masked-dense dispatch를 써야 한다. affine bank는 packed 상태를 유지해 이 문제를 이미 피하고 있었다(#3585).

### 1.2 근본 원인

packed bank는 scale과 bias가 필요한 affine 공식만 지원했다. MXFP4는 E2M1 nibble과 uint8 E8M0 scale을 저장하고 bias가 없어서, loader가 f32로 되돌아갔다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| graph 안의 복원 값이 host 복원 값과 다름 | 높음 (잘못된 출력) | 낮음. test가 nibble 16개와 scale byte 256개의 모든 조합을 bit 단위로 비교함 |
| top-k dispatch와 masked-dense dispatch의 반올림이 다름 | 낮음 (거의 동점인 token이 바뀔 수 있음) | 한 번 관찰됨. 5절 참고 |

## 2. 기술적 검토 사항

### 2.1 호환성 관점

- `MLXCEL_XLA_QUANT_EXPERTS=dequant`로 이전 동작을 되살릴 수 있다. Metal은 여전히 dequantize한다.
- nvfp4 bank와, 일부 tensor가 최상위 형식과 다른 bank는 기존 메모리 guard 아래에서 계속 load할 때 dequantize한다.
- affine graph는 바뀌지 않았다. 등록된 golden과 byte 단위로 일치한다.

### 2.2 보안 관점

악의적인 checkpoint가 새 경로를 지날 때의 동작을 code를 읽어 추적했다. C shim은 uint8 원소마다 1 byte를 읽고, loader는 upload 전에 tensor의 dtype을 확인한다. 검토에서 `hidden_size`가 0일 때 0으로 나누는 새 panic이 하나 발견되어 제거했다.

## 3. 기술적 선택과 그 이유

### 3.1 table 조회로 복원

nibble과 scale은 각각 공용 scalar decoder로 만든 상수 table을 조회한다. 20b decode에서 select chain은 3.31, bit 연산은 3.34, table은 3.40 tok/s였다. 차이가 측정 오차 안이라 가장 단순한 방식을 유지했다.

### 3.2 table은 graph마다 한 번만 emit

120b prefill graph는 expert chunk 수천 개를 복원한다. 매번 table을 emit하면 22.2 MB graph 가운데 약 7.5 MB를 차지했다.

### 3.3 형식은 operand가 보유

`PackedParts`가 형식을 담고, 이를 읽는 곳은 `PackedProj::dequant` 하나이다. routing, gather, chunk 처리는 두 형식이 함께 쓴다.

## 4. 구현 상세

source 경로는 모두 `src/lib/mlxcel-xla/` 아래이다.

| 파일 | 변경 |
|---|---|
| `src/emitter/builder.rs` | `dequant_mxfp4`와 공용 table. lane 풀기를 `dequant_affine`에서 분리 |
| `src/emitter/moe_packed.rs`, `src/emitter/model.rs` | `PackedParts` / `PackedFormat`. mxfp4 projection은 인자 2개 |
| `src/emitter/quant_plan.rs`, `src/emitter/config.rs` | bank가 packed로 유지하는 mode와 bias 유무 |
| `src/emitter/quant_scale.rs`, `src/iree.rs`, `csrc/xla_iree.c` | uint8 scale type, upload code 4 |
| `src/weights.rs` | packed projection의 raw part 목록을 helper 하나로 통일 |
| `src/iree_packed_experts.rs`, `src/iree_quant_load.rs` | loader의 결정과 메시지 |

## 5. 검증

**실제 checkpoint:** GB10, `MLXCEL_XLA_DEVICE=cuda`, greedy, 최대 48 token. 다른 작업과 함께 쓰는 host이므로 tok/s는 참고용이다.

| Checkpoint | Bank | device 메모리 최대 | tok/s |
|---|---|---|---|
| `gpt-oss-20b-mxfp4` | dequantize (이전) | 77.4 GiB | 1.21 |
| `gpt-oss-20b-mxfp4` | packed | 14.9 GiB | 3.40 |
| `gpt-oss-120b-mxfp4-q4` | packed | 62.8 GiB | 2.31 |

- "The capital of France is": 20b의 chat 출력은 두 bank에서 같은 텍스트이다. raw prompt로 실행하면 token id 48개가 모두 같다.
- "Write a Rust function that reverses a string." (raw): token id 48개 중 앞의 36개가 같다. 그다음 token에서는 두 실행 모두 같은 후보 3개가 logit 0.015 이내에 있어 거의 동점인 경우로 판단했다.
- 두 번째 실행에서 top-5 logit 차이는 28개 token 동안 최대 0.006이다가 한 token에서 0.35로 커진 뒤 다시 줄었다. router에서 거의 동점인 expert가 바뀌면 이런 모양이 된다. routing을 측정하지는 않았으므로 원인이 입증된 것은 아니다.
- 120b는 dequantize한 bank가 메모리에 들어가지 않아 비교할 실행이 없다.

**Test:** shape test는 decode가 token마다 4개 row만 모으는지 확인하고, 수치 test는 mxfp4 expert를 host 기준값과 비교한다. `iree` feature의 library test는 GB10에서 `MLXCEL_REQUIRE_IREE=1`로 통과한다. Metal과 HIP는 실행하지 않았다.

**바뀐 기대값:** mxfp4 bank가 더는 f32가 되지 않으므로 `an_unfittable_mxfp4_bank_is_refused_by_name`을 `an_unfittable_nvfp4_bank_is_refused_by_name`으로 바꿨다.

## 6. 학습 포인트

- 텍스트가 같아도 작은 수치 차이는 남아 있을 수 있다. token id와 top-5 logit을 함께 비교하니 올바른 두 dispatch가 어디서 얼마나 다른지 드러났다.
- chunk마다 부르는 helper가 상수를 emit하면 graph의 모든 chunk에서 그 상수가 반복된다.

## 7. 후속 조치와 주의 사항

- 최종 처리량 측정은 #4255에서 한다.
- compile test는 softmax routing만 다룬다. sigmoid routing을 쓰는 계열의 mxfp4 export는 compile하거나 실행하지 않았다.
- 5절에서 설명한 logit 차이의 원인은 추적하지 않았다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 25 (이 보고서 제외) |
| 추가 줄 | +791 |
| 삭제 줄 | -203 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `f6701e4ff` | perf | keep mxfp4 expert banks packed on device |
| `449cfb7af` | fix | follow the packed spec rename in the audio loader |
| `0fecdb289`, `4fae0deba` | merge | origin/main |
