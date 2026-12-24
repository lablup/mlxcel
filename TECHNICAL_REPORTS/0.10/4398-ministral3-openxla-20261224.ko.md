# 기술 보고서: PR #4398 - OpenXLA의 Ministral 3 텍스트 디코더

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4282를 닫음)
**언어**: Rust, Python (기준 출력 스크립트), 문서
**위험도**: 낮음 (기존 모델의 그래프는 바이트 단위로 같음)

## 요약

OpenXLA 백엔드에서 Ministral 3와 Devstral Small 2의 텍스트 디코더가 동작한다. CUDA에서 3B 4-bit와 8B BF16 체크포인트가 Hugging Face fp32와 토큰 단위로 일치한다. 위치에 따른 query scale이 실제로 적용되는 16748토큰 프롬프트에서도 3B 결과가 일치한다.

## 1. 문제 정의

지금까지 이 백엔드는 `mistral3` wrapper를 거부했다. 그 안의 `ministral3` 디코더는 YaRN을 쓰는 Llama에 한 가지가 더해진 구조다. 모든 레이어가 query에 `ln(1 + floor(pos / original_max_position_embeddings)) * llama_4_scaling_beta + 1`을 곱한다. 공개된 Ministral 3 체크포인트에서 이 값은 위치 16384 전까지 정확히 1이고 그 뒤로는 약 1.07이다. 그래서 짧은 프롬프트로는 scale이 빠져도 알 수 없다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| emitter에 Ministral 3 전용 scale 추가 | 기각: Llama 4가 NoPE 레이어에서 이미 같은 곡선을 쓴다 |
| **채택: Llama 4의 scale을 일반화** | 위치 offset(Llama 4는 1, Ministral 3는 0)과 적용 레이어(NoPE 또는 전체)를 설정으로 둔다. Llama 4 그래프는 바이트 단위로 그대로다 |
| uniform batched decode에도 scale 추가 | 기각: 이미 대체된 그래프다. attention 코드가 따로 있어 scale이 조용히 빠졌을 것이므로 이 모델을 거부하게 했다 |
| MLX처럼 `sliding_window` 허용 | 기각: 이 값을 쓰는 공개 causal 체크포인트가 없어 검증할 수 없다 |

8B와 Devstral의 설정은 `tie_word_embeddings: false`를 wrapper 최상위에만 적는데, 이 모델군의 기본값은 tied다. 그래서 `text_config`에 값이 없으면 wrapper의 이 키와 양자화 설정을 디코더에 넘긴다. wrapper 없이 `ministral3`만 있는 설정은 이 키를 반드시 적어야 한다. 키가 없을 때 Hugging Face는 untied로, MLX는 tied로 보기 때문이다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `mlxcel-model-spec/src/llama4.rs` | 기준 함수 `query_scale`. MLX의 Ministral 3와 Mistral 4, 그래프 테스트가 함께 쓴다 |
| `mlxcel-model-spec/src/ministral3.rs` | `NemotronForDecision` 판별. MLX decision 로더와 공유한다 |
| `emitter/mistral3_config.rs` | wrapper 판별, 키 상속, 양방향 체크포인트 거부 |
| `emitter/dense_family_readers.rs` | `ministral3` 설정 읽기와 거부 조건 |
| `emitter/model.rs` | 일반화한 scale을 single decode, ragged decode, prefill에 적용 |
| `spike/openxla/oracle_continuation.py` | fp32 기준 출력을 만들 때 `mistral3` 체크포인트를 읽는다 |

## 4. 검증

GB10, CUDA, 기본값 f16. 기준은 CPU에서 실행한 Hugging Face fp32다.

| 체크포인트와 프롬프트 | 결과 |
|---|---|
| 3B 4-bit, 8B BF16, `validate_arch.sh` | 40토큰 모두 일치, 배치 요청과 단독 요청의 결과도 같음 |
| 3B, 16748토큰 프롬프트, capacity 16896 | 40토큰 모두 일치 |
| 3B, original context를 32로 줄임 | 64토큰 모두 일치 |
| 위와 같은 설정, 20~111토큰 프롬프트 8개를 배치로 실행 | 하나씩 실행할 때와 토큰이 같음 |
| 위와 같고 그래프에서만 scale 제거 | 64스텝 중 5곳에서 갈라지고, near-tie는 없음 |
| 서버, 3B와 8B, 동시 요청 4개 | 하나씩 보낼 때와 같은 텍스트 |
| Devstral Small 2 4-bit | MLX 백엔드와 96토큰 모두 같음 |

단위 테스트는 original context를 4로 두고 그래프 전체를 계산한다. RoPE는 선형이므로 query에 scale을 곱한 결과는 query projection 가중치에 곱한 결과와 같아야 하고, 테스트는 이 둘을 비교한다. scale을 빼거나, 한 레이어에만 적용하거나, 다른 모델군의 offset을 쓰면 실패한다.

## 5. 주의 사항과 후속 작업

- capacity 32768에서는 prefill이 메모리 부족으로 실패한다. attention score의 크기가 고정 capacity의 제곱으로 커지기 때문이다. 16896은 실행된다.
- `MLXCEL_XLA_QUANT=packed`로도 Devstral의 텍스트는 같지만, 최대 메모리는 줄지 않고 기본값보다 훨씬 느리다.
- vision tower는 컴파일하지 않으며, 이미지 요청은 이유를 밝히고 거부한다.
- Metal과 ROCm에서는 실행하지 않았다.
