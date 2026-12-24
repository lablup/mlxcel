# 기술 보고서: PR #4376 - DeepSeek-VL2 27B를 sigmoid correction-bias gate로 라우팅

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4303을 닫음)
**언어**: Rust, 문서
**위험도**: 중간 (DeepSeek-VL2 27B의 출력이 바뀌고, DeepSeek-V2 체크포인트에 로드 오류가 추가됨)

## 요약

DeepSeek-VL2 27B는 correction bias가 있는 sigmoid 라우터를 선언한다. 그런데 MLX 디코더는 일반 softmax top-k로 라우팅했고, bias 텐서는 오류 없이 버렸다. 이제 mlxcel에 이미 있는 DeepSeek-V3 gate를 쓴다. 3-bit 체크포인트의 perplexity는 기술 문서에서 51.4에서 35.6으로, 소설에서 19.7에서 14.5로 낮아졌다. 함께 시험한 다른 DeepSeek-V2 체크포인트는 이전과 같은 토큰을 출력한다.

## 1. 문제 정의

`deepseek_vl_v2`는 텍스트 디코더를 `deepseek_v2`로 로드한다. 이 디코더에는 `scoring_func` 필드가 없었고, PR #4368부터 이번 변경 전까지는 `topk_method: noaux_tc`를 일반 top-k로 처리했다.

| 단계 | 배포된 `MoEGate.forward` | 기존 mlxcel |
|---|---|---|
| 점수 | sigmoid | softmax |
| 선택 | 점수에 `e_score_correction_bias`를 더한 값 | 점수만 사용 |
| 고른 6개의 가중치 | 합이 1이 되도록 정규화한 뒤 2.0을 곱함 | 정규화만 함 |

30개 레이어 중 29개가 영향을 받았다. 그래도 문장은 자연스럽게 나왔기 때문에 짧은 답변으로는 결함이 드러나지 않았다.

## 2. 기술적 결정

| 결정 | 이유 |
|---|---|
| `deepseek_v3::MoEGate`를 재사용 | 필요한 단계가 이미 구현되어 있다. 사본을 만들면 둘을 계속 맞춰야 한다 |
| `mlxcel-model-spec`의 `DeepSeekV2Router::resolve` 하나로 판정 | 두 백엔드가 `scoring_func`와 `topk_method`를 같은 방식으로 읽는다. OpenXLA에는 이 계열용 sigmoid 라우터가 없으므로 이름을 밝혀 거부한다 |
| 두 값의 다른 조합은 모두 거부 | 배포된 코드는 일부 조합도 실행하지만, 공개된 VL2 설정 세 개 중 그런 조합을 선언한 것은 없다 |
| `moe_weighted_sum`으로 합산 | V3 gate는 f32 가중치를 돌려주므로, 그대로 곱하면 f16 residual이 f32로 승격된다 |
| 라우터와 맞지 않는 bias는 거부 | bias가 없거나 쓰이지 않는다면 설정과 텐서가 어긋난 것이다. 이번 결함도 그렇게 가려져 있었다 |

## 3. 구현

| 파일 | 변경 |
|---|---|
| `mlxcel-model-spec/src/moe_router.rs` | `DeepSeekV2Router`와 그룹 검사 |
| `src/models/deepseek_v2.rs` | `scoring_func` 필드, 두 라우터 중 하나를 담는 gate, bias와 `gate.weight` 행 수에 대한 로드 검사 |
| `mlxcel-xla/src/emitter/moe_families.rs` | 공유 함수로 라우터를 판정 |
| `tensor_parallel/plan_generator.rs` | Llama 4 dense 레이어 이름을 체크포인트와 같은 `feed_forward`로 수정. 이 계획을 쓰는 런타임은 아직 없다 |

## 4. 검증

GB10, CUDA. 변경 전후 빌드를 비교했다.

`deepseek-vl2-3bit`를 teacher-forced 방식으로 4,096개 위치씩 추적한 결과:

| 텍스트 | 변경 전 perplexity | 변경 후 perplexity | top-1이 바뀐 위치 |
|---|---|---|---|
| `docs/architecture.md` | 51.41 | 35.62 | 32.0% |
| 영어 소설 | 19.73 | 14.54 | 27.2% |

| 체크포인트 | greedy 출력 |
|---|---|
| `deepseek-vl2-3bit` | 문장이 자연스럽고, 테스트 이미지를 정확히 설명함 |
| `deepseek-vl2-small-4bit`, `deepseek-vl2-tiny-4bit` | 텍스트 프롬프트 2개와 이미지 프롬프트 1개에서 동일 |
| `deepseek-v2-lite-4bit` | 텍스트 프롬프트 2개에서 동일 |

- 새 라우터 테스트 4개는 기존 코드에서 실패하고 새 코드에서 통과한다. 배포된 `MoEGate` 클래스를 PyTorch로 같은 입력에 실행하면 테스트의 기대값과 같은 값이 나온다.
- CUDA에서 `models::`(4,408개 통과, 131개 ignored)와 이름에 `deepseek`이 들어간 모든 테스트가 통과했다. `models::` 첫 실행은 `muse_glimmer::prefill` 테스트에서 중단됐으며, #4369에서 다루는 문제다.
- `mlxcel-model-spec`과 `mlxcel-xla` 라이브러리 테스트가 통과했다.

## 5. 한계와 후속 작업

- 공유 gate는 행렬 곱을 체크포인트 dtype으로, 점수를 f32로 계산한다. 참조 구현은 행렬 곱도 f32로 한다. 점수가 가까울 때의 영향은 측정하지 않았다.
- 확인한 체크포인트 중에는 그룹을 쓰는 sigmoid 라우터의 DeepSeek-V2 모델이 없어, 이 경우는 단위 테스트로만 검증했다.
- Llama 4 계획은 라우터 이름을 아직 `gate`로 적고 있다. 체크포인트에서는 `router`다.
- Metal에서는 실행하지 않았다.
