# 기술 보고서: PR #4347 - Gemma 4 MTP를 paged classic decode와 비교

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4331을 닫음)
**언어**: Rust (테스트, 비공개 로더 하나), 문서
**위험도**: 낮음 (kernel과 런타임 동작은 바뀌지 않음)

## 요약

CUDA에서 Gemma 4의 classic decode는 sliding layer를 paged로 저장할 때와 dense로 저장할 때 greedy 토큰이 다르다. 원인은 paged read의 결함이 아니라 bf16 반올림이다. f32에서는 두 저장 방식이 모든 스텝에서 같은 토큰을 고르고, bf16에서는 둘 다 f32 결과에서 같은 정도로 벗어난다. 차이는 near-tie 한계인 0.05보다 크지만 한계는 그대로 둔다. parity 테스트가 이제 paged 저장 방식도 검사하며, 문서에서 차이가 0.125 이내라는 설명을 바로잡았다.

## 1. 문제 정의

PR #4330이 Gemma 4 MTP parity 테스트의 classic 기준을 dense layer state로 옮기면서, 서버가 실제로 쓰는 paged 저장 방식과 MTP를 비교하는 테스트가 없어졌다. 두 저장 방식의 출력이 갈라진다는 사실은 알려져 있었지만 margin은 기록되지 않았다.

## 2. 측정 결과

GB10, `gemma-4-31b-it-4bit`와 `gemma-4-12b-it-4bit`, 모델마다 프롬프트 8개, 최대 128토큰.

| 항목 | 31B | 12B |
|---|---|---|
| bf16에서 갈라진 프롬프트 | 8개 중 6개 | 8개 중 5개 |
| 처음 갈라진 위치의 margin (두 저장 방식) | 0~1.44 | 0~0.94 |
| 그 위치의 bf16 한 단계 (softcap 제거 후) | 0.07~0.72 | 0.08~0.19 |
| f32에서 paged와 dense가 일치한 스텝 | 856 중 856 | 898 중 898 |
| f32 대비 bf16 logit 평균 오차, paged / dense | 0.6399 / 0.6399 | 0.4860 / 0.4853 |
| f32와 같은 토큰을 고른 스텝, paged / dense | 826 / 841 | 875 / 870 |

`MLXCEL_PAGED_ATTENTION_NATIVE=0`이면 두 저장 방식의 결과가 비트 단위로 같으므로, 차이는 fused read에서만 생긴다. `MLXCEL_SDPA_DETERMINISTIC=1`은 어느 쪽도 바꾸지 않는다. 갈라진 위치별 후보 토큰은 PR 본문에 있다.

## 3. 기술 결정

| 선택지 | 평가 |
|---|---|
| bf16용 near-tie 한계를 올림 | 기각: 1.44까지 허용하면 실제 결함도 통과한다 |
| fused read를 끔 | 기각: 느려지고 정확도도 나아지지 않는다 |
| bf16에서 갈라지면 모두 실패 처리 | 기각: 반올림만으로 16개 중 11개가 실패한다 |
| **채택: 판정은 f32에서, bf16에서는 오차를 제한** | f32에서는 0.05 규칙으로 동점을 가릴 수 있다. bf16에서는 paged 오차가 dense 오차의 1.25배를 넘으면 실패한다 |

MLX의 CUDA 빌드는 bf16과 f32를 섞으면 bf16으로 계산하므로, 입력만 f32로 바꿔서는 f32 실행이 되지 않는다. 그래서 `Gemma4Model::load_widened_to_f32`가 16비트 가중치를 모두 f32로 바꾼다.

## 4. 구현

| 파일 | 변경 |
|---|---|
| `tests/speculative_parity/gemma4_paged.rs` | 새 테스트: B=4 MTP를 `CachePool` 시퀀스의 classic decode와 비교한다. sliding layer가 paged인지, fused read가 실행됐는지도 확인한다 |
| `tests/speculative_parity.rs` | near-tie 규칙을 `mlxcel-xla`의 소스에서 직접 컴파일한다. 선택 사항인 그 crate에는 의존하지 않는다 |
| `paged_fp8_tests.rs` | 새 테스트: paged read의 출력이 f32 attention을 가장 가까운 bf16 값으로 반올림한 것인지 확인한다 |
| `docs/environment-variables.md` | `MLXCEL_PAGED_SLIDING`에 측정값을 기록 |

## 5. 검증

GB10, CUDA, `origin/main` 머지 후 실행했다.

- 이슈의 테스트 필터(`gemma4_batched --include-ignored`): 4개 통과, 건너뛴 테스트 없음. dense와의 정확한 비교는 두 모델에서 모두 통과했고, 새 테스트의 f32 16개 행도 모두 일치한다.
- fused read가 window의 첫 key를 건너뛰도록 임시로 바꾸면 새 테스트가 실패한다. f32 16개 행이 모두 near-tie가 아닌 것으로 판정되고, bf16 오차는 31B에서 4.92(dense 0.64), 12B에서 1.90(dense 0.49)다. fused read가 거부되어 gather로 처리될 때도 실패한다.
- 이름에 `paged_`가 들어간 core 테스트: 293개 통과, 1개 ignored.
- main, core, OpenXLA crate의 clippy와 fmt, 환경 변수 문서 검사를 모두 통과했다.

## 6. 한계와 후속 작업

- 31B에서 한쪽만 f32와 다른 토큰을 고른 스텝은 paged가 20개, dense가 5개다. 평균 오차는 같고, 12B에서는 각각 2개와 7개다.
- KV head 하나를 query head 16개가 공유하면(12B의 global layer) dense 단일 query SDPA는 bf16 연산으로 처리된다. grouped decode kernel이 8개까지만 지원하기 때문이다. 이 경로의 출력 중 36~64%는 가장 가까운 bf16 값이 아니다. kernel을 확장하면 dense decode와 MTP verify의 출력이 바뀌므로 이 PR에서는 손대지 않았다.
- Metal과 ROCm에서는 실행하지 않았다.
