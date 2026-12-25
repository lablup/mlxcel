# PR #4458 - speculative 서빙의 cache key, 카운터, 최종 이벤트 바로잡기

**날짜**: 2026-12-25
**상태**: 완료 (#4453 종료)
**언어**: Rust, Markdown
**위험도**: 중간 (speculative burst가 prompt cache에 저장하는 내용과, window가 행에 응답하는 시점이 바뀜)

## 요약

speculative 서빙의 결함 네 가지를 고쳤습니다. thinking budget이 토큰을 교체한 burst는 모델 상태와 맞지 않는 토큰을 key로 prompt cache에 저장했습니다. 실패한 MTP slice는 생성 토큰을 0개로 셌습니다. MTP slice의 `spec_decode_*` 카운터는 실제보다 컸습니다. batched window에서 일찍 멈춘 요청은 가장 긴 요청이 끝나야 최종 이벤트를 받았습니다. Qwen 3.5의 4행 window에서 이 이벤트가 20.2초 대신 2.7초에 도착합니다.

## 1. 변경 사항

| 항목 | 문제 | 변경 |
|---|---|---|
| prompt cache | budget은 클라이언트에 보내는 토큰만 교체하고, round loop는 모델이 낸 토큰에서 계속합니다. 응답이 끝날 때 저장하는 항목은 이 차이를 무시했습니다. | `BurstStreamState::replaced_at`에 처음 교체된 위치를 기록하고, 저장하는 key가 그 위치에 닿지 않게 합니다. |
| 실패한 slice | `fail_inflight_slice_job`이 0토큰으로 기록했습니다. | 클라이언트가 이미 받은 토큰 수를 기록합니다. |
| draft 카운터 | slice가 probe round와 classic step까지 포함해 step마다 `block_size`개를 draft로 기록했습니다. | `MtpStepOutput`이 session 자체의 집계를 step마다 전달합니다. |
| 늦은 최종 이벤트 | 같은 길이의 DFlash window와 batched MTP window는 window가 끝나야 행에 응답했습니다. | `BurstWindow`가 행이 끝난 round에 바로 응답합니다. batched forward가 행을 유지하므로 cache slot은 window가 끝날 때까지 남깁니다. |
| ADR 0007 | "Seed scope" 행이 현재 동작과 달랐습니다. | 서버가 전역 sequence를 언제 처음으로 되돌리는지 적었습니다. |

## 2. 설계 결정

- **상태를 자를 수 있으면 항목을 줄여서 저장합니다.** 이슈는 토큰이 교체되면 아무것도 저장하지 않는 방법을 제안했습니다. 먼저 그렇게 구현해 보니 3.3k 토큰짜리 Gemma 4 대화에서 2번째 턴의 프롬프트 시간이 176ms에서 3534ms로 늘었습니다. Gemma 4는 prefill 중에 항목을 저장하지 않기 때문입니다. 분리된 KV는 요청이 채택할 때 일치한 길이로 잘리므로, 교체된 토큰 앞까지를 key로 저장할 수 있습니다.
- **snapshot 계열은 이런 burst의 끝에서 아무것도 저장하지 않습니다.** snapshot은 상태 전체를 담고 있어 일반적으로 줄일 수 없습니다. prefill이 저장한 항목은 그대로 남습니다.
- **실패한 window도 이미 보낸 응답은 유지합니다.** 다만 그 window의 상태는 prompt cache에 넣지 않습니다.

## 3. 결과

Apple M3 Ultra, Metal, greedy, 부모 커밋과 이 브랜치의 release 빌드.

`qwen3.5-4b-4bit`와 DFlash, 같은 길이의 4행 window. 텍스트와 토큰 수는 같습니다.

| 요청 | 이전 최종 이벤트 | 이후 최종 이벤트 |
|---|---|---|
| 67토큰 뒤 중단 | 20.22초 | 2.74초 |
| 155토큰 뒤 중단 | 20.22초 | 5.52초 |
| 600토큰까지 실행 | 20.22초 | 18.37초 |
| 600토큰까지 실행 (가장 긴 요청) | 20.22초 | 19.80초 |

`gemma-4-12b-it-4bit`와 assistant:

| 측정 | 이전 | 이후 |
|---|---|---|
| 2번째 턴 프롬프트 시간, budget 24 | 176ms | 176ms |
| 512토큰 응답 하나의 draft / 수락 | 776 / 317 | 582 / 318 |
| 512토큰 응답, 기본 slice | 71~80 tok/s | 77~80 tok/s |

카운터는 이제 응답에 담긴 `draft_n`, `draft_n_accepted`와 같습니다. 512토큰 응답의 텍스트도 같습니다.

## 4. 알아 둘 동작

- budget이 자른 응답은 처음 교체된 토큰 앞까지만 재사용됩니다.
- 생성된 상태에서 이어 가면 근소차 위치에서 greedy 응답이 여전히 달라질 수 있습니다. budget 24에서는 두 번째 응답이 54번째 토큰부터 cold 실행과 다른데, cold 실행에서 두 후보의 확률이 정확히 같은 위치입니다. 같은 64토큰 prefix를 일반 요청으로 처리해도 같은 쪽 토큰을 고르므로 key가 잘못된 것은 아닙니다.

## 5. 리뷰에서 고친 문제

- Gemma 4에서 아무것도 저장하지 않을 때의 비용(2절).
- budget이 교체한 중단 토큰으로 끝난 window 행이 여전히 늦게 응답받던 문제.

## 6. 검증

새 테스트 7개는 해당 수정이 없으면 실패합니다. main과 합친 상태의 테스트 결과는 머지 커밋에 있습니다. 실행하지 않은 것: CUDA, ROCm, 전체 workspace 테스트, 실제 checkpoint에서의 batched MTP window.

## 7. 남은 문제

- 끝까지 도는 MTP burst와 두 batched window는 `spec_decode_*`에 아무것도 더하지 않습니다. compat manifest에 이미 적혀 있습니다.
- DFlash는 classic step도 draft로 셉니다.
- round 중간에 중단 문자열로 끊긴 Gemma 4 burst는, 줄인 항목이 유효한데도 아무것도 저장하지 않습니다.
- 선택 기능인 batched MTP loop에서 오류가 나면 drafter가 버려져 다음 요청이 다시 로드합니다.
