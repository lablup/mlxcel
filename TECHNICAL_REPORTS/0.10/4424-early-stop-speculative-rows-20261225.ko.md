# PR #4424 - 끝난 speculative 행을 바로 멈추기

**날짜**: 2026-12-25
**상태**: 완료 (#4403 종료)
**언어**: Rust, Markdown
**위험도**: 중간 (끝까지 도는 DFlash와 MTP round loop 전체에 callback이 추가됨. 끝난 행의 cache 규칙 하나가 근소차 토큰을 바꿀 수 있음)

## 요약

끝까지 도는 speculative burst는 중단 문자열, 생성 한도, 반복 감지를 마지막 round가 끝난 뒤에야 적용했습니다. 그래서 이미 끝난 요청이 `max_tokens`까지 모델 worker를 붙잡았습니다. 이제 각 round loop가 행의 새 토큰을 observer에 넘기고, 서버가 원래 쓰던 종료 처리 단계가 그 행을 끝낼지 답합니다. M3 Ultra에서 2000토큰 중 322번째에 멈추는 Glimmer 30B 요청이 38.1초에서 4.5초로 줄었고 텍스트는 같습니다. 클라이언트가 모두 떠난 DFlash window의 작업을 건너뛰고, seed를 지정한 greedy 요청이 다른 요청의 난수를 되돌리지 않게 하는 수정도 포함합니다.

## 1. 변경 사항

| 항목 | 문제 | 변경 |
|---|---|---|
| 조기 종료 | round loop는 EOS와 토큰 한도만 종료 조건으로 알았습니다. | `RoundObserver`(`src/lib/mlxcel-core/src/speculative/round_observer.rs`)가 round마다 행별로 확정된 토큰을 받습니다. `ControlFlow::Break`를 답하면 EOS 토큰처럼 행이 끝납니다. classic step이 이어질 때는 step마다 호출합니다. |
| 취소된 window | 같은 길이의 DFlash window는 클라이언트가 모두 떠나도 prefill을 돌렸습니다. | prefill forward 직전과 직후에 취소 여부를 읽습니다. window는 취소로 끝납니다. classic decode로 넘기면 prefill을 다시 하게 되므로 넘기지 않습니다. |
| seed 재설정 | seed를 지정한 요청은 sampler가 전역 key sequence를 읽지 않아도 이를 처음으로 되돌렸고, 옆에 있던 seed 없는 행이 같은 난수를 반복했습니다. | `seed_key_sequence_if_read`는 실제로 읽는 요청일 때만 되돌립니다. |

observer는 B = 1 DFlash, 두 종류의 DFlash window, batched MTP window, `MLXCEL_MTP_TICK_SLICE=0`인 B = 1 MTP burst, 기본 MTP tick slice의 classic step 구간에 적용됩니다.

## 2. 설계 결정

- **종료 처리는 한 곳.** observer는 tick slice가 이미 쓰던 `stream_burst_tokens`를 호출합니다. run이 서버에 토큰을 돌려주지 않으므로 같은 토큰이 이 단계를 두 번 지날 수 없습니다.
- **끝난 행은 살아 있는 행을 따라갑니다.** 끝난 행도 같은 길이의 window 안에 남습니다. 행별 수락을 쓰면 끝난 행이 계속 수락하면서 살아 있는 행이 참조하는 cache를 늘릴 수 있었습니다. `follow_live_rows`가 끝난 행의 수락 수를 가장 앞선 살아 있는 행에 맞춥니다.
- **토큰은 round마다 전송됩니다.** 설계에서 따라오는 결과입니다. 첫 토큰이 prefill이 끝날 때 나가므로 `prompt_ms`를 따로 기록할 필요가 없습니다.

## 3. 결과

Apple M3 Ultra, Metal, greedy, `9ddf88dfe`와 `cba3e2843`의 release 빌드. 모든 행에서 텍스트가 같습니다.

| 서버 | 요청 | 이전 | 이후 |
|---|---|---|---|
| Qwen 3.5 4B + DFlash | 2000 중 155번째에서 중단 | 13.9초 | 2.5초 |
| 같음 | 512토큰, 중단 없음 | 70.2 tok/s | 70.3 tok/s |
| Muse Glimmer 30B + DFlash2 | 2000 중 322번째에서 중단 | 38.1초 | 4.5초 |
| 같음 | 512토큰, 중단 없음 | 64.8 tok/s | 64.7 tok/s |
| Glimmer + assistant, 4행 window | 두 행은 260, 274에서 중단, 두 행은 400까지 | 38.6초, 39.0초 | 16.7초, 16.6초 |
| Gemma 4 12B MTP, tick slice 끔 | 2000 중 148번째에서 중단 | 18.1초 | 1.9초 |
| 같음 | 512토큰, 중단 없음 | 77.0 tok/s | 77.1 tok/s |

Qwen 3.5는 두 빌드 모두 `MLXCEL_MTP_ALLOW_INEXACT=1`로 측정했습니다. 이 호스트에서는 block size 16에서 정확성 검사를 통과하지 못합니다.

## 4. 알아둘 동작

- 중간에 실패한 burst는 이미 만든 토큰을 보낸 뒤 오류를 보냅니다. 그 전에 끝난 행은 응답을 유지합니다.
- `t_max_predict_ms`가 이제 이 burst에도 적용됩니다.
- 일찍 멈춘 요청은 `draft_n`과 `draft_n_accepted`가 작아집니다.
- `follow_live_rows`는 근소차 토큰을 바꿀 수 있습니다. 1500토큰 한도의 Qwen 3.5 4행 window에서 두 행의 텍스트가 약 3800자 뒤에 달라졌고, 그 지점에서 상위 두 토큰의 로짓 차이는 0.125였습니다.

## 5. 리뷰에서 고친 사항

- MTP가 classic step 구간 안에서 중단 지점을 지나 최대 15번 더 forward할 수 있었습니다. 기본 tick slice도 마찬가지였습니다.
- 끝난 Glimmer 행이, 이후 드래프터 bind가 실패하면 응답을 잃을 수 있었습니다.
- window의 prefill 중에 취소된 행에도 토큰을 보냈습니다.
- 끝난 행이 같은 길이의 DFlash window에서 공유 cache를 늘릴 수 있었습니다(2절).
- MTP slice마다 token-bias map을 포함한 sampling 설정을 복사했습니다.

## 6. 검증

나열한 경로별 테스트는 해당 수정을 끄면 실패합니다. 최종 테스트 수는 PR 본문과 머지 커밋에 있습니다. 실행하지 않음: CUDA, ROCm, 전체 workspace 테스트. 실제 체크포인트로는 batched MTP window와 MTP classic step fallback(Inkling)을 확인하지 않았습니다.

## 7. 남은 후속 항목

- 같은 길이의 DFlash window와 batched MTP window에서는, 멈춘 행의 마지막 이벤트가 여전히 window가 끝날 때 나갑니다.
- thinking budget이 B = 1 MTP burst에서 `</think>`를 강제로 넣으면, 모델 상태에 없는 토큰을 key로 prompt cache 항목이 저장될 수 있습니다. 코드로만 확인했고 재현하지 않았으며, 이 PR 이전부터 있던 동작입니다.
- 직접 켜야 하는 batched MTP loop에서 오류가 나면 드래프터를 버리므로, 다음 요청이 디스크에서 다시 읽습니다.
