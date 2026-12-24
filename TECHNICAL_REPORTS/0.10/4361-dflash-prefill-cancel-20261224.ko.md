# PR #4361 - 클라이언트가 떠나면 나눠 처리하는 모든 DFlash prefill을 중단

**날짜**: 2026-12-24
**상태**: 완료 (#4354 종료)
**언어**: Rust, Markdown
**위험도**: 낮음~중간 (DFlash 타깃 9종의 prefill을 건드리지만, 취소되지 않은 prefill은 같은 조각, 평가, 캡처로 실행됨)

## 요약

DFlash burst가 긴 프롬프트를 prefill하는 동안 클라이언트가 떠나면 Muse Glimmer만 멈췄습니다. 이제 Qwen3, Llama, Raon-1 mini, Qwen4, Inkling 2도 다음 prefill 조각 앞에서 멈춥니다. Inkling 2 mini에서 9,005토큰 프롬프트를 256토큰씩 처리할 때, 다음 요청의 대기 시간이 약 11초에서 0.4초로 줄었습니다.

## 1. 문제

burst는 모델 작업 스레드를 독점합니다. 기다리는 사람이 없는 프롬프트도 끝까지 처리했고, 대기 중인 요청은 그동안 기다렸습니다.

## 2. 원인

`DFlashTargetModel::prefill_burst`는 취소 플래그를 받지만 구현 5개가 이를 무시했고, 그 안의 루프 4개에는 플래그를 받을 인자가 없었습니다.

## 3. 변경 내용

- **나눠 처리하는 prefill**: 루프 4개가 조각마다(조각이 하나인 프롬프트 포함) 플래그를 먼저 읽고, 설정돼 있으면 `None`을 반환합니다. `None`을 취소 오류로 바꾸고 드래프터를 되돌려 놓는 처리는 호출하는 쪽에 이미 있었습니다.
- **한 번에 처리하는 prefill**: Qwen 3.5, LFM2, Laguna, DeepSeek-V4.1은 forward 전에 플래그를 한 번 읽습니다.
- **Raon-1 mini**: 취소된 경우에도 캐시의 캡처 윈도우를 원래 값으로 되돌립니다.
- **오프라인 드라이버**: 설정되지 않는 플래그를 넘깁니다.
- **테스트 도구**: prefill forward 기록 기능을 Muse Glimmer에서 `models::prefill_test_support`로 옮겼습니다.

## 4. 검증

Apple M3 Ultra(Metal)에서 release 빌드로 측정했습니다. 스트리밍 요청을 1초 뒤에 끊고 짧은 요청을 보내, 짧은 요청의 응답이 올 때까지 걸린 시간(초)을 세 번씩 쟀습니다.

| 타깃 | 프롬프트 | 단독 | 이전 | 이후 |
|---|---|---|---|---|
| Inkling 2 mini, `--prefill-chunk-size 256 --no-cache-prompt` | 9,005토큰 | 0.26 | 10.65, 12.57, 10.81 | 0.42, 0.39, 0.38 |
| Raon-1 mini 4-bit + DFlash2, `--checkpoint-min-step 512` | 7,805토큰 | 0.06 | 4.02, 3.88, 3.82 | 0.12, 0.11, 0.10 |

두 모델 모두 취소하지 않은 greedy 출력은 변경 전후가 같습니다. 루프별 테스트, burst를 거치는 Qwen3와 Llama 테스트, 한 번에 처리하는 경우의 테스트는 확인 코드를 빼면 실패합니다. CUDA, Linux, Qwen3와 Llama와 Qwen4의 실제 체크포인트(테스트 장비에 드래프터 없음), 전체 테스트는 돌리지 않았습니다.

## 5. 한계와 후속 작업

- **Raon-1 mini**는 분할 prefill을 쓰지 않습니다. 프롬프트가 prompt-cache snapshot 지점에서만 나뉘므로 `--no-cache-prompt`에서는 대기 시간이 3.3초 그대로입니다. `--checkpoint-min-step`으로 지점을 늘릴 수 있지만 최대 16개이고, 프롬프트 끝에 가까운 지점만 남습니다.
- **MTP** prefill은 취소 플래그를 받지 않아(`MtpTarget::prefill_and_seed`) 끝까지 실행됩니다.
- 길이가 같은 요청을 묶는 배치 prefill은 forward 한 번이며, 모든 행이 이미 취소된 경우에도 실행됩니다.
