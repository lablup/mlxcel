# 기술 보고서: PR #4333 - 완성된 CLI 응답에서 Harmony 추론 숨기기

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4328을 닫음)
**언어**: Rust (CLI 표시)
**위험도**: 낮음 (터미널 표시만 바뀌며 서버 응답은 그대로)

## 요약

`mlxcel generate`는 `--show-reasoning` 여부와 관계없이 gpt-oss의 분석 내용과 Harmony 마커를 답변 앞에 그대로 출력했다. 이제 기본 설정에서는 답변만 출력하고, 요청하면 마커 없이 추론을 보여 준다.

## 1. 문제 정의

CLI는 공용 `StreamFilter`보다 Muse channel renderer를 먼저 시도한다. Muse 판별 조건은 `<|message|>`와 `<|start|>assistant`가 있는 모든 text를 받아들였다. 완성된 Harmony 응답은 최종 message에서 turn을 새로 열기 때문에 항상 둘 다 포함한다. 중간에 잘린 응답은 그렇지 않아서, 짧은 스모크 테스트에서는 드러나지 않았고 백엔드 차이처럼 보였다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| Muse renderer를 없애고 둘 다 `StreamFilter` 사용 | 기각: Muse 출력에서 추론과 답변 사이의 줄바꿈이 사라진다 |
| **채택: Muse 판별 조건에서 Harmony 제외** | 첫 header에 `<|channel|>`이 있으면 `StreamFilter`로 넘긴다. Muse header는 수신자를 적을 뿐 channel을 쓰지 않는다 |

첫 header만 확인하므로, Harmony text를 인용한 Muse 응답은 그대로 Muse로 표시된다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `src/server/tool_calls/atem.rs` | `render_muse_channels_for_display`의 조건에 `first_header_is_harmony` 추가 |
| `src/commands/generate.rs` | 표시 경로를 테스트할 수 있도록 `render_reply_for_display`를 분리 |

## 4. 검증

GB10, temperature 0, "What is the capital of France?"를 `--show-reasoning` 유무로 각각 실행했다.

- #4311을 병합한 브랜치에서 `gpt-oss-20b-mxfp4`를 MLX CUDA와 OpenXLA CUDA로 실행: 기본 설정은 답변만, 표시 설정은 추론 뒤에 답변을 출력했다. 네 출력 모두 마커가 없다.
- 그 병합 전에 `muse-glimmer-30b-4bit`를 MLX CUDA로 실행: 줄바꿈이 유지된다.
- 새 CLI 테스트는 이전 코드에서 실패한다. 기존 기댓값은 바꾸지 않았다.

## 5. 주의 사항

- 표시된 Harmony 추론은 줄바꿈 없이 답변으로 이어진다. `<think>` 모델도 이미 그렇게 동작한다.
- tool call만 있는 응답은 기본 설정에서 아무것도 출력하지 않는다. `StreamFilter`가 tool에 보내는 commentary를 숨기기 때문이다.
