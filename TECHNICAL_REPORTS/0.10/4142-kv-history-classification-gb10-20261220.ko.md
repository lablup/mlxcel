# 기술 보고서: PR #4142 - plain과 block으로 만든 KV 히스토리를 원소 단위로 분류

**작성일**: 2026-12-20
**상태**: 완료 (closes #4121)
**언어**: Rust (진단 예제, Qwen3 단계 캡처), Markdown
**위험도**: 낮음 (런타임 변경은 Qwen3 dense 레이어의 캡처 호출뿐이며, 진단 범위 밖에서는 thread-local 한 번을 읽는다)

## 요약

`examples/kv_history_divergence.rs`는 블록 폭 16부터 한 토큰씩 추가한 K/V와 블록으로 추가한 K/V가 바이트 단위로 다르다고 보고했지만, 그 차이가 반올림인지 내용 손상인지는 말하지 못했다. 손상 여부가 #2778의 재개 조건이다. 이 PR은 `docs/kv-contents-reproducer-spec.md`가 명세한 원소 단위 비교기를 추가하고, 그 경계를 GB10에서 보정한 뒤 Qwen3-0.6B-4bit에서 실행한다. 재현 가능한 `W >= 16` 실행은 모두 rounding-equivalent였으므로 코드 수정은 하지 않았고, temperature 0 문서와 #2778의 CHANGELOG known issues에 GB10 결과를 적었다. Metal은 측정하지 않았다.

## 1. 문제 정의

"반올림 규모"라는 이전 근거는 logit에 기대고 있었다. top-1 logit은 마진의 최대 5.5%만 소비했다. K/V 텐서 자체는 원소의 최대 74%가 달랐으므로, 바이트 수만으로는 쓰기 경로 버그를 확인하지도 배제하지도 못했다. #4121은 원소 단위 분류, 보정된 경계, 블록 폭에 따라 바뀌는 연산, survey의 Qwen3 행, 그리고 그 결과에 따른 수정 또는 문서화된 한계를 요구했다.

## 2. 기술적 결정

- **행 스케일이 아닌 채널 스케일.** `ulp_span`은 차이를 각 (head, head_dim 인덱스)의 전체 위치에 걸친 최대 크기에서의 bf16 한 단계로 나눈다. Qwen3의 K에는 최대 494인 이상치 채널이 있어서, 행 스케일에서는 그런 채널을 가진 행의 모든 원소에서 한 단계가 2.0이 되어 다른 원소의 차이를 가렸다.
- **경계 규칙.** 두 경계 모두 `W < 16` 보정 실행에서 나온 최대 span의 두 배 이상인 가장 작은 2의 거듭제곱이며, 행 이동 대조군보다 작게 유지한다. `ULP_BOUND = 256` (보정 최댓값 115, 이동 대조군 466~479). 두 arm의 입력이 같은 레이어 0에는 `ORIGIN_ULP_BOUND = 8` (보정 최댓값 4.0).
- **추가 규칙.** 잘린 원소 없음, 위치에 따른 `max_abs_delta` 증가 없음 (Kendall tau-b와 마지막 4분위 대 첫 4분위 비율), 두 arm에 같은 행이 기록됨, context 행은 바이트 동일. plain arm이 자기 자신을 재현하지 못한 실행은 분류하지 않고 `unreliable`로 보고하며 exit 1로 끝난다.
- **매 실행의 대조군.** 한 위치 밀린 행은 `corrupted`여야 하고, plain과 그 반복은 `equal`이어야 한다.

## 3. 결과 (GB10, CUDA 13.0, MLX pin `6371f1ce`, bf16 KV)

- 64 토큰의 `W = 16`, 32, 33과 결정적 SDPA를 쓴 448 토큰의 `W = 16`, 32: rounding-equivalent, 최대 span 111, 레이어 0은 최대 4.0, 증가 없음.
- 기본 환경의 448 토큰: unreliable. 캐시 위치 256을 넘으면 plain의 한 행 decode가 cuDNN을 타는데, cuDNN은 실행마다 같은 결과를 내지 않는다.
- CUDA의 커널 전환: attention은 query 4행에서 `sdpa_vector`를 벗어나고, 양자화 projection은 8행에서 `qmv`에서 `qmm_sm80`으로 바뀐다. 8과 16 사이의 단계는 없다.
- argmax 뒤집힘은 근소한 동점에서 일어난다 (마진 0.125 또는 0.25, top-1 이동 0.125~0.375). #2778의 35 logit 차이는 재현되지 않았다.

## 4. 검증

- `cargo test --release --features cuda --example kv_history_divergence`: 합성 텐서에 대한 이동 대조군과 반복 대조군을 포함해 12개 통과.
- `qwen3::` lib 테스트 13개와 default, deterministic, diag 모드의 `survey_block_vs_chain` 통과.
- `cargo clippy --release --features cuda --lib --example kv_history_divergence -- -D warnings`, `cargo fmt --check`, `make verify-used-by`, `make verify-benchmark-raw-logs`, `make verify-env-var-docs` 통과.

## 5. 알려진 한계

- Metal 결과는 열려 있다. M1 Pro에서 보인 `W = 8`과 `W = 16` 사이의 단계, 그 커널, 원래의 M1 Ultra 보고는 후속 이슈에서 추적한다.
- Qwen3의 int8과 Turbo KV arm은 범위 밖이었다.
- CHANGELOG 문장은 릴리스된 섹션(v0.10.0-beta.1, v0.8.1, v0.8.0)의 #2778 항목에 덧붙였다. #4121이 그 줄들을 지정했기 때문이다.
- 기록: `docs/benchmark_results/kv-history-classification-qwen3-gb10-2026-12-19.md`.
