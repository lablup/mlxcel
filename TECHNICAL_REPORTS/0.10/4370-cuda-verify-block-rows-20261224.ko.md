# 기술 보고서: PR #4370 - CUDA verify block을 단일 토큰 decode와 일치

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4324를 닫음)
**언어**: Rust, 문서
**위험도**: 낮음 (CUDA에서 `MLXCEL_SDPA_DETERMINISTIC=1`일 때 verify block 안에서만 동작)

## 요약

CUDA에서는 모델이 자기 자신을 drafter로 쓰면 `MLXCEL_SDPA_DETERMINISTIC=1`을 켜도 greedy 텍스트가 달라질 수 있었다. MLX가 attention과 양자화 곱의 kernel을 행 수에 따라 고르기 때문에 verify block의 logit이 block 폭에 따라 달라진 것이 원인이다. 이제 이 스위치를 켜면 공유 layer가 block의 각 행을 decode 스텝과 같은 kernel로 계산한다. 4-bit dense 체크포인트 10개가 측정한 모든 폭에서 단일 토큰 decode와 바이트 단위로 같다. 기본 동작은 바뀌지 않는다.

## 1. 문제 정의

`ernie-4.5-0.3b-4bit`가 자기 자신을 drafter로 쓰면 이슈의 두 프롬프트 모두에서 일반 decode와 다른 텍스트가 나왔다. drafter의 제안은 target이 고를 토큰과 같을 때만 채택되므로, 차이는 target의 logit에서 생긴 것이다.

## 2. 측정 결과

GB10, 스위치 켬, 프롬프트 길이 8, 250, 600, 1020, 2100토큰. 결과는 모든 길이에서 같다.

| 폭 | ERNIE 4.5에서 처음 달라지는 연산 | 원인 |
|---|---|---|
| 2, 3 | 없음 | |
| 4, 7 | layer 0 attention | `sdpa_vector`는 query가 4행 미만일 때만 쓰인다 |
| 8, 9, 16 | layer 0 `q_proj` | 8행부터 `qmv` 대신 `qmm_sm80`이 쓰인다 |

Gemma 2와 MiniCPM3는 2행부터 달랐다. 두 모델은 causal mask를 직접 만들어 넘기는데, `sdpa_vector`는 mask 배열을 받지 않는다.

스위치를 켠 상태의 drafter 처리량 중앙값은 309.5 tok/s에서 302.8 tok/s가 되었다(각 12회, 범위 207.7~328.8과 206.2~320.3, 다른 빌드가 함께 실행 중).

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| ERNIE만 수정 | 기각: 모든 dense 계열이 같은 kernel을 쓴다 |
| block을 항상 나누어 계산 | 기각: 기본 설정은 속도를 위해 near-tie 차이를 허용한다 |
| attention을 3행씩 계산 | 기각: 1행 attention은 key가 1024개를 넘으면 two-pass로 바뀌는데, 3행 묶음이 그 경계에 걸칠 수 있다 |
| fused QKV launcher를 개별 연산으로 대체 | 기각: Phi-3.5에 적용해 보니 8행부터 여전히 달랐다 |
| **채택: `Engine::verify`가 여는 scope 안에서 공유 layer가 나누어 계산** | 양자화 곱은 최대 7행씩, attention은 1행씩 계산한다 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `row_invariant.rs` | `DecodeRowsScope`와 양자화 곱, fused QKV launcher, attention의 행 분할 |
| `layers.rs`, `lib.rs`, `gemma.rs`, `gemma2.rs` | 공유 projection, fused MLP, QKV launcher, `causal_attention`에 행 분할 적용 |
| `utils.rs` | scope 안에서는 mask 생성 함수가 일반 causal mask를 만들지 않는다 |
| `engine/speculative.rs` | `Engine::verify`가 scope를 연다 |
| `ernie4_5.rs` | 측정용 capture 지점 |
| `tests/cuda_verify_block_rows.rs` | block logit을 단일 토큰 결과와, drafter를 쓴 텍스트를 일반 텍스트와 비교 |

## 5. 검증

- `cuda_verify_block_rows`는 변경 전에는 폭 4, 7, 8, 9, 16에서 실패했고 변경 후에는 통과한다. 합성 가중치와 `ernie-4.5-0.3b-4bit` 모두에서 확인했다.
- 스위치를 켜면 이슈의 두 프롬프트에서 drafter를 쓴 텍스트가 일반 텍스트와 같다. 두 설정의 일반 텍스트와 스위치를 껐을 때의 drafter 텍스트는 이전 바이너리의 출력과 같다.
- `mlxcel-server`의 채팅 응답 3개가 drafter 사용 여부와 관계없이 같다.
- main과 core crate의 clippy, fmt, 환경 변수 문서 검사를 통과했다.

## 6. 한계와 후속 작업

- 양자화하지 않은 곱과 mixture-of-experts layer는 여전히 폭에 따라 달라진다. `llama-3.2-1b-instruct-bf16`, head가 양자화되지 않은 `gemma-2b-4bit`와 `qwen3-8b-nvfp4`, 그리고 `ernie-4.5-21b-a3b-pt-4bit`가 해당한다.
- LongRoPE 기준 위치(Phi-3.5는 4096)에 걸친 Phi-3 block은 모든 행에 같은 회전 table을 쓰지만, 단일 토큰 decode는 토큰마다 table을 고른다. 코드를 읽어 확인한 문제로, 이 PR 이전부터 있었고 스위치와 관계없이 생긴다.
- sliding window를 넘었거나 sink가 있는 attention, 양자화 KV cache 모드, pool 기반 paged attention을 쓰는 서버 decode는 측정하지 않았다.
- 긴 context의 처리량은 측정하지 않았다.
- Metal과 ROCm에서는 실행하지 않았다.
