# 기술 보고서: PR #4389 - 모든 MTP burst 첫 턴에서 prompt end 저장

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4337을 닫음, #4351 기반)
**언어**: Rust, 문서
**위험도**: 낮음 (Mellum, Nemotron-H, Qwen 3.5의 speculative MTP serving에서 prompt-cache snapshot 선택만 바뀜)

## 요약

첫 채팅 턴에는 history boundary가 없으므로 classic 서버는 prompt end 시점의 상태를 저장하고 end-of-generation entry는 저장하지 않는다(#3040). Qwen3.8-Flash-Next의 MTP burst는 #4228부터 같은 규칙을 따랐지만, Mellum, Nemotron-H, Qwen 3.5에서는 verify와 rollback이 쓴 end-of-generation entry를 여전히 저장했다. 턴 2를 위한 #1144 warm-up은 다음 history의 가장 긴 저장 prefix인 그 entry를 복원했고, 턴 2는 classic serving이 만들지 않는 상태에서 이어졌다. 이제 모든 MTP capture family가 B=1 slice와 legacy burst 양쪽에서 prompt end를 저장한다. gate 변경은 Mario Cho의 #4351 커밋이며, 이 PR은 family별 3턴 테스트, 문서, GB10 서버 비교를 더한다.

## 1. 문제 정의

`mtp_prefill_captures_prompt_end`는 `Qwen4ExpVLM`만 매칭했고, legacy run-to-completion burst(`MLXCEL_MTP_TICK_SLICE=0`)는 Qwen4 arm에만 prefill capture를 넘겼다. 다른 family의 adapter는 이미 prefill segment가 끝날 때마다 capture를 호출하고 있었으므로, 빈틈은 scheduler gate와 legacy arm 세 곳에 있었다.

## 2. 측정 결과

tiny model scheduler 테스트, warm-up을 사이에 둔 3턴 채팅, classic 대 MTP:

| Family | gate를 Qwen4 전용으로 되돌림 | gate 확장 |
|---|---|---|
| Mellum | 턴 1에서 실패: warm-up source `(Completion, 21)`, classic은 `(Completion, 16)` | 통과 |
| Nemotron-H | 턴 1에서 실패: `(Completion, 21)` 대 `(Completion, 16)` | 통과 |
| Qwen 3.5 | 통과: Metal이 아니면 MTP가 거절되어 모든 턴이 classic으로 실행 | 통과 |

서버, GB10(driver 580.196.07), `MLXCEL_ENABLE_MTP_B1=1`, `--ctx-size` 없음, 턴 사이 3초 대기, temperature 0, 턴당 최대 96토큰, `"model"`은 디렉터리 이름, Mellum과 Nemotron의 drafter는 체크포인트 자신. 모든 행에서 MTP와 classic의 cached token 수가 모든 턴에서 같았으므로, 비교한 각 턴은 같은 cached prefix에서 이어졌다. "thinking off"는 `chat_template_kwargs.enable_thinking=false`를 보낸 것이다.

| 체크포인트 | 템플릿 | 모드 | 턴별 cached token | classic과 바이트 일치 | burst 증거 |
|---|---|---|---|---|---|
| `Mellum2.1-12B-A2.5B-Thinking-MTP` | 기본 | tick slice | 0, 92, 147 | 3/3 | 모든 턴에서 `Speculative burst completed`; 턴 1은 33토큰 entry로 `burst_prompt_end_snapshot`을 기록했고, classic의 `prompt_end_snapshot`도 같은 길이를 저장 |
| 같음 | 기본 | legacy burst | 0, 92, 147 | 3/3 | 같음, legacy arm에서 |
| 같음 | thinking off | tick slice와 legacy | 0, 33, 201 | 2/3: 턴 3이 52토큰, classic은 55토큰 | 모든 턴에서 burst, 턴 1에 39토큰 prompt-end entry |
| 같음 | thinking off, `MLXCEL_SDPA_DETERMINISTIC=1` | tick slice와 legacy | 0, 33, 201 | 3/3 | 모든 턴에서 burst |
| `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 기본 | tick slice와 legacy | 0, 0, 58 | 3/3 | 모든 턴에서 burst; 모든 답이 `reasoning_content`로 가서 턴 2는 답 토큰을 공유하지 않았고 cache도 없었음 |
| 같음 | thinking off | tick slice와 legacy | 0, 101, 177 | 3/3 | 모든 턴에서 burst; 턴 1은 classic의 `prompt_end_snapshot`과 같은 36토큰 `burst_prompt_end_snapshot`을 기록 |
| `qwen3.8-27b-4bit` + `qwen3.8-27b-mtp-bf16` | 기본 | tick slice와 legacy | 0, 68, 300 | 3/3 | 없음: CUDA에서 MTP가 거절됨(`MLXCEL_MTP_ALLOW_INEXACT=1`에서도). classic 대 classic 결과임 |

Mellum thinking off의 턴 3 차이는 snapshot 규칙 때문이 아니다. 두 서버는 같은 지점에서 같은 길이의 entry(39, 118, 201, 211토큰)를 저장하고 복원했으며, 각 서버를 다시 실행해도 자기 텍스트가 재현되었다. warm-up을 끄면 둘 다 118토큰 boundary에서 이어졌고 여전히 달랐다(52 대 49토큰). 같은 턴 3 프롬프트를 단일 cold 요청으로 보내면 두 서버 모두 같은 59토큰을 냈고, `MLXCEL_SDPA_DETERMINISTIC=1`에서는 채팅 전체가 일치했다. 이는 MLX가 행 수에 따라 고르는 attention kernel을 가리키며, 이 스위치가 그것을 고정한다(#4370). 어느 재개 forward가 다른 kernel을 고르는지는 추적하지 않았다. 기본 모드는 이 PR 이전처럼 이런 근소한 차이를 허용한다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| family별 opt-in을 유지하고 하나씩 추가 | 기각: 모든 capture family의 adapter가 이미 capture를 호출하며, 규칙은 classic과 같음 |
| **채택: prompt-end gate가 capture family를 따름** | `mtp_prefill_captures_snapshots` 하나가 두 capture를 결정 |
| 테스트 전용 seam으로 CUDA에서 Qwen 3.5 MTP 강제 | 기각: 실제 gate는 CUDA에서 MTP를 켜지 않으므로, 어떤 서버도 실행하지 않는 경로를 테스트하게 됨 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `scheduler/burst_prefill_capture.rs` | 두 gate가 `mtp_prefill_captures_snapshots`를 따름, 테스트 전용 opt-in 제거 (#4351) |
| `speculative_burst.rs` | Qwen 3.5, Nemotron-H, Mellum legacy arm이 `ctx.prefill_capture`를 넘김 (#4351) |
| `mtp_prefill_capture_adapter_tests.rs` | Mellum, Nemotron-H, Qwen 3.5의 prompt-end adapter 테스트 (#4351) |
| `scheduler_burst_first_turn_tests.rs` | family별 3턴 classic 대 MTP 비교 |
| `scheduler_burst_snapshot_tests.rs` | `mtp_burst_scheduler`가 임의의 model로 classic 또는 MTP scheduler를 만듦 |
| `burst_donation.rs`, `docs/CONTINUOUS_BATCHING.md` | 현재 규칙 반영 |

## 5. 검증

- GB10, CUDA release 테스트 바이너리, `MLX_ENABLE_TF32=0 --test-threads=1`: `scheduler_burst` 22개, `mtp_prefill_capture` 9개, `prompt_end` 7개, `burst_donation` 1개, `speculative_burst` 80개 테스트 통과. 3턴 테스트는 Qwen4 전용 gate를 되살리는 임시 스위치로도 실행했으며 결과는 2절에 있다. 이 스위치는 PR에 포함되지 않는다.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --all -- --check`, `make verify-used-by` 통과.

## 6. 주의 사항과 후속 작업

- thinking off인 Mellum은 기본 모드에서 턴 3이 classic과 다르고 `MLXCEL_SDPA_DETERMINISTIC=1`에서는 일치한다(2절).
- Qwen 3.5 MTP는 Metal에서만 켜진다. 3턴 테스트는 Metal에서 전체 비교를 실행하지만 이 PR에서는 그 분기를 실행하지 않았다. CUDA에서는 burst가 돌지 않으므로 이 문제가 생기지 않는다.
- Mellum MTP 두 arm 모두 턴 2에서, speculative 채팅 턴이 history-boundary snapshot을 저장하지 않았다는 프로세스당 1회 알림을 남겼다. 턴 2와 3은 warm-up entry에서 classic과 같은 수를 cache했다. 이 알림은 이 PR이 바꾸지 않는 boundary capture(#3922)에서 나오며, 더 조사하지 않았다.
- B>1 batched burst는 여전히 snapshot을 저장하지 않는다. 범위 밖이다.
