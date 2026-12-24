# 기술 보고서: PR #4389 - 모든 MTP burst 첫 턴에서 prompt end 저장

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4351 후속, #4337 참조)
**언어**: Rust, 문서
**위험도**: 낮음 (Mellum, Nemotron-H, Qwen 3.5의 speculative MTP serving에서 prompt-cache snapshot 선택만 바뀜)

## 요약

첫 채팅 턴에는 history boundary가 없으므로 classic 서버는 prompt end 시점의 상태를 저장하고 end-of-generation entry는 저장하지 않는다(#3040). Qwen3.8-Flash-Next의 MTP burst는 #4228부터 같은 규칙을 따랐지만, Mellum, Nemotron-H, Qwen 3.5에서는 verify와 rollback이 쓴 end-of-generation entry를 여전히 저장했다. 턴 2를 위한 #1144 warm-up은 다음 history의 가장 긴 저장 prefix인 그 entry를 복원했고, 턴 2는 classic serving이 만들지 않는 상태에서 이어졌다. 이제 모든 MTP capture family가 B=1 slice와 legacy burst 양쪽에서 prompt end를 저장한다. gate 변경은 Mario Cho의 #4351 커밋이며, 이 PR은 family별 3턴 테스트, 문서, GB10 서버 비교를 더한다.

## 머지된 #4351과의 정리

이 PR이 리뷰 중일 때 #4351이 수정된 형태로 main에 머지되었고(e6c243250, 자체 `scheduler_burst_prompt_end_tests.rs` 포함), #4337도 함께 닫혔다. 이후 이 PR을 main과 병합하면서 두 쪽이 같은 동작을 표현하는 부분은 main의 코드를 따랐다. 이 PR이 여전히 더하는 것은 다음과 같다: legacy burst가 block width 2 이상이고 `mtp_capable_target`이 조합을 허용할 때만 prompt capture를 만든다(Qwen 3.5 off Metal처럼 거절된 조합은 더 이상 요청마다 prompt prefix를 복사하지 않는다). 이 규칙의 gate 테스트(`scheduler_burst_chat_turn_tests.rs`), main의 prompt-end 테스트에 추가한 store footprint 비교(snapshot과 state-checkpoint 엔트리 수와 바이트), 거절된 Qwen 3.5 조합 테스트, 그리고 `docs/CONTINUOUS_BATCHING.md`의 GB10 서버 결과다. 아래에 적힌 `scheduler_burst_first_turn_tests.rs`, 테스트 전용 tick-slice override, 일반화된 `mtp_burst_scheduler`는 main과 중복되어 제거했다. 2절의 측정은 정리 전에 그 테스트로 수행한 것이다.

## 1. 문제 정의

`mtp_prefill_captures_prompt_end`는 `Qwen4ExpVLM`만 매칭했고, legacy run-to-completion burst(`MLXCEL_MTP_TICK_SLICE=0`)는 Qwen4 arm에만 prefill capture를 넘겼다. 다른 family의 adapter는 이미 prefill segment가 끝날 때마다 capture를 호출하고 있었으므로, 빈틈은 scheduler gate와 이 family들의 legacy arm 다섯 곳(Qwen 3.5 text와 VLM, Nemotron-H text와 Omni, Mellum)에 있었다.

## 2. 측정 결과

tiny model scheduler 테스트, warm-up을 사이에 둔 3턴 채팅, classic 대 MTP, 각각 tick slice와 legacy burst(`override_mtp_tick_slice_for_test`)에서 실행:

| Family | gate를 Qwen4 전용으로 되돌림 | legacy arm에서 capture를 뺌 | gate 확장 |
|---|---|---|---|
| Mellum | 턴 1에서 실패: warm-up source `(Completion, 21)`, classic은 `(Completion, 16)` | tick slice는 통과, legacy burst 턴 1에서 실패: warm-up source `None`, classic은 `(Completion, 16)` | 통과 |
| Nemotron-H | 턴 1에서 실패: `(Completion, 21)` 대 `(Completion, 16)` | tick slice는 통과, legacy burst 턴 1에서 실패: `None` 대 `(Completion, 16)` | 통과 |
| Qwen 3.5 | 통과: tiny model은 모든 backend에서 MTP가 거절되어 모든 턴이 classic으로 실행 | 위와 같이 통과 | 통과 |

tiny Qwen 3.5 model의 linear-attention key head dim은 2다. `Qwen35Model::mtp_exactness_allows`는 Metal과 32의 배수인 key head dim(chain-parity gated-delta kernel)을 요구하므로 이 fixture는 Metal에서도 거절되며, 테스트는 backend가 아니라 `mtp_capable_target`으로 분기한다.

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
| `scheduler_burst_prompt_end_tests.rs` (main의 파일) | store footprint 비교와 거절된 Qwen 3.5 조합 테스트 추가; 이전의 `scheduler_burst_first_turn_tests.rs`는 중복이라 제거 |
| `scheduler/burst_prefill_capture.rs`, `scheduler_burst_chat_turn_tests.rs` | `legacy_burst_takes_prefill_capture`가 block width 2 이상과 `mtp_capable_target`을 요구, gate 테스트 포함 |
| `qwen3_5_mtp_yarn_tests.rs` | 두 번째 Qwen 3.5 drafter fixture 대신 `write_tiny_drafter`를 first-turn 테스트와 공유 |
| `scheduler_burst_snapshot_tests.rs` | `mtp_burst_scheduler`가 임의의 model로 classic 또는 MTP scheduler를 만듦 |
| `burst_donation.rs`, `prompt_end_snapshot.rs`, `scheduler.rs`, `speculative_finalize.rs`, `speculative_burst.rs`, `docs/CONTINUOUS_BATCHING.md` | 주석과 문서에 현재 규칙 반영 |

## 5. 검증

- GB10, CUDA release 테스트 바이너리, `MLX_ENABLE_TF32=0 --test-threads=1`: `scheduler_burst` 22개, `mtp_prefill_capture` 9개, `prompt_end` 7개, `burst_donation` 1개, `speculative_burst` 80개, `speculative_slice` 27개, `qwen3_5_mtp_yarn` 6개 테스트 통과. 3턴 테스트는 Qwen4 전용 gate를 되살리거나 Mellum과 Nemotron-H legacy arm에서 capture를 빼는 임시 스위치로도 실행했으며 결과는 2절에 있다. 이 스위치들은 PR에 포함되지 않는다.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --all -- --check`, `make verify-used-by` 통과.
- 보안 및 성능 검토: burst의 prompt-end capture는 classic snapshot과 같은 prompt-cache context, key, 메모리 gate를 거치고, 복사본은 live buffer를 공유하므로 첫 턴이 저장하는 entry의 비용은 classic과 같다. 3턴 테스트는 매 턴 뒤 store의 snapshot과 state checkpoint entry 수와 바이트도 비교하며, 두 scheduler에서 같다. legacy burst는 tick slice처럼 exactness gate를 통과한 뒤에만 capture를 만들므로, 거절된 pairing은 요청마다 prompt prefix를 복사하지 않는다. `scheduler_burst mtp_prefill_capture prompt_end burst_donation speculative_burst speculative_slice burst_prefill_capture`: 138개 통과.

## 6. 주의 사항과 후속 작업

- thinking off인 Mellum은 기본 모드에서 턴 3이 classic과 다르고 `MLXCEL_SDPA_DETERMINISTIC=1`에서는 일치한다(2절).
- Qwen 3.5 MTP는 Metal에서만 켜지며, tiny 테스트 model은 Metal에서도 거절된다(2절). 따라서 어떤 backend에서도 Qwen 3.5 burst를 구동하는 scheduler 테스트는 없고, 전체 비교 분기는 gate가 model을 허용하는 곳에서만 실행된다. Qwen 3.5 커버리지는 gate predicate, adapter의 prompt-end capture 테스트, 그리고 Mellum과 Nemotron-H 테스트가 구동하는 family 무관 scheduler 경로다. CUDA에서는 burst가 돌지 않으므로 이 문제가 생기지 않는다.
- Mellum MTP 두 arm 모두 턴 2에서, speculative 채팅 턴이 history-boundary snapshot을 저장하지 않았다는 프로세스당 1회 알림을 남겼다. 턴 2와 3은 warm-up entry에서 classic과 같은 수를 cache했다. 코드에서 읽은 원인: 턴 2는 history boundary에서 끝나는 warm-up의 `Boundary` entry를 채택했으므로 `history_boundary_split`이 capture를 만들지 않으며(채택한 prefix가 이미 boundary에 닿음, classic prefill도 같은 규칙), `burst_misses_history_boundary`는 채택한 prefix를 고려하지 않는다. 이 경우 알림은 false positive다. 이를 없애려면 두 경로의 burst 종료 시점에 채택 offset이 필요하며, 이 PR은 그 부분을 바꾸지 않는다.
- B>1 batched burst는 여전히 snapshot을 저장하지 않는다. 범위 밖이다.
