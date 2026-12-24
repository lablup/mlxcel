# 기술 보고서: PR #3719 - CUDA에서 디코드 그래프 재생을 lookahead 파이프라인에 올리기

**작성일**: 2026-12-03
**상태**: 열린 드래프트 (#3669의 1부, 이슈는 열린 채로 유지, 에픽 #3671의 일부)
**언어**: Rust (스케줄러 틱 라우팅, 새 `graph_pipeline` 스케줄러 모듈, 엔진 submit 경로, 메트릭), C++ (pinned readback을 동반한 비동기 그래프 launch, 디바이스에서 채우는 스텝 입력 스테이징), Markdown (스케줄러 문서와 환경 변수 문서)
**위험도**: 중간. CUDA에서 #632 lookahead 파이프라인이 돌릴 수 있는 디코드 그래프 틱은 이제 스텝 n의 토큰을 읽기 전에 스텝 n+1의 그래프를 launch한다. 그 launch의 배열은 커널이 돌기 전에 평가 완료로 표시된다. 이는 같은 스트림의 소비자에게만 안전하므로, 진행 중인 스텝을 버리는 모든 경로가 먼저 그 스텝을 기다려야 한다. 리뷰에서 기다리지 않는 drop 지점 네 곳(MEDIUM 한 건)이 발견되어 수정되었다. 이 PR은 기본 라우팅도 바꾼다. 예전에 eager lookahead 파이프라인에서 돌던 다중 행 틱이 이제 파이프라인된 그래프 재생으로 돈다. 재생 가능한 스텝 구조는 eager 구조와 항상 같은 방식으로 반올림하지는 않는다. 끄는 스위치: `MLXCEL_DECODE_GRAPH_PIPELINE=0`은 #3668의 라우팅을 그대로 되돌린다. Metal, ROCm, CPU에서는 이 경로에 닿을 수 없다.

## 요약

#3714(#3668 종료)는 조건을 만족하는 CUDA 디코드 스텝을 캡처한 그래프의 launch로 답했지만, 재생은 동기식이었다. launch하고, 샘플링된 토큰을 기다린 뒤, GPU가 노는 동안 스텝의 호스트 작업을 했다. GB10에서는 이 때문에 다중 행 재생이 eager lookahead 파이프라인보다 느렸다. 그래서 #3714는 다중 행 틱을 기본으로 파이프라인에 남겼고, 파이프라인된 재생은 만들지 않은 항목으로 적었다.

이 PR은 디코드 그래프 재생을 기존 lookahead 상태 기계 위에서 돌린다. GPU가 스텝 n+1의 그래프를 실행하는 동안 호스트는 스텝 n을 커밋한다(stop 검사, detokenization, 스트리밍). 스텝 n+1의 입력 토큰은 스텝 n이 샘플링한 토큰이며, 디바이스 간 복사로 영구 스텝 입력 버퍼에 들어간다. 그래서 파이프라인된 스텝은 동기식 스텝과 같은 키를 갖고 같은 그래프를 재생한다. 스텝 n의 토큰은 그래프마다 두 개 있는 pinned readback 슬롯 중 하나로 돌아오며, 시퀀스 번호로 보호된다. 모든 teardown(끝나는 행, admission, preemption, 바뀐 id 집합)은 진행 중인 스텝을 기다리고, 투기적 append를 되돌린 뒤, 틱을 동기식 재생으로 다시 돌린다.

이 PR은 #3669의 항목 1만 다룬다. 스텝 N+2에서 합류하는 admission, 스레드 밖 detokenization과 스트리밍, 호스트 읽기 감사의 대부분은 남아 있다(5.5절). GB10에서 파이프라인된 재생은 모든 테스트와 서버 비교에서 동기식 재생, 그리고 `MLXCEL_DECODE_GRAPHS=eager` 경로와 토큰이 같았다. 3.4절의 시간 수치는 공유 GB10 호스트에서 나온 참고치다. 이 리포트의 어떤 수치도 B200 측정이 아니다.

## 1. 문제

#3714 2.6절과 `docs/CONTINUOUS_BATCHING.md`의 디코드 그래프 절은 GB10에서 Llama 3.2 1B로 동기식 재생의 비용을 측정했다. eager lookahead 파이프라인은 4행과 8행에서 초당 134, 100 스텝을 디코드했고, 재생은 126, 95였다. 단일 행은 재생이 더 빨랐다(206 대 180). 재생은 호스트 launch 비용 대부분을 없앴지만, 한 스텝의 호스트 작업과 다음 스텝의 GPU 작업을 겹치는 파이프라인의 이점을 포기했다. 4행과 8행에서는 그 겹침의 가치가 더 컸다. 그래서 #3714는 `MLXCEL_DECODE_GRAPHS=always`일 때만 다중 행 틱을 재생했고, 5.2절과 5.4절에 파이프라인된 재생을 만들지 않은 항목으로 적었다.

이슈 #3669는 디코드에서 호스트와 GPU 작업을 겹치기 위해 네 가지를 요구했다.

1. 디바이스 측 토큰 피드백과 비동기 readback을 갖춘 그래프 재생 lookahead.
2. 파이프라인을 해체하지 않고 스텝 N+2에서 합류하는 admission.
3. 스레드 밖 detokenization과 스트리밍.
4. 스텝 루프에 남은 동기식 호스트 읽기의 감사.

이 PR은 항목 1과 항목 4의 일부를 구현한다(4절).

## 2. 설계

### 2.1 라우팅

`BatchScheduler::graph_pipeline_tick`은 이미 디코드 그래프 틱인 틱이 동기식 재생 대신 그래프용으로 armed된 엔진으로 lookahead 파이프라인에서 돌지 정한다. 조건은 `pipelined_graphs()`(모드가 검증 없이 재생하고 `MLXCEL_DECODE_GRAPH_PIPELINE`이 꺼져 있지 않음)와 `lookahead_params_with(seq_ids, true)`다. 파이프라인은 eager 스텝에서 켜지는 조건에서만 켜진다. `--max-kv-size` 한도가 없고(단일 슬롯 `--ctx-size` launch도 이 값을 설정한다), 투기적 디스패치가 없고, 어떤 행에도 루프 감지가 없고, batched fused 샘플링 게이트를 통과하고, 모든 행이 투기적 append를 되돌릴 수 있어야 한다. 다음 스텝을 prime하려면 `lookahead_safe()`도 필요하다. 대기 중인 admission, chunked-prefill 끼워 넣기, 대기 중인 preemption이 없어야 한다.

`pipeline_from(env, mode)`는 이 게이트의 순수 함수 형태다. `DecodeGraphMode::pipelines()`는 `Replay`와 `ReplayAlways`에서만 참이므로 `eager`와 `verify`는 파이프라인하지 않는다. `mode_from`은 CUDA가 아닌 모든 백엔드에서 `Off`를 돌려주므로, Metal, ROCm, CPU에서는 환경 변수와 관계없이 결과가 거짓이다. `pipelined_replay_is_cuda_only_and_has_a_kill_switch`가 이를 시험한다.

### 2.2 Submit

스텝 n+1은 `Engine::submit_graph_padded`를 통해 재생 가능한 구조로 만들어진다. 캡처된 그래프와 맞으면 `StepGraph::launch_async`가 그래프를 launch하고, 같은 스트림에 출력 0(샘플링된 토큰)을 그래프의 pinned 슬롯 두 개 중 하나로 옮기는 `cudaMemcpyAsync`와 그 뒤의 `cudaEventRecord`를 큐에 넣는다. 아무것도 기다리지 않는다. 스텝의 배열은 그래프에서 곧바로 adopt된다. 이 배열은 스텝의 커널이 돈 뒤에 값을 가지며, 스트림의 이후 소비자는 모두 그것을 기다린다. 호스트에서 MLX로 읽는 일은 없다. 아직 어떤 그래프와도 맞지 않는 스텝은 예전처럼 평가되거나 캡처되므로, submit이 돌아올 때 이미 완료되어 있다(`StepTokens::Host`).

### 2.3 디바이스에서의 피드백

스텝 n+1의 입력 토큰은 스텝 n이 샘플링한 토큰이다. `lookahead_feed_input`은 `step_inputs::stage_i32_from_device`를 호출하고, 이 함수는 스텝 n의 토큰 배열 앞부분을 영구 스텝 입력 버퍼의 토큰 슬롯으로 옮기는 디바이스 간 복사를 등록한다. 복사는 `upload()`에서 스텝의 호스트 바이트 다음, 슬롯 이벤트 전에 발행된다. 스테이징된 뷰는 같은 shape에 `stage_i32`가 주는 레이아웃과 정확히 같으므로, 디바이스에서 채운 스텝은 호스트에서 스테이징한 스텝과 같은 키로 해시되어 같은 그래프를 재생한다. 피드를 스테이징할 수 없으면(활성 스텝 없음, 공간 부족, 아직 버퍼가 없는 소스, 다른 item 크기, 연속이 아닌 소스) 호출자는 eager 파이프라인이 늘 쓰던 지연 cast로 돌아간다.

### 2.4 수집과 슬롯 보호

`read_lookahead`가 스텝 n의 토큰을 읽는다. 파이프라인된 재생이면 `PendingTokens::wait`를 호출하는데, 이 함수는 그 스텝의 이벤트만 기다리고(그동안 스텝 n+1은 계속 돈다) pinned 슬롯에서 복사한다. 동시에 진행 중인 스텝은 최대 두 개이므로 그래프당 슬롯 두 개면 충분하다. launch마다 슬롯별 시퀀스 번호를 기록하고, `wait_read`는 지정한 슬롯을 이후 launch가 다시 썼으면 예외를 던진다. 그래서 오래된 읽기는 다른 스텝의 토큰으로 답하지 않고 거부된다. `wait_read`는 출력보다 큰 읽기도 거부하며, 슬롯 크기는 가장 큰 출력 이상인 `pinned_bytes_`로 정해진다. 슬롯과 이벤트는 그래프의 첫 비동기 launch에서 `cudaHostAlloc`으로 할당되고, 그래프 소멸자는 해제 전에 두 이벤트를 동기화한다. `PendingTokens`는 `MlxStepGraphRead`의 `shared_ptr`로 그래프를 붙잡으므로, 읽기가 남은 상태에서 LRU eviction이 일어나면 소멸자가 미뤄진다.

### 2.5 teardown은 진행 중인 스텝을 기다린다

나머지는 #632 상태 기계 그대로다. 스텝 n에서 멈추는 행(길이, 시퀀스 끝, stop 문자열, 취소), admission, preemption, 바뀐 id 집합은 `quiesce_lookahead`를 호출해 진행 중인 스텝을 읽지 않고 기다린다. 그 뒤 `apply_lookahead_trim`이 투기적 append를 되돌리고 틱은 동기식으로 다시 돈다. 그래프 틱이면 그 재실행은 동기식 재생이다. 읽지 않고 버리는 저장된 lookahead는 `unwind_stored_lookahead`를 거친다. 이 함수는 대기 중인 재생을 먼저 기다리고(오류가 나면 그래프를 끄고 평가 실패로 집계) 그 뒤에 trim한다(리뷰 수정 95b188d46, 5.1절).

### 2.6 Gemma 4 행은 그래프 틱에서만 합류한다

eager 파이프라인은 스케줄러가 정확히 되돌릴 수 없는 상태를 가진 행을 거부한다. `Engine::pool_layer_state_unwinds`는 행의 모든 레이어가 pool 기반 레이어 상태일 때 참이며, CUDA에서 기본 paged sliding 상태를 쓰는 Gemma 4가 이에 해당한다. pool의 블록 테이블은 기본 `rewind_layer_state`를 통해 투기적 append를 정확히 되돌린다. `lookahead_params_with`는 `graph_tick`이 참일 때만 이런 행을 받으므로, Gemma 4 행은 그래프 틱에서 파이프라인되고 eager 경로에서는 예전처럼 동기식으로 남는다. 리뷰 수정 8a420e459는 armed 틱의 prime이 그래프 스텝이 아닌 것으로 드러난 경우(틱 중간에 그래프가 꺼지거나, 상한에 걸리거나, 중단된 경우)를 닫는다. 그런 행은 이제 eager 투기적 append로 prime되지 않고 prime 없이 남는다.

### 2.7 eager lookahead는 그래프 틱에 들어가지 않는다

그래프 틱 밖에서 prime된 lookahead는 eager 스텝 구조로 돌았고, 이 구조는 재생 가능한 구조와 같은 방식으로 반올림하지 않는다(#3714 4.2절). 그 토큰을 파이프라인된 그래프 틱에 넣으면 두 구조가 섞였고, 긴 실행에서 동기식 재생과 비슷한 확률의 토큰 하나만큼 어긋났다. 9bd22bb34는 파이프라인된 그래프 틱이 그런 lookahead를 먼저 되돌리게 하고, 56de0069e는 다음 파이프라인 그래프 틱이 어차피 되돌릴 unarmed prime을 아예 하지 않게 한다.

### 2.8 CUDA에서 다중 행 재생이 이제 기본이다

이 영역에서는 서로 다른 두 스텝 구조가 모두 "eager"라고 불리며, 동작도 다르다.

- **`MLXCEL_DECODE_GRAPHS=eager` 경로**는 재생 가능한 구조를 재생하지 않고 평가한 것이다. 3절의 모든 테스트와 서버 비교에서 파이프라인된 재생은 이 경로와 토큰 단위로 같다.
- **eager lookahead 스텝**은 #632 파이프라인 위에서 도는 main의 일반 디코드 스텝이다. 계획 모양이 다르므로(fused 하한 아래에서 gather 경로, 스텝별 chunk 계획) 마지막 비트의 반올림이 재생 가능한 구조와 다를 수 있다.

이 PR 전에는 eager lookahead 파이프라인이 돌릴 수 있는 다중 행 틱이 eager lookahead 스텝에 남았다. 파이프라인이 켜지면 이런 틱은 파이프라인된 그래프 재생으로 돈다. #3714는 재생 가능한 구조와 그래프 꺼짐을 비교해 토큰이 항상 같지는 않다고 측정했다(Llama, 고정하지 않은 상태에서 서버 행 20개 중 17개). 3.3절의 main 바이너리 비교에도 같은 효과가 보인다. Llama는 main 기본값과 8개 중 7개, `MLXCEL_DECODE_GRAPHS=always`인 main과 8개 중 8개가 같았다. 이는 다른 한 행을 파이프라인이 아니라 구조 탓으로 보는 근거가 된다. `MLXCEL_DECODE_GRAPH_PIPELINE=0`은 main의 라우팅을 되돌린다.

### 2.9 끄는 스위치, 실패, 관측

- `MLXCEL_DECODE_GRAPH_PIPELINE`은 `step_graph::pipeline_requested`가 한 번 읽는다. `0`, `false`, `off`, `no`(앞뒤 공백 제거, 대소문자 무시)는 끄고, 그 밖의 값은 켜 둔다. 끄면 #3668의 라우팅으로 돌아간다. 재생은 동기식이고, 파이프라인이 돌릴 수 있는 다중 행 틱은 eager lookahead 스텝에 남는다.
- 파이프라인된 재생의 토큰을 기다리다 CUDA 오류가 나면 그 스텝의 행들은 동기식 readback 실패처럼 실패하고, 해당 엔진의 그래프가 꺼진다.
- `/metrics`에 `mlxcel_batch_decode_graph_pipelined_replays_total`이 추가된다. 이전 스텝의 토큰을 읽기 전에 launch된 재생의 수이며, CUDA가 아니면 0이다.
- CUDA가 아닌 빌드의 C++ stub에서 `launch_async`와 `wait_read`는 예외를 던지고, `stage_i32_from_device`는 null을 돌려준다. CUDA가 아니면 그래프 틱이 없으므로 어느 것도 호출되지 않는다.

### 2.10 스텝별 토큰 예산(#3717)과의 상호작용

#3717은 이 PR이 열려 있는 동안 main에 병합되었고, e52e24166에서 브랜치로 병합되었다. prefill 조각을 계획한 예산 스텝은 `execute_decode_step` 전에 `discard_lookahead`를 호출하므로, 행이 바뀌기 전에 진행 중인 재생을 기다리고 되돌린다. prefill이 대기 중이면 `lookahead_safe()`가 거짓이므로 admission 중에는 아무것도 prime되지 않는다. PR 본문의 서버 smoke가 이 조합을 다룬다(3.2절). 리뷰어는 스케줄러 테스트 하네스가 `BudgetedStep`을 구동하지 않으므로 예산 스텝 경로를 코드 읽기로만 확인했다.

## 3. 검증 (GB10, sm_121, 공유 호스트)

모든 GPU 실행은 GB10에서 `gpu-lock` 아래 `--test-threads=1`로 했다.

### 3.1 세 경로 스케줄러 테스트

`scheduler_decode_graph_pipeline_tests.rs`(테스트 8개, ignored, GPU와 체크포인트 필요)는 같은 요청을 세 경로로 돌린다. 파이프라인된 재생, 동기식 재생(`PIPELINE=0`과 `GRAPHS=always`), 평가한 재생 가능 구조(`GRAPHS=eager`)다. 세 경로의 토큰, 텍스트, 종료 사유가 같아야 한다. 매 틱 뒤 살아 있는 각 행의 레이어 0 KV 길이는 프롬프트 더하기 커밋된 토큰 빼기 1이어야 하고, 저장된 lookahead가 그 행을 포함하면 1을 더한다. 테스트는 이 검사가 진행 중인 스텝이 있을 때와 없을 때 모두 실행되었음을 확인한다.

| 테스트 | 시험하는 내용 |
|---|---|
| `rows_that_stop_with_the_next_step_in_flight_match_the_synchronous_path` | `max_tokens` 17/30/44/64를 엇갈려 주어, 스텝이 진행 중인 동안 배치가 한 행으로, 다시 0행으로 줄어든다 |
| `a_stop_string_with_the_next_step_in_flight_matches_the_synchronous_path` | 다음 스텝이 launch된 상태에서 stop 문자열이 맞는다 |
| `a_cancellation_with_the_next_step_in_flight_matches_the_synchronous_path` | 틱 20에서 취소 |
| `a_single_row_pipelines_to_its_length_limit` | 한 행이 길이 한도까지 |
| `eight_and_padded_rows_pipeline_what_they_evaluate` | 8행, 그리고 버킷 8로 패딩된 5행 |
| `rows_that_stop_after_the_window_slid_match_the_synchronous_path` | 1024 윈도로 1024 토큰을 넘기는 실행(리뷰 수정) |
| `a_discarded_in_flight_replay_is_waited_for_and_its_failure_counted` | 버려지는 진행 중 재생에 주입한 실패(리뷰 수정) |
| `an_armed_tick_that_is_not_a_graph_step_does_not_prime_a_graph_only_row_eagerly` | armed fallback. 보호 코드 없이는 Gemma 4 12B에서 실패한다(리뷰 수정) |

최종 head에서 Llama 3.2 1B 4bit와 Gemma 4 12B 4bit 모두 8개 중 8개가 통과했다.

### 3.2 서버 smoke (greedy 동일성)

브랜치의 release `mlxcel-server`를 기본 launch에 `--parallel 8 --metrics`로 띄우고, 경로마다 동시 채팅 요청 8개(각 64 토큰, temperature 0)를 보냈다. 기준 경로는 같은 바이너리에 `MLXCEL_DECODE_GRAPH_PIPELINE=0`을 준 것이다. 모든 요청이 `length`로 끝났다.

| 모델 | `PIPELINE=0 GRAPHS=always` 대비 | `GRAPHS=eager` 대비 | `GRAPHS=0` 대비 | 파이프라인된 재생 (기본 경로) |
|---|---|---|---|---|
| Llama 3.2 1B 4bit | 8/8 | 8/8 | 8/8 | 62개 중 61개 |
| Gemma 4 12B 4bit | 8/8 | 실행 안 함 | 4/8 (paged 구조 대 그래프 꺼짐, #3714에서 알려진 차이) | 62개 중 61개 |
| Gemma 4 e2b 4bit | 8/8 | 실행 안 함 | 8/8 | 0 (그래프 대상 아님, 3.6절) |

토큰 예산(#3717)을 병합한 상태: Llama 3.2 1B에 `--max-num-batched-tokens 256`을 주고 0, 120, 240 단어 프롬프트의 요청 8개를 0.3초 간격으로 보냈을 때, 파이프라인과 `PIPELINE=0`이 8개 중 8개 같았고 두 로그 모두 오류가 없었다. 파이프라인 경로는 재생 379개 중 358개를 파이프라인했고 예산 혼합 스텝 8개를 돌렸다. 반복 실행도 같은 8개 출력을 냈다. `budgeted_steps_decode_and_prefill_together_on_a_real_model`은 파이프라인을 켜고 끈 두 경우 모두 통과했고, 요청 4개 모두에서 classic과 예산 경로 사이의 어긋남이 없었다.

### 3.3 main 바이너리와 비교

origin/main beedecbb1(#3714와 #3717 포함)에서 빌드한 `mlxcel-server`와 브랜치 최종 head를 기본 launch로, 같은 greedy 요청 8개로 비교했다.

| 모델 | 브랜치 기본값 대 main 기본값 | 브랜치 기본값 대 main `GRAPHS=always` | 재생 (main 기본값 / 브랜치) |
|---|---|---|---|
| Llama 3.2 1B 4bit | 7/8 (6번 행 다름) | 8/8 | 0 / 62 (61개 파이프라인) |
| Gemma 4 12B 4bit | 8/8 | 실행 안 함 | 60 / 62 (61개 파이프라인) |

main 기본값은 Llama의 다중 행 틱을 eager lookahead 스텝에 두고 하나도 재생하지 않으므로, 브랜치 기본값은 그 스텝을 재생 가능한 구조로 바꾼다. 재생을 강제한 main과는 8개 중 8개가 같으며, 이것이 2.8절의 대조 실험이다. Gemma 4 12B는 main에서도 이미 동기식으로 재생되었고 결과가 같다.

Llama의 브랜치 기본값은 자기 `GRAPHS=0` 경로와는 8개 중 8개(3.2절), main 기본값과는 8개 중 7개가 같았다. 둘 다 측정된 그대로 적는다. 두 비교는 바이너리와 라우팅이 모두 다르고, 이 실행으로는 6번 행의 차이를 둘 중 무엇이 만들었는지 분리할 수 없다.

### 3.4 참고용 시간 (벤치마크 아님)

두 라운드를 교차한 한 쌍, Llama 3.2 1B 4bit, `--parallel 8`, 요청당 256 토큰. 처리량은 prefill을 포함한 요청 묶음 전체의 벽시계 시간 기준이다. 호스트: 다른 작업 때문에 load average 5.5, 가용 메모리 106 GiB. 기준은 `MLXCEL_DECODE_GRAPH_PIPELINE=0`인 브랜치이며, 이 설정에서는 다중 행 틱이 동기식 재생이 아니라 eager lookahead 파이프라인(main의 기본 라우팅)에서 돈다.

| 동시성 | 파이프라인, 라운드 1/2 | `PIPELINE=0`, 라운드 1/2 | 평균 비율 |
|---|---|---|---|
| 4 | 490.0 / 487.4 tok/s | 436.1 / 438.4 tok/s | 약 1.12 |
| 8 | 809.2 / 808.9 tok/s | 620.6 / 638.4 tok/s | 약 1.29 |

null 경로가 없고, n은 2 라운드이며, 호스트를 공유했다. 따라서 이 수치는 이 설정의 GB10에서 방향이 유리하다는 것만 말해 준다.

### 3.5 테스트

출처마다 다른 커밋에서 실행했으므로 개수가 다르다.

- **PR 본문, 최종 head.**
  - Core(`mlxcel-core`, 필터 `step_graph step_inputs decode_graphs`): 44개 통과. 새 테스트 `a_pipelined_replay_feeds_the_next_step_on_the_device`, `a_device_feed_needs_an_evaluated_source_of_the_same_item_size`, `pipelined_replay_is_cuda_only_and_has_a_kill_switch`, `a_flush_after_an_early_upload_keeps_a_device_fed_region` 포함.
  - 파이프라인 테스트: Llama 3.2 1B 4bit와 Gemma 4 12B 4bit 모두 8개 중 8개.
  - 기존 `scheduler_decode_graphs_tests`(재생 경로가 이제 파이프라인되며 eager뿐 아니라 동기식 재생 경로와도 비교, `the_default_mode_pipelines_multi_row_replays`가 예전 yield 테스트를 대체): Llama 3.2 1B 4bit 22개 중 22개, Gemma 4 12B 4bit는 선택한 부분 집합(버킷 1/3/4, admission, logit bias, speculative, 기본 모드, 파이프라인 테스트) 14개 중 14개.
  - 계약 검사(`verify-versions`, `verify-kernel-dtype-keys`, `verify-used-by`, `verify-env-var-docs`, `verify-kernel-port-dispatch`, `verify-llama-compat`, `verify-report-layout`, `verify-binary-assets`, `verify-windows-paths`), `mlxcel`과 `mlxcel-core`에 대한 `--features cuda` 범위 clippy, PR 파일의 `cargo fmt`, 기본 feature `cargo check`(CUDA가 아닌 stub 컴파일) 통과.
- **pr-reviewer, 8a420e459.** core 필터 통과, 수정 없이는 실패하는 flush 테스트 포함. `scheduler_decode_graphs_tests`가 Llama 3.2 1B 4bit에서 통과(18개와 파이프라인 테스트 8개). Gemma 4 12B 4bit에서 파이프라인 테스트 8개 전부와 admission, 기본 모드 테스트 통과.
- **pr-security-checker, 8a420e459.** 코드 변경 없음, 테스트 개수 보고 없음.

### 3.6 Gemma 4 e2b는 그래프 대상이 아니다

`gemma-4-e2b-it-4bit`에는 KV를 공유하는 레이어가 20개 있으므로 `Engine::graph_rows`가 그 행을 거절한다("a row keeps KV outside the paged pool, or the bucket is over the cap"). 이 PR은 그 게이트를 바꾸지 않으며, e2b에서 파이프라인은 켜지지 않는다. 위의 Gemma 4 그래프 근거는 #3714가 검증에 쓴 모델인 12B 4bit에서 나왔다. e2b 서버 smoke는 기본 경로가 바뀌지 않았다는 것만 확인한다.

## 4. 이슈 대비 범위

| #3669 항목 | 상태 | 이유 |
|---|---|---|
| 1. 그래프 재생 lookahead, 디바이스 측 피드백, 비동기 readback | 구현, CUDA 기본값 | |
| 2. teardown 없이 스텝 N+2에서 admission 합류 | 구현 안 함 | admission은 여전히 파이프라인을 해체한다. 합류는 `apply_lookahead_trim`의 멤버십 불변식을 바꾸고 `admission.rs`를 건드리는데, 같은 wave에서 형제 이슈 #3670이 그 파일을 수정하고 있었다. admission 테스트는 이제 파이프라인 경로로 돈다. |
| 3. 스레드 밖 detokenization과 스트리밍 | 구현 안 함 | `finish.rs` 소유권을 바꾸는 별도 변경이다(`decode_state`, `bounds`, `response_tx`가 출력 스레드로 옮겨 간다). 요청 4개의 멀티바이트 UTF-8 인수 테스트도 구현하지 않았다. 항목 1로 detokenization은 이미 스케줄러 스레드에서 다음 스텝의 GPU 작업과 겹친다. |
| 4. 동기식 호스트 읽기 감사 | 일부 | 파이프라인된 그래프 틱에서 스텝 루프의 읽기는 pinned 슬롯 대기(`read_lookahead`)와 teardown 대기(`quiesce_lookahead`)이며, 정상 경로의 `try_eval` 호출 두 개를 대체한다. eager 파이프라인은 지연 배열에 대한 `read_lookahead_tokens`를 그대로 쓴다. `step_rows.rs`와 `speculative_finalize.rs`는 바뀌지 않았다. |

## 5. 남은 항목

### 5.1 리뷰 후속 조치

pr-reviewer는 MEDIUM 세 건을 찾았고 모두 테스트와 함께 수정되었다. pr-security-checker는 CRITICAL, HIGH, MEDIUM을 찾지 못했고 코드를 바꾸지 않았다.

| 커밋 | 발견 사항 | 테스트 |
|---|---|---|
| 95b188d46 | `discard_lookahead`, `run_lookahead_tick`의 오래된 id 집합 분기, 동기식 그래프 분기, prompt-lookup 틱의 오래된 분기가 대기 중인 재생을 기다리지 않고 trim했다. 그 launch의 CUDA 오류가 나중의 무관한 평가에서 드러났고, 그래프는 켜진 채였으며, adopt된 배열에는 이벤트가 없다. 이 지점들은 이제 먼저 기다리는 `unwind_stored_lookahead`를 거친다. | `a_discarded_in_flight_replay_is_waited_for_and_its_failure_counted`, `rows_that_stop_after_the_window_slid_match_the_synchronous_path` |
| f114564fe | 같은 스텝의 두 번째 업로드(이른 평가 뒤의 `flush`)가 호스트 슬롯에서 head를 다시 복사했는데, 디바이스에서 채우는 영역의 호스트 바이트는 쓰인 적이 없었고 피드는 건너뛰었다. 잠재 결함이다. 스텝 입력 API에서 재현했고 스케줄러 실행에서는 보지 못했다. 이제 피드는 그 범위를 덮는 모든 업로드에서 복사된다. | `a_flush_after_an_early_upload_keeps_a_device_fed_region` (수정 없이는 `[-7, -7, -7, -7]`을 읽는다) |
| 8a420e459 | prime이 그래프 스텝이 아니었던 armed 틱에서, 그래프 틱 게이트로만 들어온 Gemma 4 행이 eager 투기적 append로 떨어졌다. | `an_armed_tick_that_is_not_a_graph_step_does_not_prime_a_graph_only_row_eagerly` |

LOW, 수정 안 함:

- `launch_async`에서 `read_seq_`는 복사와 이벤트를 큐에 넣은 뒤에 설정되므로, `cudaEventRecord`가 실패하면 오래된 보호 값이 남는다. 그 오류 경로에서는 어차피 그래프가 꺼진다.
- `launch_async`가 성공한 뒤 `adopt`가 실패하면 대기 중인 읽기를 기다리지 않고 버린다. `matches()`가 이미 시그니처를 확인했으므로 일어나지 않을 것으로 본다.
- `PendingTokens::wait`의 `rows * 4`는 검사하지 않는다. `rows`는 배치 크기다.
- 읽기 경로가 스텝마다 작은 벡터 세 개를 할당한다.
- 읽기 슬롯은 그래프의 첫 파이프라인 launch에서 `cudaHostAlloc`으로 지연 할당된다. 캡처된 그래프마다 한 번이다.
- `wait_read`와 소멸자의 `cudaEventSynchronize`는 기존 동기식 readback처럼 시간 제한이 없다.
- 파이프라인 틱마다 대상 조건을 두 번 평가한다(`decode_graph_tick`, 그다음 `graph_pipeline_tick`).

### 5.2 알려진 한계와 테스트 공백

- **main 기본값과 토큰이 항상 같지는 않다.** CUDA의 다중 행 틱이 이제 재생 가능한 구조를 쓴다(2.8절). Llama 3.2 1B는 main 기본값과 8개 중 7개가 같았다.
- **스텝이 진행 중일 때 자연스러운 시퀀스 끝은 시험하지 않았다.** stop 문자열 테스트에서 EOS를 따르는 행은 48 토큰 안에 EOS에 닿지 않았다.
- **윈도 테스트는 head 블록이 반환되었는지 확인하지 않는다.** 1024 윈도로 1024 토큰을 넘기지만 토큰과 KV 길이만 검사한다.
- **그래프가 drop된 뒤 `PendingTokens`를 기다리는 테스트,** 출력보다 많은 행을 요청하는 테스트가 없다.
- **Gemma 4 12B 범위는 부분 집합이다.** 디코드 그래프 스위트는 선택한 14개(버킷 1/3/4, admission, logit bias, speculative, 기본 모드, 파이프라인 테스트)만 돌렸고, `GRAPHS=eager` 서버 경로는 실행하지 않았다.
- **예산 스텝과의 상호작용은 리뷰에서 코드 읽기로만 확인했다**(2.10절). 서버 smoke는 이를 거쳤지만 테스트 하네스는 그렇지 않다.

### 5.3 문서와 코드의 차이

이 PR에서 별도 커밋(7f1561e73)으로 수정:

- `docs/CONTINUOUS_BATCHING.md`는 `verify` 모드만 파이프라인하지 않는다고 했다. `DecodeGraphMode::pipelines`는 `eager`도 제외하며, `docs/environment-variables.md`와 PR 본문은 이미 그렇게 적고 있었다.
- `docs/environment-variables.md`의 `MLXCEL_DECODE_GRAPHS` 행은 재생 오류가 그래프를 "for the process" 끈다고 했다. 상태는 엔진마다의 `DecodeGraphs` 필드이므로 범위는 엔진 단위이며, `docs/CONTINUOUS_BATCHING.md`는 이미 그렇게 적고 있었다(#3714 5.3절이 지적한 항목). 같은 행의 카운터 목록에 `mlxcel_batch_decode_graph_pipelined_replays_total`을 추가했다.

수정 안 함:

- **Gemma 3 dense 기본값의 근거.** `docs/CONTINUOUS_BATCHING.md`의 대상 조건 문단은 Gemma 3가 CUDA에서 dense sliding 저장소를 유지하는 이유로, 다중 행 틱이 lookahead 파이프라인에서 돌고 거기서 paged 경로가 더 느렸다는 측정을 든다. 이 PR 이후 paged Gemma 3(`MLXCEL_PAGED_SLIDING=1`)는 다중 행 그래프 틱을 파이프라인으로 돌리므로, 그 문장 뒤의 측정은 더 이상 대안을 설명하지 않는다. 문장이나 기본값을 바꾸려면 새 측정이 필요하다.
- **`stage_i32_from_device`의 "Used by" 주석**은 `BatchScheduler::pipelined_steady_decode`를 가리킨다. 직접 호출자는 `pipelined_steady_decode`가 호출하는 `lookahead_feed_input`이다. 한 단계 건너서는 정확하다.
- **리뷰 코멘트의 테스트 개수.** pr-reviewer 코멘트는 PR 본문의 개수가 리뷰 커밋 이전 것이라고 지적했다. PR 본문은 그 뒤 최종 head 기준으로 갱신되었다.

### 5.4 B200 후속으로 미룬 항목 (에픽 #3671)

- Gemma 4 31B NVFP4에서 c=8일 때 연속한 디코드 그래프 사이의 nsys 유휴 간격(목표: 중앙값 100 us 미만, p99 500 us 미만).
- c=1, 8, 32에서 전후 `scripts/bench/serving_compare.py` 표. c=1 회귀 한도와 c=8, c=32 TPOT 목표 포함.
- 31B의 greedy 동일성. wave 규칙상 GB10에서 31B를 로드할 수 없었다.

이 리포트의 어떤 내용도 B200 측정에 근거하지 않는다.

### 5.5 #3669에 남은 항목

#3669는 열린 채로 유지된다. 후속 단위가 맡을 항목:

- **항목 2:** 파이프라인을 해체하지 않고 스텝 N+2에서 합류하는 admission과 그 인수 테스트.
- **항목 3:** 스레드 밖 detokenization과 스트리밍(`decode_state`, `bounds`, `response_tx`를 출력 스레드로 이동)과 요청 4개의 멀티바이트 UTF-8 인수 테스트.
- **항목 4의 나머지:** `step_rows.rs`, `speculative_finalize.rs`, eager 파이프라인의 `read_lookahead_tokens`에 남은 동기식 호스트 읽기.
- 5.4절의 B200 측정.
- 스텝이 진행 중일 때 자연스러운 시퀀스 끝을 다루는 테스트.

## 6. 학습 포인트

- **실행 전에 배열을 평가 완료로 표시하면 부담이 모든 drop 지점으로 옮겨 간다.** 재생의 배열을 launch 시점에 adopt하기 때문에 호스트가 동기화 없이 다음 스텝을 만들 수 있지만, 그 대가로 "평가 완료"는 같은 스트림의 소비자만 믿을 수 있는 약속이 된다. 진행 중인 스텝을 읽는 경로뿐 아니라 버리는 모든 경로도 그 스텝의 이벤트를 기다려야 한다. 리뷰에서 기다리지 않고 trim하는 drop 지점 네 곳이 발견되었다.
- **디바이스 피드는 같은 키를 유지해야 한다.** 디바이스 간 복사는 호스트에서 스테이징한 토큰이 차지할 슬롯과 레이아웃에 그대로 쓰므로, 파이프라인된 스텝은 동기식 스텝이 캡처한 그래프로 해시된다. 피드가 자기만의 레이아웃을 가졌다면 캡처가 두 배가 되고 동기식 대 파이프라인 동일성 테스트가 깨졌을 것이다.
- **슬롯마다의 시퀀스 번호는 재사용을 오류로 바꾼다.** 슬롯 두 개와 최대 두 개의 진행 중 스텝이면 재사용은 일어나지 않아야 한다. 보호 장치는 깨진 가정이 나중 토큰을 돌려주는 대신 분명하게 실패하게 만든다.
- **한 파이프라인 안에서 스텝 구조를 섞지 않는다.** 그래프 틱에 들어간 eager lookahead는 긴 실행에서 비슷한 확률의 토큰 하나만큼 어긋났다. 세 경로(파이프라인, 동기식 재생, 평가한 재생 가능 구조)의 동일성이 이를 잡은 게이트였고, 수정은 각 파이프라인 실행을 한 구조에 묶는다.
- **기준 구조의 이름을 정확히 붙인다.** "eager"는 평가한 재생 가능 구조와 main의 일반 스텝을 모두 가리킨다. 앞의 것과의 동일성은 정확하다. 뒤의 것과의 차이는 #3714의 반올림 차이이므로, main 기본값과의 8개 중 7개라는 결과는 라우팅 변경과 들어맞는다. 재생을 강제한 main과의 8개 중 8개라는 대조 실험은 이 해석을 뒷받침하지만, 원인을 분리하지는 못한다(3.3절).
