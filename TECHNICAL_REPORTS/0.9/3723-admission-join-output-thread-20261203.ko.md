# 기술 보고서: PR #3723 - CUDA에서 admission을 파이프라인된 디코드 루프에 합류시키고 스트리밍을 출력 스레드로 옮기기

**작성일**: 2026-12-03
**상태**: 열린 드래프트 (#3669의 2부, 이 PR이 이슈를 닫음, 에픽 #3671의 일부, 1부는 #3719이며 리포트는 `3719-pipelined-decode-graph-replay-20261203.ko.md`)
**언어**: Rust (스케줄러 admission과 디코드 틱 라우팅, 새 `admission_join` 스케줄러 모듈, 새 `output_thread` 배치 모듈과 그 스케줄러 쪽인 `output_routing`, finish 훅, 시퀀스 결과 생성, 메트릭), Markdown (스케줄러 문서와 환경 변수 문서)
**위험도**: 중간. CUDA 디코드 경로에서 소유권이 두 군데 바뀐다. 첫째, admission이 더 이상 파이프라인된 디코드 그래프 lookahead를 해체하지 않는다. 진행 중인 스텝은 speculative append와 함께 admission의 prefill 동안 유지된다. 그래서 armed 파이프라인 틱의 `lookahead_safe`는 더 이상 prefill 큐나 parked chunked prefill을 보지 않으며, 멤버십을 바꾸는 모든 경로(preemption, 패드 행 해제, mixed 스텝과 예산 스텝)가 유지된 스텝을 기다리거나 되돌리도록 바뀌어야 했다. 리뷰에서 그렇게 하지 않던 경로 하나(`MLXCEL_MIXED_STEP` 경로, MEDIUM)가 발견되어 수정되었다. 둘째, 라우팅 가능한 요청은 detokenizer 상태와 클라이언트 sender가 워커별 출력 스레드로 옮겨가므로, 클라이언트가 보는 모든 것의 순서가 큐 인계에 달려 있다. 끄는 스위치: `MLXCEL_PIPELINE_ADMISSION_JOIN=0`은 모든 admission에서 해체를 되살리고, `MLXCEL_OUTPUT_THREAD=0`은 모든 스트리밍을 스케줄러 스레드에 두며, `MLXCEL_DECODE_GRAPH_PIPELINE=0`(#3719)은 합류가 의존하는 파이프라인 그래프 틱을 끈다. Metal, ROCm, CPU에서는 두 변경 모두에 닿을 수 없다.

## 요약

#3719는 #3669의 항목 1을 전달했다. CUDA에서 #632 lookahead 파이프라인이 돌릴 수 있는 디코드 그래프 틱은 스텝 n의 토큰을 읽기 전에 스텝 n+1의 그래프를 launch한다. 이 PR에는 세 가지가 남았다. admission은 여전히 파이프라인을 해체했고, detokenization과 스트리밍은 여전히 스케줄러 스레드에서 돌았으며, 호스트 읽기 감사 대부분이 끝나지 않았다.

이 PR은 세 가지를 모두 한다. admission의 prefill 전에 `prepare_admission`이 진행 중인 스텝(스텝 n+1)을 호스트로 읽고 speculative append와 함께 유지한다. 다음 디코드 틱은 새 경로 `pipelined_join_decode`를 탄다. 스텝 n+1을 기존 행에 커밋하고 기존 행과 새 행을 합쳐 스텝 n+2를 prime한다. 그래서 새 행은 스텝 n+2에서 합류하고, 되돌리거나 두 번 실행되는 것은 없다. 텍스트가 다음 스텝을 결정할 수 없는 요청(stop 문자열 없음, 생성 한도 없음, token-only drafter 없음)은 디코드 배치에 들어갈 때 워커별 출력 스레드로 라우팅된다. 그 뒤로 스케줄러는 토큰 id만 bounded 큐에 넣고, 출력 스레드가 detokenize, 스트리밍, 최종 결과 생성, `Done` 전송을 한다. 디코드 경로에 남은 동기식 호스트 읽기는 이유와 함께 `docs/CONTINUOUS_BATCHING.md`에 표로 정리했다.

모든 검증은 공유 GB10 호스트에서 했다. 동일성 실행은 test-fast 바이너리를 썼고 처리량은 측정하지 않았으므로, 여기의 모든 수치는 참고용이다. GB10에서의 정확성과 동일성을 보여 줄 뿐 성능을 보여 주지 않는다. null 대조(main 대 main)는 `--max-num-batched-tokens 256`에서 실행마다 한 셀의 프롬프트 하나가 달랐다. 따라서 그 예산에서 한 행이 다른 것은 기존 타이밍 편차 범위 안이다. #3669의 인수 기준이 요구하는 B200 측정(nsys 유휴 간격, 서빙 표)은 미뤘다. 즉 이 PR은 그 두 기준을 충족하지 않은 채 #3669를 닫는다(4절).

## 1. 문제

#3719 이후 CUDA 디코드 루프는 스텝 n의 호스트 작업을 스텝 n+1의 GPU 작업과 겹쳤지만, 배치 멤버십이 그대로일 때만 그랬다. 두 가지 비용이 남았다.

- **Admission.** 모든 admission(대기 중인 프롬프트의 prefill, parked prefill의 다음 chunk, `--max-num-batched-tokens`에서 예산 스텝의 prefill 조각)이 `discard_lookahead`를 호출했다. 스텝 n+1을 기다리고, 그 speculative KV append를 되돌린 뒤, 다음 디코드 틱이 새 멤버십으로 스텝 n+1을 동기식으로 다시 돌렸다. 스텝 n+1의 forward가 두 번 계산되었고, 파이프라인은 다시 채워져야 했다. 또 prefill 큐에 무엇이든 대기 중이거나 chunked prefill이 parked 상태이면 `lookahead_safe()`가 거짓이었으므로, 요청이 꾸준히 들어올 때는 파이프라인이 아예 prime되지 않는 경우가 많았다.
- **스트리밍.** `SequenceFinishHooks::stop_text`(`finish.rs`)는 커밋되는 모든 토큰마다 스케줄러 스레드에서 증분 detokenizer와 `emit_decoded_piece`를 돌렸다. #3719로 이 작업은 다음 스텝의 GPU 시간과 겹쳤지만, 여전히 그다음 스텝을 launch해야 하는 스레드 위에 있었다.

이슈 #3669는 네 가지를 요청했다. #3719는 항목 1과 항목 4의 일부를 전달했다(#3719 리포트 4절). 이 PR이 맡는 것:

2. 파이프라인을 해체하지 않고 스텝 N+2에서 합류하는 admission.
3. 스레드 밖 detokenization과 스트리밍.
4. 스텝 루프의 동기식 호스트 읽기 감사의 나머지.

## 2. 설계

### 2.1 admission 준비

`BatchScheduler::prepare_admission`(새 `scheduler/admission_join.rs`)이 prefill 전의 무조건적인 `discard_lookahead`를 대체한다. 다음이 모두 성립하면 저장된 lookahead를 유지한다.

- 합류가 켜져 있다(`admission_joins_pipeline`: `MLXCEL_PIPELINE_ADMISSION_JOIN`이 꺼져 있지 않고 `pipelined_graphs()`가 참, 즉 CUDA만),
- lookahead가 eager 스텝이 아니라 디코드 그래프 스텝이다(`LookaheadRead::Graph`),
- 대기 중인 preemption이 없다.

그러면 `settle_lookahead`를 호출한다. 이 함수는 진행 중인 스텝의 토큰을 pinned 복사본에서 읽고(`read_lookahead`) lookahead에 `StepTokens::Host`로 저장한다. speculative append는 남으므로 lookahead는 여전히 자기 행을 덮는다. 읽기가 실패하면 실패한 steady 읽기처럼 `fail_lookahead_readback`으로 그 스텝의 행을 실패시킨다. 그 밖의 모든 경우 `prepare_admission`은 예전의 해체인 `discard_lookahead`이고, `record_admission_teardown`을 센다.

**이슈와 다른 점.** #3669는 스텝 n+1이 기존 멤버십으로 돌고 새 행이 n+2에서 합류한다고 설명했다. 이는 그대로 성립하지만, 합류는 스텝 n+1을 디바이스에 남겨 스텝 n+2에 넣는 대신 prefill 전에 호스트로 읽는다. prefill의 forward는 같은 생성 스트림에서 돌고 어차피 스텝 n+1을 기다리므로, 이 읽기는 prefill이 이미 포기한 것 이상의 겹침을 잃지 않는다. 대신 스텝 n+2에 호스트와 디바이스를 섞은 스테이징(기존 행의 토큰은 디바이스, 새 행의 첫 토큰은 호스트)이 필요 없고, KV 불변식도 단순하게 유지된다. speculative append를 가진 것은 기존 행뿐이다. 합류가 아끼는 것은 스텝 n+1의 되돌리기와 재실행이지, admission을 가로지르는 연속적인 겹침이 아니다.

### 2.2 합류 틱

`run_lookahead_tick`에 stale id 집합 폴백보다 앞선 경로가 생겼다. `lookahead_params`가 있고, `lookahead_safe()`가 성립하고, `admission_join_applies(la, seq_ids)`일 때 적용된다.

- 합류가 켜져 있고, 틱이 armed 디코드 그래프 틱(`decode_graphs_armed`)이며 lookahead가 그래프 스텝이다. 그래서 두 스텝 모두 재생 가능한 구조로 돈다.
- `seq_ids`가 `la.ids`를 모두 포함하면서 더 큰 집합(진상위집합)이다.
- `la.ids`에 없는 모든 행이 살아 있고(끝나지 않았고) 첫 토큰이 커밋되어 있다.

그러면 `pipelined_join_decode`가 `la`의 토큰을 읽고(`settle_lookahead` 뒤라 이미 호스트에 있다) 각 기존 행을 `lookahead_token_finishes`(시퀀스 끝, `max_tokens`, 취소)로 확인한다. 끝나는 행이 없으면 `apply_fused_decode_tokens`로 토큰을 커밋하고, `record_lookahead_step`과 `record_admission_join`을 세고, `maybe_prime_lookahead(seq_ids)`를 호출해 배치 전체에 대해 스텝 n+2를 prime한다. 새 행의 첫 토큰은 prefill이 샘플링한 것이고, 그 스텝의 입력이 된다. 그다음 틱부터는 합류한 배치 위에서 steady 파이프라인이 돈다.

기존 행이 스텝 n+1의 토큰에서 멈추면 이 틱은 stale lookahead처럼 동작한다. `apply_lookahead_trim`이 기존 행의 append를 되돌리고, 틱은 살아 있는 행에 대해 동기식으로 돌고(`dispatch_sync_decode`) 다시 prime한다. speculative append를 가진 것은 기존 행뿐이므로 trim은 정확히 그 행들을 덮는다.

### 2.3 여전히 파이프라인을 해체하는 것

- **Preemption.** 합류가 켜져 있으면 `preempt_sequence`가 먼저 `discard_lookahead`를 호출하므로, victim을 덮는 유지된 lookahead는 victim의 캐시가 해제되기 전에 되돌려진다. 합류가 꺼져 있으면 모든 호출자가 이미 해체를 마친 상태다.
- **모든 종료나 취소.** `finalize_completed`는 바뀌지 않았다. 배치에 끝났거나 취소된 행이 있으면 KV 기부나 슬롯 재사용 전에 lookahead를 버린다.
- **eager lookahead.** `prepare_admission`은 그래프 스텝만 유지한다.
- **스텝 n+1의 토큰에서 멈추는 행**(2.2절).

디코드 패드 행 해제는 해체가 아니다. 유지된 스텝이 패드 행의 블록을 아직 읽고 있을 수 있으므로, `release_decode_pad_rows`는 그 블록을 풀에 돌려주기 전에 `settle_lookahead`를 호출한다. lookahead는 유지된다.

### 2.4 넓어진 prime 조건

합류가 켜진 armed 파이프라인 틱에서 `lookahead_safe`는 이제 `!should_preempt()`만 반환한다. 대기 중인 프롬프트나 parked chunked prefill은 더 이상 prime을 막지 않는다. 뒤따르는 admission이 lookahead를 유지하기 때문이다. 합류가 꺼져 있거나 armed 그래프 틱이 아니면 예전 조건(`lookahead_pipeline_safe`: 빈 prefill 큐, chunked prefill 없음, 대기 중인 preemption 없음)이 그대로 적용된다.

### 2.5 mixed 스텝과 예산 스텝

둘 다 한 틱에 디코드와 prefill 조각을 돌린다.

- `execute_budgeted_step`(`--max-num-batched-tokens`, #3717): 합류가 꺼져 있으면 예전처럼 디코드 전에 `prepare_admission`(해체)이 돈다. 합류가 켜져 있으면 디코드가 먼저 돌며 lookahead를 유지하고 prime할 수 있고, 그 뒤 `prepare_admission`이 prefill 조각 전에 그것을 settle한다.
- 런 루프의 `MLXCEL_MIXED_STEP` 경로(#908 프로토타입)도 같다. 리뷰 수정 4685a8126 전에는 chunk가 그 아래에서 도는 그래프 스텝을 prime했고, 다음 틱이 그 스텝을 버렸다. 이제 예산 스텝처럼 디코드 뒤, chunk 전에 `prepare_admission`을 호출한다.

### 2.6 출력 스레드로의 라우팅

`spawn_model_worker_with_batch_config`는 `Hybrid`와 `Router` 서빙 모드(표준 루프)에서 `serve()` 전에 `enable_output_thread`를 호출한다. `output_thread_requested()`가 참이고(CUDA, `MLXCEL_OUTPUT_THREAD`가 꺼져 있지 않음) 스케줄러가 speculative decoding을 dispatch하지 않을 때 스레드가 시작된다. 분산 prefill과 디코드 역할은 이 스레드를 시작하지 않고, 테스트가 만든 스케줄러도 테스트가 요청하지 않는 한 시작하지 않는다.

`finish_prefill`은 시퀀스가 active 배치에 들어가기 직전, 첫 토큰이 스트리밍된 뒤이자 `prime_prompt_lookup`이 token-only drafter를 설정한 뒤에 `route_output`을 호출한다. `output_thread::routable`은 다음일 때 요청을 받는다.

- stop matcher가 비활성이다(stop 문자열 없음),
- `GenerationBounds`가 비활성이다(`n_indent` 없음, `t_max_predict_ms` 없음),
- token-only drafter가 없다(`token_only`가 `None`: prompt lookup 없음, full-model draft 없음),
- 끝나지 않았다.

이들은 텍스트가 다음 스텝을 돌릴지 결정할 수 없는 요청이다. 토큰 id에만 의존하는 종료(시퀀스 끝, `max_tokens`, 컨텍스트 한도)는 스케줄러 스레드에 남고 텍스트가 필요 없다.

attach하면 요청의 `StreamingDecodeState`와 클라이언트 sender가 `Attach` 레코드로 스레드에 옮겨가고, 그 자리에 `seq.routed`가 `RoutedOutput` 링크를 가진다. `seq.response_tx`는 수신 쪽이 링크에 있는 private 채널의 sender가 된다.

### 2.7 클라이언트가 보는 모든 것의 순서

스케줄러는 라우팅된 요청에 대해서도 일부 이벤트(에러, 실패한 forward)를 `seq.response_tx`로 직접 보낸다. 이 이벤트는 private 채널에 쌓인다. `RoutedOutput::token`은 먼저 그 채널을 `Event` 레코드로 비우고(`forward_events`) 나서 `Token` 레코드를 넣으며, `finish`, `detach`, 링크의 drop도 같은 순서를 따른다. 스레드는 한 요청의 레코드를 큐 순서대로 처리하므로, 클라이언트는 스케줄러 스레드가 보냈을 이벤트 순서를 정확히 그대로 본다. `SequenceFinishHooks::stop_text`는 토큰을 넣고 `false`를 반환하는데, 이는 비활성 stop matcher가 반환했을 값이다.

### 2.8 라우팅된 요청의 종료

`finalize_completed`는 시퀀스에서 링크를 꺼내 `ResultTemplate`과 함께 `Finish` 레코드를 보낸다. 이 타입은 `take_generation_result`에서 detokenizer와 무관한 절반으로, 두 경로가 같은 결과를 만들도록 `sequence.rs`에 분리되었다. 스레드는 detokenizer가 붙잡고 있던 꼬리를 스트리밍하고, 결과를 만들고, 완료 텔레메트리(`record_request_completion`)를 기록하고, `Done`을 보낸다. 라우팅되지 않은 요청은 예전 인라인 코드인 새 `send_finished_result`를 탄다. 리뷰 수정 4685a8126은 라우팅된 행을 `Done`을 보낼 때까지 스레드에 등록된 채로 두므로, 종료 중 panic이 나도 클라이언트는 에러를 받는다.

종료 없이 drop된 링크(abort, 종료 시 drain)는 받은 것을 전달하고 `Close`를 넣으므로 클라이언트의 스트림이 끝난다.

### 2.9 실패 처리와 느린 클라이언트

- 큐는 워커당 하나인 4096 레코드의 `sync_channel`(`QUEUE_CAPACITY`)이다. 클라이언트 채널은 기존의 unbounded `mpsc` sender이므로 출력 스레드는 클라이언트를 기다리지 않는다. 스케줄러는 출력 스레드 자체가 4096 레코드만큼 뒤처질 때만 기다린다.
- 각 레코드는 `catch_unwind` 아래에서 돈다. panic이 나면 그 요청에 에러로 답하고, 스케줄러를 위해 `cancelled` 플래그를 세우고, 이후 레코드를 버린다. 다른 요청은 계속된다.
- `OutputWorker`의 drop은 큐를 닫고, 스레드가 이미 쌓인 모든 레코드를 처리한 뒤 join한다. 라우팅된 행의 큐 핸들이 먼저 drop되어야 join이 끝나므로, `output_worker` 필드는 `SequenceInfo`를 가진 모든 필드 뒤에 선언된다. 리뷰 수정 e77c84fe6이 이 요구 사항을 필드에 문서화했다.

### 2.10 preemption은 요청을 되찾아 온다

`preempt_sequence`는 victim에 대해 `unroute_output`을 호출한다. `RoutedOutput::detach`는 대기 중인 이벤트를 전달하고 `Detach` 레코드를 넣은 뒤, 앞서 쌓인 모든 레코드 다음에 클라이언트 sender가 돌아오기를 최대 `DETACH_TIMEOUT`(10초) 동안 기다린다. 그 뒤 재prefill은 그 sender로 스케줄러 스레드에서 스트리밍한다. 스레드가 이미 실패시킨 요청이나 제때 돌려주지 않은 요청은 취소된다.

### 2.11 동기식 호스트 읽기 감사 (항목 4)

- `step_rows.rs`는 디바이스 읽기를 하지 않는다. 행 훅은 호스트 상태(stop matcher, bounds, structured matcher)만 읽는다.
- `speculative_finalize.rs`는 직접 하지 않는다. speculative 라운드는 드라이버 안에서 호스트로 검증하고, 그런 틱은 파이프라인되지 않는다.

디코드 경로에 남은 읽기와 그 이유는 `docs/CONTINUOUS_BATCHING.md`의 표에 있다. eager 파이프라인의 `read_lookahead_tokens`(캡처한 그래프가 없으므로 pinned 복사본도 없다), `run_engine_step`을 거치는 동기식 스텝 `Engine::step_padded`(파이프라인이 돌리지 않는 모든 것의 폴백), 동기식 그래프 재생의 readback(겹칠 스텝이 없다), 그리고 `prepare_admission`과 `release_decode_pad_rows`에서 `settle_lookahead`를 통한 pinned 읽기다. 이 PR에서 바뀐 읽기는 없고, 감사는 이들을 문서화한다.

### 2.12 끄는 스위치와 관측

- `MLXCEL_PIPELINE_ADMISSION_JOIN`: `admission_join_requested`가 한 번 읽는다. `0`, `false`, `off`, `no`(앞뒤 공백 제거, 대소문자 무시)는 모든 admission에서 해체를 되살린다. `admission_join_from(env, pipelined_graphs)`가 순수 함수 형태이며 파이프라인 그래프가 꺼져 있으면 언제나 거짓이므로, 환경 변수와 무관하게 Metal, ROCm, CPU에서 거짓이다.
- `MLXCEL_OUTPUT_THREAD`: `output_thread_requested`가 한 번 읽는다. 같은 네 값이 모든 스트리밍을 스케줄러 스레드에 둔다. `output_thread_from(env, backend)`는 CUDA 외의 모든 백엔드에서 거짓이다.
- `MLXCEL_DECODE_GRAPH_PIPELINE=0`(#3719)은 파이프라인 그래프 틱을 끄고, 그와 함께 합류도 끈다.
- `/metrics`에 `mlxcel_batch_decode_lookahead_admission_joins_total`과 `mlxcel_batch_decode_lookahead_admission_teardowns_total`이 추가된다. 출력 스레드에는 종료 시 로그로 남는 내부 카운터(`OutputStats`: attached, tokens, failed)가 있고, 외부로 내보내지는 않는다.

## 3. 검증 (GB10, sm_121, 공유 호스트)

모든 GPU 테스트는 `gpu-lock` 아래에서 `--test-threads=1`과 test-fast 프로필로 돌았다. 이 절의 출처는 PR 본문이다. 처리량이나 지연 시간은 측정하지 않았고, 호스트는 다른 작업과 공유했다.

### 3.1 단위 테스트 (9개 모두 통과)

`output_thread_tests.rs`(8개)와 `admission_join.rs`의 조건 테스트(1개):

| 테스트 | 확인하는 것 |
|---|---|
| `the_output_thread_streams_what_the_scheduler_thread_streams` | 멀티바이트 응답 4개가 두 스레드에서 똑같이 스트리밍된다 |
| `a_detokenization_failure_fails_only_its_request` | 한 토큰에서 주입한 panic이 그 요청만 실패시킨다 |
| `the_failed_request_is_cancelled_for_the_scheduler` | 실패한 요청의 `cancelled` 플래그가 세워진다 |
| `scheduler_events_keep_their_order_with_routed_tokens` | 스케줄러가 보낸 이벤트가 보낸 순서대로 라우팅된 토큰 사이에 들어간다 |
| `a_client_that_never_reads_does_not_stall_the_scheduler` | 클라이언트가 읽지 않아도 스케줄러는 계속 넣는다 |
| `a_detached_request_gets_its_client_back_after_its_queued_pieces` | detach가 쌓인 조각 뒤에 sender를 돌려준다 |
| `requests_whose_text_decides_the_next_step_are_not_routed` | stop 문자열, bounds, token-only 행은 인라인에 남는다 |
| `the_output_thread_is_cuda_only_and_has_a_kill_switch` | 조건과 스위치 |
| `admission_join_needs_pipelined_graphs_and_has_a_kill_switch` | 조건과 스위치 |

### 3.2 스케줄러 파이프라인 테스트

`scheduler_decode_graphs_tests::pipeline`이 Llama 3.2 1B 4bit와 Gemma 4 12B 4bit에서 모두 통과했다. `scheduler_decode_graph_pipeline_tests.rs`의 새 테스트:

- `an_admission_during_the_pipeline_joins_at_the_step_after_next`, 예산 없이와 `--max-num-batched-tokens 256`으로 실행. 늦게 온 두 행이 모두 합류하고, admission 해체가 일어나지 않고, #3719의 KV 길이 불변식이 매 틱 뒤에 성립하고, 풀 slab이 움직이지 않으며, 토큰이 해체 경로와 행마다 같다.
- `a_natural_end_of_sequence_with_the_next_step_in_flight_matches_the_synchronous_path`. #3719 5.2절에 적은 테스트 공백을 메운다.
- `four_concurrent_multibyte_requests_stream_the_same_on_the_output_thread`. Llama 3 chat 형식을 쓰며 다른 토크나이저에서는 건너뛴다.

### 3.3 서버 greedy 동일성

test-fast 프로필(release 아님)로 빌드한 `mlxcel-server` 바이너리, Llama 3.2 1B 4bit, `--parallel 8`, 64 토큰의 chat 프롬프트 8개, temperature 0, 스트리밍. 트래픽 모양은 두 가지다. 한꺼번에 도착하는 burst와 150 ms 간격의 엇갈린 도착. 각 모양을 예산 없이와 `--max-num-batched-tokens 256`으로 돌렸으므로 실행 하나에 셀이 4개다. 경로: `ac5716b8f`의 main, 기본값의 브랜치, 두 새 스위치를 끈 브랜치, null 대조로 쓴 두 번째 main 실행.

행렬 전체를 두 번 돌린 결과, 기본값의 브랜치는 8개 셀 모두에서 main과 바이트 단위로 같았다.

### 3.4 Null 대조

두 번째 main 실행은 실행마다 한 셀에서 프롬프트 하나(#5)가 첫 번째와 달랐다. 실행 1에서는 예산 256의 burst, 실행 2에서는 예산 256의 엇갈린 도착이었다. 스위치를 끈 브랜치도 같은 변화를 한 번 보였다. 예산 256에서 main과 main이 다르다는 것은 그 설정에서 예산 스케줄러의 출력이 이미 배칭 타이밍에 의존한다는 뜻이다. 따라서 그 예산에서 한 행이 다른 것은 이 PR에 불리한 증거가 아니며, 마찬가지로 8개 중 8개라는 결과가 이 실행들이 마주치지 않은 타이밍 의존 차이를 배제하지도 않는다.

### 3.5 카운터 (실행 2)

| 경로 | 합류 | admission 해체 | 파이프라인 재생 |
|---|---|---|---|
| 브랜치, 예산 없음 | 5 | 0 | 209 |
| 브랜치, 예산 256 | 7 | 0 | 209 |
| 브랜치, 스위치 끔, 예산 없음 | 0 | 6 | 197 |
| 브랜치, 스위치 끔, 예산 256 | 0 | 5 | 198 |
| main, 예산 없음 | 해당 없음 | 해당 없음 | 207 |

카운터는 합류 경로가 돌았고 해체를 대체했음을 보여 준다. 재생 횟수는 공유 호스트에서의 도착 타이밍에 달려 있으며 속도 측정이 아니다.

### 3.6 정적 검사

- `cargo fmt --all --check`: 깨끗함.
- 범위를 좁힌 clippy(`--features cuda --lib --tests -D warnings`): 깨끗함.
- 기본 feature의 `cargo check -p mlxcel --lib --tests`: 깨끗함.
- 계약 검사(`make verify-*`): 모두 통과.

## 4. 이슈 대비 범위

| #3669 항목 | 상태 | 비고 |
|---|---|---|
| 1. 그래프 재생 lookahead | #3719에서 전달 | |
| 2. 스텝 N+2에서 합류하는 admission | 전달, CUDA 기본값 | 스텝 n+1은 prefill 전에 호스트로 읽힌다(2.1절) |
| 3. 스레드 밖 detokenization과 스트리밍 | 전달, CUDA 기본값 | 요청별 bounded 채널이 아니라 워커당 bounded 큐 하나(5.3절) |
| 4. 동기식 호스트 읽기 감사 | 문서로 전달 | 바뀐 읽기는 없고, 남은 읽기를 이유와 함께 표로 정리 |

| 인수 기준 | 상태 |
|---|---|
| c=8에서 nsys 유휴 간격 중앙값 100 us 미만, p99 500 us 미만 | 여기서는 미충족, B200으로 미룸(5.6절) |
| c=1, 8, 32 전후 서빙 표 | 여기서는 미충족, B200으로 미룸 |
| 테스트: N+1이 진행 중일 때 스텝 N에서 멈춤이 동기식 경로와 같음 | 충족(#3719 테스트와 여기의 자연스러운 시퀀스 끝 테스트) |
| 테스트: admission이 해체 없이 그다음 스텝에서 합류 | 충족 |
| 테스트: 멀티바이트 요청 4개에서 출력 스레드 텍스트가 스케줄러 스레드와 같음 | 충족 |
| 변경 전 서버 대비 64 토큰 x 프롬프트 8개 greedy 동일성 | GB10의 Llama 3.2 1B 4bit에서 충족, 3.4절의 null 대조와 함께 |
| Metal에서 도달 불가 | 충족: 두 조건 모두 CUDA 밖에서 거짓인 순수 함수이며 테스트됨 |
| CUDA의 기본 디코드 루프 | 충족 |

PR 본문에는 `Closes #3669`가 있다. 병합하면 B200 성능 기준 두 개가 열린 채로 이슈가 닫히므로, 그 기준은 에픽 #3671 안에 자리가 필요하다.

1부의 후속 목록(#3719 리포트 5.5절)을 항목별로 보면 다음과 같다. 항목 2는 전달되었다(2.1절부터 2.5절). 항목 3은 라우팅 가능한 요청에 대해 전달되었는데, `bounds`가 스레드로 옮겨가는 대신 bounds가 있는 행은 인라인에 남는다. 항목 4의 나머지는 감사 표이며, eager 파이프라인의 `read_lookahead_tokens`는 유지되고 문서화되었다. B200 측정은 여전히 미뤄져 있다. 자연스러운 시퀀스 끝 테스트는 전달되었다.

## 5. 남은 항목

### 5.1 리뷰 후속 조치

리뷰 결과의 출처는 PR 본문의 Review 절이다. PR 자체에는 리뷰 코멘트가 없다.

pr-reviewer는 CRITICAL이나 HIGH 이슈를 찾지 못했고 MEDIUM 두 건을 찾았으며, 둘 다 4685a8126에서 수정되었다.

- `MLXCEL_MIXED_STEP` 경로는 chunk가 그 아래에서 도는 그래프 스텝을 prime했고, 다음 틱이 그것을 버렸다. 이제 디코드 동안 합류한 lookahead를 유지하고 chunk 전에 `prepare_admission`을 호출한다(2.5절).
- 라우팅된 행은 `Done`을 보내기 전에 등록이 해제되었으므로, 종료 중 panic이 나면 클라이언트가 에러를 받지 못했다. 이제 `Done`까지 등록된 채로 남는다(2.8절).

pr-security-checker는 CRITICAL, HIGH, MEDIUM 이슈를 찾지 못했다. LOW 한 건은 e77c84fe6에서 수정되었다. `output_worker` 필드에 필요한 drop 순서를 그 필드에 문서화했다.

### 5.2 열린 채로 둔 LOW

- 출력 스레드가 그만큼 뒤처져 있으면, preemption된 라우팅 요청을 되찾을 때 스케줄러가 최대 10초(`DETACH_TIMEOUT`) 동안 멈춘다. 시간이 지나면 요청은 취소된다.
- `record_admission_teardown`은 eager lookahead의 해체도 세므로, `mlxcel_batch_decode_lookahead_admission_teardowns_total`은 그래프 틱에 한정되지 않는다.
- `admission_join_applies`의 멤버십 확인(`la.ids.iter().all(|id| seq_ids.contains(id))`와 그 역)은 배치 크기에 대해 이차다. id 집합이 lookahead와 다른 틱에서만 돈다.

### 5.3 이슈와 다른 점

- **합류는 스텝 n+1을 prefill 전에 호스트로 읽는다.** 디바이스에서 넣지 않는다(2.1절).
- **워커당 bounded 큐 하나.** 이슈는 지금의 drop-to-disconnect 정책을 유지하는 요청별 bounded 채널을 요청했다. PR은 워커당 4096 레코드 큐 하나를 쓰고, 클라이언트 채널은 기존의 unbounded 채널로 둔다. 그래서 읽지 않는 클라이언트가 스케줄러를 멈추지는 않지만, 읽지 않은 이벤트는 main에서처럼 요청이 끝날 때까지 메모리에 남는다.
- **생성 한도가 있는 행은 인라인에 남는다.** 이슈는 스레드로 옮겨갈 것 중에 `bounds`를 넣었다. PR은 bounds가 없는 요청만 라우팅한다. `n_indent`와 `t_max_predict_ms`는 텍스트나 시간으로 다음 스텝 전에 요청을 끝낼 수 있기 때문이다.

### 5.4 알려진 한계와 테스트 공백

- **서버에서는 모델 하나.** 서버 동일성은 Llama 3.2 1B 4bit에서만 돌았다. Gemma 4 12B 4bit는 서버 행렬이 아니라 스케줄러 테스트를 돌았다.
- **예산 256에서의 동일성은 null 대조가 한계를 정한다**(3.4절).
- **예산 스텝과 mixed 스텝의 합류 경로**는 `--max-num-batched-tokens 256`의 admission 테스트와 서버 행렬이 다룬다. `MLXCEL_MIXED_STEP` 경로의 수정에는 PR 본문상 전용 테스트가 없다.
- **멀티바이트 스케줄러 테스트는** Llama 3 chat 형식이 없는 토크나이저에서 건너뛴다.
- **라우팅된 요청의 preemption을 스케줄러로 구동하는 테스트가 없다.** detach는 출력 스레드 수준에서만 다룬다.

### 5.5 문서와 코드의 차이

이 PR의 별도 커밋(8a115b5af)에서 수정:

- `docs/CONTINUOUS_BATCHING.md`는 디코드 패드 행 해제를 "Teardown remains for" 아래에 적었다. `release_decode_pad_rows`는 `settle_lookahead`를 호출하며, 이 함수는 스텝을 읽고 lookahead를 유지한다. 이제 문단이 그렇게 말한다.
- `docs/environment-variables.md`의 `MLXCEL_PIPELINE_ADMISSION_JOIN` 행은 이슈의 표현을 따라 "블록을 해제하는 취소"가 파이프라인을 해체한다고 했다. `finalize_completed`는 끝났거나 취소된 모든 행에서 해체하며, `docs/CONTINUOUS_BATCHING.md`는 이미 그렇게 말했다. 이제 행은 "any finish or cancellation"이라고 말한다.
- 호스트 읽기 표에는 `prepare_admission` 행만 있었다. `release_decode_pad_rows`도 `settle_lookahead`를 통해 같은 pinned 읽기를 하므로, 이제 그 행이 둘 다 적는다.
- 두 문서 모두 CUDA의 모든 워커가 출력 스레드를 돌린다고 했다. `enable_output_thread`는 `Hybrid`와 `Router` 서빙 모드에서만 호출되고 speculative dispatch에서는 일찍 반환한다. 이제 두 문서 모두 분산 역할(`--node-role`)은 스트리밍을 인라인에 둔다고 말한다.
- `docs/CONTINUOUS_BATCHING.md`는 라우팅이 "prompt-lookup drafter"를 제외한다고 했다. `routable`은 모든 token-only drafter(`token_only`)를 제외하며, full-model `--draft-model`도 포함한다. 이제 문장이 그렇게 말한다.
- 합류 문단은 새 행이 스텝 n+2에서 "첫 토큰을 디코드한다"고 했다. 첫 토큰은 prefill에서 오고, 스텝 n+2는 그것을 forward한다. 이제 문장이 그렇게 말한다.

수정하지 않음(소스 주석이며, 문서 커밋에서 Rust를 건드리지 않으려고 남김):

- `admission_join.rs` 모듈 문서도 해체 아래에 "a released decode pad row"를 적는다.
- `prepare_admission`의 "Used by"는 Prefill 경로와 `execute_budgeted_step`만 적고, 4685a8126부터 이 함수를 호출하는 `MLXCEL_MIXED_STEP` 경로는 적지 않는다.

### 5.6 B200 후속으로 미룬 항목 (에픽 #3671)

- Gemma 4 31B NVFP4에서 c=8 steady 디코드 25초 동안 연속한 디코드 그래프 사이의 nsys 유휴 간격(목표: 중앙값 100 us 미만, p99 500 us 미만).
- c=1, 8, 32에서 전후 `scripts/bench/serving_compare.py` 표. c=1 회귀 한도 2%와 c=8, c=32 TPOT 개선 포함.
- 1, 4, 8, 64 행에서의 초당 스텝 수.

이 wave에서 검증 대상은 GB10뿐이다. 이 리포트의 어떤 내용도 B200 측정에 근거하지 않는다.

## 6. 학습 포인트

- **멤버십 변경을 가로질러 스텝을 유지할 때는 먼저 settle하는 편이 싸다.** prefill 전에 스텝 n+1을 호스트로 읽어도 공유 스트림이 이미 포기한 것 이상의 겹침은 잃지 않았고, KV 불변식은 "speculative append를 가진 것은 기존 행뿐"으로 유지되었다. 디바이스에서 넣었다면 한 틱 동안 섞인 스테이징이 필요했을 것이다.
- **조건을 넓히면 예전 조건이 배제하던 모든 경로에 부담이 옮겨간다.** 예전 `lookahead_safe`는 admission이 가까우면 파이프라인을 껐으므로, admission 근처의 경로는 lookahead를 볼 일이 없었다. 그 조건이 사라지자 mixed 스텝 경로, preemption, 패드 행 해제가 각자 기다리거나 되돌려야 했고, 리뷰는 그렇게 하지 않던 하나를 찾았다.
- **sender를 옮기면 순서를 통제하는 주체가 바뀐다.** 스케줄러가 라우팅된 요청에 보내는 이벤트는 private 채널을 거치고, 라우팅 링크가 매 토큰 전에 그 채널을 비운다. 그래서 클라이언트는 두 생산자로부터 하나의 순서 있는 스트림을 본다.
- **null 대조가 동일성 주장의 기준선을 정한다.** 예산 256에서 main과 main이 달랐으므로, 브랜치의 8개 중 8개는 그 바닥선에 비추어 읽어야 하고, 앞으로 그 예산에서 한 행이 다르게 나와도 그것만으로는 회귀가 아니다.
- **닫는 PR이 남기는 것을 적는다.** 이 PR은 두 성능 기준을 의도적으로 충족하지 않은 채 #3669를 닫는다. 리포트에 그것을 적어야 B200 작업이 끝난 것처럼 보이지 않는다.
