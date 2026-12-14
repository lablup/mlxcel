# PR #3964: burst chat 턴이 decode로 쓰인 스냅샷을 저장하지 않게 하기

**작성일**: 2026-12-14
**리뷰어**: -
**상태**: 완료 (작성 시점 기준 draft PR, open; #3934를 닫음; GB10 sm_121에서만 검증; 수정 전 main에서의 replay 대조군 없음)
**언어**: Rust (scheduler, 테스트), Python (bench 스크립트), Markdown (문서)
**위험도**: 낮음 (코드 변경은 `donate_finished_burst_cache`의 앞부분 분기 하나이며 classic #3040의 bookkeeping을 그대로 재사용함; 대가는 경계를 capture하지 않는 speculative 경로에서 잘라 쓰던 재사용이 사라지는 것으로, #3040이 classic serving에서 택한 것과 같은 trade-off)

## 요약

Classic serving은 #3040 이후 history 경계가 있는 chat 턴에 completion 스냅샷을 저장하지 않는다. 한 토큰씩 decode가 쓴 행(그리고 경계 뒤의 몇 개 generation-prompt 행)은 어떤 cold 실행도 재현하지 않기 때문이다. Speculative(`--model-draft`) burst는 classic `finish_prefill`을 거치지 않으므로 이 규칙이 닿지 않았다. `donate_finished_burst_cache`는 prompt와 state가 가진 reply 행을 key로 하는 end-of-generation `Completion` 항목을 저장했다. Prompt cache는 origin과 무관하게 가장 긴 정확한 prefix를 고르므로, 다음 턴의 render가 `prompt + reply`를 연장하면 그 decode 행이 경계 스냅샷을 이겼다 (#3934 재현 기준, 작은 Mellum fixture에서 10-token 경계 대신 23 token을 채택했고 logprob이 첫 행부터 cold 실행과 1~2 ULP 달랐다). 그 항목을 복원한 #1144 next-turn warm-up은 그 행을 `Boundary` origin으로 다시 저장할 수도 있었다. 이 PR은 classic predicate를 burst 종료 지점에 적용한다 (#3934의 option (a)). Snapshot family이고 history 경계가 있으며 `MLXCEL_PROMPT_CACHE_DECODED_TAIL`이 꺼진 chat 턴은 donation의 `considered` 검사 전에 `prompt_cache_prompt_end_stored`에 기록되어, 기존 위임 경로가 아무것도 저장하지 않는다. 또한 chat route가 tool call을 파싱하는 요청에서는 warm-up을 건너뛰는데 스크립트가 항상 tool을 보냈기 때문에, `scripts/bench_prompt_cache_replay.py`에 `--no-tools`와 `--turn-gap`을 추가했고, `docs/CONTINUOUS_BATCHING.md`에 warm-up과 그 partition을 기술했다. 새 테스트 6개가 각 arm을 다루며, PR 본문에 따르면 그중 4개는 수정 전 `burst_donation.rs`에서 실패한다. Mellum MTP live replay는 `Boundary` 스냅샷만 저장했지만, 수정 전 main에서 돌린 arm이 없으므로 PR은 match 수의 변화를 주장하지 않는다.

---

## 1. 문제 정의

### 1.1 배경
- **#3040 규칙 (classic 경로).** `insert_prompt_end_snapshot`(`src/server/batch/scheduler/prompt_end_snapshot.rs`)은 prompt-cache 컨텍스트가 있는 snapshot-family 시퀀스를 모두 `prompt_cache_prompt_end_stored`에 기록하고, 턴에 history 경계가 있으면 아무것도 저장하지 않고 반환한다. 종료 시 `donate_finished_sequence_cache`(`src/server/batch/scheduler/prompt_cache.rs`)는 시퀀스를 그 집합과 컨텍스트에서 제거하고, 기록된 snapshot-family 시퀀스에 대해서는 아무것도 저장하지 않는다. 다음 chat 턴은 history 경계 스냅샷(#1143)에서 재개하고 generation prompt, reply, 새 텍스트를 prefill한다.
- **Burst 경로.** 모든 speculative arm은 `donate_finished_burst_cache`(`src/server/batch/scheduler/burst_donation.rs`)로 donation한다. B=1 slice와 legacy run-to-completion burst(`MLXCEL_MTP_TICK_SLICE=0`)는 `finish_speculative_b1`(`speculative_finalize.rs:484`)을 거치고, B>1 batched burst는 행마다 호출한다(`speculative_finalize.rs:347`). #3922 이후 Mellum, Nemotron-H, Qwen 3.5의 B=1 slice는 prefill 중에 경계 스냅샷도 저장한다.
- **Lookup.** `src/server/prompt_cache/store.rs`의 `snapshot_lookup`과 `peek_snapshot_prefix`는 `SnapshotOrigin`과 무관하게 가장 긴 정확한 prefix를 고른다.

### 1.2 기존 문제점
- **다음 턴이 decode 행을 채택.** Burst chat 턴이 `Boundary@10`과 `Completion@23`을 모두 저장했다. 턴 2의 render가 턴 1의 prompt와 reply id를 그대로 재현하면 `Completion` 항목이 가장 긴 prefix가 되어 이겼다 (#3934에서 작은 Mellum fixture의 임시 테스트로 재현).
- **Warm-up의 origin 재표기 (#3934에서 코드로 읽음, 재현은 안 함).** `run_next_prompt_cache_warmup`은 origin과 무관하게 가장 긴 prefix를 복원하고 결과를 `SnapshotOrigin::Boundary`로 저장한다. Burst `Completion` 항목에서 시작하면 decode 행이 `Boundary` origin으로 다시 저장되고, 이후 어떤 규칙도 이를 구분할 수 없다.
- **Warm-up을 한 번도 돌리지 않은 replay.** `scripts/bench_prompt_cache_replay.py`는 항상 tool 목록을 보냈고, chat route는 tool call을 파싱하는 요청에서 #1144 warm-up을 건너뛰므로, warm-up on과 `MLXCEL_DISABLE_CACHE_WARMUP=1` 실행이 같은 것을 측정했다.
- **코드와 어긋난 문서.** `docs/CONTINUOUS_BATCHING.md`는 B>1 batched burst가 end-of-generation 스냅샷을 저장한다고 했고, `donate_finished_burst_cache`의 doc comment는 batched 행이 offset 0을 읽고 거절된다고 했다.

### 1.3 위험성
| 위험 | 영향 | 가능성 |
|------|------|--------|
| 경계를 capture하지 않는 경로(B>1 batched, legacy burst, 다른 drafter target)에서 잘라 쓰던 재사용 손실 | 중간 (해당 chat 턴의 TTFT: 같은 Mellum 설정이 #3922 전에 156-token chat에서 156, 170 token을 재사용) | 해당 경로에서는 확정; #3040과 같은 trade-off로 수용 |
| 기본 설정 영향 | 현재 없음 (drafter 없음, DECODED_TAIL 꺼짐) | #3929가 GB10에서 B=1 MTP를 기본으로 만들면 해당됨 |
| Raw completion 연쇄의 재사용 손실 | 낮음 | 낮음: skip은 `history_prefix_tokens`가 있어야 하며 raw completion은 이를 설정하지 않음; raw 연쇄가 여전히 항목을 채택함을 테스트로 고정 |
| 비정상 종료나 cache 비활성 상태에서 skip 발동 | 낮음 | 없음: 분기는 `healthy_finish`와 `prompt_cache_active()`를 요구 |

---

## 2. 기술적 검토 사항

### 2.1 수정은 classic bookkeeping을 재사용한다
`donate_finished_burst_cache` 맨 앞의 새 분기는 종료가 정상이고, prompt cache가 활성이며, `burst_turn_skips_end_snapshot(seq_id)`가 참일 때 실행된다. 이 predicate는 classic과 같다: `supports_snapshot_reuse()`, `!decoded_tail_snapshot_enabled()`, 그리고 `history_prefix_tokens.is_some()`인 `prompt_cache_seq_ctx` 항목. 분기는 프로세스당 한 번 INFO 로그를 남기고 시퀀스를 `prompt_cache_prompt_end_stored`에 넣는다. 그러면 `considered`가 거짓이 되고, 기존 `!considered` 분기가 `donate_finished_sequence_cache`를 호출해 집합 항목과 컨텍스트를 지우고 아무것도 저장하지 않는다. 새 저장 경로는 없고, state offset을 읽지 않으므로 skip된 턴에는 `state_offset_mismatch` reject도 기록되지 않는다.

### 2.2 Predicate는 "이 burst가 경계를 capture했는가"가 아니라 "턴에 경계가 있는가"다
재생성된 턴은 같은 턴의 이전 요청이 저장한 경계 스냅샷을 채택하므로 burst가 아무것도 capture하지 않는다 (`burst_boundary_captured`가 비어 있음). 그래도 그 end 항목은 다음 턴의 가장 긴 match가 된다. `burst_boundary_captured`를 기준으로 하면 이 경우가 남는다. Classic 경로를 위해 `prompt_end_snapshot.rs`에 이미 적힌 이유와 같다.

### 2.3 end-of-generation 항목을 유지하는 경우
Raw completion(경계 없음), detached-KV(비 snapshot) family, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`. Classic 경로와의 비대칭 하나는 의도적으로 남았다. Classic raw completion은 prefill이 끝날 때 prompt-end 스냅샷을 저장하지만, raw-completion burst는 prompt-end hook이 없으므로 decode가 쓴 end-of-generation 항목을 유지한다. Raw `/v1/completions` 연쇄는 `prompt + reply`를 연장하므로, 그 항목이 여전히 재사용 대상이다.

### 2.4 INFO 로그
로그 호출은 skip 앞으로 옮겨졌고 (이전에는 `considered` 검사 뒤에 있었는데, skip된 턴은 더 이상 그 검사를 통과하지 않는다) 이제 skip 분기 안에서만 실행된다. 조건은 "잘라낼 수 없는 snapshot state"(recurrent layer 또는 감긴 sliding ring)에서 모든 snapshot family로 바뀌었다. End 항목이 사라지면 잘라낼 수 있는 state도 잘라 쓰는 재사용을 받지 못하므로, 경계를 capture하지 않은 snapshot-family chat 턴은 모두 다음 턴에 자기 것을 남기지 않는다. `blocks_snapshot_truncation`은 삭제되었고, `burst_misses_history_boundary`의 첫 매개변수는 `snapshot_family`로 이름이 바뀌었으며, 메시지는 턴이 end-of-generation 항목도 저장하지 않고 다음 턴은 이전 요청이 저장한 경계에서 재개하거나 cold로 prefill한다고 말한다.

### 2.5 B>1 batched arm (코드로 읽음)
Batched burst에서는 `BurstContext::layer_state`가 `None`이다 (`src/server/batch/speculative_burst.rs`). 따라서 MTP와 DFlash batched arm 모두 행의 pool state를 받지 않고, adapter가 prompt에서 자체 cache를 만든다. Batched 행의 pool 항목은 offset 0을 읽고, raw-completion 행은 `state_offset_mismatch`로 거절된다. Doc comment가 맞았고 `docs/CONTINUOUS_BATCHING.md`가 틀렸으며, 이제 문서는 batched burst가 raw completion에도 아무것도 저장하지 않는다고 말한다. Chat 턴 행은 offset을 읽기 전에 skip된다. Live로 측정하지는 않았다.

### 2.6 Qwen 3.5와 Nemotron-H의 `burst_donation_key` arm
#3934는 이 family들이 어느 arm에 걸리는지 물었다. PR은 코드로만 답한다. 둘 다 scheduler-owned layer state를 선언하므로 B=1 slice의 offset이 실제 state offset이다 (첫 arm, 또는 tail 하나 너머에서의 거절). Chat 턴은 이제 key에 전혀 도달하지 않는다. 두 family 모두 측정하지 않았다. 호스트에 Nemotron-H MTP checkpoint가 없고, `qwen3.8-27b-4bit`에 `qwen3.8-27b-mtp-bf16` drafter를 붙인 raw `/v1/completions` probe는 MTP를 켜지 못했다 (`MLXCEL_MTP_ALLOW_INEXACT=1`을 설정해도 exactness probe가 block size 3에서 거절, 원인은 조사하지 않음).

### 2.7 Replay 스크립트
`--no-tools`는 tool 목록을 빼서 warm-up이 돌 수 있게 하고, 요약 JSON에 `tools` 필드를 기록한다. `--turn-gap`은 cached와 cold 요청 모두 뒤에서 잠시 기다린다. 그러면 대기 중인 warm-up이 유휴 scheduler에서 돌고, cold reference가 스스로 queue한 warm-up이 다음 `/v1/cache/reset` 전에 끝나서 다음 reference가 그것을 채택하지 않는다. 기본값(`--turn-gap 0`, tool 사용)은 이전 동작을 유지한다.

### 2.8 코드 품질 관점
- `burst_donation.rs`, `prompt_end_snapshot.rs`, `burst_prefill_capture.rs`, `store.rs`의 낡은 주석을 고쳐 썼다 (`store.rs`는 이제 #3040과 #3934 이후 classic이든 speculative든 chat 턴은 DECODED_TAIL이 켜졌을 때만 `Completion` 항목을 저장한다고 말한다).
- 새 테스트는 별도 파일 `scheduler_burst_chat_turn_tests.rs`에 있고 `scheduler/mod.rs`에서 `#[path]`로 연결되며, `scheduler_burst_snapshot_tests.rs`에서 `pub(super)`로 연 helper를 재사용한다.

---

## 3. 기술적 선택과 그 이유

### 3.1 Lookup의 origin 규칙(option (b)) 대신 donation에서 skip(option (a))
**컨텍스트:** decode 항목이 이기지 못하게 막을 수 있는 곳은 burst 종료 지점과 store의 lookup 두 곳이다.

**고려한 대안:**
- Option (b): lookup에서 `Completion` 항목이 요청의 `Boundary` 항목을 이기지 못하게 한다. Warm-up이 `Completion` 항목을 복원해 그 행을 `Boundary`로 다시 저장하는 것은 막지 못하고, store에 origin 정책을 더한다.
- Option (a): 항목을 저장하지 않는다 (선택).

**선택 이유:** 저장하지 않으면 lookup 경로와 warm-up 경로가 모두 막히고, burst 종료가 classic 종료와 같은 predicate를 쓰게 되어 규칙 하나로 두 경로를 다스린다.

**트레이드오프:** 경계를 capture하지 않는 경로의 chat 턴은 잘라 쓰던 재사용을 잃는다 (156, 170 token 수치는 이제 문서에서 #3922 이전 값이며 decode 행을 포함했다고 단서를 붙였다).

### 3.2 바로 반환하지 않고 `prompt_cache_prompt_end_stored`에 기록
**선택 이유:** `!considered` 분기는 이미 donation이 소유한 시퀀스별 bookkeeping(집합 항목과 컨텍스트)을 정리한다. 집합에 넣고 그 분기를 실행하게 하면 정리가 한 곳에 남고 reject 카운터도 건드리지 않는다.

### 3.3 Legacy와 batched arm은 호출 지점에서 구동
**컨텍스트:** 작은 fixture로는 legacy burst(`MLXCEL_MTP_TICK_SLICE=0`으로만 선택)나 batched burst(Gemma 4와 DFlash target만 batch)를 돌릴 수 없다.

**선택 이유:** 두 arm 모두 같은 함수에 도달한다. 테스트는 decode 도중 멈춘 classic fixture에서 `finish_speculative_b1`(B=1과 legacy 호출)과, batched 루프처럼 `donate_finished_burst_cache`를 직접 호출한다. Prefill을 classic으로 끝내지 않는 burst를 흉내 내기 위해 시퀀스를 `prompt_cache_prompt_end_stored`에서 미리 뺀다.

**트레이드오프:** 이 테스트들은 donation 로직을 증명할 뿐, 실제 legacy나 batched burst가 기대한 컨텍스트로 그 함수에 도달한다는 것은 증명하지 않는다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
  burst finish -> donate_finished_burst_cache
    considered? -> read state offset -> burst_donation_key
                -> store Completion(prompt + reply rows held)
  next turn lookup: longest prefix wins -> Completion@23 over Boundary@10
  #1144 warm-up: restores Completion, re-stores as Boundary

[After]
  burst finish -> donate_finished_burst_cache
    healthy && cache active && snapshot family && !DECODED_TAIL && history boundary?
      -> log_burst_boundary_gap_once ; prompt_end_stored.insert(seq)
    considered (now false) -> donate_finished_sequence_cache -> clears, stores nothing
  next turn lookup / warm-up: longest prefix is the Boundary snapshot
  raw completion / detached-KV / DECODED_TAIL=1: unchanged
```

### 4.2 주요 코드 변경

| 파일 | 변경 내용 |
|------|----------|
| `src/server/batch/scheduler/burst_donation.rs` | `burst_turn_skips_end_snapshot` 추가; `considered` 앞의 skip 분기; 로그를 분기 안으로 옮기고 조건과 메시지 변경; `blocks_snapshot_truncation` 삭제; `burst_misses_history_boundary` 매개변수를 `snapshot_family`로 변경; doc comment 재작성 |
| `src/server/batch/scheduler/prompt_end_snapshot.rs`, `burst_prefill_capture.rs`, `src/server/prompt_cache/store.rs` | 주석만 수정 |
| `src/server/batch/scheduler/mod.rs` | `scheduler_burst_chat_turn_tests` 등록 |
| `src/server/batch/scheduler_burst_chat_turn_tests.rs` (신규) | 테스트 5개: raw burst 연쇄는 항목 유지, warm-up은 경계 복원, B=1/legacy 종료는 저장 없음, batched 행은 저장 없음, DECODED_TAIL은 항목 유지 |
| `src/server/batch/scheduler_burst_snapshot_tests.rs` | `stopped_mid_decode_with_history`, `peek_origin`; `run_mellum_chat`가 `Option<&[i32]>`와 `max_tokens`를 받음; 연장 턴 테스트 추가; 로그 predicate 테스트 갱신 |
| `scripts/bench_prompt_cache_replay.py` | `--no-tools`, `--turn-gap`, 출력의 `tools` 필드 |
| `docs/CONTINUOUS_BATCHING.md` | #3040, warm-up, #3922, #3907 단락 갱신 |

### 4.3 데이터 모델 변경
없음. 서버의 API, flag, 환경 변수 변경도 없다.

---

## 5. 학습 포인트

### 5.1 한 종료 경로에서 강제한 규칙은 병렬 경로를 덮지 않는다
**개념:** 여러 실행 경로가 같은 저장 단계로 끝날 때, 그중 하나만 거치는 단계(`finish_prefill`)에서 강제한 정책은 나머지 경로를 덮지 못한다.

**이 PR에서의 적용:** #3040 규칙은 classic prefill 종료에 있었다. 수정은 같은 predicate를 모든 burst arm이 호출하는 함수로 옮겨, 공통 지점에서 규칙이 적용되게 한다.

### 5.2 "가장 긴 prefix가 이긴다"면 저장된 모든 항목이 곧 정책이다
**개념:** origin을 보지 않는 cache는 가장 긴 것을 돌려준다. 어떤 행을 재사용해도 되는지에 관한 정확성 규칙은 저장 시점에 강제해야 하며, 그렇지 않으면 모든 소비자(여기서는 lookup과 warm-up)가 각자 필터를 가져야 한다.

**이 PR에서의 적용:** Option (b)는 lookup만 거르고 warm-up을 놓쳤을 것이다. 항목을 저장하지 않으면 모든 소비자가 덮인다.

### 5.3 벤치마크가 실제로 그 기능을 거치는지 확인하라
**개념:** 요청 속성에 따라 꺼지는 기능은 두 벤치마크 arm을 조용히 같은 것으로 만들 수 있다.

**이 PR에서의 적용:** Replay가 항상 tool을 보냈으므로 warm-up은 돌지 않았고 on/off 행은 같은 측정이었다. PR은 이를 밝히고 `--no-tools`를 추가했으며, #3040 표가 warm-up 없이 측정되었다는 점은 다시 측정한 것이 아니라 코드에서 읽은 것이라고 적었다.

---

## 6. 추가 학습 자료

### 주요 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| History 경계 스냅샷 (#1143) | chat history가 끝나는 지점의 state, history token을 key로 함 | 다음 chat 턴이 써야 할 복원 지점 |
| Completion 스냅샷 | `prompt + reply` 중 state가 가진 행을 key로 하는 end-of-generation state | 이 PR이 chat 턴에서 저장을 멈춘 decode 항목 |
| `prompt_cache_prompt_end_stored` | "종료 시 더 저장하지 말 것"을 뜻하는 시퀀스별 집합 | 수정이 재사용하는 bookkeeping |
| #1144 next-turn warm-up | 유휴 시간에 가장 긴 저장 스냅샷에서 다음 턴의 history를 prefill해 `Boundary`로 저장 | decode 행이 퍼질 수 있던 두 번째 경로 |
| `MLXCEL_PROMPT_CACHE_DECODED_TAIL` | #3040 이전 동작을 되살리는 opt-in | classic과 burst 턴 모두에서 end 항목 유지 |

### 관련 PR/이슈
- #3934 (이 PR이 닫음), #3040, #3922 / PR #3923, #3909, #3907, #1144, #1143, #3929 (GB10에서 B=1 MTP를 기본으로 만들 수 있음), #3930 (classic 턴 2의 cached 대 cold partition).

---

## 7. 검증

### PR 테스트 계획 (PR 본문 기준)
- 실패 우선: 수정 전 `burst_donation.rs`에서 새 chat-turn 테스트 5개 중 4개가 실패한다. 연장 턴과 warm-up peek은 `Boundary@10` 대신 `Completion@23`을 돌려주고, B=1/legacy 종료와 batched 행 테스트는 스냅샷을 저장한다.
- 수정 후 `scheduler_burst_snapshot_tests`와 `scheduler_burst_chat_turn_tests`: 13개 통과.
- #3934가 지정한 전체 `server::batch::scheduler` filter 대신 다음 모듈을 돌렸고 모두 통과했다: completion_snapshot 9, model_owned_cache 10, warmup_boundary 7, prompt_cache_metrics 7, dflash_routing 4, quantized_snapshot 4, whole_prompt_hit 5, state_checkpoint 4, raon 2, request_memory 6, prompt_lookup 29, inkling_prompt_lookup 2, structure 2, prefill_span_coverage 3.
- `cargo clippy --profile test-fast --features cuda -p mlxcel --lib --tests -- -D warnings`, `cargo fmt --check`, `scripts/ci` 검사 3개 통과. 호스트에 `ruff`가 없어 스크립트는 `py_compile`만 통과했다.

### Live replay (GB10, PR 본문 기준)
`Mellum2.1-12B-A2.5B-Thinking-MTP`, `--model-draft`는 모델 자신, `MLXCEL_ENABLE_MTP_B1=1`, `MLXCEL_SDPA_DETERMINISTIC=1`, `--live-replies --verify`, arm당 n=1. 모든 실행이 `origin=Boundary` 스냅샷만 저장했고 (`Completion` 0개) `state_offset_mismatch`는 0건이었다.

| workload | warm-up | 실행된 warm-up | cold 일치 |
|---|---|---|---|
| 이슈 기본값 (thinking on, tools) | on | 0 | 16 중 8 |
| 이슈 기본값 (thinking on, tools) | `MLXCEL_DISABLE_CACHE_WARMUP=1` | 0 | 16 중 8 |
| thinking off, tools | on / off | 0 / 0 | 16 중 14 / 14 |
| thinking off, `--no-tools --turn-gap 3` | on | 16 | 16 중 14 (C2, C3) |
| thinking off, `--no-tools --turn-gap 3` | `MLXCEL_DISABLE_CACHE_WARMUP=1` | 0 | 16 중 15 (C2) |

이슈 설정에서는 두 warm-up arm이 같은 측정이다. 요청에 tool이 있어 warm-up이 돌지 않는다 (thinking on, 32 token에서는 reply가 비어 있어 그것만으로도 건너뛴다). `--no-tools` 행에서는 warm-up 항목이 경계 + 40 token에서 채택되었다. C3는 warm-up이 있을 때만 다르다. 7,014-token 경계에서 복원한 7,054 token을 채택했고, 다른 arm은 7,014를 채택했다. 둘 다 cold grid를 벗어난 연쇄 hit이며 #3930과 부합하지만 원인을 더 규명하지는 않았다.

### Orchestrator gate
main을 병합한 bb7be1231에서의 오케스트레이터 게이트(GB10, gpu-lock, `--test-threads=1`): clippy `-D warnings`(lib, tests) 통과. lib 필터 `server::batch::scheduler` 400개, `prompt_cache` 435개, `burst` 102개, `mtp_policy` 66개, `model_provider` 90개, `prompt_lookup` 41개 통과, 실패 0, 모든 실행이 정상 종료. 정합성 검사와 fmt 통과.

Nemotron-H 실서버 재생(오케스트레이터, 수정 브랜치만, n=1): `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, 내장 MTP 헤드를 드래프터로 사용(적응형 정책이 저장된 Enable 판정을 읽음, 수락률 약 0.71), `MLXCEL_SDPA_DETERMINISTIC=1`, `--ctx-size 32768`(지정하지 않으면 4096으로 잡힘), 도구를 포함한 `bench_prompt_cache_replay.py --verify`: 요청 16개, 프롬프트 토큰 178,282개 중 124,710개 재사용, 콜드 기준과 동일 9/16(불일치 A3~A7, A9, C3). 서버가 넣은 스냅샷 32개는 모두 `origin=Boundary`였고 생성 종료 시점 항목은 하나도 없었다. 수정 전 main 비교 실행이 없어 9/16을 기준선과 비교할 수 없고, 불일치 원인도 규명하지 않았다(#3930 분할 차이로 추정, 미검증). warm-up을 거치는 `--no-tools --turn-gap 3` 실행은 결과가 나오기 전에 호스트 메모리 부족으로 중단되었고 다시 돌리지 않았다.

정정 (2026-12-14): 이 재생은 speculative burst를 실행하지 않았다. `--ctx-size 32768`과 기본 auto `--parallel`로 시작해 `kv_unified=true`가 기록됐고, 이 모드에서 `try_speculative_burst`는 로그 없이 burst를 거절한다 (#3960, PR #4035에서 발견). "acceptance 약 0.71"은 시작 시 정책이 불러온 저장된 판정이지 이 실행의 측정값이 아니다. 따라서 이 행은 classic decode가 `Boundary` 스냅샷만 저장했다는 것을 보여줄 뿐이며 (#3040이 이미 다룬 동작), Nemotron-H에서 burst 수정의 증거가 아니다. `--ctx-size` 없이 실행하면 현재 main에서 이 체크포인트의 burst는 두 번째 burst 요청에서 서버를 중단시킨다. 이 crash는 #4036에서 추적한다.

---

## 8. 변경 요약

### 통계 (PR 커밋만)
| 항목 | 값 |
|------|-----|
| 변경 파일 | 9 |
| 추가 줄 | +419 |
| 삭제 줄 | -85 |
| 추가 테스트 | 6 (`scheduler_burst_chat_turn_tests.rs` 5개, `scheduler_burst_snapshot_tests.rs` 1개); 기존 테스트 2개 수정 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 버그 수정 | 1 | 경계가 있는 burst chat 턴은 end-of-generation 스냅샷을 저장하지 않음 |
| 테스트 | 6 | 연장 턴, raw 연쇄, warm-up, B=1/legacy 종료, batched 행, DECODED_TAIL |
| 도구 | 1 | Replay 스크립트 `--no-tools`, `--turn-gap` |
| 문서 | 1 | `docs/CONTINUOUS_BATCHING.md`의 #3040, warm-up, #3922, #3907 단락 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `8a2848b70` | fix | stop burst chat turns from storing a decode-written snapshot |
| `626a5736a` | update | let the prompt-cache replay exercise the next-turn warm-up |
| `a8d08e673` | docs | qualify the burst donation and warm-up replay claims |

브랜치에는 main을 병합한 `bb7be1231`도 있으나 자체 변경은 없다.

---

## 9. 한계와 후속 조치

### 이 PR에서 검증하지 않은 것
- **수정 전 main replay arm 없음.** 모든 live 행이 수정본에서 돌았으므로 PR은 match 수의 변화를 주장하지 않는다. Mellum에서는 다음 render가 `prompt + reply`를 연장하지 않으므로 main도 경계를 채택했을 가능성이 높다. 결함의 증거는 seam 테스트와 #3934의 재현이다.
- **`burst_donation_key` arm 미측정.** Nemotron-H와 Qwen 3.5의 arm은 코드로만 기술했다. Nemotron-H MTP checkpoint가 없었고, Qwen 3.5 probe(`qwen3.8-27b-4bit`와 `qwen3.8-27b-mtp-bf16`)는 MTP를 켜지 못했다. Exactness probe가 block size 3에서 거절한 이유는 조사하지 않았다.
- **Warm-up은 tool 없이만 도달 가능.** Chat route는 tool call을 파싱하는 요청에서 #1144 warm-up을 건너뛰므로 warm-up arm은 `--no-tools`로만 측정할 수 있다. 이슈의 기본 workload로는 이를 거칠 수 없고, #3040 replay 표가 warm-up 없이 측정되었다는 점은 다시 측정하지 않고 코드로 읽은 것이다.
- **불일치 원인 미규명.** #3934는 모든 행이 cold와 일치하거나 모든 불일치의 원인이 규명되는 것을 통과로 정의한다. C2와 C3 불일치는 #3930 partition 효과와 부합한다고만 기술했고 원인을 규명하지 않았다.
- **실제 legacy와 batched burst는 실행하지 않음.** 두 arm은 donation 호출 지점에서만 다뤘고, raw completion에 대한 B>1 거절은 코드로 읽었다.
- `--no-cache-prompt` 턴 2 비교는 돌리지 않았다 (그 서버는 턴마다 다른 partition을 씀, #3930). 전체 `server::batch::scheduler` filter와 `ruff`도 돌리지 않았다.

### 권장
- [ ] `prompt + reply`를 연장하는 render의 workload에서 수정 전 main과 이 브랜치를 비교하는 replay를 돌려 match 수 효과를 직접 보인다.
- [ ] MTP pairing이 켜지면 Nemotron-H와 Qwen 3.5의 `burst_donation_key` arm을 측정한다.
- [ ] #3929가 B=1 MTP를 기본으로 만들면 이 trade-off를 다시 검토한다.

---

## 부록

### A. 재현
```sh
cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_burst_snapshot_tests -- --test-threads=1
cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_burst_chat_turn_tests -- --test-threads=1
scripts/bench_prompt_cache_replay.py --port 8080 --label warmup-on --live-replies --verify --no-tools --turn-gap 3 --out r.json
```

### B. 참고 자료
- `src/server/batch/scheduler/burst_donation.rs`
- `src/server/batch/scheduler/prompt_end_snapshot.rs`, `src/server/batch/scheduler/prompt_cache.rs`
- `src/server/batch/scheduler/speculative_finalize.rs` (donation 호출 지점)
- `src/server/batch/scheduler_burst_chat_turn_tests.rs`, `src/server/batch/scheduler_burst_snapshot_tests.rs`
- `scripts/bench_prompt_cache_replay.py`, `docs/CONTINUOUS_BATCHING.md`
- 이슈 #3934와 PR #3964 본문
