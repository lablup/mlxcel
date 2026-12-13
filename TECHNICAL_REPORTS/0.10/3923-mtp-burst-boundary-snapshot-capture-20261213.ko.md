# PR #3923: MTP drafter prefill 안에서 chat history 경계 snapshot 캡처

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open, #3922 종료 예정, Qwen 3.5와 Nemotron-H는 tiny fixture로만 검증)
**언어**: Rust
**위험도**: 중간 (Nemotron-H와 Qwen 3.5 chat 프롬프트의 burst prefill 분할을 classic snapshot 경계로 옮기고, 대상이 되는 모든 B=1 MTP slice의 slice 0에서 prompt-cache insert를 추가함)

## 요약

B=1 MTP speculative slice는 프롬프트 prefill을 drafter target 안에서 실행하며, 그동안 slice 0 전체에 걸쳐 pool에서 빌린 시퀀스 상태를 사용한다. 그래서 scheduler는 chat history 경계 시점의 상태를 볼 수 없었고, burst는 `prompt + reply` 키의 end-of-generation snapshot만 저장했다. 잘라낼 수 없는 상태(Nemotron-H와 Qwen 3.5의 recurrent 레이어, 1,024 토큰 ring이 한 바퀴 돈 뒤의 Mellum)에서는 다음 chat 턴이 0 토큰을 cache했다. PR #3915는 이 공백을 로그로만 남겼다. 이 PR은 Mellum, Nemotron-H(text와 Nano Omni), Qwen 3.5(text, MoE, VLM) target에서 이 공백을 닫는다. scheduler는 pool을 빌리기 전에 history 경계용 캡처를 만들고, adapter는 그 경계에서 끝나는 segment 단위로 prefill을 실행한 뒤 경계 segment 직후에 빌린 `&[LayerState]`를 캡처에 넘긴다. scheduler는 slice 0이 끝나기 전에 이 사본을 classic insert 경로(`prompt[..boundary]`, `SnapshotOrigin::Boundary`, 같은 gate)로 저장한다. GB10에서 `Mellum2.1-12B-A2.5B-Thinking-MTP`의 2,354 토큰으로 시작하는 3턴 chat은 0/2351/2365 토큰을 cache하며(main은 0/0/0), 모든 응답이 cache를 켠 classic 서버와 바이트 단위로 같다(#1201). 경계에서 끝나는 segment를 얻기 위해 Nemotron-H와 Qwen 3.5는 burst prefill을 classic plan의 snapshot 경계에서 나누게 되었고, 이는 두 계열의 분할 변경이다. B>1 batched burst, legacy run-to-completion burst(`MLXCEL_MTP_TICK_SLICE=0`), 그 밖의 drafter target(Gemma 4 포함)은 여전히 경계 snapshot을 저장하지 않으며 #3915의 INFO 로그를 남긴다.

---

## 1. 문제 정의

### 1.1 배경

classic 서빙은 chat 프롬프트의 prefill을 history 경계에서 나누고 그 시점의 시퀀스 상태를 복사한다(#1143). 같은 history로 렌더링되어 시작하는 다음 chat 턴은 그 사본에서 이어간다. #3040 이후 history 경계가 있는 chat 턴은 completion snapshot을 아예 저장하지 않는다. decode로 쓴 tail은 어떤 cold prefill 분할과도 맞지 않기 때문이다. 따라서 다음 턴이 adopt할 수 있는 엔트리는 경계 snapshot 하나뿐이다.

speculative MTP burst(`--model-draft`)는 classic 경로로 prefill을 끝내지 않는다. drafter target adapter가 프롬프트를 직접 forward하면서 drafter에 필요한 hidden state를 보관하고, B=1 slice 설계(#3052)에서 adapter는 slice 0 내내 `pool.layer_state_mut(seq_id)`를 쥐고 있다. scheduler는 piece 사이에서 상태를 읽을 수 없으므로 경계 snapshot이 만들어지지 않았다.

### 1.2 기존 문제점

- **잘라낼 수 없는 상태에서는 burst 뒤 chat 턴이 0을 cache한다.** burst가 저장하는 유일한 엔트리는 `prompt + reply` 키의 end-of-generation snapshot이다. 다시 렌더링된 다음 chat 턴은 그 키를 확장하지 않으며, recurrent 상태나 한 바퀴 돈 sliding ring은 공유 prefix까지 잘라낼 수 없다. 첫 턴이 2,354 토큰인 Mellum은 2턴과 3턴에서 0을 cache했고, Nemotron 3.5 Super VL NVFP4는 raw `/v1/completions` 체인이 537, 600 토큰을 재사용하는 동안 chat 2턴은 0이었다(#3915에서 측정).
- **#3915는 로그와 문서화 쪽을 택했다.** `burst_misses_history_boundary`와 프로세스당 한 번 남는 INFO 로그를 추가하고, 정확한 수정은 #3922로 남겼다. target adapter 수정을 막던 #3878(PR #3911)은 이후 머지되었다.
- **Nemotron-H와 Qwen 3.5의 burst prefill은 snapshot 경계에서 나뉘지 않았다.** Nemotron-H는 prefill chunk 단위로만, Qwen 3.5는 한 번의 forward로 프롬프트를 처리했다. 어느 쪽도 history 경계에서 끝나는 piece가 없었으므로, 캡처 hook이 있어도 실행될 지점이 없었다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|------------|
| Nemotron-H, Qwen 3.5, 긴 컨텍스트 Mellum의 speculative chat이 매 턴 history 전체를 다시 prefill | 중간 (대화가 길어질수록 TTFT 증가, 잘못된 출력은 없음) | 이 PR 이전에는 높음 |
| 새 segment 분할이 burst prefill의 연산을 바꿔 drafter와 classic의 바이트 일치(#1201)를 깨뜨림 | 높음 (조용한 출력 차이) | Mellum은 낮음(분할 불변, 측정상 일치), 실제 Nemotron-H와 Qwen 3.5 체크포인트에서는 미측정 |
| 캡처된 snapshot이 잘못된 키로 저장되거나 요청의 prompt-cache 컨텍스트가 사라진 뒤에 저장됨 | 높음 (잘못된 prefix 상태 adopt) 또는 재사용 손실 | 낮음 (classic insert 경로로, slice 0 종료 확인 전에 저장) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

새 입력 경로는 없다. 캡처 위치는 classic plan이 이미 쓰는 `history_boundary_split`에서 나오고, 저장 키는 `seq.prompt_tokens[..boundary]`이다. insert는 `insert_history_boundary_snapshot`과 같은 gate(최소 prefix, 메모리 예약, snapshot growth gate, 지원하지 않는 KV 모드)를 거치므로, burst가 classic 서빙이 거절할 엔트리를 저장할 수는 없다.

### 2.2 성능 관점

decode 루프는 바뀌지 않았다. 대상 chat 턴마다 prefill에 경계 segment hidden의 `eval` 한 번과 상태 복사 한 번이 더해지며, classic prefill이 그 경계에서 하는 일과 같다. Nemotron-H와 Qwen 3.5 chat 프롬프트는 전보다 많은 piece로 forward된다(system-prompt root, history 경계, 주기적 checkpoint에서 분할). 처리량이나 TTFT 벤치마크는 실행하지 않았다.

GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP`, `--model-draft`는 자기 자신, `MLXCEL_ENABLE_MTP_B1=1`, `MLXCEL_SDPA_DETERMINISTIC=1`, 2,354 토큰(1,024 토큰 window 초과)으로 시작하는 3턴 chat:

| 경우 | cache된 토큰 (1/2/3턴) | 출력 |
|------|------------------------|------|
| main | 0 / 0 / 0 | 비교하지 않음 |
| 이 PR | 0 / 2351 / 2365 | 모든 턴이 MTP slice로 실행(acceptance 0.74~0.92), 각 응답이 같은 cache 설정의 classic 서버와 바이트 단위로 같음(#1201) |

`--no-cache-prompt` classic 서버는 1턴과 3턴은 같았지만 2턴에서 여섯 번째 reasoning 토큰 즈음부터 달라졌다. 같은 차이가 cache를 켠 classic 서버와 끈 classic 서버 사이에서도 나타나므로, 이는 classic의 cache 재개와 cold prefill의 차이이며 이 변경보다 앞서 있었고 여기서는 조사하지 않았다.

### 2.3 호환성 및 의존성

- **Breaking Changes**: API나 플래그 변경은 없다. 동작 변경: Nemotron-H와 Qwen 3.5의 burst prefill(B=1 slice와 legacy burst)이 chat 프롬프트를 classic snapshot 경계에서 나눈다. raw completion은 `--checkpoint-min-step`으로 주기적 checkpoint를 설정하지 않는 한 이전 분할을 유지한다. Qwen 3.5는 각 segment를 여전히 한 piece로 forward하고 classic은 prefill chunk보다 긴 segment를 chunk piece로 자르므로, Qwen 3.5의 burst 분할은 classic에 가까워졌지만 긴 segment에서는 같지 않다.
- **신규 의존성**: 없음.
- **호환성**: 실제 체크포인트 실행은 GB10 CUDA의 Mellum뿐이다. Qwen 3.5 MTP는 GB10에서 실행할 수 없다(`Qwen35Model::mtp_exactness_allows`가 Metal을 요구하며, `qwen3.8-27b-4bit`는 `MLXCEL_MTP_ALLOW_INEXACT=1`에서도 classic으로 내려갔다). Nemotron 3.5 Super VL NVFP4(약 70 GB)는 공유 호스트에서 실행하지 않았다. Metal은 실행하지 않았다.

### 2.4 코드 품질

- **테스트**: 새 테스트 5개, 확장 1개(7절). 구현자의 범위 테스트(`gpu-lock`, `--test-threads=1`): 117 통과, 0 실패, 3 무시(실제 체크포인트 필요). 구현자는 clippy `-D warnings`(lib와 tests, cuda), `cargo fmt --check`, `scripts/ci` 검사 세 가지도 실행했다.
- **오케스트레이터 gate (clippy와 범위 테스트)**: 10379ebf9에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 범위 필터 12개 (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 통과, 0 실패, 20 무시, contract 검사와 `cargo fmt --check` 통과
- **구조**: segment 분할은 세 adapter가 공유하는 helper 하나(`run_prefill_segments`)에 있어서, 각 adapter는 segment별 forward와 빌린 상태에 접근하는 방법만 제공한다. insert 경로는 gate를 복제하는 대신 `SnapshotSource` 매개변수를 받는다.
- **기술 부채**: B>1 batched burst, legacy burst, Gemma 4는 아직 대상이 아니다(8절).

---

## 3. 기술적 선택과 그 이유

### 3.1 history를 classic으로 먼저 prefill하지 않고 adapter prefill 안에서 캡처

**상황:** scheduler에는 history 경계 시점의 상태가 필요하지만, adapter가 slice 0 내내 그 상태를 빌려 쥐고 있다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|------|------|------|
| history segment를 classic plan prefill로 처리해 snapshot을 만든 뒤 경계부터 burst 시작 | adapter 수정 불필요 | drafter가 시드로 쓰는 prefix hidden state를 잃어 매 chat 턴의 draft 품질이 떨어짐 |
| 경계에서 borrow를 끝내고 다시 빌림 | scheduler가 평소처럼 pool을 읽음 | slice 0이 두 세션으로 나뉘며, prefill 끝의 첫 토큰 샘플링은 adapter 소관 |
| **선택: scheduler가 borrow 전에 만든 `PrefillCapture`를 adapter가 경계 segment 직후 빌린 `&[LayerState]`에 대해 호출** | drafter가 prefix 전체를 유지, forward 연산 불변, borrow 한 번 | 대상 adapter마다 hook이 필요하고, hook이 없는 계열은 대상 밖 |

**선택 근거:** 이슈가 drafter 컨텍스트 이유로 첫 번째 대안을 기각했다. 캡처는 상태를 읽기만 하고, 각 캡처 지점은 prefill range 하나의 끝이므로 adapter는 캡처 유무와 관계없이 같은 range를 같은 순서로 실행한다. `run_prefill_segments`는 range를 캡처 지점에서 끝나는 묶음으로 나눠 묶음마다 forward하고, 콜백 전에 그 묶음의 hidden을 evaluate하며(classic prefill이 snapshot 경계에서 끝나는 piece를 evaluate하는 것과 같다), hidden state를 시퀀스 축으로 이어 붙여 호출자가 한 번의 호출과 같은 shape을 받게 한다. 캡처가 없으면 이전처럼 모든 range를 한 번에 forward한다.

**트레이드오프:** 경계에서의 추가 `eval`은 캡처하지 않는 경로보다 한 piece 일찍 materialize를 강제한다. 값은 바뀌지 않으며 classic prefill도 같은 일을 한다.

### 3.2 snapshot 캡처를 pool에서 분리 (`LayerStateCapture`)

**상황:** `snapshot_sequence_state`는 `pool.layer_state(seq_id)`에서 레이어를 읽었는데, adapter가 빌리고 있는 동안에는 쓸 수 없다.

**선택 근거:** `LayerStateCapture`는 계열의 `StatePolicy`와 시퀀스 id를 들고 있고, pool을 빌리기 전에 모델로부터 만들어지며(모델이 자체 snapshot hook을 쓰거나, snapshot 인코딩이 없거나, 이 시퀀스를 거절하면 `None`), 임의의 `&[LayerState]`에 `policy.snapshot`을 적용한다. `snapshot_sequence_state`도 이제 이것을 만들어 pool 상태에 적용하므로, 두 경로가 같은 인코더와 같은 거절 로그를 공유한다.

### 3.3 classic insert 경로로, slice 0 종료 확인 전에 저장

**상황:** 캡처된 사본은 classic 경계 snapshot과 똑같이 키를 정하고 gate를 거쳐야 하며, slice 0 안에서 끝나는 요청은 finalize 단계에서 prompt-cache 컨텍스트를 버린다.

**선택 근거:** `insert_model_state_snapshot`을 `SnapshotSource`(`Pool` 또는 `Captured(Option<ModelStateSnapshot>)`)를 받는 `insert_state_snapshot`으로 나눴고, snapshot을 읽기 전의 모든 gate를 공유한다. `store_burst_prefill_capture`는 `begin_slice_session`이 `Ok`를 반환한 직후, `job.finished()`를 확인하기 전에, 즉 `prompt_cache_seq_ctx`가 아직 컨텍스트를 들고 있을 때 실행된다. 키는 `SnapshotOrigin::Boundary`의 `prompt[..boundary]`이고, `encoded_span`은 classic과 같이 키의 RoPE 구간을 고르는 전체 프롬프트 길이다. adapter가 경계에 도달하지 않았다면 아무것도 저장하지 않고 debug 로그를 남긴다.

**트레이드오프:** `begin_slice_session`이 실패하면 캡처도 함께 버려진다. 그 요청은 main과 마찬가지로 경계 엔트리를 갖지 않는다.

### 3.4 Nemotron-H와 Qwen 3.5를 classic snapshot 경계에서 분할

**상황:** 캡처에는 경계에서 끝나는 prefill piece가 필요하다. Mellum(Gemma 4와 같이)은 이미 `mtp_prefill_ranges`로 classic 경계에서 나눴지만 Nemotron-H와 Qwen 3.5는 그렇지 않았다.

**선택 근거:** Nemotron-H에는 모델 자신의 `PrefillCaps`로 `PrefillPlan::with_prefix(len, start, splits, chunk, caps)`를 만드는 `NemotronHModel::mtp_prefill_ranges`가 추가되었다. classic prefill이 만드는 plan과 같다. `forward_prefill_ranges_with_hidden_for_sequence`는 이제 그 range를 받는다. Qwen 3.5는 공용 `mtp_prefill_ranges`를 chunk 0(chunk 분할 없음)으로 써서 경계에서만 나눈다. 두 adapter 모두 `with_prefill_boundary`를 얻었고, scheduler와 legacy burst(`speculative_burst.rs`)가 이를 넘긴다. 이 변경은 burst 분할을 classic 분할 쪽으로 옮기며, #1201의 바이트 일치에 필요한 방향이다.

**트레이드오프:** 캡처가 없는 경우(legacy burst, 주기적 checkpoint를 설정한 raw completion)에도 두 계열의 동작이 바뀐다. Qwen 3.5는 prefill chunk보다 긴 segment에서 여전히 classic과 다르다. 이 PR에서 두 계열의 실제 체크포인트 출력을 classic과 비교하지는 않았다.

### 3.5 엔트리가 실제로 저장된 경우에만 #3915 INFO 로그 생략

**선택 근거:** `burst_misses_history_boundary`에 `boundary_captured` 인자가 추가되었다. 값은 insert가 store의 `inserts` 카운터를 올렸을 때만 채워지는 시퀀스별 집합 `burst_boundary_captured`에서 오며, `release_sequence_caches`에서 비워진다. insert gate가 거절한 캡처(prefix가 너무 짧음, 메모리 예약)는 종료 시 여전히 공백을 로그로 남기므로, 이 로그는 계속 "이 턴은 이어갈 엔트리를 남기지 않았다"는 뜻을 유지한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
slice 0: pool borrow -> adapter prefill (Nemotron-H: chunk만, Qwen 3.5: forward 한 번)
  -> 첫 토큰 -> ... -> 종료: end-of-generation snapshot 저장 (prompt + reply)
잘라낼 수 없는 상태의 다음 chat 턴: cached 0

[After]
slice 0: burst_prefill_capture(seq) (history_boundary_split의 경계, LayerStateCapture)
  -> pool borrow -> classic 경계에서 나눈 adapter prefill
       -> 경계에서 끝나는 segment: hidden eval, capture.take(boundary, &layers)
  -> adapter가 pool 반납 -> store_burst_prefill_capture: prompt[..boundary], Boundary로 insert
  -> (종료 확인) -> ... -> 종료: end-of-generation donation은 그대로
다음 chat 턴: classic decode 뒤와 같이 경계 snapshot을 adopt
```

### 4.2 주요 코드 변경

**파일: `src/models/mtp_prefill_capture.rs`** (신규, +142): `PrefillCaptureSink`(closure용 blanket impl), `PrefillCapture`(지점과 sink, `segments`, `take`), `run_prefill_segments`.

**파일: `src/server/batch/scheduler/burst_prefill_capture.rs`** (신규, +183): `SnapshotSource`, `mtp_prefill_captures_snapshots`(대상 `LoadedModel` variant 7개), `BurstPrefillCapture`(지점 하나, 키 토큰, `encoded_span`, `LayerStateCapture`, `RefCell` 슬롯), `burst_prefill_capture`, `store_burst_prefill_capture`.

**파일: `src/server/prompt_cache/state_snapshot_dispatch.rs`** (+58/-17): `LayerStateCapture`와 리팩터링된 `snapshot_sequence_state`.

**파일: `src/server/batch/scheduler/prompt_cache.rs`** (+70/-11): `SnapshotSource`를 받는 `insert_state_snapshot`, `insert_captured_state_snapshot`, `history_boundary_split`와 `snapshot_splits`의 문서 갱신.

**파일: `src/server/batch/scheduler.rs`** (+26/-5): `start_mtp_slice_b1`에서 캡처를 만들고, Mellum, Nemotron-H, Nano Omni, Qwen 3.5 adapter에 `with_prefill_boundary`와 `with_prefill_capture`를 넘기며, 종료 확인 전에 캡처를 저장한다.

**Adapter**: `mellum_mtp_target.rs` (+31/-5), `nemotron_h_mtp_target.rs` (+55/-11), `nemotron_h_mtp_hooks.rs` (+44/-15), `qwen3_5_mtp_target.rs` (+82/-8, VLM wrapper의 전달용 builder 포함).

**기타**: `burst_donation.rs` (+11/-1), `mod.rs`, `config.rs`, `handoff.rs`(`burst_boundary_captured` 집합과 수명 관리), `speculative_burst.rs` (+8/-4, legacy burst가 경계를 넘김), `state_snapshot.rs`(re-export), `mellum_mtp_drafter.rs`(fixture 재사용을 위해 test 모듈을 `pub(crate)`로).

**문서**: `docs/CONTINUOUS_BATCHING.md` (+2/-2): speculative chat 단락을 대상 경로, 분할 변경, GB10 측정값으로 다시 쓰고, 여전히 공백 로그를 남기는 경로를 나열한다.

### 4.3 데이터 모델 변경

없음. 저장되는 엔트리는 classic 경계 snapshot과 형식과 origin이 같다.

---

## 5. 학습 포인트

### 5.1 한 단계 전체에 걸친 borrow는 소유자에게서 상태를 가린다

B=1 slice가 slice 0 내내 pool 상태를 빌리는 데는 이유가 있다(adapter가 prefill과 첫 샘플을 맡는다). 그 대가로 "piece N 이후의 상태"에 기대는 scheduler 쪽 hook이 모두 동작하지 않게 되었다. adapter에 미리 만든 읽기 전용 캡처를 넘기면 borrow를 나누지 않고도 hook을 되살릴 수 있다.

### 5.2 캡처 지점은 분할 지점이어야 한다

recurrent 상태나 ring 상태의 snapshot은 prefill이 실제로 멈추는 위치에서만 유효하다. 그래서 Nemotron-H와 Qwen 3.5에 hook을 넣으려면 분할을 바꿔야 했고, 이 부분이 이 PR에서 실제 출력 위험을 가진 부분이다. Mellum은 이미 classic plan을 따랐으므로 hook만 필요했다.

### 5.3 부수 효과는 실제로 일어난 일에 묶는다

INFO 로그 생략은 "캡처를 시도했다"가 아니라 store의 insert 카운터에 묶여 있다. 거절된 insert는 공백을 드러낸 채로 둔다.

---

## 6. 추가 학습 자료

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `PrefillCapture` | MTP target adapter에 넘기는 캡처 위치와 sink | drafter prefill에 들어가는 hook |
| `run_prefill_segments` | 캡처 지점에서 끝나는 묶음으로 range를 forward하고 사이에서 콜백 | 세 adapter의 공용 segment 분할 |
| `LayerStateCapture` | pool과 분리된 snapshot 인코더 | 빌린 레이어에서 캡처 |
| `history_boundary_split` | 시퀀스의 classic chat history 경계 | 캡처 지점과 키의 출처 |
| `SnapshotOrigin::Boundary` | history 경계 엔트리의 origin 태그 | classic과 같은 태그 |
| `MLXCEL_SDPA_DETERMINISTIC` | 결정적 CUDA SDPA 경로 | #1201 비교에 필요 |

### 관련 PR/이슈
- 이슈 #3922: 이 작업. #3915 / #3909: 공백을 로그로 남기고 문서화.
- #3878 (PR #3911): adapter 수정 잠금, 머지됨.
- #1143: classic history 경계 snapshot. #3040: 경계가 있는 chat 턴에서 completion snapshot 미저장.
- #1201: MTP 출력과 classic decode의 바이트 일치. #3794: burst cache donation.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 22 |
| 추가 라인 | +1148 |
| 삭제 라인 | -85 |
| 추가 테스트 | 5 (확장 1) |

새 테스트: `scheduler_burst_snapshot_tests`의 `chat_turn_after_a_burst_adopts_the_boundary_snapshot`(window 4 토큰인 tiny Mellum, scheduler를 거치는 실제 slice, 10 토큰 history: 2턴이 10을 cache, 캡처를 끄면 0 대 10으로 실패), `mtp_prefill_capture_adapter_tests`의 `mellum_prefill_capture_reads_the_boundary_state`, `nemotron_h_prefill_capture_reads_the_boundary_state`, `qwen35_prefill_capture_reads_the_boundary_state`(캡처가 첫 토큰, drafter hidden, 최종 상태를 바꾸지 않으며, 사본이 `prompt[..boundary]`를 따로 prefill한 상태와 같음), `mtp_prefill_capture_tests`의 `segments_end_at_capture_points_and_cover_every_range`. 확장: `burst_misses_history_boundary_only_for_snapshot_chat_turns`가 `boundary_captured`를 다룬다.

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| 기능 | 1 | Mellum, Nemotron-H, Qwen 3.5의 B=1 MTP slice에서 경계 snapshot 캡처 |
| 동작 변경 | 1 | Nemotron-H와 Qwen 3.5 burst prefill을 classic snapshot 경계에서 분할 |
| 리팩터링 | 2 | `LayerStateCapture`, `SnapshotSource`를 받는 `insert_state_snapshot` |
| 관측성 | 1 | 경계 엔트리가 저장되면 INFO 공백 로그 생략 |
| 문서 | 1 | `docs/CONTINUOUS_BATCHING.md` speculative chat 단락 |
| 테스트 | 파일 3개 | scheduler, adapter, segment 분할 테스트 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `10379ebf9` | feat | capture the history boundary inside the MTP prefill |

---

## 8. 후속 조치

### 필수
- [x] 오케스트레이터 gate (clippy와 범위 테스트): 10379ebf9에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 범위 필터 12개 (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 통과, 0 실패, 20 무시, contract 검사와 `cargo fmt --check` 통과

### 모니터링 필요
- Nemotron-H와 Qwen 3.5 speculative 서버의 chat 2턴 이후 `cached_tokens`. 대상 계열의 B=1 slice에서는 INFO 공백 로그가 더 이상 나타나지 않아야 한다.
- burst 분할이 바뀌었으므로 Nemotron-H와 Qwen 3.5 chat 프롬프트에서 drafter와 classic의 출력 일치.

### 향후 개선
- 실제 체크포인트 검증: Metal에서 Qwen 3.5 MTP(GB10에서는 `mtp_exactness_allows`로 막힘), Nemotron 3.5 Super VL NVFP4.
- 아직 경계 snapshot을 저장하지 않는 B>1 batched burst와 legacy burst(`MLXCEL_MTP_TICK_SLICE=0`), 그리고 이미 경계에서 나누지만 캡처를 받지 않는 Gemma 4 같은 다른 drafter target을 대상에 포함.
- Qwen 3.5 burst에서 prefill chunk보다 긴 segment를 chunk로 나눠 classic 분할과 정확히 맞추기.
- Mellum에서 classic cache 사용과 `--no-cache-prompt` 사이의 2턴 차이 조사(이 PR 이전부터 존재).

---

## 부록

### A. 테스트 결과
- 구현자: 범위 테스트(`gpu-lock`, `--test-threads=1`) 117 통과, 0 실패, 3 무시. clippy `-D warnings`(lib와 tests, cuda), `cargo fmt --check`, `scripts/ci` 검사 세 가지.
- 오케스트레이터 gate: 10379ebf9에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 범위 필터 12개 (mtp_prefill_capture, scheduler_burst_snapshot_tests, nemotron_h_mtp, qwen3_5_mtp_target, mellum_mtp, state_snapshot, speculative_burst, speculative_slice_tests, prompt_cache, scheduler_completion_snapshot_tests, scheduler_whole_prompt_hit_tests, scheduler_state_checkpoint_tests) 606 통과, 0 실패, 20 무시, contract 검사와 `cargo fmt --check` 통과

### B. 성능 벤치마크
- adopt와 출력 비교: 2.2절 참조. 처리량이나 TTFT 벤치마크는 실행하지 않았다.

### C. 참고 자료
- 이슈 #3922, PR #3923.
- `docs/CONTINUOUS_BATCHING.md`.
