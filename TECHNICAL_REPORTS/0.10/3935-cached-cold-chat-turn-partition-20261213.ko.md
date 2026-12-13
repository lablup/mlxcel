# PR #3935: cache를 쓴 chat 2턴과 cold 2턴의 차이 설명

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open, #3930 종료 예정, 이슈의 원래 프롬프트는 재현하지 않음)
**언어**: Rust, Markdown
**위험도**: 낮음 (동작 변경 없음: debug 로그 한 줄, 테스트 두 개, 테스트 helper 공개 범위, 문서 한 단락)

## 요약

이슈 #3930은 Mellum에서 cache를 켠 classic 서버와 `--no-cache-prompt` classic 서버가 chat 1턴과 3턴에서는 같지만 2턴에서 갈라진다고 보고하고, history 경계 restore가 `docs/CONTINUOUS_BATCHING.md`의 비트 동일성 보장을 깨는지 물었다. 이 PR의 결론은 깨지 않는다는 것이다. 차이는 prefill 분할에서 오며 코드 수정은 하지 않는다. 연쇄된 2턴은 1턴의 history 경계 snapshot(측정한 프롬프트에서 2,717 토큰)을 adopt하는데, 2,717은 cold 2턴 plan의 분할 지점이 아니므로 `PrefillPlan::reproduces`가 false이고 hit는 cold 실행이 한 번도 forward하지 않은 piece를 forward한다. 이슈의 기준선에는 두 번째 차이도 섞여 있다. `--no-cache-prompt` 서버는 어느 턴에서도 history 경계 분할이 없으므로 1턴부터 cache를 켠 서버와 분할이 다르다. GB10에서 `Mellum2.1-12B-A2.5B-Thinking-MTP`와 `MLXCEL_SDPA_DETERMINISTIC=1`로 측정하면, 연쇄된 2턴은 cache를 켠 cold 2턴과 completion 토큰 11에서 1 unit 차이의 near-tie로 갈라지고, 두 서버 모두 `--prefill-chunk-size 2717`로 고정하면 64개 위치 전부에서 토큰과 top-2 logprob이 같다. PR은 `run_prefill_piece`에 piece별 `tracing::debug!` 한 줄, 두 분할 형태를 고정하는 tiny Gemma 3 fixture 기반 scheduler 테스트 두 개, 그리고 받아들인 차이를 기록하는 문서 단락을 추가한다.

## 1. 문제 정의

### 1.1 배경

classic 서빙은 chat 프롬프트의 prefill을 history 경계에서 나누고 그 시점의 시퀀스 상태를 저장한다(#1143). 같은 history로 렌더링되어 시작하는 다음 chat 턴은 그 snapshot을 adopt하고 나머지를 prefill한다. prefill plan(`src/lib/mlxcel-core/src/prefill_plan.rs`)은 보장을 정확히 적어 둔다. 같은 KV 상태에서 같은 piece를 forward하는 두 실행은 비트 단위로 같으므로, hit는 adopt한 prefix가 cold plan의 분할 지점에서 끝날 때만 cold 실행을 그대로 재현한다(`PrefillPlan::reproduces`). `docs/CONTINUOUS_BATCHING.md`는 이미 연쇄된 multi-turn hit가 보통 이 조건의 plan 쪽을 만족하지 못하며, 그때 생기는 bf16 logit의 1~3 ulp 차이가 near-tie에서 greedy 출력을 바꾼다고 기록했다.

### 1.2 기존 문제점

- **설명되지 않은 2턴 발산.** #3922 / PR #3923 검증 중(Mellum, 3턴 chat, 첫 턴 2,354 토큰, `max_tokens` 48) cache를 켠 classic 서버와 `--no-cache-prompt` classic 서버가 2턴 여섯 번째 reasoning 토큰 근처부터 갈라졌다. MTP burst 서버는 모든 턴에서 cache를 켠 classic 서버와 같았으므로 이 현상은 #3923 이전부터 있었고, #3923 리포트의 향후 개선 항목에 올라 있었다.
- **비교 자체가 보장 대상이 아니었다.** plan 보장은 cache를 켠 서버에서 cache hit와 cold 요청을 비교하는 경우를 다룬다. 이슈는 prompt cache가 없는 서버와 비교했고, 그 서버는 history 경계 분할을 아예 계획하지 않는다.
- **분할을 볼 방법이 없었다.** 요청마다 어떤 범위를 forward했는지 로그가 없어서 debugger 없이 두 실행을 piece 단위로 비교할 수 없었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| restore가 상태를 잃거나 손상시켜 chat 2턴 이후 출력이 조용히 바뀜 | 높음 (잘못된 prefix 상태) | 측정한 경우에서 배제됨: 분할을 맞춘 대조군이 비트 단위로 같음 |
| 운영자가 cache 대 `--no-cache-prompt` 발산을 cache 버그로 오해 | 낮음 (지원 부담, 헛된 조사) | 문서 단락이 없으면 높음 |
| 새 debug 줄이 prefill 경로에 시간을 더함 | 낮음 | 낮음 (prefill piece당 이벤트 하나, 기본 로그 레벨에서는 걸러짐) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

새 입력 표면은 없다. debug 줄은 시퀀스 id와 정수 범위만 남기며 프롬프트 텍스트나 토큰은 남기지 않는다.

### 2.2 성능 관점

decode 루프와 prefill 연산은 바뀌지 않았다. 추가된 `tracing::debug!`는 토큰마다가 아니라 prefill piece마다 한 번 실행되고, 필드는 정수와 plan 조회 두 개(`adopted()`, 작은 분할 집합의 `contains`인 `ends_at_boundary()`)다. 연산 경로가 바뀌지 않았으므로 벤치마크는 실행하지 않았다.

원인을 확정한 측정, GB10, `Mellum2.1-12B-A2.5B-Thinking-MTP` bf16, `MLXCEL_SDPA_DETERMINISTIC=1`, temperature 0, completion 64 토큰, assistant history를 고정한 2,720 / 2,785 / 2,829 토큰의 3턴 chat, 분할은 새 `prefill piece` 줄에서 읽음:

| 2턴 비교 | 분할 | 결과 |
|---|---|---|
| cold, cache 켬, 기본 chunk (기준) | `prefill[0..2048)+prefill[2048..2782)+prefill[2782..2785)` | 기준 |
| 연쇄 hit, 기본 chunk | `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`, donor는 `[0..2048)+[2048..2717)`을 씀 | completion 토큰 11에서 갈라짐: 연쇄는 ` would` (-0.75)가 ` listed` (-0.875)보다 위, cold는 ` listed` (-0.625)가 ` would` (-0.875)보다 위 |
| 자기 경계(2,782)를 adopt한 반복 실행 | `adopted[0..2782)+prefill[2782..2785)` | 토큰과 top-2 logprob 동일, 64/64 |
| 두 서버 모두 `--prefill-chunk-size 2717`, 연쇄 hit 대 cold | hit `adopted[0..2717)+prefill[2717..2782)+prefill[2782..2785)`, cold `prefill[0..2717)+prefill[2717..2782)+prefill[2782..2785)` | 토큰과 top-2 logprob 동일, 64/64 |
| `--no-cache-prompt` 두 번 실행 (null arm) | 1턴 `prefill[0..2048)+prefill[2048..2720)` | 동일, 64/64 |

이 크기에서 bf16 logit 간격은 0.125이므로 토큰 11의 뒤집힘은 1 unit 차이의 near-tie다. 이 실행들 중 decode로 쓴 snapshot을 adopt한 경우는 없었고, adopt한 엔트리는 모두 prefill로 쓴 경계 snapshot이었다. 이 프롬프트에서는 `--no-cache-prompt` 서버가 1턴에서 이미 cache 서버와 달랐다(이슈에서는 1턴이 같았는데, cache를 끈 실행의 분할이 다르고 그 턴에 near-tie가 없었을 뿐이라는 설명과 맞는다).

### 2.3 호환성 및 의존성

- **Breaking Changes**: 없음. API, 플래그, 기본값 모두 그대로다.
- **새 의존성**: 없음.
- **호환성**: 실제 checkpoint 증거는 GB10의 CUDA뿐이다. Metal은 실행하지 않았다. 테스트는 tiny Gemma 3 fixture를 쓰며 검증 대상(plan 형태와 토큰 비교)은 backend와 무관하다.

### 2.4 코드 품질

- **테스트**: `src/server/batch/scheduler_chained_turn_partition_tests.rs`에 새 테스트 두 개. 구현자: `scheduler_prompt_cache_plan_tests`, `scheduler_chained_turn_partition_tests`, `planned_prefill` 필터를 gpu-lock과 `--test-threads=1`로 실행해 18 통과, clippy `-D warnings`(lib과 tests, cuda), `cargo fmt --check`, `scripts/ci` 검사 세 개.
- **오케스트레이터 gate**: 4add44c9f에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 무시), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 통과, 0 실패, contract 검사와 `cargo fmt --check` 통과
- **구조**: 새 테스트 모듈은 scheduler harness를 복사하지 않고 `scheduler_prompt_cache_plan_tests`의 `plan_scheduler`, `run_turn`(`pub(super)`로 변경)과 `scheduler_model_owned_cache_tests`의 `prompt`, `test_store`를 재사용한다.
- **기술 부채**: 변화 없음. 받아들인 차이는 없애지 않고 문서로 남겼다(3.1절).

---

## 3. 기술적 선택과 그 이유

### 3.1 분할을 바꾸지 않고 차이를 문서화

**상황:** 연쇄 hit는 1턴의 경계부터 forward하고, 2턴의 cold 실행은 chunk 경계와 2턴 자신의 경계에서만 나눈다. 1턴의 경계가 그 cold 격자 위에 있는 것은 우연일 때뿐이다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 고정 격자(작은 간격의 주기적 checkpoint)에서만 adopt하고 나누며 history 경계 snapshot은 adopt하지 않음 | 연쇄 hit가 cold 실행을 정확히 재현 | 턴마다 최대 한 간격만큼 다시 prefill, #1143의 재사용 이점을 잃음 |
| cold plan도 이전 모든 턴의 경계에서 나눔 | cold와 연쇄의 격자가 일치 | cold 요청은 이전 턴의 경계를 모름, 서버가 받지 않은 대화 이력에 분할이 좌우됨 |
| 경계 adopt 비활성화 (`MLXCEL_DISABLE_BOUNDARY_SNAPSHOT=1`가 이미 있음) | 분할 차이 제거 | 2턴 이후 history 전체를 다시 prefill |
| **선택: 코드 변경 없이 측정과 이유를 `docs/CONTINUOUS_BATCHING.md`에 기록** | 재사용을 그대로 유지, `prefill_plan.rs`의 보장이 이미 동일성 조건을 명시 | 연쇄된 chat 턴은 분할이 우연히 일치할 때만 cold 실행과 같음 |

**선택 이유:** 분할을 맞춘 대조군(두 서버 모두 chunk 2717)이 64 토큰에서 비트 단위로 같고 자기 경계를 adopt한 hit도 같으므로 restore는 상태를 잃지 않는다. 남는 차이는 다른 분할에서 오는 반올림뿐이고, 문서는 연쇄 hit에 대해 이를 이미 받아들였다. 수정하려면 확실하고 큰 TTFT 비용을 치르고, greedy decoding이 near-tie에서만 필요로 하는 정확성을 얻게 된다.

**트레이드오프:** cache를 쓴 chat 턴과 cold 턴은 여전히 다른 greedy 텍스트를 낼 수 있다. 이제 문서가 구체적 측정과 함께 이를 명시하므로, 같은 유형의 다음 보고는 `prefill piece` 줄을 비교해 정리할 수 있다.

### 3.2 `--no-cache-prompt`가 아니라 cache를 켠 cold 실행과 비교

**상황:** 이슈의 기준선은 `--no-cache-prompt` 서버였다.

**선택 이유:** prompt cache가 없으면 scheduler는 history 경계 분할을 계획하지 않는다. 그래서 cache를 켠 서버가 1턴을 `prefill[0..2048)+prefill[2048..2717)+prefill[2717..2720)`으로 실행할 때 그 서버는 `prefill[0..2048)+prefill[2048..2720)`으로 실행한다. 그 서버는 모든 턴에서 세 번째 분할이므로 일치해도 우연이고 restore를 검증할 수 없다. 보장은 같은(cache를 켠) 구성에서 hit와 cold 요청을 비교하는 경우로 정의되므로 PR은 그 비교를 측정하고 테스트로 고정한다. 첫 테스트는 cache를 끈 plan도 명시적으로 고정해(`off_first.boundary() == None`) 이 구분을 코드에 남긴다.

### 3.3 prefill piece마다 debug 로그 한 줄

**상황:** 이슈를 진단하려면 요청마다 forward한 범위를 정확히 알아야 했다.

**선택 이유:** 이 줄은 계획된 모든 piece가 거치는 유일한 지점인 `run_prefill_piece`에 있고 `start`, `end`, `padded_len`, `prompt_len`, `adopted`, `boundary_split`을 남긴다. `debug` 레벨이라 평소에는 비용이 없고, 운영자가 실제 서버에서 `reproduces`를 눈으로 확인할 직접적인 수단이 된다. 질문이 집계가 아니라 요청 단위이므로 metrics counter는 필요 없었다.

### 3.4 Mellum 형태를 축소해 tiny fixture에서 plan 형태를 고정

**상황:** tiny Gemma 3 fixture가 특정 near-tie 뒤집힘을 만들어 낸다고 기대할 수 없다.

**선택 이유:** 테스트는 Mellum 형태를 축소한다(H1 = 20, H2 = 30, chunk 8, generation prompt 3 토큰). 2,717이 2,048에 대해 그렇듯 adopt한 prefix가 첫 chunk 경계를 넘고 chunk의 배수가 아니다. 음성 테스트는 plan 사실만 검증한다(`!miss_plan.split_points().contains(&H1)`, `!hit_plan.reproduces(&miss_plan)`, cache를 끈 plan이 다름). 토큰 차이는 검증하지 않는다. 양성 테스트는 두 scheduler 모두 chunk를 H1에 고정하고 `reproduces`와 생성 토큰 일치(4 토큰)를 검증한다. 따라서 실제 Mellum 뒤집힘의 원인이 분할뿐이라는 주장은 tiny 테스트가 아니라 GB10 대조군에 근거한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

없음. scheduler가 계획하는 분할은 그대로다:

```
cold 2턴 (기본 chunk 2048):  [0..2048) [2048..2782) [2782..2785)
연쇄 2턴:                    adopted[0..2717) [2717..2782) [2782..2785)
2717부터의 cold tail:        [2782..2785)뿐, [2048..2782)는 2717보다 앞에서 시작
=> tail은 piece 1개, hit는 piece 2개 => reproduces == false
```

### 4.2 주요 코드 변경

**파일: `src/server/batch/scheduler/planned_prefill.rs`**
```rust
tracing::debug!(
    seq_id = %seq.seq_id,
    start = piece.range.start,
    end = piece.range.end,
    padded_len = piece.padded_len,
    prompt_len = seq.prompt_tokens.len(),
    adopted = plan.adopted(),
    boundary_split = plan.ends_at_boundary(piece),
    "prefill piece"
);
```

모듈 문서는 #3930 사례를 재현하지 못하는 hit의 문서화된 예로 가리킨다.

**파일: `src/server/batch/scheduler_chained_turn_partition_tests.rs`** (신규, `scheduler/mod.rs`에 등록)

- `a_chained_turn_is_a_different_partition_from_its_cold_run`: chunk 8. 1턴 plan은 `[0,8) [8,16) [16,20) [20,23)`, 연쇄 2턴은 20을 cache하고 `[20,28) [28,30) [30,33)`, cold 2턴은 `[0,8) [8,16) [16,24) [24,30) [30,33)`로 20에서 나누지 않으므로 `reproduces`가 false. cache를 끈 scheduler(`with_prompt_cache(None)`)는 경계를 계획하지 않아 1턴 `[0,8) [8,16) [16,23)`, 2턴 `[0,8) [8,16) [16,24) [24,32) [32,33)`으로 둘 다와 다르다.
- `a_chained_turn_reproduces_a_cold_run_when_the_chunk_lands_on_its_boundary`: chunk 20. donor는 `[0,20)`을 한 piece로 쓰고, 연쇄 턴은 `[20,30) [30,33)`, cold 턴은 `[0,20) [20,30) [30,33)`을 계획한다. `reproduces`가 true이고 생성 토큰 4개가 같다.

**파일: `src/server/batch/scheduler_prompt_cache_plan_tests.rs`**: `plan_scheduler`와 `run_turn`을 `pub(super)`로 변경.

**파일: `docs/CONTINUOUS_BATCHING.md`**: 연쇄 hit 단락 뒤에 Mellum 측정, cache를 끈 경우와의 구분, 그리고 이것이 restore 결함이 아니라 받아들인 분할 차이라는 결론을 담은 단락과 표.

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 기준선이 보장 대상 구성인지 먼저 확인

이슈는 cache 서버를 prompt cache가 없는 서버와 비교했다. cache를 끄면 history 경계 분할도 사라지므로 기준선이 두 가지를 동시에 바꾼 셈이다. 발산을 restore 탓으로 돌리기 전에 같은 구성의 cold 요청과 비교하고 두 분할을 모두 읽어야 한다.

### 5.2 chunk 격자는 adopt한 prefix에서 다시 시작

tiny 테스트에서 연쇄 턴의 chunk piece는 재개한 지점부터 이어지고(`[20,28)`), cold 실행의 chunk 경계는 16과 24에 그대로 있다. 따라서 cold 격자 밖에서 재개한 hit는 첫 piece만 다른 것이 아니라 다음 공통 분할 지점까지의 모든 chunk 경계가 함께 움직인다. `reproduces`는 첫 piece만이 아니라 adopt한 prefix 이후 tail 전체를 비교하므로 이것도 잡아낸다.

### 5.3 분할을 맞춘 대조군이 반올림과 상태 손실을 구분

두 서버 모두 `--prefill-chunk-size`를 adopt한 경계에 고정하면 경계가 cold 격자 위에 놓인다. 그때 출력이 비트 단위로 같으면 restore는 아무것도 잃지 않았고 원래 차이는 분할 반올림이다. 설정이 결정적임을 보이려면 null arm(`--no-cache-prompt` 두 번 실행)을 함께 둔다.

---

## 6. 추가 학습 자료

### 핵심 키워드
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `PrefillPlan::reproduces` | adopt한 prefix 이후 hit의 piece가 cold plan의 piece와 같으면 true | 비트 동일성의 정확한 조건 |
| `PrefillPlan::split_points` | plan의 분할 위치 | cold 2턴 plan에 2,717이 없음 |
| history 경계 snapshot | 렌더링된 chat history 끝에서 저장한 상태 | 2턴이 adopt하는 대상 |
| `--prefill-chunk-size` | prefill chunk 길이 (기본 2048) | 경계를 cold 격자 위에 놓는 데 사용 |
| `MLXCEL_SDPA_DETERMINISTIC` | 결정적 CUDA SDPA 경로 선택 | GB10에서 실행 간 동일성에 필요 |
| `prefill piece` | `run_prefill_piece`의 새 debug 이벤트 | 요청별 분할을 읽음 |

### 관련 PR/이슈
- Issue #3930: 이 작업. #3922 / PR #3923 검증 중 발견.
- #1143: classic history 경계 snapshot. #3040: 경계가 있는 chat 턴은 completion snapshot을 저장하지 않음.
- #3898: `docs/llama-server-compat.md`("Reproducible greedy output")의 이전 분할 설명.
- #3906 / PR #3910: 다른 bf16 뒤집힘(다른 행 옆에서 캡처한 snapshot), 이번 원인과 무관.
- #3934: decode로 쓴 burst snapshot과 #1144 warm-up, 별개의 분할 문제.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 5 (이 리포트 제외) |
| 추가 줄 | +171 |
| 삭제 줄 | -3 |
| 추가 테스트 | 2 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 관측성 | 1 | forward한 piece마다 `prefill piece` debug 줄 |
| 테스트 | 파일 1개 (테스트 2개) | tiny Gemma 3에서 연쇄, cold, cache 끔 분할 비교 |
| 테스트 지원 | 1 | `plan_scheduler`, `run_turn`에 `pub(super)` |
| 문서 | 2 | `docs/CONTINUOUS_BATCHING.md` 단락과 표, `planned_prefill.rs` 모듈 문서 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `63ba05799` | test | pin the chained chat turn partition against its cold run (WIP) |
| `4add44c9f` | docs | explain the cached versus cold chat turn 2 difference |

첫 커밋 제목에는 아직 "(WIP)"가 남아 있고 본문은 컴파일 전이라고 적혀 있다. 테스트는 그 뒤에 실행했으며(2.4절), squash merge는 PR 제목을 쓴다.

---

## 8. 후속 조치

### 필수
- [ ] 4add44c9f에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 무시), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 통과, 0 실패, contract 검사와 `cargo fmt --check` 통과

### 모니터링 필요
- cache 대 cold chat 발산이 다시 보고되면 restore를 조사하기 전에 두 실행의 `prefill piece` 줄을 비교한다.

### 향후 개선
- 이슈의 원래 프롬프트 재현(첫 턴 2,354 토큰, 2턴에서 2,351 adopt, `max_tokens` 48, 여섯 번째 토큰 근처 발산). 이 PR은 다른 3턴 프롬프트로 측정했다.
- 이슈가 요청한 3턴의 piece와 top-2 차이 기록. PR의 증거는 2턴만 다룬다.
- 연쇄 대 cold의 정확한 동일성이 꼭 필요해지면 3.1절의 고정 격자 방식이 알려진 경로이며, 턴마다 최대 한 간격을 다시 prefill하는 비용이 든다.
- #3934가 decode로 쓴 burst snapshot 분할을 다루며, 이 PR은 다루지 않는다.

---

## 부록

### A. 테스트 결과
- 구현자: `scheduler_prompt_cache_plan_tests`, `scheduler_chained_turn_partition_tests`, `planned_prefill` 필터, gpu-lock, `--test-threads=1`: 18 통과. clippy `-D warnings`(lib과 tests, cuda), `cargo fmt --check`, `scripts/ci` 검사 세 개.
- 오케스트레이터 gate: 4add44c9f에서 통과 (GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 scheduler_chained_turn_partition_tests 2, scheduler_prompt_cache_plan_tests 15, planned_prefill 1, prompt_cache 433 (17 무시), scheduler_whole_prompt_hit_tests 5, scheduler_completion_snapshot_tests 9 통과, 0 실패, contract 검사와 `cargo fmt --check` 통과

### B. 성능 벤치마크
- 실행하지 않음. 연산 경로 변경 없음. 출력 비교는 2.2절 참고.

### C. 참고 자료
- Issue #3930, PR #3935.
- `docs/CONTINUOUS_BATCHING.md` (연쇄 hit 단락).
- `src/lib/mlxcel-core/src/prefill_plan.rs` (`PrefillPlan::reproduces`).
- `TECHNICAL_REPORTS/0.10/3923-mtp-burst-boundary-snapshot-capture-20261213.ko.md` (발산을 처음 기록한 2.2절).
