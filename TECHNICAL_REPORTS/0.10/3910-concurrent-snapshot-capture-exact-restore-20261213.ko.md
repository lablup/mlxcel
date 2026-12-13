# PR #3910: 다른 decode row 옆에서 capture한 prompt-cache snapshot의 정확한 복원을 테스트로 고정

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3907 종료 예정)
**언어**: Rust, Markdown
**위험도**: 낮음 (테스트 두 개와 문서 문단만 추가, 런타임 변경 없음)

## 요약

이슈 #3907은 다른 요청이 decode 중일 때 capture한 35 토큰 prefix snapshot을 복원한 뒤 순차 요청의 토큰 하나가 바뀌었다고 보고하며 capture나 restore를 의심했다. 둘 다 원인이 아니다. `0c8e94979`에서 `SenseNova-Loop-9B` bf16으로 측정하면, 동시 실행 중 capture된 snapshot을 복원한 순차 재실행은 96개 위치 전체에서 solo cold 실행과 비트 단위로 같고, 저장된 snapshot의 tensor 126개도 solo capture와 해시가 같다. 달라지는 것은 동시 요청 자신의 B=2 decode이며, 원 보고는 이것을 기준으로 삼았다. 이 PR은 restore 계약을 고정하는 scheduler 테스트 두 개(main에서 통과하도록 설계)를 추가하고, `docs/CONTINUOUS_BATCHING.md`에 batch shape를 별도의 near-tie 원인으로 문서화한다. 런타임 코드는 바꾸지 않았다.

---

## 1. 문제 정의

### 1.1 배경

`SenseNova-Loop-9B` bf16(model-owned sequence state를 쓰는 Qwen 3.5 hybrid)으로 #3899(PR #3906)를 검증하던 중, 프롬프트 20 토큰과 42 토큰 요청(출력 96 토큰, temperature 0, thinking off, prompt cache on)을 동시에 보낸 뒤 순차로 다시 보냈다. 순차 42 토큰 요청은 동시 실행 중 capture된 35 토큰 snapshot을 복원했고, 상위 두 후보 차이가 0.125 nats인 위치에서 토큰 하나가 바뀌었다. 이슈의 대조군은 다음과 같다. 42 토큰 요청을 단독으로 두 번(cold, 자신의 snapshot에서 복원) 실행하면 동일하고, `--no-prompt-cache`에서는 동시와 순차 출력이 동일했다. 그래서 이슈는 padding된 batched prefill이나 다중 row 레이아웃에서 읽은 state를 후보로 들어 capture 또는 restore 결함으로 해석했다. 결함이면 main에서 실패하는 scheduler 테스트를, 아니면 solo capture와 state를 직접 비교해 허용 가능한 batch 수치 차이임을 보이고 문서화하라고 요구했다.

### 1.2 기존 문제점

- **잘못된 기준**: 토큰 변경은 복원된 순차 재실행을 동시 실행과 비교한 결과였다. 동시 실행은 B=2로 decode하며, solo와 달라지는 출력은 바로 이 decode다.
- **대조군이 변수를 분리하지 못함**: 이슈는 `--no-prompt-cache` 대조군이 동일했다고 했지만, 이번 검증에서는 prompt cache 없이도 동시와 순차가 logprob 위치 8부터 다르다. cache가 원인인 적은 없다.
- **다른 row 옆 capture를 다루는 테스트 없음**: 기존 scheduler snapshot 테스트에는 두 번째 row가 decode batch에 있는 동안 찍은 boundary snapshot 사례가 없었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 실제 snapshot 결함을 batch 수치 차이로 오인해 넘김 | 높음 (cache에서 틀린 토큰 제공) | 낮음 (state 해시와 비트 단위 복원 일치로 boundary snapshot에는 결함 없음) |
| 이후 변경으로 capture가 인접 row에 의존하게 되어도 실패하는 테스트가 없음 | 중간 | 중간 (이 PR 이전에는 고정하는 테스트가 없었음) |
| B=2 차이를 cache 버그로 다시 오인 | 낮음 (triage 낭비) | 중간 (문서 문단 이전) |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

보안과 관련된 변경 없음.

### 2.2 성능 관점

런타임 변경이 없고 성능 측정도 하지 않았다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음.
- **새 의존성**: 없음.
- **호환성**: 새 테스트는 dense decode 저장소와 `crate::models::qwen3_5_tests::two_layer_model()`을 쓴다. 서버의 paged decode 저장소는 실제 checkpoint 실행으로만 검증했다.

### 2.4 코드 품질 관점

- **테스트 커버리지**: 새 모듈 `scheduler_concurrent_capture_tests`에 scheduler 테스트 2개를 추가하고 `src/server/batch/scheduler/mod.rs`에 등록했다.
- **기술 부채**: 변화 없음. 미해결 항목은 8절에 정리했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 capture나 restore를 바꾸지 않고 결함 아님으로 종료하고 테스트를 추가

**컨텍스트:** 이슈의 완료 조건은 결함을 드러내는 실패 테스트, 또는 solo capture와 state를 직접 비교해 보인 허용 가능한 batch 수치 차이의 문서화 중 하나다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| capture 시점이나 shape를 바꿈 | 의심 원인 제거 | 고칠 결함이 없고, state가 이미 solo와 같은 경로를 바꾸게 됨 |
| 문서만 작성, 테스트 없음 | diff 최소 | capture가 인접 row를 읽는 회귀를 막지 못함 |
| **선택: main에서 통과하는 테스트와 문서** | tensor 단위와 토큰, logprob 단위로 계약을 고정하고 측정을 기록 | main에서 실패할 수 없으므로 미래 회귀만 막음 |

**선택 이유:** 저장된 snapshot이 solo capture와 tensor 단위로 같으므로 restore는 토큰 차이의 원인이 될 수 없다. 테스트는 이 사실을 회귀 방지 장치로 바꾼다.

**트레이드오프:** main에서 통과하는 테스트는 원래 관찰에 대한 증거가 되지 못한다. 그 증거는 아래의 실제 checkpoint 실행에서 나온다.

### 3.2 원인을 batch shape로만 서술하고 kernel은 지목하지 않음

**컨텍스트:** B=2 decode는 logprob 위치 8부터 solo와 다르고 재실행에서도 재현되므로 노이즈가 아니다.

**선택 이유:** PR은 측정한 것만 주장한다. 차이는 decode batch 폭을 따라가고, prompt cache 유무와 무관하게 나타나며, kernel 수준 원인은 규명하지 않았다. batched decode를 B=1과 비트 단위로 맞추려면 batch-invariant kernel이 필요하며 이 PR은 시도하지 않는다.

**트레이드오프:** 현상은 명명했지만 해법과 kernel은 없어서, attention, GEMM tiling, reduction 순서 중 무엇인지는 아직 알 수 없다.

### 3.3 "영향 없음" 주장을 boundary snapshot으로 한정

**컨텍스트:** `supports_padded_prefill()`이 false인 Qwen 3.5 등 계열은 길이가 다른 프롬프트를 다른 row의 prefill에 padding해 넣지 않으며, history-boundary snapshot은 단일 row prefill 조각 뒤, 첫 공유 decode step 전에 찍힌다.

**선택 이유:** 두 번째 커밋(`2fedbc725`)에서 좁힌 문서 문단은 decode step이 쓴 row를 담는 snapshot(speculative burst의 생성 종료 snapshot, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`)에는 batch shape 차이가 실릴 수 있고 측정하지 않았다고 명시한다.

**트레이드오프:** "snapshot은 batch에 불변"이라는 일반 주장이 아니라 증거가 뒷받침하는 범위만 주장한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

없음. capture는 여전히 `insert_model_state_snapshot`에서 `snapshot_sequence_state`로, restore는 `try_adopt_cached_prefix`로 간다.

### 4.2 주요 코드 변경

**파일: `src/server/batch/scheduler_concurrent_capture_tests.rs` (신규, +339)**

helper가 prompt-cache store를 가진 2-layer Qwen 3.5 scheduler를 만들고, 요청을 제출하고, tick을 돌리며, 토큰과 logprob trace를 수집한다. 두 번째 커밋은 trace가 비었거나 잘못된 폭으로 decode된 경우 조용히 통과하지 못하도록 guard를 추가했다. 테스트는 두 개다.

- `a_boundary_snapshot_captured_beside_a_decoding_row_equals_the_solo_capture`: 더 짧은 row가 decode 중(decode 폭 2를 assert)일 때 긴 row의 boundary snapshot을 capture하고, 저장된 엔트리를 solo 요청이 capture한 snapshot과 tensor 단위로 비교한다.
- `a_snapshot_captured_beside_a_decoding_row_restores_like_a_cold_solo_run`: 순차 재실행이 그 snapshot을 복원하고(adopt된 prefix 길이 확인), cold solo 실행과 토큰, logprob이 비트 단위로 같다.

**파일: `src/server/batch/scheduler/mod.rs` (+4)** 테스트 모듈 등록.

**파일: `docs/CONTINUOUS_BATCHING.md` (+12)** 문단과 아래 측정표 추가.

**변경 이유:** 관찰된 토큰 변경이 restore 결함이 아닌 이유를, 유지보수자가 다시 확인할 수 있는 증거와 함께 기록한다.

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 기준이 어떤 실행인지 확인한다

원 보고는 복원된 재실행을 동시 실행과 비교했다. 둘 다 solo cold 실행과는 batch shape만 다르므로 유효한 대조군은 solo 기준뿐이다. restore는 solo와 정확히 일치했고 동시 실행은 일치하지 않았다.

### 5.2 null arm이 drift와 신호를 가른다

solo cold 실행 세 프로세스가 서로 비트 단위로 같았으므로, 이 설정(`MLXCEL_SDPA_DETERMINISTIC=1`, `MLX_ENABLE_TF32=0`)에서는 측정 방법의 noise floor가 없다. 그래야 위치 8의 차이를 batch shape 탓으로 돌릴 수 있다. 동시 실행 출력은 서버 프로세스 두 개에서 재현되었다.

### 5.3 main에서 통과하는 테스트도 명시하면 쓸모가 있다

결함이 아니면 실패하는 테스트는 없다. PR 본문과 이 문서에 그렇게 적어 두어, 읽는 사람이 실패 사례를 찾지 않게 한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| boundary snapshot | 단일 row prefill 조각 뒤 history boundary에서 저장한 모델 state | 의심받던 대상 |
| B=2 decode | 두 row에 대한 decode step 한 번 | logit 차이의 원천 |
| `supports_padded_prefill()` | 길이가 다른 프롬프트를 하나의 batched prefill에 padding하는지 여부 | Qwen 3.5는 false이므로 snapshot이 padding을 보지 않음 |
| `MLXCEL_SDPA_DETERMINISTIC=1` | CUDA 기본 cuDNN decode attention을 끔 | 별개의 실행 간 차이 원인 제거 (#3908 참조) |

### 관련 PR/이슈

- 이슈 #3907: 이 PR이 닫는 보고.
- 이슈 #3899, PR #3906: 발견된 SenseNova-Loop 검증.
- 이슈 #3898, PR #3908: temperature 0 cuDNN decode 차이를 포함한 prompt-cache 이상.
- 이슈 #3862: Gemma 4 warm vs cold, partition 문제로 정리됨.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|----|
| 변경 파일 | 3 |
| 추가 줄 | +355 |
| 삭제 줄 | -0 |
| 추가 테스트 | 2 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| 보안 | 0 | 없음 |
| 성능 | 0 | 없음 |
| 코드 품질 | 1 | decode 중인 row 옆 capture에 대한 scheduler 테스트 2개 |
| 문서 | 1 | near-tie 원인으로서의 batch shape와 측정표 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `72d8934c9` | test | pin exact restore of a snapshot captured beside another row |
| `2fedbc725` | test | guard concurrent-capture traces and narrow the docs claim |

---

## 8. 후속 조치

### 완료 필요

- [x] 최종 브랜치에서 오케스트레이터 scheduler 테스트 재실행: `scheduler_concurrent_capture` 2개, `scheduler_model_owned_cache_tests` 10개 통과.

### 모니터링 필요

- 런타임 관련 없음. 테스트는 lib 스위트에서 실행된다.

### 향후 개선 사항

- B=2 차이를 kernel(attention, GEMM tiling, reduction 순서)에 귀속시키기. 하지 않음.
- decode가 쓴 snapshot(speculative burst, `MLXCEL_PROMPT_CACHE_DECODED_TAIL=1`) 검토. 검토하지 않음.
- 문서에는 history boundary가 있는 chat turn은 snapshot을 저장하지 않는다고 되어 있는데 실행 중 저장된 139 토큰 생성 후 snapshot의 원인 규명. 원인 미상.
- 긴 row의 batched prefill을 공유하는 row를 둔 테스트는 Qwen 3.5가 padding하지 않으므로 길이가 다른 경우 불가능하다. 길이가 같은 cohort는 boundary snapshot을 찍지 않는다.
- paged decode 저장소 경로를 단위 테스트로 검증. 현재는 실제 실행으로만 검증된다.

---

## 부록

### A. 테스트 결과

- `cargo test --profile test-fast --features cuda -p mlxcel --lib scheduler_concurrent_capture -- --test-threads=1`: 2개 통과, 3회 반복 (구현자).
- clippy `-D warnings` 통과 (구현자).
- 오케스트레이터 gate: `scheduler_concurrent_capture` 2개 통과. 최종 브랜치에서 오케스트레이터 재실행: `scheduler_concurrent_capture` 2개, `scheduler_model_owned_cache_tests` 10개 통과; contract 검사와 `cargo fmt --check` 통과.

### B. 실제 checkpoint 측정

GB10, `SenseNova-Loop-9B` bf16, `MLXCEL_SDPA_DETERMINISTIC=1`, `MLX_ENABLE_TF32=0`, temperature 0, thinking off, #3906의 20 토큰과 42 토큰 프롬프트, 각 96 토큰, `0c8e94979` 기준. 42 토큰 요청의 logprob을 96개 위치에서 비트 단위로 비교했다.

| 비교 | 첫 logprob 차이 | 첫 토큰 차이 |
|---|---|---|
| 프로세스 세 개의 solo cold (null arm) | 없음 | 없음 |
| solo cold vs 자신의 35 토큰 snapshot 복원 | 없음 | 없음 |
| solo cold vs 동시 실행 중 capture된 snapshot을 복원한 순차 재실행 | 없음 | 없음 |
| solo cold vs 동시 실행 (B=2 decode) | 위치 8 | 위치 31 (단독에서는 ` labor`와 ` expensive`가 -1.0으로 동률, B=2에서는 ` expensive` -0.875) |
| `--no-prompt-cache`, 동시 vs 순차 | 위치 8 | 없음 |

커밋하지 않은 임시 debug 빌드로 저장된 35 토큰 snapshot의 tensor 126개를 모두 해시했고, solo capture와 동시 capture가 동일했다. snapshot을 저장하지 않는 20 토큰 요청도 두 cache 설정 모두에서 동시와 순차가 위치 12부터 다르다.

### C. 참고 자료

- 이슈 #3907과 Resolution 절.
- `docs/CONTINUOUS_BATCHING.md`의 batch shape 문단.
