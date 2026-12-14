# PR #4035 - Nemotron-H B=1 MTP 기본값을 측정된 plan으로 한정

**작성일**: 2026-12-14
**리뷰어**: -
**상태**: 부분 완료 (작성 시점에 PR은 열려 있음. #3960 참조이며 이슈는 열린 상태 유지. 재측정과 255/256 위치 원인 분석은 미완료)
**언어**: Rust, Markdown
**위험도**: 낮음 (기본값을 좁히고 hint 필드를 추가함. 커널과 수치 변경 없음)

## 요약

PR #3936은 CUDA의 Nemotron-H에서 서버 B=1 MTP burst를 기본으로 켰다. 이 PR은 그 기본값을 측정된 유일한 verify plan인 `BATCHED`로 좁히고, 저장된 adaptive `enable`이 이 plan에 의존하게 만들어 `MLXCEL_GEMV_ROWS=0`이나 `MLXCEL_MTP_VERIFY_BLOCK=0` 이후에도 살아남지 못하게 한다. #3960의 완료 조건 5개 중 3개를 끝냈다. Nano Omni 재측정과 255/256 위치 원인 분석은 현재 main에서 서버가 abort되어 burst를 측정할 수 없으므로 하지 못했다. 이슈는 열린 상태로 둔다.

---

## 1. 문제 정의

### 1.1 배경

#3936 기본값은 `NemotronHModel::mtp_verify_batches_weight_reads`를 기준으로 한다. 이 값은 GB10에서 `BATCHED` verify plan으로만 측정되었다. 이슈 #3960은 이 경로의 세 가지 문제를 적었다.

### 1.2 기존 문제점

- **측정보다 넓은 기본값**: `BlockVerifyPlan::batches_weight_reads()`는 `BATCHED`뿐 아니라 `ROW_ROUTER`와 `ROW_ROPE`에서도 true다. 두 단계는 projection과 LM head를 묶지만 측정된 적이 없다.
- **저장된 enable이 kill switch보다 오래 감**: `MtpPolicy::from_parts`가 저장된 hint에서 `Settled`를 복원한 뒤에야 scheduler가 `with_verify_batches_weight_reads`를 호출했다. hint에 plan이 없었으므로 `MLXCEL_GEMV_ROWS=0`에서도 저장된 v4 `enable`이 더 느린 per-row plan 위에서 burst를 계속 켜 두었다.
- **설명되지 않은 출력 차이**: `MLXCEL_SDPA_DETERMINISTIC=1` 없이 adaptive 프로파일링 창을 거친 서버는 Nemotron 코드 prompt의 255, 256번째 위치에서 classic과 다르다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| classic보다 느린 per-row plan에서 burst 유지 | 중간 (처리량 손실, 출력 오류 없음) | 낮음 (저장된 enable과 kill switch가 함께 필요) |
| `ROW_ROUTER`, `ROW_ROPE` 호스트가 측정되지 않은 기본값을 받음 | 중간 | 낮음 |

---

## 2. 기술적 검토 사항

### 2.1 정적 기본값의 범위

`BlockVerifyWidths::runs_measured_batched_plan(width)`는 `proven_plan(width) == Some(BlockVerifyPlan::BATCHED)`일 때만 true를 반환한다. `NemotronHModel::mtp_verify_batches_weight_reads`가 이를 사용하므로 `ROW_ROUTER`와 `ROW_ROPE`는 기본값에서 빠진다. `BlockVerifyPlan::batches_weight_reads()`는 테스트용으로 남기고 `cfg_attr(not(test), allow(dead_code))`를 붙였다.

### 2.2 Hint v5

`PolicyHint`에 `verify_batches_weight_reads`를 추가하고 `HINT_VERSION`을 4에서 5로 올렸다. 이 값은 `MtpPolicy::initialize`와 `from_parts`로 전달되고, 상태를 정하기 전에 저장된 hint를 이 값으로 거른다. 다른 값에서 확정된 hint는 info 로그와 함께 무시되고 해당 pairing은 다시 프로파일링한다. forced 정책(`force`가 설정된 경우)은 이 필터와 로그를 건너뛴다. v4 hint는 plan이 없으므로 한 번씩 무시된다.

`with_verify_batches_weight_reads` builder는 제거했다. 이 builder가 hint 복원 이후에 실행되어 저장된 enable이 kill switch보다 오래 가게 만든 순서였고, 제거로 그 순서가 다시 생기지 않게 했다.

### 2.3 switch 범위

`MLXCEL_ENABLE_MTP_B1=0`은 여전히 burst를 항상 끄는 유일한 switch다. 재프로파일링은 그 창 동안 burst를 실행하기 때문이다. `docs/environment-variables.md`와 `docs/mtp-policy-api.md`에 이를 적었다. `scheduler/config.rs`와 `scheduler/prefill.rs`는 attach 시점에 값을 `initialize`로 넘기고, `nemotron_h_mtp_probe.rs`와 `speculative_burst.rs`의 주석도 갱신했다.

### 2.4 호환성

공개 API 변경 없음. 업그레이드 후 기존 pairing마다 재프로파일링이 한 번 일어난다. 새 의존성 없음.

---

## 3. 기술적 선택과 그 이유

### 3.1 hint에 plan 기록

| 선택지 | 장점 | 단점 |
|--------|------|------|
| v4 유지, 복원 후 plan 재확인 | 형식 변경 없음 | 두 번째 reset 경로 필요, 순서 의존이 남음 |
| **선택: hint에 plan 기록, 복원 전에 필터** | 규칙이 하나이며 hint는 획득된 plan에서만 재사용됨 | v4 hint가 한 번씩 재프로파일링됨 |

**선택 이유:** 버그는 순서 문제였다. hint를 읽기 전에 값을 넘기면 순서 의존이 사라진다.

### 3.2 Nemotron-H 두 arm 모두 유지

**컨텍스트:** 이슈는 #3936 수치가 plain 텍스트 pack에서 나왔다고 가정했다. 실제로는 `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`에서 나왔고, 이 체크포인트는 `NemotronHNanoOmniVLM`으로 로드된다. 즉 wrapper arm이 측정된 쪽이고 plain `NemotronH` arm이 측정되지 않은 쪽이다. 이 호스트에는 MTP head가 있는 plain 체크포인트가 없다.

**결정:** 두 arm을 match에 모두 둔다. 측정이 실패하면 wrapper arm을 제거하라는 이슈의 규칙을 따르면 측정된 유일한 arm을 잃는다. 측정 자체는 막혀 있다(8절).

---

## 4. 구현 상세

### 4.1 흐름

```
[이전]
from_parts: hint 로드 -> Settled 복원 -> scheduler가 verify_batches_weight_reads 설정
proven plan이 weight read를 묶으면 기본 on (BATCHED, ROW_ROUTER, ROW_ROPE)

[이후]
scheduler가 verify_batches_weight_reads를 initialize/from_parts로 전달
from_parts: hint 로드 -> 기록된 값이 다르면 폐기 -> 복원 또는 프로파일링
proven plan == BATCHED일 때만 기본 on
```

### 4.2 파일

| 파일 | 변경 |
|------|------|
| `src/models/mtp_block_verify.rs` | `runs_measured_batched_plan`, doc 주석 |
| `src/models/nemotron_h_mtp_probe.rs` | 새 predicate 사용 |
| `src/server/batch/mtp_policy.rs` | hint v5, 필드, 복원 전 필터, builder 제거 |
| `src/server/batch/speculative_burst.rs` | 주석과 predicate 연결 |
| `src/server/batch/scheduler/config.rs`, `prefill.rs` | 값을 `initialize`로 전달 |
| `src/models/mtp_block_verify_tests.rs`, `src/server/batch/mtp_policy_tests.rs`, `src/server/batch/scheduler_burst_snapshot_tests.rs` | 테스트 |
| `docs/environment-variables.md`, `docs/mtp-policy-api.md` | switch 범위 |
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | 막힌 재측정 기록 |

---

## 5. 학습 포인트

### 5.1 저장된 판정에는 입력이 필요하다

캐시된 판정은 계산에 쓰인 입력 아래에서만 유효하다. 여기서는 정적 기본값의 입력(verify plan)이 키에서 빠져 있어 환경이 바뀌어도 판정이 무효화되지 않았다. 판정이 의존하는 입력을 모두 기록하고, 상태를 복원하기 전에 검사한다.

### 5.2 측정이 어느 arm을 덮었는지 확인한다

이슈의 전제가 거꾸로였다. 측정된 체크포인트는 plain arm이 아니라 wrapper arm으로 들어간다. 측정 체크포인트의 model-type 라우팅을 읽자 올바른 수정이 "wrapper arm 제거 검토"에서 "두 arm 유지, 공백 기록"으로 바뀌었다.

---

## 6. 추가 학습 리소스

### 관련 PR/이슈

- PR #3936 / 이슈 #3929: Nemotron-H B=1 MTP 기본값.
- 이슈 #3960: 이 작업. PR은 `Refs`를 쓰므로 이슈는 열린 상태다.
- #2128, #3898: 256 key 이후 cuDNN decode SDPA의 순서 의존성.
- #3650: burst abort의 첫 용의자. bisect하지 않음.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|----|
| 변경 파일 | 12 |
| 추가 라인 | +301 |
| 삭제 라인 | -63 |
| 추가 테스트 | 3 (`only_the_batched_plan_runs_the_measured_b1_default`, `enable_earned_with_batched_verify_is_not_reused_without_it`, `v4_hint_without_a_plan_is_ignored`) |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 버그 수정 | 2 | BATCHED 한정 기본값, plan 키가 있는 hint |
| 테스트 | 3 | 위 참조 |
| 문서 | 3 | 환경 변수, 정책 API, 벤치마크 기록 |

### 관련 커밋

| Hash | 유형 | 메시지 |
|------|------|--------|
| `a7518ebb2` | fix | scope the Nemotron-H B=1 MTP default to the measured plan |
| `e6c5706d5` | docs | describe the BATCHED-only Nemotron-H default in code comments |
| `a349b6943` | docs | record the #3960 default scope and the blocked Nemotron re-measurement |

---

## 8. 후속 조치

### 완료 필요

- [ ] **Nano Omni arm 재측정.** 미완료. `--ctx-size`와 자동 `--parallel`에서는 서버가 `kv_unified`를 켜고 `try_speculative_burst`가 조용히 반환하므로 burst가 실행되지 않는다. `--ctx-size` 없이는 burst가 한 번 실행된 뒤 다음 요청에서 `cudaGraphAddKernelNode ... invalid argument`로 abort된다(`MLX_USE_CUDA_GRAPHS=0`이면 `cudaLaunchKernelExC ... invalid argument`). forced와 adaptive 서버 모두에서 여러 환경 변수 조합으로 재현되며, `MLXCEL_GEMV_ROWS=0`은 시작 시 exactness probe에서 abort된다. 원인은 bisect하지 않았다. classic 서버는 영향 없다. abort 전에 기록한 null arm 수치(1라운드, code/prose): classic 13.57/13.53 tok/s, null 13.64/13.67 tok/s.
- [ ] **255/256 위치.** 원인 미확인이며 burst가 abort되는 동안 재현할 수 없다. 입증되지 않은 가능한 설명: 256 key를 넘으면 CUDA decode SDPA가 합산 순서가 달라지는 cuDNN 엔진을 쓰며(#2128, #3898), `MLXCEL_SDPA_DETERMINISTIC=1`에서 차이가 사라지는 점과 맞는다.
- [ ] **실제 서버에서 hint v5 재프로파일링 확인** (`MLXCEL_GEMV_ROWS=0`). 서버가 정착하기 전에 abort되어 하지 못했다. 로직은 단위 테스트가 덮는다.
- [ ] 측정되지 않은 arm을 측정할 MTP head 포함 plain `NemotronH` 체크포인트.

---

## 검증

GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`. 통과한 필터: mtp_policy 68, speculative_burst 76, mtp_block_verify 10, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 8, speculative_exactness 28. clippy `-D warnings` 통과. Metal, ROCm, sm_121 외 CUDA는 실행하지 않았다.

### Orchestrator gate

GB10 오케스트레이터 게이트 (75ce788d2, main 병합 후), `--test-threads=1`: CI 스크립트와 `cargo fmt --check` 통과, clippy 경고 없음. mtp_policy 68, speculative_burst 76, mtp_block_verify 10, nemotron_h 118, mellum 34, mtp_b1 4, scheduler_burst_snapshot_tests 8, speculative_exactness 28 통과. 실서버 Nemotron 재측정은 #4036으로 등록한 burst crash 때문에 여전히 막혀 있다.

---

## 부록

### C. 참고 자료

- `TECHNICAL_REPORTS/0.10/3936-nemotron-h-mtp-b1-default-20261213.en.md`, 1.3, 2.2, 2.4, 8절
- `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`
