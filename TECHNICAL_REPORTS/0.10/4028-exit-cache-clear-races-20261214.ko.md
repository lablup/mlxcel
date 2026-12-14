# PR #4028 - CUDA와 ROCm에 남은 종료 시점 캐시 정리 경합 해소

**작성일**: 2026-12-14
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 PR은 열려 있음; #3962를 닫음; ROCm 변경은 빌드와 검증을 하지 않음)
**언어**: Rust, C++ (CUDA와 ROCm 할당자 오버레이), Markdown
**위험도**: 낮음 (Rust 변경은 테스트 전용; 할당자 종료 경로 변경은 atomic 플래그와 시간 제한 락으로 보호)

## 요약

PR #3955는 `CudaAllocator::clear_cache`에 게이트를 추가해 프로세스 종료와 겹친 캐시 정리가 CUDA 테스트 실행을 abort시키지 않게 했고, 후속 과제 네 가지를 남겼다. 이 PR은 네 가지를 모두 처리한다. 라우트 테스트용 `ModelProvider`는 drop 시 worker-exit 감시 스레드를 최대 5초 기다린다. CUDA 종료 핸들러는 게이트를 5초 `try_lock_for`로 잡으므로, 런타임에 걸린 clear가 종료를 멈추게 할 수 없다. 감시 스레드가 그 밖에 접근하는 호출을 주석으로 정리했다. `RocmAllocator::clear_cache`에도 같은 게이트를 넣었다. ROCm 할당자 변경은 ROCm 호스트가 없어 빌드하거나 실행하지 않았다.

---

## 1. 문제 정의

### 1.1 배경

`src/server/model_provider.rs`의 `observe_worker_exit`는 worker 스레드를 join한 뒤 `mlxcel_core::memory::clear_cache()`를 호출하는 감시 스레드를 만든다. PR #3955는 `atexit` 핸들러가 게이트를 닫고, 게이트가 닫히면 `clear_cache`가 바로 반환하게 해서 CUDA에서 이 호출을 종료에 대해 안전하게 만들었다.

### 1.2 기존 문제점

- **라우트 테스트의 감시 스레드 누수**: `ModelProvider::drop`은 종료 신호만 보낸다. `recording_for_route_tests_inner`, `closed_worker_for_route_tests`, `scripted_streaming_for_route_tests_inner`가 만든 provider는 감시 스레드를 종료 시점까지 남겼다. 기록된 abort는 `--lib prompt_cache` 실행 중 `server::reasoning_echo::tests::route::prompt_cache_off_leaves_content_only_history_untouched`에서 나왔다.
- **ROCm 미검토**: `RocmAllocator::clear_cache`는 `buffer_cache_`를 비우며, 해제 경로가 종료 게이트 없이 `hipFree`나 `hipFreeAsync`를 호출한다.
- **게이트가 `clear_cache`만 덮음**: 분리된 감시 스레드가 종료 중에 접근할 수 있는 다른 호출을 아무도 정리하지 않았다.
- **종료 중 멈춤**: `close_exit_gate`가 `std::mutex`를 기다리는 동안 clear가 `cudaStreamSynchronize`에 걸려 있으면, 멈춘 스트림이 종료까지 멈췄다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 테스트 바이너리가 종료 시 "driver shutting down"으로 abort | 중간 (CI와 로컬 실행이 불안정) | 중간 |
| 멈춘 스트림 때문에 프로세스가 종료 시 멈춤 | 중간 | 낮음 |
| 종료 시 HIP 런타임 내부에서 ROCm 크래시 | 중간 | 알 수 없음 (관측이나 테스트 없음) |

---

## 2. 기술적 검토 사항

### 2.1 테스트 provider의 감시 스레드

`ModelProvider`의 `#[cfg(test)]` 필드 `wait_for_watcher_on_drop`을 recording, closed-worker, scripted 라우트 테스트 provider가 설정한다. 설정되어 있으면 `Drop`은 종료 신호를 보낸 뒤 `WorkerExitObserver::wait_timeout(TEST_DROP_WATCHER_TIMEOUT)`(5초)를 호출하고, 시간이 지나면 provider 이름이 들어간 줄을 출력한다. 이 필드는 테스트 빌드 밖에 없으므로 프로덕션 `Drop`은 바뀌지 않는다. `slow_to_start_worker_for_tests`와 `model_provider_tests.rs`의 직접 만든 provider는 의도적으로 worker가 늦게 시작하거나 없으므로 기존 동작(플래그 false)을 유지한다.

### 2.2 시간 제한 종료 게이트 (CUDA)

`exit_gate_mutex()`는 이제 leak시킨 `std::timed_mutex`다. `close_exit_gate`는 `defer_lock`을 쓴 `std::unique_lock`과 `try_lock_for(5 s)`를 쓰고, 락을 얻었든 아니든 `process_exiting`을 설정한다. `clear_cache`는 테스트 hold 전, `buffer_cache_`를 비우기 전, `mem_pools_` 반복의 매 회차 시작에서 `process_exiting`을 다시 확인한다. 타임아웃 이후에도 경합할 수 있는 것은 이미 런타임 안에 들어간 CUDA 호출뿐이다.

### 2.3 감시 스레드가 접근하는 호출

CUDA 게이트 옆 주석에 정리했다.

- `clear_memory_cache`는 `clear_cache`를 호출한다: 게이트로 보호됨.
- `memory::snapshot()`(두 번 호출)은 `mutex_` 아래에서 할당자 카운터를 읽고 Linux에서 CUDA API를 호출하지 않는다. host-shadow 카운터는 ROCm 전용 bridge stub이며 CUDA에서는 0을 반환한다. 게이트 없음, CUDA 호출 없음.
- `tracing::debug!`와 observer의 mutex, condvar는 MLX와 CUDA에 접근하지 않는다.

두 가지 잔여 경로는 이름만 적고 고치지 않았다.

- Windows에서 `get_memory_limit`는 `cudaMemPoolGetAttribute`로 WDDM 예산을 조회한다.
- 감시 스레드의 호출이 프로세스의 첫 `allocator()` 사용이면, 생성 과정에서 CUDA 런타임이 초기화된다.

프로덕션은 `main`이 반환되기 전에 모든 감시 스레드를 join하고 테스트 provider도 이제 기다리므로, 두 경로 모두 알려진 발생 조건이 없다.

### 2.4 ROCm 게이트

`RocmAllocator::clear_cache`는 leak시킨 `timed_mutex`를 함수 전체 동안 잡고, `process_exiting`이 설정되면 해제 없이 반환한다. `allocator()`는 `new RocmAllocator()` 직후에 `close_exit_gate`를 `std::atexit`로 등록한다. 생성자가 이미 HIP 런타임을 호출했으므로 런타임 자체의 종료 처리가 먼저 등록되어 나중에 실행된다. 이 변경은 `overlays/rocm/LOCAL_FIXES.md`의 84번 항목으로 기록했다. 빌드하거나 실행하지 않았다. ROCm 호스트가 없었고 `tests/cuda_clear_cache_at_exit.rs`의 ROCm 이식도 없다. 검증하려면 이식본을 gfx1151 호스트에서 실행해야 한다.

### 2.5 호환성

공개 API 변경은 없다. 새 환경 변수 `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS`는 테스트 전용이며 `docs/environment-variables.md`에 문서화했다. 타임아웃 후에는 진행 중인 clear와의 상호 배제가 보장되지 않는다. 멈춤을 피하기 위한 의도된 절충이다.

---

## 3. 기술적 선택과 그 이유

### 3.1 무한 대기 대신 시간 제한

**컨텍스트:** CUDA 런타임에 걸린 clear가 게이트 mutex를 잡고 있어 `atexit` 핸들러가 반환하지 못했다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| `std::mutex` 유지 | 상호 배제가 항상 성립 | 멈춘 스트림에서 종료가 멈춤 |
| 락 없이 플래그만 설정 | 절대 막히지 않음 | 정상 경로에서도 진행 중인 clear가 종료와 경합 |
| **선택: `try_lock_for(5 s)` 후 플래그 설정** | 정상 clear는 종료 전에 끝남; 멈춘 clear의 비용은 최대 5초 | 타임아웃 후 진행 중인 CUDA 호출 하나는 종료와 경합할 수 있음 |

**선택 이유:** 정상 clear는 5초 안에 충분히 끝나므로 일반적인 경우 상호 배제가 유지된다. `clear_cache` 안의 재확인이 타임아웃 후의 창을 이미 런타임 안에 들어간 호출로 줄인다.

### 3.2 테스트 provider에서만 감시 스레드를 기다림

**컨텍스트:** 테스트 바이너리가 깨끗하게 종료하려면 감시 스레드를 join해야 하지만, 프로덕션 `Drop`을 막으면 서버 종료 경로가 지연될 수 있다.

**선택 이유:** `#[cfg(test)]` 플래그는 프로덕션 drop이 막히지 않게 하고, 누수가 기록된 곳에서만 기다린다. worker를 시작하지 않는 직접 만든 provider는 기본값을 유지한다.

**트레이드오프:** 새 테스트 provider 생성자는 플래그를 직접 설정해야 한다. 5초 타임아웃은 실패 대신 줄을 출력하므로, 대기를 빠뜨리면 테스트 실패가 아니라 테스트 출력에 나타난다.

---

## 4. 구현 상세

### 4.1 종료 흐름

```
[이전]
exit -> close_exit_gate: lock(mutex) 무한 대기 -> 플래그 설정
cudaStreamSynchronize 안의 clear가 mutex를 잡음 -> 종료 멈춤

[이후]
exit -> close_exit_gate: try_lock_for(5 s) -> 플래그 설정 (락 여부와 무관)
clear_cache: 플래그 확인 -> hold (테스트) -> 플래그 확인 -> buffer_cache_.clear()
             -> 풀마다: 플래그 확인 -> CUDA call
```

### 4.2 테스트 훅

`MLXCEL_TEST_CLEAR_CACHE_HOLD_MS=<ms>`는 CUDA와 ROCm 오버레이 모두에서 각 clear가 런타임을 호출하기 전에 게이트 안에서 그만큼 sleep하게 한다. 한 번만 읽으며, 미설정, `0`, 숫자가 아닌 값은 hold 없음이다.

### 4.3 파일

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` | 시간 제한 게이트, 플래그 재확인, hold 훅, 접근 호출 주석 |
| `src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/allocator.cpp` | 새 게이트, `atexit` 등록, hold 훅 |
| `src/lib/mlxcelverse/overlays/rocm/LOCAL_FIXES.md` | 84번 항목 |
| `src/server/model_provider.rs` | `wait_for_watcher_on_drop` 필드, `Drop` 대기 |
| `src/server/model_provider_test_support.rs` | 라우트 테스트 provider 세 곳에서 플래그 설정 |
| `src/server/model_provider_tests.rs` | 직접 만든 provider의 필드 초기값 |
| `src/server/model_provider_drop_tests.rs` | 새 테스트 3개 |
| `tests/cuda_clear_cache_at_exit.rs` | hold 케이스 자식 프로세스 테스트 |
| `docs/environment-variables.md` | `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS` 행 |

---

## 5. 학습 포인트

### 5.1 종료 시점 경합은 양쪽 모두 제한이 필요하다

제한 없이 기다리는 `atexit` 게이트는 abort를 멈춤으로 바꿀 뿐이다. 시간 제한 대기와, worker가 다시 확인하는 플래그를 함께 쓰면 두 실패 모드가 모두 작아진다. 대가는 타임아웃 후의 상호 배제다.

### 5.2 테스트는 수정 없이는 실패해야 한다

hold 테스트는 자식이 최소 5초 실행되어야 통과하므로, hold가 걸리지 않았다면 통과할 수 없다. 시간 제한 없는 게이트에서는 자식이 30초 데드라인에도 실행 중이었다. drop 테스트는 플래그를 끄면 실패한다. drop 시점에 감시 스레드가 아직 종료되지 않았기 때문이다.

---

## 6. 추가 학습 리소스

### 관련 PR/이슈

- PR #3955: CUDA 종료 게이트를 추가함; 그 리포트 8절에 후속 과제 네 가지가 있음.
- 이슈 #3962: 이 작업.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 9 |
| 추가 줄 | +330 |
| 삭제 줄 | -6 |
| 추가 테스트 | 4 (`server::model_provider::drop_tests` 3개, `cuda_clear_cache_at_exit` 1개) |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| 버그 수정 | 4 | 테스트 감시 스레드 대기, 시간 제한 CUDA 게이트, ROCm 게이트, 접근 호출 정리 |
| 테스트 | 4 | 위 참조 |
| 문서 | 2 | 환경 변수 행, LOCAL_FIXES 84번 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `36df20dba` | fix | close the remaining exit-time cache-clear races on CUDA and ROCm |

---

## 8. 후속 조치

### 완료 필요

- [ ] ROCm 할당자 변경을 빌드하고 `tests/cuda_clear_cache_at_exit.rs`를 ROCm으로 이식해 gfx1151 호스트에서 둘 다 실행한다.
- [ ] Windows와 Metal 빌드는 하지 않았다 (Metal은 변경 없음).

### 향후 개선 사항

- 잔여 종료 경로 두 가지(Windows WDDM 예산 조회, 감시 스레드의 첫 할당자 생성)는 CUDA 주석에 기록했고 고치지 않았다. 알려진 발생 조건은 없다.

---

## 검증

GB10(CUDA, `--profile test-fast --features cuda`, gpu-lock 아래, `--test-threads=1`)에서 실행했다.

- 새 `server::model_provider::drop_tests`(3개): 플래그를 끄면 실패하고 켜면 통과한다.
- 새 `a_clear_that_does_not_finish_does_not_hold_exit`: 시간 제한 없는 게이트에서는 자식이 30초 데드라인에도 실행 중이었고, 시간 제한 게이트에서는 5초 제한 후 정상 종료한다.
- `--lib prompt_cache` 436 통과, `--lib model_provider` 94 통과, `--lib memory` 194 통과, `--test cuda_clear_cache_at_exit` 2 통과. "dropped before its worker-exit watcher" 줄은 없다.
- clippy `-D warnings`(lib와 tests), `cargo fmt --check`, `rocm_overlay.py records`, env-var, used-by, cross-repo 검사.

ROCm 할당자 변경은 빌드하거나 실행하지 않았으며, 이를 위한 ROCm 테스트도 없다.

### Orchestrator gate

GB10 오케스트레이터 게이트. af5b0b151에서 1차: clippy (`--features cuda --lib --tests -D warnings`) 경고 없음, `cuda_clear_cache_at_exit` 3회 모두 2/2, `--lib prompt_cache` 4회 모두 436 통과 및 abort 없음, `model_provider` 94, `memory` 194, `server::batch::scheduler` 412, `server::routes` 769, `reasoning_echo` 33, `cuda_sdpa_determinism` 7 통과. main이 7개 커밋 진행한 뒤 2af36cf2e에서 재게이트: CI 스크립트와 `cargo fmt --check` 통과, clippy 경고 없음, `cuda_clear_cache_at_exit` 2/2, `prompt_cache` 436, `model_provider` 94, `server::routes` 769 통과, abort 없음. CUDA 테스트는 모두 `--test-threads=1`로 실행했다. ROCm allocator 변경은 빌드하거나 실행하지 않았다.

---

## 부록

### C. 참고 자료

- `TECHNICAL_REPORTS/0.10/3955-cuda-clear-cache-exit-gate-20261214.en.md`, 8절
- `src/lib/mlxcelverse/overlays/rocm/LOCAL_FIXES.md`, 84번 항목
