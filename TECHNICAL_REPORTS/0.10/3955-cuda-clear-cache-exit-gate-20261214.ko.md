# 기술 보고서: PR #3955 - 프로세스 종료와 경합하는 캐시 정리가 CUDA 실행을 중단시키지 않게 하기

**작성일**: 2026-12-14
**상태**: 완료 (작성 시점 기준 open; 연결된 이슈 없음; GB10 sm_121에서만 검증; Metal, ROCm 빌드와 전체 lib 스위트는 실행하지 않음)
**언어**: C++ (CUDA allocator overlay), Rust (테스트)
**위험도**: 낮음 (변경은 `CudaAllocator::clear_cache`와 allocator 생성 부분에만 닿음; 종료 전에는 이전과 같은 CUDA 호출을 하되 mutex 하나로 직렬화되고, 종료가 시작된 뒤에는 아무것도 하지 않으며 이는 드라이버가 메모리를 회수하므로 손실이 없음)

## 요약

CUDA 빌드에서 `cargo test --features cuda -p mlxcel --lib prompt_cache -- --test-threads=1`는 433개 테스트를 모두 통과한 뒤 종료 시점에 `cudaMemPoolTrimTo(mem_pools_[i], 0) failed: driver shutting down`으로 중단되었다(SIGABRT). `src/server/model_provider.rs`의 `observe_worker_exit`가 띄운 분리된(detached) 스레드가 테스트 하네스가 `main`에서 반환할 때 아직 `CudaAllocator::clear_cache` 안에 있었고, 그 아래에서 CUDA runtime이 내려가자 `CHECK_CUDA_ERROR`가 예외를 던졌으며, 예외가 noexcept인 cxx 함수 `clear_memory_cache`에 도달해 `std::terminate`가 실행되었다. 이 경합은 이를 처음 발견한 auto-impl 실행보다 앞서 존재했다. 이 PR은 CUDA allocator overlay에 종료 게이트를 추가한다. allocator 생성 직후 등록한 `atexit` 핸들러가 게이트를 닫는데, `clear_cache`는 실행 내내 게이트 mutex를 잡고 있으므로 종료는 진행 중인 정리를 기다리고, 그 뒤의 정리는 CUDA를 호출하지 않고 반환한다. 그래도 `cudaErrorCudartUnloading`을 만나는 정리는 예외를 던지지 않고 반환한다. 새 테스트는 자기 바이너리를 자식으로 다시 실행해 4개 스레드에서 캐시를 정리하면서 `process::exit(0)`을 호출한다. 수정 전에는 매번 실패했고 수정 후에는 5회 중 5회 통과했으며, 오케스트레이터 게이트에서 `--lib prompt_cache`는 6회 중 6회 정상 종료했다.

---

## 1. 문제 정의

### 1.1 배경
`observe_worker_exit`(`src/server/model_provider.rs`)는 모델 worker 스레드를 join한 뒤 `mlxcel_core::memory::clear_cache()`를 호출하는 watcher 스레드를 띄운다. 이 호출은 cxx bridge 함수 `clear_memory_cache`(`src/lib/mlxcel-core/src/lib.rs`에 선언)를 거쳐 `CudaAllocator::clear_cache`에 도달한다. 서버는 `main`이 반환하기 전에 모든 watcher를 join하므로, 프로덕션에서는 정리가 항상 CUDA runtime이 살아 있는 동안 끝난다. 반면 route 테스트는 scripted provider를 watcher join 없이 drop하므로 watcher가 분리된 채 남는다.

`CudaAllocator::clear_cache`는 buffer cache를 비운 뒤 디바이스 pool마다 free stream을 동기화하고 `cudaMemPoolTrimTo(pool, 0)`을 호출하며, 각 호출은 실패 시 `std::runtime_error`를 던지는 `CHECK_CUDA_ERROR`로 감싸져 있다. `Result`를 반환하지 않는 cxx bridge 함수는 noexcept이므로, 여기에 도달한 예외는 프로세스를 `std::terminate`로 끝낸다.

### 1.2 기존 문제점
- **통과한 실행이 SIGABRT로 끝남**: `server::reasoning_echo::tests::route::prompt_cache_off_leaves_content_only_history_untouched`가 `prompt_cache` 필터의 끝 무렵에 실행되면, 하네스가 종료할 때 그 watcher가 아직 캐시를 정리하고 있을 수 있다. `exit`가 CUDA runtime을 내리고, `cudaMemPoolTrimTo`가 `cudaErrorCudartUnloading`("driver shutting down")을 반환하며, 예외가 `clear_memory_cache`에 도달한다. gdb `catch throw` 실행은 `test result` 줄 이후 "server::reasoni"라는 이름의 스레드에서 이를 잡았고, 스택은 `check_cuda_error` < `CudaAllocator::clear_cache` < `clear_memory_cache` < `observe_worker_exit` closure였다.
- **회귀로 의심했지만 회귀가 아니었음**: 이 중단은 20261213T1011 auto-impl 실행 중 처음 발견되어 그 실행의 회귀로 의심되었다. 유휴 호스트에서 base 바이너리(85a9a7f0e)는 4회 중 0회, main은 4회 중 3회 중단되었다. 부하 아래에서 교차 실행하자 base 바이너리는 12회 중 8회, main은 12회 중 7회 중단되었고, 범위 안의 어떤 커밋도 `model_provider.rs`, 그 테스트 지원 코드, reasoning-echo route 테스트를 건드리지 않았다. 경합은 원래 있던 것이다. 범위가 유휴 호스트에서 타이밍을 바꿨을 가능성은 이 데이터로 판단할 수 없다.

### 1.3 위험성
| 위험 | 영향 | 가능성 |
|------|------|--------|
| 종료가 진행 중인 정리를 기다리며 막힘 | 낮음 (stream 동기화 한 번과 pool trim만큼 기다림) | 낮음: 대기는 이미 실행 중인 정리로 한정됨; `cudaStreamSynchronize`가 멈추면 이제 종료가 crash 대신 멈춤 |
| 직렬화로 인한 동시 정리 지연 | 낮음 | 낮음: 정리는 드물고(worker 종료, 명시적 메모리 해제), buffer cache 부분은 이미 `mutex_`로 직렬화되어 있었음 |
| fallback이 실제 오류를 삼킴 | 중간 | 낮음: `cudaGetDevice`가 `cudaErrorCudartUnloading`을 보고할 때만 반환하고, 다른 오류는 그대로 다시 던짐 |
| 종료 중 분리된 스레드의 다른 CUDA 호출이 여전히 중단을 일으킴 | 중간 | 알 수 없음: 게이트는 `clear_cache`만 덮음 |

---

## 2. 기술적 검토 사항

### 2.1 핸들러가 runtime teardown보다 먼저 실행되는 이유
`atexit` 핸들러와 static 소멸자는 등록의 역순으로 실행된다. 핸들러는 `allocator()` 초기화 안에서 `new CudaAllocator()`가 반환된 직후 등록되고, 생성자는 이미 CUDA runtime을 초기화했으므로 runtime 자체의 teardown은 그보다 먼저 등록되어 나중에 실행된다. 따라서 핸들러는 runtime이 아직 쓸 수 있을 때 게이트를 닫는다. 게이트 mutex와 플래그는 힙에 할당해 일부러 해제하지 않으므로, 분리된 스레드가 아직 사용하는 동안 static 소멸이 이를 파괴하지 못한다.

### 2.2 게이트의 의미
`clear_cache`는 가장 먼저 게이트 mutex를 잡고 정리 내내 유지한다. `close_exit_gate`는 같은 mutex를 잡고 플래그를 세운다. 이로써 두 가지가 보장된다.
- 정리가 CUDA를 호출하는 동안에는 핸들러가 끝날 수 없으므로, 종료 전에 시작된 정리는 살아 있는 runtime에서 끝난다.
- 핸들러 이후 시작된 정리는 플래그를 보고 buffer cache나 CUDA API에 손대기 전에 반환한다.

종료 시 정리를 건너뛰어도 잃는 것은 없다. 드라이버가 프로세스와 함께 모든 pool과 할당을 회수하고, allocator 객체는 원래부터 종료 시 소멸자 작업을 피하려고 일부러 해제하지 않는다.

### 2.3 오류 허용만으로 부족했던 이유
처음 시도는 pool별 호출을 try/catch로 감싸기만 했다. 그러자 새 테스트의 자식 프로세스가 libcudart의 `cudaStreamSynchronize` 안에서 SIGSEGV로 죽었다. runtime이 내려간 뒤 시작된 정리는 오류 코드를 받는 것이 아니라 해제된 runtime 상태를 호출한다. 이를 고치는 방법은 호출 자체를 막는 것뿐이고, 게이트가 그 역할을 한다. try/catch는 게이트가 먼저 닫히지 않은 채 runtime이 내려가기 시작하는 경우(예: `atexit` 핸들러를 예상한 순서로 실행하지 않는 teardown 경로)를 위한 fallback으로 남겼다. `cudaGetDevice`로 상태를 확인하고, `cudaGetLastError`로 오류 상태를 지운 뒤, `cudaErrorCudartUnloading`일 때만 반환한다.

### 2.4 호환성과 범위
- CUDA overlay만 바뀐다. Metal은 그대로다. ROCm overlay에는 자체 `RocmAllocator::clear_cache`(`src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/allocator.cpp`)가 있으며, 같은 경합이 있는지 살펴보지 않았고 변경하지도 않았다.
- API나 환경 변수 변경은 없다. 테스트 쪽 원인(route 테스트가 watcher를 분리된 채 남기는 것)은 바꾸지 않았다. 테스트를 고치는 대신 allocator 자체가 종료 시점에 안전하게 동작하도록 만들었으므로, 다른 분리된 정리 호출자도 함께 보호된다.

### 2.5 코드 품질 관점
- overlay 헤더 주석에 수정 사항을 적었고, 새 블록마다 `[mlxcel]` 표시를 달아 overlay 관례를 따랐다.
- 테스트의 모듈 문서에 실패 이력(중단, 그다음 try/catch만 넣었을 때의 SIGSEGV)을 남겨, 이후 게이트를 없애려는 변경이 그 이유를 볼 수 있게 했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 테스트에서 watcher를 join하는 대신 allocator에 게이트
**컨텍스트:** 직접 원인은 테스트에서만 생기는 분리된 watcher이고, 프로덕션은 이를 join한다.

**고려한 대안:**
- route 테스트 지원 코드에서 watcher를 join한다. 관찰된 사례는 고치지만, 종료 중 캐시를 정리하는 다른 스레드(다른 테스트, 임베딩하는 쪽, 이후 코드)는 여전히 프로세스를 중단시킬 수 있다.
- allocator에 게이트를 둔다(선택).

**선택 이유:** 실패는 종료 시점에는 의미상 생략해도 되는 라이브러리 호출에서 나오는 무조건적인 `std::terminate`다. `clear_cache`를 종료 시점에 안전하게 만들면 모든 호출자가 덮인다. 테스트 watcher join은 테스트 위생 차원의 후속 작업으로 남는다.

**트레이드오프:** 동시 정리가 정리 전체 동안 게이트 mutex로 직렬화된다.

### 3.2 static 소멸자나 Rust 종료 훅이 아닌 `atexit`에서 게이트 닫기
**컨텍스트:** 게이트는 `main`이 반환된 뒤, CUDA runtime이 내려가기 전에 닫혀야 한다.

**선택 이유:** allocator(따라서 runtime)가 초기화된 직후 `atexit`로 등록하면, 번역 단위 사이의 static 초기화 순서나 모든 Rust 진입점이 종료 함수를 호출하는지에 기대지 않고 LIFO 규칙만으로 순서가 정해진다. allocator를 만들지 않는 프로세스는 아무것도 등록하지 않는다.

**트레이드오프:** `_exit`와 `quick_exit`는 핸들러를 건너뛴다. 이 경로는 runtime 자체의 일반 종료 teardown도 실행하지 않으므로 경합이 생기지 않는다.

### 3.3 오류 코드 fallback 유지
**컨텍스트:** 관찰된 사례와 테스트된 사례는 게이트만으로 해결된다.

**선택 이유:** 핸들러보다 먼저 runtime이 내려가는 경로가 있다면, fallback이 중단을 trim 생략으로 바꾼다. 오류 코드 하나만 별도 확인으로 검사하므로 범위가 좁고, 다른 CUDA 오류는 계속 크게 실패한다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
  watcher thread: join worker -> clear_memory_cache (noexcept FFI)
                  -> CudaAllocator::clear_cache -> cudaMemPoolTrimTo
  main returns -> exit -> CUDA runtime unloads
  race: trim fails "driver shutting down" -> throw -> std::terminate (SIGABRT)

[After]
  allocator(): new CudaAllocator() ; atexit(close_exit_gate)
  clear_cache(): lock exit_gate_mutex for the whole call
                 if process_exiting: return (no CUDA call)
                 per pool: try { sync; trim } catch runtime_error:
                     if cudaGetDevice == cudaErrorCudartUnloading: return
                     else rethrow
  exit: close_exit_gate (waits for in-flight clear, sets flag)
        -> CUDA runtime teardown
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp` | 해제하지 않는 `exit_gate_mutex()`와 `process_exiting()` 플래그, `close_exit_gate()` 핸들러; `clear_cache`가 실행 내내 게이트를 잡고 플래그가 서면 반환; `cudaErrorCudartUnloading`용 pool별 try/catch fallback; `allocator()`가 생성 직후 `std::atexit`로 `close_exit_gate` 등록; 헤더 수정 메모 |
| `tests/cuda_clear_cache_at_exit.rs` (신규) | `cfg(feature = "cuda")` 테스트. `MLXCEL_CLEAR_CACHE_AT_EXIT_CHILD`를 설정해 자기 바이너리를 5회 다시 실행; 자식은 캐시를 채우고, 루프로 캐시를 정리하는 스레드 4개를 띄우고, 각 스레드가 몇 번 정리할 때까지 기다린 뒤 `process::exit(0)` 호출; 부모는 정상 종료와 stderr에 "terminate called"가 없음을 요구 |

### 4.3 데이터 모델 변경
없음.

---

## 5. 학습 포인트

### 5.1 noexcept FFI 경계를 넘는 예외는 프로세스 중단이다
**개념:** cxx는 `Result`를 반환하지 않는 bridge 함수를 noexcept로 만들기 때문에, 여기에 도달한 C++ 예외는 `std::terminate`를 호출한다.

**이 PR에서의 적용:** `clear_cache` 안의 `CHECK_CUDA_ERROR`는 runtime이 살아 있는 동안에는 무해했지만 종료 시점에는 SIGABRT가 되었다. 수정은 FFI에 오류 전달을 추가하는 대신, 그 구간에서 호출이 실패하지 않게 만든다.

### 5.2 오류 코드를 허용해도 teardown 이후의 호출은 안전하지 않다
**개념:** runtime 라이브러리가 내려간 뒤의 호출은 오류를 반환하는 대신 crash할 수 있다.

**이 PR에서의 적용:** try/catch만 넣은 버전은 exit 134 중단을 `cudaStreamSynchronize` 안의 SIGSEGV로 바꿨을 뿐이다. 동작한 수정은 `atexit` 순서와 호출 내내 잡는 mutex로 teardown이 시작된 뒤 호출이 시작되지 않게 한다.

### 5.3 회귀 의심에는 부하 아래 교차 실행한 대조군이 필요하다
**개념:** 경합의 발생률은 호스트 부하에 따라 달라지므로, 유휴 호스트에서 몇 번만 돌린 A/B는 오래된 버그를 새 버그처럼 보이게 할 수 있다.

**이 PR에서의 적용:** 유휴 호스트의 0/4 대 3/4는 최근 범위를 가리켰지만, 부하 아래의 8/12 대 7/12와 관련 코드 변경이 전혀 없다는 사실이 경합이 원래 있던 것임을 보여 주었다.

---

## 6. 추가 학습 자료

### 주요 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `cudaErrorCudartUnloading` | CUDA runtime이 내려가는 동안 반환하는 오류("driver shutting down") | 중단 메시지의 오류 |
| `atexit` LIFO 순서 | 종료 핸들러와 static 소멸자는 등록의 역순으로 실행 | 핸들러가 runtime teardown보다 먼저 실행되는 이유 |
| `observe_worker_exit` | 모델 worker를 join하고 allocator 캐시를 정리하는 watcher를 띄우는 서버 헬퍼 | 분리된 정리 스레드의 출처 |
| `CHECK_CUDA_ERROR` | CUDA 오류 시 `std::runtime_error`를 던지는 MLX 매크로 | 예외의 출처 |

### 관련 PR/이슈
- 연결된 이슈 없음. 20261213T1011 auto-impl 실행에서 `--lib prompt_cache`를 게이트로 돌리다 발견.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 2 |
| 추가 줄 | +164 |
| 삭제 줄 | -4 |
| 추가 테스트 | 1 (`tests/cuda_clear_cache_at_exit.rs`) |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 버그 수정 | 1 | `CudaAllocator::clear_cache`의 종료 게이트와 unloading fallback |
| 테스트 | 1 | `exit` 중 4개 스레드에서 캐시를 정리하는 자식 프로세스 테스트 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `049ce082f` | fix | stop a cache clear racing process exit from aborting CUDA runs |

브랜치에는 main을 병합한 `3afe0dd69`도 있으며, 자체 변경은 없다.

---

## 8. 후속 조치

### 권장
- [ ] route 테스트 지원 코드에서 worker-exit watcher를 join해, 테스트가 분리된 스레드를 프로세스 종료까지 남기지 않게 한다.

### 이 PR에서 검증하지 않은 것
- Metal과 ROCm 빌드; ROCm allocator overlay에 같은 경합이 있는지 살펴보지 않음.
- 전체 lib 스위트(부록 A에 적은 필터만 실행).
- 종료 중 분리된 스레드가 하는 다른 CUDA 호출; 게이트는 `clear_cache`만 덮음.

### 모니터링
- CUDA 테스트 실행 끝에 "driver shutting down"이나 libcudart 안의 SIGSEGV가 다시 나타나면 `clear_cache` 밖의 CUDA 호출을 의심한다.

---

## 부록

### A. 테스트 결과
- 새 테스트의 수정 전후(GB10, CUDA 빌드): 수정 없이 3회 중 3회 실패(자식 exit 134, "driver shutting down"); try/catch만 넣고 3회 중 3회 실패(자식이 libcudart에서 SIGSEGV); 게이트를 넣고 5회 중 5회 통과.
- PR 본문 기준, 049ce082f에서: 유휴 호스트에서 `--lib prompt_cache` 8회 중 8회 exit 0(433 passed, 17 ignored, "driver shutting down" 없음); `cuda_sdpa_determinism` 7 passed; lib 필터 sdpa 5, mellum 34, gated_delta 20, mtp_policy 66, model_provider 90, memory 183 통과.
- 오케스트레이터 게이트, 3afe0dd69(main 병합)에서(GB10, gpu-lock, `--test-threads=1`): clippy `-D warnings`(lib, tests) 깨끗함; `cuda_clear_cache_at_exit` 1 passed; `cuda_sdpa_determinism` 7 passed; `--lib prompt_cache` 6회 중 6회 exit 0, 433 passed, 중단 없음; lib 필터 model_provider 90, memory 183, mtp_policy 66, gated_delta 20, mellum 34 passed, 0 failed; contract check와 `cargo fmt` 통과.

### B. 재현
```sh
cargo test --profile test-fast --features cuda --test cuda_clear_cache_at_exit -- --test-threads=1
cargo test --profile test-fast --features cuda -p mlxcel --lib prompt_cache -- --test-threads=1
```

### C. 참고 자료
- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/allocator.cpp`
- `src/server/model_provider.rs` (`observe_worker_exit`)
- `tests/cuda_clear_cache_at_exit.rs`
- #3955의 PR 본문
