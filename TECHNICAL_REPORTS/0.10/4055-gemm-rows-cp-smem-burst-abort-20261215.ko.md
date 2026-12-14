# PR #4055 - gemm_rows_cp ring을 GB10 shared memory에 맞추고 burst 거부를 로그로 남김

**작성일**: 2026-12-15
**리뷰어**: -
**상태**: 부분 완료 (작성 시점에 PR은 열려 있음; #4036을 닫으며, #3960 재측정 항목은 #3960에 남음; ROCm과 Metal은 실행하지 않음)
**언어**: CUDA C++ (MLX overlay), Rust, Markdown
**위험도**: 중간 (모든 sm_80+ 장치의 multi-row bf16/f16 matmul 실행 경로; 출력은 의도적으로 변하지 않음)

## 요약

GB10에서 MTP drafter를 켜고 Nemotron-H Super VL 체크포인트를 서빙하면 두 번째 요청에서 `cudaGraphAddKernelNode ... invalid argument`로 서버가 중단되었다. 원인은 #3650이 CUDA overlay에 추가한 5단계 cp.async skinny GEMM인 `gemm_rows_cp`다. 이 커널은 dynamic 102400 B와 static 4096 B의 shared memory를 요구하지만 GB10은 block당 101376 B만 허용하고, `cudaFuncSetAttribute` 반환값을 무시해서 모든 launch가 실패했다. 이제 launcher가 들어가는 가장 깊은 ring(GB10은 4단계, sm_80/90/100은 계속 5단계)을 고르고, 장치별로 attribute 호출을 확인하며, 실패하면 `gemv_mma_rows`로 되돌아간다. 두 번째 결함인 공유 KV 예산 아래의 burst 조용한 거부는 gate를 유지하고, 첫 거부를 서버당 한 번 로그로 남긴다.

---

## 1. 문제 정의

### 1.1 배경

#4036은 #3960 작업 중 발견되었다. GB10(sm_121)에서 `--ctx-size` 없이 `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`를 서빙하면 첫 speculative burst는 성공하고 다음 요청에서 프로세스가 중단되었다. `MLX_USE_CUDA_GRAPHS=0`에서는 `cudaLaunchKernelExC ... invalid argument`로 바뀌었고, `MLXCEL_GEMV_ROWS=0`에서는 시작 시 MTP exactness probe에서 중단되었다. forced와 adaptive 서버 모두 재현되었고 classic decode는 정상이었다.

### 1.2 기존 문제점

- **Shared memory 초과**: 원인은 이슈가 제안한 bisect가 아니라 실행 중인 서버에 건 gdb `catch throw`로 찾았다. throw는 drafter accept 단계에서 `Matmul::eval_gpu`가 호출한 `mlxcel_gemv_mma_rows`에서 발생했다. 5단계 `gemm_rows_cp` ring은 dynamic 102400 B에 static 4096 B, 합계 106496 B가 필요한데 GB10의 block당 opt-in 한도는 101376 B다. `cudaFuncSetAttribute` 반환값을 버려서 한도 상향 요청이 조용히 실패했고, 모든 launch가 `invalid argument`를 반환했다. `git log -S gemm_rows_cp`가 #3650을 가리킨다.
- **영향 범위**: opt-in 한도가 106496 B 미만인 장치(sm_86, sm_89, sm_120, sm_121)에서 `K % 256 == 0`, `N % 32 == 0`인 2~8 row bf16/f16 matmul 전부. 서버에서는 drafter accept 단계(밀집 projection에 2~4 토큰)가 여기에 걸린다. `MLXCEL_GEMV_ROWS=0`에서는 verify block의 M=4 projection이 시작 probe에서 걸린다.
- **조용한 거부**: `--ctx-size`와 auto `--parallel`이면 시작 시 `kv_unified=true`가 되고, 공유 KV 예산이 설정되어 있으면 `try_speculative_burst`가 로그 없이 일찍 반환한다. 시작 로그에는 여전히 "Speculative decoding active"가 찍혀서 MTP가 조용히 실행되지 않았다. 이 때문에 `--ctx-size`를 넘긴 모든 실행에서 크래시가 가려졌다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 99 KiB급 장치에서 정렬된 shape의 2~8 row bf16/f16 matmul마다 서버 중단 | 높음 | GB10에서 높음 |
| burst가 조용히 거부되어 운영자가 MTP가 돈다고 오해 | 중간 | `--ctx-size` 사용 시 높음 |
| burst gate를 제거하면 burst KV가 공유 예산을 넘을 수 있음 | 중간 | 안전성 미확인 |

---

## 2. 기술적 검토 사항

### 2.1 성능 관점

처리량 주장은 하지 않는다. 5단계가 들어가는 장치에서는 4단계가 5단계보다 느리거나 같다(이전 리포트 측정: c=8 server step이 5단계 8.47 ms, 4단계 8.56 ms). 하지만 GB10에서는 대안이 크래시였다. #3960의 재측정 행(classic, null, forced, adaptive)은 #3960에 남는다.

### 2.2 호환성 관점

- **Breaking change**: 없음. 출력은 변하지 않는다. 단계 수는 동시에 진행 중인 K tile 수만 정하고 각 tile은 여전히 K 순서로 더해지므로, K-tile 합산 순서는 깊이와 무관하다.
- **sm_80, sm_90, sm_100**: 계속 5단계를 고른다.
- **3단계 분기**: 현재 sm_80+ 장치에서는 선택되지 않으며 실행된 적이 없다.
- **ROCm, Metal**: 변경하지 않았고 실행하지 않았다.

### 2.3 코드 품질 관점

- 수정 전 코드에서 먼저 실패하는 통합 테스트 1개, 거부 로그 단위 테스트 3개, structure test 갱신 1건.
- 기술 부채: 감소. 무시되던 CUDA 반환값이 이제 확인되고 fallback이 있다.

---

## 3. 기술적 선택과 그 이유

### 3.1 장치 한도에 따라 ring 깊이 선택

**컨텍스트:** ring 깊이는 컴파일 시점 상수 5였다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| GB10에서 `gemm_rows_cp` 비활성화 | 변경이 가장 작음 | 4단계 ring이 돌 수 있는 장치에서 cp.async 경로를 잃음 |
| **선택: 들어가는 가장 깊은 ring(5/4/3), 그다음 `gemv_mma_rows`** | 모든 장치에 같은 코드, GB10도 cp.async 경로 유지 | 장치별 질의와 캐시 추가 |

**선택 이유:** 한도는 장치 속성이므로 launcher가 장치마다 한 번 `cudaDevAttrMaxSharedMemoryPerBlockOptin`을 읽어 5, 4, 3단계의 dynamic 더하기 static 바이트와 비교한다. 질의가 실패하면 48 KiB로 가정한다. attribute 호출은 장치와 단계 수마다 확인하고, 실패하면 오류를 지우고 `gemv_mma_rows`로 넘어간다.

### 3.2 공유 KV 예산 아래에서 burst gate 유지

**컨텍스트:** #4036은 `kv_unified`가 burst를 막아야 하는지 묻는다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| gate 제거 | `--ctx-size`에서도 burst 동작 | burst가 `shared_kv_live_tokens` 밖에서 KV를 추가한다(이 값은 active batch와 대기 중인 chunked prefill만 센다). 안전성 미확인 |
| **선택: gate 유지, 첫 거부를 서버당 한 번 로그** | 예산 초과 위험 없음, 이유가 보임 | 공유 예산 아래에서 speculative 요청은 classic decode |

**선택 이유:** 조건은 `kv_unified` 단독이 아니라 예산 설정 여부다. `--ctx-size` 없이는 로그에 `kv_unified=true`가 찍혀도 burst가 돈다. 로그는 burst가 원래 처리했을 요청에만 INFO로 한 번 나오고, per-slot 창을 나눠 burst가 도는 `--no-kv-unified`를 안내한다. `docs/CONTINUOUS_BATCHING.md`에 문서화했다.

---

## 4. 구현 상세

### 4.1 주요 코드 변경

**파일: `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu`.** `kCpStaticSmem`, `cp_stages(device)`, `cp_smem_attribute_set<T, S>(device)`를 추가했고 모두 mutex 뒤에서 장치별로 캐시한다. launch 지점은 `std::integral_constant<int, S>`로 템플릿화한 `launch_cp` lambda로 선택된 단계 수에 따라 분기하며, launch가 실제로 추가된 경우에만 `done`을 설정한다.

```cpp
// Before
constexpr int S = 5;
static const bool attr = [&] { cudaFuncSetAttribute(kernel, ..., smem); return true; }();

// After
switch (mlxcel_gemv::cp_stages(dev)) { case 5: ...; case 4: ...; case 3: ...; default: break; }
// launched == false 이면 gemv_mma_rows로 진행
```

**파일: `src/server/batch/scheduler/shared_budget.rs`.** 새 `shared_budget_declines_burst(budget, dispatch, seq, logged)`는 예산이 있으면 항상 true를 반환하고, 새 스케줄러 필드 `shared_budget_burst_decline_logged`(`mod.rs`, `config.rs`)로 한 번만 로그를 남긴다. `speculative_finalize.rs`가 기존의 단순 early return 대신 이 함수를 호출한다.

### 4.2 파일

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu` | 단계 선택, attribute 확인, fallback |
| `src/server/batch/scheduler/shared_budget.rs` | 거부 helper와 단위 테스트 |
| `src/server/batch/scheduler/{mod,config,speculative_finalize,structure_tests}.rs` | 플래그 필드, 호출 지점, structure test |
| `tests/cuda_gemm_rows_cp_smem.rs` | 회귀 테스트 |
| `docs/CONTINUOUS_BATCHING.md` | 거부 동작과 `--no-kv-unified` 문서화 |

---

## 5. 학습 포인트

### 5.1 `cudaFuncSetAttribute` 반환값 확인

48 KiB를 넘는 dynamic shared memory는 `cudaFuncSetAttribute`로 opt-in해야 하고, opt-in 한도는 아키텍처마다 다르다(sm_90은 227 KiB, sm_86/89/120/121은 99 KiB). static shared memory도 같은 한도에 포함된다. 반환 코드를 무시하면 용량 문제가 원인에서 먼 launch 시점의 `invalid argument`가 되고, CUDA graph에서는 `cudaGraphAddKernelNode`에서 드러난다.

### 5.2 bisect보다 catch throw

이슈는 #3650의 paged FP8 KV scatter를 의심했지만 틀렸다. 실행 중인 서버에 건 gdb `catch throw`가 커널 launcher를 바로 가리켰고, 이어서 `git log -S`가 커밋을 찾았다.

2토큰짜리 짧은 응답은 크래시를 재현하지 않는다. 워밍업 직후 첫 요청이 통과한 이유가 이것이다. 그 첫 라운드가 왜 실패하는 launch를 피했는지는 추적하지 않았다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| `gemm_rows_cp` | 2~8 row용 cp.async ring GEMM | launch가 실패한 커널 |
| opt-in shared memory | 48 KiB 초과 block당 dynamic 한도 | GB10은 101376 B |
| 공유 KV 예산 | `--kv-unified`와 제한된 context | speculative burst를 막는 조건 |

### 관련 PR/이슈

- 이슈 #4036: 이 작업.
- PR #3650: `gemm_rows_cp` 추가.
- 이슈 #3960, PR #4035: 크래시를 발견한 곳. 재측정은 #3960에 남는다.
- PR #3964: Nemotron replay가 `--ctx-size 32768`을 써서 burst를 실행하지 않았다.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 8 |
| 추가 줄 | +360 |
| 삭제 줄 | -27 |
| 추가 테스트 | 통합 1, 단위 3 (거부 로그), structure 갱신 1 |

### 카테고리별 변경

| 카테고리 | 건수 | 요약 |
|----------|------|------|
| 버그 수정 | 1 | 장치 한도로 ring 깊이 선택, attribute 확인, fallback |
| 관측성 | 1 | burst 거부를 서버당 한 번 로그 |
| 테스트 | 2 | GB10 회귀 테스트, 거부 단위 테스트 |
| 문서 | 1 | `docs/CONTINUOUS_BATCHING.md` |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `73d0649d2` | fix | fit the gemm_rows_cp ring in GB10 shared memory and log burst declines |

---

## 8. 후속 조치

### 완료 필요

- [ ] #3960의 classic, null, forced, adaptive 행 재측정 (다음 작업 단위, #3960에서 추적).
- [ ] release profile과 `mlxcel-core` 단위 테스트 실행. 이 PR에서는 둘 다 실행하지 않았다.

### 향후 개선 사항

- burst KV를 공유 예산에 포함시켜 gate를 제거할 수 있게 한다.
- 3단계 분기를 필요한 장치에서 실행해 보거나 삭제한다.
- ROCm과 Metal은 변경하지 않았고 실행하지 않았다.

---

## Verification

GB10(sm_121, CUDA graph 사용, 별도 표기가 없으면 기본 환경)에서 `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`로 실행했다.

**회귀 테스트.** `tests/cuda_gemm_rows_cp_smem.rs`는 M=2..8, bf16과 f16, 두 커널에 닿는 shape를 float32 row별 곱과 비교한다. 수정 전 overlay에서는 M=2, K=256, N=32에서 `cudaGraphAddKernelNode ... invalid argument`로 실패했고 지금은 통과한다.

**실서버, `--ctx-size` 없이 최대 256 토큰 채팅 요청 16개 연속.**

| 실행 | 완료 | 중단 | 비고 |
|------|------|------|------|
| forced (`MLXCEL_ENABLE_MTP_B1=1`) | 16 / 16 | 0 | burst finalization 17회, 16개 중 13개가 multi-round(최대 77 round, 수락된 draft 188개), 나머지 3개는 3토큰 응답 |
| adaptive | 16 / 16 | 0 | 샘플 4개 뒤 policy가 `enable`로 확정 |

**기타 실행.**

| 실행 | 결과 |
|------|------|
| `--ctx-size 8192` | 거부 로그 한 번, burst 없음 |
| `--ctx-size 8192 --no-kv-unified` | `kv_unified=false`, burst 동작 (68 round) |
| `MLXCEL_GEMV_ROWS=0` | 시작 probe 통과, 256 토큰 burst 완료 |

**테스트.** GB10 lib 필터 `nemotron_h`, `mtp_block_verify`, `mtp_policy`, `mellum`, `mtp_b1`, `speculative_burst`, `speculative_exactness`, `scheduler_burst_snapshot`, `gemv_rows_direct_layouts`가 통과한다(test-fast profile, `--test-threads=1`). 거부 단위 테스트(요청 두 개에 걸쳐 한 번만 로그, 예산이 없거나 burst 대상 dispatch가 아니면 무로그)와 structure test도 통과한다. clippy, fmt, CI 스크립트도 통과한다.

실행하지 않은 것: release profile, `mlxcel-core` 단위 테스트, 3단계 경로, ROCm, Metal.

### Orchestrator gate

GB10 오케스트레이터 게이트 (14fa0d561, main 병합 후), `--profile test-fast --features cuda`, `--test-threads=1`: CI 스크립트, `cargo fmt --check`, clippy (`--lib --tests -D warnings`)가 통과한다. 통합 테스트 `cuda_gemm_rows_cp_smem` 1, `gemv_rows_direct_layouts` 1, `cuda_sdpa_determinism` 7 통과. lib 필터 nemotron_h 118, mtp_block_verify 10, mtp_policy 68, mellum 34, mtp_b1 4, speculative_burst 76, speculative_exactness 28, scheduler_burst_snapshot 8, prompt_cache 436, server::batch::scheduler 415, qwen3_5 79가 abort 없이 통과한다. ring 변경이 GB10의 2~8행 bf16/f16 matmul 전체에 닿기 때문에 필터 범위를 넓혔다.

---

## 부록

### C. 참고 자료

- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/gemms/gemv.cu`
- `docs/CONTINUOUS_BATCHING.md`, speculative burst 절
