# 기술 보고서: PR #4387 - 행렬 크기를 나누지 못하는 qmm tile 설정 무시

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4373을 닫음)
**언어**: CUDA C++ (MLX overlay), Rust (테스트), 문서
**위험도**: 낮음 (진단용 설정이 행렬 크기와 맞지 않을 때만 출력이 달라진다)

## 요약

`MLXCEL_QMM_TILE_K`와 `MLXCEL_QMM_TILE_N`은 CUDA 양자화 행렬곱 kernel의 tile 크기를 정한다. tile이 행렬 크기를 나누지 못하면 kernel이 각 행의 끝을 지나 읽었고, N의 경우 출력 행의 끝을 지나 쓰기까지 했다. 공개된 Gemma 3n 체크포인트에서는 오류 없이 `<pad>` 토큰만 나왔다. 이제 그런 설정은 해당 곱셈에서 무시하고 경고를 출력한다. guard page로 실행할 때 드러나는 OpenBLAS의 초과 읽기도 문서에 남겼다.

## 1. 문제 정의

kernel은 행 번호만 행렬 크기와 비교한다. 기본 K, N tile은 항상 크기를 나눈다. 나누지 못하는 크기는 dispatcher가 다른 kernel로 보내기 때문이다. 환경 변수로 지정한 tile은 이 조건을 거치지 않았다. 이슈는 코드를 읽고 찾은 것이며, #637에서처럼 넓은 tile은 컴파일부터 실패할 수도 있다고 보았다.

## 2. 측정 결과

GB10에서 측정했다. 현재 MLX pin에서는 넓은 tile도 컴파일되므로 잘못된 접근이 실제로 일어난다.

| 경우 | 수정 전 | 수정 후 |
|---|---|---|
| K = 64에 K tile 128, guard page, 일반 kernel과 정렬된 gather kernel | illegal memory access로 중단 | dense 기준값과 일치 |
| N = 128에 N tile 256, guard page, 일반 kernel과 정렬된 gather kernel | illegal memory access로 중단 | dense 기준값과 일치 |
| `gemma-3n-e2b-it-4bit`, K tile 128 | `<pad>` 48토큰 | 설정이 없을 때와 greedy 48토큰이 같음 |
| `gemma-3n-e2b-it-4bit`, N tile 768 | `<pad>` 48토큰 | 설정이 없을 때와 greedy 48토큰이 같음 |
| `gemma-3n-e2b-it-4bit`, M tile 32 | 정상 출력 | 같은 출력 |

Gemma 3n은 `laurel.linear_right`의 K가 64라서 영향을 받는다. 수정 전 모델 실행에는 #4372 이전의 CUDA 빌드를 썼으며, tile 설정 코드는 같다.

## 3. 기술 결정

| 선택지 | 평가 |
|---|---|
| kernel 안에서 K와 N의 범위를 검사 | 기각: 진단용 설정 때문에 주 kernel의 작업이 늘어난다 |
| 오류를 내고 중단 | 기각: 한 모델에도 폭이 다른 layer가 섞여 있어, 대부분의 layer에는 맞는 설정일 수 있다 |
| **채택: 나누지 못하는 곱셈에는 기본 tile 사용** | 모듈 이름을 정하기 전에 검사하므로, 무시된 설정 때문에 새로 컴파일하는 모듈이 없다 |

kernel 소스와 기본 모듈 이름은 그대로이므로 JIT revision도 올리지 않았다.

## 4. 구현

| 파일 | 변경 |
|---|---|
| `overlays/cuda/.../quantized/qmm/qmm_sm80.cu` | 두 launcher가 N, K 설정을 행렬 크기와 비교한다. 경고는 프로세스마다 변수당 한 번 출력한다 |
| `mlxcel-core/tests/cuda_guard_pages.rs` | 잘못된 경우의 테스트 4개, 크기를 나누는 tile의 테스트 1개를 추가하고, 파일 머리말에 OpenBLAS 설명을 넣었다 |
| `docs/environment-variables.md` | `MLXCEL_QMM_TILE_M`, `_N`, `_K` 항목 추가 |
| `autotune/ops/cuda_kernel_knobs.rs` | 넓은 tile은 컴파일되지 않는다는 주석을 현재 상태에 맞게 수정 |

## 5. OpenBLAS의 초과 읽기

OpenBLAS `sgemm_tcopy_8.S`의 `COPY1x8`은 float 네 개를 읽은 뒤 같은 주소를 8바이트 값으로 다시 읽는다. 그래서 행렬 끝을 4바이트 지나 읽을 수 있다. 결과는 맞는다. M이 홀수이고 K가 8 이상일 때 일어난다. OpenBLAS 0.3.26을 직접 호출하면 `ARMV8SVE`와 `NEOVERSEV1` 코어에서 M = 1, N = 1, K = 8일 때 중단되고, `OPENBLAS_CORETYPE=ARMV8`을 쓰면 통과한다. develop 브랜치에서는 작은 곱셈이 다른 경로를 타므로, M = 65, N = 64, K = 64처럼 packing을 거칠 만큼 큰 곱셈에서 중단된다. mlxcel이 넘기는 인자는 올바르므로 저장소에 테스트를 추가하지 않았다.

## 6. 검증

- GB10에서 `cuda_guard_pages` 테스트 6개가 모두 통과했다. 이전 코드에서는 잘못된 경우 4개가 각각 중단된다.
- CUDA를 켠 `mlxcel-core` clippy, fmt, NVRTC 헤더 검사, 환경 변수 문서 검사를 통과했다.

## 7. 한계와 후속 작업

- K tile 16과 32는 K를 나누지만 컴파일에 실패하고 프로세스가 멈춘다. 동작은 그대로 두고 문서에 적었다.
- 이제 컴파일되는 넓은 tile의 속도는 측정하지 않았다.
- `make verify-test-cuda`, Metal, ROCm은 실행하지 않았다.
