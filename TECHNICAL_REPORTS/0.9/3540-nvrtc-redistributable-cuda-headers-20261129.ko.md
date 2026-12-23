# 기술 보고서: PR #3540 - NVRTC JIT가 재배포 가능한 CUDA header만 필요로 하도록 변경

**작성일**: 2026-11-29
**상태**: `15e63955f`로 머지됨(closes #3538, 에픽 #3488의 일부). 24개 파일, +2055 / -59. GB10에서 Linux aarch64의 NVRTC 13.0으로 검증했으며, 다른 NVRTC 버전, allow-list header만 있는 상태에서의 실행, 일부 커널의 device 출력은 검증하지 않음
**언어**: C++, Python, Shell, YAML
**위험도**: 낮음

## 요약

mlxcel의 CUDA backend는 실행 시 NVRTC로 커널을 컴파일하는데, 그 소스가 CUDA EULA의 Attachment A에 재배포 가능으로 나열되지 않은 CUDA toolkit header 네 개에 닿았다. `cooperative_groups.h`(와 그 `details/`), `math_constants.h`, `cuda_runtime.h`, `mma.h`이다. 컨테이너 이미지는 NVRTC가 include하는 모든 header를 담아야 하므로, 에픽 #3488의 slim CUDA 이미지(#3484)는 재배포 가능한 파일만으로 만들 수 없었다. 이 PR은 JIT 소스가 Attachment A header만 읽도록 고치고, 이를 유지하기 위해 23개 항목의 allow-list와 함께 `scripts/ci/check_nvrtc_headers.py`를 추가하며, Windows 번들이 네 header를 복사하지 않도록 한다. GB10의 cold-cache 실행은 toolkit header 11개를 열었고 모두 allow-list에 있었다(`main`은 21 ~ 26개). 생성 텍스트는 다섯 모델의 greedy 실행과 Qwen3, BitNet의 seed 고정 sampling 실행에서 `main`과 바이트 단위로 동일했다.

## 1. 문제 정의

NVRTC는 사용자 머신에서 컴파일하므로 커널 소스가 include하는 모든 header가 실행 시에 있어야 한다. nvcc로 미리 컴파일한 커널은 빌드 시에만 toolkit이 필요하지만, JIT 커널은 시작할 때마다 필요하다. CUDA EULA는 Attachment A에 나열된 파일의 재배포를 허용한다. JIT 경로의 header 네 개는 그 목록에 없었다.

| Toolkit header | 도달 경로 |
|---|---|
| `cooperative_groups.h` | `compiled.cpp`가 생성하는 fused elementwise 커널, custom-kernel 기본 header, `device/{gather,gather_axis,scatter,scatter_axis,slice_update}.cuh` |
| `cooperative_groups/reduce.h` | Mamba1 selective-scan 커널 |
| `math_constants.h` | `CUDART_LN2_F`를 쓰는 `device/unary_ops.cuh` |
| `cuda_runtime.h`, `mma.h` | 번들된 CUTLASS(`cutlass/functional.h`, `cutlass/arch/wmma.h`, `cutlass/arch/mma_sm75.h`), `cute_dequant.cuh`와 qmm 커널에서 |

변경하지 않으면 컨테이너 이미지는 재배포 불가능한 header를 포함하거나, 첫 커널 컴파일에서 실패하는 JIT를 담아야 했다.

## 2. 변경 요약

`device/`로 시작하는 경로와 `jit_module.cpp`, `compiled.cpp`, `custom_kernel.cpp`는 `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/` 아래에 있고, `mlxcel-core/`는 `src/lib/mlxcel-core/`이다.

| 파일 | 변경 |
|---|---|
| `device/mlxcel_grid.cuh` (신규) | `blockIdx`, `gridDim`, `threadIdx`, `blockDim`으로 계산하는 `grid_thread_rank()`. fused elementwise 커널, custom-kernel 기본 header, 그리고 `gather`, `gather_axis`, `scatter`, `scatter_axis`, `slice_update`의 새 overlay가 사용한다. 두 prelude(`compiled.cpp`, `custom_kernel.cpp`)에서 `cg` alias가 사라졌다. |
| `device/{gather,gather_axis,scatter,scatter_axis,slice_update}.cuh` (새 overlay) | grid rank를 대체한 upstream indexing root. |
| `mlxcel-core/cpp/mlx_cxx_kernels.cpp` | Mamba1 scan은 `cg::reduce` 대신 lane 거리 16, 8, 4, 2, 1의 `__shfl_xor_sync` 다섯 단계(`mamba1_warp_sum`)로 warp 합을 구한다. |
| `device/unary_ops.cuh` (새 overlay) | `CUDART_LN2_F` 대신 bit pattern `0x3F317218`로 ln(2)를 둔다. |
| `device/mlxcel_cuda_runtime_shim.h`, `device/mlxcel_mma_shim.h` (신규), `jit_module.cpp` | 번들된 CUTLASS가 include하는 이름 `cuda_runtime.h`와 `mma.h`로 NVRTC에 등록하는 내장 대체 header. |
| `scripts/ci/check_nvrtc_headers.py` (신규, +499), `nvrtc_header_allowlist.txt` (신규), `check_nvrtc_headers_test.sh` (신규) | 2계층 검사(3절)와 그 테스트. |
| `.github/workflows/ci.yml`, `release.yml` | 정적 계층은 모든 PR에서, NVRTC 계층은 두 Linux CUDA release job에서 packaging 후 실행. arch 목록은 바꾸지 않음. |
| `scripts/package_windows_cuda_runtime.py`, 그 테스트 | Windows 번들이 네 header 복사를 중단한다. 검사가 Windows에서 NVRTC로 실행되기 전까지 목록에 없는 다른 header 여섯 개는 유지한다. |
| `docs/installation.md`, overlay `README.md`, `docs/benchmark_results/nvrtc-headers-gb10-2026-11-29.md` (신규) | 문서와 GB10 기록. |

디스크 캐시 모듈 이름은 바뀌지 않는다. 이전 소스로 컴파일된 모듈도 같은 결과를 계산하므로 기존 캐시는 계속 유효하다. `NOTICE`는 바뀌지 않는다. 다른 프로젝트에서 파생된 것이 없고 배포 대상도 달라지지 않는다. CCCL과 CUTLASS를 거기에 나열하는 일은 #3484로 넘겼다.

커밋: `380ee028a`(주 변경), `a22b48825`(리뷰에서 발견된 header 검사의 빈틈 보완).

## 3. 기술적 선택과 그 이유

- **allow-list를 늘리지 않고 사용처를 대체.** allow-list는 EULA의 목록이며, 검사의 오류 메시지는 EULA에 근거해서만 늘리라고 말한다. 목록에 없는 header는 각각 사용하는 곳에서 제거했다.
- **builtin으로 계산하는 grid rank.** `cg::this_grid().thread_rank()`는 launch builtin에 대한 닫힌 형태의 index다. 일회용 nvcc 프로그램이 여섯 가지 launch geometry(61256 thread)에서 둘을 비교했고 불일치가 없었다. 부수 효과로, `cooperative_groups.h`를 잃은 모듈은 `<cuda/atomic>`도 잃었고 PTX가 작아졌다(예: `gather_uint32_int32_1`은 587696에서 429216 bytes로, Mamba1 scan은 304816에서 138368 bytes로).
- **warp 합의 순서는 계약의 일부다.** 32개 float로 된 200000개 행에서 거리 16, 8, 4, 2, 1은 모든 bit에서 `cg::reduce`와 일치했고, 반대 순서는 138382개 행에서 bit가 달라졌다. 커널은 앞의 순서를 쓰므로, graph scan(여전히 `cg::reduce` 사용)과 bit 단위로 비교하는 Mamba1 parity 테스트가 계속 통과한다.
- **CUTLASS를 위한 이름 기반 대체 header.** 번들된 CUTLASS는 디스크의 파일에서 `<cuda_runtime.h>`와 `<mma.h>`를 include한다. 그 이름으로 `nvrtcCreateProgram`에 넘긴 header는 toolkit 자체 header가 include 경로에 있어도 include가 가리키는 대상이 된다. 소스를 바꾸기 전에 NVRTC 13.0에서 `ctypes` probe로 이를 확인했다. 이슈와 다른 세부 사항 두 가지가 있으며, 둘 다 NVRTC 13.0에서 측정했다. NVRTC가 `CUDART_VERSION`을 미리 정의하므로 runtime 대체 header는 그것이 정의되지 않았을 때만 fallback으로 `cuda_runtime_api.h`(재배포 가능)를 include한다. 또한 template이 아닌 CUTLASS 함수 하나가 `bmma_sync`를 호출하므로 `mma.h` 대체 header는 이것도 선언한다. 잘못 쓰면 컴파일 시 실패한다. `nvcuda::wmma::mma_sync`를 호출하는 커널은 `ptxas fatal: Unresolved extern function`으로, `fragment` 선언은 incomplete-type 오류로 멈춘다.
- **2계층 검사.** 정적 계층은 JIT 소스에 쓰인 모든 include와 kernel 및 CUDA backend 소스의 string literal 안 include를 모든 PR에서 검사한다. CUTLASS에서 오는 include는 보지 못한다. NVRTC 계층은 모든 JIT root와 instantiate한 qmm, scatter, slice-update 커널을 allow-list header만 있는 디렉터리로 컴파일해 transitive include를 잡는다. CUDA toolkit이 필요하므로 Linux CUDA release job에서 실행된다. 리뷰에서 단순한 scanner가 놓칠 include 표기가 발견되었고(다른 delimiter의 raw string, 일반 string literal, `#include_next`, ROCm header도 include하는 literal, `.cu` 파일 등), `a22b48825`가 그 빈틈을 막았으며 테스트 스크립트는 그런 표기 여섯 가지를 다룬다.
- **Windows는 보수적으로 유지.** Windows 번들(NVRTC 13.4)은 네 header를 빼지만, NVRTC 계층이 Windows에서 실행된 적이 없으므로 목록에 없는 다른 header 여섯 개는 유지한다.

## 4. 검증

GB10, CUDA 13.0.3과 NVRTC 13.0.88, Linux aarch64, `main`의 `76599fca` 대 branch. 모든 GPU 실행은 `gpu-lock` 아래에서 새 커널 캐시로 수행했다.

- **열린 header(strace, cold cache):** 모든 `new` 실행에서 toolkit header 11개(`cuComplex.h`, `cuda_bf16.h`, `cuda_fp16.h`, `cuda_fp4.h`, `cuda_fp4.hpp`, `cuda_fp6.h`, `cuda_fp6.hpp`, `cuda_fp8.h`, `cuda_fp8.hpp`, `cuda_runtime_api.h`, `vector_types.h`), 모두 allow-list에 있으며 `main`은 21 ~ 26개. 실행은 gather, `gather_axis`, `scatter_axis`, fused elementwise, `qmm_sm80`, `qmm_naive`, Mamba1 scan을 다뤘다. `new` trace에는 실패한 open을 포함해 네 header를 담은 경로가 전혀 나타나지 않는다.
- **출력 동일성:** Qwen3 4B, Gemma 3 4B, Llama 3.1 8B, Falcon Mamba 7B, Jamba Reasoning 3B(greedy)와 Qwen3, BitNet의 seed 고정 sampling에서 생성 텍스트가 `main`과 바이트 단위로 동일하다. 각 arm에서 greedy 실행은 cold cache와 warm cache가 같은 텍스트를 낸다(sampling 경우는 실행하지 않음).
- **커널 테스트:** `mamba1_scan_parity_tests` 7개 통과, graph scan과의 bit 단위 동일성 비교 두 개 포함. 다른 custom kernel 모듈에 대한 204개 테스트가 모든 커널을 새 소스에서 NVRTC로 컴파일한 상태로 통과했다. 14개 `cuda_kernel` 호출 지점 모두 컴파일되고 launch되었다.
- **생성 코드:** `qmm_sm80`, `qmm_naive`, Hopper 전용 `qmm_sm90`(`sm_90a`용으로 컴파일만 하고 실행하지 않음)의 PTX는 바뀌지 않았다. `complex64_t`에 `Log2`를 호출하는 커널도 같은 PTX를 낸다.
- **검사:** `check_nvrtc_headers.py --require-nvrtc`는 번들된 CCCL과 CUTLASS/CuTe, 그리고 allow-list header 23개만으로 `sm_80`, `sm_90a`, `sm_120a`용 38개 root를 컴파일해 통과했고, `--bundle-include`가 release job이 packaging하는 형태의 `include/`를 가리킬 때도 통과했다. `check_nvrtc_headers_test.sh`(18개 case)는 목록에 없는 include가 직접 있을 때, CUTLASS를 통해 들어올 때, 리뷰에서 발견된 여섯 표기로 들어올 때 검사가 실패함을 보인다. `device/gather.cuh`에 `#include <cooperative_groups.h>`를 추가한 임시 트리는 두 계층 모두에서 실패한다.
- **cold start**(`mlxcel generate -n 32`, 교차 실행 7회의 중앙값, 다른 job이 도중에 시작되어 load 1 ~ 45): Qwen3는 `main`의 18.28 s 대비 17.97 s, Jamba는 31.31 s 대비 30.52 s. 범위가 겹치므로 느려지지 않았음은 보이지만 빨라졌다고 할 수는 없다.

## 5. 남은 항목과 위험

- **다른 NVRTC 버전은 검증하지 않았다.** Linux aarch64의 NVRTC 13.0만 실행했다. x86_64 release job과 Windows 번들(NVRTC 13.4)은 같은 소스를 쓴다. NVRTC 계층은 이제 두 Linux CUDA release job에서 실행되지만, 그 단계는 release 시점에 실행되므로 PR 머지 시점에는 실행된 적이 없었다.
- **allow-list header만 있는 상태에서의 제품 실행 없음.** 검사는 모든 JIT root를 그런 방식으로 컴파일한다. 제품 실행은 include 경로에 toolkit 전체가 있었고, strace로 다른 것이 열리지 않았음을 보였다. 그 header만 둔 컨테이너 smoke test는 #3484의 몫이다.
- **device 출력을 비교하지 않음:** `scatter`, `masked_scatter`, `slice_update`(검사가 instantiate하지만 launch하지 않음), `gather_gemm`(launch도 instantiate도 하지 않고 include로만 컴파일). `gather_gemm` 커널이 WMMA를 필요로 한다면 `mma.h` 대체 header 때문에 잘못된 결과를 계산하는 대신 컴파일 시 실패한다.
- **Windows**는 검사가 그곳에서 실행되기 전까지 목록에 없는 header 여섯 개를 계속 번들한다.
- **upstream 파일의 새 overlay.** indexing root와 `unary_ops.cuh`는 이제 upstream MLX와 달라진 overlay다. PR은 이를 다루지 않지만, 해당 upstream 파일을 바꾸는 MLX pin bump가 오면 overlay를 다시 맞춰야 한다.

## 6. 학습 포인트

- JIT에서는 실행 시 header 집합이 배포물의 일부다. 라이선스 검토는 링크되는 것뿐 아니라 NVRTC가 실행 시 읽는 것까지 다뤄야 한다.
- NVRTC는 `#include <name>`을 include 경로보다 먼저 그 이름으로 등록된 header로 resolve하며, 디스크에서 읽은 파일 안의 include에도 그렇게 한다. 덕분에 서드파티 라이브러리를 패치하지 않고 그 transitive 의존성을 대체할 수 있다.
- warp reduction의 결과는 shuffle 단계의 순서에 따라 달라진다. 라이브러리 reduction을 대체할 때는 그 짝짓기를 맞추지 않으면 bit 단위 parity 테스트가 실패한다.
- header 검사에는 두 계층이 필요하다. 정적 scan은 싸고 어디서나 돌지만 transitive include를 놓친다. 제한된 include 디렉터리로 실제 컴파일하면 이를 잡지만 toolkit이 필요하다.
