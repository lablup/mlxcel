# PR #4655 — Windows에서도 동작하는 CUDA QMV 전술 조회

2026-12-31 · [풀 리퀘스트](https://github.com/lablup/mlxcel/pull/4655) · [이슈 #4066](https://github.com/lablup/mlxcel/issues/4066)

## 원인과 수정

Windows CUDA 두 아키텍처에서 nvcc의 호스트 컴파일러인 MSVC가 `qmv.cu`의 GNU 약한 심벌 선언을 해석하지 못했다. 이를 일반 함수 선언으로 바꾸면 libmlx를 단독으로 사용할 때도 mlxcel 전술 테이블을 링크해야 한다.

오버레이에 C++17 인라인 함수 포인터를 두고 널로 초기화했다. CUDA 브리지는 전술 설정 함수를 정의하는 번역 단위에서 시작 시 조회 함수를 등록한다. 따라서 정적 라이브러리에서 설정 함수를 링크할 때 등록 코드도 포함된다. libmlx 단독 사용 시에는 내장 규칙으로 레이아웃을 정한다. 환경 변수의 우선순위와 커널 연산은 그대로다.

서빙 튜너가 SIGTERM을 보내고 기다리는 부분도 Unix로 한정했다. Windows에서는 Rust 표준 라이브러리로 자식 프로세스를 종료하고 회수한다.

## 검증

Linux에서 GCC와 Clang으로 `make verify-cuda-runtime-dir`를 통과했다. 새 테스트는 브리지 없이 콜백을 링크하는 경우와 실제 전술 구현을 담은 정적 라이브러리를 연결하는 경우를 검사한다. 별도 호스트 실험에서 `qmv.cu`의 레이아웃 선택 함수를 컴파일했다. N = 256, K = 2560에서 기본값은 162였고 테이블에 82를 등록하면 82를 선택했다. 환경 변수로 지정한 42가 우선했고, 잘못된 값 555를 등록하면 162로 복귀했다.

호스트 검증 범위는 조회와 선택 코드까지다. 전체 바이너리는 [Windows 빌드 전용 실행](https://github.com/lablup/mlxcel/actions/runs/52928921971)에서 검증한다. 이 ROCm 호스트에서는 Linux sm_100 레이아웃 테스트와 CUDA 결정성 테스트를 실행할 수 없었다.

## Windows 툴킷 경로

첫 arm64 빌드는 MLX CMake 단계를 완료한 뒤 Rust 브리지가 `/usr/local/cuda`에서 `cuda.h`를 찾다가 중단됐다. 워크플로는 `CUDA_PATH`만 설정한다. 이제 브리지는 nvcc를 선택할 때 사용한 Windows 툴킷 경로에서 헤더를 찾는다. `CUDNN_PATH`를 따로 설정해도 이 경로는 유지된다. Windows CUDA 경로 테스트 7개가 통과했다. [두 번째 빌드 전용 실행](https://github.com/lablup/mlxcel/actions/runs/52935698156)에 헤더 경로 수정을 포함했다.

## SM100 그룹 MXFP4

두 번째 실행에서 arm64 CUDA와 x64 ROCm이 통과했다. x64 CUDA 대상은 SM100도 컴파일하며 첫 실행에서는 이 경로의 `mxfp4_grouped.cu`에서 실패했다. CUTLASS 4.4.2의 [SM100 빌더](https://github.com/NVIDIA/cutlass/blob/da5e086dab31d63815acafdac9a9c5893b1c69e2/include/cutlass/gemm/collective/builders/sm100_blockscaled_umma_builder.inl#L242)는 스케줄을 기준으로 포인터 배열 처리 방식을 선택한다. 자동 스케줄은 일반 텐서 생성자에 스트라이드 포인터를 전달했다. SM100 메인 루프와 에필로그에 단일 SM 포인터 배열용 스케줄을 명시했다. SM120의 자동 스케줄, 타일 크기, 원소 타입과 빌드 대상은 유지했다.

Linux에서 nvcc 13.4.92와 저장소에 고정된 CUTLASS 헤더로 컴파일 실험을 진행했다. 오버레이에서 그룹 연산 빌더, 테이블 설정과 인자 구성 코드를 추출해 CUTLASS 장치 커널을 인스턴스화했다. 수정 전 SM100은 Windows와 같은 `tensor_impl.hpp:412`의 정적 단언에서 실패했다. 수정 후에는 `sm_100a`와 `sm_120a`에서 BF16과 FP16 출력이 모두 컴파일됐다. 이 실험은 컴파일까지만 검증한다. [세 번째 Windows 빌드](https://github.com/lablup/mlxcel/actions/runs/52953138430)에 스케줄 수정을 포함했다.

세 번째 x64 CUDA 빌드에서는 그룹 커널이 컴파일됐지만 추가 실행 파일을 링크할 때 디스크 공간이 부족했다. 시스템과 러너 작업 드라이브 중 여유 공간이 더 큰 쪽을 선택하고 패키지에 포함하는 `mlxcel`과 `mlxcel-server`만 빌드하도록 변경했다. ba20efb58의 [검증 실행](https://github.com/lablup/mlxcel/actions/runs/52982812274)에서 x64 CUDA, arm64 CUDA, x64 ROCm이 모두 통과했다. 릴리스는 배포하지 않았다.
