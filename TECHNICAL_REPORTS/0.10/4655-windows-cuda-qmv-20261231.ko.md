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
