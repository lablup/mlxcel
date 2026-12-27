# PR #4565 — 정확한 CUDA FP4 기능 기반 디스패치

2026-12-27 · Rust 및 CUDA C++ · 호환성 위험 높음 · #4537

## 요약

FP4 실행 경로는 이제 실제 물리 장치, 바이너리에 컴파일된 기능별 이미지, 링크된 커널 종류를 함께 판정한다. Dense 및 gated SM100 CUTLASS 커널은 정확한 SM100a, 정확한 SM103a 또는 호환 SM100f family 이미지를 사용한다. Routed grouped 커널은 SM120 또는 SM121의 정확한 이미지에서만 실행한다. 알 수 없거나 일부 조건이 빠진 조합은 커널 실행 전에 안전하게 거부한다.

## 문제와 기술 검토

일반 CUDA cubin이나 forward-compatible PTX 이미지가 있다는 사실은 프로그램을 로드할 수 있다는 뜻이지 FP4 MMA 명령어 집합이 호환된다는 뜻은 아니다. 기존 major 단위 검사는 모든 SM10x 또는 SM12x minor를 허용했고, 기능별 이미지가 없는 경우와 선택적 entry point가 없는 경우를 구분하지 못했다. 프로세스 전역 포인터 및 autotune 캐시에도 물리 장치 구분이 없었다.

새 레지스트리는 format, activation scheme, operation, dtype, layout, alignment, workspace, capture 요구사항을 공개한다. 물리 장치를 열거할 때 CUDA attribute를 한 번 읽고, projection 디스패치는 MLX의 현재 장치 인덱스와 캐시된 정보만 읽는다. Weight-scale 및 tuning 캐시 키에는 장치와 커널 variant를 추가했다.

## 설계와 구현

- Rust 기능 레이어는 `fp4_policy`의 format, activation, operation 타입을 재사용한다. 검증된 장치 기능은 공용 resolver가 사용하는 policy capability로 변환할 수 있다.
- Plain `100`은 일반 target을 유지하고 FP4 translation unit에만 정확한 SM100a 이미지를 추가한다. 이 방식은 CUDA 12.8 경로를 보존하고 무관한 CUDA object를 변경하지 않는다. CUDA 12.9 이상에서는 `100f`를 명시적으로 요청해 호환 family 이미지를 만들 수 있다. Plain `100`과 real `100f`를 함께 요청하면 compute_100 PTX는 유지하되 충돌하는 일반 real 이미지는 생략한다.
- SM100f는 호환되는 compute capability 10.0, 10.3 및 이후 10.x 장치가 공유한다. SM100a는 10.0 전용이다. 고정된 CUTLASS 설정은 SM103a에서도 MXF4/NVF4 MMA 템플릿을 활성화하므로 정확한 10.3 대안으로 등록했다.
- 정확한 CUTLASS FP4 이미지가 없어도 독립적인 cuBLASLt dequantized NVFP4/MXFP8 fallback은 SM10x에서 계속 사용할 수 있다.
- MLX `nvfp4_quantize.cuh` 오버레이는 호출부가 family target을 허용하는 위치에서 `__CUDA_ARCH_FAMILY_SPECIFIC__`도 허용한다. 이를 통해 SM100f 컴파일에서 fast converter 정의가 사라지는 오류를 해결했다.

## 검증과 한계

합성 기능 테스트 8건이 통과했다. CC 9.0, 10.0, 10.3, 11.0, 12.0, 12.1, 이후 target, non-CUDA, 이미지 및 symbol 누락, 다중 장치, 미지원 경로에서 커널을 실행하지 않는 경우를 포함한다. 단일 architecture 및 대표 fat GB10 런타임 실행은 선택한 테스트 9건을 모두 통과했다. Fat probe는 장치 `0:12.1`, 컴파일 target mask `0xe5`, symbol mask `0x7`, dense 및 gated 사용 불가, grouped SM121 사용 가능을 보고했고, fused grouped 커널도 입력을 양자화하는 reference와 일치했다. 수정된 dense 및 grouped host object는 CUDA 13.0.88과 고정 CUTLASS v4.4.2에서 컴파일됐다.

실제 `100f-real` 설정으로 `fp_qmv.cu`를 컴파일한 결과 FP4 UTCOMMA 명령어 56개가 생성됐다. 단일 CTA 24개와 2-CTA 32개다. 별도의 실제 `103a-real` 컴파일에서도 변경하지 않은 커널이 같은 24/32 분포를 생성했다. 두 결과 모두 컴파일 전용 근거다. B200 또는 B300 런타임 실행을 검증했다고 주장하지 않는다.

Configure-only 검사는 `100;100a`, `100;100f`, family를 명시한 목록 `100f-real;103a-real;121a-real`, 축소 목록 `121`을 다뤘다. 대표 `100;103;121` fat 빌드는 성공했고, `cuobjdump`는 `fp_qmv.cu.o`에서 SM100, SM100a, SM103, SM103a, SM121, SM121a의 서로 다른 real 이미지 6개를 확인했다. SM100a와 SM103a 이미지에는 각각 UTCOMMA 명령어 56개가 있다. 따라서 일반 이미지와 정확한 FP4 이미지는 SM100 family 중복 오류 없이 공존하며, dense 및 gated 기능에는 정확한 이미지만 등록된다. 이는 컴파일 및 GB10 디스패치 결과이며 B200 또는 B300 런타임 결과를 주장하지 않는다. 체크포인트 수치 및 logit trace 검증은 #4538 범위다.

## 학습 포인트

CUDA의 `a` suffix는 특정 architecture 전용이고 CUDA 12.9의 `f` suffix는 호환 architecture family를 정의한다. 기능 호환성은 일반 코드 로드 가능성과 분리해 표현해야 한다. Compile definition을 build manifest로 사용할 때는 각 object를 실제로 생성한 CUTLASS gate와 교차 검증해야 한다.

## 변경 요약과 후속 작업

Rust 및 C++ 기능 레지스트리, bridge mask, 정확한 디스패치 gate, 장치별 cache key, CUDA family target 구성, 테스트, FP4 실행 문서를 추가했다. 새 dependency나 환경 변수는 없다.

Draft를 ready 상태로 바꾸기 전에 추가로 사용할 수 있는 각 하드웨어 family에서 기능 probe를 실행해야 한다. B200 및 B300 실행 결과가 생기기 전까지 SM100a, SM100f, SM103a 결과는 컴파일 전용으로 표기한다. [FP4 실행 문서](../../docs/fp4-execution.md), #4534, #4536, #4538을 참고한다.
