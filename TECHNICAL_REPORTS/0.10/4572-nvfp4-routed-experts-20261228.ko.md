# PR #4572 — Blackwell 전반의 routed NVFP4

2026-12-28 · Rust 및 CUDA C++ · 수치 및 호환성 위험 높음 · #4542

## 요약

Opt-in routed NVFP4 expert primitive이 이제 정확한 SM100a(B200), SM103a(B300), SM110a, SM120a, SM121a CUDA 이미지를 지원한다. SM100, SM103, SM110은 하나의 CUTLASS Sm100 grouped-kernel 정의를 공유하고, SM120과 SM121은 기존 Sm120 정의를 유지한다. 이 경로는 계속 기본값으로 비활성화되며 SM100f, generic 이미지, 알 수 없는 compute-capability minor에서 호환성을 추론하지 않는다.

## 문제와 기술 검토

기존 fused 경로는 routing, row grouping, activation packing, scale tiling, activation, weighted combination이 아키텍처와 무관한데도 SM12x 커널 정의에 결합되어 있었다. Compute-capability major만으로 경로를 확장하면 안전하지 않다. Blackwell family 이미지와 architecture 이미지는 호환성 규칙이 다르고, symbol이 link되었다는 사실만으로 현재 장치에 맞는 native target이 있다고 볼 수 없기 때문이다.

Grouped projection에는 균등한 top-k 구성 하나보다 강한 oracle도 필요하다. Row 수는 내부 pair 경계를 넘을 수 있고, 어떤 expert는 row를 받지 않거나 같은 row에서 중복 선택될 수 있으며, gate/up/down plane은 서로 독립적인 global scale을 가질 수 있다. GeGLU와 SwiGLU consumer 모두 각 activation 계약을 보존해야 한다. Review 중 checkpoint sanitizer가 expert `input_scale` metadata를 SM12x enum에서만 유지하는 문제도 확인했다. 이제 새 exact backend에서도 routed 실행을 실제로 선택했으면 해당 metadata를 유지한다.

## 설계와 구현

- 공용 CUDA source가 아키텍처 중립적인 route 구성, activation quantization, scale tiling, grouped projection 준비, activation, weighted combination을 담당한다. Exact build와 device capability 검사가 성공한 뒤에만 명시적인 CUTLASS Sm100 또는 Sm120 grouped GEMM type을 선택한다.
- CMake는 plain SM100, SM103, SM110, SM120, SM121 요청에 대해 routed translation unit에만 정확한 `a` 이미지를 추가한다. Capability bit는 각 exact 이미지별로 분리하며 SM100f는 grouped 경로를 허용하지 않는다.
- SM100a, SM103a, SM110a는 동일한 Sm100 pointer-array NVFP4 커널 정의를 재사용한다. SM120a와 SM121a는 Sm120 커널과 두 tactic을 유지한다. 공개 fused-op signature는 바꾸지 않았다.
- Rust selector는 SM100x, SM110, SM12x backend를 구분해 보고하며 공용 grouped symbol과 정확한 target bit를 함께 요구한다. 지원하지 않는 10.x, 11.x, 12.x minor는 기존 expert 경로를 유지한다.
- Reference fixture는 모든 expert plane을 독립적으로 quantize하고 pair count 63, 64, 65, top-k 1과 8, 중복·빈·불균등 expert route, GeGLU와 SwiGLU activation을 검사한다.
- Gemma 4는 #4493에서 측정한 down-scale headroom을 model-local 값으로 유지한다. 이를 일반 routed-expert 기본값으로 승격하지 않았으며 자동 FP4 policy도 변경하지 않았다.

## 검증과 한계

NVIDIA GB10(SM121), CUDA 13.0.88에서 허용된 좁은 범위의 `mlxcel-core` CUDA test binary를 architecture 121로 컴파일했다. 필수 GPU lock과 단일 test thread 아래에서 route-boundary oracle, 엄격한 kernel 방식 quantization reference, #4493 out-of-range headroom regression, expert projection을 실행하지 않는 실제 linked-build runtime capability probe가 통과했다. Exact-target capability 테스트도 통과했다.

생성된 compile command에서 architecture 이미지, target 정의, output, dependency flag만 바꾸어 최종 공용 CUDA source를 SM100a, SM103a, SM110a용으로 직접 컴파일했다. 독립적인 `cuobjdump --dump-sass` 검사에서 각 object마다 native block-scaled `UTCOMMA` 명령 8개를 확인했다. 처음 관찰한 형식은 SM100a의 `UTCOMMA.4X`, SM103a의 `UTCOMMA.BLOCK16`, SM110a의 `UTCOMMA.4X`였다.

SM100a, SM103a, SM110a 하드웨어를 사용할 수 없었으므로 직접 컴파일과 SASS 증거는 SM10/SM11의 runtime 정확성 또는 성능을 주장하지 않는다. 이 작업 단위에서는 실제 checkpoint teacher-forced logit trace를 실행하지 않았고 parent epic이 이를 검증한다. Root crate의 Gemma 및 switch-layer 테스트, broad suite, release build, Clippy, 다른 CUDA target 실행도 수행하지 않았다. Runtime 테스트는 SM121에서만 했다.

## 학습 포인트

Exact-image capability는 symbol linkage 및 device identity와 독립적으로 추적해야 한다. Cubin의 native 명령은 의도한 architecture별 source가 컴파일되었음을 증명하지만 launch 동작과 성능은 일치하는 실제 하드웨어에서만 검증할 수 있다. Route 구성과 수치 policy를 공유하고 grouped GEMM type만 격리하면 이 경계를 명확히 검토할 수 있다.

## 변경 요약과 후속 작업

이 PR은 정확한 SM100a, SM103a, SM110a routed 등록, 공용 Sm100 grouped NVFP4 projection, exact capability resolution, 일반화한 수치 fixture, sanitizer metadata 유지, SASS 증거, attribution, 문서를 추가한다. SM120/SM121 경로, flag-off fallback, #4493 동작, 모든 자동 기본값은 보존한다.

Epic acceptance batch는 자동 enablement를 검토하거나 hardware 성능을 주장하기 전에 실제 checkpoint teacher-forced trace를 실행하고 B200 및 B300에서 grouped 경로를 실행해야 한다. SM110 runtime acceptance 역시 일치하는 하드웨어를 사용할 수 있을 때까지 미검증 상태다.

GB10에서 e2bfe7149의 Gemma 4 26B-A4B IT NVFP4를 실행했다. abc520dab의 README를 입력하고 TF32를 끈 상태로 512개 위치씩 두 번 상위 8개 로짓을 기록했다. 자동 모드는 W4A16을 실행했고 e8b07ca23과 비교해 최상위 토큰 1,024개가 모두 일치했다. 강제 W4A4는 513행에서 `fused_moe_sm12x`를 실행했다. 최상위 토큰은 전체 1,024개 중 237개, 기준 로짓 격차가 2 이상인 630개 중 46개에서 바뀌었다. 바뀐 위치의 최대 격차는 9.0이었다. 두 실행 모두 비유한 값은 없었다. 강제 모드 출력은 46714de31과 바이트 단위로 일치했다. 품질 검증 전까지 자동 모드는 유지한다.
