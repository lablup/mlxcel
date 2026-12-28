# 기술 보고서: PR #4584 - Blackwell FP4 하드웨어 검증 매트릭스

**작성일**: 2026-12-28
**상태**: 부분 완료; GB10 런타임 검증 완료, 네 하드웨어 계열 미검증
**언어**: Bash, Markdown, CSV
**위험도**: 중간

## 요약

PR #4584는 B200/GB200, B300/GB300, Jetson Thor, RTX Blackwell, GB10에서 NVFP4와 MXFP4의 dense, gated MLP, grouped MoE 실행을 다루는 재현 가능한 30개 셀 검증 매트릭스를 게시한다. 한 compute capability에서 얻은 컴파일 또는 실행 결과를 다른 장치의 승인으로 해석하지 않도록 각 셀을 native, composed, fallback, compile-only, untested 중 정확히 하나로 분류한다.

실제 하드웨어 런타임 승인은 GB10/SM121에만 있다. 나머지 대상은 정확한 빌드 및 실행 명령과 함께 미완료 상태로 남는다. 유지보수 가능한 하네스는 미리 빌드된 `mlxcel_core` 라이브러리 테스트 바이너리를 직렬 실행하고, GB10에서만 `gpu-lock`을 적용하며, 물리 compute capability와 바이너리 해시를 기록에 결합하고, 선택적으로 실제 체크포인트의 W4A16/W4A4 쌍 trace를 생성한다.

## 1. 문제 정의

FP4 구현 과정에서 PR #4565, #4569, #4570, #4572, #4573, #4581에 exact-target capability 테스트, 직접 아키텍처 컴파일, SASS 검사, 집중 수치 테스트, 실제 체크포인트 trace가 축적되었다. 그러나 각 기록은 서로 다른 질문에 답한다. SM103 object의 native instruction은 B300에서의 컴파일을 증명하지만 launch 안전성을 증명하지 않고, SM121 launch 성공은 GB10만 증명하며, production W4A16 fallback은 W4A4를 실행하지 않고도 수치상 올바르게 보일 수 있다.

이슈 #4546은 모든 target/operator/format 셀에 실제 kernel, dtype, row coverage, 수치 결과, fallback 이유를 기록하는 하드웨어 독립적 보기를 요구한다. 또한 사용 불가능한 하드웨어를 실행 가능한 명령과 함께 남겨 compile-only와 untested 증거가 일반적인 지원 상태로 합쳐지지 않게 해야 한다.

## 2. 변경 요약

| 영역 | 변경 내용 |
|---|---|
| 증거 매트릭스 | 다섯 하드웨어 계열 × 두 format × 세 operator 계열의 고유한 30개 셀을 추가했다. 각 행은 필수 row 1/8/32/33/512, dtype, 분류, 실제 또는 예상 kernel, 수치 관찰, fallback 이유, 출처를 기록한다. |
| GB10 기록 | 런타임 증거를 driver 580.196.07, CUDA 13.0.88, rustc 1.97.1, CUTLASS 4.4.2, 정확한 source revision, build flag, core test-binary 이름과 SHA-256 hash에 결합했다. 현재 검증 바이너리는 local acceptance revision `8c2f99c9e`, SHA-256 `ef93684b...f07117`을 기록한다. |
| 재현 하네스 | 미리 빌드된 core 라이브러리 테스트 바이너리를 받고 device/expected-capability 불일치를 거부하며, 집중 테스트를 직렬 실행하고, GB10 `gpu-lock` 규칙을 적용하며, checkout 밖에 provenance를 기록하고, raw libtest log를 보존한 채 표시된 trace JSON을 별도로 normalize하며, 일치한 테스트가 0개이거나 실행 trace가 잘못되었거나 명시적 skip 또는 invalid-device-function 증거가 있으면 실패하는 `scripts/fp4_hardware_qualification.sh`를 추가했다. |
| 실제 체크포인트 | NV/MX dense 및 grouped 모델에 선택적 W4A16/W4A4 teacher-forced trace 쌍, trace 검증, 결정 위치 비교를 추가했다. |
| 문서 | benchmark 결과 index와 FP4 실행 가이드에서 매트릭스를 연결하고, 누락된 정확한 routed-row fixture를 미완료 항목으로 기록했다. |

초기 구현은 다섯 파일에 241줄을 추가한다. 이 보고서 쌍은 저장소 보고서 정책에 따라 `TECHNICAL_REPORTS/0.10/` 아래에 별도 커밋된다.

## 3. 기술적 선택과 그 이유

### 서로 배타적인 증거 분류 사용

`native`는 이름이 기록된 W4A4 kernel이 일치하는 하드웨어에서 실행되어야 한다. `composed`는 실제 graph가 unfused activation 전후로 여러 native projection을 실행해야 한다. `fallback`은 의도적인 W4A16 실행과 이유를 기록한다. `compile-only`는 exact target image와, 명시된 경우 SASS 증거를 요구하지만 런타임 승인을 부여하지 않는다. `untested`는 어느 쪽도 부여하지 않는다. 이 분류법은 누락된 작업을 machine-readable하게 만들고 capability fixture가 암묵적으로 하드웨어 주장이 되는 것을 막는다.

### 검증 중 재빌드하지 않고 불변 바이너리 하나 재사용

현재 GB10 검증은 source-tree merge `256bdb5c3`을 기반으로 한 local acceptance merge `8c2f99c9e`의 `mlxcel_core` 라이브러리 테스트 바이너리를 사용한다. SHA-256 hash는 `ef93684b06ed6ea04b6285a77f538ea0129838bd96b3203a4f95cc06fff07117`이며, 이후 실행에서 source identity와 binary identity를 구별할 수 있다. 하네스는 명시적인 binary path를 받아 빌드하지 않으므로 하드웨어 재실행 중 검증 대상 artifact가 바뀌지 않는다.

### 실행을 물리 target에 결합

하네스는 보이는 GPU가 정확히 하나이며 예상 compute capability와 일치할 것을 요구한다. 알 수 없거나 불일치하는 장치는 launch 전에 거부하고 각 테스트를 별도로 실행하며, 장치 이름이 `NVIDIA GB10`일 때만 `gpu-lock`을 적용한다. 이렇게 하면 다른 대상 장비에 무관한 유틸리티 설치를 요구하지 않으면서 GB10 호스트 규칙을 지킬 수 있다. 런타임 case가 통과하려면 nonzero exact-filter match, 명시적 skip 없음, 예상 structured W4A4 실행 trace가 모두 필요하다. fat binary가 여러 image와 forward-compatible PTX를 포함할 수 있지만 의도한 exact FP4 image 선택까지 증명하지는 않기 때문이다.

### 누락 row를 보간하지 않고 보존

Dense NVFP4와 MXFP4는 GB10에서 정확한 1/8/32/33/512 fixture를 갖는다. Routed NVFP4에는 정확한 synthetic 32/33/512 row가 없고, grouped MXFP4에는 정확한 8/32/33/512 routed-pair count가 없다. 더 크거나 인접한 shape의 성공은 기록하되 이 셀을 채우지 않는다. 이후 실행은 누락된 row를 완료하기 전에 fixture부터 확장해야 한다.

## 4. 검증 결과

PR branch에서 CPU-only 검증이 통과했다. Bash 문법, ShellCheck, 정확한 test-filter source inspection, 30개 셀 schema 고유성, 다섯 증거 분류, NVFP4 및 MXFP4 arithmetic golden, `tests.test_fp4_reference` 14개, cross-repository reference, technical-report layout, benchmark raw-log 정책, `git diff --check`를 확인했다. Parser regression은 유효한 gated-MLP 및 routed-MoE JSON이 inline `test ... ... ` prefix 바로 뒤에 오는 실제 GB10 libtest 형식을 사용한다. Normalize 과정은 raw log를 보존하며, 생성된 canonical trace는 검증을 통과한다.

통합된 GB10 증거는 native NVFP4 dense, native routed NVFP4, native MXFP4 dense, composed MXFP4 gated MLP, native grouped MXFP4, production NVFP4 gated fallback을 기록한다. 실제 Qwen3, Gemma 4, MiniCPM-V, GPT-OSS trace는 모두 finite였다. GB10 증거에서 `invalid device function` 또는 `no kernel image is available`은 보고되지 않았다.

수정한 하네스 725677fd2로 #4582와 #4579의 로컬 통합 코어 테스트 바이너리를 GB10에서 `gpu-lock`으로 직렬 실행했다. 9건 모두 건너뛴 항목 없이 통과했다. 연산자 6건은 실험용 NVFP4 게이트 커널 직접 호출을 포함해 실행 기록을 검증했다. 실제 서비스의 게이트 연산은 기존 대체 경로를 유지한다.

## 5. 학습 포인트

하드웨어 지원은 물리 device identity, exact compiled image, linked entry point, 허용되는 shape와 dtype, 안전한 fallback semantics, 관찰된 launch의 결합이다. 컴파일과 SASS는 의도한 instruction family를 검증할 수 있지만 런타임 동작을 검증할 수 없다. 반대로 trace가 요청한 W4A4 대신 W4A16 fallback을 보이면 올바른 출력만으로는 충분하지 않다.

검증 매트릭스는 부정적 정보도 보존해야 한다. 미완료 SM100/103/110/120 셀과 정확한 routed-row 공백은 이후 정책 또는 release 작업이 불완전한 campaign을 완료된 것으로 다루지 못하게 하므로 유용한 결과다.

## 6. 후속 조치

- B200/GB200(SM100), B300/GB300(SM103), Jetson Thor(SM110), RTX Blackwell(SM120)에서 하네스를 실행한 뒤 해당 셀만 실제 하드웨어 증거로 교체한다.
- Routed NVFP4의 row 32, 33, 512와 grouped MXFP4의 routed-pair count 8, 32, 33, 512를 정확히 다루는 fixture를 추가한다.
- 사용 가능한 각 target에서 선택적 실제 체크포인트 arm을 실행하고 실제 trace kernel과 fallback 이유를 보존한다.
- Throughput, quality threshold, automatic-default 결정은 별도의 epic acceptance 작업에 유지한다.

## 7. 참고 자료

- 이슈 #4546 및 상위 epic #4534
- PR #4565: exact FP4 capability dispatch
- PR #4569: dense NVFP4 W4A4
- PR #4570: dense MXFP4 W4A4
- PR #4572: routed NVFP4
- PR #4573: grouped MXFP4
- PR #4581: shared routed FP4 model adapter
- `docs/benchmark_results/fp4-blackwell-qualification-2026-12-28/`
