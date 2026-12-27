# PR #4567 — 로딩 과정에서 FP4 메타데이터 보존

**작성일**: 2026-12-28
**상태**: 부분 완료 (구현 및 CUDA 컴파일 완료, 집중 런타임 테스트와 실제 체크포인트 검증 대기)
**언어**: Rust, Markdown
**위험도**: 중간 (로더 메타데이터가 정적 활성화 보정을 허용하지만 기존 실행 게이트는 변경하지 않음)

## 요약

로더가 ModelOpt, compressed-tensors, MLX 설정 형식의 FP4 가중치 및 활성화 선언을 정규화하고, 유효한 정적 NVFP4 활성화 스케일을 repack과 expert stacking 이후까지 전달한다. 필수 가중치 메타데이터는 엄격히 검증하고, 선택 사항인 활성화 보정이 없거나 잘못된 경우에는 가중치를 무효화하지 않고 W4A16으로 폴백한다. 이 PR은 A4 커널을 기본으로 활성화하지 않는다.

## 1. 문제 정의

FP4 체크포인트 정보는 루트와 `text_config`, 그룹 규칙, 모듈별 override, 제외 목록, 생성된 MLX quantization map에 분산되어 있었다. 기존 로더는 repack과 expert stacking 중 활성화 보정을 버렸기 때문에 이후 실행 정책이 보정된 정적 NVFP4 projection과 dynamic 또는 weight-only projection을 구분할 수 없었다. 모든 sidecar를 같은 방식으로 다루는 것도 안전하지 않았다. 잘못된 가중치 스케일은 packed tensor 자체를 사용할 수 없게 하지만, 잘못된 활성화 보정은 W4A16 경로를 유지해야 한다.

주요 위험은 namespace 변환 누락, 일부 expert sidecar가 없을 때 router index가 밀리는 문제, expert scalar마다 발생하는 device synchronization, GPT-OSS MXFP4 또는 명시적 W4A16 체크포인트가 실수로 A4 경로에 들어가는 문제였다.

## 2. 변경 요약

| 영역 | 변경 사항 |
|---|---|
| 메타데이터 | 루트/text 선언, vendor group, 모듈별 override, 제외 규칙, regex/prefix target, 원본/변환 namespace를 projection 정보로 정규화했다. |
| 우선순위 | 가장 구체적인 모듈 규칙이 우선한다. 가중치 형식 충돌은 로드 오류로 처리하고 활성화 선언 충돌은 weight-only로 닫힌다. 생성된 MLX 가중치 메타데이터가 더 풍부한 vendor 활성화 선언을 지우지 않는다. |
| 보정값 | 유한한 정적 NVFP4 scalar 보정만 유지하고 compressed-tensors convention을 역수로 변환하며 expert 순서를 flat f32 bank로 보존한다. 일부 누락, 음수, 비유한 값, 전부 0인 bank는 제거한다. |
| 가중치 검증 | native plane을 바인딩하기 전에 packed weight shape/dtype, block scale shape/dtype/value 범위, 유한한 양수 tensor scale을 검사한다. block scale의 0은 허용한다. |
| Expert stacking | router slot을 압축하지 않고 공용 경로와 DeepSeek V3, Mistral 4, PhiMoE 전용 경로에서 `input_scale`을 전달한다. |
| 문서와 테스트 | 메타데이터 계약을 문서화하고 충돌, 제외, 혼합 형식, dynamic/weight-only, 잘못된 스케일, expert 순서 fixture를 추가했다. |

구현 커밋 `28d86b5e1`은 11개 파일을 변경했다(+1,393/-140).

## 3. 기술적 선택과 그 이유

### 커널 선택 없이 정보만 전달

메타데이터 계층은 projection 정보만 반환한다. 실제 device를 결정하기 전에 정적 보정을 보존할 수 있지만, 기존 dense/routed mode와 capability 검사가 유일한 A4 진입점으로 남는다. 따라서 switch를 설정하지 않으면 기존 W4A16 동작을 유지한다. weight-only 선언도 명시적 legacy/global W4A4 요청은 계속 따르므로 PR #4559의 우선순위 규칙을 보존한다.

### 필수 가중치 유효성과 선택적 보정 가용성 분리

잘못된 packed weight나 weight scale은 올바른 matmul에 사용할 수 없으므로 로드 오류다. 활성화 보정은 선택 사항이므로 사용할 수 없는 sidecar만 제거하고 유효한 W4A16 weight bank는 로드한다. Dynamic scheme은 정적 scale을 만들지 않으며 MXFP4는 weight-only로 유지한다.

### 검증 작업량 제한

큰 MoE에서 모든 finite/range mask를 동시에 materialize하지 않도록 가중치 스케일 reduction을 32개 check 단위로 평가한다. Expert input-scale bank는 한 번 concatenate하고 한 번만 host로 전송하여 scalar마다 eval/item을 호출하던 경로를 제거했다. Host에는 작은 보정 vector만 materialize한다.

## 4. 학습 포인트

- Quantization 메타데이터에는 저장된 가중치 인코딩과 활성화 실행 방식이라는 독립적인 두 계약이 있다. 형식 이름 하나만으로 둘을 추론하면 안 된다.
- 선택적 expert 메타데이터도 router slot 순서를 지켜야 한다. 누락된 expert를 건너뛰고 뒤 항목을 압축하면 잘못된 expert에 보정값이 연결된다.
- 커널 진입 결정을 별도의 명시적 단계로 유지하면 기본 동작을 바꾸지 않고도 이후 실행에 필요한 정보를 로더가 보존할 수 있다.

## 5. 검증 및 후속 조치

NVIDIA GB10 CUDA 환경에서 `cargo check --lib --tests --features cuda -j 4`가 통과했다. Format, diff whitespace, cross-repository reference, technical-report layout 검사도 통과했다.

이 worktree에서는 집중 CUDA 런타임 filter를 완료하지 못했다. Debug test link는 MLX/CUTLASS object에서 AArch64 `R_AARCH64_CALL26` relocation overflow가 발생했고, test-fast 재시도는 sandbox가 warm native target을 multi-architecture build로 재설정하는 것을 확인한 즉시 중단했다. Epic acceptance run에서 warm target으로 metadata, scale validation, expert order, compressed-tensors, W4A16 regression 집중 테스트를 실행해야 한다. 실제 Gemma 4 ModelOpt 및 GPT-OSS 체크포인트 로드, load-order 비교, logit trace도 대기 중이다.

관련 작업: 이슈 #4536, epic #4534, 정책 PR #4559, device/capability 이슈 #4537.
