# PR #4581 — 공유 routed FP4 모델 어댑터

**날짜**: 2026-12-28

**상태** 구현 및 GB10 검증 완료

**언어**: Rust, Markdown

**위험도**: 높음(공유 양자화 모델 디스패치, 체크포인트 materialization, 라우팅 수치 의미)

## 요약

PR #4581은 PR #4572와 #4573에서 구현한 네이티브 routed FP4 커널을 모델별 전문가 구현에 연결한다. 공유 static NVFP4 3-projection 어댑터와 공유 dynamic grouped MXFP4 projection 어댑터를 추가하고 Gemma 4, GPT-OSS, Qwen3-MoE, Qwen3-VL-MoE, Nemotron-H, limited-SwiGLU 전문가 계열에서 사용한다.

어댑터는 capability를 확인하고 조건이 맞지 않으면 안전하게 기존 경로로 돌아간다. 혼합 format, 부분적이거나 잘못된 활성값 calibration, 미지원 activation 계약, 정확한 target image 부재, 호환되지 않는 shape에서는 각 모델의 기존 W4A16 graph를 유지한다. 새 FP4 기본값을 추가하지 않고 router 양자화를 바꾸지 않으며 모델별 bias, clamp, shared expert, routing normalization, weighted reduction의 순서도 변경하지 않는다.

## 1. 문제

Routed NVFP4와 grouped MXFP4 primitive는 이미 있었지만 모델 연결은 개별 구현으로 나뉘어 있었다. Gemma 4는 자체 NVFP4 binder를 가지고 있었고 GPT-OSS는 grouped MXFP4 eligibility와 shape 검사를 중복했으며 공유 `SwitchGLU` consumer는 네이티브 NVFP4 primitive에 routing weight를 전달할 수 없었다. 특수 전문가 wrapper도 자체 activation을 유지하면서 호환 가능한 projection kernel만 재사용할 공통 방법이 없었다.

Production numbered-expert 로딩도 별도 경계였다. ModelOpt는 각 `experts.{e}.{projection}` plane 옆에 static activation calibration을 저장한다. 기존 Qwen과 pipeline materialization 경로는 weight, block scale, zero point, tensor scale을 stack했지만 `input_scale`은 보존하지 않았다. 따라서 direct fixture에서는 어댑터가 bind되어도 실제 체크포인트 로드 후에는 올바르게 decline할 수밖에 없었다.

## 2. 변경 사항

| 영역 | 변경 |
|---|---|
| Capability registry | Expert-major layout, N 8배수/K 32배수 제약, dynamic MXFP4 activation, 정확한 Blackwell image 선택을 가지는 별도 grouped MXFP4 routed-MoE capability를 추가했다. |
| 공유 NV 어댑터 | 세 개의 호환 `SwitchLinear` plane을 빌리고 static activation calibration을 검증하며 GeGLU-tanh 또는 SwiGLU를 명시적으로 선택하는 `RoutedNvfp4Adapter`를 추가했다. 어댑터가 소유하는 것은 layer activation scale 두 개뿐이다. |
| 공유 MX 어댑터 | Group-32 format, shape, policy, target, bridge 검사를 한곳에 모으고 runtime 오류 시 기존 projection graph로 복귀하는 `Mxfp4ExpertPlane`을 추가했다. |
| Materialization | Numbered expert stacking이 완전한 scalar `input_scale` bank를 expert 순서대로 보존하도록 확장했다. 부분 bank, non-scalar, non-finite, 전부 0인 bank는 정상 W4A16 weight를 무효화하지 않고 제거한다. |
| 공유 consumer | Qwen3 text/VLM decoder는 `SwitchGLU::forward_weighted`를 호출한다. 이 메서드는 routed NVFP4를 먼저 시도하고 조건이 맞지 않으면 기존 expert graph와 f32 weighted sum을 실행한다. |
| 특수 consumer | Gemma 4는 모델별 32배 down-scale headroom과 함께 공유 GeGLU 어댑터를 사용한다. GPT-OSS는 공유 MX projection 주변의 bias와 clamp/alpha SwiGLU를 그대로 유지한다. Nemotron-H와 limited-SwiGLU 계열은 explicit MXFP4가 eligible할 때 공유 projection 어댑터 전에 route를 정렬한다. |
| 명시한 경계 | Nemotron-H의 2-projection ReLU-squared bank는 3-projection fused NV primitive를 사용할 수 없다. Shared expert, latent projection, 그 밖의 custom layout은 기존 graph를 유지한다. |

구현 커밋은 `3c1e3ac7b`이다.

## 3. 기술적 결정

### 모델 activation이 아니라 binding과 projection 로직만 공유

NV primitive는 세 expert plane, routing score, 선언된 fused activation을 받는다. Gemma 4 GeGLU-tanh와 일반 SwiGLU에 적합하므로 공유 어댑터가 의미를 나타내는 selector를 가진다. MX grouped 실행은 projection 하나씩 구현한다. 따라서 GPT-OSS는 per-expert bias와 custom clamp 수식을 유지하고 Nemotron-H와 DeepSeek 계열 wrapper는 호환 projection 사이에서 ReLU-squared 또는 limited SwiGLU를 그대로 유지한다.

### Caller 경계에서 routing과 reduction 보존

기존 계약이 `experts.forward` 뒤 표준 f32 `moe_weighted_sum`인 consumer만 `forward_weighted`를 사용한다. Down projection 전에 score를 곱하거나 custom reduction을 구현하는 계열은 변경하지 않는다. Qwen의 router, top-k normalization, expert ID, score tensor는 그대로 전달한다.

### Expert bank와 함께 calibration materialization

공통 `StackedParts` 묶음이 optional activation calibration을 운반한다. Numbered-expert helper는 누락된 entry를 압축하지 않고 모든 scalar를 읽고 완전한 bank를 검증한 뒤 stack하며 production materializer는 모든 source alias를 제거한다. 유효한 calibration은 `switch_mlp.{projection}.input_scale`에 저장된다. 잘못된 optional calibration은 오해를 부를 partial alias를 남기지 않고 static W4A4 dispatch만 비활성화한다.

### 명시적 정책과 정확한 capability 검사 유지

Grouped MXFP4에서 weight-only expert plane은 계속 `auto`에서 W4A16으로 해석되며 explicit W4A4에서만 선택된다. NVFP4 routed 실행도 기존 global/legacy mode 우선순위를 그대로 따른다. 두 경로 모두 정확히 등록된 device image와 연결된 entry point를 요구한다. 이 PR은 heuristic이나 새 기본값을 추가하지 않는다.

## 4. 검증 결과

로컬 하드웨어는 NVIDIA GB10, compute capability 12.1이었다. 모든 GPU test binary는 `gpu-lock`으로 직렬 실행했다.

- `cargo test --workspace --profile test-fast --lib --features cuda --no-run -j5`가 통과하여 지정된 `mlxcel-9d684ffc1613e966` test binary를 만들었다.
- `fp4` filter 130개 테스트가 통과했다. Production numbered-loader binding 테스트와 의도적으로 일부 activation-scale을 누락한 실제 quantized NVFP4 fallback 비교를 포함한다.
- `gpt_oss` filter 31개, `compressed_tensors` 24개, `generic_expert_stack` 5개 테스트가 통과했다.
- 별도 `mlxcel-core`의 `fp4_capability` filter 12개 테스트가 통과했다. 정확한 grouped MXFP4 target, alignment, non-CUDA 거부, runtime bridge 일치를 포함한다.
- 독립 NVFP4/MXFP4 산술 golden fixture가 통과했다. Scale plane을 바꾼 negative control은 두 format 모두 예상대로 실패했다.
- `make verify-used-by`, `python3 scripts/ci/check_cross_repo_refs.py`, `cargo fmt --all`, `git diff --check`가 통과했다.
- GB10에서 `3c1e3ac7b`로 TF32를 끄고 512토큰씩 두 번 측정했다. 자동 모드는 모델별 1,024개 위치 모두 W4A16 기준과 1순위가 같았다. W4A4를 강제했을 때 격차가 2 이상인 위치의 1순위 변경은 fused_moe_sm12x를 사용한 Gemma 4 26B-A4B에서 46/630, Qwen3 30B-A3B에서 0/568이었다. mxfp4_cutlass_grouped_gemm을 사용한 GPT-OSS 20B는 1/439, W4A16으로 복귀한 Nemotron Nano 30B-A3B는 0/543이었다. 비유한 값은 없었다. CUDA 로드 순서 1건과 QMM 결정성 5건도 통과했다.

집중 regression은 완전/부분 calibration, 혼합 projection format, 미지원 activation fallback, 순서가 바뀐 policy 결정, production numbered materialization, Qwen text/VLM weighted dispatch, grouped MXFP4 capability 선택을 검증한다.

## 5. 성능과 정확성 영향

Eligible explicit-W4A4 routed layer가 이제 실제 모델 경로에서 네이티브 primitive에 도달한다. 공유 MX consumer는 grouped kernel이 eligible하면 narrow decode route도 정렬하며 이는 device-side expert grouping 계약에 필요하다. 여기서는 처리량을 주장하지 않는다. Sorting, activation packing, fused 실행은 더 넓은 FP4 인수 배치에서 측정해야 한다.

정확성은 기존 graph를 fallback으로 유지하여 보호한다. 어댑터는 calibration을 만들어 내거나 partial bank를 재해석하거나 비슷한 architecture image를 조용히 선택하지 않는다. 모델별 activation과 scale 규칙은 integration 지점에 명시적으로 남는다.

## 6. 위험과 후속 작업

- 이 PR의 runtime 테스트는 GB10/SM121에서만 실행했다. 다른 등록 Blackwell image는 pure capability 테스트로 선택을 검증했지만 로컬에서 실행하지 않았다.
- 수치 차이가 있어 자동 모드 확대는 보류한다.
- Grouped MXFP4 어댑터는 의도적으로 `auto` 결정을 바꾸지 않는다. 향후 기본값 변경 전에는 성능과 품질 데이터가 필요하다.
- Custom expert reduction은 weighting 순서가 동등함을 입증한 뒤에만 opt-in해야 한다. 공유 메서드는 모든 `SwitchGLU` 호출 지점을 일괄 대체하지 않는다.
- Nemotron-H NVFP4는 ReLU-squared 2-projection 계약에 맞는 별도 네이티브 capability가 필요하므로 W4A16을 유지한다.

관련 작업: 이슈 #4544, epic #4534, routed NVFP4 PR #4572, grouped MXFP4 PR #4573, 공유 dense 제약 PR #4576, 전체 체크포인트 인수 이슈 #4548.

## 7. 체크리스트

- [x] 공유 routed NVFP4 어댑터 구현
- [x] 공유 grouped MXFP4 projection 어댑터 구현
- [x] Production numbered activation calibration materialization
- [x] Qwen3 text/VLM weighted 경로 연결
- [x] Gemma 4와 GPT-OSS private 중복 제거
- [x] Activation 변경 없이 호환되는 특수 MX 경로 연결
- [x] 미지원/부분 구성에서 fallback 출력 보존
- [x] GB10 빌드, 집중 테스트, 독립 산술 oracle, 저장소 검사 기록
- [x] 실제 체크포인트 teacher-forced trace 기록
- [ ] 더 넓은 처리량과 품질 인수 검증 완료
