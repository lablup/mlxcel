# PR #4577 — FP4 compressed metadata 경계

**작성일**: 2026-12-28
**상태**: 완료
**언어**: Rust, Markdown
**위험도**: 높음 (로더 metadata가 dense projection의 dynamic activation quantization 허용 여부를 결정함)

## 요약

PR #4576의 dense FP4 annotation이 merge 후 두 regression을 드러냈다. FP4가 아닌 format을 명시한 compressed-tensors config를 group size만으로 FP4로 추론했고, numerical twin test는 compressed-tensors 쪽에만 있는 dynamic activation disposition을 weight-only ModelOpt fixture에도 잘못 요구했다. 이 follow-up은 format 경계를 복구하고 서로 다른 activation 계약을 보존하며, 지원되는 FP4 format의 malformed 선언은 fail-closed 상태로 유지한다.

## 1. 문제 정의

Dense annotation은 이제 최종 checkpoint config를 모두 파싱한다. Compressed-tensors는 integer, mixed, FP8, FP4 format에 같은 `config_groups` 구조를 사용하므로 group size 16만으로 NVFP4를 증명할 수 없다. 명시적인 `pack-quantized` group을 FP4로 파싱하면 무관한 로더 경로가 바뀐다. `nvfp4-pack-quantized`가 8-bit weight를 선언하면 관련 없는 format으로 무시할 것이 아니라 malformed FP4로 다뤄야 한다.

Parity fixture는 두 producer의 동일한 packed weight byte를 비교한다. Compressed-tensors config는 dynamic FP4 activation을 선언하지만 원래 ModelOpt config에는 `input_activations`가 없으므로 올바른 상태는 weight-only다. Numerical equivalence가 같은 activation policy를 의미하지 않는다.

## 2. 기술적 선택과 그 이유

| 선택 | 이유 |
|---|---|
| Compressed-tensors group에 명시적인 FP4 format hint 요구 | Group-size 추론이 integer 또는 mixed container를 가져가지 않으면서 mixed export 내부의 per-group FP4 format은 유지한다. |
| Container가 지원되는 FP4 format을 선언하면 malformed weight를 거절 | 잘못된 필수 FP4 metadata를 조용히 fallback하지 않고 contextual load error로 유지한다. |
| Activation metadata 파싱 중에만 weight format 상속 | 유효한 축약 activation entry는 올바르게 해석하고 static 또는 dynamic NV/MX mismatch는 incompatible 상태로 보존한다. |
| Numerical twin test에서 producer별 disposition 검증 | Output parity를 약화하지 않으면서 원래 ModelOpt weight-only와 compressed dynamic coverage를 모두 보존한다. |

## 3. 구현 상세

`Fp4CheckpointMetadata::parse_vendor`가 block size를 보기 전에 compressed-tensors container format을 구분한다. `activation_scheme`은 확정된 weight format을 상속 hint로 받고, 충돌하는 activation format은 projection을 incompatible로 표시하기 위해서만 복구한다. Production-loader regression은 producer별 expected disposition을 전달하면서 같은 tensor scale의 output byte equality를 계속 요구한다.

## 4. 검증

| 검사 | 결과 |
|---|---|
| `CARGO_TARGET_DIR=/tmp/target-4541`, `MLX_CUDA_ARCHITECTURES=121`, test-fast profile, CUDA feature의 narrow library build | 통과. 기존 native warning만 발생. |
| FP4 metadata test | Non-FP4 container, malformed FP4 weight, static/dynamic format mismatch를 포함해 13/13 통과. |
| Compressed-tensors / ModelOpt numerical twin | `gpu-lock`, 단일 test thread에서 통과. Dynamic과 WeightOnly disposition을 구분하면서 output은 일치. |
| Non-FP4 및 malformed compressed 선언 | `gpu-lock`, 단일 test thread에서 통과. 무관한 format은 그대로 로드하고 malformed 지원 FP4는 contextual error 반환. |
| PR #4572와 상위 통합 | NVIDIA GB10에서 targeted test 139/139 통과. |
| Formatting 및 whitespace | `cargo fmt --all`, `git diff --check` 통과. |

Broad workspace suite, release build, CPU/Metal runtime test, 실제 checkpoint inference는 실행하지 않았다. Kernel, arithmetic, environment variable, automatic FP4 default는 바꾸지 않는다.

## 5. 학습 포인트

- 같은 schema 구조가 format 선언을 의미하지 않는다. Shape 기반 세부 정보보다 container discriminator를 먼저 해석해야 한다.
- 두 fixture가 동일한 numerical weight를 만들더라도 weight encoding과 activation execution은 별도의 계약이다.
- 충돌 metadata의 복구는 policy에 incompatible 상태가 계속 보일 때만 안전하다.

## 6. 변경 요약

| 항목 | 값 |
|---|---|
| 변경한 production/test file | 3 |
| Report 전 변경 라인 | +137 / -33 |
| 구현 commit | `c64206ddc` — `fix(fp4): classify compressed metadata before dense annotation` |
| 관련 작업 | PR #4576, issue #4541, epic #4534, integration PR #4572 |

## 7. 후속 조치

- PR #4577은 review와 hosted check를 위해 draft 상태로 유지하고 이 구현 run에서 merge하지 않는다.
- Default mode qualification은 epic #4534 acceptance task에서만 계속한다.

## 참고 자료

- [FP4 실행 가이드](../../docs/fp4-execution.md)
- [PR #4576 보고서](4576-shared-dense-fp4-execution-20261228.ko.md)
