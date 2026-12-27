# PR #4576 — 공유 dense FP4 실행 통합

**작성일**: 2026-12-28
**상태**: 완료 (구현, GB10 집중 검증, 상위 epic의 실제 체크포인트 승인 완료)
**언어**: Rust, CUDA C++, Markdown, Python
**위험도**: 높음 (양자화 정책과 fused 경로 라우팅이 logits를 바꾸거나 호환되지 않는 커널을 선택할 수 있음)

## 요약

공유 `UnifiedLinear`, tied quantized head, fused QKV, Gemma 4 gated MLP 경로가 체크포인트 로더가 정규화한 FP4 activation 계약을 사용한다. Dynamic과 weight-only projection은 기존 정책이 명시적으로 요청한 경우에만 W4A4를 사용할 수 있다. Static, excluded, incompatible, 선언 충돌, active-adapter projection은 W4A16을 유지한다. GB10의 automatic mode도 W4A16을 유지하며 이 PR은 기본값을 승격하지 않는다.

MoE routing-score projection도 작은 router logit 변화가 discrete expert selection을 바꿀 수 있으므로 dense activation quantization에서 제외한다. 로더는 OLMoE `.switch_mlp`를 포함한 stacked expert bank를 routed FP4 통합 경로에 그대로 맡긴다.

W4A16 guard는 singleton batch 축을 추가해 NVFP4와 MXFP4 dynamic selector가 activation packing 전에 거절하도록 한다. CUDA vector와 matrix 입력은 모든 W4A4 admission이 거절된 뒤에만 zero-copy 2차원 view를 복구해 일반 W4A16 qmv, qmm, dequant-GEMM 선택을 유지한다. 실제 batched 입력은 지원되는 batched composition을 그대로 사용한다. Host copy, device synchronization, f32 sentinel multiply, 보관된 dequantized weight를 추가하지 않았다.

## 1. 문제 정의

로더는 FP4 metadata를 정규화했지만 production dense 실행 그래프의 모든 공유 linear와 fused helper가 그 정보를 보존하지 않았다. 따라서 forced 또는 legacy W4A4 요청이 static calibration, module exclusion, incompatible activation metadata를 선언한 projection까지 동적으로 양자화할 수 있었다. Fused Gemma 4 MLP, per-layer-input, Phi3 QKV 경로는 packed weight를 직접 빌려 shared guard를 우회할 수 있었다. Gemma 4와 Qwen 3.5 tensor-parallel 로더도 marker annotation 전에 반환해 plane을 legacy disposition으로 남겼다.

직접 SM11/SM12 static gated cuBLASLt primitive는 production fallback으로 사용할 수 없었다. Algorithm availability가 Rust 수준에서 오류를 반환할 수 있는 시점보다 늦은 lazy evaluation 중에 결정되기 때문이다. Heuristic이 없으면 안전하게 W4A16으로 돌아가는 대신 primitive 경계를 넘어 오류가 발생한다.

## 2. 기술적 검토 사항

### 정확성과 보안

- Activation format mismatch와 static/dynamic 선언 충돌은 incompatible 상태로 보존한다. 이를 override 가능한 weight-only 상태로 축소하지 않는다.
- Reserved scalar marker는 최종 sanitization과 namespace remapping 후, tensor-parallel sharding 전에 부착한다. Routed expert prefix는 routed 실행에 맡기고 router와 score projection에는 명시적인 excluded disposition을 부여한다.
- Projection에 W4A16 guard가 필요하거나 runtime LoRA가 활성화되면 fused helper는 packed access를 거절한다. Composable 경로는 기존 scale과 bias 순서를 유지한다.
- ModelOpt NVFP4 `global_scale`은 QMM 외부에 유지하고 출력 dtype으로 다시 cast한다. MXFP4에는 네 번째 global-scale 입력을 전달하거나 합성하지 않는다.

### 성능과 호환성

- Guard는 CUDA build에서만 활성화된다. CPU, Metal, ROCm 동작은 바뀌지 않는다.
- Vector와 matrix guard는 W4A4 admission 뒤 shared-buffer view를 통해 표준 W4A16 dispatch를 복구한다. Rank 3 이상 입력은 batch 의미를 유지한다.
- Trace assertion은 NVFP4뿐 아니라 상위 32비트로 이동한 MXFP4 site mask도 검사해 두 dynamic selector가 모두 실행되지 않았음을 증명한다.
- 보수적인 fused accessor는 row-independent 상태를 유지한다. 명시적 policy flag를 전달할 수 없는 fused launcher는 다른 row decomposition으로 안전성을 추론하지 않고 fallback한다.

## 3. 기술적 선택과 그 이유

| 선택 | 고려한 대안 | 이유와 trade-off |
|---|---|---|
| Packed weight에 명시적 dense FP4 disposition 보존 | Forward 중 metadata 재해석, format 이름으로 추론 | Loader 사실이 namespace transform 후에도 유지되고 fail closed가 가능하다. 추가 field는 metadata일 뿐이다. |
| Blocked W4A4에 singleton-batch preflight 사용 | f32 multiply sentinel, dequantize/cache, 직접 static gated kernel | QMM이 지원하는 layout이며 lazy zero-copy reshape만 사용한다. Numeric promotion 없이 두 selector가 거절한다. |
| 2-D activation에서 CUDA W4A4 admission 후 singleton 제거 | 모든 guarded call을 batched로 유지, public per-op flag 추가 | 새 API와 batched semantics 변경 없이 기존 W4A16 fast path를 복구한다. Data-dependent 검사가 필요 없다. |
| 호환되지 않는 fused path 거절 | 모든 fused ABI에 policy parameter 추가 | Composition은 느릴 수 있지만 정확하다. ABI 확장은 전용 parity와 성능 증거 후에 수행할 수 있다. |
| Automatic mode 유지 | GB10에서 dense W4A4 기본 승격 | 이전 forced-mode trace가 모델별로 큰 divergence를 보였으므로 기본 승격은 #4549가 담당한다. |

## 4. 구현 상세

로더는 각 dense FP4 projection에 `weight_only`, `dynamic`, `static`, `excluded`, `incompatible` 중 하나만 기록한다. `Fp4Projection.compatible`은 metadata merge 중 선언 충돌을 보존한다. Text, VLM, tied embedding, tensor-parallel 경로는 packed plane과 함께 marker를 복사하거나 shard한다. OLMoE `.mlp.gate` 같은 terminal MoE router/score projection은 excluded로 표시하고, stacked `.experts`, `.switch_glu`, `.switch_mlp` plane에는 dense marker를 붙이지 않는다.

Forward 시 row-aware 정책은 global FP4 요청, legacy NV rollout switch, projection disposition, active adapter 상태를 결합한다. Blocked call은 2차원 packed weight와 scale을 `[1, N, K]`로 reshape한다. CUDA dynamic W4A4 admission은 이 rank를 보고 거절한다. Vector 또는 matrix activation이면 evaluator가 2차원 shared-buffer view를 만든 뒤 W4A16 dispatch를 계속하고, 고차원 activation은 batched 상태를 유지한다. 기존 NV tensor scale과 linear bias는 이전과 같은 순서로 guarded QMM 뒤에 적용된다.

Gemma 4는 지원되는 경우 전용 static primitive를 먼저 시도한다. Generic compiled MLP와 per-layer-input helper는 guarded packed access가 가능한 경우에만 실행된다. Phi3 SuScaledRoPE도 같은 guarded accessor를 사용한다. 서로 다른 Q/K/V disposition은 하나의 정책으로 concatenate하지 않고 split 상태를 유지한다.

## 5. 학습 포인트

- Weight encoding과 activation execution은 독립적인 계약이다. `nvfp4` 또는 `mxfp4` 이름만으로 W4A4를 허용할 수 없다.
- Algorithm discovery가 evaluation 중 일어나면 lazy primitive는 recoverable fallback을 약속할 수 없다.
- 모든 accelerated selector가 allocation이나 activation packing 전에 rank를 검증할 때만 shape sentinel을 안전한 preflight로 사용할 수 있다.
- MXFP4 trace mask는 format별로 shift된다. 하위 비트만 검사하는 negative control은 selector가 실행되지 않았다고 잘못 보고할 수 있다.

## 6. 검증

| 검사 | 결과 |
|---|---|
| CUDA no-run build, `CARGO_TARGET_DIR=/tmp/target-4541 MLX_CUDA_ARCHITECTURES=121 cargo test --profile test-fast --lib --features cuda --no-run -j4` | NVIDIA GB10 / SM121에서 통과. 기존 native C++ warning만 발생. |
| Exact locked regression, `dense_fp4_w4a16_fallback_preserves_rank_scale_and_dispatch` | NVFP4와 MXFP4의 vector, matrix, `[1, ...]` 입력에서 `--test-threads=1`로 통과. 출력 rank와 bf16 dtype 유지. |
| Dispatch negative control | Forced W4A4에서 W4A16 `fp_qmv` trace 발생. NVFP4와 shifted MXFP4 W4A4 site mask는 0 유지. Auto도 W4A16 유지. |
| NV global-scale 순서 | 집중 fixture에서 기존 external scale 순서와 bit-equal. |
| FP4 policy test | 7개 통과. |
| FP4 metadata test | 10개 통과. |
| Production loader marker test | Dynamic/excluded MXFP4, static compressed-tensors NVFP4, W4A16 NVFP4 case 통과. |
| OLMoE router/expert loader regression | `gpu-lock`에서 통과. Dense `q_proj`는 weight-only eligible 상태를 유지하고 `.mlp.gate`는 excluded/W4A16으로 로드되며 `.switch_mlp`에는 dense marker가 없음을 확인. |
| Environment verifier | `make verify-env-var-docs`와 직접 Python verifier 통과. Python test 15개 통과. |
| Formatting과 whitespace | `cargo fmt --all`, `git diff --check` 통과. |

상위 epic 승인은 README commit `abc520dab`의 방법으로 512-token teacher-forced trace 두 개, top-8 capture, TF32 비활성화 조건에서 수행했다. Gemma 4 31B와 Qwen3 8B static NVFP4 체크포인트는 auto와 forced-W4A4 mode에서 모두 W4A16 `qmm_sm80`을 선택했고 baseline 대비 top-1 차이는 각각 0/1,024였다. MiniCPM-V 4.6 MXFP4 auto도 0/1,024였다. Forced native MXFP4 CUTLASS 경로는 전체 216/1,024가 달랐고 baseline gap이 2 이상인 477개 위치 중 17개가 달랐으며 최대 decided-position flip gap은 7.75였다. 모든 trace의 non-finite 값은 0이었다.

이 측정은 정책 경계를 확인한다. Static 선언과 GB10 automatic mode는 W4A16을 유지하고, 명시적으로 허용된 MXFP4 activation quantization은 native production kernel에 도달해 수치를 바꾼다. Broad workspace suite, release build, CPU/Metal runtime test는 수행했다고 주장하지 않는다.

## 7. 변경 요약

| 항목 | 값 |
|---|---|
| 이 보고서 전 production/test 변경 파일 | 15 |
| 이 보고서 전 변경 라인 | +1,238 / -195 |
| 주요 구현 commit | `2525e81e1` — `feat: integrate dense FP4 execution policy` |
| Review/performance commit | `14530bd94` — `perf: restore W4A16 dispatch after FP4 guard` |
| Router 안전성 commit | `8fd1f536b` — `fix: keep FP4 routers on W4A16` |

변경 사항은 loader annotation, fail-closed metadata, dense 실행 정책, fused/tensor-parallel propagation, CUDA W4A16 preflight 복구, test, environment documentation, 실행 가이드를 포함한다. Dependency와 production environment variable을 추가하지 않는다.

## 8. 후속 조치

- Availability를 lazy error boundary 없이 preflight할 수 있을 때까지 SM11/SM12 direct static gated cuBLASLt를 production-disabled 상태로 유지한다.
- 기록된 divergence threshold를 기준으로 #4549에서만 기본 admission을 평가한다.
- Routed NVFP4와 grouped MXFP4 expert는 각각 #4542와 #4543이 담당한다.

## 참고 자료

- [FP4 실행 및 검증 가이드](../../docs/fp4-execution.md)
- [환경 변수 문서](../../docs/environment-variables.md)
- [PR #4569 NVFP4 보고서](4569-nvfp4-dense-w4a4-20261228.ko.md)
- [PR #4570 MXFP4 보고서](4570-mxfp4-dense-w4a4-20261228.ko.md)
