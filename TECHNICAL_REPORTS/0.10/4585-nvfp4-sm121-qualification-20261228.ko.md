# PR #4585 — NVFP4 SM121 검증 근거

**작성일**: 2026-12-28
**리뷰어**: -
**상태**: 부분 완료; 추가 측정 필요
**언어**: Markdown, CSV
**위험도**: 중간 (향후 고위험 수치 기본값을 판단하는 보고서이지만 runtime 동작은 변경하지 않음)

## 요약

PR #4585는 이슈 #4547을 위해 확보된 NVFP4 품질 근거를 machine-readable 표와 재현 가능한 benchmark 기록으로 정리한다. 현재 근거가 지지하는 보수적 결론은 하나다. 자동 선택은 W4A16으로 유지해야 한다. 정확한 checkpoint revision, decode 및 verification width, 신뢰할 수 있는 model-wide W4A4 reference, downstream 품질, 반복 local/server 성능, memory, graph replay, SM121 이외 hardware가 검증되지 않았으므로 #4547을 완료하지 않는다.

보고서는 서로 혼동해서는 안 되는 세 가지 사실을 분리한다. 요청한 mode, 실제 실행된 operation, 그리고 그 operation의 수치적 영향이다. 현재 production policy는 explicit W4A4 요청에서도 두 static dense checkpoint를 W4A16으로 유지한다. Gemma 4 26B-A4B와 Qwen3 30B-A3B에서는 routed W4A4가 실행되지만, 확보된 width-512 trace에서 decided-position flip이 없는 것은 Qwen arm뿐이다.

## 1. 문제 정의

FP4 epic은 여러 implementation commit에서 품질 trace를 만들었고, 최종 execution policy는 production에서 허용되는 경로를 변경했다. Execution trace 없이 같은 출력을 확인하면 W4A16 fallback을 W4A4 coverage로 잘못 셀 수 있다. 초기 dense-kernel 실험을 현재 동작으로 읽으면 이후 추가된 static-activation guard를 우회하게 된다. 한 번의 forward timing도 반복, dispersion, server metric, memory가 없는데 성능 결과처럼 보일 수 있다.

이슈 #4547은 이번 문서화 작업 중 shared GB10에서 안전하게 실행할 수 있었던 범위보다 넓은 matrix를 요구한다. 따라서 durable artifact는 기존 근거가 증명하는 것과 증명하지 않는 것을 구분하고, 사용할 수 없는 hardware나 생략한 GPU 작업을 pass로 바꾸지 않으면서 실행 가능한 누락 cell을 제공해야 했다.

## 2. 변경 요약

| Artifact | 목적 |
|---|---|
| `docs/benchmark_results/nvfp4-qualification-sm121-2026-12-28.md` | Provenance, 결정, production 및 exploratory 품질 표, high-margin flip 점검, 진단용 timing 관찰, 누락 matrix, 복사 가능한 후속 명령을 기록한다. |
| `docs/benchmark_results/nvfp4-sm121-quality-2026-12-28.csv` | Checkpoint fingerprint, candidate commit, 요청 arm, 실제 execution, kernel, disagreement, logit error, perplexity, non-finite field를 포함한 12개 compact measurement row를 보존한다. |

이 PR은 Rust, CUDA, model loading, dispatch, environment variable, dependency 또는 기본 동작을 변경하지 않는다.

## 3. 기술적 선택과 그 이유

### Production-policy 근거와 kernel-exploration 근거를 분리

현재 static dense 경로는 이후 생성된 production-policy trace로 나타낸다. Gemma 4 31B와 Qwen3 8B는 explicit W4A4에서도 모두 W4A16 fallback을 기록하며 W4A16 reference와 동일하다. 이전 `a461c6a08` row는 exploratory native-kernel 근거로만 보존한다. 이 row는 `nvfp4_cublaslt_block_scaled_prefill` 실행과 수치 영향을 증명하지만 현재 `main`에서 static checkpoint를 허용하지는 않는다.

### 광범위한 자동 승격 거부

| Candidate | Decided flip | Perplexity 변화 | 결정 |
|---|---:|---:|---|
| Gemma 4 31B dense exploration | 88/743 | +82.376% | 거부; 현재 production fallback이 필요하다. |
| Qwen3 8B dense exploration | 1/567 | +0.070% | Fallback 유지; high-margin flip이 하나 있고 현재 허용된 경로가 없다. |
| Gemma 4 26B-A4B routed | 46/630 | +1.540% | Automatic W4A4를 거부한다. |
| Qwen3 30B-A3B routed | 0/568 | +0.101% | 유망하지만 누락 matrix 측정 전까지 explicit-only로 유지한다. |
| Nemotron 3 Nano mixed path | 0/543 | +0.305% | Weight-only auto negative control이며 routed-W4A4 검증은 아니다. |

확보된 모든 automatic arm은 model당 1,024개 전 position에서 explicit W4A16 reference와 일치했고, 비교한 모든 trace의 non-finite 값은 0이었다. 거부된 최대 flip은 Gemma 4 31B에서 14.188 logits, Gemma 4 26B-A4B에서 9.000 logits이므로 near-tie rounding만으로 분류할 수 없다.

### 누락 작업을 실행 가능한 cell로 게시

Benchmark 기록은 512-token context 뒤의 width 1/4/32 teacher-forced trace, config-only weight-only negative control, 32/512/8192 prompt token에서 각각 5회 반복하는 local run, c=1/8/32에서 각각 3회 반복하는 512/128 serving ladder 명령을 제공한다. Campaign 전용 harness를 추가하지 않고 기존 FP4 trace validator, logit comparator, decode benchmark, serving comparator, GB10 GPU lock을 사용한다.

## 4. 검증 결과와 한계

문서 diff는 whitespace check, cross-repository reference 검증, raw benchmark artifact policy를 통과했다. CSV 12개 row는 하나의 22-column schema로 parse되었다. 문서화한 serving ladder는 harness dry-run을 통과했고 예상한 warm-up 및 measured c=1/8/32 client command로 확장되었다.

이 PR에서는 build 또는 GPU command를 실행하지 않았다. Parent CUDA suite가 shared GB10을 사용 중이었다. 기존 품질 근거는 SM121, prefill 없는 독립 width-512 chunk 두 개, TF32 disabled, top-eight logits, local config hash를 포함한다. Graph mode와 checkpoint repository revision은 기록하지 않았다. 한 번 측정한 두 번째 chunk forward time은 명시적으로 진단용이며 승인된 throughput 결과가 아니다.

## 5. 학습 포인트

- 요청한 W4A4 mode는 execution evidence가 아니다. Dispatch trace가 effective mode, operation, kernel, fallback reason을 식별해야 한다.
- Policy integration이 경로를 거부한 이후에도 kernel-quality 실험은 유용할 수 있지만, 현재 production 동작으로 오해하지 않도록 scope를 표시해야 한다.
- 하나의 넓은 prefill shape에서 decided-position flip이 0이어도 decode, verification, serving 또는 model-wide default를 검증하지 못한다.
- 누락된 checkpoint revision과 dispersion은 좋은 결과로부터 복원할 수 있는 세부사항이 아니라 provenance 실패다.

## 6. 후속 조치

- Routed Gemma와 Qwen checkpoint에서 width 1/4/32 paired trace를 실행하고 모든 arm의 execution-trace validation을 보존한다.
- Config-only weight-only automatic negative control과 신뢰할 수 있는 checkpoint-compatible model-wide W4A4 reference를 실행한다.
- 반복 short, 512-token, long-prompt local 성능과 512/128 c=1/8/32 serving을 측정하고 TTFT, TPOT, output throughput, peak memory, OOM, dispersion을 포함한다.
- SM100/103/110/120에서 가능한 cell을 반복하고 사용할 수 없는 hardware는 별도로 분류한다.
- 누락된 품질 및 성능 근거가 검토될 때까지 #4547을 열어 두고 automatic W4A4를 비활성 상태로 유지한다.

## 참고 자료

- [NVFP4 SM121 검증 기록](../../docs/benchmark_results/nvfp4-qualification-sm121-2026-12-28.md)
- [Machine-readable 품질 row](../../docs/benchmark_results/nvfp4-sm121-quality-2026-12-28.csv)
- [FP4 실행 근거 방법](../../docs/fp4-execution.md#repeatable-correctness-and-quality-evidence)
- [PR #4569 dense NVFP4 보고서](4569-nvfp4-dense-w4a4-20261228.ko.md)
- [PR #4572 routed NVFP4 보고서](4572-nvfp4-routed-experts-20261228.ko.md)
- [PR #4576 shared dense policy 보고서](4576-shared-dense-fp4-execution-20261228.ko.md)
- [PR #4581 routed adapter 보고서](4581-routed-fp4-model-adapters-20261228.ko.md)
- 이슈 #4525, #4534, #4547
