# PR #4583 — GPT-OSS MXFP4 W4A4 적격성 평가

**작성일**: 2026-12-28

**상태**: 부분 완료 — 최종 20B/120B 통합 재실행과 모델별 기본값 결정은 기록했으나 필수 width, task, 성능 셀은 미완료

**언어**: Markdown, 셸 명령

**위험도**: 중간 (양자화 기본값 결정 기록이며 런타임 동작 변경은 없음)

## 요약

PR #4583은 GPT-OSS 20B와 120B의 weight-only W4A16, 자동 정책, 명시적 MXFP4 W4A4를 비교한 기존 GB10 teacher-forced 근거를 기록한다. 두 체크포인트 모두 자동 실행은 W4A16으로 유지한다. 20B 명시적 실행은 코퍼스 perplexity를 16.379% 높였고, 120B는 0.628% 높였다. 최종 공유 adapter와 offset-cache를 포함한 binary가 네 개의 이전 TSV를 모두 byte-identical하게 재현했지만, 필수 width, context, task accuracy, throughput, latency, memory 행렬은 여전히 없다.

이 PR은 기본값을 활성화하지 않으며 이슈 #4548을 닫지 않는다. 정확한 체크포인트 리비전, 소스 출처, 실행 커널, 품질 통계, 누락 셀 상태, GPU lock을 포함한 재현 명령을 공개하여 이후 하드웨어 측정이 기존 trace를 재해석하지 않고 하나의 기록을 확장할 수 있게 한다.

## 1. 문제 정의

GPT-OSS expert weight는 MXFP4이지만 체크포인트 메타데이터는 weight-only이다. weight 태그만으로 activation quantization을 허용할 수 없으므로, 모델별 근거가 품질과 성능을 입증하기 전까지 `auto`는 W4A16을 유지해야 한다. GPT-OSS 20B와 120B는 expert 수와 메모리 요구량도 다르므로 한 크기의 근거로 다른 크기를 승격할 수 없다.

구현 PR은 명시적 W4A4가 affine attention, 8-bit router projection, expert별 bias, 사용자 정의 clamp/alpha SwiGLU를 보존하면서 grouped MXFP4 커널에 도달함을 입증했다. 그러나 이슈 #4548의 반복 serving 행렬은 완료하지 않았다. 최종 재실행은 두 크기 모두 공유 adapter와 view/offset-aware FP4 scale cache 이후를 다룬다. 관련 없는 Qwen4-only merge를 GPT-OSS 코드로 오해하지 않도록 정확한 runtime 및 local-merge 출처를 유지한다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| 결정 | 20B와 120B 각각에 대해 `auto`를 W4A16으로 유지한다. 명시적 W4A4는 지원 하드웨어와 shape에서 실험 모드로 남는다. |
| 출처 | 두 Hugging Face 체크포인트 리비전, 로컬 메타데이터 hash, W4A16 baseline, 최종 adapter, offset-cache runtime commit, local merge, corpus hash, TF32 설정, binary hash, trace shape를 고정한다. |
| 품질 | top-1 및 decided-position flip, 최대 flip gap, 기준 선택 logit error 분위수, perplexity 변화, non-finite 개수, effective path, kernel을 기록한다. |
| 성능 | 1회성 trace wall time을 해석하지 않고 모든 c=1/8/32 latency, throughput, memory 셀을 미실행으로 표시한다. |
| 재현 | 기존 셀의 정확한 재실행, 512/4096-token chunked context 뒤의 width 1/4/32, serving 반복, B=1 prefill/decode와 peak-memory 수집 명령을 제공한다. 기존 각 arm은 512-position chunk 두 개를 순차 실행한 하나의 invocation이다. |
| 하드웨어 | GB10/SM121만 runtime 검증 대상으로 기록하고 SM100/103, SM110, SM120은 사용 불가로 기록한다. |

## 3. 기술적 선택과 그 이유

### 두 크기 모두 자동 정책을 보수적으로 유지

이슈의 acceptance rule은 weight-only 메타데이터에서 W4A16으로 시작하며 예외에는 명시적인 근거와 승인이 필요하다. 20B perplexity regression은 승격을 거부하기에 충분하다. 120B 변화는 더 작고 최종 adapter와 offset-cache runtime에서 재현되었지만 task accuracy, multi-width fidelity, serving performance, memory 근거가 없으므로 승격을 승인할 수 없다. 이는 체크포인트별 독립 결정이며 family-wide 추론이 아니다.

### 실행 trace와 출력 비교를 독립 근거로 취급

`auto` control은 fallback reason과 함께 W4A16을 보고하며 모든 position에서 baseline과 일치한다. 명시적 W4A4는 `mxfp4_cutlass_grouped_gemm`을 보고한다. logit 일치만으로 W4A4 실행을 증명할 수 없으며, 실행 기록 없이 W4A4를 요청한 사실만으로 coverage로 인정하지 않는다.

### Trace timing을 성능 주장으로 바꾸지 않음

기존 log에는 chunk별 wall time이 있으나 반복이나 counterbalance가 없고, 이전 수집과 최종 수집도 서로 다른 binary와 cache 상태에 걸쳐 있다. 최종 same-binary 값도 실행 근거이지 성능 실험이 아니다. 따라서 PR은 값이 없는 상태 행렬을 공개하고 이후 측정에는 기존 serving 및 decode harness를 사용한다.

### 완료된 최종 통합 출처를 고정

`cache4545` binary는 local merge `a94c24de3`에서 build되었다. GPT-OSS runtime은 PR #4582 commit `85274365c`이며 추가된 #4579 diff는 Qwen4 assertion과 comment만 바꾼다. 20B TSV 두 개는 이전 `adapt4544` pair와 byte-identical하고, 120B TSV 두 개는 이전 `mxr-cleared` pair와 byte-identical하다. `.compare` 보고서도 일치한다. 이는 logit identity를 throughput 주장으로 바꾸지 않으면서 최종 통합 출처의 공백을 닫는다.

## 4. 품질 근거

모든 행은 동일한 6,262-token corpus의 teacher-forced 1,024 position, top-8 logit, TF32 비활성화, 2.0 logit decided-position threshold를 사용한다.

| 모델 | 후보 | Arm과 kernel | Top-1 flip | Decided flip | 최대 gap | Logit delta p50 / p90 / p99 / max | Perplexity 변화 | Non-finite |
|---|---|---|---:|---:|---:|---|---:|---:|
| 20B | `cache4545`, GPT-OSS runtime `85274365c` | auto, W4A16 `dequant_grouped_gemm` | 0 / 1,024 | 0 / 439 | 없음 | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 20B | `cache4545`, GPT-OSS runtime `85274365c` | 명시적 W4A4 `mxfp4_cutlass_grouped_gemm` | 134 / 1,024 | 1 / 439 | 2.312 | 0.500 / 2.250 / 4.875 / 9.250 | +16.379% | 0 / 0 |
| 120B | `cache4545`, GPT-OSS runtime `85274365c` | auto, W4A16 `fp_gather_qmv` | 0 / 1,024 | 0 / 474 | 없음 | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 120B | `cache4545`, GPT-OSS runtime `85274365c` | 명시적 W4A4 `mxfp4_cutlass_grouped_gemm` | 64 / 1,024 | 1 / 474 | 2.625 | 0.250 / 0.875 / 2.875 / 6.250 | +0.628% | 0 / 0 |

test-fast `cache4545` binary의 SHA-256은 `03c82a7e63ab4ab66e68a60167c11e154d36060cae8d31fe098af0bfe7d6a43e`이다. `/tmp/mlx-fp4-plan-4525/routed.sh`가 fixed corpus와 TF32 비활성화 설정으로 각 model/mode arm을 `gpu-lock` 아래 한 번 실행했으며, 각 invocation은 512-position chunk 두 개를 순차 출력했다. 연산 수준 arithmetic tolerance는 독립적으로 정의된 `gamma(K) * sum(abs(a_i * w_i))`에 출력 dtype의 1 ULP를 더한 값이다. PR #4573과 #4581은 expert별 arithmetic oracle, scale 교환 negative control, route validation, bias 순서, SwiGLU 경계 test를 기록했다.

## 5. 성능 및 호환성

성능 결과를 주장하지 않는다. 기존 근거에서 runtime target은 GB10/SM121뿐이다. pp512/tg128 및 pp4096/tg128에서 serving c=1/8/32, 반복 TTFT, TPOT, output throughput, prefill/decode rate, peak memory는 두 크기와 세 모드 모두 미실행이다. SM100/103, SM110, SM120은 하드웨어를 사용할 수 없는 셀로 남는다.

120B 체크포인트는 기존 teacher-forced trace에서 GB10 host에 적재되었다. 이는 재현 가능한 대용량 correctness 실행을 입증하지만 c=32 capacity나 throughput을 입증하지 않는다. CPU, Metal, ROCm, OpenXLA 동작은 바뀌지 않으며 이 CUDA 적격성 평가 범위 밖이다.

## 6. 학습 포인트

- **Weight format과 activation policy는 별도 계약이다.** MXFP4 체크포인트가 자동 모드에서 W4A16을 올바르게 유지할 수 있다.
- **품질 결과에는 통합 수준의 출처가 필요하다.** 최종 재실행은 이전 120B 공백을 해소하고 GPT-OSS runtime code를 관련 없는 local-merge 변경과 분리한다.
- **Decided-position flip과 perplexity는 서로 다른 질문에 답한다.** 20B는 high-margin decision을 하나만 바꾸지만 corpus likelihood를 크게 악화시킨다.
- **누락 측정도 결과의 일부다.** 명시적인 미실행 행렬은 1회성 trace timing이나 미지원 하드웨어가 우연히 성능 주장으로 바뀌는 것을 막는다.

## 7. 검증 및 변경 통계

기술 보고서를 추가하기 전 PR은 182줄의 benchmark 결정 기록 하나만 추가했으며 production code, test, dependency, environment variable은 변경하지 않았다. 다음 문서 검사를 통과했다.

- `python3 scripts/ci/check_benchmark_raw_logs.py`
- `python3 scripts/ci/check_cross_repo_refs.py`
- `git diff --check`

문서 업데이트 자체는 build나 GPU 명령을 실행하지 않았다. 새 TSV 네 개와 새 `.compare` 파일 네 개가 이전 artifact와 byte-identical함을 검증했다. Task evaluation, serving benchmark, memory benchmark, width ladder, 추가 하드웨어 실행은 여전히 미실행이다.

## 8. 후속 조치

- 512-token chunked prefill을 사용하여 512 및 4,096-token context 뒤에서 width 1, 4, 32를 실제 kernel 검증과 함께 실행한다.
- 어느 arm도 평가하기 전에 task suite, dataset revision, prompt 설정, seed, 모델별 accuracy threshold를 사전 선언한다.
- 두 체크포인트와 모든 모드에서 c=1/8/32 serving 3회 반복과 B=1 prefill/decode 및 peak-memory 수집을 실행한다.
- 누락 셀을 측정하거나 명시적으로 면제할 때까지 이슈 #4548을 열어 두고, 이 PR을 근거로 자동 기본값을 승격하지 않는다.

## 참고 자료

- [상세 benchmark 결정 기록](../../docs/benchmark_results/gpt-oss-mxfp4-qualification-gb10-2026-12-28.md)
- [FP4 실행 및 근거 계약](../../docs/fp4-execution.md)
- [Benchmark 방법론](../../docs/benchmarks.md#judging-a-change-that-moves-the-numbers)
- [Grouped MXFP4 GPT-OSS 구현 보고서](4573-grouped-mxfp4-gpt-oss-20261228.ko.md)
- [공유 routed-adapter 보고서](4581-routed-fp4-model-adapters-20261228.ko.md)
- Epic #4534 및 issue #4548
