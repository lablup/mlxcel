# PR #4583 — GPT-OSS MXFP4 W4A4 적격성 평가

**작성일**: 2026-12-28

**상태**: 부분 완료 — 모델별 기본값 결정은 기록했으나 필수 성능 측정과 최종 120B 통합 셀은 미완료

**언어**: Markdown, 셸 명령

**위험도**: 중간 (양자화 기본값 결정 기록이며 런타임 동작 변경은 없음)

## 요약

PR #4583은 GPT-OSS 20B와 120B의 weight-only W4A16, 자동 정책, 명시적 MXFP4 W4A4를 비교한 기존 GB10 teacher-forced 근거를 기록한다. 두 체크포인트 모두 자동 실행은 W4A16으로 유지한다. 20B 명시적 실행은 코퍼스 perplexity를 16.379% 높였고, 120B는 0.628% 높였지만 최종 공유 어댑터 재실행과 필수 width, context, task accuracy, throughput, latency, memory 행렬이 없다.

이 PR은 기본값을 활성화하지 않으며 이슈 #4548을 닫지 않는다. 정확한 체크포인트 리비전, 소스 출처, 실행 커널, 품질 통계, 누락 셀 상태, GPU lock을 포함한 재현 명령을 공개하여 이후 하드웨어 측정이 기존 trace를 재해석하지 않고 하나의 기록을 확장할 수 있게 한다.

## 1. 문제 정의

GPT-OSS expert weight는 MXFP4이지만 체크포인트 메타데이터는 weight-only이다. weight 태그만으로 activation quantization을 허용할 수 없으므로, 모델별 근거가 품질과 성능을 입증하기 전까지 `auto`는 W4A16을 유지해야 한다. GPT-OSS 20B와 120B는 expert 수와 메모리 요구량도 다르므로 한 크기의 근거로 다른 크기를 승격할 수 없다.

구현 PR은 명시적 W4A4가 affine attention, 8-bit router projection, expert별 bias, 사용자 정의 clamp/alpha SwiGLU를 보존하면서 grouped MXFP4 커널에 도달함을 입증했다. 그러나 이슈 #4548의 반복 serving 행렬은 완료하지 않았다. 기존 trace도 최종 20B 공유 어댑터 근거와 padding 보강 후 리팩터링 전 120B 후보 근거가 섞여 있으므로 출처를 명시적으로 유지해야 한다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| 결정 | 20B와 120B 각각에 대해 `auto`를 W4A16으로 유지한다. 명시적 W4A4는 지원 하드웨어와 shape에서 실험 모드로 남는다. |
| 출처 | 두 Hugging Face 체크포인트 리비전, 로컬 메타데이터 hash, W4A16 baseline commit, 최종 adapter commit, commit 직전의 120B padding-clear working tree, corpus hash, TF32 설정, trace shape를 고정한다. |
| 품질 | top-1 및 decided-position flip, 최대 flip gap, 기준 선택 logit error 분위수, perplexity 변화, non-finite 개수, effective path, kernel을 기록한다. |
| 성능 | 1회성 trace wall time을 해석하지 않고 모든 c=1/8/32 latency, throughput, memory 셀을 미실행으로 표시한다. |
| 재현 | 기존 셀의 정확한 재실행, 512/4096-token chunked context 뒤의 width 1/4/32, serving 반복, B=1 prefill/decode와 peak-memory 수집 명령을 제공한다. |
| 하드웨어 | GB10/SM121만 runtime 검증 대상으로 기록하고 SM100/103, SM110, SM120은 사용 불가로 기록한다. |

## 3. 기술적 선택과 그 이유

### 두 크기 모두 자동 정책을 보수적으로 유지

이슈의 acceptance rule은 weight-only 메타데이터에서 W4A16으로 시작하며 예외에는 명시적인 근거와 승인이 필요하다. 20B perplexity regression은 승격을 거부하기에 충분하다. 120B 변화는 더 작지만 최종 adapter, task accuracy, multi-width fidelity, serving performance, memory 근거가 없으므로 승격을 승인할 수 없다. 이는 체크포인트별 독립 결정이며 family-wide 추론이 아니다.

### 실행 trace와 출력 비교를 독립 근거로 취급

`auto` control은 fallback reason과 함께 W4A16을 보고하며 모든 position에서 baseline과 일치한다. 명시적 W4A4는 `mxfp4_cutlass_grouped_gemm`을 보고한다. logit 일치만으로 W4A4 실행을 증명할 수 없으며, 실행 기록 없이 W4A4를 요청한 사실만으로 coverage로 인정하지 않는다.

### Trace timing을 성능 주장으로 바꾸지 않음

기존 log에는 chunk별 wall time이 있으나 서로 다른 binary와 cache 상태에서 수집했고 반복이나 counterbalance가 없다. 따라서 PR은 값이 없는 상태 행렬을 공개하고 이후 측정에는 기존 serving 및 decode harness를 사용한다.

### 불완전한 최종 통합 출처를 보존

20B W4A4 TSV는 공유 adapter 리팩터링 전후가 byte-identical이다. 기존 120B W4A4 trace는 리팩터링 이전 것이다. 공유 코드를 근거로 최종 120B parity를 추론하지 않고 통합 셀을 미완료로 둔다.

## 4. 품질 근거

모든 행은 동일한 6,262-token corpus의 teacher-forced 1,024 position, top-8 logit, TF32 비활성화, 2.0 logit decided-position threshold를 사용한다.

| 모델 | 후보 | Arm과 kernel | Top-1 flip | Decided flip | 최대 gap | Logit delta p50 / p90 / p99 / max | Perplexity 변화 | Non-finite |
|---|---|---|---:|---:|---:|---|---:|---:|
| 20B | 최종 공유 adapter `3c1e3ac7b` | auto, W4A16 `dequant_grouped_gemm` | 0 / 1,024 | 0 / 439 | 없음 | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 20B | 최종 공유 adapter `3c1e3ac7b` | 명시적 W4A4 `mxfp4_cutlass_grouped_gemm` | 134 / 1,024 | 1 / 439 | 2.312 | 0.500 / 2.250 / 4.875 / 9.250 | +16.379% | 0 / 0 |
| 120B | commit 직전 padding-clear `mxr-cleared` working tree | auto, W4A16 `fp_gather_qmv` | 0 / 1,024 | 0 / 474 | 없음 | 0 / 0 / 0 / 0 | +0.000% | 0 / 0 |
| 120B | commit 직전 padding-clear `mxr-cleared` working tree | 명시적 W4A4 `mxfp4_cutlass_grouped_gemm` | 64 / 1,024 | 1 / 474 | 2.625 | 0.250 / 0.875 / 2.875 / 6.250 | +0.628% | 0 / 0 |

120B binary는 07:27 KST에 full-plane-clear working tree에서 build되었고 해당 변경은 07:34 KST에 `09104bc30`으로 commit되었다. 따라서 이 보고서는 이를 clean commit build라고 주장하지 않는다. 연산 수준 arithmetic tolerance는 독립적으로 정의된 `gamma(K) * sum(abs(a_i * w_i))`에 출력 dtype의 1 ULP를 더한 값이다. PR #4573과 #4581은 expert별 arithmetic oracle, scale 교환 negative control, route validation, bias 순서, SwiGLU 경계 test를 기록했다. 이번 문서 작업에서는 이를 build하거나 재실행하지 않았다.

## 5. 성능 및 호환성

성능 결과를 주장하지 않는다. 기존 근거에서 runtime target은 GB10/SM121뿐이다. pp512/tg128 및 pp4096/tg128에서 serving c=1/8/32, 반복 TTFT, TPOT, output throughput, prefill/decode rate, peak memory는 두 크기와 세 모드 모두 미실행이다. SM100/103, SM110, SM120은 하드웨어를 사용할 수 없는 셀로 남는다.

120B 체크포인트는 기존 teacher-forced trace에서 GB10 host에 적재되었다. 이는 재현 가능한 대용량 correctness 실행을 입증하지만 c=32 capacity나 throughput을 입증하지 않는다. CPU, Metal, ROCm, OpenXLA 동작은 바뀌지 않으며 이 CUDA 적격성 평가 범위 밖이다.

## 6. 학습 포인트

- **Weight format과 activation policy는 별도 계약이다.** MXFP4 체크포인트가 자동 모드에서 W4A16을 올바르게 유지할 수 있다.
- **품질 결과에는 통합 수준의 출처가 필요하다.** 이전 구현의 kernel trace가 최종 model-adapter 재실행을 묵시적으로 대체할 수 없다.
- **Decided-position flip과 perplexity는 서로 다른 질문에 답한다.** 20B는 high-margin decision을 하나만 바꾸지만 corpus likelihood를 크게 악화시킨다.
- **누락 측정도 결과의 일부다.** 명시적인 미실행 행렬은 1회성 trace timing이나 미지원 하드웨어가 우연히 성능 주장으로 바뀌는 것을 막는다.

## 7. 검증 및 변경 통계

기술 보고서를 추가하기 전 PR은 182줄의 benchmark 결정 기록 하나만 추가했으며 production code, test, dependency, environment variable은 변경하지 않았다. 다음 문서 검사를 통과했다.

- `python3 scripts/ci/check_benchmark_raw_logs.py`
- `python3 scripts/ci/check_cross_repo_refs.py`
- `git diff --check`

이번 문서 작업에서는 build, GPU 명령, task evaluation, serving benchmark, memory benchmark를 실행하지 않았다.

## 8. 후속 조치

- 최종 통합 120B W4A16/auto/W4A4 비교를 실행한다.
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
