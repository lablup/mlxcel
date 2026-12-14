# PR #4058 - Nano Omni MTP 재측정과 255/256 원인 기록

**작성일**: 2026-12-15
**리뷰어**: -
**상태**: 부분 완료 (작성 시점에 PR은 열려 있음; #3960을 닫음; 일반 NemotronH arm은 미측정; Metal, ROCm, sm_121 외 CUDA는 실행하지 않음)
**언어**: Markdown
**위험도**: 낮음 (문서만 변경, 코드 변경 없음)

## 요약

#4055에서 burst 중단이 고쳐져, 그 때문에 막혀 있던 #3960의 두 항목을 GB10에서 실행했다. `NemotronHNanoOmniVLM`에서 classic, null, forced, adaptive 서버를 4라운드 교차 측정한 결과, 모든 forced 라운드(23.0~26.3 tok/s)와 모든 adaptive 라운드가 null 범위(13.4~13.6 tok/s)보다 높아서 wrapper arm은 `mtp_verify_batches_weight_reads`에 남긴다. 255/256 위치의 분기는 CUDA one-row decode attention의 동률 판정으로 설명되고, classic 서버만으로도 재현되며, 코드 변경은 없다. `MLXCEL_GEMV_ROWS=0`에서의 hint-v5 live 재프로파일링도 확인했다.

---

## 1. 문제 정의

### 1.1 배경

#3960은 Nemotron-H 계열의 MTP 기본값 재측정과, #3929에 기록된 adaptive 전용 255/256 위치 분기의 원인 설명을 요구했다. 둘 다 기본 경로에서 발견된 서버 중단(#4055에서 수정; `gemm_rows_cp`의 shared memory 요청이 GB10 opt-in 한도를 초과)에 막혀 있었다. 이 PR은 결과를 `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`에 기록한다. 133줄을 추가하고 코드는 바꾸지 않는다.

### 1.2 기존 문제점

- **기본값 미검증**: `mtp_verify_batches_weight_reads`의 `NemotronHNanoOmniVLM` 항목은 중단 수정 전에 측정한 #3929 행에 의존했고, 기본 경로를 다시 실행할 수 없었다.
- **원인 불명 분기**: #3929는 255/256 위치 분기를 adaptive profiling 구간과 연결했다. classic 단독 서버로는 검증되지 않은 귀속이었다.
- **hint v5 live 미확인**: 저장된 verdict 무효화(`verify_batches_weight_reads`가 바뀌면 재프로파일링)는 단위 테스트로만 확인되었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| classic보다 느린 모델에서 MTP 기본값이 켜진 채로 유지 | 높음 | 낮음 (측정 이득 1.7~1.9배) |
| 운영자가 255/256 분기를 MTP 정확성 버그로 해석 | 중간 | 이 기록 이전에는 중간 |
| 일반 `NemotronH`가 추론만으로 기본값 유지 | 낮음 | 현재 상태 |

---

## 2. 기술적 검토 사항

### 2.1 성능 관점

환경: mlxcel `3291f33b0`(#4055 이후 main), `test-fast --features cuda`, CUDA architecture 121(`MLX_CUDA_ARCHITECTURES` 미설정), kernel 7.0.0-1019-nvidia, driver 580.178.04. 모든 서버는 `gpu-lock` 아래에서 한 번에 하나씩 실행했고, 서버마다 별도의 `MLXCEL_CACHE_DIR`를 써서 adaptive 서버가 매번 프로파일링하게 했다. 코드와 prose 프롬프트, 256 토큰, temperature 0, tok/s는 `predicted_per_second`, `--ctx-size` 없음(시작 로그는 `kv_unified=true`이고 KV 예산이 없어 burst가 실행되는 경우이며, 거부 로그는 없었다). arm 순서는 라운드마다 회전했다.

`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, block 4, 라운드 1~4별 tok/s:

| Arm | 코드 | Prose | Burst 라운드 (코드 / prose) |
|---|---|---|---|
| Classic | 13.2, 13.6, 13.5, 13.5 | 13.4, 13.7, 13.5, 13.5 | 없음 |
| Null (classic 재실행) | -, 13.4, 13.4, 13.5 | -, 13.5, 13.6, 13.4 | 없음 |
| Forced | 25.7, 26.3, 25.4, 25.9 | 23.0, 24.4, 24.2, 23.9 | 매 라운드 68 / 74 |
| Adaptive | 26.0, 25.2, 26.0, 26.2 | 24.5, 23.1, 23.4, 24.3 | 69, 68, 68, 68 / 74 |

수락된 draft: 모든 forced 및 settled adaptive 요청에서 코드 204개 중 188개, prose 222개 중 181개. 모든 adaptive 서버는 측정 요청 전에 4개 샘플 후 `settled` / `enable`을 보고했다. 라운드 1 null 서버는 실행 중 측정 스크립트를 수정하는 바람에 잃었고, 라운드 2~4는 완전하다. arm 시작 시점의 host load는 11.8(라운드 1, 무관한 테스트 프로세스와 runner 작업)에서 라운드 3~4의 1.6~4.9로 내려갔다. runner의 WebUI Activity gate는 arm 사이에 GPU lock을 두 번 잡았고 어떤 arm과도 겹치지 않았다.

### 2.2 호환성 관점

- **Breaking change**: 없음, 문서만 변경.
- **측정 범위**: sm_121만. Metal, ROCm, 다른 CUDA architecture는 실행하지 않았다.
- **일반 `NemotronH`**: 이 호스트에는 MTP head를 가진 채 `LoadedModel::NemotronH`로 로드되는 체크포인트가 없어 해당 arm은 미측정이다.

### 2.3 코드 품질 관점

코드와 테스트는 바뀌지 않았다. clippy, fmt, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, `check_technical_reports_layout.py`와 lib 필터 `mtp_policy`, `speculative_burst`, `mtp_block_verify`, `nemotron_h`(test-fast, cuda, `--test-threads=1`)를 실행했다.

---

## 3. 기술적 선택과 그 이유

### 3.1 `NemotronHNanoOmniVLM`을 `mtp_verify_batches_weight_reads`에 유지

**컨텍스트:** 이 arm은 adaptive 정책이 block verify를 weight read를 묶는 것으로 취급할지 정한다.

| 옵션 | 장점 | 단점 |
|------|------|------|
| wrapper arm 제거 | 보수적 | 측정된 모든 행과 모순 |
| **선택: 유지, 코드 변경 없음** | 가장 느린 forced 라운드(23.0)가 가장 빠른 null 라운드(13.6)보다 높고 adaptive 전 라운드도 높음 | 일반 `NemotronH`는 추론에 의존 |

**선택 이유:** 두 프롬프트 모두 범위가 겹치지 않는다. 일반 `NemotronH` arm은 같은 `NemotronHModel` decoder와 plan probe를 실행하므로 검증되지 않은 추론으로 기본값을 유지한다. `mtp.*` 텐서를 가진 일반 pack 체크포인트가 이를 검증할 것이다.

### 3.2 255/256 위치에 대해 코드 변경 없음

**컨텍스트:** #3929는 adaptive 서버가 255/256 위치에서 classic과 갈라지는 것을 기록했다.

profiling 구간 귀속은 성립하지 않았다. 이 트리에서 코드 분기는 생성 토큰 246(프롬프트 22 토큰, 268 keys)에 있다. 텍스트 A는 `**Base case**:`, 텍스트 B는 `**Base case:**`다. 각 행은 `cache_prompt: false`로 코드 프롬프트를 N번 받았다.

| 서버 | 기본 attention | `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|
| Classic, 서버 2대, 각 8요청 | A 9, B 7 (두 서버 첫 요청은 A, 이후 혼재) | B 4 / 4 |
| Forced, 서버 2대, 각 8 | B 16 / 16 | B 4 / 4 |
| Adaptive, 서버 2대, 각 12 | settled: B 16 / 16; profiling: B 7, A 1 | 실행 안 함 |
| sweep 서버별 첫 코드 요청 | classic과 null: A 7 / 7; forced: B 4 / 4; adaptive: B 3, A 1 | |

classic 서버 하나만으로도 같은 요청에서 A와 B가 번갈아 나오므로 burst와 profiling 구간은 필요 조건이 아니다. 기록의 모든 서버를 합치면, 새로 띄운 classic 서버의 첫 요청은 A가 10 / 10이었고, forced와 settled adaptive 요청은 B가 41 / 42(예외는 라운드 1 adaptive 서버, draft 205개 중 187개 수락), profiling 요청은 8 / 9였다. 막혔던 #3960 라운드 1(PR #4035 트리)의 classic 텍스트는 A이므로 텍스트 자체는 바뀌지 않았고, 어느 arm이 어느 텍스트에 떨어지는지가 바뀌었다.

토큰 246은 보고 해상도에서 정확한 동률이다. deterministic classic 서버에서 `n_probs: 5`로 보면 `:**`와 `**:`가 모두 log-probability -1.0이다. prose 분기(생성 토큰 255)는 이 방식으로 조사하지 않았다. deterministic prose 텍스트가 이미 더 앞의 다른 near-tie에서 갈라져 비교할 토큰 255가 없기 때문이다.

`MLXCEL_SDPA_PLAN_DEBUG=1`은 prefill(`q=1x32x128x128`, `causal=1`) 이후 cuDNN으로 라우팅된 모든 attention 호출이 classic 경로와 burst verify 안 모두에서 one-row decode SDPA(`q=1x32x1x128`, `decode=1`)임을 보여준다. 257 keys(`k_extent=512`)부터 plan은 #2128의 stream-K engine `eng8_k40=0_k41=2_k24=2_k38=1_k27=0`을 쓰며, 이 engine의 합산 순서는 호출마다 달라진다. `MLXCEL_SDPA_DETERMINISTIC=1 MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1`(stream-K 배제, cuDNN 유지)은 교대를 멈췄지만(요청 2~8은 B) 첫 요청은 여전히 A였다. decode를 `sdpa_vector`로 옮기는 switch 단독은 둘 다 없앴다.

**선택 이유:** 분기는 256 keys 이후 기본 CUDA one-row decode attention이 정확한 logit 동률을 판정하는 현상이며, Mellum(#2128)에서 이미 기록된 것과 같다. temperature 0 출력은 `MLXCEL_SDPA_DETERMINISTIC=1`에서만 재현된다. stream-K가 전부를 설명하지는 않는다. 새 classic 서버의 첫 요청과 burst가 보통 동률의 반대편에 떨어지는 이유는 분리하지 못했고 후속 후보로 남는다.

**트레이드오프:** 수정이 없으므로 기본 attention에서 temperature 0 출력이 256 keys 이후 요청마다 다를 수 있다. deterministic switch가 문서화된 우회 수단이며 decode 비용이 든다.

### 3.3 hint v5 live 확인

settled adaptive 캐시 디렉터리(라운드 1, batched plan에서 얻은 `enable`)를 두 번 재시작했다. 기본 환경에서는 로그에 `adaptive MTP policy: loaded persisted verdict Enable`이 찍히고 정책은 `settled`를 유지하며 요청은 burst한다(68 rounds). `MLXCEL_GEMV_ROWS=0`에서는 probe가 per-row plan을 증명하고, 로그에 `ignoring persisted verdict Enable ... it was settled with verify_batches_weight_reads=true, now false; re-profiling`이 찍히며, endpoint는 첫 요청 후 샘플 1개와 함께 `profiling`을 보고한다(13.1 tok/s, 구간 중 burst).

---

## 4. 구현 상세

### 4.1 주요 변경

**파일: `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`.** 세 섹션을 추가했다: "Re-measurement after the burst fix (issue #4036)", "Positions 255 and 256", "Hint v5 on a real server". 앞쪽의 profiling 구간 문단에는 그 귀속이 성립하지 않았음을 알리는 상호 참조를 넣었다.

### 4.2 파일

| 파일 | 변경 |
|------|------|
| `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md` | +133줄 |

---

## 5. 학습 포인트

### 5.1 null arm과 classic 단독 반복

arm 순서를 회전하고 classic arm을 null 서버로 반복한 덕에 255/256 분기가 burst에 한정되지 않음이 드러났다. classic 단독 반복이 없었다면 adaptive 전용이라는 해석이 타당해 보였을 것이다.

### 5.2 정확한 동률은 마지막 비트 차이를 증폭한다

temperature 0에서 정확한 logit 동률은 attention 출력의 마지막 비트가 결정한다. 호출마다 reduction 순서가 달라지는 커널(stream-K)이 이를 뒤집을 수 있으므로, classic 단독 서버를 확인하기 전에는 "arm마다 출력이 다르다"가 burst 정확성 버그의 증거가 아니다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 관련성 |
|---------|------|--------|
| `mtp_verify_batches_weight_reads` | block verify가 weight read를 묶는다고 정책에 알리는 모델 매칭 | `NemotronHNanoOmniVLM`에 유지한 arm |
| `MLXCEL_SDPA_DETERMINISTIC` | decode를 `sdpa_vector`로 옮기는 switch | 교대와 첫 요청 편향을 모두 제거 |
| `MLXCEL_SDPA_PLAN_DEBUG` | cuDNN SDPA plan 출력 | 257 keys부터 stream-K engine임을 확인 |
| stream-K engine | 호출마다 합산 순서가 달라지는 #2128의 cuDNN decode engine | 교대의 원인 중 하나 |

### 관련 PR/이슈

- 이슈 #3960: 이 작업.
- PR #4055 (이슈 #4036): 재측정을 막던 burst 중단을 수정.
- #3929: 원래의 행과 profiling 구간 귀속.
- #2128: stream-K decode engine과 Mellum 동률 기록.
- PR #4035: 막혔던 라운드 1의 트리.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 1 |
| 추가 줄 | +133 |
| 삭제 줄 | 0 |
| 추가 테스트 | 0 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 문서 | 1 | 재측정 표, 255/256 기록, hint v5 확인 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `db0efee93` | docs | record the Nano Omni MTP re-measurement and the 255/256 cause |
| `89807f1f1` | docs | scope the 255/256 explanation to what the traces show |

---

## 8. 후속 조치

### 완료 필요

- [ ] `mtp.*` 텐서를 가진 일반 pack 체크포인트가 생기면 일반 `NemotronH` arm을 측정한다.

### 향후 개선 사항

- 새 classic 서버의 첫 요청과 burst가 토큰 246 동률의 반대편에 떨어지는 이유를 분리한다.
- prose 토큰 255는 `n_probs`로 조사하지 않았다.
- Metal, ROCm, 다른 CUDA architecture는 측정하지 않았다.

---

## Verification

GB10(sm_121)에서 sweep 서버 15대, 진단 서버 13대, hint 재시작 2회를 모두 `gpu-lock` 아래에서 실행했다. 실행하지 않음: Metal, ROCm, sm_121 외 CUDA.

### Orchestrator gate

0c45ac6a9(main 965ba17a4 병합)에서 `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, `check_technical_reports_layout.py`가 통과했습니다. 이 PR은 문서 하나만 바꾸므로 main 3291f33b0에서 돌린 라이브러리 필터 결과(mtp_policy 68, speculative_burst 76, mtp_block_verify 10, nemotron_h 118, test-fast, cuda, `--test-threads=1`, gpu-lock)를 그대로 인정합니다. 그 사이 main에는 #4050(서버 tool-call 파싱)만 들어왔고 이 문서와 무관합니다. Metal, ROCm, sm_121 외 CUDA는 실행하지 않았습니다.

---

## 부록

### C. 참고 자료

- `docs/benchmark_results/mtp-batched-verify-gb10-2026-12-13.md`
