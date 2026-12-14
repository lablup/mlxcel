# PR #4015 - fp_qmv 귀속과 cuDNN decode arm 주석 정정

**작성일**: 2026-12-14
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 draft; #3963을 닫음; 주석만 바뀐 `.cpp`의 CUDA 빌드는 orchestrator gate에서 확인)
**언어**: Markdown, C++ (주석만)
**위험도**: 낮음 (문서와 소스 주석 하나; 코드 변경 없음)

## 요약

이후 작업이 반증한 서술 두 가지를 바로잡는다. PR #3911 리포트(en, ko)는 배치 verify의 행 편차를 MLX의 NVFP4 `fp_qmv` 탓으로 돌리고 Nemotron-H의 `in_proj`와 LM head 곱을 NVFP4라고 적었다. PR #3924는 이 projection들이 팩에서 BF16이고, `fp_qmv`는 행 단위로 동일하며, 편차는 dense `matmul`(`M == 1`은 `gemv_single`, `M > 1`은 cuBLASLt)에서 난다는 것을 보였다. 리포트는 이제 이를 서술하고 #3924를 인용하며, #3912를 제기 당시 그대로 인용한 줄은 본문을 유지하고 주석을 덧붙인다. CUDA SDPA overlay의 `sdpa_deterministic_keeps_cudnn_decode` 위 주석은 cuDNN decode arm이 "측정한 모든 곳에서" 느렸다고 더 이상 말하지 않고, 2.8K 키, 32/4/128 op 수준 예외를 포함해 `docs/environment-variables.md`와 일치한다.

---

## 1. 문제 정의

### 1.1 배경

#3911 리포트는 MTP 블록 verify가 GB10에서 classic decode를 넘지 못하는 이유를, 일부 곱이 `M = 1`과 `M = K` 사이에서 행 불변이 아니기 때문이라고 설명했고 그 원인을 NVFP4 `fp_qmv`로 돌렸다. PR #3924(#3912를 닫음)는 이 전제가 틀렸음을 확인하고 대신 dense GEMV 커널을 넣었다. #3911 리포트는 이전 결론을 그대로 담고 있었다.

### 1.2 기존 문제점

- #3911 `.en.md`와 `.ko.md`는 11, 56, 88, 200, 224행에서 `fp_qmv`를 원인으로 지목했고 Nemotron-H의 `in_proj`와 LM head를 NVFP4라고 불렀다.
- PR #3949가 넣은 SDPA 주석은 `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`가 "측정한 모든 곳에서 vector 경로보다 느렸다"고 적었다. op 수준에서는 stream-K를 끈 engine 하나가 32/4/128 shape의 2.8K 키에서 vector 경로를 앞섰고(100 대 148 us, `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`) end-to-end로는 추적하지 않았다. `docs/environment-variables.md`는 이미 고쳐졌지만 주석은 그렇지 않았다.

### 1.3 위험성

#3911 리포트를 읽는 사람은 행 불변 `fp_qmv`를 찾다가 dense `matmul`을 놓칠 수 있고, SDPA 주석을 읽는 사람은 측정된 op 수준 이득을 건너뛸 수 있다. 어느 쪽도 런타임 동작에는 영향이 없다.

---

## 2. 기술적 검토 사항

### 2.1 리포트 정정

두 언어 파일 모두 요약, 하위 연산 조사 문단, 상한 문단, 학습 포인트, 핵심 키워드 행이 dense BF16 `matmul`을 원인으로 적고, `fp_qmv`가 행 단위로 동일하다고 말하며, #3924를 인용한다. 조사 문단은 `in_proj`와 LM head가 BF16이고 NVFP4는 expert뿐이라고 밝힌다. 관련 이슈 항목과 #3912의 필수 후속 조치는 제기 당시 그대로 유지하고, #3924가 `fp_qmv` 전제를 틀렸다고 확인했다는 주석을 덧붙인다.

### 2.2 SDPA 주석

주석은 이제 이 arm이 측정한 모든 셀에서 end-to-end로, 그리고 15.6K 키의 op 수준에서 느렸다고 적고, 2.8K 키 32/4/128의 예외를 100 대 148 us 수치와 end-to-end로 추적하지 않았다는 사실과 함께 명시한다. 수정은 `//` 주석 줄 안에서만 이뤄졌고 주석 밖 토큰은 바뀌지 않았다.

### 2.3 호환성

동작, API, 빌드 입력이 바뀌지 않는다. `.cpp`는 CUDA 빌드에서 컴파일되는 MLX overlay이므로 주석만 바꿔도 안전을 위해 CUDA 컴파일을 확인한다.

---

## 3. 기술적 선택과 그 이유

### 3.1 제기 당시 인용은 유지

관련 PR/이슈 항목과 필수 후속 조치의 #3912 문구는 제기 당시 이슈가 말한 내용이다. 고쳐 쓰면 이력이 가려지므로 유지하고 주석을 단다.

### 3.2 정오표 대신 제자리에서 정정

#3911 리포트는 verify 비용 모델을 찾아보는 문서이므로 주장이 나타난 곳마다 고치고, 초기 버전의 오류는 요약에서 한 번만 밝힌다.

---

## 4. 구현 상세

| 파일 | 변경 |
|------|------|
| `TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.en.md` | 7줄 정정 |
| `TECHNICAL_REPORTS/0.10/3911-mtp-block-verify-gate-20261213.ko.md` | 같은 7줄 정정 |
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp` | `sdpa_deterministic_keeps_cudnn_decode` 위 주석 |

---

## 5. 학습 포인트

### 5.1 커널을 탓하기 전에 weight를 확인한다

#3911의 귀속은 NVFP4 체크포인트가 모든 곳에서 양자화 커널을 쓴다는 가정에 기댔다. 혼합 팩은 일부 projection을 BF16으로 두므로, 실제로 dispatch되는 커널은 로드된 텐서로 확인해야 한다. #3924가 기록한 교훈과 같다.

### 5.2 정정은 모든 사본에 전파해야 한다

한 곳(`docs/environment-variables.md`)에서 고친 결론이 코드 주석과 이전 리포트에는 틀린 채 남아 있었다. 인용된 문구를 grep하는 것이 값싼 점검이다.

---

## 6. 추가 학습 리소스

### 관련 PR/이슈
- 이슈 #3963: 이 작업; PR이 닫음.
- PR #3911: 여기서 정정한 리포트.
- 이슈 #3912와 PR #3924: `fp_qmv` 전제와 그 반증.
- PR #3949: SDPA 주석을 넣고 환경 변수 문서를 고침.

---

## 7. 변경 요약

3개 파일, 20줄 추가, 18줄 삭제 (리포트 쌍은 각 7줄, 주석 블록 하나).

---

## 8. 후속 조치

### 완료 필요
- [ ] Orchestrator gate: 주석만 바뀐 `.cpp`가 컴파일되는지 CUDA 빌드로 확인.

---

## 검증

- `grep -rn "wherever it was measured" src`는 결과가 없다.
- 수정한 파일에 em dash가 없다.
- `cargo fmt --check`, `check_used_by.py`, `check_cross_repo_refs.py`가 통과한다.
- `check_env_var_docs.py`는 이 PR이 건드리지 않는 파일의 `MLXCEL_KV_SCATTER_FP8_ENCODE`와 `MLXCEL_SDPA`에서 실패한다.

### Orchestrator gate

오케스트레이터 게이트 (57ce0b6b9, main 병합 후): `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py`, `check_technical_reports_layout.py`, `cargo fmt --check`가 통과한다. `check_env_var_docs.py`는 main이 PR #4016과 PR #4029에서 두 변수를 고쳐서 이제 통과한다. 수정한 `scaled_dot_product_attention.cpp`는 GB10에서 `cargo build --profile test-fast --features cuda -p mlxcel --lib`로 컴파일했다 (exit 0). 변경은 주석뿐이다.

## 부록

### C. 참고 자료
- `TECHNICAL_REPORTS/0.10/3924-mtp-verify-dense-gemv-rows-20261213.ko.md`
- `docs/environment-variables.md`
- `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`
