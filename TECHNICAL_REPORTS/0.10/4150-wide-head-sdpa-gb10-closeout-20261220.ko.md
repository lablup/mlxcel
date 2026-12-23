# 기술 보고서: PR #4150 - wide-head SDPA f32 폴백 기록과 GB10에서의 #3824 종결

**작성일**: 2026-12-20
**상태**: 완료 (closes #3824, sm_90과 sm_120은 #4151에서 후속)
**언어**: Markdown
**위험도**: 낮음 (문서만 변경, dispatch, 커널, 테스트 변경 없음)

## 요약

#3824는 sm_100 이외의 CUDA 장치에서 head dim 128을 넘는 prefill attention이 score를 bf16으로 반올림하지 않도록 요구했다. PR #3890 (2026-12-13 머지, "Part of #3824")이 이미 main에 이를 넣었다. head dim 256과 512의 bf16 multi-row prefill에 대한 GB10 (sm_121) cuDNN 게이트, 모든 CUDA 장치에서 head dim 128을 넘는 f16/bf16 multi-row attention의 f32 비융합 폴백, 환경 변수 문서 행, 조건 없이 도는 정밀도 테스트가 그것이다. 이 PR은 빠져 있던 overlay 기록과 이슈가 요구한 GB10 근거를 더하고, 측정하지 못한 장치는 #4151로 넘긴다.

## 1. 변경 내용

`src/lib/mlxcelverse/overlays/cuda/README.md`는 `fast.cpp`를 norm 정밀도 패치로만 설명했다. 이제 wide-head SDPA f32 폴백도 적어서, overlay를 rebase하는 pin 업데이트가 이를 유지하게 한다.

## 2. 근거 (GB10, driver 580.178.04, cuDNN 9.27, `MLX_ENABLE_TF32=0`)

- `wide_head_dim_prefill_attention_matches_the_f32_reference_at_unit_scale`은 cuDNN 사용, `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0`, `MLXCEL_SDPA_DETERMINISTIC=1`에서 모두 통과한다. 최대 bf16 RMS는 9.73e-4로 경계 2.5e-3 안이다.
- 폭 1 decode를 기준으로 한 teacher-forced trace (512 위치, decided는 기준 gap이 1 이상인 위치):

| 모델 | arm | decided 차이 | perplexity |
|---|---|---|---|
| gemma-4-e4b-it-4bit | cuDNN (기본) | 0/362 | +0.18% |
| gemma-4-e4b-it-4bit | f32 폴백 | 0/362 | +0.48% |
| gemma-4-12b-it-4bit | cuDNN (기본) | 0/356 | +0.11% |
| gemma-4-12b-it-4bit | f32 폴백 | 1/356 | +1.86% |

- `MLXCEL_SDPA_DETERMINISTIC=1`에서 각 wide 그래프에는 stream-K를 끈 엔진이 있으며, 기본 설정이 이미 고르는 엔진과 같다. 결정적 trace 두 번은 바이트 단위로 같았다.
- 프롬프트 8192 토큰에서는 첫 2048 토큰 chunk만 cuDNN에 간다. 이후 chunk (`q_len < k_len`)는 f32 폴백을 탄다.

## 3. 알려진 한계

- sm_90과 sm_120은 측정하지 않았고 f32 폴백을 쓴다. GB10의 Gemma 4 12B에서 이 폴백은 cuDNN보다 측정 가능하게 나쁘다 (#4151).
- cuDNN과 폴백의 prefill 처리량은 측정하지 않았다. PR 본문에 null arm을 포함한 교차 벤치 스크립트가 있다.
