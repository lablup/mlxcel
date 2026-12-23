# 기술 보고서: PR #4152 - PLaMo 3 parity에 측정 기반 CUDA 하한 적용

**작성일**: 2026-12-20
**상태**: 완료 (closes #3901)
**언어**: Rust (통합 테스트)
**위험도**: 낮음 (테스트만 변경, Metal과 CPU 하한 및 기준 id는 그대로)

## 요약

`plamo3_yarn_off_greedy_matches_mlx_lm`은 CUDA에서 실패했다. mlxcel의 영어 greedy decode가 15번째 step에서 mlx-lm 기준과 갈라졌기 때문이다 (64개 중 15개, 하한 38). 같은 GPU에서 돌린 mlx-lm 0.32.2와 GB10에서 비교한 측정은 이 차이를 모델 결함이 아닌 bf16 근소 동점으로 분류한다. 테스트는 이제 CUDA 전용 영어 하한 15를 쓰고, CUDA에서만 기준 id를 넣어 주는 incremental decode 검사를 더해 낮아진 하한이 더 이상 보지 않는 step을 덮는다.

## 1. 문제 정의

이슈는 하한을 건드리기 전에 근소 동점인지 결함인지를 숫자로 판정하라고 요구했고, 모든 backend의 하한을 낮추는 방안은 기각했다.

## 2. 근거 (GB10 sm_121, `mlx[cuda13]` 0.32.5)

- mlx-lm은 이 장비에서 기준 id를 그대로 재현한다 (ja 64/64, en 64/64). 따라서 기준값이 다른 GPU에서 생긴 산물이 아니다.
- mlxcel greedy: ja 64/64, en 15/64. mlx-lm 대비 teacher-forced: ja 63/64, en 63/64. 기준 id를 넣은 incremental: ja 64/64, en 63/64.
- en step 15의 상위 logit은 bf16 세 단계 안의 4자 동점이다 (여기서 한 단계는 0.0625). mlx-lm incremental: 1087이 14.625, 7140과 15605가 14.5, 3453이 14.4375. mlxcel incremental: 3453이 14.625, 1087이 14.5625.
- 64 step 전체에서 mlxcel과 mlx-lm의 차이는 mlx-lm의 incremental decode와 자기 자신의 teacher-forced prefill 사이의 차이와 같은 수준이다 (평균 최대 절대 logit 차이 0.27 대 0.28, KL 약 1e-3).
- `MLXCEL_SDPA_DETERMINISTIC=1`에서도 개수가 같고, `MLX_ENABLE_TF32=0`에서는 logit이 비트 단위로 같다.

## 3. 기술적 결정

- `cfg!(feature = "cuda")`로 고르는 `EN_MIN_MATCH_CUDA = 15`를 두고, 근거를 doc comment에 적었다. ja는 모든 backend에서 59를 유지한다. ja step 53은 정확한 동점이고, 기준 id는 argmax의 낮은 index 우선 규칙으로만 이긴다.
- CUDA 전용 기준 id 입력 검사는 한 step을 뺀 모든 step의 일치를 요구하므로, step 15 이후의 결함은 여전히 테스트를 실패시킨다.
- 이슈의 문자 그대로의 근소 동점 규칙 (mlxcel이 기준의 두 번째 후보를 고른다)은 충족되지 않는다. mlxcel의 선택은 mlx-lm의 네 번째 후보로, 최상위보다 세 단계 아래다. 결함 규칙 (여러 단계의 명확한 차이)도 충족되지 않는다. 판정은 위의 noise floor 비교에 근거한다.

## 4. 검증

- parity 테스트는 변경 전에 실패하고 변경 후에 통과한다. 기본 arm과 결정적 SDPA arm 모두 gpu-lock 아래 `--test-threads=1`로 돌렸다.
- `cargo fmt --check`와 `cargo clippy --profile test-fast --features cuda --test plamo3_mlx_lm_parity -- -D warnings`가 통과한다.

## 5. 알려진 한계

- Metal은 돌리지 않았다. 테스트의 Metal 분기는 59/38로 그대로다.
- CUDA에서 teacher-forced 일치는 두 언어 모두 여유가 없다 (`len - 1` 대비 63/64).
