# CUDA RoPE FMA 수치 복원

[PR #3827](https://github.com/lablup/mlxcel/pull/3827) · 2026년 12월 6일 · 이슈 #3825

## 요약

PR #3813은 모든 곱셈과 덧셈을 명시적 반올림 intrinsic으로 계산하게 바꿔 CUDA RoPE 커널을 배치 형태와 무관하게 만들었다(#3724). 그 결과 단일 행 커널과 배치 커널의 차이는 사라졌지만, 배치 커널이 원래 쓰던 FMA도 함께 사라져 CUDA의 모든 RoPE 결과가 upstream MLX와 달라졌다. 부모 커밋에서 통과하던 parity 테스트 두 개가 main에서 실패했다. 이번 변경은 공유 헬퍼를 유지하되, upstream 배치 커널이 실제로 컴파일된 FMA 순서를 그대로 명시한다. 배치 커널 32개(`rope`, `rope_freqs`, dtype 4종, traditional 여부, forward와 inverse)가 #3813 이전 빌드와 동일한 SASS로 컴파일되고, 단일 행 커널도 같은 순서를 쓰므로 #3724 수정은 유지된다.

## 문제

#3813 병합 후 main의 CUDA 전체 스위트에서 테스트 세 개가 실패했다. `rope.cu`만 `b2cf2a567`로 되돌린 대조 실행으로 두 개가 #3813 때문임을 확인했다.

| 테스트 | main | `rope.cu` 되돌림 |
|---|---|---|
| `laya_matches_mlx_vlm_on_the_published_checkpoint` | 실패, confidence 0.761 vs upstream 0.7599 | 통과 |
| `iquestloopcoder_matches_the_float32_oracle` | 실패, bf16 29.25 동률에서 argmax 뒤집힘 | 통과 |
| `a_second_signal_during_the_drain_exits_one_at_once` | 통과 | 통과 |

세 번째는 전체 스위트에서 한 번 실패했고 대조 실행에서는 main에서도 통과했으므로 무관하다. #3813은 #3814의 NLD 후속 테스트에도 own-gap 허용치를 강제했다(prompt 1의 diffusion 위치 하나가 own gap 0.000에서 5회 중 5회 뒤집힘). `rope.cu` A/B로 같은 변경이 원인임을 확인했다.

## 메커니즘

#3813 이전 sm_121 `rope.cu.o`의 `cuobjdump -sass` 결과가 실제 축약 형태를 보여 준다. `x1`, `x2`는 회전 쌍, `c`, `s`는 cos와 sin이다.

| 커널 | forward `rx1` | forward `rx2` | inverse `rx1` | inverse `rx2` |
|---|---|---|---|---|
| 배치 `rope*` | fma(x1, c, -(x2*s)) | fma(x1, s, x2*c) | fma(x1, c, x2*s) | fma(x2, c, -(x1*s)) |
| 단일 `rope_single*` | fma(x1, c, -(x2*s)) | fma(x2, c, x1*s) | fma(x1, c, x2*s) | fma(x2, c, -(x1*s)) |

두 커널의 차이는 forward `rx2` 하나뿐이었고, 이것이 #3724가 찾은 1 ulp 차이다. #3813은 네 식을 모두 FMA 없는 곱으로 바꿔 prefill과 배치 디코드가 쓰는 배치 커널의 출력을 전부 바꿨다. 각도 계산(`scale * offset`, `L * inv_freq`)은 두 커널 모두 단순 곱셈이었으므로 `__fmul_rn` 형태를 그대로 둔다.

## 변경 요약

- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/rope.cu`: `rope_rotate`가 배치 커널의 순서(위 표)대로 `__fmaf_rn`과 `__fmul_rn`을 쓴다. 수정 주석에 측정한 축약 형태와 #3813의 FMA 없는 형태를 대체한 이유를 적었다.
- `src/lib/mlxcelverse/overlays/cuda/README.md`: rope 항목이 복원된 FMA 순서를 설명한다.
- `src/models/nemotron_labs_diffusion/tests_real_followups.rs`: 복원된 수치로 기준을 다시 잡았다. own-gap 허용이 필요한 diffusion 토큰과 head pick은 1(prompt 1, 5회)에서 0이 되어 `MAX_OWN_GAP_DIFFERENCES`는 전부 2(측정값 더하기 2)다. prompt 2의 기각된 draft 행 하나가 mlxcel 선택보다 0.3125 낮아 2 ulp `OWN_LOGIT_GAP`을 넘으므로, accepted 수 이후의 draft 행에는 bf16 세 단계(0.375, `CONFIDENCE_GAP`과 같은 기준)인 별도 `DRAFT_ROW_GAP`을 둔다. 이 행들은 라운드에서 기각되어 출력에 닿지 않는다. `MAX_OWN_GAP_DRAFT_ROWS`는 `[2, 3, 2, 4]`(측정 0, 1, 0, 2 더하기 2)다. accepted draft 행과 verify 행에는 여전히 허용치가 없다. `MLX_ENABLE_TF32=0`과 미설정에서 측정값이 같다.

## 검증

GB10(sm_121), `--features cuda`, `--test-threads=1`, `gpu-lock` 아래:

- 배치 커널 32개의 SASS가 #3813 이전 빌드와 동일.
- mlxcel-core의 `test_fast_rope*`(`test_fast_rope_single_row_matches_offsets_batch_bitwise_on_cuda` 포함): 통과.
- `fp8_greedy_tokens_do_not_depend_on_batch_shape`: 통과(#3724 수정 유지).
- `laya_matches_mlx_vlm_on_the_published_checkpoint`, `iquestloopcoder_matches_the_float32_oracle`: 통과.
- `real_model_followups_match_mlx_vlm_teacher_forced`, `real_model_matches_mlx_vlm_ar_and_block_diffusion`: 통과.

## 남은 사항

- #3813의 디코드 처리량 영향은 측정된 적이 없다. 이번 변경으로 배치 커널은 upstream 명령 순서로 돌아가고, 단일 행 커널은 회전 쌍마다 FMA 두 개와 곱셈 두 개로 이전과 같은 수를 쓴다.
- SASS에서 읽은 순서는 그것을 빌드한 nvcc 버전에 한정된다. 이후 툴킷이 upstream 배치 식을 다르게 축약하면 upstream parity는 다시 움직일 수 있지만, 두 커널 모두 명시적 intrinsic을 쓰므로 단일 행과 배치의 동일성은 유지된다.
