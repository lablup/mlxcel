# 기술 보고서: PR #4330 - CUDA 테스트 실패 3건과 백엔드 원인 수정

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4173을 닫음)
**언어**: C++ (CUDA overlay), Rust (테스트)
**위험도**: 중간 (CUDA에서 양자화 kernel의 입력과 f32 convolution의 plan 선택이 바뀜)

## 요약

`main`에서 CUDA 테스트 3건이 실패했다. 2건은 백엔드 버그였다. 행마다 group이 하나인 양자화 plane은 프로세스를 중단시켰고, 2 GiB 이상인 cuDNN workspace는 잘못 변환된 크기로 요청됐다. 나머지 1건은 Gemma 4가 이제 거부하는 경로를 테스트가 쓰고 있었다. 3건 모두 통과하며 전체 lib 테스트도 통과한다.

## 1. 문제 정의

| 테스트 | 원인 |
|---|---|
| `honest*` | group 크기가 행 너비와 같으면 scales와 biases의 마지막 축 길이가 1이 된다. broadcast는 이 축에 stride 0을 준다. 배열은 여전히 연속이지만 `supports_*` 검사는 stride 값을 그대로 비교하므로 모든 kernel이 거부했다 |
| Kokoro `speed_scales_duration` | `MLX_ENABLE_TF32=0`(테스트 바이너리의 설정)에서 text encoder의 짧은 conv1d에 대한 cuDNN의 첫 plan은 2.3~35 GB를 요구한다. MLX가 이 크기를 `int`로 바꾸면서 2^64 바이트에 가까운 요청이 되거나 필요보다 작은 버퍼가 됐다 |
| Gemma 4 MTP parity | classic 기준 경로가 scheduler 소유의 layer state를 넘기지 않는 forward를 썼다 |

Kokoro 실패는 `/v1/audio/speech`에서도 발생할 수 있었지만, `MLX_ENABLE_TF32=0`으로 띄운 서버에서만 그랬다. 짧은 문장에는 500을 냈고, 44자 문장에서는 잘못된 메모리 접근으로 중단됐다.

## 2. 기술 결정

| 선택지 | 평가 |
|---|---|
| `qmm.cu`의 stride 검사 완화 | 기각: 모든 검사와 kernel 실행부에 같은 예외가 필요하다 |
| **채택: 연속 plane에 dense stride를 다시 부여** | `quantized.cpp`의 helper 하나로 끝나며, 같은 버퍼를 쓰고 복사가 없다 |
| workspace 크기만 `size_t`로 확장 | 옳지만 부족하다: plan이 실제로 최대 35 GB를 할당한다 |
| **채택: 지나치게 큰 plan도 제외** | 256 MiB와 gemm fallback의 임시 버퍼를 둘 다 넘는 plan만 제외하므로, fallback이 더 많은 메모리를 쓰는 일은 없다 |

plan 제한은 TF32를 끈 f32에만 적용된다. 다른 convolution은 upstream의 plan 선택을 그대로 따른다.

## 3. 구현

| 파일 | 변경 |
|---|---|
| `quantized/quantized.cpp` | `QuantizedMatmul`과 `GatherQMM`의 weight, scales, biases에 `with_dense_strides` 적용 |
| `conv.cpp` | `max_conv_workspace`를 계산해 `deselect_workspace_greater_than`에 전달 |
| `utils.cpp` (새 overlay) | `allocate_workspace`가 바이트 수를 `size_t`로 유지. 그 밖에는 upstream과 같다 |
| `one_group_plane_tests.rs`, `conv_no_plan_tests.rs` | 새 core 테스트 |
| `tests/speculative_parity/gemma4_batched.rs` | classic 기준 경로가 dense layer state를 들고 `forward_layer_state`를 사용 |

C++ 파일은 `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/`에 있다.

## 4. 검증

GB10, CUDA에서 확인했다.

- 최종 코드의 전체 lib 바이너리, `--test-threads=1`: 16,352개 통과, 실패 0, ignored 379. 이름으로 제외한 테스트는 없다.
- 행당 group이 하나인 plane 테스트 2개는 수정 전 코드에서 중단된다. conv1d 테스트는 CPU 결과와 일치하고 1 GiB 미만을 쓴다.
- Gemma 4 31B와 12B 쌍의 MTP parity: 24개 행이 모두 classic decode와 같다.
- `MLX_ENABLE_TF32=0` 서버의 `kokoro-82m`: 7개 문장에 모두 응답했다. 수정 전에는 3개가 500을 냈고 1개는 서버를 중단시켰다. 기본 설정에서는 수정 전후 모두 성공했다.
- main, core, OpenXLA crate의 clippy와 fmt, 환경 변수 문서 검사가 통과했다. 기존 기댓값은 바꾸지 않았다.

## 5. 주의 사항과 후속 작업

- **parity 테스트는 이제 paged 저장 방식을 다루지 않는다.** 서버가 쓰는 paged sliding block에서 Gemma 4의 classic decode는 두 쌍 모두 dense state와 다른 greedy token을 낸다. 로짓 차이는 기록하지 않았으며 #4331에서 측정한다.
- `size_t` 변경만을 위한 테스트는 없다. plan 제한 때문에 conv 테스트가 2 GiB에 도달하지 않는다.
- Metal과 ROCm 코드는 바꾸지 않았고 실행하지도 않았다.
