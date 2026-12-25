# 기술 보고서: PR #4439 - CUDA prefill을 실행할 GPU에 맞춰 컴파일

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4365를 닫음)
**언어**: Rust, C, 문서
**위험도**: 중간 (CUDA에서 실행하는 모든 OpenXLA 모델의 prefill 컴파일 결과가 바뀜. 다른 장치와 모든 decode 그래프의 플래그는 그대로임)

## 요약

GB10에서 OpenXLA 백엔드가 큰 4비트 체크포인트로 512토큰 프롬프트를 prefill하는 데 21~86초가 걸렸다. `iree-compile`에 어떤 GPU용으로 컴파일할지 알려 주지 않았고, 기본값은 tensor core가 없는 GPU인 `sm_60`이었기 때문이다. 이제 로더가 IREE CUDA 장치에서 compute capability를 읽어 그에 맞게 prefill을 컴파일한다. Gemma 4 31B는 21.1초에서 2.1초로, GLM-4.5-Air는 69초에서 18초로 줄었다.

## 1. 문제 정의

이슈에는 원인 후보가 다섯 가지 있었다. 코드를 바꾸기 전에 Gemma 4 31B(dense)와 GLM-4.5-Air(MoE)에서 한 번에 하나씩 확인했고, f32 실험만 Gemma 4 E4B에서 했다. `nsys`로 보면 prefill GPU 시간 중 matmul이 31B에서 99%, GLM에서 81%였다. 컴파일된 PTX에는 `mma.sync` 명령이 하나도 없었다.

## 2. 측정 결과

512토큰 프롬프트, 따로 적지 않으면 capacity 640, 서버 엔진, 중앙값. 위 두 행은 유휴 상태에서, 나머지 세 행은 다른 빌드가 함께 돌던 호스트에서 쟀다.

| 체크포인트 | 변경 전 | 변경 후 |
|---|---|---|
| gemma-4-31b-it-4bit | 21.05초 | 2.06초 |
| glm-4.5-air-4bit | 69.0, 69.5초 | 18.20초 |
| llama-4-scout-17b-16e-instruct-4bit | 85.01초 | 14.91초 |
| gemma-4-e4b-it-4bit (capacity 1024) | 4.87초 | 0.60초 |
| gemma-4-e2b-it-4bit (capacity 1024) | 2.30초 | 0.30초 |

범위, `mlxcel generate`, decode, MLX 기준값을 포함한 전체 결과: `docs/benchmark_results/xla-cuda-prefill-gb10-2026-12-24.md`.

prefill 한 번의 GPU 시간:

| 체크포인트 | 구분 | 변경 전 | 변경 후 |
|---|---|---|---|
| gemma-4-31b-it-4bit | matmul | 20.37초 | 1.53초 |
| glm-4.5-air-4bit | expert matmul | 50.50초 | 4.31초 |
| glm-4.5-air-4bit | expert 역양자화와 transpose | 12.17초 | 11.97초 |

메모리는 달라지지 않는다. 31B 실행의 최대 사용량은 변경 전 84 GiB, 변경 후 82 GiB이며, 그중 역양자화된 가중치가 64.2 GB이다.

## 3. 기술적 결정

| 선택지 | 평가 |
|---|---|
| `sm_80`으로 고정 | 기각: GB10에서 속도는 같지만, IREE의 `sm_80` 정의는 공유 메모리를 163 KB로 가정하고 GB10은 그보다 작다. 더 오래된 GPU에서는 실행되지 않는다 |
| `mlxcel-core`에서 capability 조회 | 기각: `cuda` feature로 빌드했을 때만 장치를 아는데, OpenXLA CUDA 빌드에는 이 feature가 필요 없다 |
| `--iree-opt-level=O2` 또는 aggressive fusion | 기각: `O2`만 쓰면 27초로 더 느리고, target과 함께 쓰면 편차 안의 차이다. aggressive fusion은 효과가 없었다 |
| decode에도 새 target 적용 | 제외: 배치 4에서 decode 속도가 어느 target이든 같았다 |
| **채택: 장치 자신의 target을 prefill에만 적용** | IREE가 아는 target 중 GPU보다 새롭지 않은 가장 최신 것을 쓴다 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-xla/csrc/xla_iree.c` | `xla_cuda_compute_capability`가 IREE CUDA 장치에 조회 |
| `src/lib/mlxcel-xla/src/iree_cuda_target.rs` | capability를 IREE 3.14가 아는 target으로 바꾸고 플래그 추가 |
| `src/lib/mlxcel-xla/src/iree.rs` | `member_compile_flags`가 prefill 플래그와 decode 플래그를 나누고, 번들의 모든 prefill이 이를 사용 |

목록에 없는 GPU는 그보다 오래된 target 중 가장 최신 것을 쓴다(Hopper `sm_90`은 `sm_89`). capability를 읽지 못하면 경고를 한 번 내고 이전 플래그를 쓴다. `compute_80` 커널을 포함한 번들은 `sm_80`을 유지한다.

## 5. 검증

- capability가 없으면 컴파일된 prefill에 `mma.sync`가 없고, GB10의 값을 주면 있다(`the_cuda_prefill_uses_tensor_cores`). 다른 테스트 두 개가 플래그와 target 선택을 확인한다.
- greedy 48토큰은 E2B, E4B, Scout, GLM-4.5-Air에서 같고, 31B도 채팅 형식 프롬프트에서는 같다. 31B에 템플릿 없는 원문 프롬프트를 넣으면 23번 토큰부터 다르며, 근소한 차이로 갈린 것이 아니다. 이때 벗어난 쪽은 이전 출력이다. 이전 엔진도 decode를 더 뒤에서 시작하면 새 토큰을 고르고, 이전 서버 엔진도 새 토큰을 1순위로 둔다. 이전 실행이 왜 벗어났는지는 찾지 못했다.
- 여러 모델 계열의 캐시된 prefill 그래프 461종이 모두 `sm_121`로 컴파일된다.
- main을 머지한 트리에서 `mlxcel-xla` 단위 테스트 통과: `emitter::` 576개, `iree` 62개. ignored 테스트 37개는 실행하지 않았다.

## 6. 주의 사항과 후속 작업

- GLM-4.5-Air에서 남은 17.5초 중 12초는 expert 가중치 역양자화이며, 위치마다 expert 128개가 모두 실행된다(#3591).
- 비전과 오디오 인코더는 번들과 별도로 컴파일되며 아직 기본 target을 쓴다.
- 31B prefill에서 가장 큰 임시 버퍼는 출력 헤드의 f16 복사본(2.6 GiB)이고, prefill마다 새로 만든다.
- 다른 NVIDIA GPU, Metal, ROCm에서는 실행하지 않았다.
