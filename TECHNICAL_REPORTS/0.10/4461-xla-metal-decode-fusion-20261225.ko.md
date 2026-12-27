# PR #4461 - 더 많은 OpenXLA decode graph를 Metal에서 컴파일하기

**날짜**: 2026-12-25
**상태**: 완료 (#4452 종료)
**언어**: Rust, Markdown, YAML
**위험도**: 중간 (Metal 전용. 일부 decode의 컴파일 flag가 바뀌고, 일부 모델과 context capacity를 거부함)

## 요약

IREE 3.14.0은 aggressive fusion이 만드는 dispatch 일부를 Metal용으로 변환하지 못합니다. 그래서 여러 decode graph가 `failed to legalize operation 'memref.alloc'` 오류로 로드되지 않았습니다. 이제 이런 decode는 기본 fusion flag를 쓰며, 모델 계열이 아니라 graph의 특징으로 판단합니다. 결과를 확인하는 과정에서 IREE가 Metal에서 오류 없이 틀린 값을 계산하는 크기도 찾았습니다. 이제 그런 로드는 거부합니다. main에서 단일 요청으로 로드되던 Gemma 4 31B도 여기에 포함됩니다.

## 1. fusion 규칙

`Config::metal_decode_needs_default_fusion`이 기존 Kimi-Linear 예외를 대신합니다.

| decode | main에서 실패 | 예 |
|---|---|---|
| attention layer 하나만 읽는 key mask | 작은 fixture에서 4행과 8행, 일부는 1행 | Cohere2, LFM2, Nemotron-H, PLaMo 2 |
| 4행 또는 8행이고, hidden size가 4096을 넘거나 홀수 인수가 32를 넘음 | 실패 | Nemotron-Nano-9B-v2 |
| expert가 56개를 넘는 MoE (32의 홀수 배는 제외) | 실패 | Gemma 4 26B-A4B |

공개된 Command R7B, LFM2, Nemotron-H-4B, PLaMo 2 1B의 decode는 실패하지 않아 aggressive fusion을 유지합니다. 규칙은 폭 59가지와 expert 수 27가지를 두 flag 조합으로 컴파일해 정했고, graph 1548개에서 나온 실패를 모두 포함합니다.

## 2. 거부하는 경우

`Config::check_metal_buffers`가 두 엔진의 모든 로드에서 실행되며, Metal에만 적용됩니다.

| 경우 | 한계 | 예 |
|---|---|---|
| token embedding 또는 per-layer embedding, f32 | 4 GiB | Gemma 4 31B (5.25 GiB), Gemma 4 E2B (8.75 GiB) |
| K 또는 V cache, f32 | 4 GiB | Gemma 4 12B, 4096토큰 4행. 서버는 더 작은 capacity로 서빙함 |
| 쌓아 둔 expert 가중치, f32 | 3 GiB | gpt-oss-120b (3.96 GiB) |
| 한 번에 처리하는 prefill에서 16의 배수가 아닌 context capacity | head 수 x capacity²가 2^27 초과 | 한 번에 처리한 Llama 3.2 1B는 3000에서 틀리고 3008에서 맞음 |

## 3. 설계 결정

- **틀린 답 대신 거부합니다.** Gemma 4 31B는 199729번 이후의 토큰 id를 모두 잘못 읽습니다. 컴파일만 고쳤다면 batch 로드 오류가 틀린 토큰으로 바뀌었을 것입니다. 오류 메시지는 MLX backend와 CPU device를 대안으로 안내합니다.
- **한계는 측정한 값입니다.** 같은 table 행을 한계 양쪽에 복사하는 것처럼, 결과가 같아야 하는 입력으로 쟀습니다. 전체 표는 README에 있습니다.
- **capacity 규칙은 청크 prefill에 적용하지 않습니다.** 리뷰 중에 머지된 #4449가 대부분의 prefill을 1024토큰씩 나눠 처리하므로, attention score 크기가 항상 청크의 배수입니다. 검사를 끄고 돌린 Llama 3.2 1B는 2049, 2500, 3000, 5793에서 모두 맞는 토큰을 냈습니다. MLA 모델이나 Gemma 3 이미지 mask처럼 아직 한 번에 처리하는 경우에는 규칙을 유지합니다.
- **device 설정은 한 곳에서 합니다.** `ragged_runtime_config`가 config를 읽고 검사한 뒤 `set_ragged_device`를 호출하므로, 이제 테스트가 이 호출까지 확인합니다.

## 4. 결과

Apple M3 Ultra, IREE 3.14.0, Metal.

- Gemma 4 26B-A4B 4-bit: main에서는 로드되지 않습니다. 컴파일 수정 후 요청 4개를 묶은 결과가 하나씩 처리한 결과와 같고, 속도는 3.03 대 1.67 tok/s입니다. 거부 규칙을 넣기 전에 측정했습니다.
- Metal에서 돌려 보지 않았던 #4449를 합친 뒤: Llama 3.2 1B 4-bit는 30~1500토큰 프롬프트에서 2048, 3008, 4096 capacity 모두 CPU(2048)와 같은 토큰을 냈고, 묶어 처리할 때와 하나씩 처리할 때도 같습니다. 전에는 macOS GPU 시간 제한에 걸리던 8192와 Gemma 4 26B-A4B의 2048도 이제 동작합니다.
- 새로 컴파일되는 4행 graph의 logit은 IREE CPU 결과와 일치합니다(f32 상대 오차 최대 2e-5).

## 5. 검증

최종 테스트 결과는 머지 커밋에 있습니다. 새 테스트는 해당 규칙을 끄면 실패합니다. Metal 컴파일 테스트를 돌리는 CI 작업은 없으며, 이제 `ci.yml`에 그렇게 적혀 있습니다. 실행하지 않은 것: CUDA와 ROCm 장비(flag는 바뀌지 않음), 실제 가중치를 쓴 Nemotron-Nano-9B-v2.

## 6. 남은 문제

- top-k가 작은 64~320개 expert의 MoE router는 어느 flag로도 Metal에서 컴파일되지 않습니다: Nemotron-3-Nano-30B-A3B, GLM-4.7-Flash, DeepSeek-V2-Lite, GigaChat3.
- 한 번에 처리하는 긴 prefill은 macOS의 GPU 시간 제한을 넘길 수 있습니다. Gemma 4 26B-A4B는 capacity 1024에서 그렇습니다.
- Gemma 4 31B, E2B, E4B를 Metal에서 돌리려면 table을 나누거나 f16으로 바꿔야 합니다.
- PLaMo 2 1B의 prefill은 256토큰에서 Metal용으로 컴파일되지 않습니다.
