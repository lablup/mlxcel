# 기술 리포트: PR #4434 - 31B와 26B-A4B의 Gemma 4 이미지 블록을 sliding 레이어에서 양방향으로 열기

**작성일**: 2026-12-25
**상태**: 완료 (#4273의 항목 2. 알려진 메모리 제한 1건은 4절 참조)
**언어**: Rust, Markdown
**위험도**: 중간 (31B, 26B-A4B, 12B의 이미지 응답이 바뀐다. 텍스트 전용 greedy token id는 그대로다)

## 요약

`gemma4` 31B와 26B-A4B 체크포인트는 `use_bidirectional_attention: "vision"`을 선언하지만, Gemma 4 VLM 경로가 text model에 block id를 넘기지 않아 이미지가 causal로 prefill되었다. 이 PR은 12B가 이미 쓰던 코드로 `gemma4`의 이미지별 block id를 만들고, `gemma4`와 `gemma4_unified`에 같은 레이어 규칙을 적용한다. 이미지 블록은 sliding-attention 레이어에서만 열리며, query보다 뒤에 있는 key는 1024 토큰 window 안으로 제한된다.

## 1. 문제 정의

### 1.1 이슈 #4273의 세 항목

| # | 대상 | 문제 | 상태 |
|---|---|---|---|
| 1 | 31B, 26B-A4B, DiffusionGemma | vision encoder가 `std_bias` / `std_scale`을 무시 | #4316에서 먼저 머지됨. 이번에 CUDA에서 테스트 재실행 (`standardize`, 3건 통과) |
| 2 | 31B, 26B-A4B | 이미지 내부에서도 attention이 causal | 이 PR |
| 3 | E2B, E4B | per-layer input projection이 placeholder embedding을 읽음 | #4338에서 먼저 머지됨. 이번에 CUDA에서 테스트 재실행 (`vision::gemma4`에 포함) |

항목 1과 3은 이 PR 전까지 Metal에서만 검증되어 있었다.

### 1.2 미해결 질문

항목 2에서는 어느 레이어를 열지에 대해 구현들이 서로 달랐다. 기존 mlxcel overlay(12B가 사용)와 [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/gemma4)은 sliding 레이어와 full-attention 레이어를 모두 연다. `generate`가 사용하는 [transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py)의 `create_masks_for_vision_model`은 sliding 레이어만 연다.

## 2. 기술적 선택과 그 이유

### 2.1 레이어 규칙

| 대안 | 결과 |
|---|---|
| Causal (31B / 26B-A4B의 기존 동작) | 12B에서 틀린다. 세 도형 대신 국기를 설명하는 응답이 나온다 |
| 모든 레이어 (12B의 기존 동작) | 응답이 맞다 |
| **선택: sliding 레이어만, window 제한** | 응답이 맞고 transformers `generate`와 일치한다 |

`/v1/chat/completions`의 첫 토큰 top-5 log-prob (`top_logprobs: 5`, greedy, thinking off, `tests/fixtures/test_image_shapes.png`, prompt 275 토큰, GB10 CUDA, 4-bit 체크포인트). 값은 bf16 정밀도라 해상도가 낮다. main은 34c0aee43이다.

| 모델 | Mask | Top-5 (logprob) | top1 - top2 |
|---|---|---|---|
| 26B-A4B | causal (= main) | This -1.0, A -1.0, An -1.5, The -4.125, In -6.625 | 0.0 |
| 26B-A4B | sliding만 (이 PR) | This -1.125, A -1.125, An -1.25, The -4.125, In -6.375 | 0.0 |
| 26B-A4B | 모든 레이어 | A -0.875, This -1.125, An -1.375, The -4.125, In -6.625 | 0.25 |
| 31B | causal (= main) | An -0.875, This -1.5, The -1.75, A -1.75, Three -7.125 | 0.625 |
| 31B | sliding만 (이 PR) | An -0.875, This -1.375, The -1.625, A -1.75, Three -6.5 | 0.5 |
| 31B | 모든 레이어 | An -1.0, A -1.25, This -1.75, The -2.0, Three -6.5 | 0.25 |
| 12B | causal | The -1.0, A -1.25, This -2.0, I -2.25, An -2.625 | 0.25 |
| 12B | sliding만 (이 PR) | A -0.75, The -1.375, An -2.125, This -2.25, In -4.375 | 0.625 |
| 12B | 모든 레이어 (= main) | A -0.875, The -1.125, An -1.75, This -2.125, In -4.125 | 0.25 |

12B 응답에서 causal은 나머지 둘과 뚜렷이 갈리지만, sliding만 여는 것과 모든 레이어를 여는 것 중 하나를 이 수치로 고를 수는 없다. 두 규칙 모두에서 세 모델이 이미지를 바르게 설명했고, 첫 토큰 차이는 bf16 한 단계 수준이다. 그래서 transformers `generate`의 규칙을 따랐다.

**reference의 한계.** transformers나 mlx-vlm의 forward pass는 실행하지 않았다. oracle 환경에 torch가 없었고 dequantize한 export도 없었다. 레이어 규칙의 근거는 transformers 소스를 읽은 것이며, 위 표는 규칙별로 mlxcel 자신의 출력이 얼마나 움직이는지만 보여준다. 이슈가 요청한 reference 대비 feature / logit 일치 확인은 하지 못했다.

### 2.2 그 밖의 결정

- 12B도 바뀐다. 기존에는 두 종류의 레이어를 모두 열었으므로 이미지 응답이 main과 다르다.
- DiffusionGemma는 모든 레이어에 적용되는 제한 없는 자체 overlay를 그대로 쓴다.
- 이미지 하나가 최대 1120 soft token이라 1024 토큰 window보다 길 수 있으므로 이미지 블록을 window로 제한한다.
- E2B와 E4B는 bidirectional 필드를 선언하지 않으므로 causal 그대로다.

## 3. 구현 상세

- 12B의 block id 생성 코드를 `gemma4_unified_mask::vision_block_ids_array`로 옮기고 `Gemma4VLModel`과 Unified runtime이 함께 호출한다. CLI, scheduler(`forward_layer_state`), last-logits prefill 경로가 모두 해당한다.
- `src/models/gemma4.rs`의 `overlay_block_bidirectional_windowed`는 같은 블록의 쌍을 열되, query보다 `window` 이상 뒤에 있는 key는 닫는다. `[L, L]` int32 거리 행렬이나 전체 크기의 zero mask는 만들지 않는다.
- vision prefill은 text prefill mask에서 출발한다. full-attention 레이어는 그대로 쓰고, sliding 레이어에는 overlay를 얹을 dense base를 명시적으로 만든다.
- `use_bidirectional_attention` 주석과 `docs/supported-models.md`를 바로잡았다.

## 4. 알려진 제한

4096 토큰보다 긴 이미지 prompt는 dense `[L, L]` f32 sliding 레이어 mask 하나를 prefill 내내 유지한다 (8k 토큰에서 256 MiB, 32k에서 4 GiB). CUDA, ROCm, 그리고 MLX native window kernel이 처리하지 않는 Metal shape에서는 같은 길이의 text prompt도 sliding 레이어마다 내부에서 이 mask를 만들기 때문에, 이미지 prompt가 더 쓰는 것은 full-attention 레이어를 지나는 동안의 mask 하나가 최대다. Metal native window kernel이 동작하는 환경에서는 mask 전체가 추가분이다. Gemma 4 Unified는 기존에 dense mask 두 개를 유지했고 이제 하나만 유지한다. 이를 상한하려면 `mlxcel-core`의 공유 attention 안에서 query chunk 단위로 overlay를 만들어야 하며, 별도 설계가 필요하다.

## 5. 검증

GB10, CUDA, release lib test, `MLX_ENABLE_TF32=0 --test-threads=1 --skip honest`.

| 점검 | 결과 |
|---|---|
| 최종 코드에서 `vision::gemma4`와 `windowed_overlay` 필터 | 32건 통과, 9건 ignored |
| `vision::gemma4`, `models::gemma4`, `diffusion_gemma`, `gemma4_unified`, `standardize` (보안 점검 단계) | 264건 통과, 0건 실패, 27건 ignored |
| `cargo fmt --check`, clippy `--release --features cuda --lib --tests -D warnings` | 경고 없음 |
| `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` | 통과 |

실행하지 않은 것: Metal, ROCm, workspace 전체 test suite, reference 구현의 forward pass, `docs/benchmark_results/`의 VLM 벤치마크 행 (속도와 토큰 수를 기록하는 행이며, 생성이 멈추는 지점은 달라질 수 있다).

### 5.1 실제 체크포인트: 변경 전후 응답

처음에 "before"로 쓴 binary가 오래된 것이어서 그 출력은 버리고, 34c0aee43으로 baseline을 다시 빌드했다. 아래 main 결과는 모두 다시 빌드한 binary에서 나온 것이다.

| 모델 | main | 이 PR |
|---|---|---|
| 26B-A4B | "This image features three large, solid-colored geometric shapes set against a light gray background: Top Left: A bright red square. Top Right: A blue circle. Bottom Center: A green triangle." | "...light gray background. In the top left, there is a **red square**. In the top right, there is a **blue circle**. At the bottom, centered below the other two shapes, is a **green triangle**." |
| 31B | "An image with a light gray background featuring three basic geometric shapes: a red square in the top left, a blue circle in the top right, and a green triangle centered at the bottom." | "basic"이 "colorful"로 바뀐 것 외에는 동일 |
| 12B | "A simple graphic featuring three geometric shapes on a light gray background: a pink square in the upper left, a blue circle in the upper right, and a green triangle at the bottom center." | "...In the upper left, there is a large, light pink square. To its right is a blue circle. Below these two shapes is a light green triangle, which is centered horizontally between the square and the circle." |
| E2B | baseline | byte 단위로 동일 (CLI token id 96개, top-5, server 응답) |

텍스트 전용 greedy token id(`MLXCEL_PRINT_TOKEN_IDS=1`, "The capital of France is")는 네 체크포인트 모두 main과 동일하다 (26B-A4B 8개, 12B 8개, E2B 27개, 31B 1개). 이미지 요청을 처리하는 중에 server로 보낸 텍스트 요청도 main과 같은 토큰과 log-prob를 반환했다.

## 6. 변경 요약

| 분류 | 내용 |
|---|---|
| 정확성 | 31B와 26B-A4B의 이미지 블록을 sliding 레이어에서 양방향으로 연다. 12B도 같은 규칙을 따른다 |
| 메모리 | overlay의 전체 크기 임시 배열 두 개 제거. 4096 토큰 초과 시 dense sliding mask 하나는 남음 |
| 테스트 | `gemma4_vl_bidirectional_tests` 추가 (prefill 진입점 네 곳, full 레이어, causal 체크포인트, 인접 이미지, window 경계)와 windowed overlay unit test |
| 문서 | `docs/supported-models.md`, 소스 주석 |
