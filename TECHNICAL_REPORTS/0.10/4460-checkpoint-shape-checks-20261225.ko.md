# PR #4460 - config.json과 텐서가 맞지 않는 checkpoint 거부

**날짜**: 2026-12-25
**상태**: 완료 (#4451 종료)
**언어**: Rust, Markdown
**위험도**: 중간 (공용 모델 블록에 로드 오류가 새로 생기고, 일부 VLM checkpoint의 로드 dtype이 바뀜)

## 요약

텐서가 `config.json`과 맞지 않는 checkpoint도 이전에는 로드됐습니다. projection의 폭이 다르면 첫 forward에서 프로세스가 abort했고, embedding table의 행이 모자라면 깨진 텍스트를 출력하고도 종료 코드가 0이었습니다. 이제 둘 다 텐서 이름과 기대한 shape, 실제 shape를 알려 주는 로드 오류가 됩니다. VLM loader가 `quantization_config`를 인식하게 하고, 중단 토큰과 sampling 기본값을 읽는 코드에 크기 제한을 두는 수정도 포함합니다.

## 1. 변경 사항

| 항목 | 문제 | 변경 |
|---|---|---|
| shape 검사 | layer loader는 모듈 안의 텐서끼리만 비교하고 config와는 비교하지 않았습니다. | `src/lib/mlxcel-core/src/layers_shape_check.rs`의 `check_shape`와 `from_weights_with_*` 생성자를 모델 생성자가 호출합니다. gated MLP는 `src/models/projection_shapes.rs`가 맡습니다. |
| VLM 로드 dtype | VLM loader는 `quantization`만 봐서, `quantization_config`를 선언한 checkpoint를 bf16에서 f16으로 변환했습니다. | text loader의 `config_has_quantization_metadata`를 씁니다. 두 키 모두 JSON `null`은 없는 것으로 봅니다(두 loader 공통). |
| 제한 없는 읽기 | 중단 토큰과 sampling 기본값을 읽는 코드가 파일 크기와 상관없이 전부 읽었습니다. | `src/loading/sidecar.rs`의 `read_sidecar`. config 파일은 16 MiB, `tokenizer.json`은 256 MiB까지 읽고, 거부한 파일마다 경고를 한 번 남깁니다. |

Llama, Mistral, Qwen2, Qwen3, Gemma 3, Mixtral과, 이들의 블록을 쓰는 모델, VLM text tower, pipeline stage에 적용됩니다. Arcee, Mllama, IQuestLoopCoder는 일부만 적용됩니다. attention과 MLP를 따로 구현한 계열에는 적용되지 않으며, 예시는 PR 본문에 있습니다.

## 2. 설계 결정

- **논리적 폭으로 비교합니다.** 양자화된 plane은 dequantize했을 때의 폭으로 판단하므로 bit 수와 group size에 상관없이 통과합니다.
- **동작할 수 없는 것만 거부합니다.** 행이 더 많은 table, tied head, `vocab_size`보다 행이 적은 head는 계속 로드됩니다. 세 projection의 폭이 서로 같지만 `intermediate_size`와는 다른 MLP도 경고만 남기고 로드됩니다. forward가 이 값을 읽지 않기 때문입니다.
- **q/k/v는 합치기 전에 검사합니다.** 합친 뒤에는 짧은 plane을 옆 plane과 구분할 수 없고, 입력 폭이 다른 dense plane은 합치는 도중에 abort합니다.
- **Gemma 3의 `vocab_size`에는 기본값이 없습니다.** 공개된 멀티모달 config에는 이 값이 빠져 있고 참조 구현마다 기본값이 달라서, 값이 없으면 table을 제한하지 않습니다.

## 3. 결과

Apple M3 Ultra, Metal. `qwen3-0.6b-4bit`를 손상시킨 사본:

| 손상 | 이전 | 이후 |
|---|---|---|
| `up_proj` 하나를 1536행으로 자름 | abort, 종료 코드 134 | 로드 오류, 종료 코드 1 |
| `embed_tokens`를 1000행으로 자름 | 깨진 출력, 종료 코드 0 | 로드 오류, 종료 코드 1 |

- 규칙을 정하기 전에 로컬 checkpoint 83개의 header를 확인했고, 거부되는 것은 없습니다.
- checkpoint 7개에서 greedy 48토큰 응답이 이전과 같습니다. 그중 2개는 이미지를 넣은 경우도 확인했습니다.
- 로컬에서 로드 dtype이 바뀌는 checkpoint는 `muse-glimmer-1.5-30b-int4`뿐입니다. teacher-forced trace 결과:

| trace | top-1 불일치 | 확정적인 위치의 불일치 | perplexity |
|---|---|---|---|
| 텍스트, 폭 256 | 0 / 1024 | 0 / 409 | 변화 없음 |
| 텍스트, 폭 1 | 0 / 512 | 0 / 279 | 변화 없음 |
| 이미지 뒤 | 14 / 256 | 0 / 154 | 8.4914 → 8.2480 |

## 4. 리뷰에서 고친 문제

- 첫 버전은 Idefics2 checkpoint를 모두 거부했습니다. connector가 Llama MLP를 다른 폭으로 재사용하기 때문입니다. 이제 connector 자신의 폭으로 검사합니다.
- pipeline stage의 head와, expert 묶음과 맞지 않는 Mixtral router를 검사하지 않았습니다.
- 합쳐지는 q/k/v 중 일부에만 bias가 있으면 알림 없이 버려졌습니다. 이제 거부합니다.

## 5. 검증

main과 합친 상태의 테스트 결과는 머지 커밋에 있습니다. 실행하지 않은 것: CUDA, ROCm, `make verify` 전체, 그리고 실제 Mixtral, Mistral, Qwen2, Idefics2, per-tensor FP8 checkpoint(합성 테스트만 있음). trace는 리뷰 수정 전에 쟀으며, 그 수정은 로드 dtype을 바꾸지 않습니다.

## 6. 남은 문제

- tokenizer나 untied head가 embedding table보다 크면 table 끝을 넘는 id가 여전히 나올 수 있습니다. 이를 거부하면 지금 동작하는 checkpoint까지 막을 수 있습니다.
- 길이가 다른 norm 가중치와 정수형 양자화 scale은 여전히 abort합니다.
- `num_attention_heads: 0`이나 지나치게 큰 `num_hidden_layers`는 여전히 panic합니다.
- `src/tokenizer/mod.rs`의 읽기에는 아직 크기 제한이 없고, tokenizer 파일 자리에 FIFO가 있으면 `generate`가 멈춥니다.
- `src/imagegen/qwen3_text_encoder.rs`는 아직 `quantization`만 봅니다.
