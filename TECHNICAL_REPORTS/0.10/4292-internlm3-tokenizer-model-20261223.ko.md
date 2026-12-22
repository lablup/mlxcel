# PR #4292 - InternLM3 token id를 tokenizer.model에서 읽기

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4264를 닫음, epic #4242의 일부)

**언어**: Rust (tokenizer), Markdown (supported-models 문서)

**위험도**: 중간 (다시 저장한 InternLM3 디렉터리는 tokenizer backend가 바뀌고 structured output과 `--lang-bias`를 쓸 수 없게 됨)

## 요약

다시 저장한 InternLM3 디렉터리는 공개 checkpoint가 배포하지 않는 손실이 있는 `tokenizer.json`을 load했고, 그 결과 거의 모든 prompt의 id가 틀리고 BOS도 없었습니다. 이제 `InternLM3Tokenizer`는 두 tokenizer class 목록에 모두 들어 있습니다. `tokenizer.model`이 `tokenizer.json`보다 우선하고, `add_bos_token`이 없으면 BOS를 붙입니다. 명시적인 `false`는 그대로 우선합니다.

PR #4262(ERNIE-4.5, issue #4246)의 class 목록을 확장한 것이며, 배경은 해당 보고서를 참고하십시오. 성능은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

`load_tokenizer`는 root의 `tokenizer.json`을 우선합니다. 공개된 `mlx-community/internlm3-8b-instruct-4bit`와 base인 `internlm/internlm3-8b-instruct`는 이 파일을 배포하지 않습니다. 로컬 사본에는 있으며, 그 `tokenizer_config.json`에는 `"backend": "custom"`과 `"is_local": true`가 들어 있습니다. 이 파일이 만들어진 과정은 재현하지 않았습니다.

### 1.2 근본 원인

| 다시 저장한 디렉터리의 변화 | 영향 |
|---|---|
| `tokenizer.json`의 normalizer가 `▁`를 앞에 붙이지만 공백을 `▁`로 바꾸지 않음 | 공백이 byte와 subword 조각으로 나뉨 |
| `tokenizer.json`의 added token은 11개이며, 그중 `added_tokens_decoder`의 25개에 속하는 것은 9개뿐 | added token 대부분이 나뉨 |
| `tokenizer_config.json`에서 `add_bos_token`이 사라짐 (공개 값: true) | 이 class는 key가 없으면 false로 읽어 BOS가 없었음 |

세 번째 행 때문에 backend만 바꾸거나 `tokenizer.json`만 지웠다면 BOS가 빠졌을 것입니다. `tokenization_internlm3.py`의 constructor는 `add_bos_token`의 기본값이 true입니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| `tokenizer.model` 우선 적용이 다른 family의 id를 바꿈 | 높음 (모델 입력이 조용히 바뀜) | 낮음, 목록의 class만 영향받음. 전수 비교에서 InternLM3만 바뀜 |
| 다시 저장한 디렉터리가 `tokenizer.json`이 필요한 기능을 잃음 | 중간 | structured output과 `--lang-bias`는 확정. 공개 checkpoint와 같음 |

## 2. 기술적 검토 사항

### 2.1 호환성 관점

다시 저장한 InternLM3 디렉터리는 이제 SentencePiece backend를 씁니다. structured output 요청은 HTTP 400을 반환하고, `mlxcel generate --lang-bias`는 오류를 반환하며, server는 경고를 남기고 bias를 무시합니다. `tokenizer.model`만 있는 공개 checkpoint에는 이미 있던 제약입니다. 공개 layout의 InternLM3 config가 `add_bos_token`을 생략한 경우에도 이제 BOS가 붙습니다.

### 2.2 성능 관점

측정하지 않았습니다.

## 3. 기술적 선택과 그 이유

### 3.1 로컬 사본을 정리하는 대신 InternLM3를 목록에 추가

| 방안 | 판단 |
|---|---|
| 남은 `tokenizer.json`을 제거하고 공개 `tokenizer_config.json`을 복원 | 이 장비의 사본만 고치며 기능 제약은 같음 |
| **선택: `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`에 `InternLM3Tokenizer` 추가** | slow tokenizer가 정확함을 확인했고, slow 전용인 이 class의 `tokenizer.json`은 변환본일 수밖에 없으므로 다시 저장한 사본을 가진 모든 사용자를 보호함 |

### 3.2 이 class의 BOS 기본값 켜기

`InternLM3Tokenizer`는 `Xing4_0Tokenizer`와 함께 `SP_CLASSES_DEFAULTING_TO_BOS`에도 들어갑니다. `add_bos_token`이 없으면 BOS를 붙이고, 명시한 값이 있으면 그 값이 우선합니다.

### 3.3 ERNIE-4.5 0.3B 파일 유지

ERNIE class는 이미 목록에 있으므로 mlxcel은 남은 파일을 무시하며, 제거해도 되살아나는 기능이 없습니다. model 파일은 바꾸지 않았습니다.

## 4. 구현 상세

| 파일 | 변경 |
|---|---|
| `src/tokenizer/mod.rs` | 두 class 목록에 `InternLM3Tokenizer` 추가, 주석 작성 |
| `src/tokenizer/sp_added_vocab.rs` | module 주석에 다시 저장한 InternLM3 디렉터리 추가 |
| `src/tokenizer/sp_added_vocab_tests.rs` | `ernie_like_checkpoint`를 `resaved_sp_checkpoint`로 일반화. 새 fixture test와 실제 checkpoint test |
| `docs/supported-models.md` | InternLM 항목에서 공개 checkpoint가 `tokenizer.json`을 배포한다는 서술을 없애고, mlxcel이 load하는 파일을 명시 |

## 5. 검증

PR 본문에 기록된 내용입니다.

**slow tokenizer와의 비교**, special token 없이 / 있을 때의 id 불일치 수:

| 디렉터리 | 텍스트 | 이전 | 이후 |
|---|---|---|---|
| `internlm3-8b-instruct-4bit` (사본 하나, 이름 둘) | 126 | 117 / 126 | 0 / 0 |
| `ernie-4.5-0.3b-pt-4bit` (동일한 사본 둘) | 2114 | #4262 이전 1102 / 2114, main에서 0 / 2114 | 변화 없음 |

- 126개 텍스트는 영어 9개, 앞 공백·반복 공백·특수 공백 16개, 줄바꿈 8개, CJK 8개, emoji 6개, code 7개, 기타 Unicode 10개, 숫자 4개, 모든 added token 단독과 `a <token> b` 형태, 모든 added token을 이어 붙인 것, 깨졌거나 비슷한 token 4개, render한 chat template 2개로 구성됩니다.
- 기준은 공개 파일에 대해 transformers 4.57.6과 5.12.1로 실행한 checkpoint의 자체 class, 그리고 `tokenizer.model`에 직접 실행한 SentencePiece입니다. id는 모두 일치합니다.
- issue가 보고한 62개 중 61개 불일치는 해당 텍스트가 저장소에 없어 다시 실행할 수 없습니다. 결함 자체는 확인했습니다. added token과 무관한 텍스트 68개가 모두 불일치합니다.

**남은 차이:**

- special token이 있을 때의 ERNIE id: slow class는 모든 텍스트를 `<s><|begin_of_sentence|>...<|end_of_sentence|>`로 감쌉니다. mlxcel은 Baidu의 fast tokenizer, 그리고 `add_special_tokens=False`를 넘기는 Baidu README처럼 아무것도 붙이지 않습니다. prompt를 `<|end_of_sentence|>`로 닫으면 생성에 잘못된 입력이 됩니다.
- InternLM3 decode: 126개 중 8개가 다릅니다. model은 앞 공백을 붙이지 않는데 class가 첫 앞 공백을 버리므로, round trip이 되는 쪽은 mlxcel입니다.
- ERNIE decode: 2114개 중 24개가 transformers 5.12.1과 다릅니다. 모두 special token이 있는 텍스트이며 slow class가 공백을 끼워 넣습니다. mlxcel은 round trip이 됩니다.
- special token을 건너뛰는 decode: transformers 4.57.6은 위의 앞 공백을 제외하면 일치합니다. 5.12.1은 checkpoint가 `"special": true`로 표시한 added token 대부분을 남깁니다(InternLM3 59개, ERNIE 2020개 텍스트가 다름). mlxcel은 checkpoint를 따릅니다.

**다른 디렉터리:** 두 파일을 모두 가진 나머지 19개 디렉터리의 `tokenizer.json`은 원본 저장소와 byte 단위로 같아(`gemma-3n-e4b-bf16`은 gated인 `google/gemma-3n-E4B-it`의 LFS pointer hash로 비교) id 비교가 필요 없었습니다. 로컬 tokenizer 디렉터리 392개의 전수 비교에서 id나 decode가 바뀐 것은 InternLM3뿐입니다.

**Test:** 새 fixture test는 `tokenizer.model` 우선 적용과, key가 없을 때·false·true인 경우의 BOS를 확인합니다. 이 test와 새 실제 checkpoint 고정 id test는 class 목록의 두 항목을 빼면 모두 실패합니다. 기존 기대값은 바뀌지 않았습니다. `tokenizer::` test 203개가 통과합니다. `MLXCEL_REQUIRE_PINNED_CHECKPOINTS=1`에서는 Kimi K3와 Qwen4 tokenizer가 이 host에 없다는 이유만으로 13개가 실패합니다. `causal_prefill_greedy_parity`의 InternLM3 test 두 개는 CUDA에서 변경 없이 통과합니다.

**실제 checkpoint:** CUDA의 `mlxcel generate`는 "The capital of France is Paris."라고 답합니다. OpenXLA 경로는 실행하지 않았으며, 같은 `load_tokenizer`를 씁니다.

## 6. 학습 포인트

- 다시 저장하면 `tokenizer.json`뿐 아니라 `tokenizer_config.json`도 바뀔 수 있습니다. backend를 바꿀 때는 사라진 key를 tokenizer constructor의 기본값으로 처리해야 합니다.
- slow tokenizer는 확인해야 할 기준이지 정답이 아닙니다. 이번에는 class가 버리는 앞 공백을 mlxcel이 decode에서 유지합니다.

## 7. 후속 조치와 주의 사항

- 로컬의 남은 파일은 그대로입니다. model 파일을 제거하거나 교체하려면 사용자의 명시적인 승인이 필요합니다.
- 다시 저장한 InternLM3 디렉터리는 structured output과 `--lang-bias`를 쓸 수 없습니다. SentencePiece backend에 이를 추가하는 것은 범위 밖이었습니다.
- 이 변경은 OpenXLA에서 실행하지 않았습니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 4 (이 보고서 제외) |
| 추가 줄 | +121 |
| 삭제 줄 | -25 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `fe08c2157` | fix | load InternLM3 ids from tokenizer.model |
| `6034df4cc` | merge | origin/main |
