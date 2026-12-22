# PR #4262 - ERNIE-4.5 token id를 tokenizer.model에서 읽기

**날짜**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4246을 닫음, epic #4242의 일부)
**언어**: Rust (tokenizer), Markdown (supported-models 문서)
**위험도**: 중간 (해당 디렉터리는 tokenizer backend가 바뀌고 structured output과 `--lang-bias`를 쓸 수 없게 됨. 다른 class는 `tokenizer.json`을 그대로 사용)

## 요약

`tokenizer.model` 옆에 손실이 있는 `tokenizer.json`을 둔 ERNIE-4.5 디렉터리는 MLX와 OpenXLA 두 backend에서 모두 잘못 tokenize되었습니다. 이제 기존 SentencePiece 경로로 `tokenizer.model`에서 id를 읽으며, 결과는 그 checkpoint의 slow `Ernie4_5_Tokenizer`와 일치합니다.

공개된 `mlx-community/ERNIE-4.5-0.3B-PT-4bit`는 `tokenizer.model`만 배포하므로 영향이 없었습니다. issue에 나온 사본은 로컬에서 다시 저장하면서 `tokenizer.json`이 생긴 것입니다. 성능은 측정하지 않았습니다.

## 1. 문제 정의

### 1.1 배경

`load_tokenizer`는 root의 `tokenizer.json`을 우선합니다. #4202 작업 중 발견한 issue(#4246)는 ERNIE-4.5가 공백을 `<0x20>` byte-fallback token으로 바꾸고 `<|begin_of_sentence|>`(id 100273)를 일반 조각으로 나눈다고 보고했습니다. chat template은 모든 대화를 이 token으로 시작하므로, 해당 디렉터리의 모든 prompt가 학습 분포를 벗어났습니다.

### 1.2 근본 원인

문제가 된 `tokenizer.json`은 checkpoint를 로컬에서 다시 저장할 때 생긴 것입니다. 공개된 0.3B checkpoint에는 이 파일이 없습니다.

| 다시 저장된 `tokenizer.json`의 특성 | 영향 |
|---|---|
| 공백을 `U+2581`로 바꾸지 않음 | 문장 안의 공백이 BPE byte fallback으로 감 |
| added token이 1019개가 아니라 3개 | `<\|begin_of_sentence\|>`가 added token으로 표시되지 않음 |
| merge가 93,592개 (Baidu의 fast tokenizer는 182,926개) | 단어가 다르게 분리됨 |

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|---|---|---|
| `tokenizer.model` 우선 적용이 다른 family의 id를 바꿈 | 높음 (모델 입력이 조용히 바뀜) | 낮음, class 목록에는 `Ernie4_5_Tokenizer`만 있음 |
| padding된 logit 행을 sampling하면 SentencePiece decode 전체가 실패 | 중간 (응답의 나머지가 비어 버릴 수 있음) | ERNIE-4.5에는 이런 행이 2120개 있음 |

## 2. 기술적 검토 사항

### 2.1 호환성 관점

SentencePiece backend로 전환되는 해당 디렉터리에서는 다음과 같이 동작합니다.

- structured output 요청은 이제 HTTP 400을 반환합니다.
- `mlxcel generate --lang-bias`는 오류를 반환합니다.
- server는 경고를 남기고 language bias를 무시합니다.

`tokenizer.model`만 있는 디렉터리는 원래 이렇게 동작했습니다. loader는 `tokenizer.json`을 무시할 때 log를 남기고, `docs/supported-models.md`에 이 제약을 적었습니다.

### 2.2 성능 관점

측정하지 않았습니다.

## 3. 기술적 선택과 그 이유

### 3.1 목록에 있는 class는 `tokenizer.model`을 load

| 방안 | 판단 |
|---|---|
| `tokenizer.json`의 normalizer와 added token을 메모리에서 수정 | 기각: merge도 빠져 있어 62개 텍스트 중 51개가 여전히 slow tokenizer와 다름 ("Hello"가 `H` + `ello`가 됨) |
| 두 파일이 모두 있는 모든 디렉터리에서 `tokenizer.model` 우선 | 다른 family의 id가 바뀜 |
| **선택: `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`의 class에만 우선 적용** | 목록에는 slow tokenizer가 SentencePiece model을 직접 실행하는 `Ernie4_5_Tokenizer`만 있음 |

나머지는 `SpAddedVocab`을 쓰는 기존 SentencePiece 경로가 처리합니다. 이 경로는 vocabulary에 이미 있는 id를 포함해 `added_tokens_decoder`의 모든 항목을 이미 match합니다. 목록에 오른 class는 structured output과 `--lang-bias`를 잃으므로, `tokenizer.json`을 slow tokenizer와 비교한 뒤에만 class를 추가해야 합니다.

### 3.2 decode에서 vocabulary에 없는 id 건너뛰기

SentencePiece decode는 이제 added token도 아니고 vocabulary 안에도 없는 id를 `tokenizers` backend처럼 버립니다. 이전에는 그런 id 하나 때문에 decode 전체가 실패했습니다.

### 3.3 token 길이마다 lookup 한 번

ERNIE-4.5의 added token 1019개는 모두 `<`로 시작합니다. `SpAddedVocab`은 `<`를 만날 때마다 이들을 모두 비교했지만, 이제는 서로 다른 token 길이마다 `by_content` lookup을 한 번씩, 긴 것부터 합니다. match 결과는 같습니다. 속도 영향은 측정하지 않았습니다.

## 4. 구현 상세

| 파일 | 변경 |
|---|---|
| `src/tokenizer/mod.rs` | `SP_CLASSES_PREFERRING_TOKENIZER_MODEL`, `prefers_sentencepiece_model`, `load_sentencepiece_tokenizer`(기존 fallback과 공유), `read_tokenizer_class`. decode는 vocabulary 밖 id를 건너뜀. `byte_fallback_ids` 주석 수정(단독 byte는 panic이 아니라 U+FFFD로 decode됨) |
| `src/tokenizer/sp_added_vocab.rs` | 첫 byte별 token index 목록을 `lengths_by_first_byte`로 교체 |
| `src/tokenizer/sp_added_vocab_tests.rs` | 새 test (5절) |
| `docs/supported-models.md` | ERNIE 4.5 항목에 동작 설명 추가 |

## 5. 검증

PR 본문에 기록된 내용입니다.

**`~/models` 아래 모든 tokenizer 디렉터리의 전후 비교**(303개 디렉터리, 텍스트 62개, encode mode 3가지): id와 decode 결과는 다시 저장된 0.3B ERNIE 디렉터리에서만 바뀌었습니다. 이 디렉터리의 텍스트 62개는 이제 모두 slow `Ernie4_5_Tokenizer`와 같고, 이전에는 61개가 달랐습니다. slow tokenizer와 Baidu의 `ERNIE-4.5-21B-A3B-PT` fast `tokenizer.json`은 62개 모두에서 일치하므로, 기준이 구현 하나에만 의존하지 않습니다. 공개된 0.3B 파일은 61개가 일치하며, 나머지 하나는 7절의 `<mask:7>` 경우입니다.

**Test:** 다운로드가 필요 없는 합성 re-save checkpoint, 다른 class와 `tokenizer.json`만 있는 디렉터리가 영향받지 않는지 확인, 두 ERNIE checkpoint의 고정 id, round trip, emoji 일부 decode, vocabulary 밖 id, 겹치는 added token. 기존 기대값은 바뀌지 않았습니다. GB10에서 `tokenizer::`가 통과했습니다(201 passed, 5 ignored). root crate와 `iree`를 켠 `mlxcel-xla`에서 clippy가 통과했습니다.

**실제 checkpoint:**

| 대상 | 결과 |
|---|---|
| 0.3B, `mlxcel generate`, MLX, "What is the capital of France?", greedy | "The capital of France is Paris, which is located in the northern part of the country." |
| 0.3B, 같은 prompt, CUDA의 OpenXLA | "country"까지 같고 그 뒤는 ", in the Seine River valley." MLX에서 이 위치의 "."와 ","는 정확히 동점(logprob 각 -1.0) |
| 21B 4-bit, MLX | 정확하게 답함 |
| 0.3B, `mlxcel serve` | byte-fallback emoji를 온전하게 stream |

## 6. 학습 포인트

- 변환된 `tokenizer.json`은 normalizer와 added token뿐 아니라 merge도 SentencePiece model과 다를 수 있으므로, 눈에 보이는 차이만 고치는 것으로는 부족합니다.
- 공개 checkpoint를 탓하기 전에 문제 파일의 출처를 확인해야 합니다. 이번에는 로컬에서 다시 저장한 것이었습니다.
- slow tokenizer를 기준으로 삼을 때 독립된 두 번째 구현(Baidu의 fast tokenizer)을 함께 확인하면 기준 자체의 오류를 막을 수 있습니다.

## 7. 후속 조치와 주의 사항

- 공개된 0.3B와 21B 4-bit checkpoint에서 `<mask:4>`부터 `<mask:7>`까지는 텍스트로 encode됩니다. 두 config는 이 token들을 `added_tokens_decoder`가 아니라 `sys_start_token` 형태의 key로만 선언하며, chat template은 이들을 쓰지 않습니다.
- 다시 저장한 InternLM3 디렉터리도 같은 종류의 손실이 있는 `tokenizer.json`을 가질 수 있습니다(62개 중 61개가 slow tokenizer와 다름). 이 PR은 다른 family의 id를 바꾸지 않아야 하므로 그대로 두었습니다.

## 8. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 4 (이 보고서 제외) |
| 추가 줄 | +261 |
| 삭제 줄 | -40 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `0ec744531` | fix | load ERNIE-4.5 ids from tokenizer.model |
| `7e28914bf` | fix | harden the SentencePiece path for ERNIE-4.5 |
| `58ec6ac08` | merge | origin/main |

`0ec744531`의 본문은 공개된 0.3B 저장소가 손실이 있는 `tokenizer.json`을 배포한다고 적었지만 사실이 아닙니다. 원인은 1.2절과 같으며, `7e28914bf`가 code 주석과 문서를 바로잡았습니다.
