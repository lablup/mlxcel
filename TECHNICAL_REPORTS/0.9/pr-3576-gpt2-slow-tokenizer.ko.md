# PR #3576: GPT-2 슬로우 파일(vocab.json + merges.txt)로 토크나이저 구성

**Date**: 2026-11-30
**Status**: PR open (#3569 종결). spark-102(GB10)에서 CPU와 CUDA 검증, Metal 빌드는 실행하지 않음

## 요약

`Nikity/lille-130m-instruct`는 `vocab.json`, `merges.txt`, `tokenizer_class: GPT2Tokenizer`만 제공하고 `tokenizer.json`이 없어서 로드가 `No tokenizer found`로 실패했습니다. 이 PR은 transformers의 `GPT2Tokenizer`를 따르는 GPT-2 슬로우 파일 빌더를 추가합니다. 빌더는 `load_tokenizer`에서 마지막에 시도되고 `GPT2Tokenizer` / `GPT2TokenizerFast` 클래스에서만 동작합니다. 인코딩은 transformers 5.24.1 기준 28개 프롬프트 중 28개가 일치하고 `mlx-community/lille-130m-instruct-8bit`의 `tokenizer.json`과도 일치하며, 디코드는 56개 검사 중 56개가 일치합니다. Qwen2 경로는 새 헬퍼를 공유하되 동작과 에러 메시지가 그대로입니다.

## 1. 문제 정의

### 1.1 원인

`src/tokenizer/mod.rs`의 `vocab.json + merges.txt` 폴백은 Qwen2 전용이었습니다. `is_qwen2_slow_tokenizer_dir`은 `Qwen2Tokenizer` / `Qwen2TokenizerFast`만 받아들이고, 기존 테스트는 `GPT2Tokenizer` 디렉터리가 거부됨을 단언합니다. 이 거부는 올바릅니다. `build_qwen2_bpe_tokenizer`는 NFC와 Qwen2 분할 정규식을 적용하므로 GPT-2 텍스트가 다르게 토큰화됩니다. 또한 base vocab 안의 id를 주장하는 added token을 모두 거부하는데, Lille의 특수 토큰 5개(id 32763..32767)는 이미 `vocab.json`에 같은 id로 들어 있습니다.

### 1.2 영향

`docs/supported-models.md`는 사용자에게 `tokenizer.json`을 직접 복사해 넣으라고 안내했습니다. main에서 `tokenizer.json`이 없는 뷰로 `MLXCEL_DEVICE=cpu mlxcel generate -m <view> -p Hello`를 실행하면 `No tokenizer found in ...`가 출력되었습니다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `src/tokenizer/mod.rs` | `is_gpt2_slow_tokenizer_dir`, `build_gpt2_bpe_tokenizer` 추가, `load_tokenizer` 끝에 GPT-2 폴백. |
| `src/tokenizer/mod.rs` (공유) | `build_slow_byte_level_bpe`(vocab/merges 파싱, `validate_dense_vocab_ids`, BPE 모델), `register_slow_added_tokens`(정렬된 배치 등록과 선언 id 검사), `tokenizer_config_bool`. Qwen2 빌더는 `InVocabAddedTokens::Refuse`로 이를 사용. |
| `tests/gpt2_slow_tokenizer_parity.rs` (신규) | transformers id 대비 패리티, `tokenizer.json` 빌드 대비 패리티, `added_tokens_decoder` 없이도 특수 토큰이 분리되는지 검사. |
| `tests/fixtures/` | `generate_lille_tokenizer_fixture.py`와 `lille_tokenizer/transformers_ids.json`(프롬프트 28개). |
| `docs/supported-models.md` | `tokenizer.json` 복사 우회 안내를 슬로우 파일 경로 설명으로 교체. `No tokenizer found` 메시지가 허용되는 `tokenizer_class` 값을 명시. |

5개 파일, +1833 / -63 줄(머지 베이스 대비).

## 3. 기술적 선택과 그 이유

### 3.1 Qwen2 빌더가 아니라 transformers의 `GPT2Tokenizer`를 따름

빌더는 transformers 5.x가 만드는 구성과 같습니다. 노멀라이저 없는 byte-level BPE, `ByteLevel(add_prefix_space, trim_offsets=true, use_regex=true)` 프리토크나이저와 디코더, `ByteLevel(trim_offsets=false)` 포스트프로세서입니다. `add_bos_token` 또는 `add_eos_token`이 true이면 `update_post_processor`의 `TemplateProcessing`(`{bos:0 }$A:0{ eos:0}`, 쌍은 `{ bos:1} $B:1{ eos:1}` 추가)을 만듭니다. `add_prefix_space`, `add_bos_token`, `add_eos_token`은 `tokenizer_config.json`에서 읽고 기본값은 `false`입니다. Lille은 `add_prefix_space: true`이므로 `Hello`가 `ĠHello`(18435)가 됩니다. 토큰이 `null`인 플래그는 transformers처럼 경고와 함께 버리고, vocab에 없는 BOS/EOS가 선언되면 새 id를 주지 않고 거부합니다.

### 3.2 헬퍼는 공유하고 in-vocab 정책은 분리

대안은 Qwen2 빌더를 복사하거나 그 검사를 완화하는 것입니다. 이 PR은 공유 헬퍼를 추출하고 `InVocabAddedTokens` 정책을 인자로 넘깁니다. Qwen2는 `Refuse`를 유지합니다. GPT-2는 `AcceptSameEntry`를 쓰며, base vocab 안의 added token은 `vocab.json`이 같은 내용을 같은 id에 매핑할 때만 받아들이고 그 외에는 충돌을 명시한 메시지와 함께 거부합니다.

### 3.3 감지는 마지막에 실행하고 클래스를 요구

GPT-2 폴백은 다른 모든 포맷과 모델 타입별 원격 토크나이저 폴백(moondream3) 뒤에, `tokenizer_class`가 GPT-2일 때만 시도됩니다. 따라서 기존 로더가 처리하는 디렉터리를 가로채지 않습니다. 파일 쌍은 있지만 클래스가 없는 디렉터리는 여전히 거부됩니다.

### 3.4 vocab의 이름 있는 특수 토큰 등록

`GPT2Tokenizer`처럼 `bos_token`, `eos_token`, `unk_token`(각각 기본값 `<|endoftext|>`), `pad_token`, `additional_special_tokens`를 `added_tokens_decoder`가 다루지 않은 경우 `vocab.json`의 id로 특수 토큰으로 등록합니다. 이것이 없으면 `added_tokens_decoder`가 없는 체크포인트에서 `<|endoftext|>`가 텍스트 안에서 BPE로 쪼개집니다. 출처는 transformers 5.x를 따릅니다. `tokenizer_config.json`이 기본이고, 설정에 `added_tokens_decoder`가 없을 때만 `special_tokens_map.json`이 덮어씁니다. 비어 있지 않은 `extra_special_tokens` 리스트는 `additional_special_tokens`를 대체하고, dict이면 값들을 사용합니다. `vocab.json`에 없는 이름 있는 토큰은 id를 만들어 내지 않고 경고와 함께 건너뜁니다.

### 3.5 보안 리뷰 수정: 조각으로 템플릿 구성

보안 리뷰가 MEDIUM 이슈 하나를 찾았고 `2c2b3f97`에서 수정했습니다. BOS/EOS 포스트프로세서가 템플릿 문자열로 만들어져서, `bos_token` 또는 `eos_token`이 `$A`나 `$B`이면 두 번째 시퀀스 참조가 되어 모든 인코딩이 (특수 토큰 유무와 관계없이) 조용히 중복되었고, 공백이나 `:`가 든 토큰은 로드에 실패했습니다. 이제 템플릿은 구조화된 `Piece` 값으로 만들어 토큰 텍스트가 리터럴로 취급됩니다. `gpt2_slow_tokenizer_template_treats_bos_eos_text_literally`는 문자열 템플릿으로 되돌리면 실패합니다.

## 4. 결과

### 4.1 패리티

- 이슈의 레퍼런스 인코딩 4개(transformers 5.24.1)가 일치: `Hello` -> `[18435]`, `Hello, world!` -> `[18435, 11, 995, 0]`, `<|user|>Hi there<|assistant|>` -> `[32766, 15902, 612, 32765]`, `naïve café 123` -> `[12385, 26884, 303, 19945, 2634, 17031]`.
- 픽스처(슬로우 파일만으로 transformers 5.24.1 / tokenizers 0.23.3 `GPT2Tokenizer` 실행)는 프롬프트 28개를 담습니다. 유니코드, 이모지, CJK, 한국어, NBSP / em space / zero-width space, 공백 연속, 탭, CRLF, 개행, 텍스트에 끼워 넣거나 띄어 쓴 특수 토큰, 빈 입력과 공백만 있는 입력을 포함합니다. id는 특수 토큰 없이와 있이 모두 28/28 일치합니다. `skip_special_tokens` 유무에 따른 디코드는 56/56 일치합니다.
- 같은 테스트가 슬로우 빌드를 `mlx-community/lille-130m-instruct-8bit`의 `tokenizer.json`과 28개 프롬프트 전부에서 비교하며, id와 디코드 문자열이 일치하고 둘 다 32768 엔트리 vocab을 보고합니다.
- Lille 설정에서 `added_tokens_decoder`를 제거해도 transformers와 mlxcel이 같은 28개 결과를 냅니다.
- `tokenizer.json`이 없는 뷰에서 `MLXCEL_DEVICE=cpu mlxcel generate`는 `Hello`에 대해 `Hello! How can I assist you today`를 출력합니다. `-t 0`에서 `What is the capital of France?`는 슬로우 전용 뷰와 원본 디렉터리에서 동일한 출력을 냅니다.

### 4.2 테스트

신규 단위 테스트: `load_tokenizer_builds_a_gpt2_slow_tokenizer`, `gpt2_slow_tokenizer_honors_prefix_space_bos_and_in_vocab_specials`, `gpt2_slow_tokenizer_refuses_conflicting_in_vocab_added_tokens`, `gpt2_slow_tokenizer_registers_named_specials_from_the_vocab`, `gpt2_slow_tokenizer_honors_add_eos_and_the_legacy_special_tokens_map`, `gpt2_slow_tokenizer_template_treats_bos_eos_text_literally`. 되돌림 검사: 폴백을 끄면 신규 단위 테스트 전부와 Lille 패리티 테스트 둘 다 실패하고, GPT-2를 `Refuse`로 바꾸면 Lille 패리티 테스트 둘이 실패하며, `add_eos_token` 또는 이름 있는 특수 토큰 등록을 끄면 해당 테스트가 실패합니다.

spark-102(GB10, `--features cuda`)에서 실행: `--lib tokenizer::`(보안 수정 후 156 통과), `MLXCEL_REQUIRE_MODELS=1`로 `--test gpt2_slow_tokenizer_parity`(3 통과, 스킵 없음), `--bin mlxcel`(363 통과), clippy `-D warnings`, fmt, `scripts/ci` 계약 검사.

### 4.3 리뷰 결과

- transformers 5.24.1 소스 대비 독립 리뷰는 CRITICAL/HIGH 이슈를 찾지 못했고, Lille가 거치지 않는 설정 케이스 4개를 `ac5d654f`에서 수정했습니다. `add_eos_token` 무시, `special_tokens_map.json` 우선순위, `extra_special_tokens` 미반영, bos가 `null`일 때 `add_bos_token`이 로드를 실패시키는 문제입니다.
- 보안·성능 리뷰는 위 MEDIUM 외에는 이슈를 찾지 못했습니다. 조작된 `vocab.json`, `merges.txt`, `added_tokens_decoder` 입력(u32::MAX 또는 음수 id, 희소 또는 중복 id, 빈 내용, 중복 added 내용, 잘못된 merge 줄, 객체가 아닌 설정, 문자열이 아닌 토큰 값)은 패닉 없이 에러를 반환합니다. 할당은 파일 크기에 선형입니다.

## 5. 한계

- **Metal 미실행.** 토큰화는 CPU 전용이라 Metal 고유 요소는 없지만, 이 호스트에서 Metal 빌드는 실행하지 않았습니다.
- **특수 토큰이 사용자 텍스트에서도 매칭.** 체크포인트가 선언한 특수 토큰과 in-vocab added token은 transformers와 `tokenizer.json` 경로처럼 사용자 텍스트에서도 매칭됩니다(LOW, 변경 없음).
- **설정 반복 파싱.** `tokenizer_config.json`을 로드당 약 6번 파싱합니다(LOW, 변경 없음).
- **패리티 범위.** 패리티 데이터는 Lille와 설정 분기용 토이 픽스처를 다루며, 다른 GPT-2 슬로우 파일 체크포인트는 테스트하지 않았습니다.
- **`tokenizer_class`가 없는 GPT-2 슬로우 파일 디렉터리는 여전히 거부됩니다.**

## 6. 학습 포인트

- 템플릿 토큰 텍스트가 체크포인트에서 오면 문자열 보간으로 프로세서 템플릿을 만들지 않습니다. `$A`와 `$B`는 템플릿 문법이므로 구조화된 조각으로 구성합니다.
- 두 토크나이저 계열이 정당하게 다른 곳에는 공유 빌더에 명시적 정책 인자(`InVocabAddedTokens`)를 두어, 기존 계열이 동작과 테스트를 그대로 유지하게 합니다.
- 대상 체크포인트가 거치지 않는 설정 분기도 레퍼런스 구현과 대조해 검증합니다. 리뷰에서 그런 공백 4곳을 찾았습니다.

## 관련 커밋

| Hash | Type | Message |
|---|---|---|
| `60b99950` | fix | build a tokenizer from GPT-2 slow files |
| `47e7333f` | fix | register GPT-2 named specials held in vocab.json |
| `ac5d654f` | fix | match transformers for GPT-2 EOS and special-token sources |
| `2c2b3f97` | fix | build the GPT-2 BOS/EOS template from structured pieces |
