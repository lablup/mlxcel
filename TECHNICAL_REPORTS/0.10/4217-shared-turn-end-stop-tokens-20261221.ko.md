# PR #4217 - 공유 테이블에서 채팅 턴 종료 정지 토큰 해석

**Date**: 2026-12-21
**Status**: Complete (closes #4190, 에픽 #4202의 일부, #4209의 spec 크레이트 위에 구축)
**Languages**: Rust (mlxcel-model-spec, 루트 크레이트 로더, MLX 모델 오버라이드 27개, mlxcel-xla 에미터)
**Risk Level**: Low (정지 집합은 늘어나기만 함, MLX 오버라이드 id는 테이블 기반 테스트로 고정, MiniCPM 변경은 스칼라 감지를 `model_type = "minicpm"`으로 좁힘)

## 요약

여러 채팅 체크포인트는 사이드카 파일에 `<eos>`나 `<|endoftext|>`만 선언하지만, 채팅 템플릿은 `<end_of_turn>`이나 `<|im_end|>`로 턴을 끝냅니다. MLX 경로는 모델별 `eos_token_ids` 오버라이드로 턴 종료 id를 알고 있었지만 OpenXLA 백엔드는 이 오버라이드에 접근할 수 없어서, XLA 생성은 턴 끝을 지나 토큰 상한까지 계속됐습니다. 이 PR은 그 id들을 `mlxcel_model_spec::stop_tokens`의 패밀리별 테이블로 옮기고, `loading::read_eos_token_ids` 안에서 토큰 문자열을 체크포인트의 토크나이저로 해석하며, 이전된 MLX 오버라이드도 같은 테이블을 읽게 합니다. 이제 XLA와 MLX는 같은 집합에서 멈추고, StableLM과 Falcon-Mamba는 두 경로 모두에서 `<|im_end|>`를 얻으며, XLA에서 `>`만 끝없이 디코딩하던 MiniCPM llama-format 체크포인트는 정상적인 텍스트를 냅니다.

## 1. 문제 정의

GB10 OpenXLA 스윕에서 세 체크포인트가 올바르게 답한 뒤에도 생성을 멈추지 않았습니다. gemma-3-1b-it-4bit(`<end_of_turn>` 반복), stablelm-2-1_6b-chat-4bit와 falcon-mamba-7b-4bit-instruct(둘 다 `<|im_end|>`를 지나침)입니다. 세 경우 모두 `config.json`의 `eos_token_id`에 턴 종료 토큰이 없고, `tokenizer_config.json`의 `eos_token`은 텍스트 종료 토큰을 가리키며, `generation_config.json`이 없습니다.

`xla_stop_token_ids`는 이미 `read_eos_token_ids` 위의 `loading::merged_eos_token_ids`로 사이드카 id를 합치고 있었습니다. 빠진 id는 MLX 모델 구조체의 `fn eos_token_ids` 오버라이드에 있었기 때문에(`gemma3.rs`는 `vec![0, 1, 106]`을 반환) Gemma 3는 XLA에서만 넘쳤습니다. StableLM과 Mamba는 `config.json`에서만 id를 가져오므로, PR의 MLX 기준 측정은 이 둘이 MLX에서도 넘친다는 것을 확인했습니다. StableLM은 `<|im_end|>`를 출력하고 64토큰 상한까지 계속했고, Falcon-Mamba는 그것을 출력한 뒤 나중에 `<|end_of_text|>`에서 멈췄습니다.

같은 스윕에서 나온 XLA 결함 두 가지도 진단 범위에 들어 있었습니다. minicpm-2b-sft-4bit-llama-format-mlx는 `>` 토큰을 64개 냈고, phi-3-mini-4k는 손상된 토큰 하나를 냈습니다.

## 2. 변경 요약

- `src/lib/mlxcel-model-spec/src/stop_tokens.rs`(신규): `StopToken`은 `Token { text, canonical_id }` 또는 `LegacyId(id)`입니다. `family_stop_tokens(model_type)`는 에미터가 받아들이는 패밀리를 MLX 오버라이드가 보고하던 순서대로 항목에 매핑합니다. `resolve_stop_ids(declared, model_type, lookup)`는 선언된 id 뒤에 토크나이저 조회로 해석되는 패밀리 토큰을 중복 없이 붙여 반환하며, `LegacyId`는 절대 적용하지 않습니다. `canonical_stop_ids(model_type)`는 토크나이저가 없는 호출자를 위해 기준 어휘의 id를 반환합니다.
- `src/loading/stop_tokens.rs`(신규): `with_family_stop_ids`는 `sanitize_config_json`을 거쳐 `config.json`을 읽고, 최상위 `model_type`을, 그 값에 항목이 없으면 `text_config.model_type`을 고릅니다. 그런 다음 `added_tokens_decoder`에서, 그리고 거기서 패밀리 토큰이 빠졌을 때만 `tokenizer.json`의 `added_tokens`에서 내용-id 맵을 만들고 `resolve_stop_ids`를 호출합니다.
- `src/loading/mod.rs`: `read_eos_token_ids`가 `with_family_stop_ids`로 끝납니다. `tokenizer_json_added_tokens`를 `tokenizer_json_eos_token_ids`에서 분리해 두 리더가 하나의 `added_tokens` 파서를 공유합니다.
- MLX 모델 파일 27개(`gemma*.rs`, `qwen*.rs`, `phi3.rs`, `olmo*.rs`, `smollm3.rs`, `exaone.rs` 등): `eos_token_ids`의 하드코딩된 `vec![...]`가 `canonical_stop_ids("<family>")`로 바뀝니다.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: MiniCPM 스칼라(`scale_emb`, `scale_depth`, `dim_model_base`)는 `model_type == "minicpm"`일 때만 적용됩니다. `minicpm` 픽스처의 `config.json`은 이제 `model_type = "minicpm"`이며, 골든 출력은 바이트 단위로 동일합니다.
- `src/backend/xla.rs`: 문서 주석만 변경. `xla_stop_token_ids`는 이미 `read_eos_token_ids`를 거치고 있었습니다.
- 테스트: spec 크레이트의 `stop_tokens_tests.rs`(canonical id가 이전 오버라이드와 같음, Gemma 3와 ChatML 어휘, 어휘별 해석, legacy id 건너뛰기, 순서)와 `loading`의 테스트(Gemma 3, `config.json`의 NaN, `text_config`를 쓰는 래퍼, StableLM, Falcon-Mamba, 해석할 수 없는 패밀리).

## 3. 기술적 선택과 그 이유

**기준은 id가 아니라 토큰 문자열입니다.** id는 하나의 어휘 안에서만 의미가 있습니다. StableLM 2와 Falcon-Mamba instruct는 둘 다 `<|im_end|>`를 쓰지만 id는 각각 100278과 10입니다. 테이블을 문자열로 두고 체크포인트의 토크나이저로 해석하면, 어휘가 밀리거나 확장된 체크포인트가 다른 토큰의 id를 정지 id로 물려받는 일이 없습니다. MLX id 목록을 그대로 옮기는 대안은 이슈가 경고한 어휘 종속 id를 XLA에 그대로 넘겼을 것입니다.

**토큰마다 canonical id를 두되, MLX 오버라이드 전용입니다.** `LanguageModel::eos_token_ids`는 토크나이저 없이 실행되므로 문자열을 해석할 수 없습니다. 트레이트를 바꾸는 대신 각 `Token`이 패밀리 기준 어휘에서의 id를 갖고, `canonical_stop_ids`는 오버라이드가 이전에 하드코딩하던 값을 정확히 반환합니다. `canonical_ids_match_the_former_mlx_overrides`가 27개 모두를 고정합니다. MLX에서는 CLI와 서버가 이미 오버라이드와 `read_eos_token_ids`를 합치므로, 어휘가 기준과 다른 체크포인트는 이제 토크나이저로 해석된 id도 함께 얻습니다. 합치기는 추가만 합니다.

**`LegacyId`는 어떤 토큰도 뒷받침하지 않는 id 세 개를 유지합니다.** SmolLM3와 MiMo는 id 2를 보고하는데 이는 그 어휘에서 `#`이고, ExaOne은 id 0을 보고하는데 이는 `[PAD]`입니다. 이를 제거하면 정지 해석에 관한 PR에서 MLX 동작이 바뀌고, XLA에 적용하면 XLA가 문자 `#`에서 멈춥니다. 그래서 MLX 전용으로 남기고 후속 작업으로 기록했습니다.

**id가 서로 다른 ChatML 패밀리에는 `lookup_only`를 씁니다.** `canonical_id: None`은 토크나이저를 통해서만 적용된다는 뜻입니다. StableLM과 Falcon-Mamba가 MLX에 도달하는 경로가 이것입니다. 이들의 오버라이드는 config에서 파생되며 변경되지 않았고, `<|im_end|>`는 `read_eos_token_ids`를 통해 들어옵니다.

**추가 토큰만 조회합니다.** 턴 종료 토큰은 특수 토큰이므로 조회는 `added_tokens_decoder`와 `tokenizer.json`의 `added_tokens`만 읽고 어휘는 건너뜁니다. `tokenizer.json`은 디코더가 패밀리 문자열을 해석하지 못했을 때만, 그리고 테이블 항목이 있는 패밀리에 대해서만 읽으므로, 대부분의 로드는 작은 `config.json`과 `tokenizer_config.json`을 한 번 더 읽는 비용만 듭니다.

**MiniCPM 스칼라는 필드 존재가 아니라 `model_type`으로 판단합니다.** llama-format MiniCPM 변환본은 스칼라가 이미 가중치에 접혀 들어간 `LlamaForCausalLM`이며, 필드는 Transformers의 Llama와 MLX Llama가 무시하는 잔재입니다. 존재 여부로 감지하면 스칼라를 한 번 더 적용해 hidden state가 깨졌습니다. `model_type = "minicpm"`으로 제한하는 것이 참조 구현과 일치합니다. 대가는, 스칼라가 접히지 않은 가상의 `model_type = "llama"` 체크포인트가 이제 일반 Llama로 취급된다는 점인데, Transformers도 그렇게 취급합니다.

## 4. 동작 변경

- XLA generate와 serve가 Gemma 3에서는 `<end_of_turn>`, StableLM과 Falcon-Mamba에서는 `<|im_end|>`에서 `finish_reason: stop`으로 멈춥니다.
- MLX는 StableLM과 Falcon-Mamba에 대해 `<|im_end|>`를 얻고, 이전된 패밀리는 같은 오버라이드 id를 유지합니다.
- 이전된 패밀리의 XLA 정지 집합은 이제 해석 가능한 모든 항목을 포함합니다. 예를 들어 Gemma 3의 `<pad>`인데, MLX는 이미 여기서 멈추고 있었습니다.
- XLA 에미터는 더 이상 `model_type = "llama"` 설정에 MiniCPM 스칼라를 적용하지 않습니다. 이름이 바뀐 테스트 `minicpm_config_detects_scalars`가 두 경우를 모두 검사합니다.

## 5. 검증

- `cargo test -p mlxcel-model-spec`, `loading::`(511개 통과), `backend::xla`, `tokenizer::`, `mlxcel-xla`의 `validation::tests`와 `emitter::tests::minicpm_config_detects_scalars`.
- GB10에서 XLA generate와 serve, MLX generate가 턴 끝에서 멈춤: gemma-3-1b-it-4bit(43토큰), stablelm-2-1_6b-chat-4bit(54), falcon-mamba-7b-4bit-instruct(XLA 63, MLX 55).
- XLA의 minicpm이 MLX와 같은 텍스트를 내고, `scripts/xla/validate_arch.sh --device cuda`가 두 게이트를 모두 통과.

## 6. 알려진 한계와 후속 작업

- OpenXLA 에미터가 받아들이는 패밀리만 이전했습니다. PR 본문에는 아직 id를 하드코딩하는 다른 패밀리의 MLX 오버라이드 약 백 개가 나열되어 있으며, 에미터가 이들을 받아들일 때 테이블로 옮겨야 합니다.
- `LegacyId` 항목(SmolLM3, MiMo, ExaOne)은 MLX에서도 아마 틀렸습니다. 그 어휘에서 id 2는 `#`, id 0은 `[PAD]`입니다. 그 체크포인트들이 어디서 멈춰야 하는지는 여기서 검증하지 않았습니다.
- phi-3-mini-4k의 손상된 토큰(`Earth'seload`)은 MLX에서도 재현되므로 XLA 에미터 결함이 아니며 MiniCPM과 원인을 공유하지 않습니다. 기록만 하고 고치지 않았습니다.
- `loading::vlm::muse_glimmer::tests::muse_glimmer_video_markers_expand_to_timestamped_pair_blocks`는 GB10에서 단독 실행해도 CUDA illegal memory access로 중단됩니다. 정지 id와 무관하며 열린 문제로 남아 있습니다.
- `tokenizer.json`을 읽을 때는 `added_tokens`만 역직렬화하더라도 파일 전체를 메모리에 올립니다. 로드당 한 번, 디코더가 놓쳤을 때만 발생합니다.
