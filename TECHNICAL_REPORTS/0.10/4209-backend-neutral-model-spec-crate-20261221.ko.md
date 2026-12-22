# PR #4209 - 백엔드 중립 mlxcel-model-spec crate 추가

**날짜**: 2026-12-21
**상태**: 완료 (#4203 종료, 에픽 #4202의 1단계, 후속 #4206)
**언어**: Rust (새 workspace crate, mlxcel-core, mlxcel-xla, 루트 crate 로더), workflow와 Makefile 주석, 문서
**위험도**: 낮음 (옮긴 코드는 기존 경로에서 re-export되고, 동작 변화는 로드 가능한 체크포인트가 의존하지 않는 shard 이름 검사 두 곳의 강화뿐입니다)

## 요약

MLX 경로와 OpenXLA 백엔드는 텐서 런타임이 필요 없는 모델 정보를 각자 따로 갖고 있었습니다. 관대한 `config.json` 리더, LLaVA text config 기본값, Falcon-H1 muP 레이아웃 분류기, MLX 양자화 모드 이름, `model.safetensors.index.json`의 shard 이름 규칙이 그렇습니다. 이 PR은 `serde_json`에만 의존하는 leaf crate `src/lib/mlxcel-model-spec`를 추가하고 이 정보들을 그곳으로 옮깁니다. `mlxcel-core`, 루트 crate, `mlxcel-xla`가 모두 이 crate에 의존하며, 옮긴 항목은 전부 `pub use`로 기존 경로에서 그대로 접근할 수 있어 호출부는 바뀌지 않았습니다. 에픽 #4202의 후속 sub-issue(stop token #4190, 체크포인트 레이아웃 #4191, 양자화 모드 #4193, dense descriptor #4194)가 XLA 전용 resolver를 새로 쓰는 대신 기존 MLX 지식을 한곳으로 옮길 수 있도록 하는 기반입니다.

## 1. 문제 정의

`mlxcel-xla`는 `mlxcel-core`에 의존할 수 없습니다. core에는 MLX `cxx` bridge가 있고, XLA crate는 MLX C++ 없이 빌드와 테스트가 되어야 하기 때문입니다. 지금까지 유일한 예외는 core 안의 shapes-only 모듈 `falcon_h1_layout`이었고, 나머지는 사본으로 갈라져 있었습니다.

- `mlxcel-xla/src/hf_json.rs`와 `src/models/sanitize.rs`가 Python의 bare `Infinity`/`NaN` 토큰이 들어간 config를 서로 다른 방식으로 파싱했습니다.
- `mlxcel-xla/src/llava_text_defaults.rs`에 MLX LLaVA 로더도 필요로 하는 HF `LlamaConfig` 기본값이 있어서, 루트 crate가 `xla-backend` 뒤에서 XLA crate로부터 이를 가져왔습니다.
- shard 이름 검사 세 곳(core `validate_index_shards`, xla `index_shard_path`, SAM 3D `validate_headers`)이 규칙을 각자 다르게 적었고, `.`과 중첩 이름에 대한 판단이 일치하지 않았습니다.

에픽 #4202는 여러 XLA 계열에 stop token, 레이아웃, 양자화 해석을 추가할 예정입니다. 공유 위치가 없으면 그 하나하나가 MLX 모델에 이미 있는 로직의 두 번째 사본이 됩니다.

## 2. 변경 요약

| `mlxcel-model-spec` 모듈 | 출처 | 기존 경로 유지 방식 |
|---|---|---|
| `falcon_h1_layout` | `mlxcel-core/src/falcon_h1_layout.rs` (변경 없이 이동) | `mlxcel_core::falcon_h1_layout` re-export |
| `config` | `mlxcel-xla/src/hf_json.rs`의 `parse_hf_config_json`, `parse_hf_config_json_tracked`, `src/models/sanitize.rs`의 `sanitize_config_json` | `mlxcel_xla::parse_hf_config_json`, `crate::models::sanitize_config_json` |
| `config_defaults` | `mlxcel-xla/src/llava_text_defaults.rs` | `mlxcel_xla::` re-export, `src/loading/vlm_llava.rs`는 spec crate에서 직접 import |
| `quant` | `mlxcel-core` `hardware.rs`, `layers.rs`의 `QuantMode`, `SUPPORTED_QUANTIZATION_MODES`, `validate_quantization_mode`, `infer_quantization_mode` | `mlxcel_core::hardware::QuantMode`, `mlxcel_core::layers::*` |
| `shard` | 새 함수 `is_plain_shard_name` | core `validate_index_shards`, xla `index_shard_path`, SAM 3D `validate_headers`가 호출 |

단위 테스트는 코드와 함께 옮겼습니다(새 crate에 단위 테스트 19개, doc 테스트 3개). workspace 멤버가 여섯 개가 되었으므로 `Cargo.toml`, `Makefile`, `ci.yml`, `nightly-verify.yml`, `docs/installation.md`의 `--workspace` 관련 주석을 고쳤고, `docs/architecture.md`에 이 crate 절을 추가했습니다. CI job 로직은 바뀌지 않았습니다.

두 번째 커밋은 공개 API를 좁혔습니다. crate 밖에서 호출하는 곳이 없는 `quote_non_finite_json`은 다시 `pub(crate)`가 되었고, `parse_hf_config_json_tracked`는 `mlxcel-xla`의 `emitter/config.rs`와 `gemma3n_audio_config.rs`가 쓰므로 공개로 남기고 직접 테스트를 추가했습니다.

## 3. 기술적 선택과 그 이유

| 주제 | 선택 | 이유 |
|---|---|---|
| crate 형태 | `serde_json`만 의존하는 leaf | `cargo test -p mlxcel-model-spec`가 MLX 빌드 없이 몇 초 만에 돌고, `mlxcel-xla`가 core를 끌어오지 않고 읽을 수 있습니다. `cargo tree`로 의존성이 하나뿐임을 확인했습니다. |
| 호환성 | 모든 기존 경로에 `pub use` | 35개 파일 이동에서 호출부 변경이 없고, 후속 sub-issue가 호출부를 하나씩 옮길 수 있습니다. |
| core에 남긴 것 | `QuantModeSupport`, `quant_mode_support`, `_runnable` validator, `MlxArray`를 다루는 모든 것 | GPU 백엔드나 런타임에 의존합니다. 백엔드 중립인 것은 이름 집합과 순수 검사뿐입니다. |
| JSON 리더 두 개 | 합치지 않고 `config` 모듈 rustdoc에 이유를 기록 | `parse_hf_config_json`은 strict 파싱이 실패했을 때만 `Infinity`/`NaN`을 문자열로 감싸고, tracked 버전은 그 사실을 알려 리더가 거부할 수 있게 합니다. `sanitize_config_json`은 파싱 전에 문자열 리터럴 안까지 포함해 `1e38`/`0.0`으로 바꿉니다. 합치면 같은 config에서 한쪽 경로가 읽는 값이 바뀌고 `sanitize_config_json_replaces_non_standard_values`가 실패합니다. |
| shard 규칙 하나 | 정확히 하나의 `Component::Normal`, NUL 없음 | 기존 세 검사 중 가장 엄격한 것(XLA 쪽)입니다. 각 호출부는 자기 오류 메시지를 유지하므로 사용자에게 보이는 문구는 바뀌지 않았습니다. |

배제한 안: JSON 리더 통합(MLX config 값이 바뀜), `QuantModeSupport` 이동(백엔드 감지가 필요함), 루트 crate가 계속 `mlxcel-xla`에서 LLaVA 기본값을 가져오는 방식(MLX 로더가 선택적 백엔드 crate에 묶임).

## 4. 동작 변화

두 검사가 더 엄격해졌습니다. 둘 다 이전에 로드 가능했던 체크포인트에는 영향이 없습니다.

- **core `validate_index_shards`가 이제 `.`을 거부합니다.** 이전 검사는 component 개수와 `ParentDir`만 봤는데, `.`은 `CurDir` component 하나라서 통과했고 모델 디렉터리 자체로 해석되었을 것입니다. 실제 index에서 shard 이름이 `.`인 경우는 없습니다.
- **SAM 3D `validate_headers`가 이제 중첩 이름을 거부합니다.** 이전에는 `sub/model.safetensors`처럼 모든 component가 Normal인 경로를 받아들였습니다. SAM 3D 번들은 `load_weights_from_dir_index_filtered`로 가중치를 읽고, 이 함수는 이미 `validate_index_shards`에서 중첩 이름을 거부했으므로 그런 체크포인트는 원래 로드될 수 없었습니다.

## 5. shard 리더 감사

PR 본문에 `weight_map` 값을 경로로 바꾸는 테스트 외 리더가 모두 나열되어 있습니다. core, SAM 3D, XLA 로더는 이제 `is_plain_shard_name`을 공유합니다. `rfdetr`와 pipeline-parallel partial loader는 자체 단일 component 검사를, qwen4-exp 리더는 `resolve_contained`(모든 component가 Normal이고 canonicalize 후 포함 여부 확인)를 써서 모두 이름을 모델 디렉터리 안에 가둡니다. 검사가 없는 리더 세 곳(`cli/kv_fp8.rs` `read_checkpoint_kv_scales`, `qwen4_exp_ple_footprint.rs` `index_weight_bytes`, `ace_music/checkpoint.rs` `weight_files`)과 더 약한 검사를 하는 세 곳(`.`과 NUL을 허용하는 `downloader/completeness.rs`, `webui/catalog_fs.rs`, 중첩 이름을 허용하는 `deepseek_v41_engram_table.rs`)은 #4206(`type:security`)으로 등록했고 여기서는 일부러 고치지 않았습니다. 순수 리팩터와 별도 리뷰가 필요한 보안 변경을 섞지 않기 위해서입니다.

## 6. 검증

- `cargo test -p mlxcel-model-spec`: 단위 테스트 19개, doc 테스트 3개 통과.
- `cargo test -p mlxcel-xla --profile test-fast --lib`: MLIR golden을 포함해 636개 통과. `src/lib/mlxcel-xla/assets`가 main과 같으므로 emitter 출력은 바뀌지 않았습니다.
- CUDA의 mlxcel-core(`--test-threads=1`): `weights::`, `hardware::`, `layers::` 통과. 알려진 MLX CUDA `quantized_matmul` abort(#4173)만 예외입니다.
- `xla-backend`를 켠 CUDA 루트 crate: sanitize, Falcon-H1, SAM 3D, LLaVA, Gemma3, Llama3, Kimi-Linear, config field, embedding loader 모듈 통과. #4173 계열의 Kimi-Linear honest-pair 테스트 두 개는 건너뛰었습니다.
- spec crate, core, xla, 루트 crate에 대해 `-D warnings` clippy, `cargo fmt --check`, rustdoc `-D warnings` 모두 깨끗합니다.
- GB10 실제 체크포인트(release `cuda,xla-iree`, `--max-tokens 64 --temp 0`): OpenXLA 출력이 `falcon-h1-tiny-90m-instruct-4bit`, `qwen3-0.6b-4bit`, `llava-interleave-qwen-0.5b-bf16`(텍스트와 이미지)에서 에픽 sweep 로그와 정확히 일치합니다. MLX 경로는 같은 체크포인트와, 옮긴 LLaVA 기본값을 거치는 `llava-1.5-7b-4bit` 이미지 입력에서 일관된 출력을 냅니다.

## 7. 알려진 한계와 후속 작업

- **#4206**: 5절의 검사가 없거나 약한 shard 리더 여섯 곳을 `is_plain_shard_name`으로 옮기는 작업이 남아 있습니다.
- **에픽 #4202**: 이 PR은 자리만 만듭니다. stop token 해석(#4190), 체크포인트 레이아웃 해석(#4191), XLA의 양자화 모드 강제(#4193), 선언형 dense descriptor(#4194)가 이 crate를 채우는 sub-issue이며, `mlxcel-xla`가 아니라 이 crate에 추가해야 합니다.
- **플랫폼 범위**: 위 로컬 실행은 GB10 CUDA에서만 했습니다. Metal과 CPU 전용 빌드, 그리고 현재 main을 merge한 뒤의 브랜치는 CI에 맡깁니다.
- **`config_defaults` 범위**: 아직 LLaVA `text_config` wrapper만 다룹니다. 다른 계열의 암묵적 HF 기본값은 원래 위치에 있습니다.
