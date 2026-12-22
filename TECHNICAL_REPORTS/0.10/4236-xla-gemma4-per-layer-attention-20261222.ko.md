# PR #4236 - OpenXLA의 layer별 attention 테이블과 Gemma 4 dense 디코더

**날짜**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (#4199 stage 1을 닫음, epic #4202의 일부. stage 2와 3은 #4233과 #4234로 분리)
**언어**: Rust (공유 spec crate, OpenXLA emitter, config reader와 weight 목록, mlxcel-core re-export, MLX Gemma 4 모델), MLIR golden
**위험도**: 중간 (공유 attention core가 이제 모든 layer의 shape를 하나의 row로 읽음. 균일한 family의 golden은 바이트 단위로 동일하고, Gemma 4는 OpenXLA에서 서빙 가능해지지만 4-bit weight는 load 시 dequantize됨)

## 요약

공유 OpenXLA attention core는 모든 layer가 같은 head 크기, 같은 KV head 수, 같은 RoPE 테이블을 쓴다고 가정했기 때문에 Gemma 4(256 폭의 sliding head와, 자체 KV head 수를 가진 512 폭의 full head)를 거부했습니다. 이 PR은 core가 모든 layer에서 읽는 layer별 attention row인 `LayerAttn`(`src/lib/mlxcel-xla/src/emitter/layer_attn.rs`)을 추가하고, Gemma 4 dense 디코더(31B `gemma4`, 12B `gemma4_unified`)를 `MLXCEL_BACKEND=xla`의 generate와 serve에서 동작하게 합니다. 균일한 family는 테이블을 저장하지 않고 전역 config 필드에서 row를 만들기 때문에 기존 golden은 모두 바이트 단위로 동일합니다.

Gemma 4 layer 규칙은 `mlxcel_model_spec::gemma4_layout`으로 옮겨졌고 MLX Gemma 4 모델도 이제 이 모듈을 읽으므로, 두 backend가 같은 `config.json`에서 같은 layer 테이블을 만듭니다. GB10에서 gemma-4-12b-it-4bit는 MLX backend와 같은 token id 53개를 생성하고, gemma-4-31b-it-4bit는 처음 38개가 일치한 뒤 39번째 token에서 달라집니다. 26B MoE 레이아웃(#4233)과 E2B/E4B KV 공유 레이아웃(#4234)은 load 시 해당 issue를 명시한 오류로 거부됩니다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 OpenXLA family 지원 범위를 MLX backend가 서빙하는 범위까지 넓힙니다. Gemma 4는 `layer_types`로 각 layer를 `sliding_attention` 또는 `full_attention`으로 표시하는데, 두 종류는 window 외에도 다음이 다릅니다.

| 필드 | Sliding layer | Full layer |
|---|---|---|
| Head 크기 | `head_dim` (12B, 31B 모두 256) | `global_head_dim` (512) |
| KV head | `num_key_value_heads` | `num_global_key_value_heads` |
| Value | `v_proj` | `attention_k_eq_v`이면 key projection (`v_proj` tensor 없음) |
| RoPE | sliding `rope_theta`의 plain RoPE | full `rope_theta`의 proportional partial RoPE |

block은 또한 각 value head를 weight 없는 RMSNorm으로 정규화하고, 각 layer 출력에 학습된 `[1]` scalar를 곱하며, unit attention scale을 쓰고(query와 key는 head별로 RMS 정규화됨), 최종 logit에 soft-cap을 적용합니다.

### 1.2 기존 문제

- **모든 layer에 하나의 shape**: `Config`에는 `head_dim`, `n_kv`, `rotary_width()`가 하나씩만 있었고, `emitter/model.rs`의 projection, RoPE, cache 갱신, score, context 코드가 이를 직접 읽었습니다.
- **Proportional RoPE 없음**: `rope_type: "proportional"`은 `rope_config.rs`에서 거부되었습니다.
- **Layer 규칙이 한 backend에만 있음**: MLX 모델(`src/models/gemma4.rs`)이 head 크기, KV head, K=V, window, KV 공유 원천, MLP 폭을 inline으로 계산했기 때문에, OpenXLA reader를 만들면 두 번째 사본이 생길 상황이었습니다.
- **12B checkpoint에서 serve 종료**: serve worker가 모든 checkpoint에 Gemma 3n audio tower를 요구했고, 12B config의 `gemma4_unified_audio` tower 때문에 이 검사가 실패했습니다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| core가 row를 읽기 시작하면서 균일한 family의 graph가 바뀜 | 높음 | 낮음 (기존 golden 모두 바이트 단위로 동일, `registered_fixtures_are_byte_exact`와 `emit_all_reproduces_registered_goldens` 통과) |
| OpenXLA와 MLX가 Gemma 4 layer shape에 대해 다른 결과를 냄 | 높음 | 낮음 (두 backend가 하나의 spec 모듈을 읽음. review에서 MLX 결과를 main과 비교함) |
| 어떤 graph도 구현하지 않는 descriptor 필드(KV 공유)가 설정됨 | 높음 | review 후 낮음 (parse 시 거부) |
| 잘못된 config가 cache 폭을 wrap시킴 | 중간 | review 후 낮음 (head 크기 상한, 곱의 overflow 검사) |

## 2. 기술 검토

### 2.1 보안

config는 신뢰할 수 없는 입력입니다. 두 차례의 review(구현 review, 이어서 head `3bf8be403`에서 보안 및 성능 review)에서 CRITICAL이나 HIGH는 없었습니다. 모든 shape가 정적 MLIR 타입이 되고 runtime이 그 타입으로 buffer 크기를 정하므로, 악의적인 config가 일으킬 수 있는 최악의 결과는 load 중 panic이나 abort입니다. MEDIUM 세 건은 branch에서 수정되었습니다.

| 발견 사항 | 심각도 | 상태 |
|---|---|---|
| `kv_source`는 검증되지만 어떤 graph도 읽지 않아, donor를 지정한 row도 자기 K/V를 projection함 | MEDIUM | 수정 (`3bf8be403`): `validate_layer_attn`이 source가 있는 row를 #4234를 명시하며 거부 |
| `n_kv * head_dim`을 검사하지 않아, `global_head_dim = 2^62`이면 release build에서 full layer 폭이 0으로 wrap되고 `cache_dim()`이 조용히 sliding 폭이 됨 | MEDIUM | 수정 (`42b71e0fc`): head 크기 상한 `MAX_LAYER_HEAD_DIM = 16384`, `n_q * head_dim`과 `n_kv * head_dim`은 `checked_mul`. 오류에 layer 번호 포함 |
| `proportional`이 모든 family에서 허용되어, partial factor가 있는 Llama config는 거부되는 대신 factor가 두 번 적용됨 | MEDIUM | 수정 (`42b71e0fc`): `model_type`이 `gemma4_text` 또는 `gemma4_unified_text`일 때만 허용 |

남은 LOW 항목은 8절에 있습니다.

### 2.2 성능

처리량은 측정하지 않았습니다. 알려져 있고 stage 1에서 받아들인 비용이 두 가지 있습니다.

- **Gemma 4에서는 packed quant가 꺼져 있습니다.** K=V layer에는 value projection이 없기 때문에 `Config`는 테이블이 저장된 config를 fused q/k/v packed dispatch에서 제외합니다. 따라서 `MLXCEL_XLA_QUANT=packed`와 `native`는 load 시 4-bit weight를 dequantize하는 경로로 돌아가고, 상주 weight 메모리는 packed 크기가 아니라 dequantize된 크기입니다.
- **Cache row는 가장 넓은 layer에 맞춰 padding됩니다.** 31B: sliding row 폭은 16 x 256 = 4096이고, 60개 layer 중 full layer 10개는 그중 4 x 512 = 2048만 씁니다. 12B: row 폭은 2048이고 48개 중 full layer 12개는 512만 씁니다. 31B cache의 약 8%, 12B cache의 약 19%가 쓰이지 않습니다.

### 2.3 호환성 및 의존성

- **Breaking change**: 없음. `mlxcel_core::gemma4_per_layer`는 re-export(`pub use mlxcel_model_spec::{gemma4_layout, gemma4_per_layer}`)로 경로가 유지되고, 모듈 자체는 spec crate로 옮겨졌습니다.
- **MLX 동작**: 유효한 config에서는 변경 없음. `src/models/gemma4.rs`는 이제 head 크기, KV head, K=V, window, KV 공유 원천, donor 표시, MLP 폭을 `Gemma4Geometry`로 구하고, `rope_proportional.rs`는 회전 pair 수를 `gemma4_layout::proportional_rope_pairs`에서 가져옵니다. 잘못된 config에서는 경계 하나가 다릅니다(8절).
- **Stop token**: 추가 없음. instruct checkpoint는 `eos_token_id: [1, 106, 50]`을 선언하고, 106이 `<turn|>`입니다.
- **문서**: mlxcel-xla README에 "Per-layer attention table and Gemma 4" 절이 추가되고, `docs/supported-models.md`에 OpenXLA의 Gemma 4 dense가 기재됩니다.
- **새 의존성**: 없음.

### 2.4 코드 품질

- `layer_attn.rs`(267줄)에는 row, 균일 row 합성, cache row 계산, 테이블별 RoPE 폭과 head 크기, 그리고 `Config::from_json_str`이 매 parse마다 호출하는 `validate_layer_attn`이 있습니다.
- `gemma4_config.rs`(140줄)는 `Gemma4LayerFacts`를 `LayerAttn`으로 옮기고 block 부가 요소를 설정할 뿐, 자체 layer 규칙은 없습니다.
- `last_axis_rms`를 공유 q/k norm에서 분리해 weight 없는 value norm에 재사용했습니다.
- 테스트: `emitter::layer_attn::tests` 7개, `emitter::gemma4_config::tests` 7개, spec crate의 `gemma4_layout_tests` 6개, `dense_fixture!(GEMMA4, "gemma4", true)`를 통한 decode와 prefill golden, `gemma4_wrappers_have_no_gemma3n_audio_tower`, `rope_tests::proportional_rope_is_gemma4_only`. 모두 main에서는 실패하며, 기존 기대값은 바뀌지 않았습니다.

## 3. 기술적 선택과 그 이유

### 3.1 범용 layer별 row, 균일 family는 합성

**배경:** Gemma 4는 layer마다 head 크기와 KV head 수가 다른 첫 family이지만, gpt-oss의 교대 schedule과 이후 E2B/E4B 공유도 같은 종류의 기술이 필요합니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| `model.rs` 안에 Gemma 4 분기 | diff가 작음 | 이후 heterogeneous family마다 공유 core에 분기가 늘어남 |
| 모든 family가 테이블을 저장 | 코드 경로 하나 | 모든 golden이 바뀜. 동작 변화 없이 review 범위만 커짐 |
| **선택: `Config::layer_attn(li)`가 저장된 row를 돌려주거나 전역 필드로 만듦** | core가 shape를 한 곳에서 읽음. 균일 graph는 바이트 단위로 동일 | row를 만드는 방법이 둘이라 일치해야 함(균일 row 테스트가 고정) |

**이유:** golden이 바이트 단위로 동일하다는 사실이 core 리팩터가 기존 family를 하나도 움직이지 않았다는 증거이고, 모든 family에 테이블을 저장하는 방식으로는 이 증거를 얻을 수 없습니다.

### 3.2 하나의 padding된 KV cache, MLA와 같은 계약

**배경:** 이제 layer마다 `n_kv * head_dim` 폭이 다릅니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 서로 다른 layer shape마다 cache tensor 하나 | padding 없음 | runtime cache 계약(할당, paging, serve batching)이 바뀜 |
| **선택: `[layers, cap, 1, max(n_kv * head_dim)]` tensor 하나, 각 layer는 자기 prefix 사용** | runtime 변경 없음. MLA가 이미 `cache_heads = 1`과 packed row를 씀 | padding (2.2절) |

테이블이 저장되어 있으면 `Config::cache_heads()`는 1을, `cache_dim()`은 가장 넓은 폭을 돌려주고, `kv_row_dims(li)`가 각 layer에 `(1, n_kv * head_dim)` slice를 줍니다.

### 3.3 Layer 사실을 spec crate에 둠

**배경:** OpenXLA에는 MLX 모델이 이미 적용하던 규칙이 그대로 필요합니다.

**선택:** 규칙을 `mlxcel_model_spec::gemma4_layout`(`Gemma4Geometry`, `Gemma4LayerFacts`, `Gemma4TextGeometry`, `proportional_rope_pairs`, `default_rope_dims`)으로 옮기고 두 backend가 이를 호출하게 했습니다. `falcon_h1_layout`의 선례를 따른 것입니다. emitter에 두 번째 사본을 두면 config 필드가 처음 추가될 때 어긋납니다.

### 3.4 Proportional RoPE: head 전체를 덮고 꼬리는 주파수 0인 테이블

Gemma 4 full layer는 주파수 지수를 head 전체로 정규화하고(`theta^-(2i / head_dim)`), 앞쪽 `floor(partial_rotary_factor * head_dim / 2)`개 pair만 회전합니다. `RopeScaling::Proportional`은 head 전체를 덮는 테이블을 만들고 나머지 pair에 주파수 0을 주므로 `cos = 1`, `sin = 0`이 되어 해당 차원은 그대로 통과합니다. partial 폭만 회전하면서 지수를 그 partial 폭으로 정규화하면 주파수가 달라집니다. 다른 family에서는 `rotary_width()`에 partial factor가 이미 들어 있을 수 있으므로 이 방식은 Gemma 4 text 디코더로 제한됩니다.

### 3.5 Issue의 크기 규칙에 따른 분리

stage 1만으로 golden을 빼고 약 2000줄이라, 26B-A4B MoE block은 #4233으로, E2B/E4B KV 공유와 layer별 input embedding(그리고 Gemma 3n 추출)은 #4234로 나뉘었습니다. 둘 다 load 시 이름으로 거부됩니다. `enable_moe_block = true`는 #4233을, `num_kv_shared_layers > 0` 또는 `hidden_size_per_layer_input > 0`은 #4234를 명시합니다. `kv_source` 필드는 #4234가 row 모양을 바꾸지 않고 채울 수 있도록 `LayerAttn`에 남아 있지만, graph가 읽기 전까지는 validator가 거부합니다.

## 4. 구현 세부사항

```
config.json (gemma4 / gemma4_unified wrapper)
  -> text_config (gemma4_text / gemma4_unified_text)
  -> dense family row "Gemma 4" (emitter/dense_family.rs, facts spec::GEMMA4)
       -> reader gemma4_config::gemma4
            -> mlxcel_model_spec::gemma4_layout::Gemma4TextGeometry  <- src/models/gemma4.rs도 읽음
            -> Vec<LayerAttn> + value_norm, layer_scalar, embed scale, GeGLU, softcap, unit scale
  -> Config::validate_layer_attn
  -> emitter/model.rs가 projection, RoPE, cache slice, score, context에서 c.layer_attn(li)를 읽음
```

- **Projection**: K=V row는 `wv`를 받지 않습니다. `project_qk_shared_value`가 key projection을 reshape하고 value로 복제합니다. `weights.rs`는 해당 layer의 `v_proj`를 건너뛰고 bias 뒤에 `layer_scalar`를 붙입니다.
- **RoPE**: `rope_table_width(id)`와 `rope_table_head_dim(id)`가 두 테이블(`Global`, `Local`) 각각의 폭을 줍니다. validator는 한 테이블을 쓰는 layer들이 head 크기와 rotary 폭을 공유하도록 요구합니다.
- **Value norm과 layer scalar**: cache에 쓰기 전 value에 `last_axis_rms`를 적용하고, layer 출력(residual 포함)에 broadcast한 scalar를 곱합니다.
- **Graph 종류**: single decode, ragged decode, prefill이 테이블을 지원합니다. 대체된 uniform batched decode graph는 저장된 테이블을 거부하고, serve는 ragged graph로 decode합니다.
- **Serve 수정**: `Gemma3nXlaAudioConfig::from_json_str`이 root가 `gemma4` 또는 `gemma4_unified`이면 `None`을 돌려주므로, 12B wrapper의 자체 audio tower가 더 이상 Gemma 3n 검사에 닿지 않습니다.
- **Golden**: `assets/gemma4/config.json`은 4-layer 장난감 config(sliding, full, sliding, full)로, K=V와 full layer의 factor 0.25 proportional RoPE를 포함하며 decode/prefill MLIR golden이 있습니다.

## 5. 검증

PR 본문에 보고된 내용입니다. GB10, `MLXCEL_XLA_DEVICE=cuda`, `--max-tokens 64 --temp 0`.

| Checkpoint | 결과 |
|---|---|
| gemma-4-12b-it-4bit | 문장이 자연스럽고 53 token 후 end of turn에서 멈춤. token id 53개 중 53개가 MLX backend와 같음. serve는 chat 요청 두 개에 `finish_reason: stop`과 같은 텍스트로 응답. main 병합(#4231, #4232) 후에도 같은 id 53개. |
| gemma-4-31b-it-4bit | 문장이 자연스럽고 39 token 후 멈춤. 처음 38개 id가 MLX와 같음. 39번째 token이 XLA는 ".", MLX는 ","이고, MLX는 이후 10 token을 더 생성. serve는 chat 요청 두 개에 `finish_reason: stop`으로 응답. |
| gemma-4-31b-it-nvfp4 | quantization gate가 1.5초(main 병합 후 1.2초) 만에 거부: `quant_method "modelopt" is not supported on the OpenXLA backend`. |

31B의 분기는 조사하지 않았습니다. 두 출력 모두 그 지점에서 문장을 끝내므로 "."와 ","의 near tie일 가능성이 있지만, logit 비교를 하지 않았으므로 확인된 것은 아닙니다.

`scripts/xla/validate_arch.sh`는 12B와 31B에서 두 실행 gate를 모두 통과했지만, 이 host에서는 보이는 것보다 약한 증거입니다. HF oracle venv가 없어서 oracle은 스크립트 자체의 XLA f32 CPU fallback이었습니다(31B는 f32 CPU 사본에 약 124 GB가 필요해 `cuda` device를 썼으므로 gate 1은 반복 실행 검사입니다). 또한 gate prompt는 이 tokenizer 파일이 빠뜨리는 BOS token 없이 tokenize되어, 그 continuation은 의미 있는 텍스트가 아니라 device 간, batched와 single 간 동일성 검사일 뿐입니다. 정확성에 대한 독립 기준은 위의 MLX token id 비교입니다.

보고된 unit 및 lint 실행: `emitter::`, `validation::`, `weights::`, `gemma4` 범위의 `cargo test -p mlxcel-xla --lib`(521), `cargo test -p mlxcel-model-spec`(92), CUDA에서 root crate `gemma4`(323), mlxcel-core `rope_proportional` / `gemma4`(42). 네 crate에서 clippy `-D warnings`(mlxcel-xla는 `--release --features iree` 포함), `cargo fmt --check` 통과.

## 6. 학습 포인트

- **"테이블 있음"으로 분기하지 말고 기본 row를 합성합니다.** 균일한 경우를 같은 타입의 생성된 row로 만들면 core에서 전역 필드 읽기가 사라지고, 별도의 동등성 테스트 없이 바이트 단위로 동일한 golden이 리팩터를 확인해 줍니다.
- **Descriptor는 어떤 graph도 하지 않는 일을 광고하면 안 됩니다.** `kv_source`는 아무도 읽지 않는데 검증을 통과했습니다. parse 시 거부하면 조용히 수치가 틀어질 위험이 이름 있는 오류로 바뀝니다.
- **신뢰할 수 없는 config에서는 인자만이 아니라 곱을 제한합니다.** release와 test-fast profile은 정수 overflow를 조용히 wrap합니다. `checked_mul`과 상한이 조작된 head 크기가 cache 폭을 줄이는 것을 막습니다.
- **스크립트의 oracle이 자기 자신으로 fallback하면 token 일치가 더 강한 oracle입니다.** HF venv가 없고 BOS도 없으면 `validate_arch.sh`는 자기 일관성을 측정했고, MLX 비교가 정확성을 측정했습니다.

## 7. 변경 요약

| 영역 | 파일 | 변경 |
|---|---|---|
| Layer별 테이블 | `mlxcel-xla/src/emitter/layer_attn.rs`, `layer_attn_tests.rs` | `LayerAttn`, `AttnKind`, `RopeTableId`, 균일 합성, cache row 계산, `validate_layer_attn` |
| 공유 core | `emitter/model.rs`, `rope.rs`, `config.rs` | projection, RoPE, cache, score, context에서 row를 읽음. `RopeScaling::Proportional`. `layer_attn_table`, `value_norm`, `layer_scalar` 필드. 테이블이 있으면 packed 경로 제외 |
| Gemma 4 reader | `emitter/gemma4_config.rs`, `gemma4_config_tests.rs`, `dense_family.rs`, `rope_config.rs` | dense family row, wrapper 감지, #4233과 #4234를 명시하는 거부, proportional을 Gemma 4로 제한 |
| Spec crate | `mlxcel-model-spec/src/gemma4_layout.rs` (+tests), `gemma4_per_layer.rs` (이동), `dense_family.rs`, `lib.rs` | 두 backend가 공유하는 layer 사실과 `per_layer_config` 규칙. `GEMMA4` facts |
| MLX | `src/models/gemma4.rs`, `mlxcel-core/src/lib.rs`, `rope_proportional.rs` | `Gemma4Geometry`를 읽음. spec 모듈 re-export. 공유 pair 수 |
| Weight와 serve | `mlxcel-xla/src/weights.rs`, `gemma3n_audio_config.rs`, `validation.rs` | K=V layer에는 `v_proj` 없음, `layer_scalar`. Gemma 4 wrapper는 Gemma 3n tower 없음. golden fixture |
| Golden과 문서 | `assets/gemma4/*`, `mlxcel-xla/README.md`, `docs/supported-models.md` | 장난감 config와 decode/prefill MLIR. README 절 |

파일 32개, +3440 / -173 (추가분 대부분은 MLIR golden 두 개와 테스트).

## 8. 후속 조치

- **#4233**: Gemma 4 26B-A4B MoE block (layer마다 dense MLP와 routed GeGLU expert bank).
- **#4234**: E2B/E4B KV 공유와 layer별 input embedding, Gemma 3n 추출 포함. `kv_source`를 연결하고 그 거부를 제거해야 합니다.
- **저장된 테이블의 packed quant** (MEDIUM, 아직 issue 없음): K=V layer를 packed projection 경로에 올려 4-bit Gemma 4가 packed 상태로 남게 합니다. epic의 성능 단계 전에 issue로 등록할 만합니다.
- **31B 39번째 token**: 해당 step에서 XLA와 MLX logit을 비교해 near tie인지 확인하거나 배제합니다.
- review에서 남은 LOW 항목:
  - Gemma 4에서 XLA는 flat `text_config.rope_theta` / `rope_scaling`이 `rope_parameters.full_attention`보다 우선하지만(#4195 lift 규칙), MLX는 `rope_parameters`만 읽습니다. 둘 다 있고 서로 다른 config는 두 backend에서 다르게 decode됩니다. 공개된 checkpoint에는 `rope_parameters`만 있습니다.
  - `num_attention_heads = 0`이 `validate_layer_attn`을 통과합니다(0은 모든 KV head 수의 배수). 균일 family와 마찬가지로 weight shape에서 load가 실패합니다.
  - sliding layer의 `partial_rotary_factor`가 0이면 rotary 폭이 0이 되고 허용됩니다.
  - `Gemma4Geometry::first_kv_shared_layer_idx`는 MLX가 쓰던 `num_hidden_layers` 대신 `layer_types.len()`을 셉니다. 유효한 config에서는 같고(XLA reader가 검사), MLX `TextConfig`는 이를 강제하지 않습니다. 범위를 벗어난 layer는 이제 index panic이 아니라 오류입니다.
  - `AttnLayout::sink_logits`는 여전히 전역 `n_kv` / `group()`을 읽습니다. sink가 없는 Gemma 4에는 무해하지만, sink가 있는 테이블 family에는 layer별 row가 필요합니다.
  - 가장 넓은 layer에 맞춘 cache row padding (2.2절).
