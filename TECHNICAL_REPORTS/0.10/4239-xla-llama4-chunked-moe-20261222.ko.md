# PR #4239 - OpenXLA의 Llama 4 chunked attention과 top-1 routed MoE

**날짜**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (#4201을 닫음, epic #4202의 일부)
**언어**: Rust (공유 spec crate, OpenXLA emitter, config reader와 weight 목록, MLX Llama 4 모델), Python (fp32 oracle), MLIR golden
**위험도**: 중간 (모든 family의 graph가 지나가는 공유 attention core와 MoE block에 새 분기가 추가됨. 기존 golden은 바이트 단위로 동일)

## 요약

OpenXLA emitter는 `llama4`와 `llama4_text`를 거부했습니다. 이 PR은 Llama 4 text 디코더를 표준 디코더 경로로 읽어 `MLXCEL_BACKEND=xla`의 generate와 serve에서 동작하게 합니다. RoPE layer는 chunk 단위로 attention을 수행하고, NoPE layer는 전체 causal context를 보며 위치에 따라 query를 scale합니다. q/k norm은 weight 없는 head별 L2 norm이고, MoE router는 최상위 logit을 고른 뒤 그 sigmoid를 expert 입력에 곱합니다. vision tower는 읽지 않습니다.

GB10의 CUDA에서 전체 `llama-4-scout-17b-16e-instruct-4bit` checkpoint는 generate와 serve 모두 정상적인 텍스트를 생성하고, 이를 4 layer, 2 expert로 잘라낸 checkpoint는 Hugging Face fp32 대비 oracle gate 두 개를 모두 통과합니다. 처리량은 측정하지 않았습니다.

## 1. 문제 정의

Llama 4는 emitter에 해당 component가 없던 다섯 지점에서 Llama 디코더와 다릅니다.

| 기능 | 동작 |
|---|---|
| Attention schedule | RoPE layer는 `s <= pos`이고 `s / C == pos / C`인 key `s`만 봄 (`C = attention_chunk_size`). NoPE layer(`no_rope_layers[i] == 0`)는 전체 causal context를 봄 |
| Temperature tuning | NoPE layer는 q에 `log1p(floor((pos + 1) / floor_scale)) * attn_scale + 1`을 곱함 |
| q/k norm | `Llama4TextL2Norm`: weight 없음, RoPE 이후, RoPE layer에만 적용 |
| Router | raw logit 기준 top-k. `sigmoid(logit)`을 expert 입력에 곱하고, gate 없는 shared expert를 더함 |
| Dense layer | `interleave_moe_layer_step > 1`이면 MoE가 아닌 layer는 `intermediate_size_mlp` 크기의 MLP |

공개된 Scout 4-bit checkpoint는 57 GB이므로 expert bank는 packed 상태를 유지해야 합니다.

## 2. 기술 검토

### 2.1 보안

config는 신뢰할 수 없는 입력입니다. 구현 review와 security review에서 이 PR 코드의 CRITICAL, HIGH, MEDIUM finding은 없었습니다. reader의 LOW finding 두 건은 머지 전에 수정했습니다.

| Finding | 심각도 | 상태 |
|---|---|---|
| `no_rope_layer_interval`을 무시하여, `no_rope_layers`가 없고 interval이 4가 아닌 config는 잘못된 NoPE schedule을 갖게 됨 | LOW | 수정: interval을 읽고, 2^31 미만의 양의 정수만 허용하며, Hugging Face와 같이 schedule을 결정 |
| 배열이 아닌 `layer_types` 값을 무시함 | LOW | 수정: 필드 이름을 명시해 거부 |

reader는 알 수 없는 `layer_types` 항목, 0인 `attention_chunk_size` 또는 chunked layer가 있는데 `null`인 경우, tuning이 켜진 상태에서 양의 정수가 아닌 `floor_scale`, layer 수에 맞지 않는 `no_rope_layers`나 `moe_layers`도 이름을 명시해 거부합니다.

### 2.2 성능

측정하지 않았습니다. epic은 마지막에 한 번 측정합니다. affine expert bank는 packed 상태를 유지합니다. packed dense 경로가 MoE를 제외하므로 MoE config의 attention과 shared expert projection은 dequantize된 상태입니다.

### 2.3 호환성

- 기존 family: Cohere2와 SmolLM3를 포함해 등록된 모든 golden이 바이트 단위로 동일합니다 (`validation::tests::registered_fixtures_are_byte_exact`).
- MLX: `src/models/llama4.rs`는 기본 상수와 기본 RoPE 규칙을 spec 모듈에서 읽습니다. 동작은 바뀌지 않습니다.
- 새 의존성: 없음.

## 3. 기술적 결정

### 3.1 Schedule은 layer별 attention 테이블에 기록

chunked attention은 전역 per-layer flag가 아니라 #4236에서 추가한 테이블의 새 row 종류 `AttnKind::Chunked`입니다. 각 graph는 causal mask 위에 windowed key mask 하나를 만들고, windowed row가 이를 읽습니다. sliding row와 chunked row가 섞인 테이블은 거부합니다.

### 3.2 Shape가 균일하면 cache는 표준 row를 유지

지금까지는 저장된 테이블이 있으면 KV cache가 평탄화된 `[1, n_kv * head_dim]` row로 바뀌었습니다. Llama 4의 모든 row는 전역 `[n_kv, head_dim]` shape를 가지므로, `Config::table_flattens_cache`는 이제 Gemma 4처럼 shape가 다른 테이블만 평탄화합니다.

### 3.3 NoPE gate는 하나

`Config::layer_uses_rope`는 저장된 테이블과 균일한 family가 만들어내는 row 모두에서 layer row의 `rope`를 읽으므로, SmolLM3의 mask, Cohere2의 full layer, Llama 4의 NoPE layer가 같은 경로를 지납니다.

### 3.4 Sigmoid score가 아니라 logit으로 routing

`MoeScoring::SigmoidInputScaled`는 raw logit으로 선택합니다. sigmoid는 f32에서 포화되므로 score로 선택하면 동점 처리 결과가 달라집니다. masked-dense bank, packed decode gather, packed prefill chunk는 모두 scale된 입력을 받습니다.

### 3.5 L2 norm epsilon은 Hugging Face를 따름

emitter는 `rms_norm_eps`(Scout에서 1e-5)를 사용합니다. MLX 모델은 1e-6을 사용합니다. oracle이 Hugging Face이므로 emitter는 이를 따릅니다.

## 4. 구현 상세

- `mlxcel-model-spec/src/llama4.rs`: NoPE와 MoE schedule, 기본값, tensor stem, scalar temperature reference. MLX 모델과 공유합니다.
- `mlxcel-xla/src/emitter/llama4_config.rs`: reader (테이블, `QkNorm { weightless, rope_layers_only }`, temperature 상수). block과 MoE 정보는 dense family row와 `moe_families::llama4`가 담당합니다. `llama4` wrapper는 `text_config`를 최상위 quantization과 함께 읽습니다.
- `emitter/model.rs`: decode, ragged decode, prefill의 chunk mask와, RoPE 위치에서 graph당 한 번 계산하는 query scale.
- `emitter/moe.rs`, `moe_routing.rs`, `moe_packed.rs`: 입력을 scale하는 sigmoid routing.
- `spike/openxla/oracle_continuation.py`: MLX Llama 4 변환본을 Hugging Face `Llama4ForCausalLM`으로 되돌려 매핑합니다 (fused `gate_up_proj`, text config).
- `assets/llama4-tiny`: chunk 4, NoPE layer, dense layer, top-1 routing을 담은 config와 decode, ragged decode, prefill MLIR golden. 이 config는 main에서 거부됩니다.

## 5. 검증

GB10, `MLXCEL_XLA_DEVICE=cuda`, PR 본문에 기록된 결과입니다.

| 대상 | 결과 |
|---|---|
| Scout 4-bit를 4 layer, 2 expert로 잘라낸 checkpoint (NoPE layer 3 유지, packed bank) | gate 1은 HF fp32와 token 일치(40 tokens), gate 2는 reference 일치(B=4, 8 requests) |
| 같은 checkpoint에 `attention_chunk_size = 4`, `floor_scale = 4` 적용 | 두 gate 모두 통과. chunk mask와 temperature scale이 실제로 사용됨 |
| 전체 Scout, `mlxcel generate` | "The capital of France is Paris." |
| 전체 Scout, `mlxcel-server` | "Red, blue, yellow."와 "84" |

fp32 oracle은 잘라낸 checkpoint에서만 실행했습니다. 전체 모델의 fp32 사본은 host memory에 들어가지 않습니다.

unit test는 decode, ragged decode, prefill의 chunk mask를 Hugging Face의 chunked causal mask와 비교하고, graph 안의 temperature scale을 0, 8190, 8191, 8192를 포함한 위치에서 spec reference와 비교합니다. review 수정 후 `cargo test -p mlxcel-xla --profile test-fast --lib -- llama4 validation::tests`(26개)와 `cargo test -p mlxcel-model-spec --profile test-fast llama4`(4개)가 통과합니다.

## 6. 배운 점

- Hugging Face는 `__post_init__`에서 `no_rope_layer_interval`로 `no_rope_layers`를 만들기 때문에, 원본 JSON만 읽는 reader는 같은 유도 과정을 직접 적용해야 합니다.
- chunk 크기와 floor scale을 작게 바꾼 잘라낸 checkpoint는, 공개 값(8192)으로는 40 token 실행에서 도달할 수 없는 코드 경로까지 실행합니다.

## 7. 후속 작업

- MLX 모델은 `no_rope_layers`나 `no_rope_layer_interval`과 관계없이 매 네 번째 layer를 NoPE로 두는 기본 규칙을 적용합니다. 공개 checkpoint는 기본 schedule을 쓰지만, 다른 schedule을 가진 checkpoint는 두 backend의 결과가 달라집니다.
- MLX 모델의 L2 norm epsilon(1e-6)은 `rms_norm_eps`와 다릅니다.
- MoE config의 packed dense projection.
