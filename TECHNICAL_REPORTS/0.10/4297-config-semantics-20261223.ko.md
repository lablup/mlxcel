# PR #4297 - backend마다 다르게 읽던 config 의미 확정

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4245를 닫음, epic #4242의 일부)

**언어**: Rust (mlxcel-model-spec, mlxcel-core, mlxcel-xla, MLX model), Markdown (지원 model 문서)

**위험도**: 중간 (여러 model 계열의 MLX·OpenXLA 출력이나 load 동작이 바뀜)

## 요약

MLX model, OpenXLA reader, transformers는 config 의미 여덟 가지를 서로 다르게 읽고 있었습니다. 이 PR은 여덟 가지를 모두 확정하고, 공유해야 하는 값과 규칙을 `mlxcel-model-spec`(`rope_parameters`는 `mlxcel-core`)에 두어 두 backend가 같은 정의를 읽게 합니다.

checkpoint가 modeling code를 함께 배포하면 그 code를 따르고, 나머지는 transformers 구현을 따릅니다. 6번은 #2448의 "flat key 우선" 규칙을 뒤집습니다. GLM-4.5는 이 PR 전까지 MLX에서 load되지 않았습니다. 형식이 잘못된 `time_step_limit`은 이제 오류입니다.

## 1. 문제 정의

두 backend가 같은 config를 다르게 읽으면 MLX와 OpenXLA의 차이가 kernel이 아니라 config 해석에서 나올 수 있어 parity 확인이 모호해집니다. transformers도 참고 기준일 뿐 틀릴 수 있습니다. 예를 들어 DeepSeek-V2의 배포 modeling code가 적용하는 YaRN `mscale²`가 transformers에는 빠져 있습니다.

## 2. 여덟 가지 결정

| # | 확정한 동작 | 판단 근거 code | 틀렸던 쪽 |
|---|---|---|---|
| 1 | GLM-4.5 RoPE는 half-split | `Glm4MoeAttention.rotate_half`, mlx-lm, vLLM, SGLang | MLX |
| 2 | DeepSeek-V2는 선택한 score를 합으로 나누거나 scale하며, 둘을 함께 하지 않음 | 배포된 `MoEGate.forward` | MLX |
| 3 | GLM-4.7-Flash latent norm은 1e-6 고정 | transformers `Glm4MoeLiteRMSNorm(q_lora_rank)` | MLX |
| 4 | GraniteMoeHybrid는 기본적으로 `dt`를 clamp하지 않음 | `GraniteMoeHybridConfig`, `mamba_ssm` | MLX |
| 5 | Llama 4는 layer 구성과 q/k norm eps를 config에서 읽음 | Meta `model.py`, HF | MLX |
| 6 | `rope_parameters` 값이 flat key보다 우선 | transformers 5 `convert_rope_params_to_dict` | 양쪽 |
| 7 | LFM2-MoE는 `sum + 1e-6`으로 renormalize | HF, mlx-lm | OpenXLA |
| 8 | ERNIE-4.5-MoE correction bias는 모든 MoE layer에 있거나 모두 없어야 하며, 이름은 두 가지를 허용 | 배포된 `modeling_ernie4_5_moe.py`, HF | 양쪽 |

### 2.1 GLM-4.5 RoPE layout

MLX는 GLM-4처럼 인접한 두 차원을 짝지어 회전했습니다. 이제 OpenXLA가 이미 하던 대로 half-split 짝을 회전합니다. GLM-4.5 저장소에는 modeling code가 없어 transformers를 기준으로 삼았습니다. 또한 GLM-4.5는 MLX에서 아예 load되지 않았습니다. block이 GLM-4의 norm 네 개를 요구해, checkpoint에 없는 `post_self_attn_layernorm`에서 실패했습니다. 이제 checkpoint에 실제로 있는 norm 두 개만 씁니다. 사용자는 MLX에서 GLM-4.5를 load할 수 있게 됩니다.

### 2.2 DeepSeek-V2 gate weight

`norm_topk_prob`가 켜져 있고 `top_k > 1`이면 선택한 score를 합으로 나누며 `routed_scaling_factor`는 적용하지 않습니다. 그 밖에는 scale만 합니다. MLX는 `norm_topk_prob`를 읽지 않고 항상 scale했고 transformers와 mlx-lm도 마찬가지지만, 배포된 code를 따랐습니다. `norm_topk_prob: true`이고 token당 expert가 둘 이상인 checkpoint는 MLX 출력이 달라집니다. 다른 config는 그대로입니다.

### 2.3 GLM-4.7-Flash latent norm eps

MLX의 `q_a_layernorm`과 `kv_a_layernorm`은 `rms_norm_eps`(1e-5)를 썼지만, 이제 OpenXLA와 transformers처럼 1e-6을 씁니다. mlx-lm과 vLLM은 이 norm에도 config의 eps를 넘깁니다. MLX에서 GLM-4.7-Flash를 쓰면 logit이 약간 달라집니다.

### 2.4 GraniteMoeHybrid `dt` clamp

`time_step_limit`이 없는 config는 이제 두 backend에서 모두 `(0, inf)`입니다. MLX는 mlx-lm 값인 `(0.001, 100.0)`으로 clamp했고, OpenXLA는 이미 clamp하지 않았으므로 #4237에서 clamp를 뺀 것이 맞았습니다. 저장소에 modeling code가 없으며, 배포된 Granite 4.0-H checkpoint에는 `softplus(dt_bias)`가 0.001보다 훨씬 작은 head가 있습니다. MLX에서 이 checkpoint를 쓰면 해당 head의 decay가 달라지고, greedy 텍스트가 이전 release나 mlx-lm과 다를 수 있습니다. config에 limit이 선언되어 있으면 그 값을 그대로 씁니다.

### 2.5 Llama 4 layer 구성과 q/k norm eps

MLX는 네 번째 layer마다 NoPE로, L2 norm eps는 1e-6으로 고정해 두었습니다. 이제 `no_rope_layers`, `no_rope_layer_interval`, `layer_types`, `rms_norm_eps`를 읽고, 앞뒤가 맞지 않는 구성은 load할 때 거부합니다. Meta의 기본 eps는 1e-5이므로, `use_qk_norm`을 켜고 이 eps를 쓰는 checkpoint는 MLX 출력이 약간 달라집니다. 기본값과 다른 layer 구성을 가진 checkpoint는 이제 그 구성대로 실행됩니다.

### 2.6 `rope_parameters` 우선순위

flat key가 nested 값보다 우선하던 #2448의 규칙을 뒤집습니다. 이제 nested `rope_theta`와 `partial_rotary_factor`가 flat 값을 대체하며, 이는 transformers 5의 순서입니다. 공용 lift에는 transformers를 따른 예외가 하나 있습니다. 비어 있지 않은 legacy `rope_scaling`이 block 하나짜리 `rope_parameters`와 함께 있으면 flat base를 유지합니다. flat 값과 nested 값이 다른 config는 이제 nested 값으로 실행됩니다. 로컬에서 확인한 config 284개 중에는 두 값이 다른 경우가 없습니다.

lift는 이제 OpenXLA의 GraniteMoeHybrid, RecurrentGemma, Gemma 3n, OLMo reader와 DeepSeek-V4.1 `text_config`, GLM-OCR에도 적용됩니다. 자체적으로 block을 읽는 reader(LFM2, OpenXLA의 Qwen3-Next, Mistral4, Jina VLM, EmbeddingGemma2)도 nested 값을 우선하도록 바꿨습니다.

### 2.7 LFM2-MoE renormalize eps

OpenXLA router는 분모에 1e-20을 더했지만, LFM2-MoE에는 이제 1e-6을 더합니다. eps를 `MoeScoring::Sigmoid`의 계열별 field로 두었으므로 다른 sigmoid routing 계열은 1e-20을 그대로 씁니다. OpenXLA에서 LFM2-MoE를 쓰면 expert weight가 상대값으로 약 `1e-6 / sum`만큼 달라집니다.

### 2.8 ERNIE-4.5-MoE correction bias

두 backend가 같은 검사 규칙과 같은 이름 목록을 씁니다. 허용하는 이름은 `e_score_correction_bias`와 `moe_statics.e_score_correction_bias`이고, shape는 `[E]` 또는 `[1, E]`입니다. MLX는 bias가 없는 layer에 0 bias를 써서 일부 layer에만 bias가 있어도 load했지만, 이제 거부합니다. OpenXLA는 배포 이름만 찾아서, 이름을 평탄화한 변환본은 보정 없는 score로 routing했지만 이제 bias를 적용합니다. mlx-community 변환본처럼 bias가 없는 checkpoint는 이전과 같이 동작합니다.

## 3. 주의할 동작 변화

- 6번은 #2448의 flat key 우선 규칙을 뒤집습니다.
- 형식이 잘못된 `time_step_limit`은 이제 오류입니다. Mamba2에서는 길이가 모자란 배열이나 숫자가 아닌 상한이 "clamp 없음"으로 처리되었습니다. GraniteMoeHybrid는 두 backend 모두 원래도 잘못된 pair를 거부했고, MLX에서는 이제 transformers가 쓰는 `null`, `"Infinity"`, `__float__` tag도 받습니다.
- layer 수와 맞지 않는 Llama 4 구성과, 일부 MoE layer에만 bias가 있는 ERNIE-4.5-MoE checkpoint는 MLX에서 load할 때 거부합니다.

## 4. 검증

PR 본문에 기록된 내용입니다. "The capital of France is"에 대한 greedy 32 token을, CUDA에서 4-bit checkpoint로 MLX와 OpenXLA를 비교했습니다.

| Checkpoint | 결과 | 갈라진 지점의 상위 두 logit 차이 |
|---|---|---|
| granite-4.0-h-350m, granite-4.0-h-tiny, lfm2-8b-a1b, deepseek-v2-lite, llama-4-scout | 동일 | 해당 없음 |
| ernie-4.5-21b-a3b | 갈라짐 | 0 (MLX 상위 둘이 16.0 / 16.0) |
| glm-4.7-flash | 갈라짐 | 0 (126.0 / 126.0) |
| glm-4.5-air | 갈라짐 | 0.125 (bf16 한 단계) |

앞의 두 경우는 정확히 동점인 지점에서 갈라집니다. GLM-4.5-Air의 차이 0.125는 near-tie 기준인 0.05보다 크므로 이 기준으로는 near-tie가 아닙니다. PR 본문에는 이에 대한 추가 설명이 없습니다.

OpenXLA는 두 Granite checkpoint와 LFM2에서 HF f32 oracle과 token 단위로 일치합니다. DeepSeek-V2-Lite는 f32로 메모리에 올릴 수 없어 앞 8개 layer만 비교했습니다. transformers의 native 구현에 빠져 있는 `mscale²`를 배포 modeling code대로 oracle에 적용하면 정확히 일치합니다.

| 20,480 token perplexity | 이전 | 이후 |
|---|---|---|
| GLM-4.7-Flash | 32.83 | 32.88 |
| Granite tiny | 31.75 | 31.26 |

차이는 작고, GLM-4.7-Flash는 변경 후 오히려 약간 나빠졌습니다. 이 측정값만으로는 3번과 4번을 판단할 수 없으며, 두 결정은 reference code를 근거로 합니다.

**바뀐 test 기대값** (모두 이번에 바꾼 동작을 검사하던 것입니다):

- 4번: `granite_hybrid_time_step_limit_defaults_to_no_clamp`.
- 6번: `nested_values_replace_flat_ones`, `every_flat_rope_theta_config_lifts_rope_parameters_and_nested_wins`, `granite_nested_rope_theta_wins_over_the_flat_one`, `nested_rope_theta_wins_over_the_flat_one` (Qwen3), `rope_parameters_base_wins_over_flat_rope_theta` (Mage-VL), `lfm2_rope_theta_reads_the_nested_rope_parameters_layout`.
- 7번: `lfm2-moe-tiny` golden. epsilon 상수만 다릅니다.

## 5. 고치지 않은 것과 한계

- MLX DeepSeek-V2는 `topk_method: group_limited_greedy`를 무시합니다.
- `mistral4.rs`와 `longcat_flash_ngram.rs`는 MLA latent norm에 config의 eps를 씁니다. HF 기본값은 1e-6입니다.
- MLX Llama 4는 `moe_layers`를 무시하며, `interleave_moe_layer_step: 0`이면 panic이 납니다.
- GLM-4.5-Air의 갈라짐은 near-tie로 판정되지 않았습니다(4절).
- DeepSeek-V2-Lite는 앞 8개 layer만 HF와 비교했습니다.

## 6. 변경 요약

| 항목 | 값 |
|---|---|
| 변경 파일 | 58 (이 보고서 제외) |
| 추가 줄 | +1271 |
| 삭제 줄 | -340 |

| Hash | 유형 | 메시지 |
|---|---|---|
| `c98552105` | fix | settle config semantics that differ between MLX, XLA and HF |
| `854c01077` | fix | take the runtime config in the ERNIE bias shape hook |
| `fe3b87035` | fix | lift nested RoPE bases in the remaining readers |
| `96fad25e4` | test | qualify the json macro in the DeepSeek-V4.1 test |
| `b66c5bf9c` | merge | origin/main |
