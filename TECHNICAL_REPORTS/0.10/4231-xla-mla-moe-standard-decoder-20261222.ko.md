# PR #4231 - OpenXLA 표준 디코더 경로의 MLA + MoE

**날짜**: 2026-12-22
**상태**: 완료, 머지 전 보고서 기록 (closes #4197, epic #4202의 일부)
**언어**: Rust (공유 spec crate, OpenXLA emitter와 loader, MLX 모델 및 loader 코드), MLIR golden
**위험도**: 중간 (네 개 family가 OpenXLA에서 서빙 가능해짐. Youtu-VL과 Kimi-Linear는 공유 reader로 옮겨졌고 golden은 바이트 단위로 동일. MLX 호출 지점 두 곳이 공유 spec 규칙을 읽음)

## 요약

이 PR 이전에 OpenXLA emitter는 multi-head latent attention(MLA)을 Youtu-VL과 Kimi-Linear에서만 지원했고, DeepSeek-V2, DeepSeek-V3, GLM-4.7-Flash(`glm4_moe_lite`), MiniCPM3는 family 이름으로 거부했습니다. 이 PR은 MLA를 표준 디코더의 attention 변형 하나로 만듭니다. 공유 reader(`src/lib/mlxcel-xla/src/emitter/mla_config.rs`) 하나가 표준 디코더 MLA family 다섯 개 모두의 MLA 차원, RoPE 방식, softmax scale을 읽고, loader는 checkpoint의 tensor 이름으로 latent 확장 레이아웃을 고르며, attention 뒤의 MoE FFN은 DeepSeek router 두 개를 가진 공유 MoE primitive입니다.

GB10에서 `MLXCEL_BACKEND=xla`로 실제 checkpoint 세 개가 동작합니다. minicpm3-4b-4bit는 62개 layer 전체로, deepseek-v2-lite-chat-4bit-mlx와 glm-4.7-flash-4bit는 oracle gate를 4-layer truncation으로 돌렸습니다. 세 checkpoint 모두 `mlxcel generate`와 `mlxcel serve`에서 질문에 올바르게 답하고, `scripts/xla/validate_arch.sh`의 두 실행 gate를 HF fp32 oracle 기준으로 통과합니다. backend 중립 규칙(kv 레이아웃 선택, YaRN softmax 배수, latent norm epsilon)은 새 `mlxcel_model_spec::mla` 모듈에 있습니다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 OpenXLA의 family 지원 범위를 MLX backend가 이미 서빙하는 수준으로 넓힙니다. MLA(DeepSeek-V2 계열)는 key와 value를 token당 정규화된 latent 하나와 작은 rotary sub-head로 압축하고, 학습된 projection으로 latent를 head별 key와 value로 확장합니다. 이를 쓰는 family들은 작은 부분에서 다릅니다. query에 별도 LoRA bottleneck이 있는지, checkpoint가 확장 행렬을 어떻게 저장하는지, 어떤 RoPE 레이아웃을 쓰는지, YaRN scaling이 softmax scale도 보정하는지 등입니다.

### 1.2 기존 문제

- **이름에 의한 거부**: `deepseek_v2`, `deepseek_v3`, `glm4_moe_lite`, `minicpm3`는 config parse 단계에서 실패했고("latent attention", "#4197", 또는 MiniCPM3 전용 거부), 어느 것도 `MLXCEL_BACKEND=xla`로 실행할 수 없었습니다.
- **family별 MLA parsing**: Youtu-VL과 Kimi-Linear가 각자 `MlaConfig`를 만들었습니다. `q_lora_rank`는 `usize`였고 Kimi-Linear의 `0`이 "q LoRA 없음"을 뜻했습니다.
- **두 checkpoint 레이아웃, 두 번 쓰인 규칙**: Hugging Face checkpoint는 합쳐진 `kv_b_proj`를, GLM-4.7-Flash와 Kimi-Linear의 mlx-lm 변환본은 head별 `embed_q` / `unembed_out` 쌍을 담습니다. MLX loader(`mlxcel_core::mla::decompose_kv_b_proj`)는 이 선택을 inline으로 구현했고 OpenXLA loader에는 대응물이 없었습니다.
- **YaRN softmax 보정**: DeepSeek는 softmax scale에 `mscale(factor, mscale_all_dim)^2`를 곱합니다. 이 식은 MLX DeepSeek-V3 모델 안의 f32 inline 연산으로만 존재했습니다.

### 1.3 위험 평가

| 위험 | 영향 | 가능성 |
|------|------|--------|
| Youtu-VL 또는 Kimi-Linear graph가 공유 reader로 옮기면서 바뀜 | 높음 | 낮음 (Youtu-VL graph 16개 바이트 동일, Kimi-Linear golden 불변) |
| 네 레이아웃 중 하나에서 emitter 인자 순서와 loader tensor 목록이 어긋남 | 높음 | 낮음 (네 레이아웃과 세 graph 종류에 대한 위치 대응 테스트) |
| YaRN mscale이 두 번 적용되거나 빠짐 | 높음 | reference 확인 없이는 중간 (transformers 5.12 클래스가 이를 빠뜨림, 3.4절) |
| graph가 계산하지 않는 routing 변형이 조용히 서빙됨 | 높음 | 낮음 (이름으로 거부) |

## 2. 기술 검토

### 2.1 보안

마무리 커밋(`473f20310`)은 parse 시점 거부 세 가지를 추가하며, 각각 family 이름을 명시합니다.

| 입력 | 변경 후 |
|------|---------|
| 유도된 `v_head_dim`(`hidden / heads`)이 0인 MiniCPM3 | 거부 |
| 존재하지만 숫자가 아닌 MiniCPM3 `rope_theta` | 10000으로 조용히 기본값 처리하지 않고 거부 |
| f32로 유한하지 않은 YaRN softmax 배수 | 거부 (`mla_attention`) |

`parse_mla`는 이미 누락, 0, 음수 MLA 차원과 홀수 `qk_rope_head_dim`을 거부하고, `mla_attention`은 `attention_bias = true`를 거부합니다. 구현 리뷰와 보안 리뷰에서 CRITICAL이나 HIGH 이슈는 없었습니다. MLA 차원의 합과 곱(`q_head_dim`, `cache_dim`, `n_heads * q_head_dim`)은 아직 검사되지 않습니다. 8절을 보십시오.

### 2.2 성능

처리량은 측정하지 않았습니다. 이후 작업에 중요한 성질이 두 가지 있습니다.

- MLA config는 f32 resident weight를 유지하고, routed expert bank만 저장된 그대로 packed 상태입니다. MiniCPM3는 dense이므로 이 고정 때문에 MLP도 f32입니다.
- `emit_mla_attention`(`src/lib/mlxcel-xla/src/emitter/model.rs`)은 매 decode step마다 latent cache slab 전체(`context_capacity` 행)를 head별 key와 value로 확장합니다. 비용이 실제로 캐시된 token 수가 아니라 context capacity에 비례합니다. 8절을 보십시오.

이 경로의 resident weight (checkpoint header 기준, expert가 아닌 tensor는 f32로 dequantize, routed expert는 packed):

| Checkpoint | f32 | packed experts | 합계 |
|---|---|---|---|
| minicpm3-4b-4bit | 15.88 GiB (MLA 3.12, embed와 head 1.40, MLP와 norm 11.35) | 없음 | 15.88 GiB |
| deepseek-v2-lite-chat-4bit-mlx | 4.89 GiB (MLA 1.38) | 7.54 GiB | 12.43 GiB |
| glm-4.7-flash-4bit | 8.05 GiB (MLA 3.81) | 14.55 GiB | 22.60 GiB |

### 2.3 호환성 및 의존성

- **Breaking change**: API 수준에서는 없음. `MlaConfig.q_lora_rank`는 이제 `Option<usize>`(crate 내부)이고, Kimi-Linear의 `0` sentinel은 `None`이 되었습니다.
- **MLX 동작**: 변화 없음. `decompose_kv_b_proj`와 DeepSeek-V3 `get_attention_scale`은 같은 연산으로 spec crate를 호출합니다. f64 mscale은 이전과 같은 지점에서 f32로 좁혀집니다.
- **문서**: `docs/supported-models.md`가 OpenXLA의 MLA family(alpha)를 나열하고, mlxcel-xla README에 "MLA on the standard decoder" 절이 추가되었습니다.
- **CI**: `MLXCEL_FREEZE_MLA_FAMILIES`가 env-var 문서 allowlist에 추가되었습니다(`7e8e30546`).
- **새 의존성**: 없음.

### 2.4 코드 품질

- `mla_config.rs`(232줄)에 `parse_mla`, `mla_attention`, `adopt_kv_layout`이 있고, `mla_config_tests.rs`는 테스트 함수 14개를 추가합니다(PR 본문은 case 기준 19개로 셈).
- `deepseek_v2_moe`는 `moe_families.rs`에서 기존 `deepseek_sigmoid_moe` 옆에 추가되었습니다.
- MiniCPM3는 #4223과의 머지 과정에서 dense `minicpm` row로부터 추출된 `dense_family_readers::minicpm_scalars`를 재사용합니다. 그래서 두 세대의 MiniCPM이 `scale_emb`, `scale_depth / sqrt(n_layers)`, `hidden / dim_model_base`를 한 곳에서 계산합니다.

## 3. 기술적 선택과 그 이유

### 3.1 다섯 family에 하나의 공유 MLA reader

**상황:** Youtu-VL, DeepSeek-V2, DeepSeek-V3, GLM-4.7-Flash, MiniCPM3는 attention을 공유하지만 몇 가지 스위치가 다릅니다.

**결정:** `Config::from_json`의 match arm 하나가 `youtu_vl | deepseek_v2 | deepseek_v3 | glm4_moe_lite | minicpm3`를 덮고 `mla_attention(v, family, rope)`를 호출합니다. family별 입력은 RoPE 방식과 몇 가지 기본값뿐입니다.

| Family | RoPE | 비고 |
|---|---|---|
| deepseek_v2 | `MlaRope::Interleaved` (remote complex rotary) | untied |
| deepseek_v3, glm4_moe_lite, youtu_vl | `MlaRope::InterleaveFlag` (`rope_interleave`, 기본값 on) | DeepSeek-V3와 GLM은 untied |
| minicpm3 | `MlaRope::HalfSplit` (LongRoPE) | `minicpm_scalars`, `rope_theta` 기본값 10000, 기본 tied, `v_head_dim = hidden / heads` |

`parse_mla`는 `kv_lora_rank`가 없으면 `Ok(None)`을 돌려주므로, MLA 차원이 없는 config는 지원하지 않는 family가 아니라 "`kv_lora_rank` 누락"으로 보고됩니다. `q_lora_rank`가 `null`이거나 없으면 직접 `q_proj`를 씁니다(DeepSeek-V2-Lite). Kimi-Linear는 자체 reader를 유지하면서 `kv_layout: Split`, `fixed_latent_eps: false`를 설정하고 `MlaConfig`와 emitter를 공유합니다.

### 3.2 kv 레이아웃은 family가 아니라 tensor 이름으로 고름

**상황:** 같은 family라도 변환 도구에 따라 두 레이아웃 중 하나로 옵니다(HF `kv_b_proj` 대 mlx-lm의 `embed_q` / `unembed_out`).

**결정:** `mlxcel_model_spec::mla::kv_layout(prefix, has)`는 `embed_q`가 있으면 `Split`, `kv_b_proj`가 있으면 `Fused`, 둘 다 없으면 `None`을 돌려줍니다. MLX loader가 이미 분리된 prefix를 그대로 두기 때문에 `embed_q`가 우선합니다. `adopt_kv_layout`은 safetensors header를 한 번 읽어 모든 attention layer에 규칙을 적용하고, 둘 다 없는 layer, `unembed_out` 없는 `embed_q`, 두 레이아웃이 섞인 checkpoint를 이름으로 거부합니다. MLX `decompose_kv_b_proj`의 early return도 같은 함수를 호출하므로, 두 loader가 checkpoint의 레이아웃을 다르게 판단할 수 없습니다.

**Weight 순서:** `weights::push_mla_attention_specs`는 `q_a_proj`, `q_a_layernorm`, `q_b_proj`(또는 `q_proj`), `kv_a_proj_with_mqa`, `kv_a_layernorm`, 그다음 `kv_b_proj` 또는 `embed_q`와 `unembed_out`, 마지막으로 `o_proj`를 나열합니다. emitter는 같은 순서로 인자를 받습니다. 테스트는 (q LoRA 또는 직접 q) x (fused 또는 split) 네 레이아웃 모두에 대해 prefill, decode, ragged decode에서 emitter 인자와 loader 목록을 위치별로 대응시킵니다.

### 3.3 기존 primitive 위의 MoE routing

**결정:** DeepSeek-V3와 GLM-4.7-Flash는 `glm4_moe`와 `dots1`이 이미 쓰는 grouped sigmoid router(`deepseek_sigmoid_moe`)를 읽습니다. DeepSeek-V2는 `deepseek_v2_moe`를 씁니다. softmax score, top-k, `greedy`, 처음 `first_k_dense_replace`개 layer는 dense, `n_shared_experts`는 gate 없는 SwiGLU 하나입니다. `norm_topk_prob`이고 `top_k > 1`이면 선택된 값을 재정규화하고 scale하지 않으며, 그렇지 않으면 `routed_scaling_factor`로 scale합니다. remote-code `MoEGate`와 같습니다.

**이름으로 거부:** group을 버리는 `group_limited_greedy`(`topk_group < n_group`)는 공유 softmax router에 group별 expert mask가 없어서 거부합니다. 모든 group을 유지하는 `group_limited_greedy`는 `greedy`와 같으므로 허용합니다. 그 밖에 `noaux_tc`나 다른 `topk_method`, softmax가 아닌 `scoring_func`, 1이 아닌 `moe_layer_freq`도 거부합니다.

**결과:** group을 제한하는 full DeepSeek-V2는 계속 거부되고, DeepSeek-V2-Lite(`greedy`, `n_group = 1`)는 서빙됩니다.

### 3.4 YaRN softmax 보정은 한 번만 적용

**상황:** DeepSeek YaRN은 두 가지를 합니다. cos/sin을 `attention_factor`(두 mscale의 비)로 scale하고, softmax scale에 `mscale(factor, mscale_all_dim)^2`를 곱합니다. 둘 중 하나를 두 번 적용하거나 두 번째를 빠뜨리면 출력이 바뀝니다.

**결정:** `softmax_mscale(mscale_all_dim, factor)`는 `mscale_all_dim > 0`이고 `factor > 1`이면 f64로 `0.1 * mscale_all_dim * ln(factor) + 1`을, 아니면 `None`을 돌려줍니다. OpenXLA attention 배수는 `q_head_dim^-0.5 * m^2`이고, rotary `attention_factor`는 mscale 비로 유지됩니다. MLX DeepSeek-V3 `get_attention_scale`도 이제 같은 함수를 호출하고 같은 지점에서 f32로 좁힙니다.

**근거:** transformers 5.12의 native `DeepseekV2Attention`은 checkpoint 자체의 `modeling_deepseek.py`와 MLX가 적용하는 `m^2` 인자를 빠뜨립니다. 이것이 없으면 HF 출력은 세 번째 token에서 remote-code reference와 갈라집니다(`[86521, 70640, 6939, ...]` 대 `[86521, 70640, 3227, ...]`). 그래서 oracle wrapper가 이를 복원합니다(5.2절).

### 3.5 latent norm은 `rms_norm_eps`가 아니라 reference eps를 씀

**상황:** DeepSeek 계열 reference는 `q_a_layernorm`과 `kv_a_layernorm`을 eps 없이 생성하므로, `rms_norm_eps` 값과 무관하게 RMSNorm 기본값 1e-6을 씁니다. GLM-4.7-Flash와 MiniCPM3는 `rms_norm_eps = 1e-5`입니다.

**결정:** spec crate의 `LATENT_NORM_EPS = 1e-6`을 `fixed_latent_eps`가 켜진 경우(model eps를 유지하는 Kimi-Linear를 제외한 모든 family)에 적용합니다. model eps가 이미 1e-6이면 emitter는 공유 상수를 재사용하므로 DeepSeek-V2/V3 graph에 상수가 추가되지 않습니다. `kv_layout`, `softmax_mscale`과 달리 이 상수는 아직 MLX 코드가 읽지 않습니다. 8절을 보십시오.

## 4. 구현 세부사항

### 4.1 아키텍처 변경

```
[이전]
config.json -> Config::from_json
   youtu_vl      -> 자체 MLA parse
   kimi_linear   -> 자체 MLA parse (q_lora_rank = 0 sentinel)
   deepseek_v2 / deepseek_v3 / glm4_moe_lite / minicpm3 -> 이름으로 거부

[이후]
config.json -> Config::from_json
   youtu_vl | deepseek_v2 | deepseek_v3 | glm4_moe_lite | minicpm3
       -> mla_config::mla_attention(v, family, MlaRope)   (parse_mla + rope + softmax_mscale)
       -> moe: deepseek_v2_moe | deepseek_sigmoid_moe | 없음 (minicpm3)
   kimi_linear -> 자체 reader, MlaConfig { q_lora_rank: None, kv_layout: Split }
Config::from_json(model_dir) -> mla_config::adopt_kv_layout (safetensors header, spec::mla::kv_layout)
weights::push_mla_attention_specs  <->  model::emit_mla_attention  (같은 순서)

mlxcel_model_spec::mla { kv_layout, softmax_mscale, LATENT_NORM_EPS }
   읽는 곳: OpenXLA config, loader, emitter
            MLX decompose_kv_b_proj (kv_layout), DeepSeek-V3 get_attention_scale (softmax_mscale)
```

### 4.2 Golden

`src/lib/mlxcel-xla/assets/deepseek-v3-tiny/`는 합성 DeepSeek-V3 config(q LoRA, mscale 보정이 있는 YaRN, 앞쪽 dense layer 하나, shared expert가 있는 grouped sigmoid routing)이며, `validation_moe_families.rs`에 등록되고 `MLXCEL_FREEZE_MLA_FAMILIES=1`(`freeze_mla_family_goldens`)로 고정되었습니다. main에서는 config가 "deepseek_v3 ... #4197"로 거부되므로 실패합니다. DeepSeek-V3는 이 환경에서 실제 checkpoint로 검증하기에 너무 크고, 검증된 GLM-4.7-Flash와 MLA 및 routing reader를 공유합니다.

### 4.3 바뀐 테스트 기대값

이 PR이 제거하는 거부를 단언하던 테스트들이며, 단언 값만 바뀌었습니다.

- `emitter::config::tests::rejects_out_of_scope_dense_deltas`: `glm4_moe_lite` case가 `model_type` 대신 `kv_lora_rank`(MLA 차원이 없는 config)를 기대합니다.
- `emitter::moe_families_tests::refused_moe_configs_fail_fast_by_name`: `deepseek_v3` row가 `#4197` 대신 `kv_lora_rank`를 기대합니다.
- `emitter::tests::from_json_defers_unsupported_moe_families`: DeepSeek row들이 "latent attention" 대신 `kv_lora_rank`를 기대합니다.
- `emitter::tests::from_json_rejects_minicpm3_mla`는 `from_json_rejects_minicpm3_without_mla_dims`로 이름이 바뀌었고 `minicpm3`와 `kv_lora_rank`를 기대합니다.
- `emitter::kimi_linear_tests::kimi_linear_schedule_state_and_moe`: `mla.q_lora_rank`를 `0` 대신 `None`으로 단언합니다(타입 변경).

## 5. 학습 포인트

### 5.1 레이아웃은 checkpoint가 스스로 정하게 함

kv 레이아웃은 아키텍처가 아니라 변환 도구에 따라 결정됩니다. 두 loader가 호출하는 규칙 하나로 tensor 이름에서 읽으면 "family는 맞는데 변환 도구가 다른" 로딩 실패 유형 전체가 사라지고, MLX와 OpenXLA loader가 일관되게 유지됩니다.

### 5.2 oracle은 원래 remote code와 대조해야 함

gate는 `spike/openxla/oracle_continuation.py`(transformers 5.12)와 비교합니다. 이 oracle을 reference로 쓰기 전에 두 가지 보정이 필요했습니다.

- wrapper가 mlx-lm의 분리된 `embed_q` / `unembed_out`을 HF `kv_b_proj`로 다시 합칩니다(`decompose_kv_b_proj`의 역연산).
- DeepSeek-V2의 경우 wrapper가 transformers 5.12가 빠뜨린 YaRN `mscale^2` softmax 인자를 복원합니다(3.4절).
- transformers 5.12에는 MiniCPM3 클래스가 없습니다. MiniCPM3 oracle은 transformers 5.20.1의 native 클래스를 쓰되 patch 하나를 적용합니다. 5.20.1은 `rope_parameters["factor"]`를 읽는데 LongRoPE config에는 이 값이 없습니다. 이 값은 `mscale_all_dim`이 있을 때만 의미가 있고 MiniCPM3-4B는 이를 설정하지 않으므로 1.0으로 기본 처리합니다.

이 보정이 없었다면 token-exact gate가 잘못된 reference를 기준으로 graph를 통과시켰을 것입니다.

### 5.3 oracle gate용 truncated checkpoint

full DeepSeek-V2-Lite와 GLM-4.7-Flash의 f32 oracle은 host 메모리에 들어가지 않습니다. 이 두 gate는 quantized tensor를 저장된 그대로 복사한 처음 4개 layer로 돌렸습니다. 각 truncation은 dense layer 하나와 MoE layer 셋을 유지하므로 dense 경로와 routed 경로가 모두 실행됩니다. 나머지 layer는 `generate`와 `serve`의 full-depth 실행이 덮지만, token-exact reference는 없습니다.

## 6. 추가 학습 자료

### 관련 PR/이슈

- Issue #4197: 표준 디코더의 MLA + MoE (이 PR).
- Epic #4202: OpenXLA family 지원 범위.
- PR #4223: dense family table. 머지 과정에서 MiniCPM scalar가 `dense_family_readers::minicpm_scalars`로 옮겨지고 기존 MiniCPM3 거부가 제거되었습니다.
- PR #4222: 이 PR이 재사용하는 `deepseek_sigmoid_moe`를 포함한 MoE family reader.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 25 |
| 추가 줄 | +5211 (약 3,900줄은 `deepseek-v3-tiny` MLIR golden과 config) |
| 삭제 줄 | -155 |
| 추가 테스트 | `mla_config_tests` 테스트 함수 14개, spec `mla` 모듈 2개, 새 golden fixture 1개 |

### 분류별 변경

| 분류 | 요약 |
|------|------|
| 아키텍처 | 공유 `mla_config` reader, `mlxcel_model_spec::mla` |
| 새 family | OpenXLA의 deepseek_v2 (Lite), deepseek_v3, glm4_moe_lite, minicpm3 |
| Routing | `deepseek_v2_moe`, V3와 GLM-4.7-Flash에 `deepseek_sigmoid_moe` 재사용 |
| Loader | `adopt_kv_layout`, fused와 split 확장 spec |
| 보안 | 퇴화된 MiniCPM3 및 YaRN 값의 이름 기반 거부 |
| 문서 | `docs/supported-models.md`, mlxcel-xla README |

### 관련 커밋

| Hash | 유형 | 메시지 |
|------|------|--------|
| `40eb6673e` | feat | MLA with MoE on the standard decoder path |
| `cccf329aa` | merge | merge origin/main (#4223 dense family table) |
| `7e8e30546` | fix | allowlist the MLA family golden freeze variable |
| `473f20310` | fix | refuse degenerate MLA config values on the XLA path |

## 8. 후속 조치

### 필수

- [ ] MLX `deepseek_v2` routing: MLX `MoEGate`는 top-k score에 항상 `routed_scaling_factor`를 곱하고 `norm_topk_prob`을 무시합니다. OpenXLA router와 remote-code reference는 `norm_topk_prob`이 true이고 `top_k > 1`이면 대신 재정규화합니다. DeepSeek-V2-Lite(`norm_topk_prob = false`, `routed_scaling_factor = 1.0`)는 영향이 없지만, `norm_topk_prob = true`인 config는 두 backend에서 routing이 달라집니다.
- [ ] MLX `glm4_moe_lite` latent norm eps: MLX 모델은 `q_a_layernorm`과 `kv_a_layernorm`을 `rms_norm_eps`(glm-4.7-flash에서 1e-5)로 만들지만 HF는 1e-6을 씁니다. OpenXLA 경로는 `LATENT_NORM_EPS`로 HF를 따르며, MLX 모델도 같은 상수를 읽어야 합니다.
- [ ] MLA 차원 overflow: `q_head_dim`, `cache_dim`과 head 수와의 곱은 일반 `usize` 연산입니다. 매우 큰 차원을 담은 악의적 `config.json`은 #4223의 OLMo reader가 `d_model * mlp_ratio`에 하듯 checked 연산으로 parse 시점에 거부해야 합니다.

### 향후 개선

- Decode 비용: `emit_mla_attention`은 매 decode step마다 `context_capacity` latent slab 전체를 `embed_q` / `unembed_out`(또는 `kv_b_proj`)으로 확장합니다. weight absorption(key 확장을 query 쪽으로, value 확장을 `o_proj` 쪽으로 접어 attention을 latent 위에서 직접 수행)을 쓰면 step마다의 확장을 피할 수 있습니다. emitted graph가 바뀌므로 golden을 의도적으로 다시 고정해야 합니다.
- MLX `deepseek_v2`는 자체 f32 mscale 연산을 유지합니다. `softmax_mscale`(f64)로 옮기면 ulp 단위 차이가 생길 수 있어 그대로 두었습니다.

## 부록

### A. 테스트 결과

단위 테스트와 lint (PR 본문 기준):

- `cargo test -p mlxcel-xla --profile test-fast mla` (이슈의 acceptance 명령): 17개 통과.
- `--lib`와 `validation:: emitter::kimi emitter::moe_families emitter::tests emitter::config emitter::rope` 조합: 138개 통과.
- `cargo test -p mlxcel-model-spec`: 통과. `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests -- -D warnings`: 경고 없음.
- Youtu-VL: 변경 전후로 dump한 graph 16개(합성 및 실제 config, OutIn과 InOut, decode, decode f16, prefill, ragged 4)가 바이트 단위로 동일(`sha256sum -c` 16/16). Kimi-Linear와 등록된 다른 모든 golden은 변경 없이 통과.

GB10 실제 checkpoint, IREE CUDA(`--release --features cuda,xla-iree`), `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy, prompt "What is the capital of France? Answer in one sentence.":

| Checkpoint | `mlxcel generate` | `mlxcel serve` |
|---|---|---|
| minicpm3-4b-4bit | "The capital of France is Paris." (7 token, EOS) | 동일, `stop` |
| deepseek-v2-lite-chat-4bit-mlx | "The capital of France is Paris." (7 token, EOS) | 동일, `stop` |
| glm-4.7-flash-4bit | reasoning 110 token, `</think>`, 그다음 "The capital of France is Paris." | 동일, `stop`. streaming 요청도 token 단위로 동일 |

`scripts/xla/validate_arch.sh --device cuda --skip-structural --oracle <json>` (gate 1: HF fp32 oracle 대비 40 token token-exact, gate 2: serve reference-exact, B_max 4, 요청 8개):

| Checkpoint | gate 1 | gate 2 |
|---|---|---|
| minicpm3-4b-4bit (전체 62 layer) | PASS | PASS |
| deepseek-v2-lite-chat-4bit-mlx (layer 0-3) | PASS | PASS |
| glm-4.7-flash-4bit (layer 0-3) | PASS | PASS |

main(#4223) 머지 후 branch를 다시 빌드했고, `mlxcel generate`는 세 checkpoint 모두에서 동일한 greedy token id를 냈습니다. 첫 GLM-4.7-Flash serve 요청은 smoke script의 400 s curl 제한을 넘었고, 1500 s 제한으로는 완료되었습니다.
