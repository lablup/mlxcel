# PR #4220 - 공용 spec crate로 OpenXLA 체크포인트 레이아웃 해석

**작성일**: 2026-12-21
**상태**: 완료, 머지 전 보고서 기록 (closes #4191, epic #4202의 일부)
**언어**: Rust (공용 spec crate, OpenXLA 로더와 emitter config, MLX 모델 sanitize 호출부)
**위험도**: 중간 (모든 OpenXLA dense 업로드가 새 cross-shard 인덱스와 이름 재작성 계층을 거침. MLX 호출부는 결과가 같은 채로 공용 규칙으로 바뀜. 업로드를 검사하는 `iree` 게이트 단위 테스트는 어떤 CI job에서도 실행되지 않음)

## 요약

OpenXLA 로더는 모델 계열마다 텐서 레이아웃 하나를 하드코딩하고 있어서, MLX 로더가 이미 받아들이던 mlx-community 체크포인트를 거부하거나 잘못 읽었습니다. 대상은 mlx-vlm 루트 아래의 Qwen3.5, MLX 방향 convolution을 가진 PLaMo 2, Gemma 3n 오디오 타워의 Hugging Face export, Mistral 텍스트 config를 쓰는 LLaVA-NeXT, expert마다 텐서를 따로 저장하는 MoE 체크포인트, 그리고 양자화 동반 텐서가 가중치와 다른 shard에 있는 체크포인트입니다.

이 PR은 이 레이아웃 사실들을 백엔드 중립 crate `mlxcel-model-spec`으로 옮기고(`tensor_names`, `layout`, `expert_layout`, `config_defaults`의 `mistral` 행), MLX sanitize 코드와 XLA 로더가 모두 이를 읽게 합니다. XLA 쪽에서는 새 `Shards` 인덱스가 어느 shard에 있든 이름으로 텐서를 찾고, expert별 텐서를 그래프가 받는 `[E, ...]` bank로 재적층(restack)합니다. 새 `CheckpointRoot`는 기대 이름을 체크포인트가 쓰는 루트로 바꿔 씁니다. PR의 GB10 IREE CUDA 표에 있는 체크포인트와 모드 조합 14개 모두 일관된 텍스트, 기대한 이미지 설명, 또는 정확한 오디오 전사를 냅니다.

## 1. 문제 정의

### 1.1 배경

epic #4202의 GB10 스윕(main `21e8d2a6f`)에서, OpenXLA emitter는 받아들이지만 IREE 로더가 로드 시 거부하는 체크포인트 네 개가 나왔습니다.

| 체크포인트 | 오류 |
|---|---|
| qwen3.5-0.8b-4bit | `checkpoint has no tensor model.language_model.layers.0.linear_attn.in_proj_qkv.weight` (실제 키는 `language_model.model.*`) |
| plamo-2-1b | config는 `[4096, 1, 4]`인데 conv1d 모양이 `[4096, 4, 1]` |
| gemma-3n-e4b-bf16 (오디오) | 오디오 타워 텐서 누락 (실제 키는 `model.audio_tower.*`) |
| llava-v1.6-mistral-7b-4bit | `hidden_size`에 대해 `text_config.model_type="mistral" has no known Hugging Face default` |

MLX 로더는 모델별 `sanitize` 함수에서 이 경우를 모두 처리하고 있었습니다. 나중에 작성된 XLA 로더는 자체 기대 이름 목록과 가정한 레이아웃 하나만 갖고 있었습니다.

작업 도중 이슈 댓글로 범위가 두 번 추가되었습니다.

- **expert별 재적층** (06:46 댓글, #4189 / PR #4208에서). MoE 컴파일 오류가 고쳐지자 `mixtral-8x7b-instruct-v0.1-4bit`(`block_sparse_moe.experts.N.w1/w2/w3`)와 `qwen1.5-moe-a2.7b-chat-4bit`(`mlp.experts.N.gate_proj/up_proj/down_proj`)가 XLA 로더까지 도달해 "dense checkpoint is missing 96 / 72 graph weight(s)"로 실패했습니다. 로더는 적층된 `switch_mlp` 레이아웃만 읽었습니다. 손으로 재적층한 사본은 이미 일관된 텍스트를 생성했으므로 빠진 것은 로더뿐이었습니다.
- **다른 shard의 양자화 동반 텐서** (08:14 댓글, #4195 / PR #4212에서). YaRN이 지원되자 `olmo-3.1-32b-think-4bit`가 IREE 로더에서 `model.layers.37.mlp.up_proj.biases ... not found`로 멈췄습니다. `.biases`는 shard 3에, `.weight`와 `.scales`는 shard 2에 있습니다. `upload_weights_with_sink`는 동반 텐서를 가중치가 있는 shard에서만 찾았습니다. `olmo3-32b-4bit`도 같은 배치입니다.

### 1.2 기존 문제점

- **XLA의 계열당 단일 레이아웃**: 이름 루트, conv 방향, expert 저장 방식이 XLA 리더에 고정 가정으로 들어 있었습니다.
- **지식 중복**: 올바른 규칙은 이미 `src/models/qwen3_5.rs`, `src/loading/vlm_gemma.rs`, `src/models/plamo2.rs`, `src/models/switch_layers.rs`, `src/models/mixtral.rs`에 `MlxArray`에 묶인 형태로 있었고, XLA는 이를 재사용할 수 없었습니다.
- **shard 지역성**: 가중치의 `.scales` / `.biases` / `.global_scale`을 가중치 자신의 `SafeTensors` 뷰에서만 읽었습니다.
- **조용한 fallback** (리뷰에서 발견): native head, `MLXCEL_XLA_QUANT=packed`, packed expert bank 결정의 바탕인 dtype probe가 해석된 루트를 적용하지 않았습니다. 그래서 mlx-vlm Qwen3.5 변환본에서는 모든 probe가 없음으로 읽혀, 로더가 아무 말 없이 로드 시 역양자화로 물러났습니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 표준 체크포인트를 OpenXLA에서 쓸 수 없음 | 높음 | 높음 (이슈의 체크포인트 9개 모두 실패) |
| 체크포인트 해석이 MLX와 XLA 사이에서 어긋남 | 중간 | 높음 (모든 규칙이 두 벌) |
| packed 체크포인트가 조용히 packed 경로를 잃음 | 중간 | 중간 (dtype probe 버그) |

## 2. 기술적 검토 사항

### 2.1 보안 관점

shard 이름은 여전히 `is_plain_shard_name`을 거치므로 인덱스에 경로 이탈 항목이 있으면 로드가 실패합니다. `Shards`는 인덱스나 헤더 내용으로 경로를 만들지 않고, 주어진 경로만 색인합니다. 재적층 버퍼 크기는 `checked_mul`로 계산하고 overflow 시 이름이 있는 오류를 돌려줍니다. 둘 이상의 shard에 저장된 텐서 이름은 읽을 때 두 shard를 밝혀 거부하며, 이는 적층 이름과 expert별 원본 각각에 적용됩니다. 재적층 bank는 모든 expert의 dtype과 모양이 같아야 하고 config의 expert 수와도 맞아야 합니다. Gemma 3n conv 순열은 기대 모양의 정확한 PyTorch 형태에서만 실행됩니다.

| 문제 | 심각도 | 상태 |
|------|--------|------|
| `tensor_or_restack`의 검사 없는 `len * sources.len()` | 낮음 | 수정됨 (`eac665783`) |
| 두 shard에 저장된 expert별 원본을 오류 없이 첫 번째에서 읽음 | 낮음 | 수정됨 (`eac665783`) |
| `H == W == I`일 때 Gemma 3n conv2d 방향 구분 불가 (MLX로 읽음) | 낮음 | 미해결. 배포된 오디오 conv 중 그런 모양은 없음 |

### 2.2 성능 관점

디코드 경로 변화는 없습니다. 로드 시 비용은 다음과 같습니다.

- 재적층 bank는 한 번에 텐서 하나씩 소유 사본으로 유지됩니다(Mixtral 4비트 `w1` bank 하나가 약 235 MB). 업로드 동안 모든 shard가 매핑된 상태이지만, 이 페이지들은 깨끗한 파일 기반 페이지입니다.
- `checkpoint_tensor_dtypes` probe(head, scales, packed experts)는 매번 모든 shard 헤더를 다시 매핑하고 파싱하며, Gemma 3n과 Molmo2 resolver가 한 번 더 파싱합니다. 업로드에 비하면 작고, `Shards` 하나를 공유하면 없앨 수 있습니다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. 기존에 로드되던 체크포인트는 `CheckpointRoot::IDENTITY`와 직접(비재적층) 경로로 해석됩니다.
- **새 의존성**: 없음 (`memmap2`, `safetensors`는 이미 사용 중).
- **MLX 경로**: Qwen3.5, Gemma 3n, PLaMo 2, SwitchGLU, Mixtral의 sanitize 결과 가중치 맵은 바뀌지 않고, 기존 테스트도 그대로입니다.

### 2.4 코드 품질 관점

- **테스트**: spec crate, `checkpoint_root`, `checkpoint_shards_tests.rs`, `iree_checkpoint_tests.rs`, `gemma3n_audio_weights`, `qwen3_next_config`, `emitter::config`, `quant_plan_tests.rs`, MLX `qwen3_5` sanitize에 걸쳐 `#[test]` 함수 43개 추가.
- **바뀐 기대값 하나**: `iree::whole_graph_shape_tests::mlx_depthwise_conv_takes_the_graph_layout_on_every_stem`은 `linear_attn.conv1d.weight`를 MLX `[C, K, 1]` 모양을 유지하는 텐서로 나열했습니다. 이 텐서는 이제 `delta_model.rs`가 선언한 `[C, 1, K]`로 reshape되며, 이것이 바로 이 이슈가 바꾸는 동작이므로 이름을 reshape 목록으로 옮겼습니다.
- **기술 부채**: 감소. 레이아웃 사실마다 정의가 하나뿐입니다.

## 3. 기술적 선택과 그 이유

### 3.1 XLA 전용 resolver 대신 공용 spec crate

**컨텍스트:** 이슈 본문은 #4203의 방향(백엔드 중립 모델 사실은 `mlxcel-model-spec`에 둔다)에 따라 "XLA 전용 resolver를 추가하지 말 것"을 요구했습니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| XLA 전용 resolver | diff가 가장 작음 | 규칙마다 세 번째 사본이 생기고 MLX와 어긋남 |
| **선택: spec crate 규칙을 두 백엔드가 호출** | 사실 하나에 규칙 하나, MLX 테스트가 XLA 동작도 지킴 | MLX 호출부를 결과가 같도록 다시 연결해야 함 |

**선택 이유:** 이 레이아웃들의 검증된 기준은 MLX sanitize 코드입니다. 그 규칙을 이름과 모양만 받는 순수 함수(`resolve_root(family, has_tensor)`, `depthwise_conv_orientation(shape)`, `per_expert_sources(stacked, expected, has_tensor)`)로 꺼내면 `MlxArray`가 없는 로더에서도 호출할 수 있습니다.

### 3.2 루트를 한 번 해석하고 기대 이름을 재작성

**컨텍스트:** XLA 로더는 Hugging Face 형태로 쓰인 기대 이름 목록에서 시작하며, 텐서가 없으면 여전히 정확한 이름으로 실패해야 합니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| MLX sanitize처럼 모든 체크포인트 키를 canonical로 변환 | MLX와 같은 방식 | 오류 메시지가 파일의 키가 아닌 canonical 이름을 밝힘 |
| **선택: 레이아웃마다 텐서 하나를 probe한 뒤 기대 이름을 그 루트로 재작성** | 체크포인트당 probe 한 번, 오류가 실제 체크포인트 키를 밝힘 | 계열마다 probe 텐서가 필요 |

`resolve_root`는 어떤 레이아웃도 맞지 않는 체크포인트(시도한 probe를 모두 밝힘)와 둘이 맞는 체크포인트(두 루트가 모두 있음)를 추측하지 않고 거부합니다. Qwen3.5는 `model.embed_tokens.weight`를 `model.language_model.*`, `language_model.model.*`, 맨 `model.*` 아래에서 probe하고, Gemma 3n은 첫 오디오 subsample conv를 `model.*`과 맨 이름에서 probe합니다.

### 3.3 expert별 텐서를 디스크가 아닌 업로드 시점에 재적층

**컨텍스트:** 그래프는 적층된 `[E, ...]` expert bank를 받습니다. Mixtral과 Qwen1.5-MoE 변환본은 `experts.N.*`로 저장합니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 사용자가 재적층 스크립트를 실행 | 로더 변경 없음 | 모든 표준 체크포인트에 수작업 단계 |
| 그래프가 expert별 입력을 받도록 변경 | 복사 없음 | 그래프와 커널이 바뀌고 packed expert 경로가 갈라짐 |
| **선택: `Shards::tensor_or_restack`이 업로드 시 메모리에서 bank를 만듦** | 표준 체크포인트가 로드되고 그래프는 그대로 | 업로드 동안 bank마다 소유 사본 하나 |

expert는 mlx-lm과 MLX 로더처럼 0부터 첫 빈 번호 전까지 연속으로 모으고, 그 수를 config와 대조합니다. 같은 규칙이 `.scales`, `.biases`, `.global_scale`도 재적층하므로 packed expert bank는 packed 경로를 유지합니다(qwen1.5-moe-a2.7b-chat-4bit에서 bank가 packed로 유지됨을 확인).

### 3.4 모든 shard에 걸친 이름 인덱스

**컨텍스트:** olmo-3.1-32b-think-4bit는 가중치의 `.biases`를 다른 shard에 저장합니다.

**선택:** `Shards::new`가 각 shard 헤더를 한 번 파싱해 이름에서 shard로 가는 맵을 만듭니다. 가중치, 동반 텐서, expert별 원본의 모든 읽기가 이 맵을 거치므로 shard 지역성은 더 이상 상관없습니다. 두 번 저장된 이름은 색인 시점에 거부하지 않고 기록만 해 두어, 실제로 읽히는 텐서만 그 때문에 실패합니다.

### 3.5 #4216과의 머지 해결

**컨텍스트:** 이 브랜치가 열려 있는 동안 #4216(텐서별 양자화 계획과 강제)이 main에 들어왔습니다. #4216은 같은 업로드 경로를 다시 썼습니다. `quant_load::dequantize_packed`는 shard 하나의 `SafeTensors`에서 텐서별 `QuantSpec`을 해석했고, `quant_plan::validate_checkpoint_quantization`은 이름을 그대로 또는 `language_model.`을 붙여서만 헤더를 검사했습니다.

**해결 (머지 커밋 `01433a2ab`):** #4216의 텐서별 해석은 유지하고, 그 조회를 이 브랜치의 해석된 루트와 cross-shard 인덱스로 보냅니다.

- `iree_quant_load.rs`: `dequantize_packed`, `resolve`, `global_scales`가 `&SafeTensors` 대신 `&Shards`와 config의 expert 수를 받습니다. `.scales`, `.biases`, `.global_scale`은 어느 shard에서든 해석되고 가중치처럼 expert별 텐서에서 재적층됩니다. `packed_parts_match_top_level`은 dtype probe와 같은 shard 집합(`checkpoint_shard_paths`)을 읽고, 체크포인트 루트, `language_model.` 접두사, expert별 재적층을 거쳐 이름을 해석합니다.
- `emitter/quant_plan.rs`: 새 `header_tensor`(직접 찾거나, expert별 헤더로 `[E, ...]` 항목을 합성하고 expert끼리 다르면 거부)와 `header_checkpoint_tensor`(루트 재작성 뒤 그대로, 그리고 `language_model.`을 붙여 시도)를 추가했습니다. `validate_checkpoint_quantization`과 `resolve_header_tensor`가 이를 사용하므로, 루트로 감싼 체크포인트나 expert별 체크포인트도 config 시점에 건너뛰지 않고 검사됩니다.
- `gemma3n_audio_runtime.rs`: 브랜치의 선택적 양자화와 해석된 오디오 루트를 유지하고, `QuantConfig`가 더 이상 `Copy`가 아닌 점에 맞췄습니다.
- `QuantConfig`를 struct literal로 만들던 브랜치 fixture는 `QuantConfig::affine`을 쓰도록 바꿨고, 헤더 해석의 expert별 재적층을 검사하는 단위 테스트를 추가했습니다.

**트레이드오프:** config 시점 검사와 업로드는 이름 규칙을 공유하지만, 규칙을 적용하는 코드(헤더 맵 대 `Shards`)는 공유하지 않습니다. 두 쪽은 같은 spec crate 함수와 양쪽 테스트로 맞춰 둡니다.

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
XLA 기대 이름 (HF 형태) -> 가중치의 shard -> 그 shard에서 .weight, .scales, .biases

[After]
mlxcel-model-spec: tensor_names / layout / expert_layout / config_defaults
        |                                      |
MLX sanitize (qwen3_5, vlm_gemma,      XLA: CheckpointRoot::resolve (한 번)
plamo2, switch_layers, mixtral)              -> 기대 이름 재작성
                                             -> Shards (모든 shard 색인)
                                             -> 텐서 또는 [E, ...] 재적층
                                             -> 동반 텐서는 이름으로, 어느 shard든
```

### 4.2 주요 코드 변경

- `src/lib/mlxcel-model-spec/src/tensor_names.rs`: `NameLayout`, `RootRule`, `TensorFamily::{Qwen35Text, Gemma3n}`, `resolve_root`, `translate`.
- `src/lib/mlxcel-model-spec/src/layout.rs`: `depthwise_conv_orientation`, `is_depthwise_conv_shape`, `is_raw_conv1d_layout`, torch에서 MLX로의 conv1d / conv2d 축.
- `src/lib/mlxcel-model-spec/src/expert_layout.rs`: 적층 이름 파싱, Mixtral `w1/w3/w2` 별칭, `per_expert_sources`.
- `src/lib/mlxcel-xla/src/checkpoint_root.rs`, `checkpoint_shards.rs`: 루트 재작성과 재적층을 포함한 cross-shard 인덱스.
- `src/lib/mlxcel-xla/src/iree.rs`: dense 업로드가 `Shards`를 거침. `checkpoint_tensor_dtype(s)`가 해석된 루트로 이름을 재작성(`712389932`). whole-graph reshape이 MLX 방향 conv를 받아들임.
- `src/lib/mlxcel-xla/src/emitter/recurrent_checkpoint.rs`: conv 검사가 두 방향을 모두 받아들임. `adopt_delta_norm_layout`은 gated-delta conv가 모두 이미 MLX 레이아웃이면 `1 + w` norm 규약을 끕니다. mlx 변환이 이미 norm 가중치에 `+1`을 더해 두었기 때문입니다.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: `model_type = "mistral"`을 Llama attention 그래프에 연결. `sliding_window`가 설정되어 있으면 이름을 밝혀 거부.

## 5. 학습 포인트

### 5.1 이름과 모양만 받는 순수 함수로서의 레이아웃 사실

`has_tensor: &dyn Fn(&str) -> bool`이나 `&[usize]` 모양을 받는 레이아웃 규칙은 `MlxArray` 맵, safetensors 헤더 맵, `Shards` 인덱스 어디에서든 똑같이 동작합니다. 그래서 config 시점 헤더 검사, dtype probe, 업로드가 자료구조를 공유하지 않고도 같은 규칙을 적용할 수 있습니다.

### 5.2 추측하지 말고 모호함을 거부

두 루트를 모두 가진 체크포인트, 여러 shard에 중복된 텐서 이름, 연속되지 않은 expert 번호, 모양이 다른 expert는 모두 관련 텐서를 밝히는 메시지와 함께 실패합니다. 조용히 하나를 고르는 로더는 눈에 보이는 오류 없이 잘못된 가중치를 로드할 수 있습니다.

## 6. 추가 학습 리소스

### 관련 PR/이슈
- Issue #4191: 이 PR이 닫는 이슈. 범위 추가 댓글 두 개 포함.
- Epic #4202: OpenXLA 체크포인트 지원 범위.
- PR #4209 / issue #4203: 이 작업의 기반인 `mlxcel-model-spec` crate.
- PR #4208 / issue #4189: expert별 레이아웃을 드러낸 MoE f16 컴파일 수정.
- PR #4212 / issue #4195: Olmo 체크포인트에 필요한 YaRN. cross-shard 동반 텐서를 드러냄.
- PR #4216 / issue #4193: 텐서별 양자화 계획. `01433a2ab`에서 이 브랜치에 머지됨.

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 29 |
| 추가 줄 | +2552 |
| 삭제 줄 | -325 |
| 추가 테스트 | 43 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|-----|------|
| Spec crate | 모듈 4개 | `tensor_names`, `layout`, `expert_layout`, `config_defaults` Mistral 행 |
| XLA 로더 | 새 모듈 2개, 변경 8개 | cross-shard 인덱스, 루트 재작성, conv 방향, Gemma 3n 오디오 루트, 양자화 동반 텐서 |
| MLX 호출부 | 5 | 공용 규칙으로 전환, 결과 동일 |
| 문서 | 2 | `src/lib/mlxcel-xla/README.md`의 "Checkpoint layouts", `docs/architecture.md` |

### 관련 커밋
| Hash | 유형 | 메시지 |
|------|------|--------|
| `c7352b4f1` | fix | resolve checkpoint layouts through the shared spec crate |
| `c4a25d5a6` | merge | origin/main (Olmo 체크포인트용 #4212 YaRN 반영) |
| `712389932` | fix | resolve the checkpoint root in the tensor dtype probes |
| `eac665783` | fix | harden restacking and fill checkpoint layout test gaps |
| `01433a2ab` | merge | origin/main (#4216, #4217 반영. 충돌 해결은 3.5 참고) |

## 8. 후속 조치

### 완료 필요
- [ ] 알려진 CI 공백: `iree` 게이트가 걸린 `mlxcel-xla` 단위 테스트를 실행하는 CI job이 없습니다. `checkpoint_shards`와 `iree` 모듈(`iree_checkpoint_tests.rs`, `whole_graph_shape_tests` 포함)은 `#[cfg(feature = "iree")]`입니다. `xla-compile`은 루트 `mlxcel` 패키지에 대해서만 `cargo check` / `cargo clippy --features cuda,xla-iree --all-targets`를 돌리므로 `mlxcel-xla`는 일반 의존성으로 컴파일되고 그 `#[cfg(test)]` 모듈은 빌드되지 않습니다. nightly-verify는 `mlxcel-xla` 테스트를 기본 feature로 돌리며, 거기서 `iree`는 꺼져 있습니다. 위에서 말한 낡은 `whole_graph_shape` 기대값도 수동 실행으로만 발견되었습니다. 이 PR에서는 해당 테스트를 IREE 링크 레시피로 빌드해 `--test-threads=1`로 손수 실행했습니다(696개 통과).

### 향후 개선 사항
- dtype probe와 업로드가 `Shards` 하나를 공유해 헤더 재파싱을 없앰.
- XLA 기대 이름 목록을 MLX 로더의 선택적 사전 검사로 노출 (이슈에서 후속 작업으로 명시).
- `whole_graph_shape`의 `[c, k, 1]` 분기 안에서 항상 참인 `depthwise_conv_orientation == Mlx` 재검사 제거 (외관상 문제).

## 부록

### A. 테스트 결과

GB10, IREE CUDA, release 빌드, greedy, 별도 표기가 없으면 프롬프트는 `Explain in two sentences why the sky is blue.`

| 체크포인트 | 모드 | 결과 |
|---|---|---|
| plamo-2-1b | generate, serve | 일관됨 |
| qwen3.5-0.8b-4bit | generate, serve | 일관됨 (reasoning). `MLXCEL_XLA_QUANT=packed`에서도 역양자화 fallback 없이 일관됨 |
| gemma-3n-e4b-bf16 | generate 텍스트, generate와 serve 오디오 | 일관됨. `speech.flac` 전사 정확 |
| llava-v1.6-mistral-7b-4bit, llava-next-mistral-7b-4bit | generate와 serve, 텍스트와 이미지 | 일관됨. 도형 설명 정확 |
| mixtral-8x7b-instruct-v0.1-4bit | generate, serve | 일관됨 |
| qwen1.5-moe-a2.7b-chat-4bit | generate, serve | 일관됨, expert bank packed 유지 |
| olmo-3.1-32b-think-4bit, olmo3-32b-4bit | generate, serve | 일관됨 (reasoning) |

로컬 검사: `cargo test -p mlxcel-model-spec`, `mlxcel-xla` `iree` lib 테스트(696개 통과, 수동), 변경 모듈 대상 `mlxcel-xla` release lib 테스트(191개 통과), 범위를 좁힌 MLX lib 테스트(`qwen3_5`, `switch_layers`, `plamo2`, `mixtral`, `llava`, `gemma3n`, `sanitize_gemma`), `iree` 유무 양쪽의 clippy `-D warnings`, `cargo fmt --check`. #4216 머지 뒤: fmt, 라이선스 헤더, clippy, `mlxcel-model-spec`와 `mlxcel-xla` lib 스위트, IREE `checkpoint_layout_tests`와 `whole_graph_shape_tests`.
