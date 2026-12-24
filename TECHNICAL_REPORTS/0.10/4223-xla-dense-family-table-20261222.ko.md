# 기술 보고서: PR #4223 - 선언형 dense family 테이블과 OpenXLA 신규 family 6종

**작성일**: 2026-12-22
**상태**: 완료, 머지 전에 리포트 기록 (closes #4194, epic #4202의 일부)
**언어**: Rust (공유 spec crate, OpenXLA emitter와 loader, MLX 모델 파일), MLIR golden
**위험도**: 중간 (기존 OpenXLA family 11종이 새 코드 경로로 옮겨가지만 golden은 byte 단위로 동일; GLM-4 MLX 정확성 수정 1건과 HunYuan RoPE base의 MLX 동작 변경 1건)

## 요약

이 PR 전에는 dense OpenXLA family마다 `Config::from_json_str`에 match arm이 하나씩 있었고, 각 arm이 같은 Llama 기본값에 몇 가지 override만 덧붙여 반복했다. family의 backend-neutral 사실(norm 종류, block 배치, RoPE 배치, tie 기본값)은 OpenXLA emitter와 MLX 모델 파일에 따로 적혀 있었다. 이 PR은 그 arm들을 선언형 테이블(`src/lib/mlxcel-xla/src/emitter/dense_family.rs`)로 바꾸고, 각 행이 backend-neutral 사실을 새 `mlxcel_model_spec::dense_family` 모듈에서 읽게 한다. MLX 모델도 같은 모듈을 읽는다.

기존 family 11종이 golden을 byte 단위로 유지한 채 테이블로 옮겨졌고, 신규 family 6종(mistral, ernie4_5, exaone4, hunyuan_v1_dense, olmo, glm4)이 추가됐다. 신규 family는 모두 GB10 실제 체크포인트에서 MLX backend와 같은 token id로 디코딩한다. 두 backend를 비교하는 과정에서 MLX GLM-4 block의 residual 버그를 찾았고, 별도 커밋(`77c874ccb`)으로 고쳤다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 MLX backend가 이미 서비스하는 dense family를 OpenXLA backend로 넓히는 작업이다. 대부분은 Llama와 설정만 다르다: bias 스위치, fused projection, 다른 norm, partial rotary 폭 정도다. 기존 구조에서는 family를 하나 추가할 때마다 `emitter/config.rs`에 Llama 기본값을 복사한 arm이 하나 더 생겼고, "GLM-4는 인접 쌍을 회전한다", "HunYuan의 q/k norm 기본값은 켜짐" 같은 사실을 MLX 모델과 손으로 맞춰야 하는 곳이 하나 더 생겼다.

### 1.2 기존 문제점

- **중복된 arm**: llama, minicpm, seed_oss, mimo, internlm3, exaone, granite, cohere, cohere2, stablelm, starcoder2가 각자 `Config::from_json_str` arm을 갖고 같은 설정을 반복했다.
- **두 번 적힌 사실**: norm 종류, RoPE 배치, RoPE base 규칙, tie 기본값, q/k norm 기본값이 두 backend에 literal로 따로 있었고, 둘을 같게 유지하는 장치가 없었다.
- **낡은 거부**: ERNIE 4.5는 interleaved RoPE 때문에 거부됐고(`rejects_ernie4_5_interleaved_rope`), 지원하지 않는 family 메시지는 emitter가 지원하는 목록 대신 여전히 #501을 가리켰다.
- **빠진 family**: mistral(#4220의 특수 처리로만 존재), ernie4_5, exaone4, hunyuan_v1_dense, olmo, glm4는 `MLXCEL_BACKEND=xla`로 실행할 수 없었다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 옮긴 family가 다른 graph를 생성 | High | Low (등록된 golden이 모두 byte 단위로 재현됨) |
| 공유 사실이 다시 backend 간에 어긋남 | Medium | 두 backend가 spec crate를 읽은 뒤로는 Low |
| emitter가 재현하지 못하는 config 변형이 조용히 서비스됨 | High | 이름을 붙인 거부가 없으면 Medium |

## 2. 기술적 검토 사항

### 2.1 보안 관점

보안 점검(커밋 `a1ab05f15`)은 악의적이거나 잘못된 `config.json` 값에 대해 config reader를 강화했다. 아래 경우는 늦게 실패하거나 잘못된 shape를 계산하는 대신 parse 시점에 이름을 붙여 거부한다.

| 입력 | 이전 | 이후 |
|------|------|------|
| OLMo `d_model * mlp_ratio` overflow | 검사 없는 곱셈 | `olmo_mlp_hidden_size`가 `None`을 반환하고 config 거부 |
| `n_heads`의 양의 배수가 아닌 OLMo `d_model` | 늦은 shape 실패 | `olmo_canonical_config`에서 거부 |
| OLMo `n_kv_heads != n_heads` | 늦은 실패 | 이름을 붙여 거부 |
| OLMo `rope_traditional = true` | MLX와 다르게 회전 | 이름을 붙여 거부 |
| 유한하지 않거나 양수가 아닌 `partial_rotary_factor`, 또는 회전 폭이 홀수나 0이 되는 값 | 허용 | 거부 |
| head 폭 2 이하에서의 HunYuan alpha, 또는 유한하지 않은 base | 0으로 나누기 또는 무한대 base | `checked_ntk_alpha_rope_base`가 `None`을 반환하고 MLX 모델은 load 실패 |
| `layer_types`로만 주어진 EXAONE-4 hybrid 배치 | full attention으로 서비스 | 거부 |

신규 행과 함께 추가된 이름 붙은 거부는 emitter가 graph를 재현하지 못하는 설정을 다룬다: Mistral의 null이 아닌 `sliding_window`, ERNIE `use_bias`, EXAONE-4 `sliding_window_pattern`, 그리고 OLMo의 `clip_qkv`, `rope = false`, `alibi`, sequential이 아닌 `block_type`, swiglu가 아닌 `activation_type`, 기본값이 아닌 `layer_norm_type`, `layer_norm_with_affine`, `attention_layer_norm`, `multi_query_attention`, `include_bias`, `scale_logits`.

### 2.2 성능 관점

GLM-4가 Molmo, OLMo와 함께 `Config::supports_f16_resident`(`emitter/config.rs`)에 들어갔다. GLM-4 체크포인트는 `gate_up_proj`를 fuse하고, fused 행은 예전에 f32 업로드를 강제했다. 이제 f16 precision에서는 f16으로 올라가므로 glm-4-9b의 weight 메모리와 step당 weight 읽기가 대략 절반이 된다. 이 PR에서 throughput은 측정하지 않았다.

### 2.3 호환성/의존성 관점

- **Breaking change**: API 수준에서는 없다. MLX 동작 변경 두 가지:
  - GLM-4(`src/models/glm4.rs`)는 이제 MLP 주변에서 norm되지 않은 residual을 유지한다. 출력이 깨진 텍스트에서 올바른 답으로 바뀐다(3.3절).
  - HunYuan(`src/models/hunyuan_v1_dense.rs`)은 `rope_scaling` 블록 type이 `dynamic`이고 `alpha`가 0이 아닐 때만 NTK-alpha 확장을 적용한다. 예전에는 scaling type과 상관없이 `alpha`를 적용했고, `alpha = 0`이면 RoPE base가 0이 됐다. 공개 HunYuan 체크포인트는 `dynamic`을 선언하므로 base는 그대로다.
- **Stop token**: `mlxcel_model_spec::stop_tokens`에 신규 family 6종의 행이 추가됐다. ERNIE, EXAONE-4, HunYuan, OLMo, GLM-4의 MLX `eos_token_ids()`는 같은 행의 `canonical_stop_ids`를 반환하며, id는 이전과 같다.
- **신규 의존성**: 없음.

### 2.4 코드 품질 관점

- `Config::from_json_str`에서 family별 arm 약 290줄이 빠졌다. 그 자리를 테이블(`dense_family.rs`), family reader(`dense_family_readers.rs`), 테스트(`dense_family_tests.rs`, 19개)가 대신한다.
- spec 모듈에 테스트 6개, stop-token 테이블에 9개가 있다.
- `models::popular_dense_batched_decode_tests::glm4_block_keeps_the_unnormed_residual_around_the_mlp`가 합성 단일 block 검사로 GLM-4 수정을 고정한다.

## 3. 기술적 선택과 그 이유

### 3.1 family를 backend-neutral 사실과 XLA 전용 스위치로 나눔

**컨텍스트:** 어떤 사실은 모든 backend에서 성립한다: GLM-4는 인접 쌍을 회전하고, OLMo LayerNorm에는 weight가 없고, HunYuan은 alpha로 base를 늘린다. 다른 것은 OpenXLA emitter가 graph를 만드는 방식에만 관련된다: weight scheme, bias와 fusion 스위치, partial rotary 기본값.

| 대안 | 장점 | 단점 |
|------|------|------|
| A: `mlxcel-xla` 안의 단일 테이블 | 파일 하나 | MLX가 자기 literal을 유지하고 어긋남이 계속됨 |
| B: 전부 spec crate에 | 출처 하나 | spec crate가 XLA weight scheme과 graph 스위치를 알게 됨 |
| **선택: 사실은 `mlxcel_model_spec::dense_family`, 스위치는 XLA 행** | 사실마다 소유자가 하나, spec crate는 backend-neutral 유지 | 행 하나를 두 곳에서 읽음 |

**선택 이유:** `DenseFamilyFacts`(`NormKind`, `BlockLayout`, `RopeLayout`, `RopeBase`, `QkNormFacts`, tie 기본값)는 두 backend가 합의해야 하는 내용이므로 둘 다 의존하는 곳에 둔다. `DenseFamily` 행은 `&'static DenseFamilyFacts`와 스위치를 갖고, config 하나에 대해 `DenseSettings`로 풀린다. MLX 코드도 같은 상수를 읽는다: `olmo.rs`는 norm epsilon, `mlp_ratio`와 `rope_theta` 기본값, `olmo_mlp_hidden_size`를, `ernie4_5.rs`와 `glm4.rs`는 RoPE 배치를, `hunyuan_v1_dense.rs`는 `ntk_alpha_applies`와 `checked_ntk_alpha_rope_base`를 가져온다. GLM-4의 `attention_bias`, HunYuan의 `use_qk_norm`, ERNIE의 tie 기본값도 이 모듈에서 온다.

### 3.2 두 backend에 하나의 NTK-alpha 규칙

**컨텍스트:** HunYuan은 RoPE base를 `theta * alpha^(d / (d - 2))`로 계산한다. MLX 모델은 `rope_scaling` 블록이 있으면 type과 상관없이 이를 적용했다. 새 OpenXLA 행은 규칙을 정해야 했다.

**결정:** `ntk_alpha_applies(scaling_type, alpha)`는 type이 `dynamic`이고 `alpha`가 0이 아닐 때만 참이며, 두 backend 모두 이를 호출한다. XLA 쪽 reader는 `rope_config::rope_base_from_json`이다. base는 MLX 모델이 원래 쓰던 f32로 계산하므로 두 backend가 같은 값으로 회전한다.

**트레이드오프:** 공개되지 않은 형태의 config(`dynamic`이 아닌 블록에 `alpha`가 있거나 `alpha = 0`)에서는 MLX 동작이 바뀐다. 규칙을 둘로 유지하면 그런 config에서 XLA와 MLX 비교가 의미를 잃는다.

### 3.3 GLM-4 MLX block 수정을 별도 커밋으로

**컨텍스트:** 첫 GLM-4 비교가 일치하지 않았다. MLX block은 MLP 전에 residual을 `post_attention_layernorm(h)`로 바꿔치기해서, MLP 출력이 norm된 stream에 더해졌다. transformers의 `Glm4DecoderLayer`, mlx-lm의 `glm4.py`, 그리고 이 저장소의 GLM-4V block은 모두 MLP 입력만 norm한다. glm-4-9b-0414-4bit에서 MLX backend는 `isisisis...`를 디코딩했다.

**결정:** `forward`와 `forward_batched` 모두에서 `h`를 residual로 유지하고 `post_attention_layernorm(h)`를 MLP에 넣는다. 이 수정은 테이블 작업과 분리된 커밋 `77c874ccb`라서, OpenXLA 변경을 건드리지 않고 빼거나 별도 PR로 나눌 수 있다. 수정 후 해당 체크포인트에서 MLX와 XLA는 token 단위로 동일하다.

### 3.4 근사 대신 이름을 붙여 거부

config가 emit된 graph가 하지 않는 동작(Mistral의 sliding window, bias가 있는 ERNIE projection, OLMo `clip_qkv`)을 요구하면 reader는 해당 필드 이름을 담은 에러를 반환한다. 그런 config를 기본 graph로 서비스하면 그럴듯하지만 틀린 텍스트가 나오고, 이는 load 에러보다 진단하기 어렵다.

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
config.json -> Config::from_json_str -> match model_type { llama => ..., cohere => ..., ... }
src/models/<family>.rs -> 같은 사실을 자체 literal로 보유

[이후]
config.json -> dense_family::lookup(model_type) -> DenseFamily 행
                 |-- canonicalize (OLMo hf_olmo 이름 -> HF Llama 이름)
                 |-- 공유 스위치 + reader (family 전용 필드, 거부)
                 `-- facts: &mlxcel_model_spec::dense_family::<FAMILY>
             -> DenseSettings -> Config
src/models/<family>.rs -> mlxcel_model_spec::dense_family::<FAMILY> / helper
```

테이블은 15개 행으로 `model_type` 17개를 다룬다. MoE arm은 건드리지 않았다(#4196이 수정). #4220이 추가한 `mistral` arm은 테이블 행으로 대체됐고, 그 테스트 2개는 그대로 통과한다. 지원하지 않는 family 메시지는 테이블의 label 목록을 보여준다.

### 4.2 신규 행을 위한 emitter와 loader 추가

| 추가 항목 | 사용 family | 효과 |
|-----------|-------------|------|
| `qk_norm_after_rope` | hunyuan_v1_dense | per-head q/k RMSNorm을 RoPE 뒤에 적용 |
| `norm_weightless` | olmo | graph가 norm 인자를 받지 않고 loader도 norm tensor를 읽지 않음 |
| `WeightScheme::Olmo` | olmo | fused `att_proj`, `ff_proj` |
| `WeightScheme::Hunyuan` | hunyuan_v1_dense | HunYuan tensor 이름 |
| `WeightScheme::Glm4` | glm4 | q/k/v bias, fused `gate_up_proj`, sandwich norm |
| `rope_config::rope_base_from_json` | hunyuan_v1_dense | NTK-alpha로 늘린 base |
| `rope_interleaved_key` / `RopeLayout::Interleaved` | ernie4_5, glm4 | 인접 쌍 회전 |

신규 golden 디렉터리 6개(`src/lib/mlxcel-xla/assets/{mistral,ernie4_5,exaone4,hunyuan_v1_dense,olmo,glm4}/`)는 `MLXCEL_FREEZE_DENSE_FAMILIES=1`에서 `validation::tests::freeze_dense_family_goldens`로 고정했다.

### 4.3 바뀐 테스트 기대값

`emitter::config::tests::rejects_ernie4_5_interleaved_rope`는 이 PR이 없애는 거부를 검사했다. 이름을 `parses_ernie4_5_with_interleaved_rope`로 바꾸고, config가 `rope_interleaved`가 켜진 채로 parse되는지 검사한다. 그 밖의 기존 기대값은 바뀌지 않았다.

## 5. 학습 포인트

### 5.1 두 번째 backend는 참조 구현이다

GLM-4 MLX 버그가 남아 있던 이유는 그 모델 출력을 독립 구현과 비교한 적이 없어서다. XLA graph를 transformers 정의에서 새로 작성하고 MLX와 token id를 비교하자 첫 실행에서 드러났다. backend 간 token id 비교(`MLXCEL_PRINT_TOKEN_IDS=1`)는 비용이 낮으니, family가 두 번째 backend를 얻을 때마다 돌릴 만하다.

### 5.2 struct update 문법의 행은 차이만 적는다

행은 `DenseFamily { model_types: &["mistral"], facts: &spec::LLAMA_UNTIED, reader: Some(readers::mistral), ..LLAMA }` 형태로 쓴다. 리뷰어는 Llama와 다른 부분만 보면 되고, 기존 스위치로 차이를 표현할 수 있는 새 family는 행 하나와 golden 하나로 끝난다.

## 6. 추가 학습 리소스

### 관련 PR/이슈

- Issue #4194: 이 PR이 구현하는 dense family descriptor.
- Epic #4202: OpenXLA family 범위 확장.
- PR #4220: 이 테이블이 대체하는 `mistral` 특수 처리와, 같은 spec crate의 공유 checkpoint layout 규칙을 추가했다.
- Issue #4196: 이 PR이 건드리지 않은 MoE arm을 수정한다.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 40 |
| 추가 줄 | +5389 (약 3,200줄이 MLIR golden과 그 config) |
| 삭제 줄 | -264 |
| 추가 테스트 | 테이블 19, spec 6, stop-token 9, GLM-4 block 1 |

### 카테고리별 변경

| 카테고리 | 요약 |
|----------|------|
| 아키텍처 | dense family 테이블, `mlxcel_model_spec::dense_family` |
| 신규 family | OpenXLA에서 mistral, ernie4_5, exaone4, hunyuan_v1_dense, olmo, glm4 |
| 정확성 | GLM-4 MLX MLP residual, 공유 NTK-alpha 규칙 |
| 보안 | config reader의 이름 붙은 거부와 overflow 검사 |
| 성능 | f16 precision에서 GLM-4 f16-resident |
| 문서 | mlxcel-xla README와 `docs/architecture.md`에 테이블 설명 |

### 관련 커밋

| Hash | Type | Message |
|------|------|---------|
| `a0e6e328b` | feat | declarative dense family table and six new families |
| `77c874ccb` | fix | keep the un-normed residual around the GLM-4 MLP |
| `86937f44e` | refactor | read the remaining dense family defaults from the spec crate |
| `a1ab05f15` | fix | harden the dense family config readers and keep GLM-4 f16-resident |
| `ceca687c4` | update | document the dense family table and test two refusals |

## 8. 후속 조치

### 완료 필요

- [ ] ERNIE tokenizer: mlxcel은 ernie-4.5-0.3b-pt의 `tokenizer.json`을 공백마다 `<0x20>` token으로 쪼개고 `<|begin_of_sentence|>`를 여러 조각으로 나눈다(파일에 Metaspace 단계가 없고 added token 3개가 있다). 그래서 두 backend 모두 잘못된 chat prompt를 받고 똑같이 품질 낮은 텍스트를 낸다. sentencepiece 공백을 손으로 넣으면 XLA는 올바르게 답하고 `</s>`에서 멈춘다. 결함은 emitter 밖, tokenizer에 있다.
- [ ] gpu-lock 누수: 검증 실행 중 고아가 된 `iree-compile` 프로세스가 부모가 사라진 뒤에도 gpu-lock을 계속 잡고 있었다. 검증 도구는 compiler 자식 프로세스가 부모와 함께 종료되거나 lock을 놓도록 해야 한다.

### 향후 개선 사항

- OLMo의 parameter-free norm은 emit된 graph에서 여전히 ones 벡터를 곱한다. 이 곱셈을 없애면 고정된 OLMo golden이 다시 써지므로, golden을 의도적으로 다시 고정하는 변경으로 미뤘다.

## 부록

### A. 테스트 결과

Golden: 기존 `src/lib/mlxcel-xla/assets/` 디렉터리에는 변화가 없고, `validation::tests::registered_fixtures_are_byte_exact`와 `emit_all_reproduces_registered_goldens`가 통과한다.

GB10 실제 체크포인트(`MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`), MLX와 token id로 비교:

| 체크포인트 | XLA vs MLX id | XLA serve |
|---|---|---|
| mistral-7b-instruct-v0.3-4bit | 동일 (187) | `The capital of France is Paris.`, `stop` |
| ernie-4.5-0.3b-pt-4bit | chat template 사용 시 동일 (64) | `length` (base 모델, 위 tokenizer 결함) |
| exaone-4.0-1.2b-4bit | 86 token까지 동일, 이후 같은 추론의 다른 표현 | 같은 답, `stop` |
| hunyuan-1.8b-4bit | 동일 (77) | 같은 답, `stop` |
| olmo-1b-hf-4bit-mlx | 동일 (48) | `length` (base 모델) |
| glm-4-9b-0414-4bit | MLX 수정 후 동일 (8) | 같은 답, `stop` |

generate와 serve 실행은 main(#4224까지)과 머지한 트리에서 다시 돌려 같은 답을 얻었다. id 비교는 그 머지 전 빌드의 결과다.

`scripts/xla/validate_arch.sh --model models/<name> --device cuda --skip-structural --oracle <f32 local-task oracle>`는 체크포인트 6개 모두에서 두 실행 gate(HF precision oracle 대비 single sequence token-exact, serve reference-exact)를 통과한다. structural gate(`cargo test -p mlxcel-xla --lib validation::tests`)는 CPU에서 따로 돌렸고 통과한다.

머지한 트리의 단위 테스트와 lint: `cargo test -p mlxcel-model-spec --profile test-fast`; `cargo test -p mlxcel-xla --lib -- validation::tests emitter::` (425 통과); `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests --profile test-fast -- -D warnings`. GB10 MLX 모델 테스트(`--features cuda --profile test-fast -- --test-threads=1`)는 OLMo, GLM, GLM-4/HunYuan/EXAONE-4 last-row-logits, GLM-4 pipeline stage executor, popular dense batched-decode 테스트, EXAONE-4 mixed-cache, `stop_tokens`, HunYuan tensor-parallel 테스트를 포함해 55 통과, 0 실패.
