# PR #4222 - 공용 MoE 및 라우팅 primitive 위의 OpenXLA MoE 계열 reader

**작성일**: 2026-12-22
**상태**: 후속 조치 필요, 머지 전 보고서 기록 (closes #4196, epic #4202의 일부)
**언어**: Rust (OpenXLA emitter config와 reader, weight spec, IREE 로더, 공용 spec crate, MLX GraniteMoE 로더), Python (HF oracle 스크립트), MLIR golden
**위험도**: 중간 (OpenXLA 백엔드에 새 계열 다섯 개와 라우팅 primitive 하나가 추가됨. 기존 계열의 golden은 바이트 단위로 같지만, decode compile flag 규칙이 GLM-4.5와 Kimi-Linear의 ragged decode도 aggressive fusion에서 빼며, dots.llm1은 실제 체크포인트로는 실행되지 않음)

## 요약

OpenXLA 백엔드는 GLM-4.5(`glm4_moe`), dots.llm1(`dots1`), ERNIE-4.5-MoE(`ernie4_5_moe`)를 낡은 `#501` 메시지로 거부했고, GraniteMoE(`granitemoe`)를 알 수 없는 model type으로 취급했으며, Qwen3.5-MoE 래퍼(`qwen3_5_moe`)를 읽지 못했습니다. 이 PR은 다섯 계열 모두를 기존 `MoeConfig`, MoE FFN, packed expert bank, router에 매핑하는 config reader를 추가하고, ERNIE용 라우팅 primitive 하나(`MoeScoring::SoftmaxCorrected`)를 더하며, Qwen4-MoE는 이름으로 거부합니다. GB10에서 GraniteMoE, ERNIE-4.5-MoE, GLM-4.5-Air, Qwen3.5-35B-A3B는 `generate`와 `serve` 모두에서 일관된 출력을 냅니다. 라우팅 종류마다 가장 작은 체크포인트(전체 또는 잘라낸 사본)가 HF fp32 oracle 대비 `validate_arch.sh` 게이트를 통과합니다. dots.llm1은 잘라낸 사본으로는 통과하지만, 공개된 4/6-bit 혼합 체크포인트는 로드 단계에서 거부됩니다.

## 1. 문제 정의

### 1.1 배경

Epic #4202는 OpenXLA의 모델 계열 지원 범위를 추적합니다. #4220(#4191을 닫음)이 체크포인트 레이아웃 사실을 `mlxcel-model-spec`으로 옮기고 IREE 로더에 cross-shard `Shards` 인덱스와 `CheckpointRoot` 이름 재작성을 넣은 뒤, 남은 MoE 공백은 config reader였습니다. emitter는 이 계열들이 필요로 하는 MoE 그래프(softmax top-k, grouped sigmoid `noaux_tc`, shared expert, packed bank)를 이미 모두 만들 수 있었지만, 이들에 대해 `MoeConfig`를 만드는 reader가 없었습니다.

### 1.2 기존 문제점

- **거부된 계열**: `glm4_moe`, `dots1`, `ernie4_5_moe`가 남은 작업을 더 이상 설명하지 못하는 `#501` 인용과 함께 거부됨.
- **알 수 없는 계열**: `granitemoe`는 알 수 없는 `model_type`. HF 체크포인트는 gate와 up을 `[E, 2I, H]` `input_linear` 텐서 하나에 합쳐 두는데, 이를 나눌 수 있는 `WeightSpec`이 없었음.
- **Qwen3.5-MoE 래퍼**: 래퍼 감지가 `qwen3_5_moe`를 받지 않았고, Qwen3-Next reader가 dense `intermediate_size`를 요구했는데 모든 층이 MoE인 config에는 이 키가 없음 (main에서 "config.json missing integer `hidden_size`").
- **ERNIE 라우팅**: HF `Ernie4_5_MoeTopKRouter`는 softmax에 `moe_statics.e_score_correction_bias`를 더해 expert 순위를 매기지만, 가중치는 보정 전 점수로 줌. 기존 `MoeScoring` 변형 중 이를 계산하는 것이 없었음.
- **하드코딩된 텐서 이름**: `weights::weight_specs`가 `switch_mlp` bank, `shared_expert` / `shared_experts` stem, `gate.e_score_correction_bias` 이름을 가정함.
- **컴파일 시간**: `--iree-dispatch-creation-enable-aggressive-fusion`을 켜면 GLM-4.5-Air ragged B=4 decode의 CUDA 컴파일이 25분 넘게 끝나지 않음.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| reader가 라우팅 필드를 잘못 매핑해 그럴듯하지만 틀린 텍스트를 냄 | 높음 | 중간 (잘라낸 사본의 oracle 게이트로 검사) |
| 잘못된 config에서 폭(width) 곱이 wrap되어 틀린 shape(release)이나 panic(debug)이 생김 | 중간 | 낮음 |
| 넓은 top-k ragged decode 컴파일로 `serve` 시작이 멈춤 | 높음 | flag 규칙이 없으면 높음 |
| 공용 spec 코드 변경으로 기존 MoE 계열 동작이 바뀜 | 높음 | 낮음 (`SWITCH_MLP` 기본값으로 golden이 바이트 단위로 같음) |

## 2. 기술적 검토 사항

### 2.1 보안 관점

신뢰할 수 없는 `config.json` 값의 입력 검증이 바뀝니다.

- `n_shared_experts * moe_intermediate_size`(GLM-4.5, dots.llm1, ERNIE)와 `2 * intermediate_size`(GraniteMoE)는 checked 연산으로 계산하고, overflow는 config를 읽는 시점에 이름을 밝혀 거부합니다 (커밋 `d56f45e41`).
- `Config::dequantized_expert_bank_bytes`는 `u128` saturating 연산이라, 터무니없는 config는 너무 큰 값으로 읽히고 host-memory guard가 거부합니다. wrap된 작은 값이 guard를 통과하는 일이 없습니다.
- `slice_expert_rows`는 expert별 band가 비었거나 버퍼 길이가 `E * rows * cols`가 아니면 `chunks_exact`에서 panic하지 않고 오류를 돌려줍니다.
- `WeightSpec::ExpertRows`의 IREE 업로드 경로는 체크포인트 shape에서 `split_fused_gate_up`으로 gate/up 분할을 다시 구하고, 두 절반 중 어느 것도 아닌 band를 거부합니다.

| 문제 | 심각도 | 상태 |
|------|--------|------|
| 잘못된 config에서 폭 곱이 wrap될 수 있음 | 중간 | 수정됨 |
| bank 크기 추정이 host-memory 한도 아래로 wrap될 수 있음 | 중간 | 수정됨 |
| 빈 expert band에서 panic | 낮음 | 수정됨 |
| host-memory guard를 건너뛸 수 있음 (8장 참조) | 낮음 | 열림 |

### 2.2 성능 관점

처리량 주장은 없습니다. PR의 GB10 실행은 정확성 확인용입니다. 측정된 변화는 ragged decode의 컴파일 시간입니다.

| 경우 (IREE 3.14.0, CUDA, GLM-4.5-Air 3층 그래프) | aggressive fusion 사용 | 기본 flag |
|------|--------|-------|
| top-k 7 또는 8, batch 2~8 | 170초 안에 끝나지 않음 | 약 6초 |
| top-k 6, batch 8 | 10초 | 약 6초 |
| top-k 8, 단일 행 | 2초 | 약 6초 |

실제 그래프에서 bisect한 결과 top-k만이 원인이었습니다 (qkv bias, RoPE, shared expert, packing, 층 수는 무관). 그래서 `Config::multi_row_decode_needs_default_fusion(rows)`는 `rows > 1`이고 top-k가 6보다 클 때만 flag를 뺍니다. 단일 행 decode와 top-6 계열(Nemotron-H, dots.llm1)은 flag를 유지합니다. 규칙이 top-k만 보므로 GLM-4.5(top-8)와 Kimi-Linear(top-8 sigmoid)의 ragged decode도 기본 flag로 바뀌며, 기본 flag에서의 실행 비용은 측정하지 않았습니다.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 이전에 로드되던 체크포인트에는 없음. 기존 계열은 `MoeTensorNames::SWITCH_MLP`를 쓰므로 weight spec과 golden이 같습니다. `resolve_packed_experts`가 이제 `Result`를 돌려주어, 들어가지 않는 dequant 경우는 500 GB 넘는 할당 시도 대신 로드 오류가 됩니다.
- **New Dependencies**: 없음. `mlxcel-model-spec`에 `fused_gate_up` 모듈이 추가됨.
- **MLX 백엔드**: `src/models/granitemoe.rs`가 `mlxcel_model_spec::fused_gate_up`으로 `input_linear`를 나누므로, 두 백엔드 모두 앞 절반을 gate, 뒤 절반을 up으로 씁니다. 결과는 같습니다.
- **Qwen3.5-MoE 기본값**: `norm_topk_prob`는 Qwen3.5 flavor에서 기본 `true`, Qwen3-Next에서는 `false`로, MLX `qwen3_5.rs`와 `qwen3_next.rs`와 같습니다. 공개된 Qwen3.5-MoE config에는 이 키가 없어서, main의 XLA reader였다면 정규화하지 않은 top-k 가중치를 썼을 것입니다.

### 2.4 코드 품질 관점

- **테스트**: 작은 config golden fixture 다섯 개(각각 MLIR 그래프 네 개)를 `validation_moe_families.rs`에 등록했고, 다섯 개 모두 main에서 실패합니다. 계열별 파싱과 텐서 이름 테스트, 보정 router 구조, ERNIE bias 채택(전부, 없음, 일부는 거부), `moe_norm_min` 거부, fusion 규칙, `fused_gate_up` 행 분할, `slice_expert_rows`, `refused_moe_configs_fail_fast_by_name`이 추가됐습니다. `moe_compile_tests`는 이제 ERNIE, GraniteMoE, Qwen3.5-MoE fixture에 대해서도 llvm-cpu와 CUDA에서 F16 `iree-compile`을 실행합니다.
- **기대값 변경**: `from_json_defers_unsupported_moe_families`에서 `glm4_moe`, `dots1`, `ernie4_5_moe` 행이 빠지고(이제 파싱됨) `("qwen4_moe", "hyper-connections")`가 추가됐습니다. `decode_compile_flags` 테스트에는 행 수 인자만 추가됐습니다.
- **기술 부채**: 약간 증가. 텐서 이름 사실 두 가지(dots.llm1의 `experts` stem과 ERNIE bias 이름)가 spec crate가 아닌 XLA reader에 있습니다. 8장 참조.

## 3. 기술적 선택과 그 이유

### 3.1 기존 primitive 위의 reader, scoring 변형 하나 추가

**컨텍스트:** 라우팅 종류 세 가지에 걸친 다섯 계열이 emitter로 가는 경로가 필요했습니다.

**고려한 대안:**

| 방안 | 장점 | 단점 |
|------|------|------|
| 계열별 emitter arm | HF 모듈을 그대로 따를 수 있음 | MoE FFN, router, packed bank가 다섯 번 중복되고, 기존 경로마다 새 golden이 필요함 |
| **선택: `MoeConfig`를 채우는 reader와 `MoeScoring::SoftmaxCorrected`** | 모든 계열이 기존 MoE 계열에서 이미 검증된 그래프 코드를 씀. primitive는 하나만 추가 | 계열별 특이점을 config 필드(`rope_interleaved`, 층 일정, multiplier)로 표현해야 함 |

**선택 이유:** GLM-4.5와 dots.llm1은 DeepSeek-V3 `noaux_tc` router입니다(correction bias, `routed_scaling_factor`, `first_k_dense_replace`, gate 없는 shared expert를 갖춘 `MoeScoring::Sigmoid`). GraniteMoE는 dense Granite arm에 재정규화한 softmax top-k를 더한 것입니다. Qwen3.5-MoE는 VLM 래퍼 뒤의 Qwen3-Next입니다. 새 수식이 필요한 것은 ERNIE뿐입니다. `softmax + bias`로 고르고, 보정 전 softmax를 `max(sum, 1e-12)`로 나눈 값으로 가중합니다.

**트레이드오프:** HF 기본값 `1e-12`가 아닌 `moe_norm_min`은 매개변수로 넘기지 않고 거부합니다. 다른 값을 쓰는 공개 체크포인트가 없기 때문입니다.

### 3.2 데이터로서의 텐서 이름 (`MoeTensorNames`)

**컨텍스트:** 계열마다 router, bank, shared expert, correction bias의 이름이 다릅니다.

**선택:** `weights::weight_specs`가 읽는 `MoeConfig.names` 필드(`router`, `bank: ExpertBank::{Stacked, FusedGateUp}`, `shared`, `correction_bias`). `MoeTensorNames::SWITCH_MLP`가 예전 하드코딩 이름을 그대로 재현하므로 기존 계열은 같은 spec을 냅니다.

**#4191 / #4220 재사용:** reader는 XLA 전용 alias를 추가하지 않습니다. 업로드는 여전히 `checkpoint_shards::Shards`를 거치므로, bank가 `switch_mlp`로 적층되는 expert별 체크포인트는 `mlxcel_model_spec::expert_layout::per_expert_sources`로 재적층되고, `language_model.model.layers.*` 아래의 Qwen3.5-MoE 텐서는 공용 `CheckpointRoot` 규칙으로 해석됩니다.

### 3.3 GraniteMoE fused bank를 업로드 시 분할

**컨텍스트:** `input_linear`는 gate 행이 앞에 오는 `[E, 2I, H]`입니다.

**고려한 대안:**

| 방안 | 장점 | 단점 |
|------|------|------|
| fused matmul을 emit하고 그래프 안에서 분할 | 업로드 한 번 | 한 계열을 위한 새 그래프 shape, packed bank 경로에도 fused 변형이 필요 |
| **선택: 업로드 시 `WeightSpec::ExpertRows`로 자르고 규칙은 spec crate에 둠** | 그래프는 평범한 gate/up/down bank를 봄. MLX와 XLA가 분할 규칙 하나를 공유 | 양자화하지 않은 fused bank만 읽음. 양자화된 GraniteMoE는 거부 |

**선택 이유:** 규칙을 `mlxcel_model_spec::fused_gate_up`에 두면 한 백엔드는 앞 절반을, 다른 백엔드는 뒤 절반을 gate로 쓰는 일이 생길 수 없습니다.

### 3.4 체크포인트에서 ERNIE correction bias 채택

**컨텍스트:** HF는 `moe_statics.e_score_correction_bias`를 항상 적용하지만, mlx-community 변환본은 이를 버립니다.

**선택:** reader는 `SoftmaxCorrected`를 고르고, `adopt_ernie_correction_bias`가 체크포인트 header를 조사해 어떤 MoE 층에도 bias가 없으면 일반 `Softmax`로 되돌립니다(zero bias와 같은 결과). 일부 MoE 층에만 bias가 있으면 거부합니다.

**트레이드오프:** 조사는 한 루트에서 한 이름만 확인합니다. 8장 참조.

### 3.5 들어가지 않는 bank는 dequantize하지 않고 거부

**컨텍스트:** dots.llm1의 4/6-bit 혼합 export는 packed 상태를 유지할 수 없고(packed bank는 affine 폭 하나만 실행), dequantize-at-load fallback은 121 GB 호스트에서 약 540 GB의 f32가 필요합니다.

**선택:** `refuse_unfittable_dequant`가 saturating bank 크기 추정을 `/proc/meminfo`의 `MemTotal`과 비교하고, 폭이 섞인 텐서의 이름을 밝히며 MLX 백엔드나 단일 폭 재export를 권하는 로드 오류를 돌려줍니다.

## 4. 구현 상세

### 4.1 아키텍처 변경

```
config.json
  -> Config::from_json
       moe_families.rs: glm4_moe | dots1 | ernie4_5_moe | granitemoe reader
       qwen3_next_config.rs: qwen3_5_moe 래퍼, 전 층 MoE, norm_topk_prob 기본값
       qwen4_moe -> 이름으로 거부
  -> MoeConfig { scoring, names: MoeTensorNames, ... }
  -> weights::weight_specs (names를 읽어 Stacked 또는 ExpertRows spec 생성)
  -> checkpoint_shards::Shards + CheckpointRoot(#4220)를 거친 IREE 업로드
       ExpertRows -> split_fused_gate_up 검사 -> slice_expert_rows
  -> emitter: 기존 MoE FFN / router / packed bank
       moe_routing.rs: + SoftmaxCorrected
  -> decode_compile_flags(cfg, decode_rows, ...)
       multi_row_decode_needs_default_fusion: rows > 1 && top_k > 6 -> aggressive fusion 없음
```

### 4.2 주요 코드 변경

- `src/lib/mlxcel-xla/src/emitter/moe_families.rs` (신규, 429줄): reader 네 개, `MoeTensorNames`, `ExpertBank`, `ERNIE_CORRECTION_BIAS`, `adopt_ernie_correction_bias`, 폭 overflow 거부.
- `src/lib/mlxcel-xla/src/emitter/moe_routing.rs`: `SoftmaxCorrected` 선택과 가중.
- `src/lib/mlxcel-xla/src/weights.rs`: `WeightSpec::ExpertRows`, 이름 기반 MoE spec, `slice_expert_rows`.
- `src/lib/mlxcel-xla/src/iree_packed_experts.rs`: dequantize fallback의 host-memory 거부.
- `src/lib/mlxcel-xla/src/iree.rs`: `ExpertRows` 업로드, `compile_bundle`에 `decode_rows` 전달 (단일 시퀀스 엔진은 1, ragged 엔진은 `b_max`).
- `src/lib/mlxcel-model-spec/src/fused_gate_up.rs` (신규): `split_fused_gate_up`, `fused_gate_up_rows`, stem 상수.
- `spike/openxla/oracle_continuation.py`: dots.llm1의 `mlp.experts.*` bank를 풀어 놓고, bf16 scale plane을 torch로 읽음.

## 5. 학습 포인트

### 5.1 router의 선택과 가중을 분리해서 검증

ERNIE와 DeepSeek-V3 방식 router는 bias를 expert 선택에만 쓰고, 혼합 가중치는 bias 없는 점수에서 가져옵니다. "어떤 expert가 골라졌는가"만 보는 게이트로는 올바른 구현과 bias 섞인 점수로 가중하는 구현을 구분할 수 없습니다. 이 PR이 그 예입니다. 실제 ERNIE bias는 거의 상수(62.850~62.856)라 아무것도 바꾸지 않았고, 게이트는 통과했습니다. 그래서 HF와 XLA 두 사본 모두의 bias를 seed 고정 N(0, 0.02) 표본으로 바꿨더니 HF의 첫 토큰이 바뀌었습니다. 이때도 게이트가 통과했으므로, 보정된 선택과 보정 전 가중이 모두 맞게 구현됐음을 보여 줍니다.

### 5.2 컴파일 시간 절벽은 매개변수 하나의 함수

GLM-4.5-Air의 멈춤은 그래프 크기 문제처럼 보였지만, 실제 3층 그래프에서 bisect하자 top-k 하나에만 달려 있었습니다. 그래서 수정은 계열 목록이 아니라 top-k와 행 수에 따른 규칙입니다.

### 5.3 near-tie는 회귀가 아님

dots.llm1은 f16에서 25토큰까지 HF와 같다가 top-2 logit 차이 0.00011인 지점에서 HF의 차순위를 골랐고, `MLXCEL_XLA_PRECISION=f32`에서는 40토큰 전부 일치했습니다. 차이를 확인하고 더 높은 정밀도로 다시 돌려 보면 near-tie와 실제 발산을 구분할 수 있습니다.

## 6. 추가 학습 리소스

### 관련 PR/이슈

- Issue #4196: 이 PR의 이슈.
- Epic #4202: OpenXLA 모델 계열 지원 범위.
- Issue #4191 / PR #4220: 이 reader들이 기대는 공용 체크포인트 레이아웃 해석(`checkpoint_shards`, `expert_layout`, `CheckpointRoot`).
- Issue #3585: packed MoE expert bank.
- Issue #3411: 단일 결과 argmax를 쓰는 sigmoid 라우팅.
- Issue #4197(DeepSeek MLA), #4198(gpt-oss): 거부 메시지에서 `#501` 대신 인용됨.

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 49 |
| 추가 줄 | +14516 (그중 12,720줄이 golden MLIR 파일 20개) |
| 삭제 줄 | -118 |
| 새 golden fixture | 5 (glm4-moe, dots1, ernie4-5-moe, granitemoe, qwen3-5-moe tiny) |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 기능 | 계열 5개 | GLM-4.5, dots.llm1, ERNIE-4.5-MoE, GraniteMoE, Qwen3.5-MoE reader. `SoftmaxCorrected` 라우팅 |
| 정확성 | 1 | Qwen3.5-MoE `norm_topk_prob` 기본값 true |
| 안전성 | 4 | overflow 거부, saturating bank 크기, host-memory guard, 빈 band 오류 |
| 성능 | 1 | 넓은 top-k 다중 행 decode는 aggressive fusion 없이 컴파일 |
| 거부 | 3 | Qwen4-MoE 이름으로 거부. `#501` 인용을 #4197, #4198, sparsemixer로 교체 |
| 문서 | 2 | `docs/supported-models.md`, `mlxcel-xla/README.md` |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `2e423a2e0` | feat | MoE family readers on the shared MoE and routing primitives |
| `2337951e8` | fix | compile wide top-k MoE batch decodes without aggressive fusion |
| `0a68bd7db` | fix | refuse an MoE bank whose f32 dequantization cannot fit |
| `04c902815` | fix | renormalize Qwen3.5-MoE top-k weights by default |
| `d56f45e41` | fix | refuse overflowing MoE family widths by name |
| `a51deee09` | test | cover the MoE family reader refusals |
| `b4c3c7823` | docs | state the MoE reader support and GraniteMoE quantization limit |

## 8. 후속 조치

### 완료 필요

- [ ] **dots.llm1 혼합 폭 bank.** 29개 층이 `experts.down_proj`를 6-bit로 저장하고, packed bank는 최상위 폭만 실행하며(32는 6의 배수가 아님), dequantize fallback은 약 540 GB가 필요합니다. 공개 체크포인트를 서빙하려면 혼합 폭 packed bank가 필요합니다.
- [ ] **dots.llm1 host-memory guard를 건너뛸 수 있음.** `refuse_unfittable_dequant`는 `resolve_packed_experts`의 packed 경로 안에서만 실행됩니다. `MLXCEL_XLA_QUANT_EXPERTS=dequant`(fallback 경고가 직접 권하는 설정), packed 기본값이 꺼진 장치, `/proc/meminfo`가 없는 호스트(`host_bytes = None`)는 크기 검사 없이 dequantize-at-load 경로로 갑니다.
- [ ] **MLX `glm4_moe` RoPE.** `src/models/glm4_moe.rs`는 `traditional = true` RoPE를 쓰지만, HF `Glm4MoeAttention`과 mlx-lm은 이 XLA reader가 따르는 half-split 형식을 씁니다. MLX 백엔드가 GLM-4.5 attention을 잘못된 회전으로 계산하고 있을 수 있으며, 여기서는 고치지 않았습니다.
- [ ] **XLA의 양자화 GraniteMoE.** 양자화된 GraniteMoE 체크포인트는 모두 거부됩니다. MLX 백엔드가 받아들이는 `mlx_lm.convert`의 `switch_mlp` 레이아웃도 포함됩니다.
- [ ] **ERNIE bias 조사와 MLX/XLA alias 불일치.** `adopt_ernie_correction_bias`는 `model.layers.{i}.mlp.moe_statics.e_score_correction_bias`만 찾습니다. MLX 로더(`src/models/ernie4_5_moe.rs`)는 `mlp.e_score_correction_bias`도 받아들입니다. 짧은 이름이나 `model.`이 아닌 루트를 쓰는 체크포인트는 XLA에서는 일반 router, MLX에서는 보정 router를 씁니다. 두 백엔드가 같은 alias를 조사하도록 이 이름을 spec crate로 옮겨야 합니다.
- [ ] **dots.llm1 stem이 `expert_layout` 밖에 있음.** dots.llm1 bank는 `ExpertBank::Stacked("experts")`인데 `expert_layout::split_switch_mlp_prefix`가 이를 인식하지 못하므로, expert별 dots.llm1 export는 업로드 시 재적층되지 않습니다. stem도 spec crate가 아닌 XLA reader에 하드코딩되어 있습니다.

### 모니터링 필요

- 이제 aggressive fusion 없이 컴파일되는 GLM-4.5와 Kimi-Linear의 ragged decode 처리량.
- bias 조사 방식 때문에, 다른 변환기로 만든 체크포인트에서의 ERNIE 출력.

## 부록

### A. 테스트 결과

단위 테스트 (PR 기준 모두 통과): `cargo test -p mlxcel-xla --profile test-fast --lib`의 `validation::`(바이트 단위 golden), `emitter::`(398개 통과), `weights::`, `emitter::moe_compile_tests`, 그리고 `cargo test -p mlxcel-model-spec`. `-D warnings` clippy가 `mlxcel-xla`(`iree` 유무 모두)와 `mlxcel-model-spec`에서 깨끗합니다.

GB10 실제 체크포인트 (`MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy):

| 계열 | 체크포인트 | generate | serve |
|---|---|---|---|
| qwen3_5_moe | qwen3.5-35b-a3b-4bit | 추론 끝에 Paris를 말함. greedy 64토큰이 MLX 백엔드와 동일 | 일관된 Rayleigh 산란 추론 |
| granitemoe | granite-3.1-1b-a400m-instruct (bf16) | "The capital of France is Paris." | 일관된 두 문장 답변 |
| ernie4_5_moe | ernie-4.5-21b-a3b-pt-4bit | 巴黎를 말하는 일관된 중국어 답변, 뒤쪽 유의어 하나를 빼면 MLX와 같은 텍스트 | 일관된 중국어 설명 |
| glm4_moe | GLM-4.5-Air-4bit | Paris를 말하는 일관된 추론 | Rayleigh 산란에 대한 일관된 추론 |
| dots1 | dots.llm1.inst-mixed-4-6bit | 로드 시 거부 (host-memory guard) | 거부 |

`validate_arch.sh` 게이트 (HF fp32 oracle 대비 token-exact, 이어서 B=4, N=8 serve reference-exact):

| 라우팅 종류 | 검증 대상 | 게이트 1 | 게이트 2 |
|---|---|---|---|
| Softmax top-k | granite-3.1-1b-a400m-instruct, 전체 | PASS | PASS |
| Softmax + correction bias | ernie-4.5-21b-a3b-pt bf16, 4층 잘라낸 사본 (실제 bias와 seed 고정 N(0, 0.02) bias) | PASS | PASS |
| Sigmoid grouped | GLM-4.5-Air-4bit, 3층 잘라낸 사본 (`n_group=4`, `topk_group=2` 변형도 token-exact) | PASS | PASS |
| Sigmoid grouped | dots.llm1, 3층 잘라낸 사본, dequantize | f16에서 25/40 (near-tie, 차이 0.00011), f32에서 40/40 | PASS |

main(#4220, #4224 포함)을 머지한 뒤 `04c902815`에서의 merged-build smoke: GraniteMoE, ERNIE-4.5 4-bit, Qwen3.5-35B-A3B가 `generate`와 `serve`에서 위와 같은 출력을 냅니다. 이후 커밋은 유효한 config 경로를 바꾸지 않습니다.
