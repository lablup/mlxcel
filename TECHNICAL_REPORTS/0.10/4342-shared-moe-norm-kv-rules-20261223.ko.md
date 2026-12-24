# 기술 보고서: PR #4342 - MoE, norm, KV 공유 규칙을 두 백엔드가 함께 사용

**작성일**: 2026-12-23
**상태**: 완료, 머지 전 보고서 기록 (#4254를 닫음)
**언어**: Rust (OpenXLA crate, model-spec crate, MLX 모델)
**위험도**: 낮음 (정리 작업. 잘못된 설정 일부를 이제 로드할 때 거부함)

## 요약

OpenXLA 모델 지원 에픽(#4202)에서 남은 정리 작업 7건이다. MLX와 OpenXLA 백엔드가 각자 갖고 있던 규칙을 한곳으로 모았다. 새로 생긴 기능은 하나로, OpenXLA에서 gpt-oss의 모든 `layer_types` 배치를 받아들인다.

## 1. 변경 내용

| 규칙 | 이전 | 현재 |
|---|---|---|
| 묶인 expert bank의 이름 | `dots1`만 따로 처리하는 코드 | `expert_layout::stacked_bank_stem`. dots.llm1은 두 백엔드가 함께 사용 |
| Granite router 필드 | GraniteMoE와 GraniteMoeHybrid가 따로 읽음 | `granite_router` 하나 |
| MoE tensor 접두사 | dense 경로와 recurrent 경로가 따로 조합 | `weight_names::moe_tensor_prefix` |
| gpt-oss `layer_types` | 공개된 교대 배치나 전부 full인 배치만 지원 | layer별 attention 표를 통해 모든 배치 지원 |
| weight가 없는 OLMo norm | 상수 1을 곱함 | 곱셈 없음 |
| KV 공유 layer의 시작 위치 | 여러 곳에서 따로 계산 | `kv_sharing::first_kv_shared_layer`와 `kv_donor` |
| `lfm2_attention_layers` 문서 | 호출하는 곳을 잘못 적음 | 실제 호출하는 곳을 적음 |

공개된 gpt-oss 배치는 기존의 주기 2 형식을 그대로 쓰므로 그래프가 바뀌지 않는다. checkpoint가 없으면 조용히 통과하던 lib 테스트 4개는 이제 `#[ignore]`이며, checkpoint가 없으면 실패한다.

## 2. 동작 변경

- Gemma 3n과 Gemma 4 계열 설정은 `layer_types`의 항목 수가 `num_hidden_layers`와 다르면 로드할 때 거부한다. Gemma 4 assistant drafter도 포함한다. 로컬 checkpoint 중에는 이런 것이 없다.
- MLX Gemma 3n loader는 같은 종류의 비공유 layer가 없는 KV 공유 layer를 거부한다. 이전에는 layer 0의 cache를 읽었다.
- uniform batched decode 그래프는 LayerNorm 계열을 거부한다. 이전에는 RMSNorm으로 정규화했다. 서버는 이 그래프를 쓰지 않는다.

## 3. 검증

- GB10, OpenXLA CUDA에서 greedy로 생성한 32 token이 OLMo 1B, OLMo 2 7B, Granite 4.0 H Tiny, LFM2 8B, Gemma 3n E2B, Gemma 4 E2B, gpt-oss 20B, GLM-4.5-Air에서 모두 기준 바이너리와 같은 텍스트다.
- `olmo/decode.mlir`과 `olmo/prefill.mlir`을 다시 고정했다. 각각 곱셈 5개와 그에 딸린 상수, broadcast가 사라졌고 나머지는 번호 변경이다. 다른 golden은 바뀌지 않았다.
- 배치를 수정한 gpt-oss(세 layer마다 full, window 24)는 두 백엔드에서 모두 실행되지만, 첫 analysis token부터 텍스트가 다르다. 그 위치의 상위 두 후보는 MLX에서 값이 같고 OpenXLA에서는 0.053 logit 차이로, 거의 동점이다. 같은 배치에 window 8192를 쓰거나 교대 배치에 window 24를 쓰면 두 백엔드의 텍스트가 같다.
- `gpt_oss_refuses_what_the_primitives_do_not_compute`에서 교대하지 않는 배치를 거부하는 항목을 뺐다. 이제 이 배치를 읽을 수 있으며 별도 테스트로 확인한다.

위 실행은 #4339와 합치기 전에 했다. 합친 뒤에는 게이트를 다시 실행했다.

## 4. 주의 사항

- 공개된 gpt-oss checkpoint 중에는 교대하지 않는 배치가 없으므로, 이 경로는 설정을 수정해서만 실행했다.
- Metal과 HIP에서는 실행하지 않았다.
