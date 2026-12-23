# 기술 보고서: PR #3793 - GLM-5.2 IndexShare 층 사이에서 DSA top-k 선택 공유

**작성일**: 2026-12-05
**상태**: 열림, 머지 전 보고서 (head `739ba2893`, #2964의 일부)
**언어**: Rust (`deepseek_v32` MLA attention, latent window, verify block, batched decode, `glm_moe_dsa` 설정과 로더, pipeline stage 로더, KV 크기 추정), Python (fixture 생성기, 바이너리 자산 예산), Markdown (문서)
**위험도**: 중간. schedule이 틀리거나 선택이 엉뚱한 층으로 넘어가도 에러 없이 로드되고 실행되며 logits만 바뀌므로, schedule은 레퍼런스의 유도 결과와, forward는 작은 fixture에서 mlx-lm logits와 비교했다. 실제 GLM-5.2 체크포인트는 한 번도 실행하지 않았다. DeepSeek-V3.2와 Hy4 설정은 영향이 없다(`indexer_types`를 그 `config.json`에서 읽지 않는다). GLM-5는 IndexShare 밖의 변경 하나로 영향을 받는다. stop id를 이제 `config.json`에서 읽는다.

## 요약

GLM-5.2는 GLM-5의 `glm_moe_dsa` model type을 유지하면서 IndexShare를 추가한다. 각 층은 자기 DSA lightning indexer를 돌리는 `full`이거나, indexer 가중치 없이 가장 가까운 앞쪽 `full` 층의 top-k 선택으로 attention하는 `shared`다. main에서는 `shared` 층이 indexer 없이 로드되어 가중치 부재 시의 dense fallback을 탔고, 그래서 모든 shared 층이 아무 에러 없이 dense로 attention했다.

이 PR은 #2964의 1~3단계를 구현한다. 설정에서 레퍼런스와 같은 우선순위로 schedule을 결정하고, 모든 MLA 경로에서 한 forward 안에서 선택을 producer로부터 consumer로 넘기며, 로더는 정확히 `full` 층에만 indexer 가중치를 요구한다. 4단계(recipe, registry overlay, 검증된 claim)는 포함하지 않는다. 또 GLM-4 값으로 하드코딩되어 있던 GLM MoE DSA stop id를 고친다.

## 1. 문제 정의

- **조용한 dense attention.** DeepSeek-V3.2 MLA 코드는 indexer 가중치가 없는 층을 dense로 처리한다. indexer 없이 변환된 체크포인트를 위한 의도된 fallback이다. GLM-5.2의 `shared` 층은 겉보기에 똑같으므로, main에서는 GLM-5.2 층의 약 4분의 3(공개 schedule은 78층 중 21층이 `full`)이 producer의 선택 대신 window 전체에 attention했다.
- **schedule 출처.** 공개 설정에는 명시적 `indexer_types` 리스트와 `index_topk_freq: 4` / `index_skip_topk_offset: 3`이 함께 들어 있다. 레퍼런스는 `index_topk_pattern`(`F`/`S` 문자열 또는 리스트)도 받는다. 각 출처는 레퍼런스와 같은 방식으로 결정되어야 하고, 이 필드가 하나도 없는 GLM-5 설정은 전부 `full`이 되어야 한다.
- **모든 attention 경로.** 선택은 full prefill, chunked prefill, 단일 토큰 decode, int8 latent window, row-invariant speculative verify block, native batched decode에서 소비된다. 경로마다 top-k를 계산하고 적용하는 방식이 다르고, 마지막 두 경로는 행 단위로 선택한다.
- **stop id.** `GlmMoeDsaModel::eos_token_ids()`는 `[151329, 151336, 151338]`을 반환했다. GLM-5와 GLM-5.2(vocab 154880)는 `[154820, 154827, 154829]`를 선언하고, 예전 id는 거기서 평범한 토큰이다. CLI와 서버는 이미 sidecar id를 더하므로, 영향은 그 평범한 토큰에서 생성이 일찍 멈추는 것이었다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| Schedule (`glm_moe_dsa_indexshare.rs`, 신규) | `IndexShareConfig`를 `glm_moe_dsa::ModelArgs`에 flatten한다. `resolve`는 `indexer_types`, 없으면 `index_topk_pattern`, 없으면 `index_topk_freq`(기본 1)와 `index_skip_topk_offset`(기본 2)을 쓴다. 층 `i`는 `max(i - offset + 1, 0) % freq == 0`일 때만 `full`이다. 리스트 길이 불일치, 알 수 없는 항목이나 pattern 문자, `shared`인 0번 층, `index_topk_freq < 1`은 필드와 층을 밝혀 거부한다. `explicit_list_disagreement`는 리스트와 scheduling 필드가 다른 층을 알려 주고, `to_dsv32_args`는 이를 로그로 남긴 뒤 리스트를 따른다. `index_share_for_mtp_iteration`은 파싱만 한다. |
| Handoff (`deepseek_v32_share.rs`, 신규) | `DsaHandoff`는 한 forward 동안 마지막 producer의 선택을 담는다. `Step`(선택 하나와 그 선택을 만든 window 길이) 또는 `Rows`(verify 행이나 batch 행마다 하나)다. `consume_step` / `consume_row`는 producer가 없을 때, 형태(step과 rows)가 다를 때, window 길이가 다를 때 panic한다. `RowSelection::{Own, Shared(Option<&MlxArray>)}`는 단일 query 경로에 자기 indexer를 돌릴지 주어진 선택을 쓸지 알려 준다. |
| MLA attention (`deepseek_v32.rs`) | `MLAAttention`에 `shares_indexer`를 추가했다. `forward_with_handoff`와 `forward_batched_decode_with_handoff`가 예전 진입점을 대신하고, 예전 함수는 새 handoff를 넘기는 `#[cfg(test)]` wrapper로 남았다. full/chunked prefill은 `own_topk`를 계산하고 그것이나 producer의 선택을 고르며, `full` 층이면 끝에 `own_topk`를 기록한다. batched decode는 dense 행 처리를 `select_dense_row`로 옮겼고, selector closure가 `Fn`이므로 행별 `Selected`를 `RefCell`에 모은다. |
| Latent window, verify (`deepseek_v32_latent.rs`, `deepseek_v32_verify.rs`) | `select_quantized_window`, `quantized_decode`, `single_query_attention`이 `RowSelection`을 받고 그 층 자신의 선택을 반환한다. `verify_block_attention`은 행마다 소비하고 `full` 층이면 `Rows`를 기록한다. top-k trace는 그 층 자신의 선택에만 남긴다. |
| 로더 (`deepseek_v32.rs`) | schedule에 `shared` 층이 하나라도 있으면, `load_mla_attention_with_rope`는 `shared` 층의 `indexer.wk.weight`와 `full` 층에서의 그 부재를 거부한다. `shared` 층은 indexer를 로드하지 않는다. `shared` 층이 없는 설정은 가중치 부재 시 dense fallback을 유지한다. |
| 디코더와 모델 | `DeepSeekV32Model::forward`, `forward_batched`, `DeepSeekV32StageModel`이 forward마다 `DsaHandoff`를 하나 만들어 `DecoderLayer`를 거쳐 넘긴다. |
| Pipeline | `DeepSeekV32StageModel::from_filtered_weights`는 첫 층이 `shared`인 stage를 거부하고, 앞 stage에 있는 producer 층을 밝힌다. `docs/distributed.md`에 `full` 층에서 나누라고 적었다. |
| KV 크기 (`kv_arch.rs`) | `glm_moe_dsa`도 기존 Hy4 경로 옆에서 `indexshare::full_indexer_layers`를 써서, indexer key를 `full` 층에서만 센다. |
| Stop id (`glm_moe_dsa.rs`) | `ModelArgs`가 `eos_token_id`(id 하나 또는 리스트)를 파싱하고, `GlmMoeDsaModel`은 이를 보고한다. 설정에 선언이 없을 때만 GLM-4 id로 돌아간다. |
| Fixture와 CI | `tests/fixtures/glm_moe_dsa_indexshare/`: 8층 float32 랜덤 가중치 모델(99,114 bytes), 고정한 mlx-lm으로 만든 기대 logits, 생성 스크립트, 공개 4-bit `config.json`. `check_binary_assets.py`에 체크포인트를 선언하고 총 예산을 그 크기만큼 올렸다. |
| 문서 | `docs/supported-models.md`는 GLM-5.2를 구현되었지만 실제 체크포인트로는 검증되지 않은 상태로 적는다. |

## 3. 기술적 선택과 그 이유

### 3.1 모델이나 cache의 상태가 아니라 forward 안에서만 사는 handoff

mlx-lm은 한 호출 안에서 `prev_topk_indices`를 층에서 층으로 넘긴다. 이 포트도 같은 방식으로, forward 시작에서 만들고 끝에서 버리는 `DsaHandoff`를 `DecoderLayer`를 거쳐 `&mut`로 넘긴다. 마지막 선택을 모델이나 `KVCache`에 저장하면 배선은 줄지만, 요청 사이, batch 행 사이, cache reset이나 rewind를 넘어 선택이 새어 나갈 수 있다. handoff를 쓰면 consumer는 같은 forward에서, 자기가 attention할 바로 그 cache 내용에 대해 계산된 선택만 볼 수 있다. 소비할 때마다 producer의 window 길이와 consumer의 window 길이가 같은지도 확인하므로, 층별 cache가 어긋나면 바로 드러난다.

### 3.2 불변식이 깨지면 panic하고, dense로 돌아가지 않는다

producer가 없거나, 선택 형태가 다르거나, window 길이가 다른 consumer는 panic한다. 설정이 `shared`인 0번 층을 거부하고 stage 로더가 `shared` 층으로 시작하는 stage를 거부하므로 이 상태에는 도달하지 않아야 한다. 도달했을 때 dense로 attention하면 모델이 조용히 바뀌고, 그것이 바로 이 PR이 고치는 버그다. consumer가 dense로 attention하는 경우는 producer가 아무것도 선택하지 않았을 때(window가 `index_topk` 이하) 하나뿐이다. 그때는 producer도 dense이고 레퍼런스도 똑같이 동작한다.

### 3.3 schedule 우선순위는 레퍼런스를 따르고, 검증을 더한다

결정 방식은 mlx-lm `glm_moe_dsa/config.py`(`3c5fda5c`)와 transformers `GlmMoeDsaConfig.__post_init__`를 따른다. 먼저 있는 출처가 이기고, 명시적 리스트는 다른 값을 가진 필드보다 우선한다(레퍼런스가 받아들이므로 거부하지 않고 로그만 남긴다). 두 레퍼런스 모두 schedule을 검증하지 않는다. 포트는 레퍼런스가 잘못 돌리거나 아예 못 돌리는 경우를 거부한다. mlx-lm은 `shared`인 0번 층에서 dense로 attention하고 transformers는 거기서 예외를 던지며, 둘 다 1 미만의 `index_topk_freq`를 1로 clamp한다. 기본값(`freq` 1, `offset` 2)은 모든 층을 `full`로 만들므로, GLM-5 설정은 특별 처리 없이 예전 동작으로 결정된다.

### 3.4 엄격한 가중치 검사는 `shared` 층이 있는 schedule에서만

가중치 부재 시 dense fallback은 indexer 없이 변환된 DeepSeek-V3.2와 GLM-5 체크포인트를 위해 있고, `MLXCEL_DSA_DENSE`도 일부러 같은 상태를 만든다. 모든 층에 indexer를 요구하면 이 둘이 깨진다. 그래서 엄격한 검사는 `declares_shared_indexers()`일 때만 한다. 설정이 일부 층이 공유한다고 말하는 순간, producer indexer가 없으면 그 producer와 뒤따르는 모든 consumer가 dense가 되고, consumer에 남은 가중치는 schedule이 체크포인트를 설명하지 못한다는 뜻이다. `MLXCEL_DSA_DENSE`에서는 가중치가 그대로 있어 검사를 통과하고, producer는 indexer를 로드하지 않아 아무것도 선택하지 않으며, consumer도 따라서 dense가 된다.

### 3.5 stage는 `shared` 층으로 시작할 수 없다

선택은 pipeline stage 사이로 전달되지 않는다. 전달하려면 stage 프로토콜에 step마다 새 페이로드(`[B, 1, L, index_topk]`)를 추가해야 한다. `shared` 층으로 시작하는 stage를 거부하면 프로토콜은 그대로이고, 대신 stage 경계가 `full` 층(GLM-5.2에서는 0, 1, 2, 그리고 6부터 4층마다)에 있어야 한다. 자동 planner는 아직 이를 모른다(6절).

### 3.6 stop id는 설정에서 읽는다

이 수정은 GLM-5.2뿐 아니라 GLM-5도 바꾼다. 둘 다 154820 계열 id를 선언하기 때문이다. 선언이 없는 설정에서는 GLM-4 id를 fallback으로 남겨, `eos_token_id`가 없는 예전 `glm_moe_dsa` 설정의 동작을 유지한다. `EosTokenIdField`는 `untagged`라서 id 하나와 리스트 모두 파싱된다. 그렇지 않으면 타입 불일치 하나로 설정 전체가 실패한다.

## 4. 검증 (PR 본문 기준)

아래 수치는 PR 본문에서 옮겼고, 이 보고서를 위해 다시 실행하지 않았다.

**고정한 mlx-lm 레퍼런스와 비교.** 기대 logits는 mlx-lm `3c5fda5c`(mlx 0.32.5)로 fixture에서 생성했다. GLM-5.2 schedule(`F F F S S S F S`)의 8층, `index_topk` 4, 10~16 토큰 프롬프트라 top-k가 실제로 동작한다. full prefill, chunked prefill, decode, cache rewind 후 재입력, 두 번째 요청, batched decode 행이 모두 2e-2 이내로 일치하고, consumer를 dense로 돌린 모델의 logits와는 0.5 넘게(차이 약 1.7) 떨어져 있다. main에서는 같은 테스트가 최대 오차 1.07~1.70으로 실패한다.

**자기 일관성 검사만 (레퍼런스 logits 없음).** `deepseek_v32_share_tests.rs`에서 합성 schedule로 mlxcel을 mlxcel 자신과 비교한다.
- int8 latent window: int8 실행이 fp16 실행과 상대 오차 0.1 이내이고, `shared` 선택은 packed latent 전용 window에서 주어진 행을 정확히 모은다.
- Batched decode(fp16, int8): top-k 경계 양쪽의 행을 섞어 순차 decode와 1e-4 이내로 일치한다.
- Verify block: 각 행이 같은 decode chain과 1e-3 이내로 일치하고, 모든 층이 verify 경로를 탄다.
- producer 없는 `shared` 층은 panic한다.

**schedule과 로딩.** 결정 함수는 열 가지 schedule 설정에서 mlx-lm 자체의 유도 결과와 일치한다. 공개 설정은 0, 1, 2, 6, 10, ..., 74번 층을 `full`로 결정하며, 이는 4-bit index가 indexer 텐서를 나열하는 21개 층과 정확히 같다. 로더가 요청하는 키를 흉내 낸 Python 스크립트를 4-bit `model.safetensors.index.json`과 range-fetch한 safetensors 헤더에 돌려, 요청한 3481개 키가 모두 있고 빠진 것도 쓰이지 않은 것도 없음을 확인했다. 그 스크립트는 트리에 없다. 잘못된 schedule, 잘못 놓인 indexer 가중치, `shared` 층으로 시작하는 stage는 단위 테스트에서 거부된다.

**dense 진단 스위치.** `MLXCEL_DSA_DENSE`에서 shared schedule fixture가 로드되고 prefill, decode, batched decode가 consumer panic 없이 돌며, indexer 없는 전부 `full` 모델과 1e-5 이내로 일치한다.

**테스트 필터.** GB10 CUDA에서 `--test-threads=1`로 `glm_moe_dsa`, `deepseek_v32`, `hy_v4`, `kv_arch`, `mla_batched`, `stage_executor::glm_moe_dsa`, `family_parity_tests`(DeepSeek-V3.2를 포함한 pipeline 분할 parity)를 실행했다. 범위를 좁힌 clippy, fmt, CI lint 스크립트가 통과한다.

### 검증하지 않은 것

- 실제 GLM-5.2 실행은 전혀 없다. `mlx-community/GLM-5.2-4bit`는 418.3 GB이고 개발 호스트는 121 GB라, 실제 체크포인트 로드, CLI 생성, OpenAI 호환 서빙, parity trace, 최대 메모리 수치가 없다. fixture는 float32이므로 실제 체크포인트의 양자화 가중치 경로와, 긴 window에서의 실제 크기 top-k(2048)는 parity 테스트가 다루지 않는다.
- 실제 가중치에 대한 3481개 키 검사는 키 이름의 정적 대조이지 로드가 아니다.
- #2964의 recipe 기준은 실제 모델 검증을 기다린다. 문서는 GLM-5.2를 구현되었지만 검증되지 않은 상태로 적는다.

## 5. 기술적 검토 사항

이 보고서 작성 시점에 PR에는 GitHub 리뷰나 코멘트가 없다.

## 6. 알려진 한계

- pipeline planner가 stage 경계를 `full` 층에 두지 않으므로, GLM-5.2의 자동 분할은 로드 시 거부될 수 있다. `full` 층에서 수동으로 나누면 동작한다.
- GLM-5.2 MTP head를 서빙하지 않으므로 `index_share_for_mtp_iteration`은 효과가 없다.
- handoff 불변식이 깨지면 에러 반환이 아니라 forward 중 panic이다. 설정과 stage 검사가 이 상태를 도달 불가능하게 만드는 것을 전제로 한다.
- `full_indexer_layers`는 결정되지 않는 schedule에서 `None`을 반환하고, 그러면 `kv_arch`는 이전 크기 추정으로 넘어간다. 그런 설정은 모델이 로드 시 거부하므로, 추정이 틀리는 것은 실행할 수 없는 설정뿐이다.

## 7. 학습 포인트

- 한 체크포인트 형태에서 옳은 fallback(indexer 없음은 dense)도, 새 변형이 다른 이유로 같은 형태를 만들면 조용한 버그가 된다. 엄격한 검사는 새 의미를 선언한 설정에서만 켜서, 원래 의도한 곳에서는 예전 fallback이 계속 동작하게 한다.
- 한 forward 안에서만 존재하는 층 간 상태는 그 forward로 범위를 한정하고 명시적으로 넘긴다. 선택과 함께 window 길이를 기록하면, cache 어긋남이 즉시 이름 있는 실패로 바뀐다.
- `index_topk`가 작은(4) 랜덤 가중치 fixture와 그보다 긴 프롬프트는 실제 체크포인트가 2048 토큰에서야 도달하는 sparse 경로를 실행한다. dense 모델과의 분리 여유를 함께 확인하면 테스트가 dense fallback을 실제로 잡아낸다는 것이 증명된다.
