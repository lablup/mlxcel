# 기술 보고서: PR #3544 - Nanbeige4.2 (nanbeige) 루프형 Llama 디코더 추가

**작성일**: 2026-11-29
**상태**: PR 오픈(드래프트), #2373을 닫음. GB10 CUDA에서만 검증했고 Metal과 워크스페이스 전체 테스트는 실행하지 않음
**언어**: Rust, Python
**위험도**: 낮음

## 요약

이 PR은 Nanbeige4.2(`model_type: nanbeige`, `NanbeigeForCausalLM`)를 추가한다. `mlx_lm/models/nanbeige.py`(ml-explore/mlx-lm#1597)를 포팅한 루프형 Llama 디코더다. `llama3::TransformerBlock` 한 벌을 한 번만 로드해 같은 토큰에 대해 `effective_num_loops`번 실행한다. 루프 `i`는 하나의 평탄한 캐시 벡터에서 KV 캐시 슬롯 `[i * n, (i + 1) * n)`을 쓰고, 모든 루프가 호출자의 마스크와 위치 오프셋을 공유하며, `skip_loop_final_norm`이 켜져 있지 않으면 `model.norm`이 매 루프 뒤에 실행된다. 모델은 감지, `ModelType`, `LoadedModel`, config 기반 로더, `mlxcel arch`, `mlxcel generate`, `mlxcel-server`에 연결되며 네이티브 배치 디코드와 마지막 행 prefill 훅을 갖는다.

핵심 설계 결정은 캐시 표면이다. 모델 소유 시퀀스 상태를 도입하지 않고 `num_layers()`가 `effective_num_loops * n_layers`(3B 체크포인트는 44)를 반환하게 해 표준 dense `LanguageModel` 경로를 탄다. PR은 이를 정당화하려고 `num_layers()`의 모든 소비자를 점검했다. 리뷰 과정에서 `num_hidden_layers: 0` config에 대한 로드 시점 상한과 정확한 norm 배치 테스트가 추가되었다.

## 1. 문제 정의

이슈 #2373은 Nanbeige4.2 지원을 요청했다. 모든 weight가 Llama 디코더이지만 레지스트리 항목 하나로 끝나지 않는 이유가 있다.

- **공유 weight, 루프별 상태.** 레이어 스택은 한 번 로드되어 `effective_num_loops`번 적용된다. 각 루프는 자기 key와 value를 보므로 시퀀스 하나에 `n_layers`가 아니라 `loops * n_layers`개의 KV 캐시가 필요하다. 레이어 수로 시퀀스별 상태를 정하는 모든 엔진 경로가 이 숫자에 합의해야 한다.
- **norm 배치.** `model.norm`은 기본적으로 매 루프 뒤에, `skip_loop_final_norm`이 true이면 마지막에 한 번 실행된다. 배치가 틀려도 그럴듯한 텍스트가 나오므로 정확한 비교만 이를 잡는다.
- **지킬 수 없는 config 표면.** 참조 구현은 자체 weight가 없는 `enable_double_loop_split`, `loop_share_kv`, `enable_depth_attention`을 노출하고 upstream은 이에 `NotImplementedError`를 던진다. 공개 config에서는 이 값이 `false`가 아니라 `null`이다. 하나라도 켠 체크포인트를 그냥 로드하면 조용히 다른 모델이 실행된다.
- **신뢰할 수 없는 루프 수.** `num_loops`와 `loop_loss_weights`는 `config.json`에서 온다. 악의적이거나 손상된 값은 수백만 개의 캐시 할당이나 첫 요청에서의 끝없는 lazy 그래프가 아니라 이름이 붙은 로드 오류여야 한다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `src/models/nanbeige.rs` | `NanbeigeModel`: 임베딩, 하나의 `Vec<TransformerBlock>`, norm, lm head. `hidden_states`는 루프별 캐시 슬라이스로 스택을 순회하고, `forward`, `last_logits`(마지막 norm 뒤에 행 선택), `forward_batched_impl`(루프 `i`가 모든 행의 슬롯 `i * n + j`를 읽음), `make_caches`가 있다. `LanguageModel` 구현은 `BatchedDecodeKind::Native`, `last_row_logits`, `cache_slots()`를 반환하는 `num_layers()`를 제공한다. `sanitize_weights`는 `rotary_emb.inv_freq`를 버린다. |
| `src/models/nanbeige_config.rs` | `ModelArgs`가 `llama3::ModelArgs`를 감싸고 같은 JSON 객체에서 루프 필드를 파싱한다. `effective_num_loops`, `cache_slots`, `validate`, `MAX_CACHE_SLOTS = 65536`, `UNSUPPORTED_FLAGS` 거부를 포함한다. |
| `src/execution/kv_arch.rs` | `nanbeige_loop_count`가 config 기반 레이어 수에 곱해져, 메모리 추정과 `paged_block_bytes`가 루프별 캐시를 반영한다. |
| `src/models/llama3.rs` | 문서 주석만 변경: `TransformerBlock`의 `forward_batched`를 Nanbeige도 사용함. |
| 연결 | `detection.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model.rs`, `memory_estimate.rs`, `models/mod.rs`, 그리고 `distributed/tensor_parallel/inference.rs`의 total-dispatch 분기(일반 플랜으로 샤딩 불가). |
| 테스트 | `nanbeige_tests.rs`(347줄), `kv_arch` 루프 수 테스트, detection 테스트, 배치 디코드, 마지막 행, rope parameter 커버리지 스위트 항목. |
| 문서 | `docs/supported-models.md`, `docs/CONTINUOUS_BATCHING.md`. |

17개 파일, +932 / -2이며 새 `nanbeige*` 파일 세 개가 약 820줄이다. 커밋은 세 개로, 기능 본체, 0 레이어 거부, 정확한 norm 배치 테스트다.

## 3. 기술적 선택과 그 이유

### 3.1 평탄한 캐시 벡터와 루프 곱하기 레이어의 `num_layers()`

대안은 (a) 디코더 깊이(22)를 보고하고 추가 루프를 모델 소유 시퀀스 상태로 처리하는 것, (b) 루프 곱하기 레이어를 보고하고 표준 경로가 전부 할당하게 하는 것이었다. PR은 `num_layers()` 소비자를 점검한 뒤 (b)를 택했다.

- dense 캐시 풀, prompt-cache adopt 시의 detached 캐시 검증(`scheduler/mod.rs`), KV 모드 테이블(`engine/direct.rs`, `scheduler/paged_layout.rs`)은 이 값으로 시퀀스별 캐시 벡터의 크기를 정하거나 검사한다. 22를 보고하면 두 번째 루프에 캐시가 없거나 유효한 detached 캐시가 거부된다.
- 블록 예산 admission(`scheduler/admission.rs`)과 paged slab 및 예산 산정(`model_worker.rs`)은 이를 시퀀스별 캐시 수로 쓴다.
- `execution/kv_arch.rs`는 config의 레이어 수에 루프 수를 곱하므로, 토큰당 바이트를 `num_layers()`로 나눈 값이 캐시 하나의 크기로 유지된다.
- 드래프터 짝짓기는 이를 타깃 깊이로 쓰지만 Nanbeige를 겨냥하는 드래프터는 없다.

`len == num_hidden_layers`를 요구하는 소비자가 없었으므로 `ModelOwnedSequenceState`가 필요 없었고, prompt-cache 스냅샷, adopt, trim, 배치 디코드가 그대로 동작한다. 대가는 `num_layers()`가 디코더 깊이라고 가정하는 미래의 소비자(예: 레이어 인덱스 기반 기능)가 이 패밀리에서 틀리게 된다는 점이다. `nanbeige.rs`의 `LanguageModel::num_layers` 문서 주석이 그 안내 역할을 한다.

의도적으로 끈 것: paged 디코드 백엔드와 배치 prefill(trait 기본값). paged 백엔드의 `CachePool::allocate`는 이미 `num_layers()`개의 풀 기반 캐시를 만들므로 나중에 paged 디코드를 켜도 크기는 맞을 것이지만, 여기서는 검증하지 않았다.

### 3.2 모든 루프가 하나의 마스크와 위치 오프셋을 공유

모든 루프가 같은 토큰을 다시 처리하며, upstream은 모든 슬롯이 같은 길이를 가진 캐시 슬롯 0에서 마스크를 만든다. 따라서 모델은 호출자의 마스크와 오프셋을 모든 루프에 그대로 넘긴다. 배제한 대안은 루프별 마스크다. 펼친 Llama와의 동등성 테스트와 증분 디코드 테스트가 이를 고정한다.

### 3.3 루프마다 norm, 행 선택은 마지막 norm 뒤

`hidden_states`는 루프마다(또는 마지막에 한 번) `model.norm`을 적용하고, `last_logits`는 그 뒤에 요청된 행을 고른다. 모든 루프가 전체 위치에 대해 어텐션하기 때문에 가능하다. 더 일찍 자르면 뒤쪽 루프가 컨텍스트를 잃는다. 마지막 norm 뒤에는 위치가 서로 독립이므로 잘라도 안전하며, prefill에서 lm head 비용도 줄인다.

### 3.4 미지원 플래그는 이름과 함께 거부하되 `null`은 허용

`enable_double_loop_split`, `loop_share_kv`, `enable_depth_attention`은 `Option<bool>`로 파싱한다. `null`, 없음, `false`는 꺼짐이고 `true`는 플래그 이름과 이유를 적은 로드 오류다. upstream의 `NotImplementedError`와 같은 동작이면서 공개 config는 받아들인다.

### 3.5 로드 시점의 루프 수 상한

`effective_num_loops`는 `loop_loss_weights`가 비어 있지 않으면 `len + 1`, 아니면 `num_loops`(기본 1)이므로 `[]`는 `num_loops`를 뜻한다. `cache_slots`는 0 루프, 오버플로, 65536 초과를 거부한다. 리뷰 라운드의 수정은 이렇다. `num_hidden_layers: 0`이면 어떤 루프 수에서도 곱이 0이라 상한이 동작하지 않았고, 첫 요청이 끝없는 lazy 그래프를 만들었다. 이제 0 레이어는 로드 오류이고, 레이어가 하나 이상이면 상한이 루프 수도 함께 제한한다. 매우 큰 `num_loops`와 100만 개짜리 `loop_loss_weights`를 다루는 테스트가 있다.

### 3.6 정확한 norm 배치 테스트

처음 테스트는 `skip_loop_final_norm`을 토글하면 hidden state가 바뀐다는 것만 확인했다. 리뷰에서 이를 두 개의 정확한 검사로 바꿨다. 두 루프 모델을 매 루프 뒤 norm을 두는 명시적 펼침과 비교하고, 한 루프 모델을 일반 Llama 스택과 비교한다.

## 4. 결과

하드웨어는 GB10, CUDA. 참조는 `mlx-lm` 0.32.2(mlx 0.32.5, CUDA). 체크포인트는 `MercuriusDream/Nanbeige4.2-3B-mlx-4bit`, greedy 64토큰이며 `MLXCEL_PRINT_TOKEN_IDS`로 토큰 id를 비교했다.

| 사례 | 결과 |
|---|---|
| raw 프롬프트(`--no-chat-template` 대 `tok.encode`) | 64/64 일치, 프롬프트 id 동일 |
| 챗 템플릿 | 프롬프트 id 39개 동일, 64토큰 중 처음 49개 일치. 50번째 토큰은 참조에서 정확한 동점(`question`과 `phrasing`이 bf16에서 모두 43.5) |
| `mlxcel-server` 멀티턴 | 2턴째가 80토큰 캐시 접두사로, 그 반복이 96토큰으로 서빙되었고, 새로 띄운 서버(캐시 0)에서 같은 109토큰 프롬프트가 낸 48토큰과 같았다 |
| `/v1/completions` 이어쓰기 | 64토큰 캐시, 서버 두 번 실행 간 일치 |

단위 및 정적 검사: `nanbeige`, `kv_arch`, `memory_estimate`, `detection`, `registry`, `model_metadata`, `loaded_model`, `batched_decode_coverage`, `last_row_logits_coverage`, `rope_parameters_lift`, `tensor_parallel::inference`, `llama3` 셀렉터에 대한 `cargo test --profile test-fast --features cuda --lib`, `--lib --tests --features cuda`의 `cargo check`와 `cargo clippy -D warnings`, `cargo fmt --check`, `scripts/ci` 계약 검사 4종.

되돌림 검사(각각 테스트를 실패시켜 테스트가 형식적이지 않음을 보인다): `num_layers()`가 디코더 깊이를 보고하면 4캐시 테스트가 실패한다. 모든 루프가 슬롯 `0..n`을 재사용하면 5개 테스트(펼친 Llama 동등성, 증분 디코드, 배치 하네스, 마지막 행, 캐시 길이)가 실패한다. `kv_arch` 곱셈을 빼면 해당 테스트가 실패한다. `[]`를 한 루프로 세면 6개가 실패한다. 루프 뒤에 norm을 하나 더 넣으면 정확한 norm 테스트 두 개와 배치 하네스가 실패한다.

## 5. 학습 포인트와 남은 항목

- weight는 재사용하되 상태는 재사용하지 않는 모델도, 모든 소비자가 `num_layers()`를 캐시 수로 취급한다면 평탄한 캐시 경로에 둘 수 있다. 모델 소유 상태를 고르기 전에 소비자를 점검한 덕에 모델 코드를 약 650줄로 유지했다.
- 곱에 대한 상한은 어떤 인자도 0이 될 수 없을 때만 상한이다. 루프 수로 이어지는 각 인자의 범위를 따로 검사해야 한다.
- 출력이 바뀐다는 것만 보여 주는 테스트는 배치를 고정하지 못한다. 명시적으로 펼친 참조와 비교해야 한다.
- 챗 템플릿에서 50번째 토큰의 불일치는 결함이 아니라 참조의 동점이지만, 더 강한 증거는 raw 프롬프트의 64/64 일치다.
- 미검증: Metal 빌드와 테스트, 워크스페이스 전체 테스트(CI에 맡김), 이 패밀리에서 꺼져 있는 paged 디코드 백엔드와 배치 prefill, 멀티턴 실행보다 긴 컨텍스트, 3B 4비트 이외의 체크포인트(실제 체크포인트에서의 `skip_loop_final_norm: true` 포함, 단위 테스트로만 다룸).
- 남은 항목: 샤드 플래너가 루프별 캐시를 모델링하지 않으므로 일반 플랜으로는 텐서 병렬 샤딩이 되지 않는다.
