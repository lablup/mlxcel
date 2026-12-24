# 기술 보고서: PR #3608 - Gear (gear) 모델 지원 추가

**작성일**: 2026-12-01
**상태**: PR open (draft), merge 전. `TECHNICAL_REPORTS/.keep-reports`가 있어 리포트를 PR에 커밋한다.
**언어**: Rust
**위험도**: Medium. 아키텍처는 끝까지 구현되고 로드 시점에 강화됐지만, 공개 체크포인트가 없어 실제 Gear 모델에 대한 정확성은 검증되지 않았다.

## 요약

이 PR은 ml-explore/mlx-lm#1648에서 포팅한 Gear(`model_type: gear`, `GearForCausalLM`)를 텍스트 디코더 계열로 추가한다. Gear는 full attention, sliding-window attention, 그리고 key와 value에 적용되는 gated short depthwise convolution(`conv_mixer`)을 한 스택에 섞기 때문에, 모델이 서로 다른 세 가지 레이어 캐시 형태를 직접 소유한다. dense KV, rotating KV, conv tail 쌍이 그것이다. 공개 Gear 체크포인트가 없으므로 합성 가중치로만 검증했고, 문서에서 이 계열을 미검증으로 표시한다.

## 1. 문제 정의

### 1.1 배경

Gear는 Gemma 스타일 디코더로, `config.json`의 `layer_types`가 레이어마다 `full_attention`, `sliding_attention`, `conv_mixer` 중 하나를 지정한다. Attention 레이어는 RoPE 전에 per-head Q/K RMSNorm을 적용하고, 선택적으로 attention logit과 final logit을 softcap한다. `conv_mixer` 레이어는 attention을 완전히 대체해, 투영된 key와 value에 causal depthwise convolution을 적용한 뒤 곱셈 gate와 출력 투영을 수행한다. `mlxcel`에는 Gear 감지 분기, conv tail을 KV 엔트리 옆에 담을 수 있는 캐시 레이아웃, 그리고 이 계열의 로더가 없었다.

upstream 포트는 2026-08-27 mlx-lm에 merge됐고, 공개 모델이 아니라 로컬 `sft_final` 아티팩트로 검증됐다. upstream 이슈가 blocked로 등록된 이유도 같다.

### 1.2 기존 한계

- **문제 1**: detection이 이 model type을 모르므로 Gear 저장소는 계열 식별에 실패하고 어떤 로더에도 도달하지 못한다.
- **문제 2**: 기존 캐시 추상화는 레이어별 KV 형태가 동일하다고 가정한다. Gear 스택은 dense `KVCache`, `RotatingKVCache`, recurrent conv tail 쌍을 한 모델 안에서 섞는다.
- **문제 3**: conv mixer는 conv마다 `conv_L_cache - 1`개의 이전 row를 보관한다. 따라서 chunked prefill의 상태가 one-shot prefill과 같아야 하고, padded prefill의 padding 구간은 정확하게 잘라낼 수 없다.
- **문제 4**: `config.json`과 safetensors shape은 다운로드한 저장소와 함께 온다. 여러 필드가 할당, 캐스트, MLX 커널의 크기를 정하고, 첫 forward에서 MLX 내부 throw가 발생하면 cxx 브리지를 넘어 잡을 수 없는 abort가 된다.

### 1.3 위험성 평가

| 위험 | 영향 | 가능성 | 이 PR의 완화 |
|---|---|---|---|
| 실제 체크포인트의 의미가 합성 fixture와 다름 | High (조용한 오출력) | Medium | `docs/supported-models.md`에 미검증 표시, parity 작업은 체크포인트 공개 후로 이연 |
| 악의적이거나 손상된 config가 첫 forward에서 프로세스를 abort | High | 수정 전 Medium, 현재 Low | 로드 시점에 config와 체크포인트 shape 검증 |
| Operator RoPE base override가 조용히 적용되지 않음 | High (flag는 성공으로 보이지만 long-context rotation이 틀림) | 수정 전 Medium, 현재 Low | full 레이어 base를 `rope_overrides::resolve_base`로 해석, per-layer base 테스트 |
| sliding 레이어가 짧은 prefill에서 windowed mask를 만듦 | Medium (fused causal 경로 상실) | 수정 전 Medium, 현재 Low | maskless 경로에서 key 길이로 window를 gate |
| batched/padded 서버 경로가 conv 상태를 오염 | Medium | Low | `supports_batching`, `supports_padded_prefill`이 false, snapshot reuse는 trait 기본값 유지 |

## 2. 변경 요약

### 2.1 파일과 통계

| 항목 | 값 |
|---|---|
| 변경 파일 | 13 |
| 추가 라인 | +3026 |
| 삭제 라인 | -5 |
| 신규 소스 파일 | 2 (`src/models/gear.rs` 1739줄, `src/models/gear_tests.rs` 1243줄) |
| `models::gear` 테스트 | 15개 (명시적 `#[test]` 14개와 `last_row_case!`가 생성하는 1개) |

| 구분 | 개수 | 내용 |
|---|---|---|
| 모델 구현 | 1 | `gear.rs`: config, 검증, attention, conv mixer, MLP, 캐시, 모델, 로더 |
| 테스트 | 2 | `gear_tests.rs`, `model_type: gear` detection 테스트 |
| 등록과 배선 | 7 | `ModelType::Gear`, detection, registry key, metadata, `LoadedModel`, memory estimate, tensor-parallel dispatch |
| 문서 | 1 | `docs/supported-models.md`에 미검증 행 추가 |
| 공용 모듈 문서 | 2 | `GemmaRMSNorm`, `gelu_tanh`, prefill mask helper, `materialized_state_tail`의 `Used by` 목록 |

### 2.2 커밋

| 해시 | 유형 | 메시지 |
|---|---|---|
| `39627ca` | feat | `feat(models): add Gear (gear) support` |
| `ed5d4a8` | fix | `fix(models): resolve Gear's full-layer RoPE base and gate the prefill window` |
| `869c248` | fix | `fix(models): validate Gear config and checkpoint shapes at load` |
| `ecb83dc` | fix | `fix(models): reject Gear projection biases of the wrong width` |
| `05c31c0` | test | `test(gear): cover unit-kernel conv and skipped prefill masks` |

## 3. 구현 분석

### 3.1 등록과 로드 경로

`ModelType::Gear`를 `ALL_MODEL_TYPES`, detection 분기(`"gear"`), registry id와 key 목록, `model_metadata.rs`의 `ConfigBacked` 텍스트 모델, `LoadedModel::Gear`와 위임 macro arm에 추가한다. tensor-parallel fallback 표와 memory-estimate registry id에도 dispatch를 빠짐없이 유지하는 arm이 들어간다. `GearModel::load`는 `config.json`을 읽고 sanitize한 뒤 텍스트 가중치를 로드하고 `from_weights`를 호출한다. 즉 테스트 전용 생성자가 아니라 다른 계열과 같은 `load_model` 경로로 도달한다.

### 3.2 세 가지 캐시 변형

`GearLayerCache`는 레이어 종류마다 variant가 하나인 enum이다.

- `Full(KVCache)`: full-attention 레이어의 dense KV 캐시.
- `Sliding(RotatingKVCache)`: `sliding_window` 크기의 rotating 캐시.
- `Conv { key, value }`: convolution된 key와 value 스트림의 마지막 `conv_L_cache - 1`개 row를 담는 두 개의 optional tensor. 각각 `[batch, conv_L_cache - 1, kv_dim]`이다.

레이어별 상태가 이종이므로 모델은 `ModelOwnedSequenceState<GearLayerCache>`로 이를 소유한다. LFM2가 쓰는 것과 같은 방식이다. `LanguageModel` 메서드가 받는 외부 `&mut [KVCache]`는 사용하지 않는다. fallback 내부 상태가 CLI와 benchmark 경로를 담당하고, `make_caches`가 이를 초기화한다. `prepare_sequence_state`, `release_sequence_state_by_id`, `sync_sequence_storage`, `kv_cache_storage_modes`가 세 variant를 sequence storage에 매핑하며, conv 레이어는 visible length를 0으로 보고하고 `LayerStateKind::None`을 쓴다. `trim_state`는 KV 두 variant를 trim하고 conv tail은 `None`으로 초기화한다. padding token으로 계산된 tail은 positional 상태가 아니라 recurrent 상태라서 잘라낼 수 없기 때문이다.

### 3.3 Attention 레이어: per-head norm, 분리된 RoPE, softcap

`GearAttention`은 Q, K, V를 투영해 `[B, L, heads, head_dim]`으로 reshape하고, per-head로 Gemma `(1 + weight)` norm을 적용한 뒤 `[B, H, L, D]`로 transpose하고 나서야 회전한다. scale은 `query_pre_attn_scalar ** -0.5`이고 기본 scalar는 `head_dim`이다. full-attention 레이어는 `rope_theta`와 `rope_scaling` 블록을 `RopeScalingKind`로 해석하고, sliding 레이어는 scaling 없이 `rope_local_base_freq`를 쓴다. 레이어마다 별도의 `GearRope`를 받으며, duplicate된 scaling kind에서 frequency table을 다시 복사하지 않고 move한다.

mask가 있는 경로에서는 caller mask가 sliding band를 담으므로 공용 attention 호출에 `window = 0`을 넘긴다. maskless multi-token prefill 경로에서는 `l > 1`이고 cache key 길이가 window를 넘었을 때만 window를 넘긴다. `k_len <= window`인 동안 band는 평범한 bottom-right causal이므로 MLX의 fused causal 모드를 유지한다. single-query decode는 기존 windowed slice를 그대로 쓴다.

attention logit softcap은 공용 `attention_from_ptr` / `causal_attention` helper에 `softcap`으로 전달된다. 이 helper는 mask와 softmax 전에 `tanh(scores / cap) * cap`을 적용하므로 upstream과 같다. final-logit softcap은 설정된 경우 head 뒤에서 `compiled_softcap`으로 적용한다. 임베딩은 `embed_scaled`에서 `sqrt(hidden_size)`만큼 scale한다. 외부에서 주입한 임베딩은 그대로 사용하며 다시 scale하지 않는다.

### 3.4 Conv mixer 레이어

`GearConvMixer`는 `local_mixer.q_proj`, `k_proj`, `v_proj`, `o_proj`, per-head `q_norm`/`k_norm`, `key_conv`/`value_conv` depthwise 커널을 로드한다. Q는 query head별로, K/V는 KV head별로 투영하고 norm을 적용한 뒤, K와 V를 각각 `depthwise_conv`에 통과시킨다.

- 첫 호출에서는 스트림 왼쪽에 `conv_L_cache - 1`개의 0 row를 padding하고, 이후에는 캐시된 tail을 앞에 붙인다.
- `conv1d`는 stride 1, zero padding, dilation 1, `groups = channels`로 실행되어 각 채널이 자기 tap을 갖는다.
- 새 tail은 `materialized_state_tail`로 저장한다. `conv_L_cache == 1`이면 padding도 상태도 필요 없어 아무것도 저장하지 않는다.
- optional bias는 `[1, 1, channels]`로 reshape해 더한다.

그다음 KV head를 query head 전체로 확장하고, gate는 `sigmoid(q * k)`, 출력은 `o_proj(gate * v)`다. 이 레이어에는 softmax도 RoPE도 없다. HF는 depthwise 가중치를 `[channels, 1, taps]`로 저장하므로 `load_conv_weight`가 MLX의 `[channels, taps, 1]`로 transpose하고, 이미 MLX layout인 tensor는 건드리지 않는다. padded prefill을 지원하지 않으므로 conv 레이어는 mask를 받지 않는다. causality는 additive mask가 아니라 왼쪽 padding에서 온다.

### 3.5 로드 시점 검증

`ModelArgs::validate`는 할당, 캐스트, 커널 크기를 정하는 모든 필드를 제한한다. layer 수, hidden/intermediate/vocabulary 폭, max position, head geometry(`fast::rope`가 요구하는 짝수 `head_dim` 포함), `heads * head_dim`의 `i32::MAX` 초과 여부, `conv_L_cache`의 `i32::MAX` 초과 여부, 유한하고 양수인 norm epsilon, pre-attention scalar, 두 RoPE base, 음수가 아닌 softcap, 그리고 sliding 레이어가 있을 때만 양수인 `sliding_window`가 대상이다. `use_bidirectional_attention`과 세 문자열 밖의 `layer_types` 항목도 거부한다.

이어서 `from_weights`가 체크포인트와 config를 비교한다. 모든 projection의 입력/출력 폭, optional projection bias와 출력 폭, conv kernel과 `[kv_dim, conv_L_cache, 1]`, conv bias와 `kv_dim`, `GemmaRMSNorm`이 shape를 인덱싱하기 전의 모든 norm 길이, embedding table과 `vocab_size`/`hidden_size`가 그것이다. untied `lm_head`도 다른 projection처럼 검사한다. 이유는 코드에 명시돼 있다. shape 불일치는 첫 forward에서 MLX 내부 throw를 일으키고, 그 throw는 cxx 브리지를 넘는 잡을 수 없는 `std::terminate`다. 같은 정책이 ADR 0003과 `docs/adding-models.md`에 문서화돼 있다.

## 4. 기술적 선택과 그 이유

### 4.1 ModelOwnedSequenceState를 통한 이종 상태

**컨텍스트:** 한 스택이 세 가지 캐시 shape을 갖고, conv tail은 positional이 아니라 recurrent다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| `KVCache`에 conv variant 추가 | 모든 모델이 하나의 외부 캐시 slice 사용 | 모든 계열과 캐시 소비자가 쓰는 공용 타입 변경 |
| 레이어 종류별 캐시 벡터를 모델에 보관 | 공용 타입 변경 없음 | 종류별 인덱싱, sequence storage, trimming 중복 |
| **선택: `ModelOwnedSequenceState<GearLayerCache>`** | LFM2 패턴 재사용, enum 하나와 sequence-state 소유자 하나 | 외부 `KVCache` slice 미사용, stateful 계열마다 일부 배선 반복 |

**선택 이유:** 모델 소유 경로는 이미 per-sequence 상태, fallback 내부 상태, storage mode 조회, trimming을 지원한다. enum은 세 shape을 명시적으로 유지하고 `trim_state`가 conv 상태를 다르게 처리할 수 있게 한다.

**트레이드오프:** 당분간 `supports_batching`과 `supports_padded_prefill`이 false여야 하고 snapshot reuse는 trait 기본값(false)에 머문다. 이 계열의 서버 처리량 기능은 체크포인트로 검증할 수 있을 때까지 이연된다.

### 4.2 upstream 코드 복제 대신 공용 커널 재사용

**컨텍스트:** Gear에는 Gemma norm, softcapped GQA attention, RoPE scaling, carried state를 가진 depthwise conv가 필요하고, 이들은 이미 존재한다.

**선택 이유:** `GemmaRMSNorm`, 공용 softcapped/GQA SDPA 경로, `RopeScalingKind`, `rope_overrides`, `conv1d`, `materialized_state_tail`이 이미 프로젝트의 edge case 처리를 담고 있다. 재사용하면 Gear가 softcap-before-mask 순서, operator RoPE override seam, conv state tail 규약을 다시 구현하지 않고 물려받는다.

**트레이드오프:** 포트가 공용 helper 계약에 결합되므로 그쪽 변경이 Gear에도 영향을 준다. 의도된 성질이며, `layers.rs`와 `utils.rs`의 `Used by` 목록을 갱신해 의존성을 드러냈다.

### 4.3 정확성 우선 기능 제외

**컨텍스트:** 비교할 체크포인트가 없다.

**선택 이유:** `supports_batching = false`, `supports_padded_prefill = false`를 선언하고 `supports_snapshot_reuse`는 override하지 않는다. padding token으로 계산된 conv tail은 원래 상태로 되돌릴 수 없고, per-sequence conv 상태를 공유 그래프로 batched decode하는 경로는 검증된 적이 없다. 근사 경로를 내보내는 것보다 기능을 거부하는 편이 안전하다.

**트레이드오프:** Gear는 batched server 경로, padded prefill, prompt-cache snapshot reuse를 쓸 수 없다. conv mixer도 conv 레이어마다 depthwise conv 두 번을 수행하는 정확성 우선 형태를 유지하며 single-token fast path는 없다.

### 4.4 MLX 내부가 아니라 로드에서 실패

**컨텍스트:** `config.json`과 tensor shape은 다운로드한 저장소에서 오고, forward 경로의 MLX 오류는 프로세스를 abort한다.

**선택 이유:** 할당이나 커널 크기를 정할 수 있는 모든 값을 제한하고, reshape, matmul, broadcast, gather에 참여하는 모든 배포 tensor를 config와 비교한다. 이제 악의적인 저장소는 필드나 tensor 이름을 밝히는 메시지와 함께 로드에서 실패한다.

**트레이드오프:** 로더 코드와 오류 문자열이 늘어난다. 대안은 서버가 모델을 받아들인 뒤 잡을 수 없는 abort를 맞는 것이다.

### 4.5 bidirectional attention과 알 수 없는 layer type 거부

**컨텍스트:** upstream은 bidirectional attention을 제외하고, 알 수 없는 `layer_types` 문자열을 분기마다 다르게 처리한다.

**선택 이유:** `use_bidirectional_attention: true`는 upstream이 raise하듯 로드 오류다. 알 수 없는 layer type도 오류다. upstream의 불일치는 지원할 모드가 아니라 config 버그이기 때문이다.

## 5. 리뷰 수정

이 PR은 최초 포트 이후 네 개의 후속 커밋을 담는다. 리뷰 코멘트는 PR 작성자가 남긴 정적 검토와 합성 가중치 검토이며, 공식 GitHub review는 없다.

1. `ed5d4a8` (**HIGH**): full-attention 레이어가 raw `args.rope_theta`로 plain RoPE를 만들었다. `rope_overrides::resolve_base`는 operator `--rope-freq-base` / `--rope-scaling` override를 적용하고 적용 횟수를 증가시키지만, 해석된 base는 scaling table에만 쓰이고 plain rotation에서는 버려졌다. 그래서 `verify_applied`는 override가 적용된 것으로 세지만 실제로는 체크포인트의 base가 모든 full 레이어를 계속 구동했다. 이제 base를 생성 시점에 한 번 해석해 레이어 builder로 넘기며, PLaMo 3와 Gemma 3와 같다. sliding 레이어는 llama.cpp가 그 rotation을 따로 보관하므로 `rope_local_base_freq`를 그대로 둔다.
2. `ed5d4a8` (**MEDIUM**): maskless multi-token prefill이 `window = sliding_window`를 무조건 넘겼다. 이는 `prefill_sliding_window_mask` 계약과 어긋난다. `None`을 받은 레이어는 key가 window를 넘은 뒤에만 window를 넘겨야 하고, 짧은 prefill은 MLX의 fused causal 경로 대신 windowed mask로 밀려났다. 이제 `k_len`으로 window를 gate한다. 같은 커밋에서 `GearRope`가 duplicate된 frequency table을 복사하지 않고 move하도록 바꿨다(**LOW**).
3. `869c248` (**보안과 입력 검증**): 3.5절의 config bound와 체크포인트 shape 검사를 추가하고, frequency-table 경로에서 회전 전 Q와 K 복사를 없앴다. 앞선 구현 리뷰의 유일한 잔여 항목이던 conv kernel 크기와 `conv_L_cache`의 미검증도 이 커밋에서 닫혔다. `check_conv_weight`가 이를 강제한다.
4. `ecb83dc`: `check_projection`이 optional projection bias를 1차원으로, 그리고 config에서 유도한 출력 폭과 일치하도록 요구한다. config의 `attention_bias`가 이 bias의 존재 여부를 정하므로, 다른 길이로 배포된 bias는 config와 tensor의 불일치다. `kv_dim` 길이의 `q_proj.bias`를 `from_weights`에 통과시키는 회귀 테스트가 있다.
5. `05c31c0`: 이슈 브리프의 edge case 두 개에 테스트를 붙였다. `conv_L_cache == 1`은 padding도 상태 캐시도 만들면 안 되고, 특정 종류의 레이어가 없는 스택은 해당 mask를 건너뛰어야 한다(전부 full이면 sliding mask 생략, 전부 conv면 attention mask 둘 다 생략).

## 6. 검증 상태

### 6.1 실행된 검증

PR 본문과 커밋 메시지가 브랜치에서 보고한 결과는 다음과 같다.

- `cargo check --lib --tests`
- `cargo test --lib models::gear`, 최종 커밋에서 15개
- `cargo test --lib models::detection_tests`, 110개
- `cargo test --lib models::batched_decode_coverage_tests`, 14개
- `cargo test --lib models::last_row_logits_coverage_tests`, 1개
- `cargo fmt --check`
- `cargo clippy --lib --tests -- -D warnings`
- `python3 scripts/ci/check_used_by.py`
- `python3 scripts/ci/check_cross_repo_refs.py`

Gear 테스트 15개는 다음을 다룬다. 합성 safetensors 체크포인트를 실제 `load_model`로 로드해 `sliding_window`보다 긴 prefill로 생성하기, plain-ops gated-convolution reference와 conv mixer 비교, unit-kernel conv, chunked prefill과 one-shot prefill의 conv 상태 parity, HF conv weight transpose, `(1 + weight)` norm 의미, plain-ops reference와 softcapped attention 비교(uncapped 경로가 다르다는 확인 포함), full/sliding/conv RoPE base 분리, layer config 검증, 특정 kind가 없을 때 mask 생략, activation 이름 해석, fallback conv tail, last-row-logits hook, 악의적 config scalar, 악의적 체크포인트 shape.

위 개수와 명령 결과는 PR이 보고한 실행이다. 이 리포트는 Rust 테스트 스위트를 다시 돌리지 않았고, 리포트를 위해 실제로 실행한 검증은 저장소의 technical-report layout 검사뿐이다.

### 6.2 검증되지 않은 부분

공개 Gear 체크포인트가 없다. 어떤 이름으로도 MLX 변환과 safetensors 배포를 찾지 못했고, upstream PR은 로컬 `sft_final` 아티팩트로 검증됐다. 따라서 다음은 검증되지 않았고, `docs/supported-models.md`에서 이 계열은 미검증으로 표시된다.

- mlx-lm과의 greedy token parity(`mlx_lm.generate --temp 0`).
- 실제 quantized Gear 체크포인트의 로드와 실행.
- batched decode와 padded prefill. 설계상 비활성화돼 있다.
- prompt-cache snapshot reuse. trait 기본값 false에 머문다.
- 향후 체크포인트가 `rope_scaling`을 쓰는 경우 그 실제 블록에서의 long-context 동작.
- 실제 체크포인트의 conv 상태와 softcap 값. 둘 다 합성 fixture로만 확인했다.

이슈 #2376의 실제 체크포인트 acceptance criterion은 아직 체크되지 않았다. 체크포인트가 공개되면 이슈에 id를 기록하고 greedy parity, quantized load, long-context 검사를 수행한 뒤에야 미검증 표시를 제거해야 한다.

## 7. 학습 포인트

### 7.1 Gemma 규약은 평범한 RMSNorm이 아니다

Gear는 per-head Q/K norm과 final norm을 포함한 모든 norm에 `rms_norm(x, (1 + weight), eps)`를 쓴다. 따라서 weight가 0이면 평범한 RMSNorm으로 줄어들고, 테스트가 이를 확인한다. 임베딩은 `sqrt(hidden_size)`로 scale하며, 외부에서 주입한 임베딩은 호출자가 이미 처리했다고 보고 다시 scale하지 않는다.

### 7.2 causal depthwise conv는 KV 캐시가 아니라 recurrent 상태다

conv mixer는 스트림마다 정확히 `conv_L_cache - 1`개의 trailing row를 보관한다. 첫 호출은 왼쪽을 0으로 padding하고, 이후 호출은 캐시된 tail을 앞에 붙인다. 왼쪽 padding이 정확히 `l_cache - 1`이라 출력 길이는 입력 길이와 같다. `conv_L_cache == 1`은 상태 없는 one-tap convolution으로 퇴화한다. HF는 이 커널을 `[channels, 1, taps]`로 저장하고 MLX는 `[channels, taps, 1]`을 원하므로 로더가 shape를 보고 transpose한다.

### 7.3 Softcap 순서가 중요하다

attention softcap은 mask와 softmax 전에 `tanh(scores / cap) * cap`으로 적용한다. mask 뒤에 적용하면 차단된 위치의 결과가 달라지고, softmax 뒤에 적용하면 logit을 전혀 제한하지 못한다. 공용 SDPA 경로가 이미 올바른 순서를 구현하므로 포트는 이를 재사용하고, 테스트는 plain-ops reference와 비교한다.

### 7.4 MLX forward throw는 잡을 수 없다

MLX 내부의 shape/dtype 오류는 `Result`가 아니라 abort로 cxx 브리지를 넘는다. 다운로드한 config에서 온 값이 할당, 캐스트, 커널 크기를 정한다면 로드에서 검증해야 한다. 이 포트는 기존 `docs/adding-models.md` 정책을 따르며 악의적 scalar와 악의적 tensor shape를 모두 테스트한다.

### 7.5 Override seam은 모든 경로에 도달해야 한다

`--rope-freq-base` / `--rope-scaling` override는 `resolve_base`를 통해 적용되고, 이 함수가 `verify_applied`가 확인하는 카운터도 증가시킨다. 해석된 base를 scaling table에는 쓰고 plain rotation에는 쓰지 않는 계열은 override를 적용된 것으로 세면서 조용히 무시한다. Gear는 이제 base를 한 번 해석해 모든 full-attention 레이어로 넘기고, sliding 레이어는 의도적으로 별도의 local base를 유지한다.

### 7.6 Maskless prefill은 계약이다

`prefill_sliding_window_mask`가 `None`을 반환하면, 레이어는 key가 window 안에 있는 동안 windowed mask를 만들지 않아야 MLX가 causal 모드를 fuse할 수 있다. window를 무조건 넘기는 것은 짧은 길이에서 정확성 버그는 아니지만, 흔한 short-prompt prefill에서 fused 경로를 버린다. 수정은 실제 key 길이로 window를 gate한다.

## 8. 후속 조치

### 완료 필요

- [ ] 공개 Gear 체크포인트가 나오면 이슈 #2376에 기록하고, mlx-lm과 greedy parity, quantized load, long-context 실행을 검증한 뒤 `docs/supported-models.md`의 미검증 표시를 제거한다.
- [ ] 그 실제 체크포인트 기준이 충족될 때까지 `status:done` 이슈를 닫지 않는다.

### 모니터링 필요

- 체크포인트가 생기기 전까지 이 계열은 production 트래픽을 받을 수 없다. memory estimate와 tensor-parallel fallback이 total dispatch를 유지하는지만 확인하면 된다.

### 향후 개선 사항

- single-token conv fast path. 정확성 우선 원칙에 따라 이연됐다.
- 검증 후 서버 처리량이 필요하면 batched decode, padded prefill, snapshot reuse.
- conv와 attention을 섞는 hybrid 계열이 더 늘면 공용 이종 캐시 helper. 현재 Gear는 LFM2의 model-owned 배선을 일부 반복한다.

## 참고 자료

- ml-explore/mlx-lm#1648, upstream Gear 포트.
- 이슈 #2376, `feat(models): add Gear (gear) support`.
- `src/models/gear.rs`, `src/models/gear_tests.rs`.
- `docs/adding-models.md`, "Quantization Parameter Bounds".
- `docs/supported-models.md`, 미검증으로 표시된 Gear 행.
- `src/models/rope_overrides.rs`, override 적용 카운터와 `resolve_base`.
