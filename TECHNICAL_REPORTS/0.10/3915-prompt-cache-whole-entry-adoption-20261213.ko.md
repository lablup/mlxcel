# PR #3915: 16 정렬이 아닌 whole prompt-cache 엔트리 adopt, paged 멀티모달 floor 보호, MTP burst 뒤 chat 재사용 공백 로그

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3909 종료 예정)
**언어**: Rust
**위험도**: 중간 (non-aligned whole 엔트리를 확장하는 모든 APC lookup에서 store가 보고하는 match 길이가 바뀌고, 그에 따라 text 프롬프트의 dense-KV hit 분할 지점도 바뀜)

## 요약

이슈 #3909는 #3898 조사(PR #3908)에서 측정된 prompt-cache adopt 공백 두 가지(와 첫 항목을 고치다 발견한 paged 보호 하나)를 모았다. 첫째, APC match가 16 토큰 블록으로 floor되어, 저장된 엔트리 전체를 adopt해야 하는 멀티모달 요청(#124)은 길이가 16의 배수가 아닌 엔트리에 hit할 수 없었다. 이제 store가 요청의 마지막 부분 블록을 해시하고, 그 값이 엔트리에 저장된 tail 해시와 같으면 엔트리 길이를 보고한다. Granite Docling에 이미지 1장과 `--enable-vlm-prefix-cache`를 쓰면 3턴이 0, 928, 955 토큰을 cache한다(3턴은 이전에 0). 구현 중 추가: paged 백엔드는 #124 gate 이후 adopt를 32 토큰 풀 블록으로 floor하므로, 각 paged 분기는 floor가 검증된 match보다 적게 설치하면 멀티모달 adopt를 거절한다. 둘째 공백인 MTP burst 뒤 chat 턴의 `cached_tokens` 0은 로그와 문서화 쪽으로 처리했다. 정확한 수정(각 drafter target의 prefill 안에서 경계 snapshot 캡처)은 하지 않았다. text 요청도 whole 엔트리 match를 받으므로 dense-KV hit의 분할 지점이 움직이고, Granite Docling 2턴에서 문서화된 prefill 분할 near-tie가 한 번 드러났다.

---

## 1. 문제 정의

### 1.1 배경

PR #3908은 현재 main에서 prompt-cache 공백 두 가지를 재현하고 열어 두었다. 둘 다 저장된 엔트리가 adopt된 prefix가 되는 지점에 관한 것이고, 서버에만 해당한다. 이슈 #3909는 한 번의 검증으로 두 가지를 한 PR에서 고치되, store 수정은 `apc_consistent_prefix_len`이 아니라 호출 지점에서 하라고 요구했다(그 함수의 문서가 floor는 의도적이라고 밝힌다).

### 1.2 기존 문제점

- **멀티모달 hit은 엔트리 길이가 16의 배수여야 했다.** `--enable-vlm-prefix-cache`를 켠 Granite Docling(`ibm-granite/granite-docling-v2-2b`) chat 2턴은 942 중 928을 cache했지만 3턴은 0이었다. `lookup_longest_prefix`가 trie match를 `apc_consistent_prefix_len`으로 제한하고, 이 함수는 16 토큰 블록으로 floor한다(955 토큰 엔트리에서 944). 이어서 `adopt_dense_prefix`가 #124의 whole 엔트리 규칙을 적용해 거절한다. 928 토큰(58 블록) 엔트리는 우연히 정렬되어 있어서만 hit했다.
- **paged 풀 블록 floor가 whole 엔트리 match의 일부를 token 경로에 남길 수 있다.** paged 백엔드는 #124 gate가 match를 받아들인 뒤 adopt를 32 토큰 풀 블록으로 floor한다. store가 non-aligned whole 엔트리를 보고하게 되면 floor가 검증된 match보다 적게 설치할 수 있고, floor로 잘려 나간 엔트리 끝(미디어 placeholder 토큰을 담을 수 있음)이 멀티모달 요청의 token 경로로 다시 prefill된다.
- **MTP burst 뒤 chat 턴이 0을 cache한다.** `--model-draft`를 쓴 Nemotron 3.5 Super VL NVFP4에서 raw `/v1/completions` 체인은 cache를 재사용하지만(537, 이어서 600), 1턴 burst 뒤의 chat 2턴은 0이다. burst는 prefill을 drafter target 안에서 실행하고 `prompt + reply` 키의 end-of-generation 엔트리만 저장하며, 다시 렌더링된 다음 턴은 그 키를 확장하지 않는다(#3794 항목 2, #3040). 이를 알리는 로그가 없었다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|------------|
| 저장된 엔트리가 16 정렬이 아니면 멀티모달 후속 턴이 miss하여 `--enable-vlm-prefix-cache`의 효과가 일부 턴에만 나타남 | 중간 (재사용 손실, 잘못된 출력은 없음) | 이 PR 이전에는 높음 |
| pool floor된 멀티모달 adopt가 미디어 placeholder 토큰을 token 경로로 다시 prefill | 높음 (프롬프트 상태 오류) | 낮음 (whole 엔트리 보고가 선행되어야 하며 이 PR에서 막음) |
| whole 엔트리 match가 text dense-KV hit의 분할 지점과 prefill 분할을 바꿈 | 낮음~중간 (temperature 0에서 near-tie 토큰 뒤바뀜) | 중간, Granite Docling 2턴에서 한 번 관찰 |
| MTP chat 턴의 0 cache가 cache 고장처럼 보임 | 중간 (잘못된 디버깅 경로) | 이 PR 이전에는 중간 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

새로운 입력 표면은 없다. tail 검사는 저장된 체인과 같은 키 다이제스트인 `hash_block`(도메인 `mlxcel:apc:block:v1`, parent 해시, 토큰, 추가 입력으로 `key.mm_digest`)을 재사용하므로, 요청이 다른 미디어 다이제스트로 저장된 tail과 match할 수 없다. `apc_whole_entry_tail_check_respects_multimodal_digest`가 이를 고정한다. 새 INFO 줄은 요청 내용 없이 고정 문구만 담는다.

### 2.2 성능 관점

decode 경로 코드는 바뀌지 않았다. tail 검사는 이 지점에 도달한 후보 lookup마다, 그리고 non-aligned 엔트리에 대해서만, `block_size` 미만 토큰에 대한 `hash_block` 한 번을 더한다.

Granite Docling 2B, `--enable-vlm-prefix-cache`, 이미지 1장, chat 3턴, GB10:

| 경우 | adopt 토큰 (1/2/3턴) | cold 대비 출력 |
|------|---------------------|---------------|
| 이 PR 이전 | 0 / 928 / 0 | 실행하지 않음 |
| 이후 | 0 / 928 / 955 | `MLXCEL_SDPA_DETERMINISTIC=1`에서 세 응답 모두 같은 메시지의 `--no-cache-prompt` 실행과 동일 |

text 요청, `--decode-storage-backend dense`, `MLXCEL_SDPA_DETERMINISTIC=1`, chat 3턴:

| 경우 | adopt 토큰 (1/2/3턴) | cold 대비 출력 |
|------|---------------------|---------------|
| 수정 전 대조군 (주 트리의 2026-12-10 빌드, `0c8e94979` 아님) | 0 / 176 / 224 | 2턴이 cold와 일치 |
| 이후 | 0 / 182 / 244 | 1, 3턴은 cold와 동일, 2턴은 completion 토큰 31에서 갈라짐 |

2턴의 갈라짐은 near-tie다. warm에서 ` in`이 -0.8125, `,`가 -0.875이고 cold에서는 순서가 뒤집힌다. `--prefill-chunk-size 182`로 cold를 실행하면 warm 응답을 바이트 단위로 그대로 재현하므로, 문서화된 prefill 분할 유형이다. hit이 프롬프트를 이전의 176 대신 182에서 나누고, 182에서 나누는 cold 실행은 일치한다. 수정 전 2턴도 프롬프트를 176에서 나눴다. orchestrator는 이를 기존 prompt-cache 계약(같은 출력에는 같은 분할이 필요, `docs/CONTINUOUS_BATCHING.md`)과 일관된 것으로 받아들였다. paged 백엔드의 text adopt 길이는 floor32(floor16(n)) == floor32(n)이므로 바뀌지 않는다.

Mellum2.1-12B-A2.5B-Thinking-MTP, `--model-draft`가 자기 자신을 가리키고 `MLXCEL_ENABLE_MTP_B1=1`(모든 턴이 burst로 실행):

| chat | 2 / 3턴 cached 토큰 | INFO 줄 |
|------|--------------------|---------|
| 1턴 156 토큰 (1,024 토큰 window 미만) | 156 / 170 (잘린 completion snapshot 복원) | 기록 안 됨 |
| 1턴 2,354 토큰 (window 초과, ring이 wrap됨) | 0 / 0 | 정확히 한 번 기록 |

재실행하지 않은 것: Nemotron 3.5 Super VL NVFP4(70 GB). 그 pool 상태는 `LayerState::Recurrent`를 쓰며 로그 predicate가 이를 포괄한다. 실행하지 않은 것: Qwen3.8-27B MTP 확인(probe가 거절)과 최종으로 넓힌 predicate로 한 짧은 프롬프트 Mellum 재실행.

### 2.3 호환성/의존성 관점

- **Breaking Changes**: 없음. 요청이 non-aligned whole 엔트리를 확장하고 tail 블록 해시가 검증될 때만 더 긴 match를 보고한다. tail이 다르면 floor된 match를 유지한다. `apc_consistent_prefix_len`은 그대로다.
- **New Dependencies**: 없음. `block_hash.rs`의 `hash_block`이 `pub(super)`가 된다.
- **Compatibility**: GB10의 CUDA만 확인했다. Metal은 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트**: 새 테스트 7개(7절). `gpu-lock` 아래 `--test-threads=1`로 구현자가 돌린 범위 한정 스위트: `apc_integration_tests` 14, `apc_lookup` 10, `scheduler_whole_prompt_hit_tests` 5, `scheduler_burst_snapshot_tests` 6, `scheduler_prompt_cache_tests` 31, `server::prompt_cache::store` 63, `scheduler_model_owned_cache_tests` 10, `scheduler_prompt_cache_metrics_tests` 7, `scheduler_completion_snapshot_tests` 9, `scheduler_paged_sliding_tests` 10. 구현자 측 추가 확인: clippy `-D warnings`(lib와 tests, cuda), `cargo fmt --check`, `check_used_by`, `check_env_var_docs`, `check_cross_repo_refs`.
- **main과 병합한 브랜치의 orchestrator gate**: clippy `-D warnings`(lib, tests), `cargo fmt --check`, `scripts/ci` 검사 네 개 통과; 테스트 모두 통과: apc_integration_tests 14, apc_lookup 10, scheduler_whole_prompt_hit_tests 5, scheduler_burst_snapshot_tests 6, scheduler_prompt_cache_tests 31, server::prompt_cache::store 63, scheduler_model_owned_cache_tests 10, scheduler_prompt_cache_metrics_tests 7, scheduler_completion_snapshot_tests 9, scheduler_paged_sliding_tests 10, scheduler_concurrent_capture 2, snapshot_sizing 32, speculative_burst 75.
- **기술 부채**: 변함없음. 항목 2의 정확한 분기는 후속 이슈로 등록된 알려진 한계다.

---

## 3. 기술적 선택과 그 이유

### 3.1 부분 tail 블록을 store 호출 지점에서 검증한다

**컨텍스트:** `apc_consistent_prefix_len`은 의도적으로 블록 경계로 floor하므로 non-aligned 엔트리를 전체로 match할 수 없다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| `apc_consistent_prefix_len`이 엔트리 길이를 반환하도록 변경 | 함수 하나 | 문서가 floor는 의도적이라고 밝히며, 다른 호출자는 블록 정렬된 결과를 기대 |
| `key.mm_digest`가 비어 있지 않을 때만 확장 (멀티모달 한정) | text hit 분할 지점과 warm 대 cold 출력이 그대로 | text 요청은 non-aligned whole 엔트리를 계속 miss, lookup 동작이 둘로 갈림 |
| **선택: floor 뒤 store 호출 지점에서 모든 요청에 새 helper `apc_whole_entry_prefix_len` 호출** | helper는 그대로, 저장된 체인이 이미 tail을 해시, text도 같은 whole 엔트리 재사용 | text dense-KV hit의 분할 지점이 이동 (2.2절) |

**선택 이유:** helper는 다음이 모두 참일 때만 `entry_len`을 반환한다: 엔트리가 블록 정렬이 아님, trie match가 엔트리 전체를 덮음, 요청이 `entry_len` 토큰 이상, floor된 match가 엔트리의 full-block 길이와 같음(모든 full 블록 일치), 후보 체인이 정확히 `full_blocks + 1`개 해시를 가짐, 다시 계산한 tail 해시(parent는 마지막 full 블록 해시, 한 블록보다 짧은 엔트리는 `ApcBlockHash::ZERO`)가 엔트리의 마지막 해시와 같음. 그 밖에는 `floored`를 그대로 반환하므로, tail 블록 안에서 달라지는 요청은 floor된 결과를 유지한다.

**트레이드오프:** 멀티모달 한정 대안은 검토했으나 택하지 않았다. text 출력은 그대로 유지되지만 text 요청이 non-aligned whole 엔트리를 재사용하지 못한다. text의 정확성이 그 재사용보다 중요하다면 조건 하나를 바꾸는 방식으로 남아 있다.

### 3.2 pool floor가 검증된 match보다 적게 설치하면 멀티모달 adopt를 거절한다

**컨텍스트:** paged 백엔드는 #124 gate 뒤에 adopt를 32 토큰 풀 블록으로 floor한다. whole non-aligned 엔트리가 보고되면 floor가 match에 못 미칠 수 있다.

**선택 이유:** 각 paged 분기가 `adoptable`을 계산하고, `require_whole_entry && adoptable < matched_len`이면 거절한다(`PromptCacheRejectReason::ModeMismatch`, 메시지에 floor와 match 길이 포함). sliding family 분기(`largest_reusable_prefix`), 일반 paged 분기, detached-paged 해제 경로(detached 세트를 해제하고 reject를 기록한 뒤 cold prefill로 넘어감)를 포괄한다. 그러면 저장된 엔트리의 어떤 부분도 token 경로 suffix에 닿지 않는다. 테스트 `multimodal_request_declines_a_pool_floored_whole_entry`가 이를 고정한다. 이 테스트는 수정 전 lookup에서도 통과하는데(그쪽은 gate에서 먼저 거절), 회귀를 증명하는 것이 아니라 새 조합을 지키는 용도다.

**트레이드오프:** 엔트리 길이가 32의 배수가 아닌 paged 멀티모달 요청은 여전히 cold prefill한다. 안전한 결과이며 이전과 같다.

### 3.3 경계 snapshot 캡처 대신 MTP chat 공백을 로그와 문서로 처리한다

**컨텍스트:** 정확한 분기는 burst가 history boundary 엔트리를 저장하고 다음 턴이 이를 adopt하며, 그 출력이 cold 2턴과 classic decode 모두와 바이트 단위로 같아야 한다(#1201).

**선택 이유:** 이는 각 drafter target의 prefill 루프(모델 MTP prefill 루프) 안의 캡처 hook과 #1201 바이트 동일성 증명이 필요하며, 그 루프는 형제 작업이 편집 중이었다. 이슈는 대안으로 `multimodal_cache_bypass`와 `log_once`를 따르는 프로세스당 한 번의 INFO 사유와 `docs/CONTINUOUS_BATCHING.md` 기록을 허용했다. `burst_misses_history_boundary`는 상태를 잘라낼 수 없고(`Recurrent` 또는 `KvAndRecurrent` 레이어를 가진 snapshot family, 또는 offset이 window를 넘은 `Rotating` ring, `Composite` 안까지 탐색), paged-sliding family가 아니며(pool 블록에 anchor), chat history boundary가 프롬프트 안쪽에 엄격히 있고 그 prefix일 때만 참이다. window 미만의 Mellum처럼 잘라낼 수 있는 family는 잘린 completion snapshot을 재사용하므로 로그가 남지 않는다.

**트레이드오프:** 이 family들의 다음 chat 턴은 여전히 0을 cache한다. 정확한 burst 후 경계 snapshot은 orchestrator가 후속 이슈로 등록했다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
trie match -> apc_consistent_prefix_len (16으로 floor) -> 955 토큰 엔트리에서 944
  -> adopt_dense_prefix: 멀티모달은 whole 엔트리 필요 (#124) -> 거절

[After]
trie match -> apc_consistent_prefix_len (그대로) -> apc_whole_entry_prefix_len
  -> tail 블록 해시가 엔트리의 저장된 tail 해시와 같음 -> 955 (whole 엔트리)
  -> adopt; paged 분기는 32 토큰 floor < match이면 멀티모달 adopt 거절
```

### 4.2 주요 코드 변경

**File: `src/server/prompt_cache/apc_lookup.rs`** (+63/-1): 여섯 조건을 문서화한 `apc_whole_entry_prefix_len`. `hash_block`을 import.

**File: `src/server/prompt_cache/store.rs`** (+18/-2): `lookup_longest_prefix`의 APC-on 분기가 floor 결과를 변수에 담아 `apc_whole_entry_prefix_len`에 통과시킨다.

**File: `src/server/prompt_cache/block_hash.rs`** (+1/-1): `hash_block`을 `pub(super)`로.

**File: `src/server/batch/scheduler/prompt_cache_adopt.rs`** (+36): clone 경로의 paged 분기 둘이 쓰는 `multimodal_floor_short`, `multimodal_floor_decline` 클로저와 detached-paged adopt 경로의 같은 검사.

**File: `src/server/batch/scheduler/burst_donation.rs`** (+84): `log_burst_boundary_gap_once`(`AtomicBool`로 보호되는 INFO 줄, `donate_finished_burst_cache`에서 호출), `blocks_snapshot_truncation`, `burst_misses_history_boundary`.

**테스트**: `apc_integration_tests.rs` (+78), `scheduler_whole_prompt_hit_tests.rs` (+107), `scheduler_burst_snapshot_tests.rs` (+58). `scheduler_prompt_cache_metrics_tests.rs` (+6/-2)는 재사용을 위해 `production_scheduler`와 `run_turn`을 `pub(super)`로만 넓힌다.

**문서**: `docs/CONTINUOUS_BATCHING.md` (+3/-1: speculative chat 공백, 새 0/928/955 및 0/182/244 측정으로 바로잡은 Docling flag-on 설명), `docs/turbo-kv-cache.md` (+3/-1: whole 엔트리의 부분 마지막 블록에 대한 APC 검증).

### 4.3 데이터 모델 변경

없음. 저장된 체인은 이미 tail 블록 해시를 담고 있었다.

---

## 5. 학습 포인트

### 5.1 의도적인 floor와 whole 엔트리 규칙이 합쳐져 조용한 miss가 된다

각 규칙은 따로는 옳았다. APC는 블록 단위로 검증하고, 멀티모달 hit은 미디어 placeholder가 token 경로에 닿지 않도록 엔트리 전체를 덮어야 한다. 둘이 합쳐지자 hit 여부가 엔트리 길이의 16 나머지에 좌우되었다. 저장된 체인이 이미 tail을 덮고 있으므로 수정은 새 자료구조가 아니라 검증이다.

### 5.2 lookup을 고치면 하류의 floor가 드러난다

더 긴 match를 보고하자 이전의 짧은 match 뒤에 가려져 있던 32 토큰 pool floor가 드러났다. 보호 테스트가 수정 전 lookup에서도 통과할 수 있지만(`multimodal_request_declines_a_pool_floored_whole_entry`처럼) 새 조합을 고정하므로 유지할 가치가 있다.

### 5.3 warm 대 cold 동일성에는 같은 분할이 필요하다

adopt 길이가 176에서 182로 움직이자 near-tie의 토큰 하나가 바뀌었다. `--prefill-chunk-size 182` cold 실행이 분할 효과와 adopt 결함을 가르는 대조군이다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 이 PR과의 관련성 |
|--------|------|-----------------|
| `apc_whole_entry_prefix_len` | 부분 tail 블록 해시가 검증되면 floor된 APC match를 whole 엔트리로 올림 | store 쪽 수정 |
| `apc_consistent_prefix_len` | 블록 경계로 APC floor, 변경 없음 | 3턴 miss의 원인 |
| `require_whole_entry` | #124의 멀티모달 adopt 규칙 | floor된 match가 거절된 이유 |
| `burst_misses_history_boundary` | INFO 로그 predicate | burst 뒤 재사용이 안 되는 family |
| `MLXCEL_SDPA_DETERMINISTIC` | CUDA decode를 `sdpa_vector`로 보냄 | warm 대 cold 비교에 필요 |

### 관련 PR/이슈
- 이슈 #3909: 이 작업. PR #3908과 이슈 #3898: 두 공백을 찾은 조사.
- #124: 멀티모달 whole 엔트리 gate.
- #3794 항목 2와 #3040: burst는 end-of-generation 엔트리만 저장.
- #1201: 정확한 분기에 필요한 MTP와 classic decode의 바이트 동일성.
- #3907: 다중 row decode 중 snapshot 캡처, 같은 scheduler 코드.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|----|
| 변경된 파일 | 11 |
| 추가된 줄 | +457 |
| 삭제된 줄 | -8 |
| 추가된 테스트 | 7 |

새 테스트: `apc_integration_tests`의 `apc_whole_entry_match_covers_non_aligned_entry_tail`(35 토큰 엔트리: 확장 시 35, 35번째 토큰이 다르면 32)과 `apc_whole_entry_tail_check_respects_multimodal_digest`(다이제스트 격리), `scheduler_whole_prompt_hit_tests`의 `multimodal_request_adopts_non_aligned_whole_entry_under_apc`와 `multimodal_request_declines_a_pool_floored_whole_entry`(helper `non_aligned_entry_fixture` 포함), `scheduler_burst_snapshot_tests`의 `burst_misses_history_boundary_only_for_snapshot_chat_turns`. store 테스트와 `multimodal_request_adopts_non_aligned_whole_entry_under_apc`는 수정 전 lookup에서 실패한다(32 대 35, 거절).

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| Fix | 2 | non-aligned whole 엔트리 match, paged 멀티모달 floor 보호 |
| Observability | 1 | chat-after-burst 공백에 대한 한 번짜리 INFO 줄 |
| Documentation | 2 | batching 한계와 Docling 측정, APC 부분 tail 설명 |
| Tests | 3 | store, scheduler, predicate 테스트 |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `209120677` | fix | adopt non-aligned whole entries and log the MTP chat gap |
| `bfc53b485` | fix | guard multimodal paged floor and widen the MTP chat log |
| `5d723887f` | merge | 브랜치에 origin/main 병합 (작성 시점에 로컬) |

---

## 8. 후속 조치

### 완료 필요
- [x] 병합된 브랜치의 orchestrator gate(clippy, 범위 한정 테스트, `scripts/ci` 검사): 통과.
- [ ] 항목 2의 정확한 분기: 각 drafter target의 prefill 안에서 history boundary snapshot을 캡처하여 burst 뒤 다음 chat 턴이 이를 adopt하고, 출력이 cold 턴 및 classic decode와 바이트 단위로 같도록 한다(#1201). orchestrator가 후속 이슈로 등록.

### 모니터링 필요
- `--enable-vlm-prefix-cache`를 쓰는 멀티모달 후속 턴의 `cached_tokens`와 paged 백엔드의 `ModeMismatch` reject 수.
- chat 재사용을 기대하는 배포에서 speculative chat INFO 줄이 나타나는지.

### 향후 개선 사항
- cold 대비 text 정확성이 non-aligned whole 엔트리 재사용보다 중요하다면 `key.mm_digest`가 비어 있지 않을 때만 tail 확장을 적용한다(검토했으나 택하지 않음).
- 하지 않은 것: Nemotron Super 재실행, Qwen3.8-27B MTP 확인(probe 거절), 넓힌 predicate로 한 짧은 프롬프트 Mellum 재실행, Metal. text near-tie는 Granite Docling 실행 한 번에 근거한다.

---

## 부록

### A. 테스트 결과
- 구현자의 범위 한정 스위트: 2.4절 참고.
- Orchestrator gate: clippy `-D warnings`(lib, tests), `cargo fmt --check`, `scripts/ci` 검사 네 개 통과; 테스트 모두 통과: apc_integration_tests 14, apc_lookup 10, scheduler_whole_prompt_hit_tests 5, scheduler_burst_snapshot_tests 6, scheduler_prompt_cache_tests 31, server::prompt_cache::store 63, scheduler_model_owned_cache_tests 10, scheduler_prompt_cache_metrics_tests 7, scheduler_completion_snapshot_tests 9, scheduler_paged_sliding_tests 10, scheduler_concurrent_capture 2, snapshot_sizing 32, speculative_burst 75.

### B. 성능 벤치마크
- adopt 및 출력 비교: 2.2절 참고. 처리량 벤치마크는 실행하지 않았고 decode 경로 코드는 바뀌지 않았다.

### C. 참고 자료
- 이슈 #3909와 PR #3908.
- `docs/CONTINUOUS_BATCHING.md`, `docs/turbo-kv-cache.md`.
