# PR #3908: Nemotron-H와 Mellum prompt-cache snapshot 크기 산정, cache 우회 로그, Mellum temperature 0 차이 원인 정리

**작성일**: 2026-12-13
**리뷰어**: -
**상태**: 후속 조치 필요 (작성 시점에 open draft, #3898 종료 예정)
**언어**: Rust
**위험도**: 낮음 (store 크기 산정과 로그 줄만 변경, 무엇을 cache하고 adopt하는지는 바꾸지 않음)

## 요약

이슈 #3898은 서버에서만 나타나는 prompt-cache 이상 세 가지를 나열했다. 어느 것도 prompt-cache adopt 버그가 아니었다. Nemotron-H와 Mellum에는 store 크기 산정 결함이 있었다. Nemotron Omni wrapper를 잘못된 계층에서 읽었고 Mamba-2 state를 세지 않아서 기본 512 MiB가 174 MB 엔트리 세 개만 담았으며, Mellum은 model-aware snapshot 계열에 없었다. multimodal 요청과, recurrent 또는 wrapped ring 모델의 정확한 재요청에서 cache를 거절해도 아무 표시가 없었는데, 이제 이유를 프로세스당 한 번 INFO로 남긴다. Mellum의 temperature 0 실행 간 차이는 cache가 아니라 CUDA 기본 cuDNN decode attention에서 오며, `MLXCEL_SDPA_DETERMINISTIC=1` 스위치와 함께 문서화했다. flag를 켠 Granite Docling의 miss 하나와 Nemotron chat 한계 하나는 별도 후속 이슈로 분리했다.

---

## 1. 문제 정의

### 1.1 배경

2026-12-10에 수행한 #3868(Mellum), #3869(Nemotron-H), #3865(Granite Docling) 검증에서 `mlxcel-server`의 prompt-cache 결함처럼 보이는 현상이 각각 나왔다. 1,024 토큰을 넘는 prompt에서 temperature 0인데 Mellum 응답이 달라지고, Nemotron-H 2번째 턴의 `cached_tokens`가 0이며, Granite Docling의 반복 요청도 `cached_tokens`가 0이었다. 이슈는 각 항목을 현재 main에서 먼저 재현하고, 정상 동작으로 밝혀진 항목은 코드 변경 대신 문서화된 이유로 닫으라고 요구했다. 세 항목 모두 기본 설정으로 띄운 `mlxcel-server`(`--features cuda`, GB10, 현재 main)에서 재현했다.

### 1.2 기존 문제점

- **Mellum temperature 0 (원인은 cache가 아님).** 2,336 토큰 prompt 하나에 대한 raw `/v1/completions` 10회(각 256 토큰)는 모두 같은 조각으로 cold prefill했고(`cached_tokens` 0, 정확한 재요청은 wrap된 1,024 토큰 ring을 자를 수 없기 때문) 서로 다른 응답 7개를 냈으며, 생성 토큰 6에서 갈라졌다. CLI도 반복되지 않는다.
- **Nemotron-H store 크기.** 보고된 2번째 턴 `cached_tokens` 0은 main에서 재현되지 않았다(2번째 턴에서 raw 489, chat 137. Super VL NVFP4의 연쇄 raw completion은 0, 489, 552, chat 턴은 0, 137, 154). 실제 결함은 크기 산정 오류 두 가지였다. decoder가 `llm_config` 아래 있는 Omni wrapper를 wrapper 수준에서 읽었고, Mamba-2 state를 세지 않았다. Nemotron-H snapshot은 약 500 토큰에서 174 MB로 측정되었고 거의 전부가 Mamba-2 state여서, 기본 512 MiB는 엔트리 세 개를 담고 짧은 세션 하나에서 두 번 evict했다.
- **Mellum store 크기.** Mellum은 전체 KV 엔트리를 위해 store를 키우는 model-aware 계열에 없었다. 이것이 필요했던 실패는 없고, 예방적 상향이다.
- **조용한 거절.** Granite Docling 이미지 요청은 기본값에서 `cached_tokens` 0을 보고한다(`--enable-vlm-prefix-cache`가 없으면 multimodal 공유가 꺼짐). 어디에도 그 이유가 없었다. video, Phi-4-multimodal, recurrent 또는 wrapped ring 모델의 정확한 재요청도 마찬가지였다.
- **flag를 켠 Granite Docling miss (이번 PR에서 고치지 않음).** flag를 켜면 2번째 턴은 942 중 928을 cache했지만 3번째 턴은 0이었다. APC 조회가 일치 길이를 16 토큰 블록으로 내림하고(955 토큰 엔트리에서 944), multimodal whole-entry gate(#124)가 이를 거절한다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 엔트리 하나보다 작은 store는 모든 턴이 miss가 되어 cache 고장과 구분되지 않음 | 중간 (재사용 손실, 잘못된 출력은 없음) | 이 PR 이전 Nemotron Omni에서 높음 |
| 크기 상향이 host 메모리를 과다 사용 | 낮음 (측정하지 않음) | 낮음 |
| 비결정적 출력의 원인을 cache miss로 오인 | 중간 (잘못된 디버깅 경로) | 이 PR 이전 중간 |

---

## 2. 기술적 검토 사항

### 2.1 보안 관점

새 입력 표면은 없다. 크기 산정은 다른 계열에 이미 쓰는 `get_u64`와 saturating 산술로 모델 `config.json`의 필드를 읽고, 바이트 수는 오버플로 대신 포화한다. 새 로그 줄은 고정 문구와 저장된 토큰 수만 담으며 요청 내용은 담지 않는다.

### 2.2 성능 관점

GB10에서 수정된 바이너리를 기본 설정으로 실행한 결과:

| 모델 | 결과 |
|------|------|
| Mellum | snapshot store 2.8 GB. raw 연쇄 요청이 2,336, 이어 2,369 토큰을 cache |
| Nano Omni | store 596 MB (`fixed_state_bytes` 49,082,368). 489, 이어 535를 cache |
| Super VL, `--model-draft` 사용 | store가 1.42 GB로 상향 (`fixed_state_bytes` 170,229,760, 측정 엔트리 173.7 MB). 연쇄 raw completion이 537, 이어 600을 cache |

Mellum 결정성, `JetBrains/Mellum2.1-12B-A2.5B-Thinking-MTP` (bf16), 2,336 토큰 prompt, temperature 0:

| 설정 | 결과 |
|------|------|
| 서버 cold `/v1/completions` 10회, 256 토큰, 기본값 | 서로 다른 응답 7개, 생성 토큰 6에서 갈라짐 |
| `mlxcel generate` 10회, chat template 적용 prompt, 256 토큰, 기본값 | 서로 다른 응답 5개 |
| 서버 chat 요청 10회 | 서로 다른 응답 9개 |
| `MLXCEL_SDPA_DETERMINISTIC=1`로 서버 cold 요청 10회 | 10개 모두 동일 |
| warm hit 대 cold, `--prefill-chunk-size 1168` (donor 2,336, 이어 +46 토큰이 2,336을 adopt), 스위치 켬 | 64 토큰 동일 |
| 기본 chunk에서 warm hit 대 cold | 생성 토큰 22에서 갈라짐. warm의 상위 두 후보가 -1.25로 동률 |

기본 chunk에서 cold 실행은 `[2048, 2382)`를 한 조각으로 forward하지만, hit은 donor에서 `[2048, 2336)`, 이번에 `[2336, 2382)`를 forward했다. 분할이 다르므로 이 차이는 adopt 결함이 아니라 허용되는 partition 차이다. 보고되었던 CLI 대 서버 비대칭은 재현되지 않았고, 기본값에서는 둘 다 반복되지 않는다. chat warm hit(history 경계 분할, 2,341 토큰 cache)은 cold와 일치했지만, 이는 arm당 warm 1회, 96 토큰에 근거한다.

decode 경로에 코드를 추가하지 않았으므로 decode 처리량 변화는 없다.

### 2.3 호환성/의존성 관점

- **Breaking Change**: 없음. Nemotron Omni와 Mellum의 store 용량은 늘고 다른 계열은 그대로다 (`llm_config_is_not_unwrapped_for_other_families`가 고정).
- **새 의존성**: 없음.
- **호환성**: GB10의 CUDA만 실행했다. Metal은 실행하지 않았다.

### 2.4 코드 품질 관점

- **테스트**: 아래 새 테스트 4개를 추가했다. 범위를 좁힌 suite는 CUDA에서 `--test-threads=1`로 통과: `snapshot_sizing` 32, `scheduler_whole_prompt_hit_tests` 3, `scheduler_model_owned_cache_tests` 10, `prompt_cache::state_snapshot` 21, `server::prompt_cache::store` 63, `mellum` 28, VLM gate 테스트. 크기 산정 함수의 다른 호출자: `prompt_cache::ctx_checkpoints` 7, `prompt_cache::hybrid_ssm` 23, `prompt_cache::policy` 3, `server::startup` 122, `server::in_process` 28.
- **기술 부채**: 변화 없음. 아래 후속 두 건은 알려진 한계이며 새 부채가 아니다.
- **Lint**: main을 병합하기 전 브랜치에서 `cargo clippy -D warnings`(lib과 tests), `cargo fmt --check`, `scripts/ci` 검사 세 개가 통과했다. main을 병합한 브랜치의 gate: clippy `-D warnings`(lib, tests), `cargo fmt --check`, `scripts/ci` 검사 네 개 통과; 범위 테스트 모두 통과: snapshot_sizing 32, scheduler_whole_prompt_hit_tests 3, scheduler_model_owned_cache_tests 10, prompt_cache::state_snapshot 21, server::prompt_cache::store 63, mellum 31, prompt_cache::hybrid_ssm 23, server::startup 122, server::in_process 28, multimodal_cache_bypass 1, vlm_prefix_sharing 1, sensenova 36.

---

## 3. 기술적 선택과 그 이유

### 3.1 `llm_config`는 Nemotron Omni model type에서만 푼다

**컨텍스트:** Omni 체크포인트(`nemotron_h_omni`, Nano Omni와 Nemotron 3.5 Super VL)는 Nemotron-H decoder를 `llm_config` 아래에 둔다. 공용 `text_config` helper는 OXR에서만 `llm_config`를 풀기 때문에 wrapper 수준에서는 decoder에 layer 수가 없었고 상향이 적용되지 않았다.

**고려한 대안:**

| 선택지 | 장점 | 단점 |
|--------|------|------|
| 공용 `text_config`에서 항상 `llm_config`를 풀기 | 한 곳 | `llm_config`를 가진 모든 계열의 크기 산정이 바뀜 |
| Omni 전용 크기 산정 함수 | 명시적 | Nemotron-H 산술이 중복됨 |
| **선택: `sizing_config`, `model_type`이 Nemotron Omni 키이고 `llm_config`가 object이며 `text_config`가 없을 때만 풀기** | 다른 계열은 그대로, Nemotron-H 경로 재사용 | registry의 model-type 목록에 의존하므로 새 Omni 표기는 등록해야 함 |

**선택 이유:** 결함은 wrapper 수준 읽기였다. registry의 `NemotronHNanoOmniVLM` `model_type_keys`에 맞춰 풀기 범위를 좁히고, `llm_config_is_not_unwrapped_for_other_families`가 그 범위를 지킨다.

**트레이드오프:** decoder가 다르게 중첩된 미래의 wrapper는 별도 항목이 필요하다.

### 3.2 Mamba-2 state를 엔트리당 고정 바이트로 센다

**컨텍스트:** Nemotron-H snapshot은 대부분 Mamba-2 state이고, 그 크기는 prompt 길이가 아니라 모델 너비를 따른다. 기존 산정은 attention KV만 세어 Super VL에서 8,192 토큰에 약 67 MB였지만, 측정한 엔트리는 500 토큰에서 174 MB였다.

**선택 이유:** `nemotron_h_mamba_state_bytes`는 Mamba layer마다 float32 SSM state(`mamba_num_heads x mamba_head_dim x ssm_state_size x 4`)와 bf16 convolution window(`(mamba_num_heads x mamba_head_dim + 2 x n_groups x ssm_state_size) x (conv_kernel - 1) x 2`)를 합산한다. layer 수는 `hybrid_override_pattern`의 'M' 개수에서 얻고, 없으면 `layers_block_type`이나 `layer_types`를 쓴다. Super VL에서는 40 x (4,194,304 + 61,440) = 170,229,760 바이트로, 측정한 173.7 MB 엔트리(나머지는 attention KV)와 약 2% 안이다. 이 값은 `fixed_state_bytes`에 더한다.

**트레이드오프:** 공식이 모델의 state 배치를 그대로 따르므로 Mamba state 배치가 바뀌면 함께 고쳐야 한다. 테스트가 Super VL 값을 고정해 이를 잡는다.

### 3.3 거절 로그는 요청마다가 아니라 프로세스당 한 번

**컨텍스트:** 이미지 턴마다 `cached_tokens: 0`이 나오면 cache 고장처럼 보인다.

**선택 이유:** `MultimodalCacheBypass`는 거절 세 가지(공유 꺼짐, video, adapter 모드 복원)에 이름을 붙이고, 이유 함수는 `vlm_prefix_sharing_allowed`와 같은 인자로 만든다. `multimodal_cache_bypass_names_every_refusal`은 인자 8개 조합 전부에서 gate가 거절할 때만 이유가 존재함을 확인한다. 이유마다 `AtomicBool` 하나, 정확한 재요청 경우에는 `Once` 하나로 프로세스당 한 번만 출력하므로 바쁜 서버가 요청마다 로그를 남기지 않는다.

**트레이드오프:** 한 번만 나오는 이유는 긴 로그에서 밀려날 수 있다. `docs/CONTINUOUS_BATCHING.md`의 문단이 이를 반복해 설명한다.

### 3.4 Mellum은 코드를 바꾸지 않고 원인을 문서화한다

**컨텍스트:** acceptance 첫 항목은 temperature 0에서 바이트 단위로 동일한 출력, 또는 허용되는 partition 차이로 입증된 차이를 요구했다.

**선택 이유:** 차이는 cache adopt가 전혀 없을 때도(동일한 cold prefill 조각) 나타나고, 서버뿐 아니라 CLI에서도 나타나며, `MLXCEL_SDPA_DETERMINISTIC=1`에서 사라진다. `docs/environment-variables.md`에 기록된 분석은 원인을 cuDNN decode SDPA에 두며, GB10(cuDNN 9.27, stream-K engine)에서 일부 호출의 반올림이 다르다. 이를 기본값으로 바꾸면 decode 처리량 비용이 든다(기존 측정에서 15K~16K key 기준 0.87x~1.00x). 이는 maintainer가 정할 일이다. partition이 같으면 warm hit이 cold와 같으므로 기준의 partition 분기를 충족한다.

**트레이드오프:** CUDA 기본 decode attention은 temperature 0에서 계속 비결정적이다. parity 작업과 결정성 테스트에는 스위치를 쓰고, 처리량이 필요하면 끈다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]
config.json -> text_config(config) -> Omni wrapper에서 layer 없음 -> 기본 512 MiB store
Nemotron-H 엔트리 바이트 = attention KV만

[이후]
config.json -> sizing_config(config) -> Nemotron Omni는 llm_config -> model-aware store
Nemotron-H 엔트리 바이트 = attention KV + 고정 Mamba-2 state (fixed_state_bytes)
Mellum이 전체 KV 엔트리 snapshot 계열에 포함
```

### 4.2 주요 코드 변경

**파일: `src/server/prompt_cache/snapshot_sizing.rs`** (+73/-2): 공개 크기 산정 진입점 세 곳에 `sizing_config`를 적용하고, `nemotron_h_mamba_state_bytes`를 고정 state에 더하며, `"mellum"`을 attention-cache snapshot 계열에 추가했다. 테스트는 `snapshot_sizing_tests.rs`(+145).

**파일: `src/server/batch/scheduler/mod.rs`** (+76): `MultimodalCacheBypass`, 그 `reason`과 `log_once`, `multimodal_cache_bypass`.

**파일: `src/server/batch/scheduler/admission.rs`** (+12): multimodal 요청이 공유에 admit되지 않고 prompt-cache context가 있으면 우회 이유를 로그로 남긴다.

**파일: `src/server/batch/scheduler/prompt_cache.rs`** (+14/-1): 정확한 재요청 거절이 저장된 토큰 수와 함께 INFO로 한 번 남는다.

**파일: `src/server/batch/scheduler/prompt_cache_adopt.rs`** (+5): multimodal 요청의 부분 일치가 거절될 때 debug 줄.

**문서**: `docs/CONTINUOUS_BATCHING.md`(+4), `docs/environment-variables.md`(3+/3-, Mellum과 Nemotron snapshot 크기와 `MLXCEL_SDPA_DETERMINISTIC` 항목의 Mellum 측정), `docs/llama-server-compat.md`(+2, 실행 간 차이의 두 번째 원인).

### 4.3 데이터 모델 변경

없음.

---

## 5. 학습 포인트

### 5.1 고치기 전에 재현한다

이슈는 의심 원인 세 가지를 들었다. 기본 설정 서버에서 재현해 보니 Nemotron-H 2번째 턴은 main에서 이미 hit했고, Mellum의 차이는 cache가 완전히 cold일 때도 있으며, Docling 이미지 miss는 설계된 동작이었다. 실제 코드 결함은 크기 산정뿐이었다. 같은 작업이 이전 주장도 바로잡았다. Mellum의 CLI 대 서버 비대칭은 재현되지 않았다.

### 5.2 엔트리 하나도 못 담는 cache는 hit이 없는 cache처럼 보인다

기본 512 MiB와 174 MB 엔트리에서는 세 턴 뒤 evict가 일어났다. `cached_tokens` 0은 엔트리가 store보다 큼, wrapper 누락, hit 거절 중 하나일 수 있다. INFO 로그와 `/v1/cache/stats`의 `snapshot_bytes_per_entry`가 이를 구분한다.

### 5.3 결정성 주장에는 통제된 비교가 필요하다

10회 실행만으로도 서로 다른 응답 7개가 보이지만, cache가 원인이 아님을 보이는 것은 스위치를 켠 partition 일치 비교뿐이다. 출력이 같으려면 partition이 같고 kernel도 결정적이어야 한다.

---

## 6. 추가 학습 리소스

### 핵심 키워드
| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| `fixed_state_bytes` | prompt 길이와 무관한 엔트리당 바이트 | Mamba-2 state를 세는 위치 |
| `llm_config` | Nemotron Omni config의 중첩 decoder 섹션 | wrapper 수준 산정이 잘못 읽음 |
| `MLXCEL_SDPA_DETERMINISTIC` | CUDA decode를 `sdpa_vector`로 보내는 스위치 | temperature 0 출력을 재현 가능하게 함 |
| `--enable-vlm-prefix-cache` | multimodal prefix 공유를 켬 | 기본 꺼짐 이유를 이제 로그로 남김 |
| `apc_consistent_prefix_len` | APC의 16 토큰 블록 내림 | flag를 켠 Docling 3번째 턴 miss의 원인 |

### 관련 PR/이슈
- 이슈 #3898: 세 가지 이상 현상. 이 PR이 종료.
- #3868, #3869, #3865: 이를 보고한 검증 실행.
- #3794 항목 2: MTP burst가 end-of-generation 엔트리만 저장하는 설계 한계.
- #124: multimodal whole-entry gate.
- #3862: 이슈가 Mellum에 의심했던 Gemma 4 warm adopt 수정.
- #2128: `MLXCEL_SDPA_DETERMINISTIC`의 출처.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 10 |
| 추가 라인 | +375 |
| 삭제 라인 | -9 |
| 추가 테스트 | 아래 4개, 그리고 `llm_config_is_not_unwrapped_for_other_families`와 `scheduler_tests.rs` import 블록 갱신 |

먼저 실패하는 새 테스트: `nemotron_h_snapshot_counts_its_mamba_state`, `nemotron_omni_wrapper_is_sized_from_its_llm_config`, `mellum_snapshot_store_is_sized_for_a_full_kv_entry`는 main의 `snapshot_sizing.rs`에서는 실패하고 여기서는 통과한다. `multimodal_cache_bypass_names_every_refusal`은 main에 없는 함수를 다룬다.

### 카테고리별 변경

| 카테고리 | 건수 | 요약 |
|----------|------|------|
| 수정 | 3 | Omni `llm_config` 읽기, Mamba-2 state, Mellum 크기 |
| 관측성 | 3 | multimodal 우회 INFO, 정확한 재요청 INFO, 부분 일치 debug |
| 문서 | 3 | batching, 환경 변수, llama-server compat |

### 관련 커밋
| 해시 | 유형 | 메시지 |
|------|------|--------|
| `b2ab3c47f` | fix | size Nemotron-H and Mellum snapshots and log cache bypasses |
| `9c2235cf3` | docs | correct the Docling flag-on miss and add the Mellum CLI runs |
| `391810f2f` | merge | origin/main을 브랜치에 병합 |

---

## 8. 후속 조치

### 완료 필요
- [x] 병합된 브랜치의 orchestrator gate(clippy, 범위 테스트, `scripts/ci` 검사): 통과.
- [ ] flag를 켠 multimodal hit은 엔트리 길이가 16의 배수여야 한다(955 토큰 엔트리에서 `apc_consistent_prefix_len`이 944를 주고 whole-entry 규칙이 거절). 별도 이슈로 등록.
- [ ] MTP burst 뒤 chat 2번째 턴은 0을 cache한다. burst가 end-of-generation 엔트리만 저장하고 다시 렌더링된 턴이 이와 맞지 않기 때문이다(#3794 항목 2 한계). 같은 후속 이슈에 등록.

### 모니터링 필요
- Nemotron Omni와 Mellum 배포에서 `/v1/cache/stats`의 `snapshot_bytes_per_entry`와 evict 횟수로 새 용량이 대화를 담는지 확인.

### 향후 개선 사항
- CUDA 기본 decode attention은 temperature 0에서 비결정적이며 `MLXCEL_SDPA_DETERMINISTIC=1`이 스위치다. 기본값 변경 여부는 decode 비용과 견주는 maintainer 결정이다. acceptance 첫 항목의 첫 분기(기본값에서 바이트 동일)는 충족하지 못했다.
- 실행하지 않은 것: Metal. draft를 쓴 Nemotron Super 실행은 수정된 바이너리에서만 했고 main에서는 하지 않았다. Mellum 크기 상향은 예방적이다. chat warm hit 일치는 arm당 warm 1회, 96 토큰에 근거한다.

---

## 부록

### A. 테스트 결과
- 범위를 좁힌 CUDA suite, `--test-threads=1`: 2.4 참조.
- Orchestrator gate: clippy `-D warnings`(lib, tests), `cargo fmt --check`, `scripts/ci` 검사 네 개 통과; 범위 테스트 모두 통과: snapshot_sizing 32, scheduler_whole_prompt_hit_tests 3, scheduler_model_owned_cache_tests 10, prompt_cache::state_snapshot 21, server::prompt_cache::store 63, mellum 31, prompt_cache::hybrid_ssm 23, server::startup 122, server::in_process 28, multimodal_cache_bypass 1, vlm_prefix_sharing 1, sensenova 36.

### B. 성능 벤치마크
- 결정성과 크기 측정: 2.2 참조. 이 변경에는 처리량 벤치마크를 실행하지 않았다.

### C. 참고 자료
- 이슈 #3898과 해결 메모.
- `docs/environment-variables.md`, `docs/llama-server-compat.md`, `docs/CONTINUOUS_BATCHING.md`.
- `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`.
