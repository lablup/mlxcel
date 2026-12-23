# 기술 보고서: PR #3866 - SenseNova-Loop-9B (sensenova_loop) 지원 추가

**작성일**: 2026-12-10
**상태**: 작성 시점에 열린 draft (#3217 종료 예정). 양자화 arm, 실제 left-padded 배치, 비디오는 미검증
**언어**: Rust, Markdown
**위험도**: 중간 (공용 Qwen 3.5 디코더 루프를 건드리지만, identity plan은 기존 루프와 bit 단위로 동일하며 테스트로 확인함)

## 요약

SenseNova-Loop-9B는 디코더의 일부 레이어 구간을 여러 번 다시 실행(loop)하고 잔차를 다중 스트림 mHC 블록으로 라우팅하는 Qwen 3.5 dense VLM이다. 이 PR은 `Qwen35Model`이 물리 레이어를 순회하는 대신 visit 단위 실행 계획을 따르도록 바꾸고, float32 Sinkhorn을 쓰는 mHC 라우터를 추가하며, `sensenova_loop` 로더, 서버 경로, 크기 산정을 연결한다. bf16 체크포인트에서 mlx-vlm 4a59281a와 greedy 텍스트 토큰 128개 중 128개가 일치하고, 서버 이미지 응답(45 토큰)이 동일하며, tool call이 파싱된다. Teacher-forced trace에서 결정적 불일치는 이미지 0/47, 텍스트 2/3298이다. 디코드는 2.7~4.0 tok/s이며 원인은 조사하지 않았다.

## 1. 문제 정의

### 1.1 배경

이슈 #3217은 `sensenova_loop` 지원을 요구한다. 공개 config(`loop_settings`, `mhc`)는 32개 물리 레이어를 56 visit으로 실행한다. 일부 레이어는 토큰당 두 번 이상 실행되고, 레이어 4..28은 학습된 라우터가 섞는 2개 잔차 스트림을 가진다. 56 visit 중 14개가 full-attention, 42개가 gated-delta(linear) visit이다.

### 1.2 기존 문제점

- **레이어당 visit 1회를 가정한 상태 관리.** `Qwen35Model`의 시퀀스별 cache, KV-mode 표, state-kind 목록, `num_layers`가 물리 레이어로 인덱싱되어 있었다. 두 번 방문하는 레이어는 독립된 cache 두 개가 필요하다.
- **full-attention 위치를 산술로 유추.** 5곳이 `full_attention_interval - 1`로 full-attention 레이어를 찾았고, visit이 반복되면 틀린다.
- **크기 산정 과소.** KV 추정이 visit 기준 14 슬롯이 아니라 물리 기준 8 슬롯으로, prompt-cache snapshot이 gated-delta 상태 42개가 아니라 24개로 계산된다.
- **speculative, 병렬 모드 불가.** MTP, DFlash, draft 모델, prompt lookup, tensor/pipeline 병렬은 레이어당 1회 통과를 가정한다.
- **신뢰할 수 없는 config 크기.** 조작된 `config.json`이 거대한 plan이나 끝나지 않는 Sinkhorn 그래프를 요구할 수 있다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| 리팩터링으로 기존 Qwen 3.5 체크포인트 회귀 | 높음 | 중간 |
| loop 또는 mHC 세부 오류로 인한 조용한 오답(문장은 자연스러움) | 높음 | 중간 |
| 악의적 config로 인한 시작 지연 또는 메모리 폭증 | 중간 | 낮음 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

config로 plan을 만드는 빌더는 서비스 거부 공격면이다. 보안 수정은 load와 sizing 시점에 읽는 값에 상한을 둔다.

| 입력 | 상한 | 동작 |
|------|------|------|
| `num_hidden_layers` | 1,024 | 이름을 밝히고 거부 |
| 총 visit 수 | 4,096 | overflow 검사 후 거부 |
| `mhc.iterations` | 1,000 | 이름을 밝히고 거부 |
| `pre_scale` | f32에서 유한하고 0이 아니어야 함 | 0 또는 inf로 반올림되면 거부 |
| 오류에 echo되는 config 값 | 잘라냄 | 오류 길이 제한 |

`src/execution/kv_arch.rs`의 `count_attention_layers`에서 Jamba와 Qwen3-Next 분기를 닫힌 형태의 공식으로 다시 썼다. 거대한 레이어 수가 시작 시 크기 산정을 멈출 수 없다.

### 2.2 성능 관점

처리량 비교는 하지 않았다. GB10에서 bf16 체크포인트의 디코드는 2.7~4.0 tok/s였다(토큰당 56 visit, 24개 레이어의 2-스트림 라우팅). 편차와 절대 수준은 조사하지 않았고 커널 수준 프로파일도 없다. 로드는 31초, 상주 메모리 16.69 GB였다.

### 2.3 호환성/의존성 관점

- **호환성 파괴**: 의도한 것 없음. 기존 Qwen 3.5 체크포인트의 plan은 identity이다.
- **새 의존성**: 없음. `NOTICE`에 포팅한 mlx-vlm 로직 항목을 추가했다.
- **이름을 밝히고 거부**: speculative decoding(MTP, DFlash, draft 모델, prompt lookup), tensor 병렬, pipeline 병렬(`mlxcel generate`는 로드 전, `mlxcel-server`와 WebUI는 load-profile 시작 시), 모델 자체의 speculative 진입점, `model_metadata`를 통한 adapter.

### 2.4 코드 품질 관점

`sensenova` 테스트 34개와 기존 스위트의 보강을 추가했다(부록 참조). identity plan 테스트는 새 루프를 테스트 전용 기존 물리 레이어 루프 사본과 bit 단위로 비교한다.

## 3. 기술적 선택과 그 이유

### 3.1 `Qwen35Model` 내부의 실행 계획

**컨텍스트:** looped 모델은 Qwen 3.5의 레이어 구현, 가중치, cache를 재사용한다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| A: 별도 looped 모델 타입 | Qwen 3.5에 위험 없음 | 레이어, YaRN, 배칭, chunked prefill, 크기 산정 중복 |
| B: `Qwen35Model` 내부 visit별 plan | 모든 상태 관리 재사용 | 공용 hot loop 수정 |
| **선택: B** | chunked prefill과 batched decode가 한 경로 | identity 동등성 테스트 필요 |

**선택 이유:** cache, KV-mode 표, state-kind 목록, `num_layers`를 visit으로 인덱싱하고 `fa_visit`이 `full_attention_interval - 1` 5곳을 대체한다. identity plan은 기존 루프를 그대로 재현하며 테스트가 bit 단위로 증명한다.

**트레이드오프:** 공용 루프가 plan 기반이 된다. `Qwen35Model::is_looped`는 `install_loop`에서 캐시하므로 일반 Qwen 3.5는 speculative 가드에서 호출마다 스캔하지 않는다.

### 3.2 float32 mHC 라우터와 Sinkhorn

**컨텍스트:** 라우터는 Sinkhorn으로 정규화된 이중 확률 행렬로 2개 또는 4개 스트림을 섞는다.

**선택 이유:** log 공간 Sinkhorn을 float32로 실행하고, `mhc_attn` / `mhc_ffn`은 bf16에서 f16 캐스트를 거치지 않고 바로 f32로 변환한다(f16 subnormal 포함, f32(bf16)과 bit 동일). 양자화된 라우터는 거부한다. `loop_gate.logits`는 추론에 쓰이지 않아 버린다.

**트레이드오프:** f32 라우터 가중치는 메모리와 대역폭을 약간 더 쓴다. 속도보다 mlx-vlm과 같은 정밀도를 택했다.

### 3.3 visit마다 YaRN 재사용

#3215 경로(`Qwen35Config::yarn`, `set_mrope`)를 모든 full-attention visit에 붙인다. chunked prefill과 batched decode 모두 동일하다(공개 config의 factor는 1.0693147180559945).

### 3.4 흉내 내지 않고 거부

검증형 drafting과 레이어 샤딩은 모두 레이어당 1회 통과를 가정하므로, speculative와 병렬 모드는 근사하지 않고 이름을 밝히고 거부한다.

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[이전]  Qwen35Model: for layer in 0..L { cache[layer] }
[이후]  Qwen35Model: for visit in plan { layer = plan[visit]; cache[visit] }
        sensenova_loop.rs  loop_settings + mhc를 검증된 plan으로 파싱
        qwen3_5_visits.rs  visit 단위 상태와 fa_visit
        qwen3_5_mhc.rs     Sinkhorn, pre collapse, 2*sigmoid post spread, merge,
                           enter-broadcast, leave-mean
```

upstream 케이스의 plan: `[0,1,2,1,2,3]`, cache 타입 L/A/L/A/L/A.

### 4.2 주요 코드 변경

- `src/models/sensenova_loop.rs`: 이름이 있는 로드 오류를 가진 config 파싱 (`loop_settings` 누락, `eval_count` 1 미만, `counts`가 `[eval_count]`가 아님, 범위 밖 또는 phase를 넘는 범위, `streams`가 2 또는 4가 아님, `iterations` 1 미만, 알 수 없는 필드, 알 수 없거나 불일치하는 `layer_types`, `vision_config` 누락).
- `src/loading/vlm_qwen.rs`: `load_sensenova_loop_vlm`, `LoadedModel::SenseNovaLoopVLM`으로 감싸 `VlmRuntimeRef::Qwen`으로 서빙.
- `src/execution/kv_arch.rs`: `kv_visit_view`가 KV 14 슬롯을 계산, 레이어 수를 닫힌 형태로 계산.
- `src/server/prompt_cache/snapshot_sizing.rs`: `linear_state_count` (24가 아닌 42).
- `src/server/sensenova_startup_guard.rs`, `src/commands/generate.rs`: 조기 거부.

### 4.3 데이터 모델 변경

없음.

## 5. 학습 포인트

### 5.1 visit과 layer의 구분

**개념:** looped 디코딩에서 물리 레이어는 가중치 집합이고, visit은 자체 recurrent 또는 KV 상태를 가진 실행 한 번이다.

**적용:** 시퀀스별 상태이거나 레이어 수에서 크기를 계산하는 모든 것은 visit으로 키를 잡아야 한다. 가중치는 레이어 키를 유지한다.

### 5.2 작은 효과와 bf16 차이의 구분

음성 대조 arm의 실제 효과가 구현 노이즈 크기와 같으면 top-1 게이트를 통과할 수 있다. 아래 짝지은 2x2가 재사용할 패턴이다.

## 6. 추가 학습 리소스

| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| mHC | 이중 확률 혼합을 쓰는 다중 스트림 잔차 라우팅 | 라우팅 블록 |
| Sinkhorn | 행과 열을 반복 정규화 | f32, log 공간 |
| YaRN | RoPE 보간 스케일링 | #3215에서 재사용 |

관련: 이슈 #3217, PR #3215 (Qwen 3.5 YaRN), PR #3865 (다른 VLM의 parity 검증 방식).

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 28 |
| 추가 줄 | +2753 |
| 삭제 줄 | -90 |
| 추가 테스트 | `sensenova` 34개와 startup, sizing, detection 테스트 |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| 기능 | 1 | looped plan, mHC, 로더, 서버 경로 |
| 보안 | 1 | config 상한, 닫힌 형태의 레이어 수 계산 |
| 정확성 | 2 | visit 기준 snapshot 크기, prompt lookup 거부 |
| 문서 | 2 | `docs/supported-models.md`, `NOTICE` |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `54dae779a` | feat | SenseNova-Loop-9B 지원 추가 |
| `aeb80807e` | fix | 로드 전에 병렬, speculative 플래그 거부 |
| `77a10ec33` | fix | visit 기준 snapshot 크기, prompt lookup 거부 |
| `45c9d0d7f` | test | detection과 mlxcel arch 목록 |
| `e282ef66a` | fix | load와 sizing의 config 값 상한 |
| `ad99d1909` | docs | supported models 행에 config 한계 기재 |

## 8. 후속 조치

### 완료 필요
- [ ] 차단 항목 없음.

### 모니터링 필요
- 디코드 처리량: 2.7~4.0 tok/s는 조사하지 않았다. 편차가 GB10의 bimodal launch-bound 노이즈인지 56 visit 고유의 문제인지 알 수 없다.

### 향후 개선 사항
- 양자화(mlx-vlm 변환) arm: bf16만 실행했고 양자화된 라우터는 거부한다.
- 실제 left-padded 배치: 배치 검증은 left-padded가 아니라 길이가 같은 행으로 했다.
- 비디오 입력은 범위 밖이다.
- looped 경로의 디코드 프로파일링.

## 부록

### A. 테스트 결과

`cargo test --profile test-fast --features cuda -p mlxcel --lib`, `--test-threads=1`: `sensenova` 34, `qwen3_5` 62, `qwen35` 38, `llama_runtime` 61, `models::detection` 124, `models::registry` 23, `model_metadata` 8, `execution::kv_arch` 69, `execution::config_fields` 8, `execution::memory_estimate` 78, `snapshot_sizing` 28, `loading::vlm` 346, `batched_decode_coverage` 14, `loaded_model` 12, `webui::load_profile` 5, `muse_glimmer_startup` 8. 모두 통과. Clippy `-D warnings`, `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`도 깨끗하다. Sinkhorn 2x2와 4x4는 mlx-vlm과 1e-6 이내로 일치한다.

### B. 실제 체크포인트 검증

체크포인트 `sensenova/SenseNova-Loop-9B` (bf16, 19 GB), GB10 (sm_121), 기준 mlx-vlm `4a59281a`. mlx-vlm은 torch 없이 `auto_map` 원격 코드를 로드할 수 없어서, 기준은 shard를 심볼릭 링크하고 `auto_map`을 제거한 scratch 체크포인트 사본을 사용했다.

- **CLI 텍스트**: 18 토큰 prompt id 동일, greedy 토큰 128개 중 128개 일치 (thinking 켬).
- **CLI 이미지**: 보이는 답변이 96 토큰 상한까지 일치.
- **서버**: 이미지 응답(45 토큰, thinking 끔)이 mlx-vlm과 동일, `get_weather` tool call이 `finish_reason: tool_calls`로 파싱, 동시 요청 2개의 결과가 순차 실행과 같음.
- **거부**: `--draft-kind mtp`, `--draft-model`, `--draft-kind prompt-lookup`, `--image ... --draft-kind dflash`, `--tp-size 2`, `--pp-size 2`와 서버의 동등 옵션은 family 메시지와 함께 종료.

### C. mlx-vlm 대비 Teacher-forced trace

음성 arm은 체크포인트 scratch 사본이다. identity(`eval_count` 1, `counts` [1])와 no-YaRN(`rope_type` default, `factor`와 `original_max_position_embeddings` 제거). "결정적"은 top-2 logit 차이가 2.0 이상인 위치다.

이미지 arm, 128 위치, 동일한 277 토큰 prompt:

| mlx-vlm 대비 arm | top-1 불일치 | 결정적 | perplexity |
|---|---|---|---|
| 실제 config | 1 / 128 | 0 / 47 | -0.51% |
| identity plan | 35 / 128 | 1 / 47 | |
| no YaRN | 4 / 128 | 0 / 47 | +0.25% |

텍스트 arm, 8,192 위치, 최대 6,144 토큰 컨텍스트:

| mlx-vlm 대비 arm | top-1 불일치 | 결정적 | perplexity | 평균 abs dNLL |
|---|---|---|---|---|
| 실제 config | 413 / 8192 | 2 / 3298 | +0.41% | 0.0953 |
| identity plan | 2475 / 8192 | 182 / 3298 | +62.5% | 0.8334 |
| no YaRN | 514 / 8192 | 2 / 3298 | +0.89% | 0.1155 |

identity plan은 명확히 실패한다. no-YaRN arm은 결정적 위치 게이트를 실패하지 않는다. 이 컨텍스트 길이에서는 YaRN의 효과가 두 구현 사이의 bf16 차이와 비슷한 크기여서, trace 게이트만으로는 YaRN 경로가 실행되는지 증명할 수 없다. no-YaRN config로 mlx-vlm도 돌려 추가한 짝지은 2x2만 둘을 구분한다.

| mlxcel arm | mlx-vlm YaRN 대비 dNLL | mlx-vlm no-YaRN 대비 dNLL | YaRN / no-YaRN에 더 가까운 위치 |
|---|---|---|---|
| YaRN | 0.0953 | 0.1133 | 4746 / 3400 |
| no YaRN | 0.1155 | 0.0966 | 3393 / 4753 |

각 mlxcel arm은 같은 rope 설정의 mlx-vlm 실행에 더 가깝다 (동점이 아닌 8,146 위치의 부호 검정, 약 15 sigma). 실제 arm의 평균 abs dNLL은 컨텍스트 0의 0.060에서 6,144의 0.133으로 커지고, no-YaRN 짝도 같은 방식으로 커지므로(0.061에서 0.136) 이 증가는 YaRN 고유가 아니다. recurrent 및 attention 상태에 누적되는 일반적인 bf16 오차로 보이지만, 이 PR이 증명하지는 않는다.

### D. 참고 자료

mlx-vlm `4a59281a189a9c01ca8c4570436bbb8881829ff7`, `examples/logit_trace`, `scripts/mlx_vlm_image_logit_trace.py`, `scripts/compare_logit_traces.py`.
