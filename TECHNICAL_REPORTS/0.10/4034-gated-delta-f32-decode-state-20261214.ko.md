# PR #4034 - CUDA에서 gated-delta decode state를 float32로 유지

**작성일**: 2026-12-14
**리뷰어**: -
**상태**: 부분 완료 (작성 시점에 PR은 열려 있음; #3961 참조, position 746 항목 때문에 이슈는 열린 채로 유지; Metal과 ROCm은 실행하지 않음)
**언어**: Rust, C++ (MLX bridge), Markdown
**위험도**: Medium (이 step을 쓰는 모든 모델 계열에서 CUDA greedy decode 출력이 바뀜)

## 요약

fused 단일 토큰 gated-delta step은 CUDA에서 bf16 state를 반환했습니다. CUDA dtype overlay가 bf16과 float32의 조합을 bf16으로 처리하기 때문이며, 그 결과 decode step마다 long-memory head가 반올림되었습니다. 이 PR은 state나 gate가 float32이면 모든 operand를 float32로 cast하며, 두 compiled closure와 masked fallback에 모두 적용합니다. SenseNova-Loop-9B decode 형태 trace를 mlx-vlm 기준과 비교하면 top-1 diff는 182에서 109로, decided disagreement는 1 / 2577에서 0 / 2577로, perplexity 차이는 +0.818%에서 -0.011%로 줄었습니다. decode 처리량 변화는 null arm 범위 안입니다. #3961의 position 746 flip은 원인을 찾지 못했으므로 PR은 `Refs`를 쓰고 이슈는 열어 둡니다.

---

## 1. 문제 정의

### 1.1 배경

PR #3945는 `compute_g`가 softplus 항을 float32로 cast하도록 하여 CUDA chunked prefill의 SenseNova 이상치를 고쳤습니다. 그 리포트에는 두 항목이 남았고 #3961로 등록되었습니다: CUDA에서의 decode state dtype, 그리고 position 746의 새 bf16 trace 불일치입니다.

### 1.2 기존 문제점

- **CUDA의 bf16 decode state**: `gated_delta_step`은 `new_state`를 float32로 문서화하지만, fast path가 호출하는 `fused_gated_delta_decode_step`의 compiled closure는 float32 state를 bf16 `q`, `k`, `v`와 cast 없이 결합했습니다. upstream MLX는 bf16과 float32를 float32로 promote합니다. CUDA overlay(`overlays/cuda/mlx/dtype.cpp`)는 이를 bf16으로 처리하므로 반환 state가 bf16이었습니다. decay가 0.999 근처인 head는 bf16 한 단계(상대 2^-8)보다 작게 움직이므로 step마다 state가 반올림되었습니다.
- **실패하던 dtype 테스트**: `gated_delta_step_output_shape_and_dtype`와 `gated_delta_ops_single_token_output_shape`는 #3945 전후 모두 CUDA에서 state dtype assert로 실패했습니다. prefill trace로는 보이지 않습니다.
- **Position 746**: #3945 이후 bf16 trace가 chunk 1의 position 746에서 flip했습니다 (NLL 0.0003에서 2.53). 원인 불명입니다.

### 1.3 위험성

| 위험 | 영향 | 가능성 |
|------|------|--------|
| long-memory head의 decode state 반올림이 긴 생성에서 누적 | Medium | CUDA에서 높음 |
| float32 state로 decode 처리량 하락 | Medium | 낮음 (토큰당 42 MiB 추가, 측정상 잡음 범위) |
| 영향받는 모델 계열의 출력 변경 | Low | 확실 (CUDA greedy 출력이 바뀜) |

---

## 2. 기술적 검토 사항

### 2.1 성능 관점

SenseNova-Loop-9B의 gated-delta state 42개는 각각 32 x 128 x 128이므로, float32는 토큰당 state 읽기 42 MiB와 쓰기 42 MiB를 추가합니다. 토큰당 읽는 weight는 4-bit에서도 수 GB입니다.

decode 처리량 (`mlxcel-bench-decode`, 256 토큰, EOS 무시, temperature 0, `MLX_ENABLE_TF32=0`, GB10, 커널 7.0.0-1019-nvidia, 드라이버 580.178.04). arm은 old, null(old 바이너리를 다시 실행), new이며 라운드마다 순서를 돌렸습니다. 호스트에 부하가 있어(load 2~14) 단일 실행은 최대 30% 흩어집니다.

| 모델 | 라운드 | old 중앙값 (tok/s) | null 중앙값 | new 중앙값 | null vs old (paired 중앙값) | new vs old (paired 중앙값) |
|---|---|---|---|---|---|---|
| SenseNova-Loop-9B | 10 | 4.61 | 4.63 | 4.60 | +0.4% [-5.1, +31.9] | +0.3% [-25.1, +28.5] |
| SenseNova-Loop-9B-4bit | 10 | 6.71 | 6.98 | 6.89 | +1.0% [-11.2, +6.6] | +0.9% [-5.8, +9.4] |

두 모델 모두 new arm이 null arm의 흩어짐 안에 있으며, 이는 #3961의 채택 기준입니다.

### 2.2 호환성

- **Breaking change**: API는 없음. CUDA greedy decode 출력은 SenseNova Loop를 포함한 Qwen3.5, Qwen3Next, KimiLinear, KimiK3, BailingMoeV3, OlmoHybrid, Omoikane, Raon에서 바뀝니다. Qwen4-Exp는 이미 float32였습니다.
- **Metal**: 변화 없을 것으로 예상. MLX가 이미 bf16과 float32를 float32로 promote하며 같은 cast를 삽입합니다. float32 operand가 없으면 cast하지 않습니다. 실행하지 않았습니다.
- **ROCm**: 변화 없을 것으로 예상. ROCm 빌드에는 dtype overlay가 없어 upstream promotion이 이미 float32를 줍니다. 실행하지 않았습니다.

### 2.3 코드 품질 관점

- 새 테스트 `gated_delta_decode_steps_track_the_float32_state_recurrence` 1개. 기존 precision 테스트 파일은 prefill과 decode 테스트가 recurrence oracle과 relative L2 helper를 공유하도록 정리했습니다.
- 기술 부채: 감소. masked fallback과 fused 경로가 같은 state dtype을 반환합니다.

---

## 3. 기술적 선택과 그 이유

### 3.1 float32 decode state 채택

**컨텍스트:** #3961은 decode가 null arm의 흩어짐보다 더 느려지지 않으면 float32를 채택하도록 요구합니다.

| 선택지 | 장점 | 단점 |
|--------|------|------|
| CUDA에서 bf16 state 유지 | 출력 변화 없음, 추가 대역폭 없음 | step마다 long-memory head 반올림; 문서화된 계약 및 Metal과 dtype 불일치 |
| **선택: operand 중 하나라도 float32면 모두 float32로 cast** | upstream promotion과 일치; 정확한 cast; 기준에 더 가까움 | 토큰당 state 트래픽 42 MiB 추가; CUDA greedy 출력 변경 |

**선택 이유:** trace 지표가 개선되고 처리량은 null arm 범위 안에 있습니다.

**트레이드오프:** CUDA에서 9개 계열의 출력이 바뀝니다. 새 출력이 기준에 더 가까우므로 수용했습니다.

### 3.2 float32 operand가 있을 때만 cast

`gated_delta_step_operands`는 float32가 없으면 입력을 그대로 반환합니다. MLX promotion이 이미 float32를 주는 곳에서 추가되는 cast는 MLX가 삽입하는 것과 같으므로 Metal과 CPU 그래프는 바뀌지 않습니다.

---

## 4. 구현 상세

### 4.1 주요 코드 변경

**파일: `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.cpp`.** 새 helper `gated_delta_step_operands`가 operand 중 하나라도 float32면 전부 float32로 cast합니다. 두 compiled closure(scalar gate, per-dim gate)가 가장 먼저 이를 호출합니다.

**파일: `src/models/gated_delta.rs`.** `gated_delta_step`의 masked fallback도 `PreciseOperands`와 `to_float32(state)`로 같은 promotion을 하므로, 반환 state dtype이 mask 유무에 의존하지 않습니다. `gated_delta_step`과 `PreciseOperands`의 doc comment에 규칙을 적었습니다.

**파일: `src/models/gated_delta_gate_precision_tests.rs`.** decode recurrence 테스트와 공유 helper를 추가했습니다.

### 4.2 파일

| 파일 | 변경 |
|------|------|
| `src/lib/mlxcel-core/cpp/mlx_cxx_bridge.cpp` | operand promotion helper, 두 compiled closure에서 사용 |
| `src/models/gated_delta.rs` | masked fallback promotion, doc comment |
| `src/models/gated_delta_gate_precision_tests.rs` | 512 step decode 테스트, 공유 oracle helper |

---

## 5. 학습 포인트

### 5.1 overlay의 dtype 규칙은 promotion을 바꾼다

CUDA overlay의 bf16 + float32 규칙은 upstream MLX와 다릅니다. 암묵적 promotion에 기대어 carried state를 float32로 유지하는 코드는 Metal에서는 맞고 CUDA에서는 틀립니다. state를 만드는 지점에서 명시적으로 cast해야 합니다.

### 5.2 Position 746: 행을 담은 forward의 폭이 결정한다

scratch probe(커밋하지 않음)로 split 지점을 바꿔 가며, 지정한 폭의 context 조각 뒤에서 row 2794(chunk 1의 position 746)를 채점했습니다. 결과는 다음과 같습니다.

- 현재 main에서 `2048 4 8 6144` trace는 decided disagreement가 0 / 3294이고, 같은 2048 + 2048 split에서 해당 행의 NLL이 0.0038입니다. 즉 flip이 더 이상 재현되지 않습니다.
- split 2048, 2049, 2050, 1985, 2113, 513, 2753은 0.01 미만입니다. split 1025와 2561(해당 행이 마지막 토큰), 1537(trace 폭)은 4.9~7.2이며, mlx-vlm 자체의 4096 폭 단일 forward가 고르는 대안 토큰(1584, 1767, 2310, 19524, NLL 7.06)과 같은 토큰에 도달합니다.
- 통제된 쌍이 carried state를 배제합니다. split 1025는 뒤에 3071 토큰이 오면 0.0037, 1770 토큰이 오면 5.57입니다. split 2561은 0.0004 대 4.87입니다. 각 쌍에서 첫 조각은 동일하므로, 행을 담은 forward의 폭이 결과를 결정합니다.
- visit별 마지막 행 hidden state, split 대 단일 forward: 상대 L2는 visit 0~9에서 6e-4에서 3e-2로 커지고, visit 10(layer 10, gated-delta layer)에서 0.57~0.67로 뛰며, flip하지 않는 split도 마찬가지입니다. flip하지 않는 split은 다시 수렴하고(visit 24에서 0.07), flip하는 split은 1.2 근처에서 끝납니다. #3945의 probe에서도 mlx-vlm의 단일 실행과 split 실행이 같은 visit에서 갈라졌습니다.

하지 않은 것: visit 10에서 차이를 증폭하는 op는 특정하지 못했고, `eeeadb5bf`와 main 사이에서 행을 원래대로 돌린 커밋은 bisect하지 않았습니다. 그 구간에서 #3890이 CUDA SDPA prefill을 바꿨습니다.

---

## 6. 추가 학습 리소스

### 핵심 키워드

| 키워드 | 설명 | 이 PR과의 관련 |
|--------|------|----------------|
| gated-delta step | 단일 토큰 recurrence `state = state * g + k * delta` | 이 PR이 state dtype을 고치는 연산 |
| dtype overlay | `overlays/cuda/mlx/dtype.cpp`의 promotion 규칙 | bf16 state의 원인 |
| null arm | A/B에서 old 바이너리를 다시 실행한 arm | 처리량 주장의 잡음 하한을 정함 |

### 관련 PR/이슈

- PR #3945: chunked prefill의 float32 gate; 리포트 1.3, 2.3, 8절이 이 후속 항목을 나열합니다.
- 이슈 #3961: 이 작업; position 746과 Metal 때문에 열려 있습니다.
- PR #3890: 행이 이동한 구간에서 CUDA SDPA prefill을 변경했습니다.

---

## 7. 변경 요약

### 통계

| 항목 | 값 |
|------|-----|
| 변경 파일 | 3 |
| 추가 라인 | +233 |
| 삭제 라인 | -50 |
| 추가 테스트 | 1 (decode recurrence), prefill 테스트는 정리 |

### 카테고리별 변경

| 카테고리 | 개수 | 요약 |
|----------|------|------|
| 버그 수정 | 2 | fused closure와 masked fallback이 float32 state 유지 |
| 테스트 | 1 | 512 step decode recurrence 테스트 |

### 관련 커밋

| 해시 | 유형 | 메시지 |
|------|------|--------|
| `595508eab` | fix | keep the gated-delta decode state float32 on CUDA |

---

## 8. 후속 조치

### 완료 필요

- [ ] position 746의 원인 규명: visit 10에서 증폭하는 op를 특정하고 행을 이동시킨 커밋을 bisect (#3961).
- [ ] Metal을 실행해 출력이 변하지 않음을 확인.
- [ ] ROCm을 실행해 그래프가 변하지 않음을 확인.

### 모니터링 필요

- 영향받는 9개 계열의 CUDA greedy 출력이 이 PR 이전과 달라집니다. 고정해 둔 기대 출력이 있으면 갱신해야 합니다.

---

## Verification

GB10에서 실행 (CUDA, `--include-ignored --test-threads=1`).

**Decode 형태 trace.** P = 2048, 4096, 6144에 대해 `MLXCEL_TRACE_BATCH_ROWS=1 logit_trace MODEL corpus 2048 1 8 P`. row 2048~8191에 걸친 폭 1 decode step 6144개를 #3945의 mlx-vlm `4a59281a` bf16 기준(corpus `fdca3e58d`)과 비교했고, `MLX_ENABLE_TF32=0`입니다.

| Arm | Top-1 diff | Decided (gap >= 2) | Perplexity 차이 | 평균 abs dNLL |
|---|---|---|---|---|
| bf16 state (이전) | 182 / 6144 | 1 / 2577 (row 5585: NLL 11.4 대 0.0) | +0.818% | 0.061 |
| f32 state (이후) | 109 / 6144 | 0 / 2577 | -0.011% | 0.029 |

prefill trace(`2048 4 8 6144`)는 전후 byte 단위로 동일합니다.

**새 테스트.** `gated_delta_decode_steps_track_the_float32_state_recurrence`는 long-memory head로 512 decode step을 돌려 f64 recurrence와 비교합니다. state relative L2는 기존 코드에서 3.49e-2(1e-2 기준 실패), 새 코드에서 3.0e-3입니다.

**기존 테스트.** `gated_delta_step_output_shape_and_dtype`와 `gated_delta_ops_single_token_output_shape`는 기존 코드에서 실패하고 지금은 통과합니다.

**Gate 필터** (각각 따로 실행): gated_delta 37, sensenova 37, qwen3_next 26, kimi_linear 25, olmo_hybrid 16, bailing_moe_v3 25, raon 75, omoikane 12, qwen4_exp::parity 22, recurrent_batch 3, prompt_cache::hybrid_ssm 23, prompt_cache::state_snapshot 21 통과. qwen3_5는 95개 중 94개, kimi_k3는 121개 중 120개 통과. 두 실패는 기존 바이너리에서도 같게 실패합니다: `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix`(#3945 리포트에도 기록됨)와 `kimi_k3_tower_real_weights`(이 호스트에 체크포인트 없음).

**정적 검사.** clippy `-D warnings`(lib와 tests), `cargo fmt --check`, `check_used_by.py`, `check_cross_repo_refs.py` 통과. `check_env_var_docs.py`는 `MLXCEL_KV_SCATTER_FP8_ENCODE`와 `MLXCEL_SDPA`에서 실패하는데, 둘 다 이미 main에 있고 이 diff 밖입니다.

Metal과 ROCm은 실행하지 않았습니다.

### Orchestrator gate

GB10 오케스트레이터 게이트 (819bc1947, main 병합 후), `MLX_ENABLE_TF32=0`, `--include-ignored --test-threads=1`: CI 스크립트와 `cargo fmt --check` 통과, clippy 경고 없음. gated_delta 37, sensenova 37, qwen3_next 26, kimi_linear 25, olmo_hybrid 16, bailing_moe_v3 25, recurrent_batch 3, prompt_cache::hybrid_ssm 23, prompt_cache::state_snapshot 21 통과. qwen3_5는 100/101, kimi_k3는 120/121이다. 실패는 `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix` (이전 바이너리에서도 같은 방식으로 실패, #3945 보고서에 기록됨)와 `kimi_k3_tower_real_weights` (이 호스트에 체크포인트 없음)이다.

---

## 부록

### C. 참고 자료

- `TECHNICAL_REPORTS/0.10/3945-gated-delta-float32-gate-20261213.en.md`, 1.3, 2.3, 8절
- `src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`
