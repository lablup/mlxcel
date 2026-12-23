# 기술 보고서: PR #3945 - CUDA에서 gated-delta decay gate를 float32로 유지

**작성일**: 2026-12-13
**상태**: 후속 조치 필요 (작성 시점에 열려 있음; #3931을 닫음; GB10 sm_121에서만 측정; Metal은 실행하지 않음; bf16 trace에서 chunk 1, position 746에 새로 생긴 불일치 하나는 원인 미상; CUDA single-token decode는 여전히 gated-delta state를 bf16으로 유지)
**언어**: Rust
**위험도**: 중간 (모든 `compute_g` 호출자의 CUDA 수치와 그에 따른 greedy 출력이 바뀐다: Qwen3Next, SenseNova Loop를 포함한 Qwen3.5, KimiLinear, lower bound 없는 KimiK3, OlmoHybrid)

## 요약

PR #3906은 `SenseNova-Loop-9B-4bit`의 teacher-forced text trace에 outlier 하나를 남겼다. chunk 3, position 853(0부터 세는 chunk, 절대 row 6997)에서 mlxcel의 log-likelihood가 mlx-vlm과 6.5 nat 차이가 났다. 원인은 `compute_g`(`src/models/gated_delta.rs`)에 있다. 이 함수는 gated-delta decay gate를 float32 `exp(A_log)`와 bf16 `a + dt_bias`의 softplus를 곱해 만든다. upstream MLX는 이 곱을 float32로 승격한다. mlxcel의 CUDA dtype overlay(`src/lib/mlxcelverse/overlays/cuda/mlx/dtype.cpp`)는 bf16과 f32의 연산 결과를 bf16으로 정하므로, CUDA에서는 chunked prefill이 bf16 gate를 받았다. 1 근처에서 bf16의 간격은 2^-8이므로 약 0.999인 장기 기억 decay가 정확히 1.0으로 반올림되어 해당 head가 감쇠를 멈추고, 오차가 recurrence를 따라 누적된다. 수정은 곱셈 전에 softplus 항을 float32로 cast하고, 이미 Qwen4-Exp에서만 같은 일을 하던 중복 함수 `compute_g_float32`를 `compute_g`에 합친다. GB10에서 4-bit trace의 decided disagreement는 3/3231에서 0/3231로(row 6997 NLL 6.55에서 0.042로), bf16 trace는 2/3294에서 1/3294로(perplexity 차이 +0.62%에서 +0.12%로) 줄었고, 둘 다 #3866 baseline 안에 있다. 새 테스트 두 개가 float32 gate dtype과 f64 recurrence 대비 512-token prefill을 고정하며, 둘 다 이전 코드에서 실패한다.

---

## 1. 문제 정의

### 1.1 배경
Qwen3.5 계열(SenseNova Loop 포함), Qwen3Next, KimiLinear, KimiK3, OlmoHybrid, Qwen4-Exp는 gated-delta linear attention을 쓴다. 각 token은 delta-rule update 전에 head별 state를 `g = exp(-exp(A_log) * softplus(a + dt_bias))`만큼 감쇠한다. 장기 기억 head는 `g`가 1에 가까우므로, 1 근처에서 gate의 정밀도가 그 head가 얼마나 빨리 잊는지를 결정한다. CUDA에서 chunked prefill은 scan이 float32인 ops 경로로 돌기 때문에, decay에 bf16 반올림이 들어오는 지점은 gate의 dtype뿐이다.

CUDA 빌드는 bf16과 f32의 연산을 bf16으로 승격하는 dtype overlay를 갖고 있다(이슈 #2087/#2093). 그 계약은 float32가 필요한 코드가 명시적으로 cast한다는 것이다. `compute_g`는 대신 암묵적 승격에 기댔다.

### 1.2 기존 문제점
- PR #3906(#3899)은 4-bit text arm에서 decided disagreement(top-2 gap >= 2.0) 3/3231을 보고했다. 둘은 근소한 차이였고, 세 번째인 chunk 3 position 853에서는 target `lm`(`` `bench_mlx `` 뒤)의 점수가 mlx-vlm보다 6.5 nat 나빴다. 같은 token은 다른 15개 위치에서 정상 점수였다.
- #3866의 bf16 실행은 2/3298이었고 이 row를 보이지 않았다.
- 이슈 #2739가 Qwen4-Exp에서 같은 승격 문제를 찾았지만 `compute_g_float32`를 추가해 그 모델만 고쳤다. 나머지 호출자는 CUDA에서 bf16 gate를 계속 썼다.

### 1.3 위험성
| 위험 | 심각도 | 설명 |
|------|--------|------|
| CUDA greedy 출력 변경 | 중간 | Qwen4-Exp를 뺀 모든 `compute_g` 호출자가 CUDA에서 다른 gate를 받는다; 출력은 float32 reference에 가까워지지만 이전과 byte 단위로 같지 않다 |
| Metal 동작 | 낮음 | Metal에서는 MLX가 이미 같은 cast를 넣으므로 graph가 바뀌지 않을 것으로 예상; 실행하지 않음 |
| 새 bf16 trace 불일치 | 낮음 | reference 자체가 불안정한 chunk 1 position 746이 bf16 trace에서 뒤집힘; 원인 미상 |
| decode 경로 | 중간 (기존 문제) | CUDA single-token decode는 같은 overlay 때문에 gated-delta state를 bf16으로 유지; 이 PR에서 다루지 않음 |

---

## 2. 기술 리뷰

### 2.1 위치 특정
이슈의 재현 조건(GB10, `--profile test-fast --features cuda`, `MLX_ENABLE_TF32=0`, mlx-vlm `4a59281a`, `fdca3e58d` 시점의 corpus `docs/benchmarks.md`, `logit_trace ... 2048 4 8 6144`)으로 후보를 하나씩 제거했다.

| 질문 | 근거 | 결론 |
|------|------|------|
| "chunk 3"은 0부터인가 1부터인가? | TSV | 0부터, 절대 row 6997 |
| 양자화 문제인가 모델 코드 문제인가? | bf16 checkpoint의 해당 row NLL 0.00004 | 4-bit arm에서만 나타남 |
| chunk 분할이나 state 전달인가? | 8192 폭 단일 mlxcel forward: NLL 7.38 | chunk 경계 문제 아님 |
| 양자화 kernel인가? | 4-bit weight를 역양자화한 dense 복사본: 3.97; 같은 weight의 float32 mlx-vlm: 0.025 | qmm kernel 문제 아님; 역양자화된 weight가 이 row를 bf16에 민감하게 만든다 |
| 어느 op인가? | layer 0-2의 각 op에 mlxcel 자신의 입력을 넣어 mlx-vlm bf16과 비교 | gated-delta core만 벗어남: float32 gate 대비 relative L2 4.4%, 11.6%, 13.2%, mlx-vlm bf16은 0.2% |
| gate가 전부인가? | mlx-vlm 안에서 gate를 bf16으로 반올림 | mlxcel의 core 출력을 0.05-0.12% 안에서 재현 |

float32 mlx-vlm reference와 비교하면 mlx-vlm bf16 자체도 visit 40까지 0.2-5%, visit 48-55에서 21-30% 벗어나므로, 이 row는 reference에서도 취약하다. 수정 전 mlxcel은 visit 0에서 mlx-vlm bf16 거리의 1.6배, visit 1에서 2.6배, stack 중간에서 6-12배였고, 수정 후에는 mlx-vlm bf16과 같은 수준이다. 4-bit arm만 뒤집히고 bf16 arm은 뒤집히지 않았는데, 이는 역양자화된 weight가 이 row를 결정 경계에 더 가깝게 둔다는 해석과 맞는다.

### 2.2 1 근처의 bf16이 실패 지점인 이유
bf16의 significand는 8비트라서 `[0.5, 1)`에서 간격이 2^-8(약 0.0039)이고, 1에서 반 간격 이내의 값은 1.0으로 반올림된다. `exp(A_log) * softplus(...)`가 약 0.001인 head는 `g`가 약 0.999이고, 이는 1.0이 된다. 그 head의 state는 전혀 감쇠하지 않고, context 길이에 따라 오차가 row마다 쌓인다. 감쇠가 1보다 충분히 작은 일반 head는 상대 정밀도만 잃어 가깝게 유지된다. 그래서 오차가 긴 context와 뒤쪽 row에 몰린다.

### 2.3 Trace 결과
GB10, `MLX_ENABLE_TF32=0`, mlx-vlm `4a59281a`, `fdca3e58d` 시점의 corpus, `2048 4 8 6144`:

| Arm | Decided | Top-1 차이 | Perplexity 차이 | 평균 abs dNLL | Row 6997 NLL |
|-----|---------|------------|-----------------|---------------|--------------|
| 4-bit 수정 전 | 3 / 3231 | 487 | -0.16% | 0.113 | 6.55 |
| 4-bit 수정 후 | 0 / 3231 | 168 | -0.12% | 0.036 | 0.042 |
| bf16 수정 전 | 2 / 3294 | 418 | +0.62% | 0.097 | 0.00004 |
| bf16 수정 후 | 1 / 3294 | 143 | +0.12% | 0.032 | 0.00003 |

#3866 bf16 baseline은 2 / 3298, +0.41%, 0.0953이었고 두 arm 모두 그 안에 있다. top-1 차이가 두 arm에서 약 3분의 2씩 줄었는데, 이는 한 row만 고친 것이 아니라 전반적인 반올림 오차를 없앤 것과 맞는다.

bf16 decided disagreement 하나가 새로 생겼다: chunk 1, position 746(NLL 수정 전 0.0003, 수정 후 2.53, reference gap 7.9). 이 위치에서는 reference가 불안정하다: mlx-vlm bf16은 4096 폭 단일 forward에서 7.06, 8192 폭에서 0.003이고, float32는 0.005다. 4096 폭 단일 mlxcel forward는 0.002이므로 뒤집힘은 mlxcel의 2048 + 2048 분할에서만 나타난다. mlx-vlm 자체의 분할 실행은 0.005이므로 이 row는 해명되지 않았고 후속 조치에 올린다.

### 2.4 호환성 및 의존성
- CUDA에서 영향 받음: Qwen3Next, Qwen3.5(SenseNova Loop 포함), KimiLinear, lower bound 없는 KimiK3, OlmoHybrid(뒤의 둘은 `lower_bound = None`인 `compute_g_lower_bounded`를 거침).
- Qwen4-Exp: `compute_g_float32`의 본문이 새 `compute_g`와 같으므로 변화 없음.
- Metal: MLX가 이미 곱을 float32로 승격하므로 변화 없을 것으로 예상; 실행하지 않음. Metal gated-delta kernel은 설계상 gate를 activation dtype으로 저장하며, 이 PR은 그것을 건드리지 않는다.
- API, 설정, 환경 변수 변경 없음.

### 2.5 코드 품질
- 수정은 softplus 항에 대한 `astype` 하나와 중복 함수 제거뿐이어서, 모든 policy가 하나의 gate 구현을 쓴다.
- `compute_g`의 doc comment는 cast가 왜 필요한지 설명하고, overlay 파일과 #2087/#2093 계약을 명시하며, 모든 호출자를 나열한다(두 번째 commit이 `check_used_by.py`가 추적하는 OlmoHybrid를 추가).
- 새 테스트 둘 다 다른 device 경로가 아니라 host 측 f64 연산과 비교하므로, 같은 반올림을 공유해서 통과할 수 없다.

---

## 3. 기술적 선택과 그 이유

### 3.1 overlay를 바꾸지 않고 `compute_g`에서 명시적으로 cast
**맥락:** overlay는 CUDA에서 bf16과 f32를 의도적으로 bf16으로 승격하고, #2087/#2093 계약은 float32가 필요한 코드에 책임을 둔다.

**검토한 대안:**
1. 이 op 종류에 대한 overlay 규칙을 되돌린다.
   - 장점: 모든 곳에서 upstream 승격과 일치.
   - 단점: CUDA의 모든 mixed-dtype op가 바뀌어 이 버그의 범위를 크게 넘는다.
2. `compute_g`에서 softplus 항을 cast한다(선택).
   - 장점: 한 줄이고 정확하며 Metal에서 MLX가 하는 것과 같다.
   - 단점: 다른 mixed-dtype 지점에 같은 문제가 숨어 있을 수 있다(decode 후속 조치 참고).

**이유:** 기존 계약을 따르고 수치 변화를 gate로 한정한다.

### 3.2 `compute_g_float32`를 `compute_g`에 합침
**맥락:** #2739가 Qwen4-Exp를 위해 `compute_g_float32`를 추가하고 나머지는 이전 본문에 두었기 때문에, CUDA에서 두 함수가 같은 양을 다른 dtype으로 계산했다.

**이유:** `compute_g`에 cast가 들어가면 두 본문이 같아진다. 하나로 두면 다를 이유가 없던 모델별 선택이 사라지고 Qwen4-Exp는 bit 단위로 유지된다.

**트레이드오프:** 다섯 계열의 CUDA 출력이 하나씩 opt-in하는 대신 한 PR에서 바뀐다.

### 3.3 device 경로가 아니라 f64 recurrence와 비교
**맥락:** device 대 device 비교는 overlay의 반올림을 공유할 수 있다.

**이유:** prefill 테스트는 입력을 device에서 bf16으로 반올림하고, 반올림된 값을 읽어 와 f64로 순차 delta rule을 돌린다. 장기 기억 head(decay 약 0.999)와 일반 head 하나로, 이전 gate는 oracle에서 relative L2 3.25e-2, 새 gate는 3.6e-3(bf16 출력 반올림)이며, 기준은 1e-2다. Metal kernel이 있는 환경에서는 테스트가 바로 반환하는데, 그 kernel은 설계상 gate를 activation dtype으로 저장하기 때문이다.

---

## 4. 구현 상세

### 4.1 아키텍처 변경

```
[Before]
compute_g:          sp = softplus(a + dt_bias)            # bf16
                    g  = exp(-exp(f32(A_log)) * sp)       # CUDA에서 bf16 (overlay), Metal에서 f32
compute_g_float32:  f32(sp)로 같은 계산                     # Qwen4-Exp 전용

[After]
compute_g:          sp = f32(softplus(a + dt_bias))
                    g  = exp(-exp(f32(A_log)) * sp)       # 모든 backend에서 f32
gated_delta_update_precise -> compute_g
```

### 4.2 주요 코드 변경

| 파일 | 변경 |
|------|------|
| `src/models/gated_delta.rs` | `compute_g`가 softplus 항을 float32로 cast; `compute_g_float32` 제거, `gated_delta_update_precise`가 `compute_g` 호출; doc comment에 overlay와 2^-8 간격 설명, OlmoHybrid를 호출자로 추가; 새 테스트 모듈 등록 |
| `src/models/gated_delta_gate_precision_tests.rs` (신규) | `compute_g_keeps_a_float32_gate_for_bf16_activations`(dtype 확인과 f64 oracle 대비 2e-6 이내 값 확인), `gated_delta_prefill_tracks_the_float32_gate_recurrence`(512 token, head 2개, relative L2 기준 1e-2) |

### 4.3 데이터 모델 변경
없음.

---

## 5. 학습 포인트

### 5.1 로컬 dtype overlay는 암묵적 승격을 버그 유형으로 만든다
**개념:** 빌드가 승격 표를 바꾸면, upstream 승격에 기댄 코드는 그 빌드에서만 조용히 틀린다.

**이 PR에서의 적용:** `compute_g`는 Metal과 Python reference 기준으로는 맞고 CUDA에서는 틀렸다. 같은 문제가 한 모델(#2739)에서 발견되어 고쳐졌지만 공유 함수는 점검되지 않았다. CUDA에서 float32가 필요한 mixed-dtype 곱은 모두 명시적으로 cast해야 한다.

### 5.2 1 근처의 정밀도가 평균 정밀도보다 중요하다
**개념:** 수천 번 곱해지는 감쇠에서는 1 근처의 절대 간격이 실효 기억 길이를 정한다.

**이 PR에서의 적용:** 1 근처 bf16의 2^-8 간격이 0.999 감쇠를 감쇠 없음으로 바꾼다. gate의 평균 상대 오차는 작아 보이지만, 장기 기억 head에서 누적된 효과는 core 출력에서 4-13%다.

### 5.3 제거법으로 위치를 찾고, reference에서 버그를 재현한다
**개념:** 의심 원인을 reference에 주입해 증상이 재현되면 원인이 확인된다.

**이 PR에서의 적용:** 각 후보(chunk 분할, 양자화 kernel, op별 비교)를 측정 하나로 제거했고, mlx-vlm 안에서 gate를 bf16으로 반올림하자 mlxcel의 core 출력이 0.12% 안에서 재현되어, 상관관계가 아니라 gate가 원인임을 묶었다.

---

## 6. 추가 학습

### 주요 용어
| 키워드 | 설명 | 관련성 |
|--------|------|--------|
| `compute_g` | gated-delta decay gate `exp(-exp(A_log) * softplus(a + dt_bias))` | 수정된 함수 |
| CUDA dtype overlay | `overlays/cuda/mlx/dtype.cpp`: bf16과 f32는 bf16 | bf16 gate의 원인 |
| Decided disagreement | top-1이 다르고 top-2 gap이 2.0 이상인 trace row | #3866의 수용 지표 |
| `gated_delta_update_precise` | Qwen4-Exp의 precise policy | 이제 `compute_g` 사용 |
| `MLX_ENABLE_TF32=0` | TF32 matmul 비활성화 | trace 비교에 필요 |

### 관련 PR/이슈
- 이슈 #3931: 이 작업.
- PR #3906(#3899): outlier를 보고한 SenseNova Loop 양자화 검증.
- 이슈 #3866: bf16 SenseNova Loop trace baseline.
- 이슈 #2087/#2093: CUDA dtype overlay와 명시적 cast 계약.
- 이슈 #2739: Qwen4-Exp에서만 고친 같은 승격 문제.

---

## 7. 변경 요약

### 통계
| 항목 | 값 |
|------|-----|
| 변경 파일 | 2 |
| 추가 라인 | +189 |
| 삭제 라인 | -28 |
| 추가 테스트 | 2 (`compute_g_keeps_a_float32_gate_for_bf16_activations`, `gated_delta_prefill_tracks_the_float32_gate_recurrence`) |

### 카테고리별 변경

| 카테고리 | 수 | 요약 |
|----------|----|------|
| 버그 수정 | 1 | CUDA에서 float32 decay gate |
| 리팩터링 | 1 | `compute_g_float32`를 `compute_g`에 합침 |
| 테스트 | 2 | gate dtype과 값; f64 recurrence 대비 prefill |
| 문서 | 1 | `compute_g` doc comment와 호출자 목록 |

### 관련 커밋
| 해시 | 타입 | 메시지 |
|------|------|--------|
| `c2c9ad2b5` | fix | keep the gated-delta decay gate float32 on CUDA |
| `c2e113edf` | update | list OlmoHybrid as a compute_g caller |

브랜치에는 main merge(`fe7942c64`)도 있으며 여기서는 다루지 않는다.

---

## 8. 후속 조치

### 필수
- [ ] CUDA single-token decode는 같은 overlay 때문에 gated-delta state를 bf16으로 유지한다; 그래서 `gated_delta_step_output_shape_and_dtype`와 `gated_delta_ops_single_token_output_shape`가 이 PR 전후 모두 CUDA에서 실패한다. prefill trace로는 보이지 않는다.
- [ ] mlxcel의 2048 + 2048 분할에서 chunk 1, position 746에 새로 생긴 bf16 불일치를 해명한다(mlx-vlm의 분할 실행은 0.005).
- [ ] Metal에서 trace와 새 테스트를 실행해 graph가 바뀌지 않았음을 확인한다.

### 모니터링 필요
- Qwen3Next, Qwen3.5, SenseNova Loop, KimiLinear, KimiK3, OlmoHybrid의 CUDA greedy 출력이 바뀐다; 이 PR 이전에 기록한 golden 출력이나 byte 단위 비교는 갱신이 필요하다.

### 향후 개선
- CUDA 경로에서 암묵적 승격에 기대는 다른 bf16/f32 혼합 곱을 점검한다.
- 영향 받는 계열의 prefill throughput을 측정한다; 추가 cast의 영향은 작을 것으로 보지만 측정하지 않았다.

---

## 부록

### A. 테스트 결과
- PR 본문 기준, GB10에서 `--include-ignored --test-threads=1`: 새 `gate_precision` 테스트 2개는 이전 `compute_g`에서 실패하고(gate dtype bf16; prefill 3.25e-2) 수정 후 통과한다(3.6e-3). `models::gated_delta` 26/28, `models::qwen3_5` 79/80, 그리고 `kimi_k3` 36, `sensenova` 36, `qwen3_next` 20, `kimi_linear` 23, `qwen4_exp::parity` 22, `olmo_hybrid` 15, `bailing_moe_v3` 24, `raon` 65 전부 통과. 세 실패(`gated_delta_step_output_shape_and_dtype`, `gated_delta_ops_single_token_output_shape`, `long_probe_draw_sees_the_verify_rope_hazard_and_passes_with_the_fix`)는 이전 코드에서도 똑같이 재현된다.
- `SenseNova-Loop-9B-4bit`의 `mlxcel-server`(thinking off, temperature 0): 이미지와 텍스트 응답 정상; 동시 요청 두 개가 같은 요청을 순차 실행한 결과와 동일.
- clippy `-D warnings`(lib, tests), `cargo fmt --check`, `check_used_by.py`, `check_env_var_docs.py`, `check_cross_repo_refs.py` 통과.
- Orchestrator gate: fe7942c64에서 통과 (main 병합 head, GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` 경고 없음, 필터 gate_precision 2, gated_delta 20, qwen3_5 62, qwen3_next 26, kimi_linear 25, kimi_k3 120, sensenova 36, qwen4_exp 284, olmo_hybrid 16, bailing_moe_v3 25, raon 75 통과 (합계 691), 0 실패, 36 무시 (`--include-ignored`에서 실패하는 무시 테스트 3개는 구현자 확인 기준 변경 전에도 같은 방식으로 실패), contract 검사와 `cargo fmt --check` 통과

### B. 성능 벤치마크
측정하지 않음. 변경은 gated-delta layer 호출마다 elementwise cast 하나를 추가한다.

### C. 참고 자료
- 이슈 #3931, #3945의 PR 본문, #3906 리포트(`TECHNICAL_REPORTS/0.10/3906-sensenova-loop-quantized-batched-validation-20261213.en.md`).
