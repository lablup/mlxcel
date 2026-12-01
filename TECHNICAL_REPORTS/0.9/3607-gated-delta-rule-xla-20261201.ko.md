# PR #3607: OpenXLA 백엔드용 gated delta-rule primitive와 HF fp32 게이트

**작성일**: 2026-12-01
**리뷰어**: -
**상태**: PR open (closes #3352, epic #564). IREE `local-task`(GB10 호스트의 llvm-cpu)와 `hip`(gfx1151)에서 검증. 어떤 모델 그래프에서도 도달 불가: 모델 연결은 #3353과 #3354.
**언어**: Rust, Python, Bash
**위험도**: Low

## 요약

Qwen3-Next / Qwen3.5(GatedDeltaNet)와 Kimi-Linear(KDA)는 `emitter/ssm.rs`가 구현한 selective scan 대신 행렬값 delta-rule 상태를 사용하는데, OpenXLA emitter에는 이 recurrence를 표현할 방법이 없었다. 이 PR은 그 primitive를 `emitter/delta.rs`와 `emitter/delta_chunk.rs`로 추가한다. HF `torch_recurrent_gated_delta_rule`을 따르는 decode 1스텝과 HF `torch_chunk_gated_delta_rule`을 따르는 chunk 64 prefill이며, 둘 다 f32이고 scalar와 per-channel 두 gate 모드를 가진다.

prefill의 `(I + T)[Wv | R]` 삼각 시스템은 chunk와 head에 대해 벡터화된 고정 64스텝 forward substitution으로 푼다. 따라서 substitution 비용은 프롬프트 길이에 따라 늘지 않는다. 프롬프트 길이는 chunk마다 22-op짜리 inter-chunk scan 한 스텝만 더한다. capacity 256에서 StableHLO 597 op / dispatch 115, 4096에서 1917 / 475(scalar gate)다. 11개 gate 케이스가 두 디바이스 모두에서 `5e-5` 허용 오차의 fp32 레퍼런스와 통과하고, 최악 max-abs는 `9.54e-7`(hip, per-channel full prefill)이다.

계획을 바꾸는 측정값은 4096에서의 per-channel transient다. scalar의 15.3 MiB에 대해 107.2 MiB이고, 전부 `[chunks, Hv, 64, 64, Dk]` ratio 텐서다. PR은 이 수치를 근거로 per-channel chunk 형태를 실제 `Dk`로 연결하기 전에 재검토해야 한다고 기록한다.

## 1. 문제 정의

### 1.1 배경

Epic #564는 SSM, 하이브리드, recurrent 계열을 OpenXLA/IREE 백엔드로 가져온다. #3360과 후속 작업이 Mamba2 mixer와 chunked SSD scan을 증명해 상태공간 계열은 덮였다. delta-rule 계열은 다른 recurrence다.

```
S_t = exp(g_t) * S_{t-1}          # decay, head당 scalar 또는 key channel당
kv  = k_t^T S_t                   # key로 읽기
d   = (v_t - kv) * beta_t         # value로 보정
S_t = S_t + k_t outer d           # rank-one 업데이트
o_t = q_t^T S_t                   # query로 읽기
```

`S`는 head당 `[Hv, Dk, Dv]` 행렬이고 feature별 벡터가 아니다. "delta"는 행렬에 대한 rank-one 보정이며 chunk 형태는 삼각 solve를 요구하므로, Mamba2 scan은 어떤 계층에서도 재사용할 수 없다.

### 1.2 기존 문제점

- **행렬값 recurrent primitive가 없다.** `emitter/ssm.rs`의 `selective_scan_step` / `selective_scan_prefill`은 `[T, H, P, N]`에 대한 연산이고, delta rule에 필요한 `Dk`/`Dv` 축 수축이 없다.
- **삼각 solve가 없다.** builder에는 `while` op이 없다. chunked delta rule은 unit lower triangular `T`에 대해 `(I + T) X = B`를 풀어야 하고, builder가 표현할 수 있는 형태는 unroll뿐이다.
- **이슈 자신이 연 위험.** #3352는 "레이어당 unrolled 64-step substitution의 그래프 크기; 4096에서 측정"을 이 형태를 채택할 수 없게 만들 수 있는 항목으로 지목하고, primitive를 확정하기 전에 측정을 요구했다.
- **수치 레퍼런스 문제.** per-channel KDA에는 Transformers에 chunk 레퍼런스가 없으므로, 이 모드의 gate는 HF에만 의존할 수 없다.

### 1.3 위험성

| 위험 | 영향 | 발생 가능성 |
|------|------|------------|
| delta-rule 계열(Qwen3-Next, Qwen3.5, Kimi-Linear)이 OpenXLA 백엔드에서 실행 불가 | High | 확실 |
| #3353 / #3354의 모델 연결이 자체 recurrence를 만들어 HF와 어긋남 | High | primitive가 게이트 없이 도입되면 High |
| 64스텝 unroll이 전체 모델 그래프에 들어간 뒤에야 너무 크다는 것이 드러남 | High | Medium |
| 실제 `Dk`에서 per-channel 메모리가 폭증 | Medium | Medium(현재 측정됨, 5절) |

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/lib/mlxcel-xla/src/emitter/delta.rs` (신규) | `DeltaGate {Scalar, PerChannel}`, `validate`가 있는 `DeltaConfig`, `DELTA_DEFAULT_CHUNK = 64`, `delta_step`, `delta_prefill` |
| `src/lib/mlxcel-xla/src/emitter/delta_chunk.rs` (신규) | chunk 레이아웃 헬퍼(`into_chunks`, `into_chunks_gate`, `mask_rows`, `pad_rows`, `slice_last`, `squeeze_chunk`), `scalar_ratio`, `per_channel_ratio`, `solve_chunk_system` |
| `src/lib/mlxcel-xla/src/emitter/delta_tests.rs` (신규) | emit 수준 테스트 6개: config 검증, gate/state shape, 선택적 L2 norm, op 증가, 부분 마지막 chunk, emit 거부 |
| `src/lib/mlxcel-xla/src/emitter/model.rs` | `emit_delta_probe`, `emit_delta_probe_with`, `delta_probe_arg` |
| `src/lib/mlxcel-xla/src/emitter/mod.rs` | 모듈 연결, 재export, `#[ignore]` 처리된 `dump_delta_probe_for_execution_check` |
| `src/lib/mlxcel-xla/src/delta_probe.rs` (신규) | `DeltaProbeSpec`, `DeltaProbeInputs` / `Outputs`, 보조 IREE ABI 위의 `run_delta_probe`, 테스트 2개 |
| `src/lib/mlxcel-xla/src/lib.rs`, `cache_dir.rs` | probe 공개 export, `XlaCache::DeltaProbe`(`delta-probe`) |
| `examples/xla_ssm_probe.rs` | SSM 경로 옆에 `--kernel delta`(`spec_from_delta_meta`, `run_delta`) |
| `spike/openxla/delta_oracle.py` (신규) | fp32 레퍼런스: scalar는 HF recurrent와 chunked, per-channel은 naive recurrence; 입력 emit과 결과 check |
| `spike/openxla/delta_gate.sh` (신규) | 지정한 모든 디바이스에 대한 11개 인수 케이스 |
| `spike/openxla/delta_lowering_measure.py` (신규) | gate/capacity별 op, dispatch, compile 시간과 RSS, transient, 오차 기록 |
| `spike/openxla/FINDINGS_ssm.md` | 부록: 설계, lowering 표, 인수 표, #3353/#3354용 노트 |
| `scripts/ci/check_env_var_docs.py` | 테스트 전용 dump 변수 `MLXCEL_DELTA_GATE`, `MLXCEL_DELTA_MODE`, `MLXCEL_DELTA_T`를 allowlist에 추가 |

14개 파일, +2056 / -14, 커밋 2개(`bded75b58` primitive와 probe, `63d2d35cd` CI allowlist).

### 2.1 emitter가 재현하는 수식

**Decode.** `delta_step`은 모든 입력을 f32로 바꾸고, HF의 선택적 head별 L2 norm(`eps = 1e-6`)과 `q *= 1/sqrt(Dk)`를 적용한 뒤 위 recurrence를 contraction마다 하나의 `dot_general_keep_f32`로 수행한다. `o`는 업데이트 *이후* 상태에서 읽으므로 HF recurrent 경로와 같다. scalar gate는 `[B,Hv]`를 `Dk`와 `Dv` 양쪽으로 broadcast하고, per-channel gate는 `[B,Hv,Dk]`를 `Dv`로만 broadcast한다. 이 broadcast 차이가 스텝에서 두 모드의 코드 차이 전부다.

**Prefill.** `delta_prefill`은 상태를 스캔하기 전에 세 가지를 만든다.

1. `T`를 chunk 배수로 패딩하고 `[chunks, Hv, 64, *]`로 reshape한 뒤, `prefix_add`로 chunk 축의 log gate 누적합을 구한다. decay는 `gamma = exp(L)`이다.
2. chunk 내부 `(I + T)` 행렬. strict lower triangle로 마스킹하고 solve 시작 시 `beta`(행)를 곱한다. 같은 `exp(L_r - L_j)` ratio 행렬이 출력에 필요한 `q k^T` 곱인 `Pmat`도 만든다.
3. 우변 `[beta*V | beta*gamma*K]`를 feature 축으로 concatenate한다.

이어서 `solve_chunk_system`이 64스텝을 돈다. 스텝 `r`은 완료된 행 `r`을 슬라이스해 모든 행으로 broadcast하고, strict-lower 가중치 행렬의 열 `r`을 곱해 뺀다. 업데이트가 모든 행에 한 번에 적용되므로 전체 substitution은 고정 64스텝 unroll이고, 각 스텝은 `chunks`와 `Hv`에 벡터화된다. 마지막 `[Wv | R]` 분리는 슬라이스 두 개다.

그다음 inter-chunk 쌍 `(kd, gamma_last)`과 출력 연산자 `(Pmat, qeff)`를 chunk 단위로 스캔한다. chunk마다 4번의 `dot_general_keep_f32`(correction `R S`, `qeff S`, `Pmat v_new`, `kd^T v_new`), chunk별 출력의 `concatenate`, `[T,Hv,Dv]`로의 마지막 `transpose`, 패딩 길이가 `real_len`을 넘을 때의 slice다. 그래프에서 각각이 `stablehlo` op 하나이므로 chunk 하나가 늘 때마다 22 op과 6 dispatch가 추가된다.

**상태 레이아웃.** 전달되는 상태는 `[Hv, Dk, Dv]`, key-major이고 설계 기록이 정한 순서다. 모델 쪽 두 텐서는 모두 f32다: `delta_s [L, Hv, Dk, Dv]` 다음 `delta_conv [L, K-1, conv_dim]`. primitive 내부의 모든 contraction은 `dot_general_keep_f32`를 지나므로, f16 그래프에서도 recurrence는 f32로 돈다. #3360이 scan에 적용한 것과 같은 규칙이다.

**패딩.** `real_len`은 스칼라 그래프 입력이다(#3352가 스케치한 시그니처에는 이 인자가 없었으므로 이슈 대비 차이다). 다섯 활성값 모두 `t >= real_len`에서 `select(iota < real_len, x, 0)`으로 0이 되고, gate는 명시적으로 `g = 0`, `beta = 0`이다. 따라서 패딩 행은 decay 1, 업데이트 없음이며, 임의의 패딩 값이 NaN을 recurrence로 흘릴 수 없다.

## 3. 기술적 선택과 그 이유

### 3.1 행별 unroll 대신 chunk-64 forward substitution

**컨텍스트.** 이슈는 chunk 형태를 요구하면서, 레이어에 연결된 뒤 64스텝 unroll이 너무 클 수 있다고 경고했다.

**고려한 대안:**

| 대안 | 장점 | 단점 |
|---|---|---|
| 행별 chunked scan(프롬프트 행마다 1스텝) | 스텝당 그래프 최소 | capacity만큼 `T` 스텝; 4096행이면 unroll 4096스텝, #3360이 256에서 dispatch 783으로 이미 거부한 형태 |
| chunk마다 `(I + T)` 정확한 역행렬 | chunk당 matmul 하나 | 역행렬 op나 log-depth 소거가 필요하고 모든 백엔드에 내려가는 op이 없으며 f32 오차가 더 나쁠 것 |
| **선택: chunk와 head에 벡터화된 고정 64스텝 forward substitution** | inter-chunk scan을 빼면 op 수가 `T`에 대해 평평; 각 스텝은 slice, broadcast 2회, multiply, subtract | 그래프당 64개 순차 스텝, 고정 약 509 op |

**선택 이유.** substitution은 구조적으로 `O(T)`가 아니라 `O(chunk)`이고, 측정된 증가분은 정확히 inter-chunk scan이다. 4 chunk에서 597 op, 64 chunk에서 1917 op으로 차이는 1320 = 22 x 60이며 dispatch도 chunk당 6개로 같다(475 - 115 = 360 = 6 x 60). emit 테스트 `delta_prefill_graph_grows_by_the_inter_chunk_scan_only`가 chunk당 dot 4개 기울기를 직접 단언하므로, 나중에 행별 unroll을 다시 도입하는 리팩터링은 벤치마크가 아니라 단위 테스트에서 걸린다.

**트레이드오프.** 4096 그래프를 rocm이 6.61 s에 컴파일하는 이유는 작은 dispatch가 길게 늘어선 직선 그래프이기 때문이고, llvm-cpu는 24.62 s가 걸린다. 64스텝 solve는 1행 프롬프트에도 실제 비용이 들고, 짧은 프롬프트를 64행 chunk 하나로 패딩하는 것도 공짜가 아니다. 둘 다 capacity에 무관한 비용을 얻기 위한 대가다.

### 3.2 두 gate 모드와 per-channel의 지렛대인 ratio 텐서

scalar와 per-channel은 gate shape(`[T,Hv]` 대 `[T,Hv,Dk]`)과 chunk 내부 contraction에서 갈린다.

- **Scalar**는 `kk = K K^T`와 `qk = Q K^T`를 rank-4 `dot_general` 두 번(`[chunks,Hv,64,64]`)으로 만들고 둘 다 `[chunks,Hv,64,64]` ratio와 곱한다. 256에서 597 op / 115 dispatch다.
- **Per-channel**은 key channel마다 decay가 달라 key 축을 하나의 contraction으로 접을 수 없다. `K`를 `[chunks,Hv,64,64,Dk]`로 broadcast하고 같은 rank로 ratio를 만들어 곱한 뒤 `reduce_add`로 `Dk`를 줄인다. 256에서 op 4개와 dispatch 1개가 늘지만(601 / 116), rank-5 텐서가 메모리 지렛대다. 4096에서 transient가 scalar 15.3 MiB에 대해 107.2 MiB다.

PR은 이를 없애지 않는다. 비용을 기록하고 모델 작업을 위한 결론을 남긴다. per-channel chunk 형태는 실제 `Dk`로 연결하기 전에 재검토해야 한다. 이는 누락이 아니라 의도적 이월이며, 이 발견이 lowering 표뿐 아니라 `FINDINGS_ssm.md`의 "Notes for #3353/#3354"에도 있는 이유다.

### 3.3 primitive 전체를 f32로

두 형태 모두 진입 시 모든 활성값과 상태를 f32로 캐스팅하고 `dot_general_keep_f32`를 쓴다. 따라서 그래프 precision이 recurrence를 낮출 수 없다. probe는 `Precision::F32`로 무조건 emit되고, `delta_probe.rs`에 이유가 적혀 있다. HF fp32 게이트가 이 단위가 약속하는 계약이다. f16 경로는 명시적으로 #3353에 넘겼고, 그쪽이 먼저 per-channel ratio와 상태 precision을 어떻게 할지 정해야 한다. #3360의 결정과 같고, delta golden의 의미를 유지한다.

### 3.4 모델 경로 대신 probe

산출물은 가중치 없는 단일 레이어 그래프 `main(unit, q, k, v, g, beta, [real_len,] s) -> (o, s)`와 러너다. 수치 게이트가 날카로워진다. 입력과 출력 사이에 primitive 외에는 아무것도 없으므로 max-abs 실패는 projection이나 norm이 아니라 recurrence를 가리킨다. 보조 IREE ABI는 상주 가중치를 최소 하나 요구하므로 probe는 `delta.unit`이라는 미사용 `[1]` 슬롯을 싣는다. primitive 자체는 가중치가 없다.

러너에서 기록할 만한 두 가지:

- prefill 형태는 스칼라 `real_len`을 `beta`와 상태 사이에 넣으므로 인자 순서가 decode 형태와 다르다. `run_delta_probe`가 그 삽입을 반영해 인자 목록을 만들고, 예제의 `run_delta`는 `meta.json`의 `real_len`이 `rows`를 넘으면 거부한다.
- 그래프 dump는 ignored 테스트와 환경 변수 세 개(`MLXCEL_DUMP_OUT`, `MLXCEL_DELTA_GATE`, `MLXCEL_DELTA_MODE`, `MLXCEL_DELTA_T`) 뒤에 있다. SSM probe의 dump와 같은 방식이다. 두 번째 커밋이 그 이름들을 `scripts/ci/check_env_var_docs.py` allowlist에 넣어, 사용자용으로 문서화되지 않은 테스트 전용 변수를 환경 변수 문서 검사가 문제 삼지 않게 한다.

### 3.5 누적합의 차분 대신 prefix sum

chunk decay ratio는 `exp(L_r - L_j)`이고 `L`은 inclusive log-gate 누적합이다. #3360이 소거 오차 위험으로 지목한 누적합 차분 형태와 같다. 여기서는 ratio를 대각선 아래로 마스킹한 뒤 지수화하며 Mamba2 `exp_segsum`의 선례가 적용된다. 대각선 위, 즉 차분이 양수가 될 수 있는 영역을 지수화 전에 마스크로 제거한다. 부록도 같은 선택을 적는다("inclusive log-gate cumsum은 `prefix_add`, Mamba2 scan과 같은 shifted-add 형태이며 `reduce_window` 없음"). 덕분에 그래프에 `reduce_window`가 없고, emit 테스트가 강제하는 lowerable 집합(`scatter`, `stablehlo.while`, `custom_call`, `reduce_window` 금지)이 유지된다.

### 3.6 `config.json`이 dim을 공급하기 전에 검증

`DeltaConfig::validate`는 0 dim, `n_k_heads`의 양의 배수가 아닌 `n_v_heads`, `chunk == 0`, `chunk > 256`, `conv_kernel < 2`, `usize`를 넘치는 상태 shape(`checked_mul`로 검사하므로 wrap된 곱이 head-repeat 조건을 만족할 수 없다)을 거부한다. probe 스펙은 추가로 0행과 i32에 맞지 않는 행 수를 거부하고, emitter는 잘못된 그래프를 emit하는 대신 panic한다. #3353과 #3354가 이 수치를 체크포인트의 `config.json`에서 받으므로, 검사는 사용 후가 아니라 최초 사용 전에 둔다.

## 4. 검증

### 4.1 단위 및 emit 테스트

`emitter/delta_tests.rs`의 6개 테스트가 config 검증(overflow 경로 포함), 두 gate shape와 두 state rank, 선택적 L2 norm(`stablehlo.rsqrt`의 존재/부재로 단언), chunk당 dot 4개 증가, 130행 prefill이 3 chunk로 패딩되는지, 0행 또는 잘못된 config에 대한 emit 거부를 다룬다. `delta_probe.rs`의 2개는 스펙 조합 4가지와 거부 3가지를 다룬다. PR 본문은 `cargo test --profile test-fast -p mlxcel-xla --lib` 602 통과(dense golden 불변), `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings` clean, `cargo fmt --all -- --check` clean을 보고한다.

### 4.2 수치 게이트

`spike/openxla/delta_gate.sh`가 디바이스마다 11개 케이스를 돈다. scalar prefill은 HF `torch_chunk_gated_delta_rule`과 HF `torch_recurrent_gated_delta_rule` 양쪽으로, scalar decode는 recurrent 형태로 검사한다(두 HF 결과는 일치하며 표는 그중 나쁜 값을 보인다). per-channel은 Transformers에 per-channel chunk 레퍼런스가 없으므로 `delta_oracle.py`의 naive fp32 recurrence로 검사한다. 허용 오차 `5e-5`. `FINDINGS_ssm.md` 부록에서 인용한 max-abs 오차:

| 케이스 | gate | o local-task | S local-task | o hip | S hip |
|------|------|-------------:|-------------:|------:|------:|
| decode, B=1 | scalar | 1.49e-8 | 1.19e-7 | 1.49e-8 | 2.38e-7 |
| decode, B=3 | scalar | 2.98e-8 | 1.79e-7 | 2.98e-8 | 1.19e-7 |
| decode, B=1 | per_channel | 1.12e-8 | 1.19e-7 | 1.49e-8 | 1.19e-7 |
| decode, B=3 | per_channel | 5.96e-8 | 1.19e-7 | 5.96e-8 | 1.19e-7 |
| prefill, real_len 100 < 256 | scalar | 5.36e-7 | 5.36e-7 | 5.36e-7 | 5.36e-7 |
| prefill, real_len = 256 | scalar | 5.66e-7 | 8.05e-7 | 6.26e-7 | 8.05e-7 |
| prefill, capacity 250, real_len 197 (64의 배수 아님) | scalar | 5.36e-7 | 2.38e-7 | 4.77e-7 | 3.58e-7 |
| prefill, real_len 150, seed 11 (전달된 입력 상태) | scalar | 5.07e-7 | 3.58e-7 | 5.66e-7 | 4.77e-7 |
| prefill, real_len 100 < 256 | per_channel | 2.38e-7 | 4.17e-7 | 2.38e-7 | 5.36e-7 |
| prefill, real_len = 256 | per_channel | 2.38e-7 | 8.34e-7 | 2.68e-7 | 9.54e-7 |
| prefill, capacity 250, real_len 197 (64의 배수 아님) | per_channel | 2.38e-7 | 4.02e-7 | 3.58e-7 | 5.07e-7 |

두 게이트 모두 `DELTA GATE: PASS`, 디바이스당 11/11, `5e-5` 기준에 대해 최악 max-abs `9.54e-7`(hip, per-channel full prefill)이다. decode 오차는 prefill보다 두 자릿수 낮으며 이는 shape가 예측하는 그대로다. decode 스텝은 recurrence 한 번이고, prefill은 64행 chunk를 solve를 통해 누적한다.

전달 상태 케이스(`seed 11`, `real_len 150`)는 `s0`가 0인 케이스가 볼 수 없는 chunk 수준 decay나 상태 전달 오류를 잡는 케이스로, #3360 리뷰가 찾은 공백에 해당한다. `capacity 250, real_len 197` 케이스는 64의 배수가 아닌 패딩된 마지막 chunk를, 100 대 256 쌍은 "패딩 행이 불활성"과 "chunk 전체가 살아 있음"을 분리한다.

### 4.3 Lowering

tiny probe dim(`Hk 2`, `Hv 4`, `Dk 8`, `Dv 8`), `real_len = capacity - capacity/8`. compile 열은 emit된 그래프를 `iree-compile`로 직접 컴파일한 `초 / 컴파일러 peak RSS MiB`이고 캐시하지 않는다. transient는 IREE가 한 번의 호출에 계획한 디바이스 scratch다. 오차는 fp32 레퍼런스에 대한 max-abs로, `o`와 최종 `S` 중 나쁜 값이다.

| gate | capacity | ops | dispatches | llvm-cpu compile | rocm compile | transient MiB | err local-task | err hip |
|------|---------:|----:|-----------:|-----------------:|-------------:|--------------:|---------------:|--------:|
| scalar | 256 | 597 | 115 | 4.41 / 176.5 | 1.20 / 203.8 | 1.0 | 5.66e-7 | 6.26e-7 |
| scalar | 4096 | 1917 | 475 | 24.62 / 251.3 | 6.61 / 268.8 | 15.3 | 2.32e-6 | 2.62e-6 |
| per_channel | 256 | 601 | 116 | 4.80 / 184.5 | 1.20 / 204.0 | 6.7 | 3.58e-7 | 4.77e-7 |
| per_channel | 4096 | 1921 | 476 | 22.01 / 256.0 | 6.40 / 268.0 | 107.2 | 5.96e-7 | 5.96e-7 |

부록의 해석은 산술로도 뒷받침된다. 64스텝 substitution이 고정 부분(256에서 597 중 약 509)이고, capacity는 chunk마다 22 op을 더하며 그중 4개가 `dot_general`에 슬라이싱이 붙은 형태다. 따라서 그래프는 유계이고, 실제로 늘어나는 것은 `T/64` 순차 inter-chunk scan이다. Mamba2 chunked SSD가 carry를 chunk 루프가 아니라 행렬 contraction 하나로 처리해 `T`에 대해 157 op으로 평평한 것과 정반대 프로파일이다.

오차 열도 같은 방향으로 움직인다. 256에서 4096으로 scalar는 5.66e-7에서 2.32e-6으로 늘지만 기준보다 한 자릿수 아래이고, per-channel은 두 capacity 모두 chunk 내부 작업이 이미 완전히 channel별이어서 평평하다.

## 5. 한계

- **설계상 통합되지 않았다.** 어떤 모델 그래프도 `delta_step`이나 `delta_prefill`을 호출하지 않는다. `config.json` 파싱, 가중치 스펙, conv 주변 레이어는 #3353과 #3354다. 여기의 모든 수치는 probe 수치다.
- **probe dim이 작다.** `Hv 4`, `Dk 8`, `Dv 8`. 절대 compile 시간, dispatch 수, transient는 실제 레이어를 예측하지 못하며, 실제 `Dk`에 대한 결론(ratio 텐서가 16배가 된다는 것)은 shape에서 끌어낸 외삽이지 측정이 아니다. `delta_oracle.py`에는 보고된 게이트가 사용하지 않는 두 번째 프리셋(`kda`: `Hk 4`, `Hv 4`, `Dk 16`, `Dv 16`)이 있다.
- **107.2 MiB transient는 tensor payload가 아니라 계획된 디바이스 scratch다.** `[64,4,64,64,8]` ratio 텐서는 shape상 f32로 32 MiB이므로, IREE는 그 capacity에서 텐서 크기의 약 3.3배를 transient로 계획한다. 실제 gate는 배수로 환산하지 말고 측정해야 한다.
- **per-channel에는 HF chunk 레퍼런스가 없다.** Transformers에 per-channel chunk 구현이 없으므로 이 모드의 두 형태 모두 `delta_oracle.py` 자체의 naive recurrence로 검사한다. emitter의 chunk 형태와 그 oracle이 같은 버그를 공유하면 이 게이트는 잡지 못한다. 독립적인 HF 경로 두 개와 일치하는 scalar 모드가 공유 chunk 기계를 고정하는 근거다.
- **f32만 검증했다.** f16 경로는 없고, PR은 f16 경로가 per-channel ratio와 상태 precision을 먼저 정해야 한다고 밝힌다. `Precision::F32` probe는 좁은 그래프에 대한 근거가 아니다.
- **디바이스 두 개.** IREE `local-task`(GB10 호스트의 llvm-cpu)와 `hip`(gfx1151, Strix Halo, 31 GiB 통합 메모리). CUDA는 측정하지 않았다. 부록은 툴체인 버전을 다시 적지 않는다. 파일 수준 Setup 절이 기록한 작업에 대해 `iree-rocm-3.12.0rc20260721`을 명시하고 있고, delta 부록은 이를 덮어쓰지 않는다.
- **실행 시간은 보고되지 않는다.** `delta_lowering_measure.py`는 행마다 `run_seconds_<device>`를 기록하고 예제는 compile/run 초를 출력하지만, PR 본문과 부록 어디에도 지연이 보고되지 않는다. 이 리포트에서 처리량 주장을 읽어서는 안 된다.
- **1회 측정.** 각 lowering 행은 단일 compile과 단일 실행이며 반복, warmup, 분산 추정이 없다. peak RSS와 compile 초는 단일 표본이다.
- **`real_len` 인자는 이슈 시그니처와 다르다.** #3352는 `real_len` 입력이 없는 `delta_prefill`을 스케치했고, 구현은 패딩 행을 그래프 안에서 마스킹하려고 스칼라를 추가했다. 설계상 결과는 호출자가 실제 길이를 넘겨야 한다는 것이고, #3353이 이를 해야 한다.

## 6. 학습 포인트

- **삼각 solve는 행에 대해 벡터화하면 고정 unroll이 될 수 있다.** unrolled solve를 피하는 보통의 이유는 `O(C)` 스텝이 각각 `O(C)` 작업이기 때문이다. 완료된 행과 그 열을 모든 행으로 broadcast하면 각 스텝이 `[chunks, Hv, C, Dv+Dk]` 전체에 대한 곱셈-뺄셈 하나가 되므로 스텝 수는 `C`로 고정되고 폭은 배치에서 온다. 그러면 그래프는 *chunk 수*에만 따라 늘고, chunk당 22 op이다.
- **chunked recurrence의 실제 비용은 chunk 간 carry에 있다.** 이 primitive와 Mamba2 SSD 모두 chunk 내부 작업을 병렬 행렬 곱으로 숨긴다. 차이는 carry다. Mamba2의 상태는 스칼라 decay에 대해 선형이므로 contraction 하나이고, delta rule의 상태 업데이트는 보정된 값에 의존하므로 4-dot 순차 루프다. 이 차이가 op 수 프로파일 전부다.
- **gate 모드는 연산보다 메모리를 먼저 비싸게 만든다.** per-channel은 op 4개와 dispatch 1개를 더하지만 4096에서 transient가 7배다. channel 축을 분리하려면 ratio를 rank 5로 물질화해야 하기 때문이다. 모드의 추가 작업이 contraction이 아니라 broadcast-and-reduce일 때는 transient를 먼저 보라.
- **가중치 없는 probe가 수치 게이트를 해석 가능하게 만든다.** 입력과 출력 사이에 recurrence 외에 아무것도 없으면 max-abs 실패는 recurrence 실패다. 대가는 보조 ABI를 만족하는 미사용 `[1]` 가중치 슬롯 하나이고, 이는 레이어를 디버깅하는 것보다 싸다.
- **패딩은 입력에서 decay 1, 업데이트 0으로 표현한다.** 활성값까지 0으로 만들면, 큰 양수 gate의 `exp`가 이론상 만들 수 있는 NaN을 임의 패딩이 만들 수 없다. oracle이 같은 마스크를 쓰므로 게이트는 산술뿐 아니라 마스킹도 검사한다.

## 7. 관련 작업

- #3360 / `TECHNICAL_REPORTS/0.9/3360-xla-ssm-scan-primitive-20261124.en.md`: 이 PR이 따르는 Mamba2 mixer, chunked SSD, probe/oracle 패턴. `exp_segsum` 소거 교훈과 "두 chunk 넘게 상태를 전달하는 케이스" 게이트 공백을 둘 다 여기에 적용했다.
- #3352: 이슈. 인수 기준이 이 PR의 수치와 함께 이슈 본문에서 체크되어 있다.
- #3353, #3354: `DeltaConfig`, `delta_step`, `delta_prefill`을 소비하는 모델 연결. 상태 순서와 `validate` 노트는 부록에 기록되어 있다.
- `spike/openxla/SSM_HYBRID_DESIGN.md`: epic 수준 설계 기록. `FINDINGS_ssm.md`가 이제 scan 옆에 delta-rule 측정을 함께 담는다.

## 8. 후속 조치

- per-channel 형태를 연결하기 전에 실제 `Dk`에서 측정하고, chunk 형태가 다른 ratio 레이아웃을 필요로 하는지 결정한다(`Dk 8`에서 transient 107.2 MiB가 그 이유다).
- #3353에서 f16 방침을 정한다. per-channel ratio와 상태 precision이 열린 질문 두 개다.
- `kda` 프리셋으로 게이트를 다시 돌려 `Dk 8` 너머로 차원 coverage를 넓힌다.
- 다음에 표를 재생성할 때 delta 부록 자체의 Setup에 툴체인 버전을 기록해 수치가 스스로 설명되게 한다.
