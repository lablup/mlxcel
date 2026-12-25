# PR #4450 - CUDA에서 Muse Glimmer와 Inkling 2의 DFlash verify를 byte 단위로 정확하게 만들기

**날짜**: 2026-12-25
**상태**: 부분 완료 (#4419 구현. Glimmer의 cached position 256 초과 구간 byte 일치는 `MLXCEL_SDPA_DETERMINISTIC=1`일 때만 성립)
**언어**: Rust, Markdown
**위험도**: 중간 (CUDA default device에서 verify kernel과 probe 폭이 바뀜. Metal, ROCm, CPU는 이전 코드를 그대로 사용하며 측정하지 않음)

## 요약

GB10에서는 block-versus-chain probe가 Muse Glimmer 1.0과 Inkling 2 Mini의 모든 DFlash 계열 drafter를 거부해 두 계열 모두 classic decode만 했습니다. 이제 CUDA verify block이 1-token decode step과 같은 kernel을 실행하고, issue의 모든 조합에서 probe가 통과하며, 각 drafter를 붙인 서버가 drafting을 합니다. Glimmer는 4-bit target에서 classic 대비 코드 20~46%, 산문 7~29% 빠르고, OptiQ 4-bit에서 31~62% 빠르며, bf16에서는 2~3.4배입니다. Inkling 2 Mini는 classic과 byte 단위로 같지만 더 빠르지는 않습니다.

## 1. 문제

#4400(PR #4438) 이후 서버는 이 두 계열의 DFlash dispatch를 시작 시점에 제거했습니다. multi-row verify block이 single-token chain의 byte를 재현하지 못했기 때문입니다. 두 계열이 의존하던 row-invariant kernel은 Metal 전용입니다. #4419의 목표는 GB10에서 정확하면서 빠른 drafting입니다.

## 2. 계열별 원인

`verify_block_vs_chain_per_op`(`models::muse_glimmer::exactness_diag_tests`와 `models::inkling2::exactness_diag_tests`에 각각 있음)는 verify block과 single-token chain의 projection, norm, attention 출력, activation, layer 출력을 모두 기록하고 byte가 처음 달라지는 stage를 알려 줍니다. main `40c3dc4c7`에서의 결과는 다음과 같습니다.

| Checkpoint | 폭, prompt | 처음 달라지는 stage | 다른 byte |
|---|---|---|---|
| `muse-glimmer-30b-4bit` | 2, 4 row, 8 token | 없음(940개 stage 모두 동일) | 0 |
| `muse-glimmer-30b-4bit` | 8 row, 8 token | layer 0 `q_proj`, row 0 | 2622 / 8192 |
| `muse-glimmer-30b-4bit` | 4 row, 300 token | layer 0 attention (`sdpa`), row 0 | 881 / 8192 |
| `muse-glimmer-30b-4bit` | 4 row, 2080 token (2048 window 초과) | layer 0 attention (`sdpa`), row 0 | 813 / 8192 |
| `muse-glimmer-30b` (bf16) | 4 row, 8 token | layer 0 `q_proj`, row 0 | 6 / 8192 |
| `inkling-2-mini-4bit` | 8 row, 32 token | visit 0 attention (`sdpa`), row 6 | 1 / 6144 |
| `inkling-2-mini-4bit` | 2 row, 32 token | visit 6 (global layer) attention, row 0 | 72 / 6144 |
| `inkling-2-mini` | 8 row, 32 token | visit 0 attention row 3, 이어서 visit 11 `attention_input` mix(query 3개) 전체 row | 1 / 6144; 2779~4868 / 27648 |
| `inkling-2-mini`, `inkling-2-mini-4bit`, attention 수정 후 | 8 row, 32 token | visit 42 `mlp_input` mix (query 1개, state 5개), 전체 row | 607, 599 / 9216 |

**Muse Glimmer**

- Quantized product: CUDA의 `QuantizedMatmul`은 8 row 미만에서 `qmv`(row별로 1-row `qmv`와 bit 일치), 8 row부터 `qmm_sm80`을 사용합니다. verify는 8 row 묶음으로 실행했습니다.
- Dense product(bf16 target): 1 row는 MLX의 `gemv`이고, 16-bit weight에 대해 2~8 row는 tensor-core skinny GEMM, 그 이상은 cuBLAS입니다.
- Cached position 256 초과의 attention: verify block의 성질이 아닙니다. MLX는 1-row decode attention의 key가 256-step cache buffer의 앞쪽 slice이면 cuDNN, 아니면 `sdpa_vector`로 보내는데, cuDNN engine은 호출마다 rounding이 같지 않습니다(#2128, #3898). burst의 sliding cache 배치는 classic decode와 다릅니다.

**Inkling 2**

- Attention: decode step은 masked query 1개로 `sdpa_vector`를 타지만, 2~32 query의 masked block은 cuDNN 또는 MLX ops fallback을 탑니다.
- Residual mix: `[B, L, S, H] @ [H, Q]`와 그 뒤의 `L`개 batch product는 block 길이에 따라 달라지는 shape으로 cuBLAS에 도달합니다.

RMSNorm, RoPE, SwiGLU, softcap, Inkling 2의 convolution과 quantized expert gather는 입력이 같으면 chain과 같은 출력을 냅니다.

## 3. 수정과 CUDA 전용 gating

| 변경 | 설명 |
|---|---|
| `mlxcel_core::row_invariant::decode_step_linear` / `decode_step_dense` | quantized product는 최대 7 row 묶음(multirow `qmv`), dense product는 `gemv_rows`(2~16 row, weight 1회 읽기). runtime LoRA가 활성인 quantized layer는 1 row씩, 16 row를 넘는 dense block은 16 row 묶음으로 실행. |
| Glimmer verify product | CUDA verify scope 안에서 위 helper를 사용. |
| Inkling 2 (`rows.rs`, `attention.rs`, `residual.rs`) | projection, router, message controller, head가 helper를 사용. attention은 decode step이 갖는 key에 대해 query를 1개씩 처리하고 residual mix는 position을 1개씩 처리. |
| Probe 폭 | Inkling 2 burst는 round loop에 2, 4, 8을, DFlash2 drafter를 쓰는 Glimmer burst는 4와 8을 전달. 좁은 폭은 자체 probe가 통과할 때만 목록에 포함. |
| Glimmer probe | CUDA에서는 `MLXCEL_SDPA_DETERMINISTIC=1`이 아니면 past-window draw를 생략하고 log에 남김. |

Gating: 새 경로는 모두 `row_invariant::on_cuda()`를 확인합니다. CUDA backend이면서 default device가 GPU여야 하므로, CUDA build에서 `MLXCEL_DEVICE=cpu`를 쓰면 이전 경로를 유지합니다. Inkling 2는 verify block이어야 하는 조건이 추가되며, 1-row decode는 새 경로를 타지 않습니다. Metal, ROCm, CPU는 이전과 같은 op를 만듭니다. Metal 동작은 구조상 바뀌지 않으며 실행해 보지는 않았습니다.

8-row Inkling 2 block은 이전에 1 row씩 곱했습니다(weight 8회 읽기). 이제 weight를 1~2회만 읽습니다.

### 3.1 기각했거나 보류한 방법

| 방법 | 이유 |
|---|---|
| Glimmer drafter가 붙을 때 `MLXCEL_SDPA_DETERMINISTIC=1`을 켜기 | 기본값이 switch를 켠 classic 서버와 일치하게 되지만 process의 모든 forward가 바뀜. maintainer 결정 사항(9절). |
| DFlash2를 8 row로만 실행 | 4-bit 코드에서 13.1~13.5 tok/s. 폭 4와 8을 함께 쓰면 14.9~17.1, classic은 11.5~12.6. |

## 4. Probe 결과

GB10(sm_121), driver 580.196.07, `--features cuda`, `MLX_CUDA_ARCHITECTURES=121`.

| Checkpoint | probe 폭 | 이전 (main `40c3dc4c7`) | 현재 | `MLXCEL_SDPA_DETERMINISTIC=1` |
|---|---|---|---|---|
| `muse-glimmer-30b-4bit` | 4, 16 (assistant), 8 (DFlash2) | 거부: position 0의 logit 404096 byte 중 폭 4에서 110250, 폭 8과 16에서 209239가 다름. 폭 2, 3, 5, 6, 7, 12도 다름 | 4, 16, 8 동일 | 4, 16, 8 동일 (2080-token draw 포함) |
| `muse-glimmer-30b-optiq-4bit` | 4, 16, 8 | 거부 (#4400) | 4, 16, 8 동일 | 실행하지 않음 |
| `muse-glimmer-30b` (bf16) | 4, 16, 8 | 거부 (#4400) | 4, 16, 8 동일 | 실행하지 않음 |
| `inkling-2-mini` | 8, 4, 2 | 폭 8에서 거부: 800232 byte 중 561789 (#4400) | 8, 4, 2 동일. 8-row block의 1227개 stage 모두 동일 | 불필요: masked attention은 cuDNN을 쓰지 않음 |
| `inkling-2-mini-4bit` | 8, 4, 2 | 폭 8에서 거부: position 0의 400116 byte 중 91165가 다름 | 8, 4, 2 동일. 1227개 stage 모두 동일 | 불필요 |

새 call site 두 곳을 끄면 probe는 다시 실패합니다. Glimmer 4-bit와 OptiQ 4-bit는 16, 8 row에서(404096 byte 중 209239, 194108), bf16은 4, 16, 8에서(140626 byte), Inkling 2 checkpoint 둘은 8, 4, 2에서 실패합니다. synthetic model test인 `wide_quantized_verify_matches_the_decode_chain_on_cuda`와 `the_verify_block_matches_the_chain_on_cuda`도 call site를 끄면 실패합니다. 폭 2048에서 `dense_verify_matches_the_decode_chain_on_cuda`는 `gemv_rows` call site를 끄면 폭 8과 16에서 실패합니다(구현 리뷰에서 나온 수정).

## 5. Classic decode 대비 처리량 (null arm)

`mlxcel-server --no-cache-prompt`, `--ctx-size` 없음, `temperature: 0`, `max_tokens: 256`(bf16은 128), arm마다 새 서버, classic A, drafter arm, classic B를 교차 실행, 3 round. tok/s는 completion token 수를 요청 wall time으로 나눈 값입니다. Delta는 해당 round의 classic 두 arm 평균과의 paired 비교이고 null은 (B - A)를 그 평균으로 나눈 값입니다. benchmark는 `ac6621fcc`에서 실행했습니다.

| Target | Prompt | Classic A | Classic B | Null % | Drafter | Drafter tok/s | Delta % | Drafted round / classic step | 채택률 |
|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code | 12.61 / 11.50 / 12.51 | 12.36 / 12.07 / 12.35 | -2.0 / +4.8 / -1.2 | assistant | 17.28 / 17.15 / 17.37 | +38.4 / +45.5 / +39.7 | 86/4, 86/4, 86/4 | 0.59 / 0.59 / 0.59 |
| muse-glimmer-30b-4bit | code | 12.61 / 11.50 / 12.51 | 12.36 / 12.07 / 12.35 | -2.0 / +4.8 / -1.2 | dflash2 | 17.14 / 15.51 / 14.89 | +37.2 / +31.6 / +19.8 | 77/4, 73/12, 56/76 | 0.73 / 0.75 / 0.70 |
| muse-glimmer-30b-4bit | prose | 12.59 / 11.89 / 12.53 | 12.45 / 12.15 / 12.44 | -1.1 / +2.1 / -0.7 | assistant | 15.49 / 15.45 / 15.53 | +23.7 / +28.5 / +24.4 | 88/36, 91/28, 88/36 | 0.50 / 0.50 / 0.50 |
| muse-glimmer-30b-4bit | prose | 12.59 / 11.89 / 12.53 | 12.45 / 12.15 / 12.44 | -1.1 / +2.1 / -0.7 | dflash2 | 13.50 / 13.36 / 13.42 | +7.8 / +11.2 / +7.5 | 21/185, 58/85, 20/188 | 0.59 / 0.58 / 0.59 |
| muse-glimmer-30b-optiq-4bit | code | 10.46 / 10.06 / 10.27 | 10.58 / 10.24 / 10.29 | +1.2 / +1.7 / +0.2 | assistant | 16.86 / 16.36 / 15.04 | +60.2 / +61.2 / +46.3 | 87/3, 87/3, 86/3 | 0.58 / 0.58 / 0.59 |
| muse-glimmer-30b-optiq-4bit | code | 10.46 / 10.06 / 10.27 | 10.58 / 10.24 / 10.29 | +1.2 / +1.7 / +0.2 | dflash2 | 17.01 / 14.77 / 15.75 | +61.7 / +45.5 / +53.2 | 70/3, 68/11, 70/3 | 0.73 / 0.73 / 0.73 |
| muse-glimmer-30b-optiq-4bit | prose | 10.60 / 10.05 / 10.31 | 10.57 / 10.37 / 10.37 | -0.3 / +3.1 / +0.6 | assistant | 14.73 / 14.17 / 14.34 | +39.1 / +38.8 / +38.6 | 105/5, 105/5, 105/5 | 0.46 / 0.46 / 0.46 |
| muse-glimmer-30b-optiq-4bit | prose | 10.60 / 10.05 / 10.31 | 10.57 / 10.37 / 10.37 | -0.3 / +3.1 / +0.6 | dflash2 | 14.72 / 13.42 / 14.07 | +39.0 / +31.5 / +36.0 | 90/5, 86/11, 90/5 | 0.55 / 0.57 / 0.55 |
| muse-glimmer-30b | code | 4.20 / 4.13 / 4.18 | 4.19 / 4.21 / 4.06 | -0.3 / +1.9 / -3.0 | assistant | 12.60 / 12.86 / 12.57 | +200.5 / +208.7 / +205.0 | 24/4, 24/4, 24/4 | 0.36 / 0.36 / 0.36 |
| muse-glimmer-30b | code | 4.20 / 4.13 / 4.18 | 4.19 / 4.21 / 4.06 | -0.3 / +1.9 / -3.0 | dflash2 | 13.41 / 14.27 / 13.72 | +219.6 / +242.4 / +232.9 | 23/4, 23/4, 23/4 | 0.65 / 0.65 / 0.65 |
| muse-glimmer-30b | prose | 4.19 / 4.14 / 4.22 | 4.15 / 4.21 / 4.06 | -0.9 / +1.6 / -3.9 | assistant | 8.30 / 8.46 / 8.25 | +99.1 / +102.6 / +99.4 | 45/4, 45/4, 45/4 | 0.29 / 0.29 / 0.29 |
| muse-glimmer-30b | prose | 4.19 / 4.14 / 4.22 | 4.15 / 4.21 / 4.06 | -0.9 / +1.6 / -3.9 | dflash2 | 9.59 / 10.04 / 9.24 | +130.2 / +140.2 / +123.3 | 36/5, 36/5, 36/5 | 0.35 / 0.35 / 0.36 |
| inkling-2-mini | code | 12.84 / 11.77 / 11.91 | 12.06 / 10.96 / 12.65 | -6.2 / -7.1 / +6.0 | dspark | 13.11 / 13.01 / 13.29 | +5.4 / +14.4 / +8.1 | 82/45, 90/19, 90/19 | 0.50 / 0.53 / 0.53 |
| inkling-2-mini | prose | 12.25 / 11.92 / 11.88 | 12.75 / 10.65 / 12.38 | +4.0 / -11.3 / +4.1 | dspark | 13.14 / 11.43 / 12.31 | +5.1 / +1.3 / +1.5 | 25/198, 26/189, 24/194 | 0.43 / 0.44 / 0.39 |
| inkling-2-mini-4bit | code | 14.29 / 13.54 / 14.80 | 13.29 / 14.79 / 14.32 | -7.2 / +8.9 / -3.3 | dspark | 14.52 / 13.95 / 13.94 | +5.3 / -1.5 / -4.3 | 45/115, 114/3, 45/116 | 0.57 / 0.57 / 0.55 |
| inkling-2-mini-4bit | prose | 14.87 / 13.43 / 14.59 | 14.08 / 15.35 / 14.28 | -5.5 / +13.3 / -2.2 | dspark | 14.39 / 12.86 / 12.68 | -0.6 / -10.6 / -12.1 | 26/198, 145/3, 82/106 | 0.41 / 0.47 / 0.47 |

같은 서버 process에서 prompt를 두 번째로 보낸 결과(Inkling 2와 4-bit Glimmer):

| Target | Prompt | Classic A | Classic B | Null % | Drafter | Drafter tok/s | Delta % | Drafted round / classic step | 채택률 |
|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | code, 2차 | 12.53 / 12.00 / 12.65 | 12.49 / 12.07 / 12.40 | -0.3 / +0.6 / -1.9 | assistant | 17.52 / 17.38 / 17.57 | +40.1 / +44.4 / +40.3 | 86/4, 86/4, 86/4 | 0.59 / 0.59 / 0.59 |
| muse-glimmer-30b-4bit | code, 2차 | 12.53 / 12.00 / 12.65 | 12.49 / 12.07 / 12.40 | -0.3 / +0.6 / -1.9 | dflash2 | 19.27 / 18.78 / 17.69 | +54.1 / +56.1 / +41.2 | 76/4, 76/4, 68/28 | 0.72 / 0.72 / 0.72 |
| muse-glimmer-30b-4bit | prose, 2차 | 12.39 / 12.06 / 12.42 | 12.50 / 12.24 / 12.44 | +0.9 / +1.5 / +0.1 | assistant | 15.63 / 15.52 / 15.29 | +25.6 / +27.8 / +23.0 | 91/28, 91/28, 85/46 | 0.50 / 0.50 / 0.49 |
| muse-glimmer-30b-4bit | prose, 2차 | 12.39 / 12.06 / 12.42 | 12.50 / 12.24 / 12.44 | +0.9 / +1.5 / +0.1 | dflash2 | 14.64 / 14.68 / 14.46 | +17.7 / +20.8 / +16.4 | 37/132, 70/53, 37/132 | 0.66 / 0.57 / 0.66 |
| inkling-2-mini | code, 2차 | 12.57 / 12.53 / 11.60 | 12.06 / 10.68 / 12.01 | -4.1 / -15.9 / +3.4 | dspark | 14.56 / 12.82 / 14.29 | +18.2 / +10.5 / +21.1 | 87/39, 95/3, 85/39 | 0.51 / 0.54 / 0.53 |
| inkling-2-mini | prose, 2차 | 12.27 / 12.04 / 12.31 | 11.99 / 9.94 / 11.92 | -2.4 / -19.2 / -3.3 | dspark | 12.24 / 10.36 / 12.10 | +0.9 / -5.7 / -0.2 | 28/197, 141/3, 31/185 | 0.38 / 0.38 / 0.45 |
| inkling-2-mini-4bit | code, 2차 | 14.10 / 14.26 / 15.04 | 14.57 / 13.86 / 13.97 | +3.3 / -2.9 / -7.4 | dspark | 14.49 / 16.86 / 15.47 | +1.1 / +19.9 / +6.7 | 58/105, 120/3, 56/105 | 0.61 / 0.63 / 0.55 |
| inkling-2-mini-4bit | prose, 2차 | 13.72 / 15.08 / 14.13 | 16.02 / 13.64 / 14.02 | +15.5 / -10.0 / -0.8 | dspark | 12.94 / 13.80 / 14.49 | -13.0 / -3.9 / +2.9 | 56/150, 89/100, 86/102 | 0.49 / 0.47 / 0.48 |

- Glimmer는 모든 target, drafter, prompt의 모든 round에서 classic보다 빠릅니다.
- Inkling 2 Mini: drafted round 하나의 비용은 classic step 2.3~3.1개(4-bit 서버 하나의 diagnostics에서 추정)이고 2.2~3.1 token을 냅니다. 1차 측정에서 native target은 +1~+14%, 4-bit target은 -12~+5%이며 native의 classic A와 B는 최대 11% 차이가 납니다. 4-bit 산문 3번째 round(null -2.2% 대비 -12.1%)는 실제 손실입니다.
- Width policy는 fallback을 합니다(Inkling 2 산문 6칸 중 4칸에서 215~224 round 중 189~198이 classic step). 다만 fallback은 scheduler의 decode step이 아니라 burst 자신의 classic step과 비교합니다(#4421).

## 6. Classic 서버와의 byte 일치

각 drafter arm의 `choices[0].message`를 같은 round의 classic A와 비교했습니다.

| Target | 모드 | Drafter | code | prose | 짧은 응답 (256 position 미만) | code, 2차 | prose, 2차 | classic A == classic B |
|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | 기본 | assistant | 0/3 | 3/3 | 3/3 | 0/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code 2차 3/3, prose 2차 3/3 |
| muse-glimmer-30b-4bit | 기본 | dflash2 | 3/3 | 1/3 | 3/3 | 3/3 | 1/3 | code 3/3, prose 3/3, short 3/3, code 2차 3/3, prose 2차 3/3 |
| muse-glimmer-30b-optiq-4bit | 기본 | assistant | 3/3 | 0/3 | 3/3 | 실행하지 않음 | 실행하지 않음 | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b-optiq-4bit | 기본 | dflash2 | 3/3 | 1/3 | 3/3 | 실행하지 않음 | 실행하지 않음 | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b | 기본 | assistant | 3/3 | 3/3 | 3/3 | 실행하지 않음 | 실행하지 않음 | code 3/3, prose 3/3, short 3/3 |
| muse-glimmer-30b | 기본 | dflash2 | 3/3 | 3/3 | 3/3 | 실행하지 않음 | 실행하지 않음 | code 3/3, prose 3/3, short 3/3 |
| inkling-2-mini | 기본 | dspark | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code 2차 3/3, prose 2차 3/3 |
| inkling-2-mini-4bit | 기본 | dspark | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | code 3/3, prose 3/3, short 3/3, code 2차 3/3, prose 2차 3/3 |
| muse-glimmer-30b-4bit | MLXCEL_SDPA_DETERMINISTIC=1 | assistant | 2/2 | 2/2 | 2/2 | 실행하지 않음 | 실행하지 않음 | code 2/2, prose 2/2, short 2/2 |
| muse-glimmer-30b-4bit | MLXCEL_SDPA_DETERMINISTIC=1 | dflash2 | 2/2 | 2/2 | 2/2 | 실행하지 않음 | 실행하지 않음 | code 2/2, prose 2/2, short 2/2 |

- Inkling 2 Mini native와 4-bit: 30개 응답 모두 일치.
- Glimmer, cached position 256 미만 응답: 30개 모두 일치.
- Glimmer, 256-token 응답, 기본 설정, 4-bit와 OptiQ 4-bit: 24개 중 14개 일치. 같은 round의 classic 서버 둘은 항상 일치.
- 모든 서버에 `MLXCEL_SDPA_DETERMINISTIC=1`을 준 Glimmer 4-bit: 같은 속도 향상에서 12개 중 12개 일치. 이것이 256 cached position 초과 구간의 조건부 결과이며, OptiQ 4-bit와 bf16은 switch를 켠 상태로 실행하지 않았습니다.
- 비교할 때는 `--no-cache-prompt`를 사용해야 합니다. prompt cache를 켜면 classic 서버는 warm-up의 cached prefix에서 이어 가므로 text가 더 일찍 갈라집니다.

## 7. Batched window

probe가 통과하면서 CUDA에서 Glimmer의 batched window도 열립니다. `7f5dcb6ac`의 `muse-glimmer-30b-4bit`와 assistant로, 동일한 256-token 요청 4개를 동시에 보내 3 round 측정했습니다. tok/s는 네 응답의 token 합을 마지막 응답까지의 wall time으로 나눈 값입니다.

| Prompt | Classic A | Classic B | Null % | Assistant | Delta % | Drafted round / shared classic step | Window row == classic A |
|---|---|---|---|---|---|---|---|
| code | 14.73 / 14.25 / 13.46 | 15.01 / 14.35 / 12.91 | +1.9 / +0.7 / -4.1 | 29.23 / 29.83 / 29.64 | +96.6 / +108.6 / +124.7 | 8/237, 7/237, 7/236 | 2/4, 4/4, 2/4 |
| prose | 14.76 / 14.45 / 13.80 | 14.81 / 13.78 / 14.24 | +0.3 / -4.6 / +3.2 | 30.57 / 29.79 / 29.59 | +106.7 / +111.0 / +111.1 | 7/238, 7/239, 7/238 | 0/4, 0/4, 0/4 |
| code, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.08 | 13.78 | -2.1 | 29.98 | +115.2 | 7/237 | 4/4 |
| prose, `MLXCEL_SDPA_DETERMINISTIC=1` | 14.15 | 13.89 | -1.8 | 29.34 | +109.3 | 7/239 | 4/4 |

4-row window는 null arm -4.6~+3.2% 대비 classic보다 +97~+125% 빠르며, round의 약 3%에서만 draft합니다. window의 shared classic step이 scheduler의 4-row decode step보다 빠릅니다(요청당 3.2~3.8 tok/s, 단독 요청은 11.5~12.6. 원인은 조사하지 않았습니다). 기본 설정에서는 row가 256 position 이후 classic text에서 벗어나고 한 window의 두 row끼리도 달라질 수 있습니다. 모든 서버에 switch를 켜면 8개 row가 모두 일치합니다.

## 8. 리뷰 반영

구현 리뷰([comment](https://github.com/lablup/mlxcel/pull/4450#issuecomment-8059133461))와 보안 및 성능 리뷰([comment](https://github.com/lablup/mlxcel/pull/4450#issuecomment-8061273144)):

| 지적 | 심각도 | 처리 |
|---|---|---|
| `decode_step_linear`의 LoRA arm에 test 없음 | MEDIUM | core test 추가 (`7f5dcb6ac`) |
| dense verify test가 `gemv_rows` 경로 없이도 통과 | MEDIUM | test 폭을 2048로 확대 (`7f5dcb6ac`) |
| 16 row를 넘는 dense block이 1 row씩 실행 | LOW | 16-row 묶음, 17과 20 row test (`7f5dcb6ac`) |
| 큰 inline module 안의 width-list test, 누락된 `Used by:`, 오래된 probe 문서 | LOW | 수정 (`7f5dcb6ac`) |
| `on_cuda()`가 compile된 backend만 확인 | LOW | default device가 GPU인지도 확인 (`b4afba4f2`) |
| Glimmer head stage가 stage kind literal을 반복 | LOW | `KIND` 재사용 (`b4afba4f2`) |
| batched window 미측정 | MEDIUM | 측정 후 문서화 (`8f3ca2f93`) |

보안 지적은 없습니다. network, file, auth, parsing 영역의 변경이 없습니다. 마무리 단계에서는 `docs/environment-variables.md`의 `MLXCEL_DFLASH_ADAPTIVE_WIDTH` 항목을 고쳤습니다. Inkling 2가 Metal에서만 폭을 조절한다고 되어 있었고 CUDA DFlash2의 폭 4가 빠져 있었습니다.

## 9. 남은 항목

- **Glimmer determinism 기본값**(maintainer 결정 사항): Glimmer drafter가 붙을 때 `MLXCEL_SDPA_DETERMINISTIC=1`을 켤지, 문서화한 조건을 유지할지. switch를 켠 classic decode는 코드에서 12.8 tok/s, 끈 상태는 11.5~12.6이었습니다.
- **GB10에서 Inkling 2 Mini drafting은 classic보다 빠르지 않고**, 느려질 수도 있습니다. #4421과 관련됩니다.
- **`qwen4_exp_linear::decode_equivalent_projection`**은 `decode_step_linear`와 중복이며 LoRA를 가진 quantized row를 여전히 7개씩 묶습니다. Qwen4는 범위 밖이었고 별도 재측정이 필요합니다.

## 10. 검증

GB10, `8f3ca2f93`, release test binary, `--test-threads=1`, `MLX_ENABLE_TF32=0`, `--skip honest`, `gpu-lock` 사용: `mlxcel-core`의 `row_invariant` 21개와 `gemv_rows` 7개. root의 `models::muse_glimmer` 65, `models::inkling2` 53, `models::inkling::` 36, `models::speculative_exactness` 29, `server::batch::dflash` 32, `server::batch::speculative` 109. 실패 0. 실제 checkpoint probe는 이 commit에서 `muse-glimmer-30b-4bit`(4, 16, 8)와 `inkling-2-mini-4bit`(8, 4, 2)가, `7f5dcb6ac`에서 `muse-glimmer-30b`(bf16)가 통과했습니다. 마무리 단계(문서만 변경, GPU test는 반복하지 않음): `cargo fmt --check`, root crate와 `-p mlxcel-core`의 `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `make verify-used-by`, `verify-env-var-docs`, `verify-kernel-dtype-keys`, `scripts/ci/check_cross_repo_refs.py` 통과.

**실행하지 않은 것**: Metal, ROCm, 전체 `make verify-test-cuda`, Inkling 2 Small, Muse Glimmer 1.5, 4-bit target과 assistant의 4-row 이외 batched window, sampling 요청.

## 11. 변경 요약

`8f3ca2f93` 기준 32개 파일, +1663 / -80 (마무리 문서 수정과 이 리포트 제외).

| Hash | Type | Message |
|---|---|---|
| `ac6621fcc` | perf | make Muse Glimmer and Inkling 2 verify exact on CUDA |
| `5b3e64939` | fix | run LoRA-carrying quantized rows singly on CUDA |
| `e30b9da16` | docs | record the CUDA verify routes for Glimmer and Inkling 2 |
| `7f5dcb6ac` | perf | group wide dense verify rows, pin the CUDA routes |
| `b4afba4f2` | fix | gate the CUDA verify routes on the default device |
| `8f3ca2f93` | docs | measure Muse Glimmer batched windows on GB10 |

상세: [`muse-inkling2-dflash-verify-gb10-2026-12-25.md`](../../docs/benchmark_results/muse-inkling2-dflash-verify-gb10-2026-12-25.md). 관련: #4419, #4400과 PR #4438, #4420, #4421.
