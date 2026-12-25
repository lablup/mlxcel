# PR #4438 - GB10에서 DFlash 계열 drafting 속도 개선

**날짜**: 2026-12-25
**상태**: 부분 완료 (#4400 구현, 수용 기준 하나는 완전히 충족하지 못함)
**언어**: Rust, Markdown
**위험도**: 중간 (Metal이 아닌 환경에서 width policy, verify 제출 방식, dispatch 선택이 바뀜. Metal 동작은 gate로 그대로 유지)

## 요약

GB10의 Qwen4-35B-A3B DFlash drafting은 이제 코드 prompt에서는 측정한 모든 round에서 classic decode보다 빠르고, 영어 산문에서는 classic 대비 +0.5%에서 -5.9% 사이이며, temperature 0에서 classic과 byte 단위로 같습니다. Muse Glimmer 1.0과 Inkling 2 Mini는 block-versus-chain exactness probe가 drafter를 거부해 GB10에서 drafting을 할 수 없으므로, 서버가 시작할 때 dispatch를 제거합니다. 모든 변경은 Metal이 아닌 환경에만 적용되며(`metal_is_available()`), Metal과 ROCm에서는 측정하지 않았습니다.

## 1. 문제

#4388(#4291) 이후 CUDA의 Qwen4 DFlash는 byte 단위로 정확했지만 산문에서는 classic보다 느렸습니다. 기본 width policy에서 코드는 classic 대비 +1.9에서 +4.5%, 영어는 -0.9에서 -10%였습니다. 폭 3의 verify round 비용은 classic step의 약 두 배였고, policy는 설정된 폭과 1-row classic step 중에서만 고를 수 있었으며, 채택이 연속으로 몰려 나오기 때문에 감쇠 평균이 회복하려면 이득이 난 재시도가 여러 번 연속으로 필요했습니다. 다른 DFlash 계열 target은 GB10에서 classic과 비교한 적이 없었습니다.

## 2. 변경 내용

| 변경 | 설명 |
|---|---|
| Metal이 아닌 환경의 layer 단위 verify 제출 | Qwen4 verify block이 1-row decode step처럼 layer를 만들 때마다 평가에 제출합니다(`LayerTaps::submits_each_layer`). decode의 byte를 유지하려고 row를 하나씩 처리하므로, 3-row block의 lazy graph를 만드는 데 host 시간 약 8 ms가 들었고 그동안 GPU는 쉬었습니다. 폭 3 round는 27.6 ms step 대비 59 ms에서 51~56 ms로 줄었습니다. |
| `[2, block]` probe 목록 | Metal이 아닌 환경에서 Qwen4 target은 요청 폭과 함께 폭 2도 probe합니다. 새 `DFlashTargetModel::b1_exact_widths`는 폭 2의 probe가 통과할 때만 목록에 넣으며, 실패하면 burst가 아니라 그 폭만 제외합니다. 폭 2 round 비용은 40~45 ms입니다. 추가 probe는 worker 시작 시간을 0.88~0.94 s 늘리고, 요청은 memoize된 판정만 읽습니다. |
| 이득이 난 round 반복 | `ExpectedThroughputWidth::repeating_paying_rounds`는, drafted round 자체의 token이 해당 폭의 running cost 기준으로 classic decode를 10% 넘게 앞서면 다음에도 drafted round를 실행합니다. 재시도는 평균이 다음 round를 요구할 때만 성공으로 계산하므로 산문에서 재시도가 늘지 않습니다. Metal이 아닌 환경의 B = 1 round loop만 이 규칙을 쓰며, 모든 폭 모드, batched row window, Metal burst는 평균만 사용합니다. |
| 거부된 DFlash dispatch 제거 | B = 1 gate가 거부하고 어떤 window 크기에도 정확한 폭이 없으면 `BatchScheduler::with_mtp_policy`가 dispatch를 끕니다. 그러면 decode tick이 drafter 없는 서버와 같아집니다. policy endpoint는 계속 `exactness_declined`를 보고합니다. Metal worker는 기존처럼 요청마다 거부합니다. |

## 3. 측정 결과

GB10(sm_121, driver 580.196.07), `mlxcel-server`, `--ctx-size` 없음, `temperature: 0`, `max_tokens: 256`. warm-up 요청 하나 뒤에 코드와 산문 prompt를 보내고, arm마다 서버를 새로 띄우며, classic A, DFlash, classic B 순서로 교차 실행했습니다. tok/s는 completion token 수를 요청 wall time으로 나눈 값입니다. Delta는 그 round의 classic 두 arm 평균과의 paired 비교이고, null은 (B - A)를 그 평균으로 나눈 값입니다.

### 3.1 Qwen4-35B-A3B (`qwen4-35b-a3b-oq4e-mtp` + `qwen4-35b-a3b-dflash2`, 폭 3, 기본 policy, 4 round)

| Prompt | Classic A | Classic B | Null % | DFlash | Delta % | 채택률 | Drafted round / classic step | 동일 |
|---|---|---|---|---|---|---|---|---|
| 코드 | 35.46 / 35.51 / 34.91 / 34.70 | 34.88 / 34.97 / 33.99 / 34.16 | -1.7 / -1.5 / -2.7 / -1.6 | 36.54 / 40.33 / 34.98 / 36.62 | +3.9 / +14.4 / +1.5 / +6.4 | 0.56 / 0.64 / 0.54 / 0.51 | 72/123, 125/3, 43/167, 56/143 | 4/4 |
| 산문 | 35.95 / 37.28 / 36.57 / 35.67 | 35.81 / 36.38 / 35.61 / 35.52 | -0.4 / -2.4 / -2.6 / -0.4 | 35.83 / 35.67 / 33.95 / 35.77 | -0.1 / -3.1 / -5.9 / +0.5 | 0.48 / 0.47 / 0.42 / 0.45 | 82/96, 58/160, 40/182, 32/195 | 4/4 |

구현의 마지막 commit에서 3 round를 더 측정한 결과는 코드 +21.4 / +23.0 / +11.3%, 산문 -1.7 / -2.4 / -1.0%였습니다. 이때 classic arm끼리의 차이는 코드 최대 14.9%, 산문 최대 4.2%였고, 응답 6개는 모두 byte 단위로 같았습니다.

### 3.2 Muse Glimmer 1.0 (drafter `muse-glimmer-30b-assistant`, `muse-glimmer-30b-dflash2`, 3 round)

probe가 두 drafter를 모두 거부합니다(assistant는 block 4, DFlash2는 block 8에서 verify 위치 0이 single-token chain과 다름). 따라서 아래 행은 drafter를 설정한 상태의 classic decode입니다.

| Target | Prompt | Classic A | Classic B | Null % | Assistant | Delta % | 동일 | DFlash2 | Delta % | 동일 |
|---|---|---|---|---|---|---|---|---|---|---|
| muse-glimmer-30b-4bit | 코드 | 12.32 / 12.63 / 12.41 | 12.33 / 12.37 / 12.43 | +0.1 / -2.1 / +0.2 | 12.01 / 12.60 / 12.44 | -2.6 / +0.8 / +0.2 | 3/3 | 12.56 / 12.40 / 12.55 | +1.9 / -0.8 / +1.1 | 3/3 |
| muse-glimmer-30b-4bit | 산문 | 12.41 / 12.64 / 12.48 | 12.53 / 12.36 / 12.54 | +1.0 / -2.2 / +0.5 | 12.19 / 12.73 / 12.55 | -2.2 / +1.8 / +0.3 | 0/3 | 12.47 / 12.35 / 12.44 | +0.0 / -1.2 / -0.6 | 0/3 |
| muse-glimmer-30b-optiq-4bit | 코드 | 10.46 / 10.14 / 10.36 | 10.22 / 10.27 / 10.45 | -2.3 / +1.2 / +0.8 | 10.31 / 10.31 / 10.25 | -0.3 / +1.1 / -1.5 | 0/3 | 9.97 / 10.27 / 10.39 | -3.6 / +0.7 / -0.2 | 3/3 |
| muse-glimmer-30b-optiq-4bit | 산문 | 10.56 / 10.28 / 10.33 | 10.34 / 10.17 / 10.49 | -2.0 / -1.0 / +1.5 | 9.93 / 10.31 / 10.29 | -5.0 / +0.9 / -1.1 | 3/3 | 10.30 / 10.35 / 10.43 | -1.5 / +1.3 / +0.1 | 3/3 |
| muse-glimmer-30b | 코드 | 4.07 / 4.17 / 4.14 | 3.99 / 4.15 / 3.97 | -1.9 / -0.3 / -4.2 | 4.03 / 4.05 / 4.14 | -0.1 / -2.5 / +2.2 | 3/3 | 4.13 / 4.17 / 4.08 | +2.5 / +0.3 / +0.8 | 3/3 |
| muse-glimmer-30b | 산문 | 4.11 / 4.18 / 4.16 | 4.02 / 4.16 / 3.77 | -2.1 / -0.4 / -9.7 | 4.07 / 4.13 / 4.12 | +0.2 / -0.8 / +4.0 | 3/3 | 4.11 / 4.13 / 4.08 | +1.0 / -1.0 / +2.9 | 3/3 |

### 3.3 Inkling 2 Mini (번들 DSpark drafter, 4 round, 한가한 host)

probe가 두 checkpoint 모두에서 block 8의 drafter를 거부합니다.

| Target | Prompt | Classic A | Classic B | Null % | Drafter 설정 | Delta % | 동일 |
|---|---|---|---|---|---|---|---|
| inkling-2-mini | 코드 | 12.60 / 12.12 / 12.17 / 12.58 | 11.90 / 12.73 / 12.46 / 12.37 | -5.7 / +4.9 / +2.4 / -1.6 | 12.01 / 11.56 / 11.77 / 11.60 | -2.0 / -6.9 / -4.4 / -7.0 | 4/4 |
| inkling-2-mini | 산문 | 12.39 / 12.21 / 12.69 / 12.28 | 12.02 / 13.69 / 13.17 / 12.13 | -3.0 / +11.5 / +3.7 / -1.2 | 12.04 / 11.88 / 11.98 / 11.28 | -1.3 / -8.3 / -7.4 / -7.6 | 4/4 |
| inkling-2-mini-4bit | 코드 | 14.58 / 13.53 / 13.61 / 15.83 | 13.91 / 14.53 / 14.13 / 15.32 | -4.7 / +7.1 / +3.7 / -3.3 | 14.72 / 13.59 / 13.77 / 14.34 | +3.4 / -3.2 / -0.7 / -7.9 | 4/4 |
| inkling-2-mini-4bit | 산문 | 15.73 / 13.66 / 14.05 / 14.94 | 13.95 / 14.75 / 14.25 / 15.02 | -12.0 / +7.7 / +1.4 / +0.5 | 13.67 / 13.38 / 14.27 / 14.07 | -7.9 / -5.8 / +0.8 / -6.0 | 4/4 |

native target은 8개 칸 모두에서 classic 두 arm의 평균보다 낮았습니다(-1.3에서 -8.3%). 따라서 dispatch를 제거해도, drafter가 거부된 서버는 drafter 없는 서버보다 몇 퍼센트 느릴 가능성이 있습니다. 원인은 확인하지 못했습니다(#4420).

## 4. Byte 동일성

- Qwen4: 표의 round에서 DFlash 응답 8개 중 8개, 구현의 마지막 commit에서 6개 중 6개가 classic 서버의 `message` 객체와 같습니다.
- Inkling 2 Mini와 Mini 4-bit: 모든 응답이 classic과 같습니다.
- Muse Glimmer: 36개 중 27개가 classic과 같습니다. 나머지 9개는 target, prompt, drafter 조합 12개 중 3개이며 모든 round에서 동일합니다(#4420). 변경 전에는 36개 중 11개가 달랐고 결과가 실행마다 바뀌었습니다.
- `dflash_burst_stages_on_the_real_checkpoint`(ignored 테스트, 실제 Qwen4 checkpoint): 폭 2, 3, 4, 8에서 logits row, tap row, rollback 이후 row의 차이가 없습니다.

## 5. 채택하지 않은 방법

| 방법 | 이유 |
|---|---|
| 더 느슨한 반복 규칙(폭 3 round가 token 2개만 내도 반복하고, 이득이 난 재시도가 backoff를 초기화) | classic arm이 일치한 유일한 round에서 코드 -5.3%, 산문 -5.8%. 폭 3 round 비용은 1.9~2.1 step입니다. |
| 폭 고정 또는 확대 | #4291에서 이미 측정했습니다. 폭 3 고정은 산문에서 14~29% 손실이고, 폭 8의 채택률은 코드 0.37, 영어 0.21입니다. |
| burst의 classic step에 decode graph replay 적용 | burst 전용 cache에서는 사용할 수 없습니다. classic 산문은 decode graph를 쓰면 36.8~36.9 tok/s, 쓰지 않으면 35.48 tok/s입니다(#4421). |
| 모든 폭 모드에 반복 규칙 적용 | 해당 target(row kernel을 쓰는 Inkling 2, 1세대 Inkling MTP)은 GB10에서 측정할 수 없습니다. |
| Inkling 2 격차의 원인을 decode graph로 보는 가설 | `MLXCEL_DECODE_GRAPHS=0` classic arm이 null 범위 안이었습니다. |

## 6. 완전히 충족하지 못한 기준

요구사항은 모든 행에서 DFlash가 classic에서 null arm 하한을 뺀 값 이상이어야 한다는 것이었습니다. 코드는 네 round 모두 classic보다 빠르고 세 round에서 null 하한을 넘었습니다. Qwen4 산문은 네 round 중 두 round는 하한 안이고 두 round는 하한 아래입니다. 2.4% 하한에 -3.1%, 2.6% 하한에 -5.9%입니다. 편차는 측정한 round 시간으로 결정하는 policy를 따릅니다. 남은 비용은 burst 안의 classic step입니다(#4421). Muse Glimmer와 Inkling 2 Mini는 GB10에서 drafting 자체를 하지 않습니다(#4419).

## 7. 리뷰와 검증

구현 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4438#issuecomment-8046376124))와 보안 및 성능 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4438#issuecomment-8047667233))에서 나온 지적은 branch에서 고쳤습니다. dispatch 제거를 Metal이 아닌 환경으로 제한했고, 실패하는 폭 2 probe를 `exact_listed_widths`로 테스트하며, 좁은 폭의 probe가 실패하면 burst는 계속 drafting한다는 로그를 남깁니다. layer 단위 제출과 반복 분기에는 전용 테스트를 추가했고, 폭 2의 시작 비용을 문서화했습니다. 보안 측면의 critical, high, medium 지적은 없습니다.

`360b189b0`에서 마무리 검증을 실행했습니다(GB10, release 테스트 binary, `--test-threads=1`, `MLX_ENABLE_TF32=0`, `gpu-lock` 사용). `mlxcel-core`의 `drafter::dflash` filter는 221개 통과, root의 `qwen4_exp`, `dflash`, `speculative`, `mtp_policy`, `scheduler_burst`, `scheduler_mtp_known_slower` filter는 735개 통과, 21개 ignored, 실패 0입니다(`--skip honest`). `cargo fmt --check`, `make verify-used-by`, `verify-env-var-docs`, `verify-report-layout`, `verify-reports-index`가 통과합니다. 실행하지 않은 것은 Metal, ROCm, 전체 `make verify-test-cuda` suite입니다.

## 8. 후속 작업

- #4419: Muse Glimmer와 Inkling 2의 CUDA verify를 정확하게 만들어 해당 조합이 drafting할 수 있게 합니다.
- #4420: Muse Glimmer 텍스트가 12개 조합 중 3개에서 여전히 다르고, drafter가 거부된 Inkling 2 Mini 서버가 drafter 없는 서버보다 몇 퍼센트 느립니다.
- #4421: burst의 classic step이 scheduler의 decode step을 쓰도록 하고, 이어받은 prefix에서도 drafting합니다.
