# 기술 보고서: PR #4388 - CUDA에서 Qwen4 DFlash drafting

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4291을 닫음)
**언어**: Rust, 문서
**위험도**: 낮음 (Metal이 아닌 backend에서만 동작이 바뀌며, 시작 시의 exactness probe를 거친다)

## 요약

`mlxcel-server`가 CUDA에서도 Qwen4-35B-A3B(`qwen4_exp`)의 DFlash drafting을 실행한다. MTP가 이미 쓰는 block-versus-chain probe가 실행 중인 backend에서 폭별로 판정하며, CUDA kernel 수정은 필요하지 않았다. temperature 0의 응답은 classic decode와 바이트 단위로 같다. 남는 제약은 속도다. GB10에서 drafter는 코드 프롬프트에서 몇 퍼센트 빠르고 영어 산문에서는 느리므로, Metal이 아닌 backend에서는 round마다 probe한 폭과 1행 classic 스텝 가운데 하나를 고른다.

## 1. 문제 정의

#4228은 CUDA에서 MTP와 prompt lookup을 켰지만, 이 target의 DFlash는 `mlxcel_core::metal_is_available()` 조건 뒤에 남겨 두었다. DFlash verify block은 MTP verify forward에 `MixedHiddenDFlash2` drafter가 읽는 hidden-state tap 캡처를 더한 것인데, tap과 drafter는 CUDA에서 측정한 적이 없었다. probe는 logit만 비교하고, tap이 틀려도 출력은 그대로인 채 acceptance만 낮아지므로 tap은 따로 확인해야 했다.

## 2. 측정 결과

하드웨어: GB10 (sm_121), driver 580.196.07, `MLX_ENABLE_TF32=0`. target은 `models/qwen4-35b-a3b-oq4e-mtp`, drafter는 `models/qwen4-35b-a3b-dflash2`(`RadixArk/Qwen4-35B-A3B-Dflash2`의 `cb9d9b2`, tap layer 19, 23, 27, 31, 35)다. 서버 실행에는 `--ctx-size`를 주지 않았다.

### 2.1 폭별 단계

`MLXCEL_REQUIRE_MODELS=1`로 실행한 ignored 테스트 `dflash_burst_stages_on_the_real_checkpoint`의 결과다. 거절된 폭도, 달라진 단계도 없다.

| 폭 | verify forward (probe) | verify logit이 다른 행 | tap 캡처가 다른 행 | rollback 뒤 logit / tap이 다른 행 |
|---|---|---|---|---|
| 2 | 바이트 동일 | 없음 | 없음 | 없음 / 없음 |
| 3 (기본) | 바이트 동일 | 없음 | 없음 | 없음 / 없음 |
| 4 | 바이트 동일 | 없음 | 없음 | 없음 / 없음 |
| 8 | 바이트 동일 | 없음 | 없음 | 없음 / 없음 |

prefill 캡처는 구조상 classic 분할을 그대로 쓰므로 폭과 무관하다. drafter forward는 acceptance에만 영향을 주며 서버 실행에서 확인했다.

### 2.2 Tap 캡처 테스트

`dflash_verify_taps_match_chained_steps`는 작은 dense fixture와 packed fixture를 폭 2, 3, 4, 8에서 `QmvWideOff` 아래 실행하고, probe가 허용한 폭에서 verify block의 tap이 1행씩 이어 실행한 캡처와 비트 단위로 같은지 확인한다. packed fixture는 행 묶음을 측정한 환경(Metal, sm_121)에서, dense fixture는 Metal이 아닌 환경에서만 probe 통과를 요구한다. Metal에서는 float32 matmul이 여러 행과 1행에 서로 다른 kernel을 쓰기 때문이다. verify tap을 prefill 형태로 합치는 변형을 넣으면 GB10에서 실패한다(dense, 폭 2, tap layer 1).

### 2.3 서버

프롬프트 2개, `temperature: 0`, `max_tokens: 256`. 폭 3과 폭 8 모두에서 `message` 객체 전체(`content`와 `reasoning_content`)가 drafter 없는 서버의 응답과 같다. 폭 3의 burst 로그(코드, 영어 순):

```
DFlash diagnostics block_size=3 rounds=104 proposed_tokens=208 accepted_tokens=151 acceptance_rate=0.7259615384615384 emitted_per_verify=2.451923076923077
Speculative burst completed prompt_tokens=50 generated_tokens=256 burst_ms=8018 cancelled=false
DFlash diagnostics block_size=3 rounds=125 proposed_tokens=250 accepted_tokens=130 acceptance_rate=0.52 emitted_per_verify=2.04
Speculative burst completed prompt_tokens=37 generated_tokens=256 burst_ms=8610 cancelled=false
```

폭 8의 acceptance는 코드 0.37, 영어 0.21이다. 폭 8 서버(코드 프롬프트, 60토큰)는 15 round와 accepted draft 44개 뒤에 `finishing with classic steps width=2 probed=Some([8])`를 기록했고, 응답은 classic 서버와 같다.

### 2.4 처리량

폭 3, 256토큰, 요청 wall time 기준 초당 completion 토큰이다. 같은 바이너리로 3 round짜리 set 2개를 interleave했고, round마다 arm 4개(classic A, `MLXCEL_DFLASH_ADAPTIVE_WIDTH=0`으로 폭 고정, 기본 정책, null arm인 classic B)를 각각 새 서버에서 실행했다. 다른 빌드와 CI 작업이 호스트를 함께 썼다. 증감은 같은 round의 classic 두 arm 평균과 짝지어 계산했다.

| 프롬프트 | Classic (tok/s) | 폭 고정 | 기본 정책 |
|---|---|---|---|
| 코드 (acceptance 0.73) | 34.35 / 34.28 / 34.62 / 34.47 | +6.6 / +8.1 / -5.2 / +8.7 % | +1.9 / +3.7 / +4.5 / +2.6 % |
| 영어 (acceptance 0.45) | 35.80 / 36.05 / 35.41 / 34.44 | -19.5 / -29.4 / 제외 / -14.0 % | -10.0 / -7.8 / -7.2 / -0.9 % |

선별을 검토할 수 있도록 제외한 round를 적는다.

- 코드: classic 두 arm이 3.5% 넘게 어긋난 round 2개(set 1의 round 3, set 2의 round 1).
- 영어: 같은 이유로 set 2의 round 1, 그리고 set 1의 round 3. 후자는 classic arm끼리는 일치하지만(35.74와 35.32) 그 round의 기본 정책 서버가 느렸다(코드 요청 20.63 tok/s, classic 스텝이 약 28 ms가 아니라 44~66 ms). 이 round의 영어 결과는 폭 고정 -17.9%, 기본 정책 -24.7%였다.
- 표에서 제외한 영어 폭 고정 값은 호스트에서 멈칫한 실행(14.1 tok/s)이다.

폭 3의 verify round는 61~66 ms이고 classic 스텝은 27~30 ms로 classic decode 스텝과 같다. 기본 정책에서는 대부분이 classic 스텝이며 요청당 11~58 round만 draft한다(코드에서 더 많고, 위의 느린 서버는 82 round를 draft했다). 두 set의 모든 응답은 classic decode와 같다. 정책 적용 전의 이 PR 첫 측정에서는 폭 고정이 코드에서 평균 약 -10%였고(호스트 잡음으로 보이는 -24% round 포함), 산문은 모든 set에서 폭 고정이 느렸다.

## 3. 기술적 결정

| 결정 | 이유 | 기각한 대안 |
|---|---|---|
| Metal 조건을 없애고 probe에 맡긴다 | verify forward는 MTP forward이고, tap은 전용 테스트와 실제 체크포인트 단계 테스트로 확인한다 | CUDA 전용 허용 목록 추가 |
| Metal이 아니면 요청 폭만 verify한다 | gate가 그 폭만 probe한다 | 토큰 예산으로 좁아진 마지막 round를 probe하지 않은 폭으로 verify |
| Metal이 아니면 acceptance 기반 폭 정책을 쓴다 (#3410, #4260) | 폭을 고정하면 산문이 classic decode보다 14~29% 느렸다 | 폭 고정, 또는 Muse Glimmer와 Inkling 2도 쓰는 `width_policy.rs` 수정 |
| Metal은 그대로 둔다 | #4291은 Metal 동작 유지를 요구하고 Metal 호스트가 없었다 | Metal에도 probe한 폭 목록 적용 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/server/batch/dflash_target.rs` | `exactness_allows`의 Metal 조건 제거, Metal이 아니면 `b1_probed_widths`가 요청 폭을 반환 |
| `src/models/qwen4_exp_dflash.rs` | `adapts_over_probed_widths`가 true를 반환 |
| `src/models/qwen4_exp.rs` | `Used by:` 주석 |
| `src/models/qwen4_exp_dflash_tests.rs` | tap 일치, 정책 연결, classic 스텝 일치 테스트 |
| `src/models/qwen4_exp_rollback_tests.rs` | gate 테스트가 모든 backend에서 MTP probe를 따르고 probe한 폭을 고정 |
| `src/models/qwen4_exp_dflash_checkpoint_tests.rs` | 실제 체크포인트 단계 테스트(ignored) |
| `docs/supported-models.md`, `docs/environment-variables.md` | CUDA 지원, fallback, GB10 수치 |

### 리뷰에서 바뀐 점

- arm의 `b1_probed_widths`가 `None`이어서, 토큰 예산으로 좁아진 마지막 round가 Metal이 아닌 환경에서 probe하지 않은 폭으로 verify됐다. 이제 classic 스텝으로 마무리한다.
- tap 테스트가 Metal에서 dense fixture의 통과를 요구했고 `qmv_wide`를 켠 채 실행됐다. 이제 gate 테스트 둘 다 `QmvWideOff` 아래 실행하고, 실제 체크포인트 테스트는 `mlx_test_guard`를 잡는다.
- 폭을 고정하면 산문에서 classic decode보다 느려서 target이 폭 정책을 쓰도록 했다. `the_classic_step_of_the_round_loop_matches_a_decode_step`이 정책의 classic 스텝의 logit과 tap이 일반 1행 forward와 같은지 확인한다.

## 5. 검증

- GB10: `qwen4_exp` 필터 319개, `dflash` 필터 78개 통과(`--test-threads=1`, `MLX_ENABLE_TF32=0`, `--skip honest`). 실제 체크포인트 단계 테스트 통과.
- `cargo clippy --release --features cuda --lib --tests -- -D warnings`와 `cargo fmt --check` 통과.
- 실행하지 않음: Metal, ROCm. Metal 코드 경로는 바뀌지 않았지만 새로 만들거나 고쳐 쓴 fixture 테스트는 Metal에서 실행하지 않았다.

## 6. 남은 항목

- 기본 정책에서도 산문은 정상 round 기준으로 classic decode보다 최대 10% 느리다. 남은 손실은 `width_policy.rs`의 acceptance prior와 재시도 backoff에서 나오며, 이 파일을 공유하는 다른 계열에서 따로 측정해야 한다.
- Metal이 아닌 환경에서 폭 2도 probe하면 산문에서 정책이 draft할 수 있지만 시작 시 probe가 하나 늘어난다.
- Metal에서는 토큰 예산으로 좁아진 폭이 #3771 이후처럼 자체 probe 없이 verify된다.
- DFlash burst는 끝까지 실행되며 동시에 들어온 classic 행을 기다리게 한다. 모든 DFlash arm의 문서화된 동작이다.
