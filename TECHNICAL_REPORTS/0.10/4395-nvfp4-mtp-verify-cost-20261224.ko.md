# PR #4395 - Qwen4-Exp의 dense verify 행을 배치로 처리하고, 느린 NVFP4 MTP는 거부

**날짜**: 2026-12-24
**상태**: 완료 (#4336 종료)
**언어**: Rust, Markdown
**위험도**: 중간 (Qwen4-Exp의 CUDA verify 경로와, 특정 체크포인트 구성에 대한 서버의 MTP 정책을 바꿈)

## 요약

GB10에서 Qwen4-35B-A3B의 ModelOpt NVFP4 팩은 MTP를 켜면 classic decode의 약 0.6배 속도였습니다. verify 블록이 dense bf16 projection과 LM head를 한 행씩 곱한 것이 원인이었습니다. 이제 이 행들은 `gemv_rows` 커널을 거칩니다. 이 커널은 블록당 weight를 한 번만 읽으면서 decode와 같은 바이트를 냅니다. MTP는 classic의 약 0.91배까지 올라갔습니다. 그래도 이득은 아니므로, 서버는 이 구성에서 프로파일링 없이 시작 시점에 MTP를 거부하고 `mlxcel generate`는 경고를 출력합니다.

## 1. 문제

PR #4295는 NVFP4 팩에서 MTP가 오히려 느리다는 것을 측정했지만(acceptance 0.726에서 paired delta -9.83, -7.47, -11.90 tok/s), 원인을 프로파일링하지는 않았습니다. 이 팩은 routed expert만 양자화합니다. Metal이 아닌 환경에서 verify 블록은 단일 행 `gemv`의 바이트를 유지하려고 모든 dense projection, shared expert, LM head를 행마다 한 번씩 호출했습니다. 그래서 K행 블록은 각 weight를 K번 읽었습니다.

## 2. 비용 분석

GB10(CUDA sm_121), `MLX_ENABLE_TF32=0`, 77토큰 프롬프트, 5회 중앙값입니다. eval 한 번으로 실행한 verify forward 하나를 classic decode step 단위로 나타냈습니다(classic step은 변경 전 41.16 ms, 변경 후 40.65 ms).

| 폭 | 변경 전 (`MLXCEL_GEMV_ROWS=0`) | 변경 후 |
|---|---|---|
| 2 | 1.92 (79.15 ms) | 1.49 (60.56 ms) |
| 4 | 3.17 (130.47 ms) | 1.80 (72.98 ms) |
| 8 | 5.53 (227.79 ms) | 2.52 (102.53 ms) |

폭 4의 단계별 시간(ms)입니다. 각 항목은 40개 레이어 전체를 따로 평가했으므로, 합계는 단일 forward보다 큽니다.

| 단계 | 변경 전 | 변경 후 |
|---|---|---|
| GatedDeltaNet dense projection | 39.18 | 10.29 |
| Hyper-connection dense projection | 20.29 | 7.16 |
| LM head | 18.04 | 5.02 |
| QSA dense projection (여전히 행 단위) | 10.91 | 11.06 |
| Routed expert (NVFP4) | 11.24 | 10.95 |

dense 행의 비용은 폭에 비례해 늘었고 routed expert는 거의 일정했습니다. 변경 후에도 폭에 따라 늘어나는 것은 위치별 QSA attention과 GatedDeltaNet recurrence입니다. 전체 분석은 [이슈 코멘트](https://github.com/lablup/mlxcel/issues/4336#issuecomment-8020484634)에 있습니다.

## 3. 처리량: null arm과 paired delta

CLI, 코드 프롬프트, 256토큰, temperature 0입니다. 세 arm(classic A, classic B, MTP)은 순서를 돌려 가며 교차 실행했고, 세트마다 `gpu-lock`을 한 번만 잡았으며, 호스트에서는 다른 빌드가 함께 돌고 있었습니다. block 4에서 acceptance는 0.615입니다. 세트 1(1~3라운드)은 거부 로직을 넣기 전의 브랜치, 세트 2(4~7라운드)는 넣은 뒤의 브랜치입니다.

| 라운드 | Classic A | Classic B | MTP | Null (A - B) | MTP - classic 평균 | main의 MTP |
|---|---|---|---|---|---|---|
| 1 | 25.85 | 26.39 | 23.69 | -0.54 | -2.43 | 15.18 |
| 2 | 27.33 | 23.60 | 24.74 | +3.73 | -0.73 | 16.09 |
| 3 | 21.26 | 25.80 | 23.30 | -4.54 | -0.23 | 18.68 |
| 4 | 26.51 | 27.97 | 22.06 | -1.46 | -5.18 | - |
| 5 | 26.19 | 14.85 | 23.37 | +11.34 | +2.85 | - |
| 6 | 27.06 | 26.03 | 22.41 | +1.03 | -4.13 | - |
| 7 | 21.73 | 24.71 | 22.77 | -2.98 | -0.45 | - |

이슈 코멘트와 PR 본문에는 2라운드 값이 +0.28로 적혀 있지만, arm 값으로 계산하면 -0.73이며 위 표는 이 값을 씁니다. null arm은 -4.54에서 +3.73 tok/s까지입니다(5라운드의 호스트 이상치 제외). MTP가 같은 라운드의 더 빠른 classic arm을 이긴 적은 없습니다. 이상치를 뺀 평균은 MTP 23.19 tok/s, classic 25.42 tok/s로 약 0.91배입니다. main의 MTP와 비교하면 8.51, 8.65, 4.62 tok/s 빨라졌습니다.

## 4. 결정

- **배치 dense verify는 유지합니다.** `decode_equivalent_projection`과 `verify_rows`는 CUDA에서 `gemv_rows::try_linear` / `try_tied_head`를 사용하고, 커널이 적용되지 않으면(Metal, 다른 백엔드, 16행 초과, dtype 불일치, 활성 LoRA, `MLXCEL_GEMV_ROWS=0`) 행마다 한 번씩 호출합니다. shared expert도 같은 경로를 탑니다.
- **MTP가 이길 수 없는 곳에서는 거부합니다.** Metal이 아닌 환경에서 모든 레이어의 mixer projection이 dense이고 routed expert가 4비트 이하로 양자화되어 있으면 `Qwen4ExpModel::mtp_verify_slower_than_decode`가 값을 돌려줍니다. adaptive policy는 `KnownSlower` 거부로 확정합니다. 프로파일링이 없고, hint를 읽거나 쓰지 않으며, `samples: 0`과 함께 `decline_detail`에 이유를 담습니다. static gate(`MLXCEL_MTP_ADAPTIVE=0`)도 거부하고 CLI는 경고합니다. `MLXCEL_ENABLE_MTP_B1=1`로는 여전히 강제할 수 있습니다.
- **다른 구성으로는 넓히지 않았습니다.** FP8 빌드(8비트 expert)와 bf16 빌드(dense expert)는 측정하지 않았으므로 adaptive 프로파일링을 그대로 사용합니다.

## 5. 정확성

family 경로의 probe는 `Qwen4-35B-A3B-NVFP4`(21/21)와 `qwen4-35b-a3b-oq4e-mtp`(21/21)에서 세 가지 프롬프트 길이, drafter 폭 2~8 모두 통과합니다. 3절의 CLI 로그 24개(classic, 브랜치의 MTP, main의 MTP)는 통계와 경고 줄을 제거하면 생성 텍스트가 모두 같습니다.

## 6. 리뷰와 보안 검토에 따른 변경

구현 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4395#issuecomment-8023595369)): 거부 조건을 routed expert 4비트 이하로 좁혔고, `gemv_rows`에서 복사한 LoRA와 bias 로직을 `try_linear` / `try_tied_head`로 바꿨으며, 중복 projection 헬퍼를 지웠습니다. known-slower pairing에는 hint store를 주지 않고, CLI 경고는 probe를 통과한 경우에만 바이트 동일성을 말합니다. probe 결과에 의존하던 테스트를 고쳤고, 거부 조건을 `qwen4_exp_verify_cost.rs`로 옮겼습니다. 보안/성능 리뷰([코멘트](https://github.com/lablup/mlxcel/pull/4395#issuecomment-8024489529)): critical, high, medium 발견은 없었습니다. 문서의 범위를 CUDA와 LM head로 바로잡았고(이 팩의 head는 tied가 아님), ignored 프로파일링 테스트가 잘못된 환경 변수 값에 panic하지 않게 했습니다.

## 7. 검증

**최종 바이너리(head `828d3aa14`)의 서버 확인.** GB10에서 새 `MLXCEL_CACHE_DIR`로 `--ctx-size` 없이 `mlxcel-server -m models/Qwen4-35B-A3B-NVFP4 --model-draft models/Qwen4-35B-A3B-NVFP4`를 띄우고 temperature 0 chat 요청 두 개를 보냈습니다(둘 다 HTTP 200). block 4에서 exactness probe가 통과한 뒤 로그에 `declining ... without profiling`이 남았습니다. `/v1/internal/mtp-policy`는 요청 전과 후 모두 `state: settled`, `verdict: decline`, `mtp_enabled: false`, `samples: 0`이었고 `decline_detail`에 이유가 담겼습니다. speculative burst는 한 번도 실행되지 않았고(burst 로그 0줄), 캐시 디렉터리에 `mtp-policy` hint는 생기지 않았습니다.

GB10, CUDA release 빌드, `--test-threads=1`, `MLX_ENABLE_TF32=0`: 보안 검토의 필터 lib 테스트(`qwen4_exp gated_delta speculative_exactness mtp_policy scheduler_mtp_known_slower gemv_rows --skip honest`)는 450개 통과, 0개 실패, 16개 ignored였습니다. 마무리 시점에 `cargo clippy --release --features cuda --lib --tests -- -D warnings`, `cargo fmt --check`, `make verify-used-by`, `make verify-env-var-docs`는 모두 통과했습니다.

실행하지 않은 항목: Apple Silicon(Metal 경로는 바뀌지 않았고 커널과 거부 로직 모두 Metal에서는 꺼져 있음), FP8 체크포인트(MoE 블록 테스트만 실행), 서버 처리량, bins 테스트와 integration 테스트.

## 8. 후속 조치

- verify 비용을 더 줄이려면 QSA projection을 위치별 루프 밖에서 배치하고, 그다음 GatedDeltaNet recurrence를 다뤄야 합니다.
- `src/server/batch/mtp_policy.rs`는 1,539줄로 `docs/code-guidelines.md`의 1,500줄 기준을 넘었습니다. 분리는 별도 리팩터링입니다.
