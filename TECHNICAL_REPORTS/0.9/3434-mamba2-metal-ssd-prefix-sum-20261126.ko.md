# 기술 보고서: PR #3434 - Mamba2 SSD 스캔의 reduce_window 누적합 교체

**작성일**: 2026-11-26
**상태**: 머지됨 (`db3a2314`, #3343 종료, 에픽 #564의 일부). 헤드 `f3c771e3`에서 IREE-Metal(Apple M1 Ultra), IREE-CUDA(GB10), IREE-ROCm(gfx1151) 검증 완료, 이후 문서 전용 후속 커밋
**언어**: Rust, Python, StableHLO/MLIR
**위험도**: 중간 (모든 백엔드에서 모든 recurrent 계열의 prefill 그래프가 바뀜)

## 요약

#3343은 Mamba2 SSM 경로를 IREE-Metal에서 검증하는 이슈였다. 첫 실행에서 운영 경로인 chunked SSD prefill이 Metal에서 깨져 있었다. `y`가 NaN으로 나오고 최종 상태 `h`가 기준 최대값 0.10에 대해 0.74만큼 틀렸으며, 같은 입력을 `local-task`에서 돌리면 통과했다. 원인은 prefix-sum 형태의 `stablehlo.reduce_window`를 IREE-Metal이 잘못 컴파일하는 것이다. 이 PR은 chunked 스캔의 두 누적합을 모든 장치에서 `slice`, `pad`, `add`로 이루어진 log-depth f32 체인으로 바꿨다. 그 결과 Metal의 f32 게이트는 전부 정확히 일치하고, f16 경로에는 문서화된 near-tie가 하나 있으며, CUDA와 ROCm 재검증도 이전 기록과 같은 결과로 통과했다. 비용은 CUDA에서 SSM 레이어 하나의 prefill 기준 약 22~26%, ROCm에서 전체 모델 prefill 기준 약 3%이며 decode에는 영향이 없다.

## 1. 문제 정의

### 1.1 배경

에픽 #564는 SSM과 하이브리드 아키텍처를 OpenXLA/IREE 백엔드로 가져오는 작업이다. Mamba2 경로는 ROCm(#3339, #3340)과 CUDA(#3342)에서 검증되어 있었다. Metal은 별도의 lowering 타깃(`metal-spirv`)이고, bf16을 lowering할 수 없으며, 현실적으로 f16이 낮은 정밀도의 기본 선택이 되는 장치다.

### 1.2 무엇이 실패했나

실제 130M 믹서 차원에서 단일 레이어 probe(`examples/xla_ssm_probe.rs`, 기준은 `spike/openxla/ssm_oracle.py`)를 돌린 결과다.

| case | `local-task` f32 | `metal` f32 | `metal` f16 |
|---|---|---|---|
| decode B=1 | 통과 | 통과 | f16 반올림 오차만 |
| padded prefill 224/256 | 통과 (`y` 3.3e-6) | `y` NaN, `h` 0.742 | `y`, `h` NaN |
| full prefill 256/256 | 통과 | `h` 0.811 | `y` 3.311, `h` 8.7e28 |
| `K-1`보다 짧은 prefill | 통과 | `h` 1.1e-2 | `h` 1.9e-2 |

같은 입력에서 `associative`와 `sequential` 스캔 형태는 Metal에서도 통과했다. 그래서 결함은 chunked SSD lowering에 국한된다는 것을 알 수 있었다.

### 1.3 근본 원인

첫 가설은 `exp_segsum`의 `-inf` 마스크였다(Metal 코드 생성이 무한대가 없다고 가정한다는 추측). 이 가설은 틀렸다. `-inf`를 `-1e30`으로 바꾸거나 마스크 전에 `exp`를 취해도 Metal 오차가 네 자리까지 똑같았고(`h` 7.422e-1), 수정된 그래프도 여전히 `-inf` select를 쓰면서 통과한다.

`iree-run-module`로 `local-task`와 `metal`의 중간값을 비교해 범위를 좁혔다. 첫 `reduce_window`의 입력은 2.5e-7까지 일치하는데 출력은 1.4만큼 어긋났다. IREE는 왼쪽 패딩된 prefix-sum `reduce_window`를 `iree_linalg_ext.scan`으로 바꾸고(`--compile-to=input`으로 확인 가능), IREE-Metal은 rank 2 이상의 텐서에서 이 연산에 엉뚱한 값을 돌려준다. mlxcel 코드 없이 독립 모듈로도 재현된다. rank 1은 폭 8과 128에서 정확하지만 `[3,3]`, `[128,4]`, `[4,128]`, `[2,128,4]`, `[2,4,128]`, `[4,3,3]`은 모든 축에서 틀렸다(max-abs 1.5~28). IREE-Metal의 어느 단계에서 깨지는지는 밝히지 못했다. `[3,3]`에 대해 생성된 SPIR-V는 정상으로 보인다.

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `emitter/ssm_scan.rs` | 새 함수 `shift_along`과 `prefix_add`. `ceil(log2(len))` 단계의 shift(slice + pad)와 add로 만든 inclusive f32 누적합이다. 청크별 누적 감쇠 `acum`과 `exp_segsum` 안의 마스크된 구간합(청크 내부와 청크 단위 모두)에 쓴다. |
| `emitter/builder.rs` | 다른 호출자가 없던 `Builder::reduce_window_prefix_add` 제거. |
| `emitter/ssm.rs` | 문서 참조 갱신. |
| `emitter/ssm_tests.rs` | `ssm_prefill_never_emits_reduce_window`, `prefix_add_is_a_log_depth_f32_shift_chain` 추가, `assert_lowerable` 금지 목록에 `reduce_window` 추가. |
| `assets/nemotron_h/*`, `assets/falcon_h1/*` | 하이브리드가 같은 스캔을 쓰므로 prefill golden을 의도적으로 재생성. 바뀐 것은 예상한 교체뿐이다(그래프마다 `reduce_window` 6개 제거, slice/pad 단계 32개 추가). Mamba1 golden은 바이트 단위로 동일. |
| `spike/openxla/oracle_continuation.py` | 선택 옵션 `--top2`: 단계마다 oracle의 top-1과 top-2 logit 차이를 기록. 기본 출력은 그대로. |
| `spike/openxla/near_tie_check.py`, `test_near_tie_check.py` | 스트림을 첫 divergence로 판정. 종료 코드 0 일치, 3 near-tie, 1 불일치, 2 사용 오류(빈 스트림, 잘못된 oracle, 단어 중간의 텍스트 divergence, 로컬이 아닌 tokenizer 경로). 모델 없이 도는 단위 테스트 12개. |
| `examples/xla_oracle_check.rs` | 첫 divergence 지점의 gap을 출력. 종료 상태는 그대로 엄격. |
| `spike/openxla/FINDINGS_ssm.md`, README | IREE-Metal 섹션, CUDA/ROCm 재검증 섹션, near-tie 도구 문서. |

15개 파일, +2771/-1852. 거의 전부가 재생성된 golden 네 개다.

## 3. 기술적 선택과 그 이유

### 3.1 `reduce_window` 대신 shifted-add 체인

`prefix_add`는 Hillis-Steele 방식의 inclusive 스캔이다. 단계 `s = 1, 2, 4, ...`마다 현재 누적값에, 스캔 축을 따라 `s`만큼 민 복사본(비워진 자리는 0)을 더한다. 모든 IREE 타깃에서 올바르게 lowering되는 `slice`, `pad`, `add`만 쓰고, recurrence에 필요한 f32 누적을 유지한다(입력이 f32인지 assert한다). 운영 청크 크기 128에서는 `acum`에 7단계, 청크 내부 구간합에 7단계, 청크 단위 구간합에 `ceil(log2(nc+1))`단계(capacity 4096에서 6단계)가 필요하다. 길이가 1이면 단계를 하나도 만들지 않는다.

`exp_segsum`의 구성은 바뀌지 않았다. 여전히 HF의 `segment_sum`처럼 누적합의 차가 아닌 마스크된 누적합으로 계산하므로, 대각선 근처 원소에 상쇄 오차가 생기지 않는다.

### 3.2 Metal 전용 게이트 대신 장치 공통

Metal 전용 게이트를 두면 다른 백엔드는 바이트 단위로 동일하게 남아 재검증이 필요 없었을 것이다. 이 PR은 대신 새 형태를 모든 장치에 적용했다. 이유는 세 가지다. 장치마다 코드 경로가 하나로 유지되고, 이미 검증된 수치와의 차이는 덧셈 순서뿐이며, 비용은 추정이 아니라 측정으로 확인했다. 예전 순차 누적과 비트 단위로 같은 형태를 만들려면 O(Q^3) pooling이나 128단계 unroll이 필요했는데, 둘 다 받아들일 수 없었다. 사용자는 장치 공통 형태를 택했고, 머지 전에 CUDA와 ROCm 재검증을 받았다. CUDA prefill 처리량이 목표가 되면, shifted-add를 `metal`에만 적용하고 나머지 장치에서는 `reduce_window`를 되살리는 대안이 있다.

### 3.3 f16 near-tie 규칙은 느슨한 게이트가 아니라 도구로

이슈의 f16 기준은 "oracle과 갈라지는 모든 지점이 near-tie(top-2 logit gap 0.01 미만)일 것"이다. 기존에는 logit gap을 보고하는 도구가 없었다. 이 PR은 `xla_oracle_check`나 `validate_arch.sh`를 완화하지 않고 기존 종료 상태를 모두 엄격하게 둔 채, 별도의 판정 도구를 추가했다. 첫 divergence만 의미가 있다. 그 뒤의 토큰은 모두 다른 prefix를 조건으로 생성되기 때문이다. 텍스트 입력으로는 토큰 경계를 알 수 없으므로, 단어 중간에서 갈라지면 모호하다고 보고하고 token id를 요구한다.

## 4. 결과

### 4.1 Metal (Apple M1 Ultra, IREE 3.12.0rc20260721)

| 게이트 | f32 | f16 |
|---|---|---|
| probe, 실제 차원, 3584/4096 포함 5개 case | 모두 5e-5 이내 (최악 `y` 1.5e-6, `h` 2.0e-6) | NaN 없음, `y` 7.7e-4~1.6e-3, `local-task` f16과 1% 이내 |
| `ssm_gate.sh` tiny 믹서 | 수정 전 6/11, 수정 후 11/11 | f32 허용 오차가 적용되지 않음 |
| `validate_arch.sh --batch 4 --requests 8 --maxcap 24` | exit 0 | `--skip-structural`로 exit 0 |
| CLI 40토큰, 프롬프트 5개 | 5/5 토큰 일치 | 4/5 일치, near-tie 1건 (토큰 14, gap 0.004593) |
| 서버, 동시 `/v1/completions` 4개 | 4/4 CLI와 일치 | 3/4 CLI와 일치, oracle 대비 4/4 일치 |

생성된 f16 그래프에서 스캔 contraction과 누적합 add는 모두 f32로 남는다. f16 피연산자를 받는 것은 `in_proj`와 `out_proj`뿐이다.

### 4.2 CUDA와 ROCm 재검증

두 백엔드 모두 Mamba2, Nemotron-H, Falcon-H1의 모든 게이트를 이전 기록과 같은 결과로 통과했다(`ssm_gate.sh` 11/11, `validate_arch.sh` exit 0, CLI 토큰 일치, 서버와 CLI 일치). CUDA의 probe `y` 오차는 #3342 표와 같고, `h`는 마지막 비트에서만 움직인다.

| 백엔드 | capacity 4096 prefill | 이전 | 이후 |
|---|---|---:|---:|
| `cuda` | 단일 레이어, warm 중앙값 | 0.073 s (merge-base) / 0.076 s (main) | 0.089 s / 0.096 s (+22~26%) |
| `hip` | 단일 레이어 | 0.089~0.092 s | 0.094~0.096 s (+4%) |
| `hip` | 전체 모델, 3584토큰 | 3.51 s | 3.63 s (+3.2%) |

두 측정 사이에서 decode logit은 비트 단위로 같다.

## 5. 한계와 남은 일

- IREE-Metal의 잘못된 컴파일 자체는 upstream에 보고하지 않았고, IREE 안의 어느 단계에서 깨지는지도 밝히지 못했다. 독립 `[3,3]` 재현 모듈이 있으므로 짧은 upstream 보고를 만들 수 있다. rank 2 이상에서 prefix-sum `reduce_window`를 쓰는 다른 emitter 경로가 생기면 Metal에서 같은 버그에 노출된다. 머지 시점의 호출자는 SSM 스캔뿐이었다.
- CUDA prefill 비용(레이어당 +22~26%)은 최적화하지 않고 수용했다.
- Mac 호스트의 workspace 게이트에서 root crate의 Metal 바이트 동일성 테스트 두 개가 실패한다(`deepseek_v2::verify_tests::without_the_scope_a_block_differs_from_the_chain_on_metal`, `inkling2::speculative::tests::the_verify_block_matches_the_chain_on_metal`). `main`에서도 똑같이 실패하고, 실패하는 테스트 바이너리는 `mlxcel-xla`를 링크하지 않으므로 이 PR과 무관하다. 아직 이슈로 등록되지 않았다.
- #3429(IREE v3.14.0 업그레이드)는 이 PR 뒤로 순서를 잡아, 여기의 Metal 결과를 예전 버전 기준선으로 쓴다. 그 재검증에서 v3.14.0이 rank-2 스캔을 여전히 잘못 컴파일하는지 다시 확인해야 한다.

## 6. 학습 포인트

- 가설 위에 쌓기 전에, 가설을 가를 수 있는 가장 싼 실험부터 한다. `-inf` 가설은 그럴듯했고 NaN과도 맞았지만, 한 줄짜리 치환(`-1e30`)에서 오차가 네 자리까지 그대로였고 그것으로 끝났다.
- 같은 StableHLO의 중간값을 두 IREE 타깃에서 `iree-run-module`로 비교하면 백엔드의 잘못된 컴파일 위치를 빨리 좁힐 수 있다. 입력은 일치하는데 출력이 어긋나는 첫 연산이 원인이다.
- 스캔 형태 넷 중 셋에서 통과하고 하나에서만 실패하는 probe는 수학이 아니라 특정 연산의 lowering을 가리킨다.
- 백엔드 고유 버그를 장치 공통으로 고치면 비용은 모든 백엔드에 떨어진다. 머지 전에 그 백엔드들에서 측정해야 하며, 이번에는 CUDA와 ROCm에서 측정했다.

## 관련 커밋

- `995f2bb1` fix(xla): replace the reduce_window cumsum in the Mamba2 SSD scan
- `babf2d12` test(xla): report the oracle top-2 logit gap at a first divergence
- `20c05816` docs(xla): record the Mamba2 IREE-Metal validation
- `44ac2d17` docs(xla): name the hybrids that share the SSD prefix sum
- `417c5e45` fix(xla): harden near-tie text matching and correct Metal f16 findings row
- `f3c771e3` fix(xla): harden near_tie_check inputs and document the near-tie tooling
- `7a736a82` docs(xla): record CUDA and ROCm re-validation of the SSD prefix sum
- `d06e1dd5` test(xla): add the main-based CUDA prefill timing for the SSD scan
- 스쿼시 머지: `db3a2314`

## 검증

- Mac 호스트의 `make verify`: 위의 기존 root crate 테스트 두 개를 빼고 모든 검사 통과(17045 통과, 2 실패, 두 실패 모두 `main`에서도 재현).
- `f3c771e3`의 원격 CI: `OpenXLA feature compile`을 포함해 성공. 이후 커밋은 `FINDINGS_ssm.md`만 수정.
- `mlxcel-xla`의 `emitter::ssm`, `emitter::recurrent`, `validation::tests`에 대한 `cargo test --profile test-fast -p mlxcel-xla --lib`, `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings`, `cargo clippy --features xla-iree --example xla_oracle_check -- -D warnings`, `python3 -m unittest spike/openxla/test_near_tie_check.py`.
- 장치별 증거: PR #3434의 ROCm(gfx1151)과 CUDA(GB10) 댓글, `spike/openxla/FINDINGS_ssm.md`.
