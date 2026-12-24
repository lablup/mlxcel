# 기술 보고서: PR #4367 - Inkling 2의 정확성 보장을 row kernel이 있는 환경으로 한정

**작성일**: 2026-12-24
**상태**: 완료, 머지 전 보고서 기록 (#4205를 닫음)
**언어**: Rust, 문서
**위험도**: 낮음 (Metal이 아닌 환경에서는 Inkling 2의 prompt lookup을 거부한다. Metal의 기본 설정 동작은 그대로다)

## 요약

Inkling 2는 어떤 환경에서든 speculative verify block의 결과가 토큰을 하나씩 디코딩한 결과와 바이트 단위로 같다고 보장해 왔다. 그러나 이 보장의 근거인 row-invariant matvec은 Metal에만 있다. CUDA에서는 측정한 모든 width에서 결과가 달랐으므로, 이제 이 kernel이 동작하는 환경에서만 보장한다. Metal이 아니면 prompt lookup을 거부하고, DSpark burst는 요청된 width를 그대로 쓴다.

## 1. 문제 정의

모델은 `MLXCEL_INKLING2_KERNELS`만 보고 row kernel 사용 여부를 정했고, `supports_speculative_verify_rewind`와 `exact_at_every_verify_width`는 항상 `true`를 반환했다. 앞의 플래그는 prompt lookup을 허용하는데, prompt lookup에는 정확성 probe가 없다. 뒤의 플래그가 켜져 있으면 DSpark round loop가 probe로 확인하지 않은 width도 고를 수 있다. Inkling 1의 같은 문제는 PR #4137에서 고쳤다.

## 2. 측정 결과

GB10, `probe_block_chain_exactness`. 이슈는 먼저 측정하고, 결과가 다른 width가 있을 때만 제한하도록 정했다. 모든 경우에 block의 position 0부터 결과가 달랐고, 환경 변수를 설정하지 않았을 때와 `0`일 때의 바이트 수도 같았다.

| 모델 | position당 바이트 | width 2 / 4 / 8 / 16에서 다른 바이트 수 |
|---|---|---|
| Tiny, 1 pass | 120 | 23 / 27 / 25 / 26 |
| Tiny, 3 pass | 120 | 25 / 28 / 31 / 32 |
| `inkling-2-mini` (native) | 800,232 | 551,417 / 551,417 / 459,064 / 459,064 |
| `inkling-2-mini-4bit` | 400,116 | 71,838 / 71,838 / 91,165 / 91,165 |

경우별로 처음 달라지는 layer는 PR 본문에 있다.

이 차이는 실제 출력에도 나타난다. 제한이 없으면 native Mini에서 `--prompt-lookup`으로 생성한 greedy 200토큰이 일반 디코딩과 다르다. 4-bit 모델은 시험한 프롬프트 하나에서 같은 텍스트를 냈다.

## 3. 기술 결정

| 선택지 | 평가 |
|---|---|
| 보장을 유지하고 CUDA에서 결과가 같은지 확인하는 테스트를 추가 | 측정 결과에 따라 기각: 결과가 같은 width가 없다 |
| `inkling2_kernels::available()`을 조건으로 사용 | 이슈에서 기각: 정확성은 Mini용 kernel 세 개가 아니라 row-invariant matvec에 달려 있다 |
| CUDA에서도 결과가 정확히 같게 만듦 | 이 PR의 범위 밖 |
| **채택: `kernels::enabled() && row_invariant::available()`** | Inkling 1과 같은 조건. 환경 변수로는 kernel을 끌 수만 있다 |

## 4. 구현

| 파일 | 변경 |
|---|---|
| `src/models/inkling2.rs` | 조건 추가, `row_kernel_enabled()` 추가 |
| `src/models/inkling2/runtime.rs`, `src/models/inkling2_speculative.rs` | 두 플래그가 `row_kernel_enabled()`를 반환한다. 이미지-언어 모델도 이 값을 따른다 |
| `src/models/inkling2/tiny_tests.rs` | 텍스트 모델과 이미지-언어 모델을 확인하는 새 테스트 |
| `src/models/inkling2_speculative_tests.rs` | Metal용 정확성 테스트가 두 플래그도 확인한다 |
| `src/models/inkling2/exactness_diag_tests.rs` | tiny 모델 진단이 네 width를 모두 돌고 판정을 출력한다 |
| `docs/environment-variables.md`, `docs/supported-models.md` | kernel이 꺼져도 결과가 정확하다는 설명을 바로잡음 |

## 5. 검증

GB10, CUDA에서 실행했다.

- 새 테스트는 제한이 없으면 실패하고, 있으면 통과한다. 이름에 `inkling`이 들어간 테스트: 220개 통과, 4개 ignored.
- 제한을 넣으면 두 Mini 체크포인트 모두 `--prompt-lookup`을 거부하며, `MLXCEL_INKLING2_KERNELS=1`이어도 마찬가지다. 일반 디코딩의 텍스트는 제한 유무와 관계없이 같다.
- 체크포인트에 포함된 DSpark drafter는 변경 전후 모두 width 8에서 probe가 거부한다.
- main crate의 clippy와 fmt, 환경 변수 문서 검사를 통과했다.

## 6. 한계와 후속 작업

- 기존 테스트 두 개는 Metal이 아닌 환경에서 기대하는 내용이 달라졌다. 하나는 두 플래그의 확인을 건너뛰고, 다른 하나는 draft 없이 실행한 round가 없는지 확인한다. Metal에서 기대하는 내용은 그대로다.
- full-model drafter도 같은 검사를 거치므로 같은 조건에서 거부된다. 이렇게 설정한 서버는 시작할 때 chat을 사용할 수 없는 상태가 된다.
- width를 고정해도 남은 토큰 수에 맞춰 burst의 마지막 block이 probe로 확인하지 않은 width로 줄어들 수 있다. 요청된 width에서 probe를 통과했거나 `MLXCEL_MTP_ALLOW_INEXACT=1`을 설정한 경우에만 해당하며, CUDA에서는 기본적으로 burst 자체가 거부된다.
- 거부 메시지는 Inkling 1과 마찬가지로 모델이 캐시를 직접 관리한다는 공용 문구이며, row kernel은 언급하지 않는다.
- Metal, ROCm, CPU에서는 실행하지 않았다. Metal용 정확성 테스트에 추가한 검사도 마찬가지다. Inkling 2 Small도 실행하지 않았다. 확인한 MLX 체크포인트가 모두 195GB 이상인데 이 호스트의 메모리는 121GB다.
