# PR #3573: 모든 batched-decode 하네스 테스트에서 mlx_test_guard 획득

**Date**: 2026-11-30
**Status**: PR open (#3567 종결). 기준 1, 2 충족, 기준 3은 #3574로 이동

## 요약

`batched_decode_harness`를 구동하는 lib 테스트가 `mlx_test_guard()`를 잡지 않아 병렬 실행 시 `cudaStreamEndCapture`에서 abort되었습니다. 이 PR은 87개 테스트의 첫 문장으로 guard를 추가하고, 하네스를 구동하는 테스트에 guard가 없으면 실패하는 의존성 없는 스캔 테스트 `tests/mlx_test_guard_coverage.rs`를 추가합니다. 테스트 전용 변경입니다.

## 1. 문제 정의

### 1.1 배경

PR #3516에서 Spark-X2.5 테스트 `model_owned_batched_multistep`가 `mlx_test_guard()`를 잡기 전까지 병렬 실행 약 3번에 1번꼴로 `cudaStreamEndCapture`에서 lib 테스트 바이너리를 abort(SIGABRT)시켰습니다. guard는 `batched_decode_harness` 내부에서 잡지 않으므로 모든 호출자가 직접 잡아야 합니다.

### 1.2 기존 문제점

- 이슈 #3567은 guard가 없는 테스트 54개를 나열했습니다 (34개는 이미 guard 사용).
- 재실행한 스윕에서는 87개가 나왔습니다. 추가된 33개는 첫 스윕이 놓친 것입니다.
  - 하네스를 구동하는 같은 파일 헬퍼를 호출하는 테스트 (cohere2, gemma3n, mixed-cache, wrapper 및 VLM 위임 테스트 등)
  - `llama_runtime_tests.rs`(텐서 병렬 Llama)와 `popular_dense_batched_decode_tests.rs`의 매크로 생성 테스트 (`fn $name`)
  - 다른 MLX 테스트를 배제하지 못하는 private mutex만 잡는 테스트 (`cohere2_tests.rs`, `cohere2_moe_tests.rs`)
  - `#[test]`와 `fn` 사이에 `#[ignore]`가 있는 gemma4 테스트

## 2. 변경 요약

| 영역 | 변경 |
|---|---|
| `src/` 아래 59개 파일 | 87개 테스트의 첫 문장으로 `let _guard = crate::models::embedding_test_support::mlx_test_guard();` 추가 |
| `cohere2_tests.rs`, `cohere2_moe_tests.rs` | 로컬 lock 이전에 공유 guard 획득 |
| `popular_dense_batched_decode_tests.rs` | 매크로가 private guard 대신 공유 guard 사용 |
| `tests/mlx_test_guard_coverage.rs` (신규) | `src/`를 텍스트 스캔하여 하네스 함수를 (한정 이름이든 import든) 직접, 또는 guard를 잡지 않는 같은 파일 헬퍼를 통해 호출하는 `#[test]`를 나열. 두 번째 테스트가 작은 fixture로 스캐너를 검증 |

60개 파일 변경, +380 -9. 이미 내부에서 guard를 잡는 헬퍼는 그대로 두어 이중 획득이 없습니다.

## 3. 기술적 선택

### 3.1 guard를 하네스 밖에 유지

**컨텍스트:** 이미 guard를 쥔 호출자가 있어 하네스가 다시 잡으면 데드락이 납니다.

**선택 이유:** `mlx_test_guard()`는 재진입 불가능한 `Mutex` guard를 반환하므로 하네스가 잡을 수 없습니다. 각 호출 지점에서 잡고, 스캔 테스트가 새 호출 지점을 감시합니다.

### 3.2 런타임 검사 대신 텍스트 스캔

스캔 테스트는 의존성이 없고 `tests/model_loader_stdout_guard.rs`를 본떴습니다. `batched_decode_harness::`만 grep하면 놓치는 같은 파일 헬퍼와 매크로 정의도 따라갑니다.

## 4. 결과

| 검사 | 결과 |
|---|---|
| 되돌림 검사 (`src/`를 main으로 복원) | 스캔이 실패하고 87개 테스트를 나열, 이 변경에서는 통과 |
| `cargo clippy --lib --tests --features cuda -- -D warnings`, `cargo fmt --all -- --check`, CI 계약 스크립트 5개 | 통과 |
| `cargo test --profile test-fast --features cuda --bin mlxcel` | 363 passed |
| `gpu-lock` 하의 좁은 lib 셀렉터 (popular_dense, cohere2, afmoe, inkling tiny, wrapper_batched_decode, mixed_cache, mixtral_style) | 65 passed, 0 failed, 8 ignored |
| #3536 포함 main으로 리베이스 후 | 스캔 테스트, 계약 스크립트, fmt, clippy, `--bin mlxcel`(363 passed), 셀렉터 popular_dense_batched, cohere2, oxr 통과 |

호스트에서 Metal은 사용할 수 없었습니다.

## 5. 한계

- **기준 3은 여기서 충족되지 않습니다.** 기본 병렬도의 전체 CUDA lib 실행은 약 220개 테스트 지점에서 하네스를 쓰지 않는 `audio::` 테스트 내부의 `cudaStreamEndCapture`에서 abort되었습니다. 서브모듈을 단독으로 6회씩 병렬 실행하면 `audio::fastconformer` 6/6, `audio::rnnt` 2/6, `audio::phi4mm` 1/6, `audio::nemotron_codec` 1/6에서 abort되었습니다. 이 PR은 locking만 추가하므로 이 abort는 main에도 존재합니다. 하네스 호출자만이 아니라 GPU 테스트 둘이 동시에 돌면 stream capture가 깨질 수 있습니다. #3574로 추적하며 이슈의 세 번째 인수 기준도 그쪽으로 옮겼습니다.
- 문서화된 CUDA 게이트(`make test-fast-cuda`)는 `--test-threads=1`로 실행되어 영향이 없습니다.

## 6. 학습 포인트

- grep 기반 첫 스윕은 헬퍼 경유, 매크로 생성, 속성이 끼어든 테스트를 놓칩니다. 스캔이 헬퍼와 매크로 정의를 따라가야 합니다.
- private mutex는 다른 MLX 테스트를 배제하지 못하므로 공유 guard를 써야 합니다.
- 호출자가 이미 쥐고 있는 재진입 불가능 lock을 공용 테스트 인프라 안에 넣지 마세요.

## 7. 관련 항목

#3567 (이 변경), #3574 (하네스 밖의 기본 병렬 GPU 테스트 abort), #3516 (공백을 드러낸 Spark-X2.5 abort), #3536 (리베이스 기준).

커밋: `2b287f46` test(models): take mlx_test_guard in every batched-decode harness test
