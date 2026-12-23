# Technical Report: PR #3573 - Take mlx_test_guard in every batched-decode harness test

**Date**: 2026-11-30
**Status**: PR open (closes #3567). Criteria 1 and 2 met; criterion 3 moved to #3574
**Languages**: Rust
**Risk Level**: Low

## Executive Summary

Lib tests that drive `batched_decode_harness` ran in parallel and aborted in `cudaStreamEndCapture` because many of them did not take `mlx_test_guard()`. This PR adds the guard as the first statement of 87 tests and adds a dependency-free scan test, `tests/mlx_test_guard_coverage.rs`, that fails when a harness-driving test lacks it. The change is test-only.

## 1. Problem Statement

### 1.1 Background

In PR #3516 the Spark-X2.5 test `model_owned_batched_multistep` aborted the lib test binary in `cudaStreamEndCapture` (SIGABRT) about one parallel run in three, until it took `mlx_test_guard()`. The guard is not taken inside `batched_decode_harness`, so every caller must take it.

### 1.2 Existing Issues

- Issue #3567 listed 54 unguarded tests (34 already guarded).
- The re-run sweep found 87. The extra 33 were missed by the first sweep:
  - Tests that call a same-file helper which drives the harness (cohere2, gemma3n, mixed-cache, wrapper and VLM delegation tests, and others).
  - Macro-generated tests (`fn $name`) in `llama_runtime_tests.rs` (tensor-parallel Llama) and `popular_dense_batched_decode_tests.rs`.
  - Tests holding only a private mutex that does not exclude the other MLX tests (`cohere2_tests.rs`, `cohere2_moe_tests.rs`).
  - A gemma4 test with an `#[ignore]` attribute between `#[test]` and `fn`.

## 2. Change Summary

| Area | Change |
|---|---|
| 59 files under `src/` | `let _guard = crate::models::embedding_test_support::mlx_test_guard();` as the first statement of 87 tests. |
| `cohere2_tests.rs`, `cohere2_moe_tests.rs` | Take the shared guard before the local lock. |
| `popular_dense_batched_decode_tests.rs` | The macro uses the shared guard in place of its private one. |
| `tests/mlx_test_guard_coverage.rs` (new) | Text scan of `src/` that lists any `#[test]` calling a harness function (qualified or imported), directly or through a same-file helper that does not take the guard. A second test checks the scanner on small fixtures. |

60 files changed, +380 -9. Helpers that already take the guard internally were left alone, so nothing takes it twice.

## 3. Technical Decisions

### 3.1 Guard stays out of the harness

**Context:** Callers that already hold the guard would deadlock if the harness took it too.

**Rationale:** `mlx_test_guard()` returns a non-reentrant `Mutex` guard, so the harness cannot take it. The fix goes at each call site, and the scan test keeps new call sites honest.

### 3.2 A text scan instead of a runtime check

The scan test has no dependencies and models `tests/model_loader_stdout_guard.rs`. It also follows same-file helpers and macro definitions, which a grep for `batched_decode_harness::` alone would miss.

## 4. Results

| Check | Result |
|---|---|
| Revert check (`src/` restored to main) | scan fails and lists 87 tests; passes with this change |
| `cargo clippy --lib --tests --features cuda -- -D warnings`, `cargo fmt --all -- --check`, five CI contract scripts | pass |
| `cargo test --profile test-fast --features cuda --bin mlxcel` | 363 passed |
| Narrow lib selectors under `gpu-lock` (popular_dense, cohere2, afmoe, inkling tiny, wrapper_batched_decode, mixed_cache, mixtral_style) | 65 passed, 0 failed, 8 ignored |
| After rebase onto main with #3536 | scan test, contract scripts, fmt, clippy, `--bin mlxcel` (363 passed), selectors popular_dense_batched, cohere2, oxr pass |

Metal was not available on the host.

## 5. Limits

- **Criterion 3 is not met here.** The first full default-parallel CUDA lib run aborted in `cudaStreamEndCapture` about 220 tests in, inside `audio::` tests that do not use the harness. Run alone, six parallel runs each: `audio::fastconformer` aborted 6 of 6, `audio::rnnt` 2 of 6, `audio::phi4mm` 1 of 6, `audio::nemotron_codec` 1 of 6. The PR only adds locking, so these aborts exist on main as well. Any two GPU tests running at once can break stream capture, not only harness callers. This is tracked in #3574, and the issue's third acceptance criterion moved there.
- The documented CUDA gate (`make test-fast-cuda`) runs with `--test-threads=1` and is unaffected.

## 6. Learning Points

- A first sweep by grep misses helper-driven, macro-generated and attribute-separated tests; the scan has to follow helpers and macro definitions.
- A private mutex does not exclude other MLX tests; use the shared guard.
- Do not put a non-reentrant lock in shared test infrastructure when callers already hold it.

## 7. Related

#3567 (this change), #3574 (default-parallel GPU test aborts outside the harness), #3516 (Spark-X2.5 abort that exposed the gap), #3536 (rebase base).

Commit: `2b287f46` test(models): take mlx_test_guard in every batched-decode harness test.
