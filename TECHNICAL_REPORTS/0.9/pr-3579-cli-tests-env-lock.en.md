# Technical Report: PR #3579 - Hold the CLI env lock in every CLI parsing test

**Date**: 2026-11-30
**Status**: PR open (draft). Test-only change. The PR body reports validation on GB10 CUDA
**Languages**: Rust
**Risk Level**: Low

## Executive Summary

clap reads `MLXCEL_*` env defaults at parse time, and the `ScopedEnv` tests in `src/main_tests.rs` set those variables process-wide while holding `CLI_ENV_LOCK`. 48 tests parsed the CLI without the lock, so under the default parallel runner they could observe another test's value. Every CLI parsing test now takes a shared `cli_env_lock()` helper, and a new scan test fails when a parsing test does not take it.

## 1. Problem Statement

During the auto-impl run for #3567 to #3569, `settings_cli_mlxcel_serve_defaults_off_and_explicit_flag_enables` failed once on GB10 with `0 is not in 1..`. At the same moment `serve_responses_background_ephemeral_ttl_zero_is_refused` (added in #2915) had `MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS=0` set. The first test parsed the CLI without holding the lock and read the second test's value.

## 2. Change Summary

| File | Change |
|---|---|
| `src/main_tests.rs` | New `cli_env_lock()` helper; every CLI parsing test takes it; new scan test `every_cli_parsing_test_holds_the_env_lock`. |

1 file, +131 -44.

## 3. Technical Decisions

### 3.1 One helper for all lock sites

`cli_env_lock()` wraps `CLI_ENV_LOCK` and recovers from a poisoned lock with `unwrap_or_else(|poisoned| poisoned.into_inner())`, so one failing test no longer fails every other lock holder. The 11 existing lock sites use it too; some of them previously used `.expect("CLI env lock")`.

### 3.2 A scan test instead of a convention

`every_cli_parsing_test_holds_the_env_lock` reads `main_tests.rs` with `include_str!`, collects functions, and marks a function as parsing when its body contains `try_parse_from`, `try_get_matches_from` or `get_matches_from`, or calls another parsing function in the file (iterated to a fixed point). It fails, listing the names, when a `#[test]` that parses does not call `cli_env_lock()`. A new test added later without the lock is caught without a reviewer having to notice.

## 4. Tests

- The scan test above.
- Revert check (from the PR body): removing the lock from one test makes the scan test fail and name that test.

## 5. Results

From the PR body:

| Item | Result |
|---|---|
| `cargo test --profile test-fast --features cuda --bin mlxcel`, 10 consecutive default-parallel runs | 10 of 10 passed (365 passed) |
| `cargo clippy --features cuda --bin mlxcel --tests -- -D warnings`, `cargo fmt --check`, four `scripts/ci` contract checks | pass |

## 6. Limits

- The scan test is a text scan of `main_tests.rs`. It sees parsing only through the three clap calls named above or through helpers in the same file.
- It covers `src/main_tests.rs` only.

## Related

- #2915: added `serve_responses_background_ephemeral_ttl_zero_is_refused`, the test that set the variable in the observed failure.
- #3567 to #3569: the auto-impl run during which the failure occurred.

| Hash | Type | Message |
|---|---|---|
| `ff0e0ce6` | fix | hold the CLI env lock in every CLI parsing test |
