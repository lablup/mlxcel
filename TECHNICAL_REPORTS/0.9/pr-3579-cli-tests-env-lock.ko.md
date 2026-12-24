# 기술 보고서: PR #3579 - 모든 CLI 파싱 테스트에서 CLI env 락 보유

**작성일**: 2026-11-30
**상태**: PR open (draft). 테스트만 변경. PR 본문 기준 GB10 CUDA에서 검증
**언어**: Rust
**위험도**: 낮음

## 요약

clap은 파싱 시점에 `MLXCEL_*` env 기본값을 읽고, `src/main_tests.rs`의 `ScopedEnv` 테스트는 `CLI_ENV_LOCK`을 잡은 채 그 변수들을 프로세스 전체에 설정한다. 48개 테스트가 락 없이 CLI를 파싱했고, 기본 병렬 러너에서는 다른 테스트의 값을 읽을 수 있었다. 이제 모든 CLI 파싱 테스트가 공용 `cli_env_lock()` 헬퍼로 락을 잡고, 락을 잡지 않는 파싱 테스트는 새 스캔 테스트가 실패시킨다.

## 1. 문제 정의

#3567~#3569 auto-impl 실행 중 GB10에서 `settings_cli_mlxcel_serve_defaults_off_and_explicit_flag_enables`가 `0 is not in 1..`로 한 번 실패했다. 같은 시점에 `serve_responses_background_ephemeral_ttl_zero_is_refused`(#2915에서 추가)가 `MLXCEL_RESPONSES_BACKGROUND_EPHEMERAL_TTL_SECS=0`을 설정하고 있었다. 첫 번째 테스트는 락 없이 CLI를 파싱해 두 번째 테스트의 값을 읽었다.

## 2. 변경 요약

| 파일 | 변경 |
|---|---|
| `src/main_tests.rs` | 새 `cli_env_lock()` 헬퍼, 모든 CLI 파싱 테스트가 사용, 새 스캔 테스트 `every_cli_parsing_test_holds_the_env_lock`. |

1개 파일, +131 -44.

## 3. 기술적 결정

### 3.1 모든 락 지점에 하나의 헬퍼

`cli_env_lock()`은 `CLI_ENV_LOCK`을 감싸고 `unwrap_or_else(|poisoned| poisoned.into_inner())`로 poisoned 락에서 복구하므로, 테스트 하나가 실패해도 다른 락 보유 테스트가 연쇄 실패하지 않는다. 기존 락 지점 11곳도 이 헬퍼를 사용하며, 일부는 이전에 `.expect("CLI env lock")`을 썼다.

### 3.2 관례 대신 스캔 테스트

`every_cli_parsing_test_holds_the_env_lock`은 `include_str!`로 `main_tests.rs`를 읽어 함수를 수집하고, 본문에 `try_parse_from`, `try_get_matches_from`, `get_matches_from`이 있거나 파일 내 다른 파싱 함수를 호출하면(고정점까지 반복) 파싱 함수로 표시한다. 파싱하는 `#[test]`가 `cli_env_lock()`을 호출하지 않으면 이름을 나열하며 실패한다. 이후 락 없이 추가된 테스트도 리뷰어가 알아채지 않아도 잡힌다.

## 4. 테스트

- 위의 스캔 테스트.
- 되돌리기 확인(PR 본문): 테스트 하나에서 락을 제거하면 스캔 테스트가 실패하며 해당 테스트 이름을 보고한다.

## 5. 결과

PR 본문 기준:

| 항목 | 결과 |
|---|---|
| `cargo test --profile test-fast --features cuda --bin mlxcel`, 기본 병렬 연속 10회 | 10회 중 10회 통과 (365 passed) |
| `cargo clippy --features cuda --bin mlxcel --tests -- -D warnings`, `cargo fmt --check`, `scripts/ci` 계약 검사 4종 | 통과 |

## 6. 한계

- 스캔 테스트는 `main_tests.rs`에 대한 텍스트 스캔이다. 위의 clap 호출 세 가지, 또는 같은 파일의 헬퍼를 통한 파싱만 인식한다.
- `src/main_tests.rs`만 대상으로 한다.

## 관련 항목

- #2915: 관측된 실패에서 변수를 설정한 테스트 `serve_responses_background_ephemeral_ttl_zero_is_refused`를 추가했다.
- #3567~#3569: 실패가 발생한 auto-impl 실행.

| Hash | Type | Message |
|---|---|---|
| `ff0e0ce6` | fix | 모든 CLI 파싱 테스트에서 CLI env 락 보유 |
