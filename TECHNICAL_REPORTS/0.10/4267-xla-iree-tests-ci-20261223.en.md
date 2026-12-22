# PR #4267 - Run the iree-gated mlxcel-xla tests in CI

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4247, part of epic #4242)

**Languages**: GitHub Actions YAML, Rust (test code and test helper), JSON config fixtures, Markdown

**Risk Level**: Low (CI, test code and docs; the only `lib.rs` change widens the `cfg` of a test-only module)

## Executive Summary

No CI job built the `mlxcel-xla` test code behind the `iree` feature, so the #4202 regression tests never ran in CI. The `xla-compile` job on the GB10 runner now runs the crate's lib tests with `--features iree` and the `tests/xla_short_conv_single_seq.rs` integration test, on changes that can affect them.

A test that finds no `iree-compile` used to print a message and return, which libtest reports as a pass. The job sets the new `MLXCEL_REQUIRE_IREE=1`, which turns those skips into failures, and the two full-width CUDA decode compiles now read committed config files instead of requiring a checkpoint. On head `5997eacdb` the job was green: 839 lib tests passed (30 ignored) and the short-conv test passed.

## 1. Problem Statement

### 1.1 Background

`xla-compile` ran `cargo check` and clippy over the XLA feature sets. Its header comment said `cargo test` was out of scope. The workspace commands resolve to the root package, so the check and clippy steps never built `mlxcel-xla`'s `#[cfg(test)]` modules with `iree` enabled.

### 1.2 Existing Issues

| Issue | Effect |
|---|---|
| `whole_graph_shape_tests` (including the Kimi Linear `.conv.conv.weight` assertion), `packed_experts`, `moe_compile_tests` and the CUDA decode compiles ran in no job | The #4202 regression tests protected nothing at PR time |
| `tests/xla_short_conv_single_seq.rs` is `#[ignore]`d | No job executed it |
| A missing compiler, NVIDIA driver or CUDA backend made a test return early | Running the tests in CI would not prove that they compiled anything |
| `gemma3n_cuda_decode_compiles` and `gemma4_e2b_cuda_decode_compiles` needed a checkpoint under `models/` | The CI checkout has no `models` directory, so both would always skip |

## 2. Technical Review

### 2.1 Security

No product code path changes. The job keeps its existing guard (same-repository PRs on `lablup/mlxcel` only) and its `contents: read` permission.

### 2.2 Performance (CI time)

Measured on the PR's run on head `5997eacdb`, from a cold cache:

| Part | Time |
|---|---|
| Existing steps | 3m36s |
| Run the iree-gated OpenXLA lib tests | 7m33s |
| Run the short-conv IREE integration test | 7m23s |

The test execution itself is short (204 s for the lib tests, 3.9 s for the short-conv test), so most of the second step is build time. The two steps run only when the `xla_tests` filter matches or the PR carries `ci:full`. Other Rust PRs keep the previous job cost.

Neither step allocates GPU memory: the CUDA graphs are compiled and not run, the lib test binary does not link the IREE runtime, and the short-conv test runs on IREE's `local-task` CPU device. No step takes the host `gpu-lock`.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none.
- **New environment variable**: `MLXCEL_REQUIRE_IREE` (any value except `0` enables it, the same rule as `MLXCEL_REQUIRE_MODELS`), documented in `docs/environment-variables.md`. Set it only on an NVIDIA host, since the CUDA compiles then require a driver.
- **New dependencies**: none. The runner already has the pinned IREE runtime and compiler.

### 2.4 Code Quality

- Three separate compiler lookups (`moe_compile_tests.rs`, `iree_decode_flags_tests.rs`, `iree_compile_check.rs`) are now one helper in `iree_compile_check.rs`, with six unit tests on an injected environment.
- The Molmo compile tests and the CUDA decode compiles write to fresh temporary directories, so a cached vmfb cannot stand in for a compile.
- 14 files changed, +581 / -137.

## 3. Technical Decisions

### 3.1 Extend the existing job

The issue asked for steps in `xla-compile` rather than a new job: it already provisions IREE, runs on the GB10 runner and keeps a persistent target directory.

### 3.2 Fail instead of skip, in one helper

`compiler_or_skip` and `cuda_compiler_or_skip` return the compiler or print why the test is skipped. With `MLXCEL_REQUIRE_IREE` set they panic with a message that names what is missing. `available_or_skip` applies the same rule to a build capability, used for the Gemma 3n compile when the crate was built without `nvcc`. The compiler is taken from `MLXCEL_XLA_IREE_COMPILE` (trimmed, as the runtime does), else from the built-in path.

### 3.3 Committed config fixtures

| Option | Pros | Cons |
|---|---|---|
| Provision checkpoints on the CI checkout | Tests the real files | CI would depend on a model store |
| Use the tiny fixtures | Already committed | They compile either way, so they cannot catch the width-dependent failure |
| **Chosen: commit the trimmed `config.json` at full width** | No checkpoint needed, real widths | A field the emitter starts to read must be added to the fixture |

The fixtures are `assets/gemma3n-e2b/config.json` and `assets/gemma4-e2b/config.json`. The emitted graphs were byte-identical to the ones from the real checkpoints. `GEMMA3N_MODEL_DIR` and `GEMMA4_E2B_MODEL_DIR` still point the tests at a checkpoint directory.

### 3.4 Two different build profiles

- **Lib tests: `--release`.** The `test-fast` build of these tests does not link. The IREE runtime recipe lives in the root `build.rs`, so the crate's test binary receives no runtime archives, and only release's fat LTO drops the shim calls that no unit test reaches.
- **Short-conv test: `--profile test-fast`.** This binary does link the runtime. Release would give the root crate and each of its binaries a fat LTO pass for one short test. A cold build on a loaded GB10 took 7m38s with `test-fast` against 18m58s with release.

The short-conv step also uses `--include-ignored`, so it cannot pass with zero tests, and a `MLXCEL_CACHE_DIR` under the runner's temporary directory, so no vmfb from an earlier run is reused.

### 3.5 Path filter

The new `xla_tests` filter covers the OpenXLA crate (without its Markdown) and the spec crate, four `mlxcel-core` source files the crate uses, one audio parity fixture, the integration test, `scripts/iree/**`, the root `build.rs`, `Cargo.toml`, `Cargo.lock` and `rust-toolchain.toml`. The job itself now starts on `rust` or `xla_tests`, because the `rust` filter misses the C shim and the committed goldens.

**Trade-off:** `mlxcel-core`'s `cache.rs` is left out because it changes often and the crate calls only `cache_window` there. A change to it alone does not run the new steps.

## 4. Verification

| Check | Result |
|---|---|
| `xla-compile` on head `5997eacdb` | Green; 839 lib tests passed, 30 ignored; short-conv test passed; the log lists `moe_f16_graphs_compile`, `gemma3n_cuda_decode_compiles` and `gemma4_e2b_cuda_decode_compiles` as `ok` |
| Missing compiler (local, from the PR body) | All five tests on the shared helper fail with "no iree-compile at ..." |
| Negative experiment | Planned: scratch PR #4268 (never merged) breaks the Kimi Linear `.conv.conv.weight` rule on top of this PR and runs only the `changes` and `xla-compile` jobs. It was still queued when this report was written; the result is recorded in the PR body |

## 5. Learning Points

- A test that returns early is reported as passed. When CI is supposed to provide a prerequisite, its absence has to be a failure that names it.
- Running a test in CI is not enough if a cache can answer for it. Fresh output and cache directories keep a compile test a compile test.
- A fixture has to keep the dimensions that trigger the failure. A tiny model compiles with flags that fail at real widths.
- The profile that is cheapest to build depends on what the binary links: here one test needs fat LTO to link at all, and the other is much cheaper without it.

## 6. Follow-up Actions and Limits

- `pinned_siglip_graph_compiles_for_cpu` and `real_gpt_oss_mxfp4_expert_matches_mlx_dequantize` still return early without a checkpoint, so they pass in CI without testing anything.
- The other `tests/xla_*.rs` suites and every run on the CUDA device remain outside CI.
- The new lib test step applies rustc's lints, not clippy's, to the `mlxcel-xla` test code.
- The steps cover GB10 only; macOS and HIP CI were out of scope.

## 7. Change Summary

| Category | Summary |
|---|---|
| CI | `xla_tests` path filter, two test steps in `xla-compile`, updated job comments |
| Tests | Shared skip-or-fail helper, committed config fixtures, fresh temporary directories |
| Documentation | `CONTRIBUTING.md`, `docs/environment-variables.md`, `mlxcel-xla/README.md`, fixture READMEs |

| Hash | Type | Message |
|---|---|---|
| `f97edd66b` | chore | run the iree-gated mlxcel-xla tests in CI |
| `5997eacdb` | fix | close trigger and cache gaps in the iree-gated test steps |
