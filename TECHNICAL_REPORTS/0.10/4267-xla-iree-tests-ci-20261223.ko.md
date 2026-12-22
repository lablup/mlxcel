# PR #4267 - CI에서 iree-gated mlxcel-xla test 실행

**날짜**: 2026-12-23

**상태**: 완료, 머지 전 보고서 기록 (#4247을 닫음, epic #4242의 일부)

**언어**: GitHub Actions YAML, Rust (test 코드와 test helper), JSON config fixture, Markdown

**위험도**: 낮음 (CI, test 코드, 문서. `lib.rs` 변경은 test 전용 module의 `cfg`를 넓힌 것뿐임)

## 요약

`iree` feature 뒤에 있는 `mlxcel-xla` test 코드는 어떤 CI job도 build하지 않았고, 그래서 #4202의 회귀 test는 CI에서 실행된 적이 없었습니다. 이제 GB10 runner의 `xla-compile` job이 영향을 줄 수 있는 변경에 대해 `--features iree`로 crate의 lib test를 실행하고 `tests/xla_short_conv_single_seq.rs` integration test를 실행합니다.

`iree-compile`을 찾지 못한 test는 메시지를 출력하고 return했고, libtest는 이를 통과로 보고합니다. job은 새 `MLXCEL_REQUIRE_IREE=1`을 설정해 이런 skip을 실패로 바꾸며, full-width CUDA decode compile 두 개는 checkpoint 대신 commit된 config 파일을 읽습니다. head `5997eacdb`에서 job은 성공했습니다. lib test 839개가 통과하고(30개 ignored) short-conv test도 통과했습니다.

## 1. 문제 정의

### 1.1 배경

`xla-compile`은 XLA feature 조합에 `cargo check`와 clippy를 실행했고, header 주석은 `cargo test`를 범위 밖으로 적고 있었습니다. workspace 명령은 root package로 해석되므로 check와 clippy step은 `iree`를 켠 `mlxcel-xla`의 `#[cfg(test)]` module을 build하지 않았습니다.

### 1.2 기존 문제점

| 문제 | 영향 |
|---|---|
| `whole_graph_shape_tests`(Kimi Linear `.conv.conv.weight` assertion 포함), `packed_experts`, `moe_compile_tests`, CUDA decode compile이 어떤 job에서도 실행되지 않음 | #4202의 회귀 test가 PR 시점에 아무것도 지키지 못함 |
| `tests/xla_short_conv_single_seq.rs`는 `#[ignore]` 상태 | 어떤 job도 실행하지 않음 |
| compiler, NVIDIA driver, CUDA backend가 없으면 test가 바로 return | CI에서 실행해도 compile했다는 증거가 되지 않음 |
| `gemma3n_cuda_decode_compiles`와 `gemma4_e2b_cuda_decode_compiles`는 `models/`의 checkpoint가 필요 | CI checkout에는 `models` directory가 없어 둘 다 항상 skip됨 |

## 2. 기술적 검토 사항

### 2.1 보안 관점

제품 코드 경로는 바뀌지 않습니다. job의 기존 guard(`lablup/mlxcel`의 same-repository PR만)와 `contents: read` 권한은 그대로입니다.

### 2.2 성능 관점 (CI 시간)

head `5997eacdb`의 PR 실행에서 cold cache 기준으로 측정한 값입니다.

| 구간 | 시간 |
|---|---|
| 기존 step | 3m36s |
| Run the iree-gated OpenXLA lib tests | 7m33s |
| Run the short-conv IREE integration test | 7m23s |

test 실행 자체는 짧으므로(lib test 204초, short-conv test 3.9초) 두 번째 step의 대부분은 build 시간입니다. 두 step은 `xla_tests` filter가 일치하거나 PR에 `ci:full`이 있을 때만 실행됩니다. 그 외 Rust PR의 job 비용은 이전과 같습니다.

두 step 모두 GPU memory를 할당하지 않습니다. CUDA graph는 compile만 하고 실행하지 않으며, lib test binary는 IREE runtime을 link하지 않고, short-conv test는 IREE의 `local-task` CPU device에서 실행됩니다. 어떤 step도 host의 `gpu-lock`을 잡지 않습니다.

### 2.3 호환성/의존성 관점

- **Breaking change**: 없음.
- **새 환경 변수**: `MLXCEL_REQUIRE_IREE` (`0`을 제외한 모든 값이 활성화하며 `MLXCEL_REQUIRE_MODELS`와 같은 규칙). `docs/environment-variables.md`에 문서화했습니다. 설정하면 CUDA compile이 driver를 요구하므로 NVIDIA host에서만 설정해야 합니다.
- **새 의존성**: 없음. runner에는 고정 버전의 IREE runtime과 compiler가 이미 있습니다.

### 2.4 코드 품질 관점

- 세 곳에 따로 있던 compiler 탐색(`moe_compile_tests.rs`, `iree_decode_flags_tests.rs`, `iree_compile_check.rs`)을 `iree_compile_check.rs`의 helper 하나로 합쳤고, 주입한 환경에서 도는 unit test 6개를 추가했습니다.
- Molmo compile test와 CUDA decode compile은 새 임시 directory에 쓰므로 cache된 vmfb가 compile을 대신할 수 없습니다.
- 14개 파일 변경, +581 / -137.

## 3. 기술적 선택과 그 이유

### 3.1 기존 job 확장

issue는 새 job 대신 `xla-compile`에 step을 추가하도록 요청했습니다. 이 job은 이미 IREE를 준비하고, GB10 runner에서 실행되며, target directory를 유지합니다.

### 3.2 helper 하나에서 skip 대신 실패

`compiler_or_skip`과 `cuda_compiler_or_skip`은 compiler를 반환하거나 test를 skip하는 이유를 출력합니다. `MLXCEL_REQUIRE_IREE`가 설정되어 있으면 무엇이 없는지 알려 주는 메시지와 함께 panic합니다. `available_or_skip`은 build capability에 같은 규칙을 적용하며, crate가 `nvcc` 없이 build된 경우의 Gemma 3n compile에 씁니다. compiler는 `MLXCEL_XLA_IREE_COMPILE`(runtime처럼 trim)에서 가져오고, 없으면 built-in 경로를 씁니다.

### 3.3 commit한 config fixture

| 대안 | 장점 | 단점 |
|---|---|---|
| CI checkout에 checkpoint 준비 | 실제 파일을 test | CI가 model store에 의존 |
| tiny fixture 사용 | 이미 commit되어 있음 | 어떤 경우에도 compile되므로 폭에 의존하는 실패를 잡지 못함 |
| **선택: full width의 `config.json`을 다듬어 commit** | checkpoint 불필요, 실제 폭 유지 | emitter가 새 field를 읽기 시작하면 fixture에 추가해야 함 |

fixture는 `assets/gemma3n-e2b/config.json`과 `assets/gemma4-e2b/config.json`입니다. emit한 graph는 실제 checkpoint에서 나온 graph와 바이트 단위로 같았습니다. `GEMMA3N_MODEL_DIR`과 `GEMMA4_E2B_MODEL_DIR`로 여전히 checkpoint directory를 지정할 수 있습니다.

### 3.4 서로 다른 build profile 두 개

- **Lib test: `--release`.** 이 test는 `test-fast`로 build하면 link되지 않습니다. IREE runtime recipe가 root `build.rs`에 있어 crate의 test binary는 runtime archive를 받지 못하고, release의 fat LTO만이 unit test가 닿지 않는 shim 호출을 제거합니다.
- **Short-conv test: `--profile test-fast`.** 이 binary는 runtime을 link합니다. release로 하면 짧은 test 하나를 위해 root crate와 그 binary마다 fat LTO가 돕니다. 부하가 있는 GB10의 cold build는 `test-fast`가 7m38s, release가 18m58s였습니다.

short-conv step은 test 0개로 통과할 수 없도록 `--include-ignored`를 쓰고, 이전 실행의 vmfb를 재사용하지 않도록 `MLXCEL_CACHE_DIR`을 runner의 임시 directory 아래에 둡니다.

### 3.5 Path filter

새 `xla_tests` filter는 OpenXLA crate(Markdown 제외)와 spec crate, crate가 사용하는 `mlxcel-core` source 파일 4개, audio parity fixture 1개, integration test, `scripts/iree/**`, root `build.rs`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`을 포함합니다. `rust` filter는 C shim과 commit된 golden을 놓치므로 job 자체는 이제 `rust` 또는 `xla_tests`에서 시작합니다.

**트레이드오프:** `mlxcel-core`의 `cache.rs`는 자주 바뀌고 crate가 거기서 `cache_window`만 호출하므로 제외했습니다. 이 파일만 바뀌면 새 step은 실행되지 않습니다.

## 4. 검증

| 확인 항목 | 결과 |
|---|---|
| head `5997eacdb`의 `xla-compile` | 성공. lib test 839개 통과, 30개 ignored, short-conv test 통과. log에 `moe_f16_graphs_compile`, `gemma3n_cuda_decode_compiles`, `gemma4_e2b_cuda_decode_compiles`가 `ok`로 표시됨 |
| compiler 없음 (local, PR 본문 기준) | 공유 helper를 쓰는 test 5개가 모두 "no iree-compile at ..."으로 실패 |
| Negative experiment | 계획: scratch PR #4268(머지하지 않음)이 이 PR 위에서 Kimi Linear `.conv.conv.weight` 규칙을 깨고 `changes`와 `xla-compile` job만 실행합니다. 보고서 작성 시점에는 아직 queue에 있었으며, 결과는 PR 본문에 기록합니다 |

## 5. 학습 포인트

- 바로 return하는 test는 통과로 보고됩니다. CI가 전제 조건을 제공해야 한다면, 그 조건이 없을 때는 무엇이 없는지 알려 주는 실패여야 합니다.
- cache가 대신 답할 수 있으면 CI에서 test를 실행하는 것만으로는 부족합니다. 새 출력 및 cache directory를 써야 compile test가 실제로 compile합니다.
- fixture는 실패를 일으키는 dimension을 유지해야 합니다. tiny model은 실제 폭에서 실패하는 flag로도 compile됩니다.
- build 비용이 가장 낮은 profile은 binary가 무엇을 link하는지에 달려 있습니다. 여기서는 한 test는 link하려면 fat LTO가 필요하고, 다른 test는 fat LTO를 빼면 훨씬 쌉니다.

## 6. 후속 조치와 한계

- `pinned_siglip_graph_compiles_for_cpu`와 `real_gpt_oss_mxfp4_expert_matches_mlx_dequantize`는 checkpoint가 없으면 여전히 바로 return하므로, CI에서는 아무것도 확인하지 않고 통과합니다.
- 다른 `tests/xla_*.rs` suite와 CUDA device에서의 모든 실행은 여전히 CI 밖에 있습니다.
- 새 lib test step은 `mlxcel-xla` test 코드에 rustc lint만 적용하고 clippy lint는 적용하지 않습니다.
- 새 step은 GB10만 다룹니다. macOS와 HIP CI는 범위 밖입니다.

## 7. 변경 요약

| 카테고리 | 요약 |
|---|---|
| CI | `xla_tests` path filter, `xla-compile`의 test step 2개, job 주석 갱신 |
| Test | 공유 skip-or-fail helper, commit한 config fixture, 새 임시 directory |
| 문서 | `CONTRIBUTING.md`, `docs/environment-variables.md`, `mlxcel-xla/README.md`, fixture README |

| Hash | 유형 | 메시지 |
|---|---|---|
| `f97edd66b` | chore | run the iree-gated mlxcel-xla tests in CI |
| `5997eacdb` | fix | close trigger and cache gaps in the iree-gated test steps |
