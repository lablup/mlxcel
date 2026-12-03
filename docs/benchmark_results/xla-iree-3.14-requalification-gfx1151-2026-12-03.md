# IREE v3.14.0 pin re-qualification (issue #3429)

Paired old/new measurements for moving the IREE toolchain pin from the nightly `3.12.0rc20260721` (iree-org `dc9601f8`) to the stable release `v3.14.0` (iree-org `5332c682`). Only the `local-task` and `hip` backends were measurable on this host; `metal` and `cuda` are listed under [Pending](#pending-macos-and-gb10) with the commands to run.

**Verdict: the bump is blocked by a `hip` regression.** Every correctness gate passes on both pins, but batched (`B_max=4`) Llama-3.2-1B throughput on `hip` drops 17% at v3.14.0. The cause is the v3.14.0 compiler, not the runtime (see [Regression](#regression-hip-batched-llama-throughput)).

## Setup

- Host: AMD Strix Halo, Radeon 8060S (`gfx1151`), Linux 6.18.12, HIP 7.16, 30 GiB unified memory.
- Tree: `main` at `0e57dceda` plus this change. Both pins ran from the same checkout, each with its own cargo target directory and its own source-built runtime (`~/.cache/mlxcel/iree-rocm-<version>`), so the old/new runs differ only in the IREE compiler and runtime.
- `iree-compile --version`: old `IREE compiler version 3.12.0rc20260721 @ dc9601f88654749456c7cee4ae87e13de2654e1e`; new `IREE compiler version 3.14.0rc20261115 @ 5332c68297a68fafd596277d7686f91009ebf1cb` (the stable `v3.14.0` wheel reports its release-candidate build string). Both print `LLVM version 24.0.0git`.
- Models: `llama-3.2-1b-instruct-4bit` (MLX 4-bit) and `AntonV/mamba2-130m-hf` @ `05e8773f`. Oracles: HF fp32 continuations from `spike/openxla/oracle_continuation.py` (prompt "The capital of France is", 40 tokens), produced once and shared by both pins.
- Every GPU and cargo command ran under `scripts/rocm_gpu_guard.sh --hold`; the throughput A/B runs also ran under the guard's idle monitor. Old and new runs were interleaved.
- `setup-rocm.sh` installed v3.14.0 from an empty cache directory (`iree-rocm-3.14.0` did not exist before the run): the wheel sha256 check passed and the runtime built with `-j8`.

## Gates

`scripts/xla/validate_arch.sh --skip-structural` per pin, device and model, run twice (empty vmfb cache, then warm). Tok/s: single-sequence ("sequential baseline") and batched (`B_max=4`, 8 requests, maxcap 24) from `xla_batch_bench`; each cell is cold / warm.

| Model | Device | Pin | Token-exact | Serve ref-exact | Wall (s) | Single-seq tok/s | Batched tok/s |
|---|---|---|---|---|---:|---:|---:|
| Llama-3.2-1B | hip | 3.12 | PASS | PASS | 27.9 / 15.7 | 54.21 / 54.34 | 66.60 / 65.87 |
| Llama-3.2-1B | hip | 3.14 | PASS | PASS | 29.3 / 16.4 | 55.12 / 55.93 | 49.00 / 48.45 |
| Llama-3.2-1B | local-task | 3.12 | PASS | PASS | 251.7 / 246.2 | 0.95 / 0.95 | 13.15 / 12.94 |
| Llama-3.2-1B | local-task | 3.14 | PASS | PASS | 282.8 / 299.7 | 0.81 / 0.70 | 13.20 / 13.15 |
| mamba2-130m | hip | 3.12 | PASS | PASS | 16.1 / 5.9 | 77.81 / 77.26 | 126.45 / 125.51 |
| mamba2-130m | hip | 3.14 | PASS | PASS | 16.2 / 5.9 | 81.06 / 80.76 | 124.77 / 123.30 |
| mamba2-130m | local-task | 3.12 | PASS | PASS | 18.7 / 8.4 | 45.23 / 45.35 | 53.50 / 54.15 |
| mamba2-130m | local-task | 3.14 | PASS | PASS | 18.8 / 8.3 | 45.40 / 45.67 | 53.33 / 54.34 |

The `local-task` Llama single-sequence numbers in the gate runs (0.95 vs 0.70 to 0.81) did not hold up in the guarded A/B below (1.64 vs 1.75), so they are not counted as a regression; that path spends minutes in single-row CPU decode and is sensitive to other load on the host.

`spike/openxla/ssm_gate.sh` (11 cases on `local-task` and `hip`, f32 against the HF oracle): **PASS 22/22 on both pins**, 49.9 s (old) and 50.0 s (new).

Structural gate (`validate_arch.sh --structural-only`, 10 tests) and `cargo test -p mlxcel-xla --lib` (633 passed, 25 ignored) pass; no golden changed. The only test edit is the compiler-version fixture string in `operator_numeric_contract/production_tests.rs`.

Compile-only ignored tests, run with each pin's compiler, pass on both: `tuning::tests::the_spec_reaches_the_shapes_the_decode_graph_emits` (the ROCm tuning spec still matches the narrow vecmats and GQA decode shapes at v3.14.0), the three `phi4_audio` CPU compiles, `youtu_vl` `actual_schedule_diagnostic_graph_compiles_with_iree_cpu`, and `gemma3n_emit` `iree_compiles_tiny_token_and_dense_ple_graphs` for both the `local` and `cuda` targets. The `cuda` one is a compile on this host, not a GB10 run.

## Compile time

Sum of every cold `iree-compile` call while `xla_batch_bench` (`B_max=4`, 4 requests) loads into an empty cache, timed by a wrapper around the compiler.

| Model | Device | Modules | 3.12 (s) | 3.14 (s) | Delta |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B | hip | 6 | 13.13 | 13.51 | +2.9% |
| Llama-3.2-1B | local-task | 6 | 8.24 | 8.39 | +1.8% |
| mamba2-130m | hip | 4 | 10.39 | 10.30 | -0.9% |
| mamba2-130m | local-task | 4 | 10.13 | 10.47 | +3.4% |

## Throughput A/B

`xla_batch_bench`, warm cache, old and new alternated. `hip`: `B_max=4`, 32 requests, maxcap 64, 3 runs per pin. `local-task`: 8 requests, maxcap 24, 2 runs per pin. Means.

| Model | Device | Single-seq 3.12 | Single-seq 3.14 | Delta | Batched 3.12 | Batched 3.14 | Delta |
|---|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B | hip | 56.45 | 57.07 | +1.1% | 80.48 (77.5, 81.7, 82.2) | 66.91 (64.6, 68.5, 67.7) | **-16.9%** |
| mamba2-130m | hip | 85.09 | 88.33 | +3.8% | 150.03 | 145.62 | -2.9% |
| Llama-3.2-1B | local-task | 1.64 | 1.75 | +6.7% | 12.99 | 12.80 | -1.5% |
| mamba2-130m | local-task | 44.60 | 44.41 | -0.4% | 52.89 | 53.15 | +0.5% |

## Regression: hip batched Llama throughput

The batched Llama number on `hip` fell in every paired run: the two gate runs, the three A/B runs, a profiled run (84.8 to 73.1 tok/s) and the runtime/compiler cross below.

**Compiler, not runtime.** The 3.12 and 3.14 vmfbs happened to load in either runtime, so the two halves were crossed (diagnostic only; production pairs them by version). Batched tok/s, two runs each:

| Runtime | Compiler | Batched tok/s |
|---|---|---:|
| 3.12 | 3.12 | 71.9, 74.3 |
| 3.12 | 3.14 | 59.0, 58.1 |
| 3.14 | 3.12 | 73.8, 75.3 |
| 3.14 | 3.14 | 54.8, 55.3 |

**Prefill matmuls, not decode.** A `rocprofv3 --kernel-trace` of one batched run per pin: the emitted graphs are byte-identical across pins and the launch count is identical (317,032). In the batched phase the GPU span grows from 9.08 s to 10.39 s, kernel busy time from 8.32 s to 9.64 s, and host idle time stays at 0.76 s. The whole increase is in the capacity-256 prefill matmuls (`matmul_256x8192x2048`, `256x2048x8192`, `256x2048x2048`, f16 x f16 -> f32), whose busy time goes from 3.52 s to 4.84 s. The B=4 ragged decode kernels (`matmul_4x*`, `vecmat_*`, the GQA batch matmuls) are within 1% of the old pin. The benchmark counts each request's prefill inside the batched window, which is why single-sequence decode tok/s does not move while batched tok/s does.

**Not a tuning-config change.** `--iree-hal-dump-executable-configurations-to` on the prefill graph gives identical `lowering_config` and `translation_info` for every dispatch on both compilers (WMMA `16x16x16`, `workgroup = [64, 128, 0]`, `subgroup = [2, 4, 0]`). A standalone single-matmul microbenchmark of the same three shapes runs at parity on the two compilers, so the slowdown appears only inside the full prefill graph and comes from code generation below configuration selection. It was not fixed here: the repository's ROCm tuning spec selects configurations, and the configuration is not what changed.

## Behavior re-checks

| Recorded old-pin behavior | 3.12 | 3.14 | Change |
|---|---|---|---|
| bf16 does not lower on `metal-spirv` (`precision_lowers_on`, #612) | FAIL: `failed to legalize operation 'vector.bitcast'` | same error | none |
| `--iree-global-opt-data-tiling` fails on ROCm (#574) | flow sweep and full compile FAIL with `'tensor.expand_shape' op expected collapsed rank (2) to equal the number of reassociation maps (3)` | same error | none |
| Packed int4 on Metal faults (#613) | not runnable here | not runnable here | pending macOS |

The bf16 check compiles an f16 and a bf16 matmul for `--iree-hal-target-device=metal --iree-metal-compile-to-metallib=false` with each pin's Linux compiler, which carries the `metal-spirv` backend: f16 compiles on both, bf16 fails on both. It covers lowering only; the Metal runtime was not exercised. The data-tiling check is `scripts/xla/fusion_spike.sh` on the same packed Llama-3.2-1B decode graph (capacity 256, sha256 `e3fc35be`) with each compiler; the flow dispatch counts match across pins (616 baseline, 584 with all fusion flags). That graph predates the qualification report's, so its counts differ from the 1,209 recorded there.

## Pending: macOS and GB10

Not run here (no reachable host). Each needs the paired old/new protocol above.

- macOS (Metal), on Apple Silicon:
  - `bash scripts/iree/setup-macos.sh` from a clean `~/.cache/mlxcel/iree-macos-3.14.0`, then `eval "$(scripts/iree/setup-macos.sh --env)"`.
  - uv fallback: put a `python3` shim on `PATH` that exits 1 on `-m venv`, re-run into an empty `MLXCEL_IREE_MACOS_DIR`, and confirm it installs through `uv venv --python 3.12`; repeat with `uv` removed from `PATH` and confirm the exit message.
  - `scripts/xla/validate_arch.sh --model <llama-3.2-1b> --device metal`, the same for `models/hf/mamba2-130m`, and `spike/openxla/ssm_gate.sh <out> metal`.
  - Re-check bf16 (`MLXCEL_XLA_PRECISION=bf16` must still be refused by `precision_lowers_on`, and a bf16 graph must still fail to lower) and packed int4 (`MLXCEL_XLA_QUANT=packed` on `metal`).
- GB10 (CUDA):
  - `bash scripts/iree/setup-cuda.sh` from a clean `~/.cache/mlxcel/iree-cuda-3.14.0`, then `eval "$(scripts/iree/setup-cuda.sh --env)"`.
  - `validate_arch.sh` on both models with `--device cuda`, `cargo build --release --features xla-iree --example xla_ssm_probe`, and `spike/openxla/ssm_gate.sh <out> cuda`.
  - Compare batched Llama throughput against the old pin on CUDA too: the regression above is compiler-side and may not be ROCm-specific.
