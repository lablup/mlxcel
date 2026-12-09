# IREE v3.14.0 pin re-qualification (issue #3429)

Paired old/new measurements for moving the IREE toolchain pin from the nightly `3.12.0rc20260721` (iree-org `dc9601f8`) to the stable release `v3.14.0` (iree-org `5332c682`). Only the `local-task` and `hip` backends were measurable on this host; `metal` and `cuda` are listed under [Pending](#pending-macos-and-gb10) with the commands to run.

**Verdict: the bump is blocked by a `hip` regression.** Every correctness gate passes on both pins, but batched (`B_max=4`) Llama-3.2-1B throughput on `hip` drops 17% at v3.14.0. The cause is the v3.14.0 compiler, not the runtime (see [Regression](#regression-hip-batched-llama-throughput)).

**Update (issue #3763):** the regression is an LLVM AMDGPU backend spill in the batched prefill projections; a ROCm tuning-spec entry removes it and batched Llama-3.2-1B on `hip` now runs 9.7% above the 3.12 pin. See [Follow-up](#follow-up-root-cause-and-fix-issue-3763-2026-12-04).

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

## Follow-up: root cause and fix (issue #3763, 2026-12-04)

Measured on the same host and pins as above, on top of the v3.14.0 bump. The fix is a ROCm tuning-spec entry; with it, batched Llama-3.2-1B on `hip` runs 9.7% faster than the 3.12 pin instead of 19.7% slower.

**Correction to "Not a tuning-config change" above.** The standalone microbenchmark there used an `[M, K] x [K, N]` weight (`contracting_dims = [1] x [1]` on a `[K, N]` tensor, the single-sequence `InOut` layout). The batched engine's prefill graph (`prefill_logits`) uses the checkpoint `OutIn` layout, `[M, K] x [N, K]`, which lowers to a different kernel (vectorized `ds_load_2addr_b64` B-operand reads instead of per-element `ds_load_u16`). That kernel regresses in isolation too. The lowering configs are still identical across pins.

**Which dispatches.** The rocprofv3 trace holds two modules with the same `matmul_256x8192x2048` dispatch names. Split by kernel id, the single-sequence `prefill` module (`[K, N]` weights) gets slightly faster at 3.14 (dispatch 17: 2097 to 1808 us median), while the batched `prefill_logits` module gets much slower (1317 to 2374 us). Replaying the dumped `prefill_logits` dispatch benchmarks (`--iree-hal-dump-executable-files-to`, `iree-run-module` under rocprofv3, 50 launches, median us):

| Dispatch (`prefill_logits`, M = 256) | 3.12 | 3.14 | 3.14 + spec |
|---|---:|---:|---:|
| q `matmul_256x2048x2048` | 90 | 183 | 74 |
| k/v `matmul_256x512x2048` | 30 | 47 | 23 |
| o `matmul_256x2048x2048` | 101 | 204 | 79 |
| gate/up `matmul_256x8192x2048` | 585 | 1401 | 476 |
| down `matmul_256x2048x8192` | 568 | 1724 | 378 |

**Mechanism.** Both compilers pick `WMMAR3_F32_16x16x16_F16`, `workgroup = [64, 128, 0]`, `subgroup = [2, 4, 0]`, `reduction = [0, 0, 8]` on 128 threads for these shapes. That tile needs more than the 256 VGPRs a wave can address, so both builds allocate 256 VGPRs and spill. At 3.12 the spills (112 bytes of scratch) stay outside the main loop: the gate/up loop is 351 instructions with no scratch access. At 3.14 the loop is 431 instructions, with 9 `scratch_store_b128`, 9 `scratch_load_b128` and 2 `scratch_load_b32` per iteration and 126 `v_add_nc_u32` instead of 77 (scratch 136 to 172 bytes). The LLVM IR IREE hands to the backend (`*.linked.ll`) is the same on both pins apart from the `make.buffer.rsrc` intrinsic signature (i64 to i32 size operand) and value numbering, and the function attributes match, so the change is in the LLVM AMDGPU backend IREE 3.14 bundles (register allocation and scheduling), not in IREE's configuration or MLIR lowering.

**Fix.** On gfx11 targets the ROCm tuning spec gains `match_prefill_projection` (asset `src/lib/mlxcel-xla/assets/rocm/gfx11_prefill_projection_tuning.mlir`, spliced into `bigk_vecmat_tuning.mlir` by `tuning::rocm_tuning_spec_for`): f16 `[M, K]` by f16 `[N, K]` into f32, no batch dims, M a multiple of 128 in [128, 512], N a multiple of 64, K a multiple of 128. It sets `workgroup = [128, 64, 0]`, `subgroup = [2, 2, 0]`, `reduction = [0, 0, 8]` on 256 threads with the same WMMA intrinsic, which needs no scratch on either compiler. From M = 768 the compiler default already switches to a spill-free `128 x 128` tile, so the range stops at 512. The K step and per-subgroup accumulation order do not change; on random inputs the 256 x 8192 x 2048 output is bit-identical to the default config. The config names the RDNA3 WMMA intrinsic: with it, gfx1201 fails instruction selection and gfx942/gfx90a reject `amdgpu.wmma`, so every non-gfx11 hip target keeps exactly the previous spec (cached under a different file name), and the batched prefill graph compiles for gfx1201 and gfx942 as before. The spec reaches only hip Dense graphs, so `local-task`, `cuda` and `metal` compile exactly as before, and f32 graphs such as mamba2-130m's do not match (their dumped configs are unchanged). The tile was measured only on gfx1151; other gfx11 parts get it because they share the intrinsic and the default config, not because they were measured.

Candidate tiles tried on the in-graph dispatches at 3.14 (sum of one layer's projections, us): default 5008; `reduction` 4 with the default tile 2330 (`[64, 64]`) to 2099 (`[128, 128]`); `[64, 64]`/`[2, 2]`/128 threads 1670; `[64, 128]`/`[2, 2]`/256 threads 1821; `[128, 64]`/`[2, 2]`/256 threads 1530 (chosen). On standalone NT matmuls at 3.14 the chosen tile beats the default by 2.3x to 4x at M = 128 and 512 and on 3584-wide shapes (for example 512 x 8192 x 2048: 2672 to 909 us; 256 x 18944 x 3584: 5389 to 1345 us).

**Throughput A/B.** `xla_batch_bench`, `hip`, `B_max=4`, 32 requests, maxcap 64, 3 interleaved runs per variant, warm caches, each variant with its own cache. "3.14 unfixed" is the `xla_batch_bench` binary built at the #3718 head before this change.

| Model | Variant | Single-seq tok/s | Batched tok/s (runs) | Batched vs 3.12 |
|---|---|---:|---:|---:|
| Llama-3.2-1B | 3.12 | 56.50 | 79.11 (78.2, 80.9, 78.3) | |
| Llama-3.2-1B | 3.14 unfixed | 57.14 | 63.53 (64.0, 64.2, 62.4) | -19.7% |
| Llama-3.2-1B | 3.14 + spec | 57.13 | 86.75 (86.2, 88.6, 85.5) | **+9.7%** |
| mamba2-130m | 3.12 | 85.33 | 147.10 (149.9, 141.6, 149.8) | |
| mamba2-130m | 3.14 unfixed | 88.93 | 143.64 (145.4, 139.9, 145.6) | -2.4% |
| mamba2-130m | 3.14 + spec | 88.58 | 143.15 (138.5, 145.2, 145.7) | -2.7% |

The mamba2-130m graphs are f32 and compile to the same configs with and without the spec; its -2 to -3% batched gap is inside the spread of the 3.12 runs alone (141.6 to 149.9) and was not traced further.

**Reproducer.** `spike/openxla/iree_3763_wmma_spill/` holds the reduced input (one `stablehlo.dot_general`, 256 x 2048 by 8192 x 2048 f16 into f32) and `repro.sh <old-iree-root> <new-iree-root> [spec]`, which compiles it with both builds, reports scratch size and in-loop spill instructions, and times the kernel under rocprofv3 (median of 11 process launches after one warm-up launch, one kernel per launch, so absolute times include first-launch effects; two runs of the script, first / second):

| Compiler | Config | Scratch (bytes) | Spill insts in main loop | Median us (run 1 / run 2) |
|---|---|---:|---:|---:|
| 3.12.0rc20260721 | default | 112 | 0 | 1258 / 1315 |
| 3.12.0rc20260721 | spec | 36 | 0 | 997 / 1065 |
| 3.14.0rc20261115 | default | 136 | 31 | 2555 / 2515 |
| 3.14.0rc20261115 | spec | 0 | 0 | 1217 / 1083 |

**Draft upstream report (not filed).**

> Title: [ROCm][gfx1151] f16 WMMA matmul spills inside the main loop after LLVM bump (3.12.0rc20260721 -> 3.14.0), about 2x slower
>
> `iree-compile --iree-input-type=stablehlo --iree-hal-target-device=hip --iree-rocm-target=gfx1151` on a 256x2048 by 8192x2048 (transposed-B) f16 `dot_general` with an f32 result selects `WMMAR3_F32_16x16x16_F16`, `workgroup = [64, 128, 0]`, `subgroup = [2, 4, 0]`, `reduction = [0, 0, 8]`, 128 threads on both 3.12.0rc20260721 (dc9601f8) and 3.14.0rc20261115 (5332c682). The emitted LLVM IR is the same apart from the `llvm.amdgcn.make.buffer.rsrc` size operand type. Both builds use 256 VGPRs. With 3.12 the 112 bytes of scratch are touched only outside the K loop; with 3.14 the K loop gains 31 scratch loads and stores (`scratch_load_b128`/`scratch_store_b128`) per iteration and the kernel runs about 2x slower (1258 to 2555 us median over 11 launches on a Radeon 8060S). Input and script attached. Two observations for the config heuristic too: the selected tile does not fit in 256 VGPRs on either build, and `workgroup = [128, 64, 0]`, `subgroup = [2, 2, 0]` on 256 threads needs no scratch and runs the same matmul at 1083 to 1217 us on 3.14.
