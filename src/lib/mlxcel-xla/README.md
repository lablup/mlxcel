# mlxcel-xla

OpenXLA / StableHLO compiler-family inference backend for mlxcel (issue #449,
ADR 0004 Track B). **Default-off.** The root crate compiles this only under the
`xla-backend` feature, so Apple-Silicon and CUDA shipping builds never touch it.

It hosts [`XlaInferenceSession`], which fills in the engine-neutral
`InferenceSession` contract from `mlxcel-core` (token-level `prefill` /
`decode_step` with on-device sampling). A model is authored once as a StableHLO
graph (the Rust emitter, issue #451), `iree-compile` lowers `prefill` and a
single-token `decode_step` to a vmfb, and the IREE runtime executes them with the
weights resident on the device and the next-token argmax computed on-device.

## Two feature gates

| Build | What compiles | Needs IREE dist? |
|-------|---------------|------------------|
| default / `--features xla-backend` (root) | Pure Rust: the crate + seam. `prefill` / `decode_step` return a clear "built without `iree`" error. | No (so CI builds it) |
| `--features xla-iree` (root) = `xla-backend` + `mlxcel-xla/iree` | Real execution: the C shim (`csrc/xla_iree.c`) is compiled against the prebuilt IREE runtime and the session drives the bundled graphs. | Yes (`IREE_DIST`) |

Why the split: `--features xla-backend` must stay buildable in CI, which has no
IREE distribution. The native execution path is behind the extra `iree` feature.

## Running it (Phase 3 M2)

```bash
# 1. Get the prebuilt IREE dist (runtime static libs + headers + iree-compile).
#    Pin the version used to author the bundled vmfbs (see spike/iree-ffi).
export IREE_DIST=/path/to/extracted/iree-dist-<ver>-linux-<arch>

# 2. Build with real execution on.
cargo build --release --features xla-iree

# 3. Select the backend at runtime and generate.
MLXCEL_BACKEND=xla ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "..." -n 48
```

CPU (`local-task`) is the proven path, token-exact (48/48) vs the HF temp-0
reference. `MLXCEL_XLA_DEVICE` selects the HAL device (default `local-task`).

### CUDA (GPU) build

The prebuilt dist is CPU/Vulkan only (no CUDA driver, and its `iree-compile` has
no CUDA codegen). The CUDA path therefore uses a **source-built cuda-enabled IREE
runtime** plus a **cuda-capable `iree-compile`**, version-matched to each other.
It is a separate, mutually-exclusive build mode (set `IREE_CUDA_HOME` instead of
`IREE_DIST`). `make iree-cuda` (wrapping `scripts/iree/setup-cuda.sh`) automates
it: it installs the pinned cuda `iree-compile` into a private venv and
source-builds the version-matched runtime (`local-task`/`local-sync`/`cuda`
drivers), then prints the env. Idempotent: re-running reuses the clone/build/venv.

```bash
# 1. Source-build the cuda IREE runtime + pinned iree-compile (idempotent).
make iree-cuda                                 # or `make iree` (auto-detects the host)
eval "$(scripts/iree/setup-cuda.sh --env)"     # export IREE_CUDA_HOME / _COMPILE / MLXCEL_XLA_IREE_COMPILE
# (inspect the resolved paths + pinned version any time: `make iree-env`)

# 2. Build with real execution on.
cargo build --release --features xla-iree

# 3. Run on the GPU.
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "..." -n 48
```

Validated on a GB10 (Grace-Blackwell, sm_121): token-exact 48/48, ~5 tok/s
(~2.6x the CPU path). Vulkan via the prebuilt dist does **not** work on the GB10
(IREE's Vulkan allocator vs NVIDIA's unified memory), so CUDA is the GPU path.

The prefill is compiled for the GPU that runs it (issue #4365). Without `--iree-cuda-target` `iree-compile` targets `sm_60` (Pascal), which has no tensor cores, and every prefill matmul runs as scalar f32 arithmetic. The loader asks the IREE CUDA device for its compute capability and passes the newest target that IREE 3.14 knows and the GPU can run: `sm_121` on a GB10, `sm_89` on Ada and on Hopper, which IREE has no target for. If the capability cannot be read, the loader warns once and the prefill keeps the slow default. The decode graph also keeps the default target, because its few-row matmuls ran at the same speed with either one. A bundle that embeds a `compute_80` kernel (Gemma 3n Q4, native 4-bit projections) stays on `sm_80` as a whole.

The separately compiled Qwen2-VL and Qwen2.5-VL vision encoders use the same CUDA target selection as prefill for f16 and bf16 contractions, including Qwen2.5-VL diagnostics (#4441). Their f32 graphs and the other vision and audio encoders keep the default target. The flags are part of the vmfb cache key, so an artifact of the old target is not reused. Prefill timings and the attribution are in [`docs/benchmark_results/xla-cuda-prefill-gb10-2026-12-24.md`](../../../docs/benchmark_results/xla-cuda-prefill-gb10-2026-12-24.md).

### ROCm (HIP) build

Like the CUDA path, the ROCm/HIP path uses a **source-built HIP-enabled IREE
runtime** (`IREE_ROCM_HOME`) paired with a **ROCm-capable `iree-compile`**
(`MLXCEL_XLA_IREE_COMPILE`) at the same pinned version (the stable release
`v3.14.0`, iree-org commit `5332c682`; its `iree-compile --version` reports
`3.14.0rc20261115`).
`make iree-rocm` (wrapping `scripts/iree/setup-rocm.sh`) installs the pinned
compiler wheel into `<IREE_ROCM_HOME>/venv`, source-builds the runtime with the
`local-task`, `local-sync`, and `hip` HAL drivers, and auto-detects the single
host AMD GPU architecture (`MLXCEL_XLA_ROCM_TARGET`, e.g. `gfx1151`) from
`rocminfo` / `amdgpu-arch`.

```bash
# 1. Source-build the ROCm/HIP IREE runtime + pinned iree-compile (idempotent).
make iree-rocm                                 # or `make iree` (auto-detects the host)
eval "$(scripts/iree/setup-rocm.sh --env)"     # export IREE_ROCM_HOME / _COMPILE / MLXCEL_XLA_ROCM_TARGET
# (inspect the resolved paths + target + pinned version any time: `make iree-env`)

# 2. Build with real execution on.
OPENSSL_INCLUDE_DIR=/usr/include OPENSSL_LIB_DIR=/usr/lib/x86_64-linux-gnu \
  cargo build --release --features xla-iree

# 3. Run on the AMD GPU (requires MLXCEL_XLA_ROCM_TARGET=<gfx...>).
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=hip ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "The capital of France is" -n 48
```

Qualified on an AMD Ryzen AI Max+ 395 w/ Radeon 8060S (`gfx1151`, ROCm 10.0 /
HIP 7.15, Debian 13, kernel 6.18.12; full report in
[`docs/benchmark_results/xla_iree_rocm_qualification.md`](../../../docs/benchmark_results/xla_iree_rocm_qualification.md)):

- **Single-sequence greedy (`Llama-3.2-1B-Instruct-4bit`, `n=64`):** `64/64`
  token-exact against the CPU `f32` oracle across `f32` (`5.71 tok/s`), `f16`
  default (`11.30 tok/s` at `n=64`, `14.16 tok/s` at `n=32`), `bf16`
  (`10.02 tok/s`), and `MLXCEL_XLA_QUANT=packed` (`0.07 tok/s`).
- **Continuous batching (`XlaBatchEngine` / `xla_batch_bench`, `f16`):**
  `100%` reference-exact (`8/8` requests at `B_max=4`, `65.80 tok/s` mean;
  `16/16` requests at `B_max=8`, `82.06 tok/s` mean).
- **HTTP server (`mlxcel-server`):** non-streaming and streaming
  `/v1/completions` verified on `device=hip`; 20-iteration stability smoke loop
  completed `20/20` identical runs with steady `147.8 MiB` post-exit VRAM.

#### Native 4-bit projection GEMV (`MLXCEL_XLA_QUANT=native`)

`MLXCEL_XLA_QUANT=native` keeps the checkpoint's packed 4-bit projections resident in the decode graph (and, on the single-sequence graph, the LM head) and runs each through a native GEMV, instead of uploading f16-expanded weights. It applies on `hip` and, for the single-sequence graph, on `cuda`; the description below is the hip path, and the CUDA port follows it. The kernel is `csrc/qmv4.hip` in the MLX affine layout (8 nibbles per `ui32`, `group_size` 64, f16 activations and scales/biases, f32 accumulate). At model load it compiles with `hipcc --genco -O3 --offload-arch=$MLXCEL_XLA_ROCM_TARGET`, caches the HSACO under the temp directory by kernel-content hash plus architecture (and, for the ragged graph, the batch bucket's bound), and embeds it in the decode graph as a `hal.executable.source @custom_qmv` external object, so each projection or fused projection group is a single `flow.dispatch`. The packed weight operand is declared signless `i32` in the graph because the StableHLO input pipeline legalizes unsigned integers away and a `flow.dispatch` carrying a `ui32` operand has no legalization; the kernel reads the buffer as `uint32_t`, so the bits are unchanged.

The same HSACO carries two exports. Rows with K < 4096 use `@qmv4_kernel`, where each warp owns one output row, a 256-thread workgroup covers eight rows, lanes load 16 bytes (`uint4`) at a time, and the reduction is a warp shuffle. Rows with K >= 4096 (the down projection) use `@qmv4_row_kernel`, which puts the whole workgroup on one row: at that width one warp per row leaves too little memory parallelism in flight and the block-per-row layout measured about 1.6x faster. The LM head joins the path when the checkpoint stores it 4-bit (decided from the tensor dtype, not `config.json`), which turns its 525 MB f16 stream per step into 131 MB; prefill keeps a loader-dequantized `[H, V]` operand, so the head matrix is never reconstructed in the graph.

q, k and v share one launch (`@qmv4_qkv_kernel`) and so do gate and up (`@qmv4_gateup_kernel`), each with its own binding set and output per weight but one selection over the cumulative row count, so the activation row is read once per group and the step issues 65 GEMV launches instead of 113. Those two kernels live in their own `hal.executable.source` blocks because their pipeline layouts differ from the single-output exports.

Measured on the same `gfx1151` host (Llama-3.2-1B-Instruct-4bit, greedy, `n=128`, `MLXCEL_XLA_CONTEXT_CAPACITY=256`, warm vmfb): **113 tok/s** (109 to 118 across rounds) against **31.5 tok/s** for the default f16-resident path as it ran before the #2873 tuning (that path now reaches about 74 tok/s, see the f16 breakdown below), about 3.6x at the time, with byte-identical greedy output on two prompts. Token identity also holds on the untied `Qwen2.5-Coder-7B-Instruct-4bit`. A `rocprofv3` trace puts the decode step at about 7.1 ms (5.30 ms of kernel time): the packed projections 3.5 ms (head 0.62, gate/up 1.31, down 1.00, q/o 0.23, q/k/v 0.31), attention 1.3 ms, and about 1.8 ms of dispatch gaps. A paired A/B at `n=256` on the same binary measures the fused launches at 122.7 tok/s against 117.0 for the per-projection form, about 5%, with every paired round positive. The switch covers both engines: the single-sequence decode graph and, since #2922, the ragged continuous-batching graph behind `XlaBatchEngine`, `xla_batch_bench`, and the OpenXLA serve worker. It is a no-op on an unquantized checkpoint, and when `hipcc` is missing, the architecture is unsupported, or the checkpoint is not 4-bit group-64, model load logs a warning and falls back to the f16 path.

On `MLXCEL_XLA_DEVICE=cuda` (issue #2905) the single-sequence decode graph takes the same path. `csrc/qmv4.cu` carries the six single-sequence entry points of `csrc/qmv4.hip` (`qmv4_kernel`, `qmv4_row_kernel` and the fused q/k/v and gate/up pairs) with one change, `__shfl_down_sync` for `__shfl_down`, and a unit test holds the two sources line-for-line equal so they cannot drift. `build.rs` compiles it with `nvcc` to `compute_80` PTX next to the Gemma3n kernel when the crate builds against a CUDA IREE runtime (`IREE_CUDA_HOME`) and `nvcc` is available. No compiler is invoked at model load. The PTX is embedded for `#hal.executable.target<"cuda", "cuda-nvptx-fb">` and the decode graph is compiled with `--iree-cuda-target=sm_80`. The emitter is shared: the CUDA graph is the hip graph with the target alias and the embedded object swapped, which another unit test pins. A build without `nvcc` still enables the CUDA IREE runtime but omits both custom PTX artifacts. The dense native loader then warns once and keeps the f16 path. Gemma3n CUDA Q4 still rejects a missing artifact rather than silently changing its numerics. An available compiler that rejects a kernel remains a hard build error. Builds without a CUDA IREE runtime also carry no PTX. The multi-row exports are not ported, so on `cuda` the ragged graph keeps the f16 weights whatever the switch says.

Measured on a DGX Spark GB10 (sm_121, CUDA 13.0, driver 580.178.04) with the same settings (greedy, `n=128`, `MLXCEL_XLA_CONTEXT_CAPACITY=256`, warm vmfb, two prompts, two timed rounds each): **58.7 to 70.3 tok/s** against **20.0 to 21.1 tok/s** for the f16-resident path on Llama-3.2-1B-Instruct-4bit, about 3.2x, and 19.1 to 19.5 against 5.9 tok/s on the untied `Qwen2.5-7B-Instruct-4bit`, with identical greedy output on both prompts for both checkpoints. Identity with the f16 path is measured, not guaranteed: the kernel dequantizes each weight in f32 where the f16 graph multiplies weights already rounded to f16, so a step whose two best logits tie can break the other way. Compared id for id over twelve 128-token raw-prompt trajectories (six per checkpoint, `xla_traj_dump`), eleven match; the twelfth, on Qwen2.5-7B, parts at token 67, a position where the MLX backend reports the same log-probability for both candidates and picks the native path's token. An `nsys --trace=cuda` run puts GPU kernel time per decode step at 8.2 ms against 41.7 ms, at 309 launches per step in both graphs: the 113 f16 `vecmat` launches (39.5 ms) become 65 GEMV launches (5.9 ms: gate/up 2.79, o and head 1.78, down 0.74, q/k/v 0.61), and 48 small elementwise launches (under 0.1 ms together) appear around them. The largest single change is the down projection, 1.09 ms per launch as an f16 `vecmat` against 46 us in `qmv4_row_kernel`.

The ragged graph uses multi-row exports from the same HSACO (`@custom_qmv_multi`, `@custom_qmv_qkv_multi`, `@custom_qmv_gateup_multi`, each with a warp and a block-per-row form). `B` travels as a push constant (4 or 8, the bundled `RAGGED_B_VALUES`), every output row keeps `B` accumulators so one weight read serves the whole batch, and the fused q/k/v and gate/up forms stay one launch per layer. The LM head stays on the f16 `dot_general` path in this graph. A ragged decode step for llama-3.2-1b therefore issues 65 launches instead of 113, independent of `B`, and the block-per-row forms reduce all rows' partials in one shared-memory pass with a single barrier. Each batch bucket compiles its own bound: the loader builds one HSACO with `-DQMV4_MAX_B=<bucket>` for a narrower bucket and reuses the default artifact for the widest, so a `B=4` step no longer carries the register pressure, 1 KiB shared-memory reduction buffer or predication branches of `B=8`. A controlled interleaved A/B on one binary, swapping only the embedded HSACO, measures a median 42.3 to 43.6 tok/s at `B=4` (`--requests 8 --maxcap 24`) with the narrow artifact ahead in all five paired rounds, and 50.7 to 52.1 tok/s at `--requests 16`; `B=8` runs the unchanged default artifact. Every run prints `REFERENCE-EXACT`. The absolute rates are host-dependent, and the #2933 targets could not be reproduced in that window because the f16 ragged weight upload on current HEAD takes about 4.8 s against about 0.7 s on the pre-#2933 binary.

#### Decode step breakdown (issue #2886)

The native path's remaining decode time was measured on `gfx1151` (Ryzen AI Max+ 395 / Radeon 8060S, ROCm 10.0 / HIP 7.15, kernel 6.18.12) with `rocprofv3 1.3.5 --kernel-trace -f csv`, Llama-3.2-1B-Instruct-4bit, `MLXCEL_XLA_QUANT=native`, greedy, capacity 512. Two runs, `n=1` and `n=128`, are differenced per kernel and divided by 127, so the shared prefill cancels and only decode steps remain. Before the change below (main at `1bd27968`) the traced step was 5.054 ms, of which 3.976 ms was GPU kernel time and 1.077 ms dispatch gaps across 281 dispatches:

| kernel | calls/step | ms/step | us/call | MB/launch | GB/s |
|---|---|---|---|---|---|
| `qmv4_gateup_kernel` (gate + up) | 16 | 1.312 | 81.9 | 18.87 | 230 |
| `qmv4_row_kernel` (down) | 16 | 0.998 | 62.6 | 9.44 | 151 |
| `qmv4_kernel` (LM head) | 1 | 0.619 | 618.6 | 147.75 | 239 |
| `qmv4_kernel` (o) | 16 | 0.231 | 14.4 | 2.36 | 163 |
| `qmv4_qkv_kernel` (q + k + v) | 16 | 0.329 | 20.4 | 3.54 | 172 |
| KV convert-and-transpose `512x8x64_f32xf16` | 32 | 0.184 | 5.78 | 1.5 | 263 |
| attention matmuls | 32 | 0.075 | 2.3 | - | - |
| norm reductions | 33 | 0.056 | 1.7 | - | - |
| argmax (two-stage reduce) | 2 | 0.033 | 16.5 | - | - |
| softmax | 16 | 0.019 | 1.2 | - | - |
| small elementwise + copies | ~101 | 0.119 | ~1.2 | - | - |

The step streamed 695 MB of packed weights (gate/up 302, down 151, head 148, q/k/v 57, o 38), which at the 240 GB/s the head and gate/up reach is a 2.9 ms floor: the 4-bit format question is settled and only per-kernel efficiency and launch count remain. `qmv4_gateup_kernel` and the head sit at that roofline; down (151 GB/s), q/k/v (172) and o (163) leave about 0.49 ms per step of bandwidth headroom, 0.35 ms of it in the down projection. The rest of the kernel time is fixed per-layer overhead (attention, norms, softmax, argmax, the 32 cache layout transposes), and the 1.077 ms non-kernel time is launch-gap bound at about 3.8 us per dispatch. Neither item #2873 owns is present on this path: the native step issues no `vecmat` at all, and the argmax is already a two-stage reduce at 0.033 ms. They applied to the default f16 graph until the tuning described in the next section; it now runs at 73.5 to 74.5 tok/s.

#### Decode step breakdown (the default f16 path, issue #2873)

The default f16-resident path was measured on `gfx1151` with the protocol the other breakdowns use: `rocprofv3 1.3.5 --kernel-trace -f csv`, Llama-3.2-1B-Instruct-4bit, greedy, capacity 256, `MLXCEL_XLA_QUANT` unset, and two runs, `n=1` and `n=128`, differenced per kernel and divided by 127 so the shared prefill cancels. Before the change below (main at `b21825cf`) the untraced step was 24.06 ms (41.6 tok/s), 279 dispatches per step, and 24.44 ms of trace kernel time.

The compiler's default tile for a rank-1 vecmat is `thread = [8, 0]`, `workgroup = [256, 0]` for every output width at or above 2048, so the launch has N/256 workgroups of one warp each: 8 for the 2048-wide q, o and down projections and 32 for gate/up. That is under one wave on a 20-WGP device and the serial K reduction (the default chunk is 4) cannot hide memory latency. The same run put the 128256-wide LM head, which launches 501 workgroups, at 153 GB/s against 42 GB/s for q/o, so the gap tracks the grid size, not the tile choice; the 512-wide k and v, where the compiler already picks one output per thread, sat at 44 GB/s with the same 16-warp launch and the 4-wide reduction chunk. The tuning spec now gives every single-row vecmat whose output width is between 128 and 8192 one output per thread with `reduction = [0, 32]`, whatever K is: 64 warps for q, o and down, 256 for gate/up, 16 for k and v with an eight times larger reduction chunk. The tile does not depend on the reduction length (each output still walks K serially), so the same match covers the projections of larger hidden sizes; the LM head and wider long-K shapes keep the previous config because their activation re-read grows with N. Nothing else changes: no dispatch is added, the weights are not rearranged, and the reduction order is untouched.

The same spec also carries a gfx11-only match for the batched prefill projection (an `[M, K]` f16 activation by an `[N, K]` f16 weight into f32, M a multiple of 128 in [128, 512]), added for issue #3763. IREE 3.14's default tile for that shape needs more than 256 VGPRs per wave and spills inside the main loop; the replacement 256-thread `128 x 64` tile needs no scratch and is bit-identical. It names the RDNA3 WMMA intrinsic, so it is attached only when `MLXCEL_XLA_ROCM_TARGET` starts with `gfx11` (the gfx11 variant is cached under its own `rocm-bigk-vecmat-gfx11-` name); gfx12 and CDNA targets keep the base spec. Measurements are in [the IREE 3.14 requalification](../../../docs/benchmark_results/xla-iree-3.14-requalification-gfx1151-2026-12-03.md).

| kernel | calls/step | before ms | after ms | before GB/s | after GB/s |
|---|---|---|---|---|---|
| `vecmat_2048x2048` (q, o) | 32 | 6.314 | 1.224 | 42 | 219 |
| `vecmat_512x2048` (k, v) | 32 | 1.537 | 0.826 | 44 | 81 |
| `vecmat_8192x2048` (gate, up) | 32 | 7.656 | 5.492 | 140 | 196 |
| `vecmat_2048x8192` (down) | 16 | 5.160 | 2.333 | 104 | 230 |
| `vecmat_128256x2048` (LM head, unchanged config) | 1 | 3.428 | 2.300 | 153 | 228 |
| argmax (two-stage reduce) | 2 | 0.031 | 0.030 | - | - |
| all kernels | 279 | 24.44 | 12.48 | - | - |
| decode step (untraced) | - | 24.06 | 13.54 | - | - |

The untraced step falls to 13.54 ms (73.5 to 74.5 tok/s across runs) and the remaining ~1.06 ms is launch-gap and host time. The small-N projections now sit at the head's bandwidth (q/o 219 against 228 GB/s in the same trace; down 230) and gate/up at 196. The head keeps its config and is the bandwidth reference of each trace rather than a changed row: its 153 to 228 GB/s difference between the two runs is the clock state of the traces, and the q/o gap survives it (42 GB/s against 153 before, 219 against 228 after). Relative to that reference, gate and up move from 0.92 to 0.86 of the head's bandwidth, so their 140 to 196 GB/s absolute change is smaller than the 1.49x the unchanged head records between the traces and is not separable from it; q/o (0.27 to 0.96 of the head) and down (0.68 to 1.01) sit outside that difference. k and v remain at 81 GB/s useful, 162 GB/s counting the activation each thread re-reads, because N = 512 caps one output per thread at 16 warps; raising that needs a concatenated k/v (or q/k/v) upload-time weight layout, which the 0.8 ms/step total bounds at roughly 0.5 ms of headroom and is left to a follow-up.

The two traces are separate runs, not interleaved, so the head's own 1.49x between them is the reading this breakdown asserts: the trace's 1.96x total overstates the change, and the effect size that carries is the paired interleaved A/B (`scripts/xla/ab_decode_pair.sh`, same model, capacity and token budget, 6 rounds), which measures 41.05 to 73.98 tok/s, +80.25%, won in 6 of 6 rounds with `text EQUAL`. The per-kernel columns are for attribution and are read through the head as the same-run control.

The same match covers larger hidden sizes because the tile does not depend on K. On the untied `Qwen2.5-Coder-7B-Instruct-4bit` (hidden 3584, intermediate 18944, 28 layers) the untraced decode runs at 15.44 to 15.46 tok/s (8.28 s for 128 tokens), with greedy output unchanged over 48 tokens, against 12.28 tok/s before the change, and 12.94 with a first version whose separate short-K matcher capped K at the 1b model's 2048. That first version reached only the down projection on this checkpoint: q and o have K = 3584 and kept the compiler default, which the executable-configuration dump confirms (q, k, v, o and down now carry one output per thread; gate/up at N = 18944 and the 152064-wide head keep the default, and their share of the step is why the checkpoint gains 26% rather than the 1b model's 77%). The K bound was doing no work once both long-K and short-K matchers carried the same tile, so the spec has one narrow matcher keyed on the output width alone.

A hand-written split-K did not have to be tried to reach that point, and the compiler's own split-reduction path cannot express one here: `SetSplitReductionSizes` requires a matmul-like op with at least two parallel loops, and a rank-1 vecmat has one, while a lowering config can only tile the reduction inside a workgroup, not add workgroups over it. The argmax item was already fixed on this main by #2875, which is why its two stages above measure 0.030 ms against the 3.86 ms serial one-lane scan in the issue.

The single-sequence decode now stores its KV globals in the contraction precision (f16 on `hip`/`cuda`, bf16 under `MLXCEL_XLA_PRECISION=bf16`, f32 on the CPU), and `kv_import` still takes the f32 prefill result and narrows it once per request. The per-step cache operands are bit-identical because the f32 cache was already rounded to f16 on every read, so rounding once at write changes no value. The 32 cache dispatches stay as layout transposes, but they no longer convert: each drops from 5.78 to 3.90 us because it reads a 0.5 MB f16 slab instead of 1 MB of f32, and the traced step falls to 4.895 ms (204.3 tok/s). Untraced, the same command measures 196.1 tok/s (median of three, 5.10 ms per step) against 190.2 tok/s before. Paired A/B runs (`scripts/xla/ab_decode_pair.sh`) bound how much of the step that buys in practice: at capacity 512 (four runs, 50 paired rounds) the medians straddle zero and 27 of 50 rounds favor the new arm, so the saving is inside this host's noise at that slab size; at capacity 2048 (12 rounds) the median is 178.02 to 183.09 tok/s, +2.85%, with 9 of 12 rounds ahead. The removed conversion scales with the KV slab, so the effect only clears the noise at the larger capacity a long-context decode uses. The transpose itself is the batched score/context operand's layout change, the shape the `#2921`/`#2956` tuning spec matches, so removing it would mean changing that contraction rather than the cache.

### macOS (Apple Silicon, Metal) build

On Apple Silicon, **MLX is the default and primary backend**; this OpenXLA path
is a development / parity path, opt-in exactly like CUDA. IREE publishes no macOS
`iree-dist` (only linux dists + python wheels), so the runtime is **source-built**
like the CUDA path. `make iree-metal` (wrapping `scripts/iree/setup-macos.sh`)
automates it: it installs the pinned macOS `iree-compile` (metal-spirv codegen)
from the universal2 wheel into a
private venv, source-builds the IREE runtime (`local-task`/`local-sync`/`metal`
drivers), and prints the env.

```bash
# 1. One-time setup: source-build the IREE runtime (idempotent).
make iree-metal                              # or `make iree` (auto-detects the host)
eval "$(scripts/iree/setup-macos.sh --env)"  # export IREE_MACOS_HOME, MLXCEL_XLA_IREE_COMPILE
# (inspect the resolved paths + pinned version: `make iree-env`)

# 2. Build with real execution on (alongside the usual MLX features).
cargo build --release --features metal,accelerate,xla-iree

# 3. Opt into XLA at runtime; MLX stays default when MLXCEL_BACKEND is unset.
#    On Apple Silicon the XLA device defaults to `metal`, so just:
MLXCEL_BACKEND=xla ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "The capital of France is" -n 48
#    Force the CPU path (token-exact vs the HF temp-0 reference) if you need it:
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=local-task ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "The capital of France is" -n 48
```

On Apple Silicon `MLXCEL_XLA_DEVICE` defaults to `metal` (the GPU); set it to
`local-task` to force the CPU path. Validated on an M1 Ultra: `metal` is
token-exact with the `local-task` path (which is itself token-exact vs the HF
temp-0 reference) and ~1.9x its tok/s.

This is a correctness / parity path, **not** a performance path: on the same
M1 Ultra and model (Llama-3.2-1B-Instruct, greedy, 64 tokens), MLX runs at
~186 tok/s versus ~1.6 tok/s for XLA-on-Metal (~117x), because the bundled XLA
graphs are f32 and use generic metal-spirv codegen with a per-step host logits
readback, while MLX uses bf16 hand-tuned Metal kernels. MLX remains the
production Apple-Silicon backend; XLA-on-Metal exists to run the same StableHLO
graphs that target CUDA/Linux on a Mac for development and parity.

The root `build.rs` macOS arm uses Apple `ld` (`-force_load`, no
`--whole-archive` / `--start-group` / `-lgcc`) and links the
Metal/Foundation/QuartzCore frameworks; the C shim is unchanged (the `metal`
driver registers via `use_all_available_drivers`).

### Precision (low-precision matmul)

The contraction (matmul) input precision is authored in the emitted StableHLO
graph, so it applies on every IREE target (CPU, CUDA, ROCm/HIP, Metal, and future NPUs),
not just one backend:

- `f16` / `bf16`: demote the f32 inputs of every `dot_general` to the narrow
  type while keeping the f32 accumulate and output, so only the matmuls change
  and the sensitive elementwise ops (norm, softmax, RoPE) stay f32. A blanket
  program-wide f32 to f16 is deliberately not done (it regressed accuracy and was
  slower).
- `f32`: no demotion.

**Default is per device:** `f16` on the GPU devices (`metal`, `cuda`, `hip`), `f32` on
the CPU (`local-task` / `local-sync`). `MLXCEL_XLA_PRECISION` (`f16` | `bf16` |
`f32`) overrides the default on any device. So on Apple Silicon the Metal path
runs f16 by default:

```bash
# f16 by default on metal (the device default); no env needed:
MLXCEL_BACKEND=xla ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "..." -n 48
# Force f32 for a token-exact reference:
MLXCEL_XLA_PRECISION=f32 MLXCEL_BACKEND=xla ./target/release/mlxcel generate \
  -m <Llama-3.2-1B-Instruct dir> -p "..." -n 48
```

On an M1 Ultra (Llama-3.2-1B-Instruct, greedy) `f16` is ~1.9x the `f32` tok/s and
token-exact with it. The same graph change also speeds up the CPU path. Weights
are uploaded f32 and demoted in the graph. Keeping the resident weights small is
the separate weight-quantization axis (`MLXCEL_XLA_QUANT=packed`, issue #516): an
MLX 4/8-bit checkpoint uploads the packed `ui32` weight + its own f16, bf16 or f32 scales/biases and
dequantizes in the graph. It is token-exact but off by default, because IREE does
not fuse the in-graph dequant into the matmul on CUDA, so it regresses throughput
(see "int8 packed dequant on GB10 / CUDA" below). This is a transferable,
correctness-first lever; it does not close the gap to MLX (see the perf note above).

### Checkpoint layouts (issue #4191)

The weight upload addresses every shard of a checkpoint by tensor name (`src/checkpoint_shards.rs`), so a tensor and its quantization companions may sit in different shards (`olmo-3.1-32b-think-4bit` stores `up_proj.biases` in a later shard than the `.weight` and `.scales`). A name stored in two shards is refused when a graph weight reads it.

Checkpoints that store MoE experts one tensor each (stock Mixtral `experts.{e}.{w1,w3,w2}` and Qwen1.5-MoE `experts.{e}.{gate,up,down}_proj`) load too: the upload stacks the per-expert tensors into the `[experts, ...]` bank the graph takes, in index order. Every expert must share one dtype and shape, the count must match the config, and a per-expert tensor stored in two shards is refused. The names come from `mlxcel_model_spec::expert_layout`, the rule the MLX loader stacks with.

A checkpoint that nests a family's tensors under another root resolves once per checkpoint (`src/checkpoint_root.rs`, rules in `mlxcel_model_spec::tensor_names`): Qwen3.5 text under `model.language_model.`, `language_model.model.` (mlx-vlm) or bare `model.`, and Gemma 3n audio under `model.` or at the top level. A checkpoint under none of the known roots, or under two, fails naming the probe tensor.

### Dense families (issue #4194)

A dense decoder that differs from Llama only in configuration is one row of the table in `src/emitter/dense_family.rs`, keyed by the `config.json` `model_type`. The backend-neutral facts of each row (norm kind, block layout, query/key norm, RoPE layout and base, tie default) come from `mlxcel_model_spec::dense_family`, which the MLX `olmo`, `ernie4_5`, `glm4` and `hunyuan_v1_dense` models read too. The rows cover `llama`, `mistral`, `ministral3`, `minicpm`, `seed_oss`, `mimo`, `internlm3`, `exaone`, `granite`, `cohere`, `cohere2`, `stablelm`, `starcoder2`, `ernie4_5`, `exaone4`, `hunyuan_v1_dense`, `olmo` and `glm4`. GraniteMoE (`granitemoe`) is not a row, but it takes its attention block from the `granite` row and its MoE FFN from `src/emitter/moe_families.rs`.

A row refuses at load, naming the field, any variant the graph cannot reproduce. For the `mistral`, `ernie4_5`, `exaone4` and `olmo` rows this includes a non-null Mistral `sliding_window` (v0.1; v0.2 and later write `null`), ERNIE 4.5 `use_bias = true`, EXAONE 4 hybrid attention (`sliding_window_pattern`, or a `layer_types` entry other than `full_attention`) and the OLMo options listed in `src/emitter/dense_family_readers.rs` (for example `clip_qkv` or grouped key/value heads).

### Ministral 3 and Devstral Small 2 (issue #4282)

Ministral 3 (`mistral3` wrapper, text decoder `ministral3`) is the Llama forward with YaRN and one addition: every layer scales its queries by `log1p(floor(pos / original_max_position_embeddings)) * llama_4_scaling_beta + 1`. The scale is the one the Llama 4 graph computes for its NoPE layers (`Config::attn_temperature`), with position offset 0 instead of 1 and on every layer, so it stays 1 up to position 16383 of the released checkpoints and is about 1.07 from there to 32767. Decode, ragged decode (each row by its own position) and prefill apply it; without a beta, or with 0, the graph is the plain YaRN one. `mlxcel_model_spec::llama4::query_scale` is the scalar reference both backends read. The uniform batched decode has no query scale and refuses the family.

- **Wrapper** (`src/emitter/mistral3_config.rs`). `tie_word_embeddings`, `quantization` and `quantization_config` at the wrapper root apply when `text_config` does not set them. The 8B and Devstral configs declare their untied head only at the root. When neither declares the tie, the wrapper default is tied. A top-level `ministral3` config must declare it, because Hugging Face and MLX default differently. An untied checkpoint without `lm_head.weight` fails on the missing tensor.
- **Text only.** The Pixtral tower and the projector are not compiled, and an image request is refused with "does not support image input".
- **Refused by name**: a non-null `sliding_window`, a `layer_types` value that is not an array of `full_attention`, `attention_bias = true`, `is_causal` other than `true` (Nemotron-3-Embed declares `false`), a `NemotronForDecision` architecture or `auto_map`, a `llama_4_scaling_beta` that is not a finite non-negative number, an `original_max_position_embeddings` that is absent, 0 or beyond i32 while the beta is not 0, a config without a RoPE block, a beta in `rope_parameters` that a flat `rope_scaling` hides, `fp8` quantization, and a `mistral3` wrapper over any other text decoder.

The structural fixture is `assets/ministral3-tiny` (original context 4, wrapper form, untied head).

### Per-layer attention table and Gemma 4 (issue #4199)

The shared attention core reads each layer's attention shape from one `LayerAttn` row (`src/emitter/layer_attn.rs`): sliding or full, the window, the head size, the KV-head count, whether the value is the key projection, the RoPE table and rotated width, and the layer whose K/V it reads (Gemma 4 E2B / E4B, see the next section). A uniform family stores no table: `Config::layer_attn` builds its row from the global config fields, so its graphs are byte-identical to the ones emitted before the table existed. A family whose layers differ stores a table in `Config::layer_attn_table`.

The KV cache stays one `[slabs, capacity, cache_heads, cache_dim]` tensor, one slab per visit of a layer that owns its K/V. When a stored table has a row whose KV shape differs from the global `[n_kv, head_dim]` (Gemma 4), a cache row is `[1, max(n_kv * head_dim)]`, and each layer reads and writes its own `n_kv * head_dim` prefix of it, so the runtime's cache contract is the one MLA already uses. A table whose rows all have the global shape (Llama 4) keeps the standard `[n_kv, head_dim]` row (`Config::table_flattens_cache`).

A row's `kind` is `Full`, `Sliding` (key `s` iff `pos - s < window`) or `Chunked` (Llama 4: key `s` iff `s <= pos` and `s / window == pos / window`). Each graph builds one windowed key mask over its causal mask, sliding or chunked (`Config::attn_window`), and the windowed rows read it; a table that mixes sliding and chunked rows is refused. Whether a layer rotates with RoPE is its row's `rope` (`Config::layer_uses_rope`), for a stored table and for the rows a uniform family derives (SmolLM3's NoPE mask, Cohere2's full layers), so the NoPE gate is read in one place.

Gemma 4 (`gemma4` and `gemma4_unified` wrappers, text decoders `gemma4_text` and `gemma4_unified_text`) is the first stored table. Its row in `src/emitter/dense_family.rs` uses the reader in `src/emitter/gemma4_config.rs`, and the layer facts come from `mlxcel_model_spec::gemma4_layout`, which the MLX Gemma 4 model reads too. Sliding layers use `head_dim` heads, `num_key_value_heads` and plain RoPE at the sliding base. Full layers use `global_head_dim` heads, `num_global_key_value_heads`, the key projection as the value (`attention_k_eq_v`, no `v_proj` tensor) and proportional partial RoPE (`RopeScaling::Proportional` in `src/emitter/rope.rs`: the exponents are normalized by the whole head and only the leading `partial_rotary_factor` of the pairs rotates). The block adds a weightless RMSNorm on each value head, a learned `[1]` scalar on each layer output, a unit attention scale and the final logit soft-cap. Only the text decoder is compiled; the vision and audio towers are not read.

The 26B-A4B checkpoints (`enable_moe_block`, #4233) run on the shared MoE primitive. Every layer keeps its dense GeGLU MLP and adds a routed GeGLU bank beside it (`MoeConfig::parallel_dense`): `post_feedforward_layernorm(post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(x))) + post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x))))` over the post-attention residual `x`. The router (`MoeScoring::TopKSoftmax`) projects `rms_norm(x) * scale * hidden^-0.5`, takes the top `top_k_experts` raw logits with the single-result top-k, and weights them by the softmax over the picks times `per_expert_scale`. The experts use `ExpertAct::GeGlu`. The config fields and tensor names come from `mlxcel_model_spec::gemma4_moe`, which the MLX model reads too. An affine bank stays packed on device (`Config::packed_expert_bank`); the f32 bank of the 4-bit checkpoint would need about 91 GB.

Refused at load, by name: a proportional sliding-layer RoPE. The quantized projection paths (`MLXCEL_XLA_QUANT=packed` and `native`) cover a stored table (#4250): a K=V layer declares no `v_proj` operand and reads its packed key projection as the value. `packed` is read by the single-sequence engine only, `native` needs f16 scales and biases (the mlx-community Gemma 4 conversions store bf16, so they fall back), and a projection with its own bits, or one left unquantized, dequantizes the whole set at load. The 26B-A4B checkpoints, like every MoE config, keep their attention and dense MLP projections dequantized. The `proportional` `rope_type` is accepted only for the Gemma 4 text decoders. The superseded uniform batched decode graph refuses a stored table; serving decodes through the ragged graph. ModelOpt NVFP4 checkpoints (`gemma-4-31b-it-nvfp4`) are refused by the quantization gate before the family reader runs.

### Gemma 4 E2B / E4B: KV sharing and per-layer input embeddings (issue #4234)

The E2B and E4B text decoders add three things to the Gemma 4 table, all read by `src/emitter/gemma4_config.rs`.

- KV sharing. The last `num_kv_shared_layers` layers have no `k_proj`, `v_proj` or `k_norm`. Each reads the K/V of the last unshared layer of its own attention type (`LayerAttn::kv_source`; the donor rule is `mlxcel_model_spec::kv_sharing`, which the Gemma 3n emitter reads too). A shared layer projects, norms and rotates only its query and scores it against the donor's cache slab, under its own window mask (`src/emitter/model_kv_share.rs`). It writes nothing, so the cache's layer axis counts only the layers that own K/V: 15 slabs for E2B's 35 layers, 24 for E4B's 42. `Config::attn_layer_index` maps a shared layer to its donor's slab. A table without `kv_source` keeps one slab per layer.
- Per-layer input embeddings (`Config::per_layer_input`). The input head gathers the token's row of `embed_tokens_per_layer`, adds the normed `per_layer_model_projection` of the input embedding, and gives one `hidden_size_per_layer_input`-wide slice per layer. Each layer gates its slice into the stream after the FFN residual and before the layer scalar. The op order lives in `src/emitter/ple.rs` and is shared with the Gemma 3n emitter, which passes its BF16 carrier ops in; the dense core's side is `src/emitter/model_ple.rs`. The embeddings are a function of the token ids, so the token prefill and both decode graphs build them, and the prepared-embeddings prefill entries refuse such a config by name.
- Per-layer MLP width (`Config::layer_mlp_widths`). `use_double_wide_mlp` (E2B) doubles the MLP of the KV-shared layers. The table is stored only when a layer differs from `intermediate_size`.

`embed_tokens_per_layer` holds `vocab_size_per_layer_input * num_hidden_layers * hidden_size_per_layer_input` values, about 9.4 GB of f32 for E2B and 11.3 GB for E4B. When the checkpoint stores it as an affine triple at the top-level bits and group size, it stays packed (`Config::packed_ple`, set by `src/iree_packed_ple.rs` in both loaders) and each graph gathers its tokens' rows and dequantizes only those (#4250). On `metal`, or when the table cannot be packed, it is dequantized at load like `embed`. Only the text decoder is compiled; the vision and audio towers, and with them the prepared-embeddings prefill, stay on the MLX backend. The `*-assistant-*` drafter checkpoints are a different model type and are not covered.

On CUDA, a decode with per-layer input embeddings compiles with the IREE default flags, as the Gemma 3n decode does (#3363): under aggressive fusion IREE 3.14.0 pulls the scaled input embedding, which also feeds the first RMSNorm, into a reduction dispatch as a second result and fails to distribute it. Such a bundle has no embeddings prefill module (embeddings-entry kind 2 of the C shim), and a prepared-embeddings prefill on it is refused by name.

Refused at load, by name: `num_kv_shared_layers >= num_hidden_layers`, a shared layer with no unshared layer of its type, and `hidden_size_per_layer_input > 0` without `vocab_size_per_layer_input`.

### Prefill from embeddings

The emitter exposes a second, non-overloaded StableHLO module named
`prefill_embeddings.main`. It begins at the shared transformer stack and returns
the same logits/argmax and per-layer K/V tensors as `prefill.main`; the existing
token module remains byte-identical at the compatibility capacity. `Lp` is the
configured static context capacity for both modules, not a separate embeddings
limit. Runtime and C-ABI wiring is intentionally a separate integration step.

After the model weights, the one-pass embeddings entry has one deterministic argument
order: `embeddings`, `positions`, `real_len`, `attention_bias`.

The caller always supplies these full-capacity tensors. When the entry runs in chunks ([Chunked prefill](#chunked-prefill)), the C shim cuts each chunk's rows out of them and the module takes `start`, `last_index` and the cache in place of `real_len`.

- `embeddings` is `[Lp, hidden_size]` f32 and contains post-token-embedding-scale hidden states. The graph performs no token lookup and applies neither Gemma's `sqrt(hidden_size)` scale nor an architecture embedding multiplier again.
- `positions` is `[Lp]` i32 and retains the existing one-dimensional text position contract. M-RoPE uses a later, distinct schema rather than changing this argument's meaning.
- `real_len` is an i32 scalar in `1..=Lp` and selects the output row at `real_len - 1`.
- `attention_bias` is `[Lp, Lp]` f32. `0.0` means allowed and the finite value `-1e30` means masked; NaN, infinity, and intermediate additive values are rejected. The caller supplies the complete static bucket, including padding rows. Token-parity padding retains the ordinary causal pattern on padded rows while real rows mask future and padded keys.

`PrefillEmbeddingsInputMetadata` and the additive-bias validator provide the
pre-compilation/invocation checks for hidden size, sequence length, dtypes,
position/mask shapes, `real_len`, and mask values. The embedding table remains a
weight argument because tied checkpoints use it as the LM head; untied
checkpoints continue to consume their dedicated `lm_head` in the same weight
order.

The pure-Rust structural/golden checks run with `cargo test -p mlxcel-xla --lib`.
The real execution fixture gathers embeddings from a deterministic tied and
untied checkpoint, compiles both modules for IREE llvm-cpu, and compares logits
plus every K/V element across one-token, nonzero-padding, and near-capacity cases:

```bash
spike/openxla/.venv/bin/python spike/openxla/prefill_embeddings_check.py
```

### Running the lib tests (issue #3365)

With `--features iree`, build the lib tests in the release profile:

```bash
eval "$(bash scripts/iree/setup-cuda.sh --env)"   # or setup-rocm.sh / setup-macos.sh
cargo test --release -p mlxcel-xla --lib --features iree
```

A compile-dependent test skips when it finds no `iree-compile`, and libtest counts that as a pass. Set `MLXCEL_REQUIRE_IREE=1` to make it fail instead; the CUDA compiles then also need an NVIDIA driver, so set it only on an NVIDIA host. The `xla-compile` CI job runs this command with the variable set (#4247).

The default-feature run (`cargo test -p mlxcel-xla --lib`) needs no IREE and works in any profile. The `--profile test-fast` build of the `iree` lib tests fails to link (undefined `iree_runtime_*` and `iree_hal_*` from `libxla_iree.a(xla_aux.o)`) for two reasons that combine. The IREE runtime recipe (whole-archive plus a link group) lives only in the root `mlxcel` `build.rs`, because link arguments emitted by a dependency's build script do not reach the binary that links it, so the `mlxcel-xla` lib test binary never receives the runtime archives. Release links anyway because fat LTO and `codegen-units = 1` drop the shim calls that no unit test reaches, so no reference to `xla_aux.o` survives; `test-fast` sets `lto = false`, keeps those references, and the link fails. A lib test that calls the shim (rather than the pure-Rust paths) would therefore fail in release too. Tests that need the real runtime belong in the root crate (`cargo test --features xla-iree`) or in an example, which get the recipe from the root `build.rs`.

`xla_qwen25_vl_window_check` (`--features xla-diagnostics-cpu`) needs non-uniform input, and more than one image: its negative controls (full attention, identity permutation, zero vision positions) assert that the mutated run differs from the strict run, which a solid or patch-aligned repeating image cannot satisfy.

### Single-sequence decode ABI (issue #3060)

The single-sequence `decode_step` takes its token, position and cache-len as ABI-level `i32` VM arguments instead of rank-0 `tensor<i32>` buffer views. A rank-0 buffer argument can only reach the host-side slice offsets and mask bounds through a host-visible staging resource, so the buffer-view ABI made IREE materialize a 192-byte `!stream.resource<staging>` allocation and three `stream.resource.load`s per step; passing the values in the VM call removes that staging. The graph rebuilds the tensor operands with `tensor.from_elements`, so the op sequence after the prologue is unchanged.

The module exports a no-op `decode_step.scalar_inputs` entry, which `csrc/xla_iree.c` probes at load exactly like `decode_step.kv_import`. When the marker is present the shim pushes the three values with `iree_vm_list_push_value`; when it is absent (an artifact compiled without the marker, or the M-RoPE graph, whose `tensor<3xi32>` position still needs all three buffer views) it keeps the buffer-view path. An older bundle therefore keeps working without a bundle version bump. Ragged and lockstep batch decode, Gemma3n decode and the `phi4` `adapter_mode` argument keep their current ABI.

### Looped layer execution (issue #4280)

`Config::layer_loop` optionally repeats a half-open physical layer range. For example, `LayerLoop { start: 1, end: 3, passes: 3, norm_between_passes: true }` on four layers runs `0, 1, 2, 1, 2, 1, 2, 3`. It applies the existing final norm between passes (after the first two visits of layer 2) and once at the end. Without the flag only the last norm runs. A missing loop or one pass emits the ordinary graph.

`Config::layer_visits()` unrolls the same steps in token and embeddings prefill (including chunks), single decode, ragged decode and the validation-only uniform batched decode. Each step uses the **physical layer** for weights, mixer, attention mask and RoPE. It uses the **visit** for KV and recurrent state: one slab per visit that writes KV, one row per visit that advances state, independently numbered. A parallel attention/recurrent mixer gets both. The batch axis stays outside these axes. Thus the example needs four sets of layer weights but eight KV slabs for standard attention. Passes reuse token positions; they do not advance the cache length.

The shared dimension checks require a nonempty in-bounds range, positive passes and at most `MAX_CONFIG_LAYERS` total visits, including the prefix and suffix. Multiple passes reject cross-layer KV sharing, per-layer input embeddings, DeepStack and RWKV7's value residual. Existing graph-specific limits still apply: e.g. recurrent models require the one-pass token prefill and cannot use uniform batched decode. The validation-only uniform graph only repeats standard pre-norm blocks with full attention; use ragged decode for mixed windows. No checkpoint reader enables looping yet. `cargo test -p mlxcel-xla --lib layer_loop` covers synthetic schedules with the host f32 evaluator.

### Recurrent state ABI (Mamba2, issues #3338 / #3339)

A recurrent model threads a short list of fixed-size state tensors through its graphs in `Config::state_tensors` order; for Mamba2 that is `ssm_h [L_ssm, H, P, N]` then `ssm_conv [L_ssm, K-1, conv_dim]`, both f32. The KV cache is optional: an attention-free model has none, with no dummy buffers.

- `prefill.main` takes one zero-initialised input per state tensor after `real_len` and returns the advanced state after the logits (and after `kcache` / `vcache` when the model has attention). A recurrent prefill refuses `real_len = 0`; an empty prompt prefix calls `xla_llama_state_reset`, which starts the sequence from the zero state without running a graph.
- `decode_step` keeps one `util.global private mutable` per state tensor (`@ssm_h`, `@ssm_conv`), seeded by `@state_import`. The shim stores the prefill result in `sscache[]`, sets `state_import_pending`, and imports it once before the next decode, the same way `kv_import` works. A failed or refused prefill or state reset drops the state so a decode cannot continue the previous request; every Rust prefill and session request entry also drops it first through `xla_llama_state_drop`, so a request refused before it reaches the shim (an oversized prompt) leaves nothing to continue either.
- `xla_llama_create` takes `has_kv, n_state, state_ranks, state_dims, state_elems` (dims concatenated per tensor, element code 0 = f32, at most 8 tensors of rank 1 to 8). The layout feeds the bundle's compatibility fingerprint. A recurrent bundle has no embeddings prefill module, and the embeddings and diagnostics prefills refuse any context that threads state (attention-free or hybrid).
- Continuous batching (#3340). The ragged `decode_step.main` takes one `[B, ...dims]` input per state tensor after the KV inputs (none for an attention-free model) and returns the advanced `[B, ...dims]` tensors after the KV results; rows are independent, and an inactive row is advanced and discarded. The shim keeps `sscache_b[]`, allocated zeroed on the first slot store after `xla_llama_ragged_reset` and released by the next reset. A slot prefill starts from the zero state and copies each state result device to device into row `slot`, under the same `rg_valid[slot]` flag as the KV: the flag is cleared when the prefill starts (and by `xla_llama_slot_invalidate`, which the Rust engine calls before every slot prefill, so a request refused in Rust also leaves the slot invalid) and set only after the KV and every state transfer succeeded. A failed ragged decode on a recurrent bundle clears every slot's flag, so no row continues a partly advanced state. The ragged emitter and `IreeRaggedLlama::load` still refuse a hybrid (KV plus state) until #3344 validates it. `XlaBatchEngine`'s `Slot`, `XlaBucketSet` and the serve worker needed no new fields: the state lives on the device keyed by slot, like the KV.
- A config that contains a bare `Infinity` or `NaN` is parsed only by the Mamba2 reader; any other architecture refuses it, because its optional-float readers would otherwise take the field default without an error.
- The runtime refuses a `mamba2` config with `n_groups > 1` (Codestral Mamba, for example): its gated RMSNorm grouping is not settled against the reference those checkpoints were trained with.

`MLXCEL_BACKEND=xla mlxcel generate -m models/hf/mamba2-130m` runs this path single-sequence and `MLXCEL_BACKEND=xla mlxcel-server -m models/hf/mamba2-130m` serves it batched; `scripts/xla/validate_arch.sh` runs both the oracle gate and the serve reference-equivalence gate on it. `tests/xla_ssm_single_seq.rs` covers the single-sequence handoff and `tests/xla_ssm_state_carry.rs` the per-slot carry (recycled slots, torn stores, refused requests, failed decodes, allocation counts) on a synthetic checkpoint. Recurrent configs are pinned to f32 on every device, the way MLA configs are (issue #3340), for both the single-sequence and the ragged bundles. f16 is not token-exact for recurrent models: on `hip` the f16 single-sequence decode of `AntonV/mamba2-130m-hf` departs from the HF fp32 oracle after about 16 tokens on some prompts ("In computer science, a linked list is"), while f32 matches it. An explicit `MLXCEL_XLA_PRECISION` (`f16`, `bf16`, `f32`) still overrides the pin for measurement. Mamba2 validates on IREE-Metal as well as on `hip` and `local-task`: the SSD prefill scan lowers without `reduce_window` (a log-depth shift-add prefix sum), the f32 gates are token-exact against the HF oracle, and the f16 stream is judged with the near-tie rule (`spike/openxla/near_tie_check.py`, oracle written with `oracle_continuation.py`; see `spike/openxla/FINDINGS_ssm.md`). The delta-rule, RWKV7 and RecurrentGemma prefills drop padded rows with i32 bit masks (`Builder::select_f32_bits`), because IREE-Metal cannot compile the ordinary row select there (issue #3358). At f16, RWKV7 also computes its time-mix adapters, key, value and receptance and both channel-mix projections in f32. On Metal its ragged decode passes the key and receptance projections through a concatenate and slice (`Builder::detach_pair`), because IREE otherwise fuses their consumers into a dispatch that recomputes the product and makes four rows about 13 times slower in total than one at a time (issue #4406).

### RecurrentGemma (RG-LRU plus local sliding attention, issue #3356)

`model_type = "recurrent_gemma"` interleaves RG-LRU recurrent blocks with local
sliding-window attention (`block_types`, default `recurrent, recurrent, attention`);
every block ends in the same gated GELU MLP (`intermediate_size // 2`, as HF
builds `RecurrentGemmaMlp`). The recurrent mixer is the #3348 diagonal scan with
`N = 1`, reused through `emitter/ssm_rglru.rs`: `diag_scan_prefill` for the prompt
and `diag_scan_step` for the decode. The state ABI is `rglru_h [L_rec, lru_width, 1]`
then `rglru_conv [L_rec, conv1d_width - 1, lru_width]`, both f32. The KV cache is
compacted over attention layers only, and `Config::is_sliding_layer` marks every
attention layer local (evaluated on the original layer index). Position 0 is HF's
reset, folded into the scan as a zero decay (`sqrt(1 - exp(2 log_a))` then equals
one); padded prefill rows get a unit decay and a zero input term. The embedding
scale is `sqrt(hidden)`, rounded to bf16 first because HF keeps its `normalizer`
buffer in bfloat16. The structurally registered fixture is the synthetic tiny
`assets/recurrent_gemma`, guarded byte-for-byte like the other hybrids.

### Kimi-Linear (KDA delta + MLA + sigmoid MoE, issue #3354)

`model_type = "kimi_linear"` interleaves two token mixers on the same hybrid ABI: KDA (the per-channel gated delta rule) on the 1-based layers in `linear_attn_config.kda_layers`, and MLA on the rest, each followed by a dense or sigmoid-routed MoE FFN. The KDA mixer reuses the gated delta-rule primitive of #3352 (`DeltaGate::PerChannel`) after three short causal convs, and threads `delta_s [L_delta, Hv, Dk, Dv]` then `delta_conv [L_delta, K-1, 3*Hv*Dk]` in `Config::state_tensors` order; the `[q|k|v]` conv streams share one concatenated channel axis in the tail. The MLA layer reuses the standard MLA attention path with no `q_lora_rank` (a direct query projection) and the split per-head `embed_q` / `unembed_out` expansion, at its compact attention row in the KV cache.

The checkpoint is the MLX-converted layout (`src/models/kimi_linear.rs` after sanitize): flattened `A_log` / `dt_bias`, separate `q_conv.conv.weight` / `k_conv` / `v_conv`, the per-head `embed_q` / `unembed_out` pair, stacked `mlp.switch_mlp.*` experts, and `mlp.e_score_correction_bias`; `Config::validate_recurrent_checkpoint` cross-checks every shape. Only the 48B-A3B checkpoint exists and does not fit the 31 GiB host, so the evidence is a synthetic tiny checkpoint (4 layers, 3 KDA + 1 MLA, 8 experts top-2) plus mlxcel's own MLX eager model as the oracle, committed under `spike/openxla/kimi_linear_reference/` and regenerated by `cargo run --example xla_kimi_linear_oracle`. The synthetic checkpoint has no real-checkpoint proof; see `spike/openxla/FINDINGS_ssm.md`.

The per-channel prefill builds a `[chunks, Hv, chunk, chunk, Dk]` decay-ratio tensor. At the KDA probe's `Dk = 8` it costs 107 MiB of transient at context 4096; at the 48B-A3B's geometry (`Hv = 32`, `Dk = 128`) the same graph plans 12,739.5 MiB (12.4 GiB) of transient at capacity 4096 and 798.1 MiB at 256, measured on `llvm-cpu` with `spike/openxla/delta_lowering_measure.py --dims kimi_prod` (`spike/openxla/kimi_linear_reference/delta-production-geometry.json`). Correctness holds at that geometry (worst max-abs 5.36e-7 against the fp32 reference), but 12.4 GiB per prefill does not fit beside the 48B weights on a 31 GiB host, so the chunk form must be revisited (smaller `chunk`, or key-channel blocking) before Kimi-Linear runs at production width. The synthetic tiny checkpoint in this tree is not affected.

### Packed MoE expert bank (issue #3585)

On an MLX affine-quantized MoE checkpoint the routed expert bank stays packed on the device (`ui32` weights plus the checkpoint's f16, bf16 or f32 scales and biases) and is dequantized inside the graph, so Nemotron-3-Nano-30B-A3B 4-bit, whose f32 bank alone is about 111 GiB, loads in its packed size. The decision is `Config::packed_experts`, set once by `iree_packed_experts::resolve_packed_experts` in both loaders and read by the emitter (`Config::packed_expert_bank`) and by `weights::weight_specs`, so each expert projection's `Whole` spec becomes the `QuantRaw` packed, scales, biases triple in place and the graph arguments follow. The routed bank is uploaded as `[E, out * cols]` (rank 3 flattened) so the existing rank-2 gather, slice and `Builder::dequant_affine` apply; the shared expert stays rank 2; the router and the shared-expert gate stay f32. It is on by default on `cuda`, `hip` and `local-task` and never applies on `metal` (#613); `MLXCEL_XLA_QUANT_EXPERTS=dequant` restores the load-time f32 bank, whose graphs are byte-identical to an unquantized checkpoint's.

- Block-float banks (#4249, #4280) use `ui32` words, `ui8` block scales and no biases. The word-to-scale ratio identifies each projection independently: 2 for NVFP4 (E2M1 × E4M3, group 16), 4 for MXFP4 (E2M1 × E8M0, group 32) and 8 for MXFP8 (E4M3 × E8M0, group 32). `Builder::dequant_block_float` shares lookup tables across chunks. For NVFP4 it gathers or slices the optional `[E, 1]` f32 global alongside the packed rows and multiplies the decoded block scale by `global_scale / (448 * 6)` before applying it to the values.
- A family reader can opt into a packed-only mixed bank with `QuantConfig::with_packed_block_float_experts`. Only then can a stacked header select MXFP8 or supply NVFP4 globals without a config declaration. NVFP4 requires one F32 scale per expert in this convention. Metal, `MLXCEL_XLA_QUANT_EXPERTS=dequant` or an unpackable bank is refused before allocation. Existing readers still require a matching global-scale declaration; MXFP8 config declarations and ModelOpt remain unsupported. The opt-in is tested synthetically and adds no model reader.
- Each expert projection is declared, uploaded and dequantized at its own width and group size (#4298). The loader resolves every expert tensor from its safetensors header through the shared quantization plan and records the result by layer and projection in `Config::packed_expert_specs`; the emitter and `weight_specs` read it through `Config::packed_expert_spec`, which falls back to the top-level spec for a config no checkpoint backs. So a bank may mix 1, 2, 4 and 8-bit affine tensors across projections, layers and the shared expert, and it may differ from the top level altogether. mlx-lm's default 4-bit GraniteMoE export (8-bit `down_proj`) and the OptiQ exports (8-bit experts in a few layers) need this. All affine tensors must share one scale dtype. A 3, 5 or 6-bit tensor straddles `ui32` words, so one of them sends the whole bank to f32, with a warning that names it. The other packed tensors (`MLXCEL_XLA_QUANT` projections, the per-layer embedding table) still have to match the top level.
- Decode graphs (single sequence, uniform batch, ragged continuous batching) gather only the top-k selected experts' packed rows (`stablehlo.gather` over `[N * k, 1]` expert ids), dequantize those `[N * k, out, in]` slices, run the expert MLP as a batched `dot_general`, and sum the k weighted results in pick order. No graph uses a scatter, which the CUDA backend rejects.
- Prefill graphs run the masked-dense combine over the bank in chunks of `MLXCEL_XLA_MOE_PREFILL_CHUNK` experts (default: a 512 MiB f32 transient budget per chunk), slicing and dequantizing one chunk at a time, so no graph materializes the whole dequantized bank.
- The grouped sigmoid router's first-index argmax reduces the non-negative reversed rank `E - i` with a `maximum`. The pinned IREE CUDA compiler pads a signed i32 `minimum` or `maximum` reduction with the unsigned identity once a row reaches 32 lanes, so the previous `minimum` against an `i32::MAX` sentinel returned `-1` for every router with 32 or more experts.

When the bank ends up as f32 (an unquantized checkpoint, `MLXCEL_XLA_QUANT_EXPERTS=dequant`, Metal, or a bank the packed path cannot serve), `iree_packed_experts::refuse_unfittable_f32_bank` compares `Config::dequantized_expert_bank_bytes` with the host's physical memory (`MemTotal` on Linux, `hw.memsize` on macOS) and refuses the load by name before any graph is compiled or weight is read (#4243). Every load of either engine goes through that one function; a new reason to materialize the bank as f32 is a new `F32BankReason`. The limit is total physical memory, not what is available at load time, so a bank that fits an idle host can still run out of memory on a busy one, and a bank that stays packed is not checked. The size comes from the config, and the shape check below makes it the size that gets allocated. The developer-only `load_host_weights` (the SSM model check) keeps every weight as f32, so it passes the total of all weights to the same function.

Before any tensor is restacked, widened or uploaded, `upload_weights_with_sink` compares every language-model tensor's shape in the safetensors header with the shape the config implies, and refuses a mismatch by name (#4272). The expected shapes are the graph's own argument declarations (`emitter::graph_weight_shapes`), so a new family needs no shape list: `checkpoint_shapes.rs` unpacks `U32` tensors through the shared quantization plan, requires the slices of a fused tensor to tile it exactly, and checks `.scales`, `.biases` and `.global_scale`. To check a directory of real checkpoints from their headers, run `MLXCEL_XLA_SHAPE_SWEEP_DIR=<dir> cargo test -p mlxcel-xla --features iree --release --lib shape_sweep -- --ignored --nocapture`.

The config probes and the weight loader take a checkpoint's files from one function, `shard_path::checkpoint_shard_files` (#4309): `model.safetensors` if present, else the shards `model.safetensors.index.json` names if all of them exist, else every `*.safetensors` file in the directory. Repackaged conversions often ship the source repository's index (ADR 0006), so a new reader must call this function rather than parse `weight_map`. An index entry that is not a plain file name is refused, not scanned past. Probes that look up tensor names go through `quant_plan::HeaderProbe`, which finds the same wrapped or per-expert names the loader does.

The Qwen2-VL, Qwen2.5-VL and Qwen3-VL vision loaders decide per tensor, from the header, whether a weight is packed (`quant_plan::vision_tensor_packing`). A top-level `quantization` does not mean the vision tower is quantized. All packed tensors of one tower must still share one bit width and group size, because the artifact's numeric contract names a single affine layout. LLaVA and Molmo2 towers load in floating point only, and Molmo v1 requires a packed tower.

Measurements and the 30B gate are in `spike/openxla/FINDINGS_ssm.md` (#3585).

### MoE family readers (issue #4196)

GLM-4.5 (`glm4_moe`), dots.llm1 (`dots1`), ERNIE-4.5-MoE (`ernie4_5_moe`), GraniteMoE (`granitemoe`) and Qwen3.5-MoE (`qwen3_5_moe`) are config readers on the shared MoE FFN, packed expert bank and router; none carries routing math of its own. `emitter/moe_families.rs` maps each family's fields onto `MoeConfig`, and `MoeTensorNames` records where its router, bank, shared experts and correction bias live, which is all `weights::weight_specs` reads.

- GLM-4.5 and dots.llm1 use the grouped sigmoid router with `e_score_correction_bias` (selection only), `routed_scaling_factor`, `n_shared_experts` ungated shared experts and `first_k_dense_replace` leading dense layers. GLM-4.5 adds a q/k/v bias and half-split partial RoPE (`partial_rotary_factor`, as HF `Glm4MoeAttention`); dots.llm1 the per-head q/k RMSNorm and the stacked `mlp.experts.*` bank. MTP layers past `num_hidden_layers` are not loaded.
- ERNIE-4.5-MoE uses interleaved RoPE (`rope_interleaved`) and the one routing primitive this issue added, `MoeScoring::SoftmaxCorrected`: the `[1, E]` `moe_statics.e_score_correction_bias` is added to the softmax scores for selection only, and the picks are weighted by their uncorrected scores divided by `max(sum, 1e-12)`. `moe_layer_start_index` / `moe_layer_interval` / `moe_layer_end_index` become the leading-dense prefix or an exact layer mask. The mlx-community conversions drop `moe_statics`; `Config::from_json` then routes on the plain softmax router, which is what the MLX loader's zero bias computes. A checkpoint that flattened the name to `e_score_correction_bias` (`[E]` or `[1, E]`) keeps the corrected router, and one with the bias on some MoE layers only is refused, by the rule both backends share (`mlxcel_model_spec::moe_router::ernie_correction_bias`).
- GraniteMoE reuses the dense Granite arm (the four multipliers) and routes with the renormalized softmax top-k. Its fused `input_linear` `[E, 2I, H]` bank is split at upload by `WeightSpec::ExpertRows` with the rows of `mlxcel_model_spec::fused_gate_up`, the same rule the MLX sanitizer uses. A checkpoint that ships the stacked `switch_mlp` bank of an `mlx_lm.convert` export instead (`fused_gate_up::granitemoe_bank`, the layout rule both backends read) uses the shared stacked bank, quantized or not (#4252). mlx-lm keeps this family's expert `down_proj` at 8 bits beside the 4-bit `gate_proj` / `up_proj`, and the bank stays packed on device with both widths (`MLXCEL_XLA_QUANT_EXPERTS`, #4298). A quantized fused bank cannot be split and is refused, and so is a checkpoint that mixes the two layouts across layers.
- Qwen3.5-MoE is the Qwen3.5 VLM wrapper over the GatedDeltaNet hybrid with a gated shared expert; an all-MoE text config needs no dense `intermediate_size`.

Qwen4-MoE (hyper-connections, n-gram embeddings, a sparse attention indexer) and PhiMoE (sparsemixer) are refused while the config is read, each by name. The structural fixtures are `assets/{glm4-moe,dots1,ernie4-5-moe,granitemoe,qwen3-5-moe,gpt-oss,llama4}-tiny`.

### Qwen4 hyper-connections (issue #4277)

This is a component probe, **not decoder support**. MLX and OpenXLA share the n-gram hash rules in `mlxcel_model_spec::qwen4_ngram` and the norm storage decision in `qwen4_layout`. Raw norm parameters become `1 + w` before upload; already folded scales stay unchanged. The f32 graph normalizes each stream independently, mixes the streams into one branch input, then adds the gated branch output back to the original streams. The final mixer collapses the streams without an injection projection. The same operations handle a prefill or one token, with no persistent state.

The probe compiles StableHLO and invokes IREE on the MLX fixtures in `tests/fixtures/qwen4_exp/{hyper_connection,norms}.json`. It checks the plain and grouped norms, branch input, injection weights, updated residual and final mixer separately. It fails on non-finite results or if `max |XLA - MLX| > 1e-5 * max |MLX|` for any output.

```sh
# Evaluate all six StableHLO results against the same fixtures without IREE:
cargo test -p mlxcel-xla --lib hyper_probe::tests::emitted_hlo_matches_mlx_fixtures
# Run the native integration test from the root crate, which links the runtime:
cargo test --release --features xla-iree --test xla_hyper_probe -- --ignored
# Print the per-output errors:
cargo run --release --features xla-iree --example xla_hyper_probe -- --device local-task
# GB10, with the CUDA IREE build:
gpu-lock run --tag qwen4-xla-probe -- cargo run --release --features xla-iree --example xla_hyper_probe -- --device cuda
```

### gpt-oss (issue #4198)

gpt-oss (`gpt_oss`) is a reader on two shared pieces this issue added, plus the YaRN tables of #4195 and the per-tensor quantization plan of #4193 (PR #4216; mxfp4 experts beside affine attention, router and embedding overrides). The backend-neutral facts (the SwiGLU `alpha` 1.702, the default `swiglu_limit` 7.0, the tensor names and the `layer_types` schedule) live in `mlxcel_model_spec::gpt_oss`, which the MLX model reads too.

- **Attention sinks** (`Config::attn_sinks`). Each attention layer takes its `self_attn.sinks` `[n_q]` logits, and the shared attention core's softmax adds `exp(sink - m)` to the denominator with `m = max(max_k s_k, sink)`, which is `softmax([scores, sink])` with the sink column dropped. The one helper (`attention_probs`) serves the single-token decode, the ragged decode and prefill; `AttnLayout::sink_logits` maps query head `h = kv * g + j` onto each graph's score layout. The superseded uniform batched decode keeps its own attention and refuses a sink config.
- **Clamped SwiGLU experts** (`ExpertAct::ClampedSwiGlu { limit, alpha }`, `MoeConfig::expert_bias`). `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`, `out = (g * sigmoid(alpha * g)) * (u + 1)`. `moe::expert_activation` is the single activation of the masked-dense bank, both packed dispatches and the shared expert. The router bias `[E]` is added to the logits, and the stacked `gate_proj` / `up_proj` / `down_proj` biases are added per expert (gathered by expert id on the packed decode, sliced per chunk on packed prefill).
- Routing is the renormalized softmax top-k (the softmax of the selected biased logits). The layers alternate sliding (window `sliding_window`) and full attention as `layer_types` declares; all-full attention needs no window, and any other schedule is stored as a per-layer attention table whose rows differ only in kind and window (#4254).
- The expert bank stays packed off Metal, as mxfp4 (gpt-oss-20b, #4249) or affine (gpt-oss-120b-4bit), so decode computes only the four routed experts. Dequantized (`MLXCEL_XLA_QUANT_EXPERTS=dequant`, or Metal), the 20B bank takes about 71 GiB of f32.

### Llama 4 (issue #4201)

Llama 4 (`llama4` wrapper, text decoder `llama4_text`) is a block row in `src/emitter/dense_family.rs` (outside `FAMILIES`, like GraniteMoE) with the reader in `src/emitter/llama4_config.rs` and the MoE reader `moe_families::llama4`. The layer schedules, defaults and the scalar temperature reference live in `mlxcel_model_spec::llama4`, which the MLX model reads too. Only the text decoder is compiled; the vision tower and projector are not read.

- **Per-layer table.** A RoPE layer (`no_rope_layers[i] == 1`; without the list, or with an empty one, every layer `i` with `(i + 1) % no_rope_layer_interval != 0`, interval 4 by default, as in Hugging Face) is `AttnKind::Chunked` with window `attention_chunk_size` (default 8192); a NoPE layer attends to the whole causal context without RoPE. RoPE is interleaved (complex pairs) with the `llama3` scaling.
- **q/k L2 norm** (`use_qk_norm`). `QkNorm { weightless, rope_layers_only }`: `x * rsqrt(mean(x^2) + rms_norm_eps)` per head after RoPE, on RoPE layers only, with no checkpoint tensor. mlx-lm uses eps 1e-6 here where Hugging Face uses `rms_norm_eps` (1e-5 in Scout); the emitter and the MLX model follow Hugging Face.
- **Temperature tuning** (`attn_temperature_tuning`, `Config::attn_temperature`). Every NoPE layer scales its queries by `log1p(floor((pos + 1) / floor_scale)) * attn_scale + 1`, computed once per graph from the RoPE positions (a scalar on decode, `[B]` on ragged decode, `[Lp]` on prefill). It stays 1 until `pos + 1` reaches `floor_scale` (position 8191 by default).
- **Routing** (`MoeScoring::SigmoidInputScaled`). The router picks the top `num_experts_per_tok` raw logits (lower index on a tie) and each pick's `sigmoid(logit)` scales that expert's input, not its output: `shared_expert(x) + sum_k expert_k(x * w_k)`. The masked-dense bank, the packed decode gather and the packed prefill chunks all take the scaled input and sum the outputs through the 0/1 selection matrix. The shared expert is ungated and has the routed width (`intermediate_size`). `moe_layers` (else every `interleave_moe_layer_step`-th layer) are MoE; the other layers are dense `feed_forward` MLPs of `intermediate_size_mlp`.
- Refused by name: a `layer_types` value that is not an array or holds an entry other than `chunked_attention` / `full_attention`, a `no_rope_layer_interval` that is not a positive integer below 2^31, an `attention_chunk_size` of 0 or `null` with chunked layers, a `floor_scale` that is not a positive integer while tuning is on, and `no_rope_layers` / `moe_layers` that do not fit the layer count.

MoE configs keep their attention and shared-expert projections dequantized (the packed dense paths exclude MoE), and the affine expert bank stays packed. The structural fixture is `assets/llama4-tiny` (chunk 4, a NoPE layer, a dense layer, top-1 routing). `spike/openxla/oracle_continuation.py` maps an MLX Llama 4 conversion back to Hugging Face's `Llama4ForCausalLM` (the fused `gate_up_proj`, the text config) for the fp32 oracle.

### MLA on the standard decoder (issue #4197)

Multi-head latent attention is an attention variant of the standard decoder, not a family-local stack. `emitter/mla_config.rs` holds the one reader every MLA family calls (`parse_mla`, `mla_attention`), and the MoE FFN after it is the shared MoE primitive read by `emitter/moe_families.rs`. The families are Youtu-VL (`youtu_vl`, dense), MiniCPM3 (`minicpm3`, dense), GLM-4.7-Flash (`glm4_moe_lite`), DeepSeek-V2 (`deepseek_v2`) and DeepSeek-V3 (`deepseek_v3`).

- The query is a LoRA pair (`q_a_proj`, `q_a_layernorm`, `q_b_proj`) when `q_lora_rank` is set, and a direct `q_proj` when it is null or absent (DeepSeek-V2-Lite). `MlaConfig.q_lora_rank` is an `Option`; Kimi-Linear's direct query is `None`.
- The latent expansion is the fused `kv_b_proj` or the per-head `embed_q` / `unembed_out` pair that mlx-lm writes for GLM-4.7-Flash. `Config::from_json` reads the layout from the checkpoint's tensor names through `mlxcel_model_spec::mla::kv_layout`, the rule the MLX loader's `decompose_kv_b_proj` also uses, and refuses a layer that ships neither or mixes them, by name.
- RoPE is interleaved for DeepSeek-V2, follows `rope_interleave` (default on) for DeepSeek-V3, GLM-4.7-Flash and Youtu-VL, and is half-split for MiniCPM3 (LongRoPE).
- The softmax scale is `q_head_dim^-0.5`, times `mscale(factor, mscale_all_dim)^2` under DeepSeek YaRN (`mlxcel_model_spec::mla::softmax_mscale`, shared with the MLX DeepSeek-V3 model). The cos/sin `attention_factor` stays the mscale ratio, so the correction is applied once.
- The latent RMSNorms (`q_a_layernorm`, `kv_a_layernorm`) use the references' fixed 1e-6 (`mlxcel_model_spec::mla::LATENT_NORM_EPS`), not `rms_norm_eps`; Kimi-Linear keeps its model eps.
- DeepSeek-V2 routes with the softmax top-k (`greedy`, or a `group_limited_greedy` that keeps every group); with `norm_topk_prob` and `top_k > 1` the picks are renormalized and not scaled, otherwise they are scaled by `routed_scaling_factor`. `mlxcel_model_spec::moe_router::DeepSeekV2Router::resolve` resolves `scoring_func`, `topk_method`, `n_group` and `topk_group` for both backends. A group limit that drops groups and the corrected sigmoid router (`sigmoid` with `noaux_tc`) run on MLX and are refused by name here. DeepSeek-V3 and GLM-4.7-Flash use the grouped sigmoid router with the correction bias.
- MLA configs stay on f32 resident weights; the routed expert bank stays packed.
- Decode absorbs the latent expansion (issue #4251, `emitter/model_mla.rs`, one implementation for every MLA family and both `kv_b_proj` and `embed_q` / `unembed_out`). The cache holds the latent `c`, and the expanded form rebuilds `W_UK c` and `W_UV c` for every cached position on every step, at a cost that grows with the context capacity. The absorbed form folds the factors into the query and the output instead: `q_nope . (W_UK c) == (W_UK^T q_nope) . c` and `attn @ (W_UV c) == (attn @ c) @ W_UV`. It applies to the single-sequence and the ragged decode graphs; prefill always expands, where one expansion serves the whole prompt. The weights, the graph arguments and the cache layout are the same in both forms. The two forms round differently, so a near-tie between two tokens can resolve differently. `MLXCEL_XLA_MLA_ABSORB=0` selects the expanded form.

The structural fixture is `assets/deepseek-v3-tiny` (q LoRA, YaRN with the mscale correction, a leading dense layer, grouped sigmoid routing with a shared expert).

### Short-conv and Mamba2 hybrids (issue #4200)

LFM2 (`lfm2`), LFM2-MoE (`lfm2_moe`) and GraniteMoeHybrid (`granitemoehybrid`) run on the generic hybrid layer loop: every block is `x + mixer(norm(x))` followed by a separately normed dense or MoE FFN.

- The LFM2 short-conv mixer is `MixerKind::ShortConv` (`emitter/ssm_short_conv.rs`): `in_proj` splits into `B, C, x` (`mlxcel_model_spec::hybrid_layers::short_conv_in_proj_rows`), a depthwise causal conv of kernel `conv_L_cache` runs over `B * x` with the Mamba conv helpers, and the output is `out_proj(C * conv)`. Its only state is the conv tail `short_conv [L_conv, K-1, hidden]` (f32), threaded like every other recurrent state tensor, so continuous batching carries it per slot. The layer pattern comes from `full_attn_idxs` or `layer_types`, and the dense width from `block_ff_dim` with the reference auto-adjust (`lfm2_ffn_dim`). `Config::validate_recurrent_checkpoint` checks every conv layer against its tensors, which bounds the state by the stored kernel.
- LFM2-MoE reads onto the shared sigmoid router (`emitter/moe_families_hybrid.rs`): `expert_bias` steers the top-k only, the picks are renormalized when `norm_topk_prob`, and `num_dense_layers` leading layers keep a dense SwiGLU. The renormalization divides by `sum + 1e-6` like the reference (`LFM2_MOE_RENORM_EPS`), where the other sigmoid-routed families add `1e-20`.
- GraniteMoeHybrid puts Mamba2 layers (the Nemotron-H mixer, `mamba.*` names, the full-width gated RMSNorm) beside NoPE attention, applies the four Granite multipliers (embedding, attention scale, residual on both branches, logits), and ends every block in a dense SwiGLU (`num_local_experts = 0`, at `shared_intermediate_size`) or the renormalized softmax top-k bank plus the fused `shared_mlp`. That fused `input_linear` is split at upload into its gate and up rows (`WeightSpec::StoredRows`, or `WeightSpec::QuantRawRows` when the bank stays packed).
- A GraniteMoeHybrid config without `time_step_limit` gets the `transformers` default `(0, inf)` on both backends (`GRANITE_HYBRID_TIME_STEP_LIMIT`), so `dt` is not clamped. mlx-lm defaults to `(0.001, 100.0)`. Granite 4.0-H has heads whose `softplus(dt_bias)` is far below `0.001`, so that floor can produce different greedy tokens.

The structural fixtures are `assets/{lfm2,lfm2-moe,granitemoehybrid}-tiny`. `tests/xla_short_conv_single_seq.rs` checks the short-conv prefill to decode handoff on the real IREE runtime with a synthetic LFM2 checkpoint. `spike/openxla/oracle_continuation.py` maps the mlx-lm tensors of these three families back to the transformers module tree for the fp32 oracle.

### LLaVA independent reference gate

`scripts/xla/validate_llava_reference.sh` is the reproducible multimodal
correctness gate. It compares the production host preprocessor and IREE
prefill/decode bundle with Hugging Face Transformers, rather than treating an
MLX or IREE result as its own oracle. The reference is pinned to:

- source `llava-hf/llava-interleave-qwen-0.5b-hf` at
  `1090956dd1c79bc93ae98dcf395590369435ec91`;
- converted checkpoint `mlx-community/llava-interleave-qwen-0.5b-bf16` at
  `ba7385935f69c5417bfbe29c3809858a98afc22f`;
- the model and tokenizer SHA-256 values recorded in
  `spike/openxla/llava_reference_oracle.py`.

The source uses the Tongyi Qianwen Research License. Obtain and use it only
under those research/evaluation terms. Model files and generated binary
captures must remain outside Git. One way to obtain immutable local snapshots
is:

```bash
hf download llava-hf/llava-interleave-qwen-0.5b-hf \
  --revision 1090956dd1c79bc93ae98dcf395590369435ec91 \
  --local-dir /tmp/llava-interleave-qwen-0.5b-hf
hf download mlx-community/llava-interleave-qwen-0.5b-bf16 \
  --revision ba7385935f69c5417bfbe29c3809858a98afc22f \
  --local-dir /path/outside/repo/llava-interleave-qwen-0.5b-bf16
```

After configuring a real IREE CPU, CUDA, or Metal runtime, run:

```bash
scripts/xla/validate_llava_reference.sh \
  --source-model /tmp/llava-interleave-qwen-0.5b-hf \
  --model /path/outside/repo/llava-interleave-qwen-0.5b-bf16 \
  --image tests/fixtures/test_image.png \
  --out /tmp/mlxcel-llava-reference \
  --device cuda
```

The companion command sets `MLX_ENABLE_TF32=0`: the declared reference policy
is true F32, while MLX CUDA's default FAST_TF32 mode is an intentional,
lower-precision throughput policy and is not labeled as F32 evidence.

The gate verifies exact processor tokens, positions, and masks; every vision
hidden state plus first-block internal stages; selected/projected image
features; merged embeddings; first prefill logits; compact all-layer K/V
samples; and the greedy token trajectory. Cases cover one image plus text,
mandatory two-image ordering, and text-only input. Negative checks cover
malformed placeholder counts and effective context overflow before device
execution. Floating-point comparisons use the per-stage dtype policy recorded
in the reference manifest and report the first divergent stage.

The same command also checks non-streaming CLI output and the streaming OpenAI
chat-completions contract, including role/content/finish/usage/`[DONE]` order
and batch metrics. Manifests record compile/load, host preprocessing, prefill,
decode, host peak RSS, and runtime device-memory evidence. Add
`--text-model /path/to/text/checkpoint` to run `validate_arch.sh` as the
ordinary text and batch regression companion. Use `--skip-surfaces` only when
isolating a stage-level diagnostic failure.

On the qualified GB10 host, IREE `local-task` could not create its worker pool
under either 20-core or 4-core affinity (`thread creation failed with 22 (code
13)`). `local-sync` is the CPU execution fallback on such constrained hosts; it
ran the identical three-case reference comparison successfully. This is a mixed
runtime check: MLX CUDA owns host vision preprocessing and IREE `local-sync`
owns the text decoder. Use `--device local-sync` with the CUDA-enabled IREE
runtime, or `local-task` where worker creation is permitted.

The initial non-regression baseline was recorded on 2026-07-24 on an NVIDIA GB10
(driver 580.159.03, CUDA 13.0), IREE 3.12.0rc20260721 CUDA, context 1536,
four-token greedy decode, and `MLX_ENABLE_TF32=0`:

| Case | Host preprocess | IREE prefill | Decode |
|------|----------------:|-------------:|-------:|
| one image + text (743 effective tokens) | 1.351 s | 0.985 s | 8.37 tok/s |
| two images + text (1473 effective tokens) | 1.278 s | 0.670 s | 8.36 tok/s |
| text only (14 effective tokens) | 0.0004 s | 0.675 s | 8.27 tok/s |

Host component load was 0.220 s and IREE compile/load was 1.316 s. Peak process
RSS was 2,551,368 KiB and MLX reported 2,401,427,528 peak device bytes. Dedicated
IREE device bytes are unavailable on the GB10 unified-memory runtime, so the
manifest also records Linux available-memory before/after. The host loader's
allowlist retains processor, vision tower, projector, and the one text embedding
table; decoder layers and LM head are rejected by its structural test. Prefill,
selected-KV capture, and decode share one resident IREE text decoder bundle.

The `local-sync` CPU fallback on the same host passed all stages and exact
greedy tokens. It recorded 1.375 s compile/load, 1.035 s one-image host
preprocessing, 19.158 s prefill, 1.30 decode tok/s, and 6,374,948 KiB peak RSS.
The higher RSS and latency are expected from the static 1536-token CPU graph and
serve as the CPU non-regression baseline.

### Scope / limits

- The bundled graphs are authored for **Llama-3.2-1B-Instruct** specifically;
  `load` verifies `config.json` matches and errors otherwise.
- The context capacity is a static graph shape selected with `MLXCEL_XLA_CONTEXT_CAPACITY` (compatibility default `256`).
- Greedy sampling only; LLaVA prepared-prefill validation is limited to the
  pinned family above, and draft-model decoding remains out of scope.
- `XlaInferenceSession` is single-sequence; `XlaBatchEngine` (below) adds
  multi-sequence throughput.
- **Metal precision (issue #575):** `f16` is the transferable lever on Metal (the
  `metal` default, 2.3x over f32 and token-exact for 64 steps on an M1 Ultra).
  `bf16` cannot lower on `metal-spirv` (the Metal GPU target has no bf16 compute),
  so `MLXCEL_XLA_PRECISION=bf16` on a `metal` device is **rejected at load** with a
  message pointing at `f16` (issue #612), rather than dumping an opaque
  `iree-compile` legalization error mid-run. The packed int8 path
  (`MLXCEL_XLA_QUANT=packed`) compiles for Metal but the prefill invoke faults at
  runtime (a metal HAL `Metal command buffer failed` fault, surfaced as IREE
  `INTERNAL`, issue #613); it has only run on the CUDA runtime, and its bandwidth
  win is un-demonstrable on the compute-bound Metal decode regardless. So
  `MLXCEL_XLA_QUANT=packed` on a `metal` device is **rejected at load** with a
  message pointing at the CUDA / CPU targets, rather than faulting mid-run.

## Batched continuous batching (Stage 2b)

### Static context capacity

Set `MLXCEL_XLA_CONTEXT_CAPACITY` before loading a model to select the sequence dimension shared by the prefill graph, decode graph, RoPE tables, masks, and single/ragged KV caches. For example, `MLXCEL_XLA_CONTEXT_CAPACITY=1024` provides enough static space for a 729-token image expansion plus text and generation headroom. The selected value is part of the compiled-artifact identity; modules and runtime buffers with a different capacity are rejected instead of being paired.

Admission uses `effective_prompt_len + max_new_tokens <= context_capacity`. Text requests use their token count. A multimodal preprocessor must supply the length after placeholder expansion to the same validation helper before native execution. Both the CLI and the serve worker take that length from the prepared prefill (`PreparedPrefill::sequence_len`): the CLI prepares the images before it compiles its single shape and sizes the shape from it, and the server routes it to the smallest compiled bucket. The config-derived worst-case image floor only chooses the server's startup bucket set. The error reports the effective prompt length, requested generation budget, and configured capacity, and batch rejection occurs before a request id or slot is consumed.

Larger capacities trade flexibility for resources: KV memory grows linearly with capacity, and the attention mask and scores of a one-pass prefill grow quadratically. A chunked prefill (below) scores each chunk against the whole capacity, so its scratch memory grows linearly. Compilation can take longer. This backend emits a separate static StableHLO graph for each capacity; it does not claim or rely on dynamic StableHLO sequence shapes.

`XlaBatchEngine` runs many sequences at once: `B_max` slots share one rank-5 KV
cache and serve a request stream, so the device stays full. Requests of different
lengths join and leave the batch at different times; a freed slot is recycled by
a new request whose prompt KV is written **device-side** into just that slot
(no host round-trip), so admitting one sequence does not disturb the others. The
ragged decode graph advances every active slot one token per step, each at its
own position. Greedy, fixed `B_max ∈ {4, 8}` (the bundled ragged graphs),
contiguous per-slot KV.

The engine is backend-neutral at the request level (`submit` a prompt + budget +
[`SampleParams`](src/sampler.rs), `pump` a step, read per-request `EngineEvent`s,
`cancel`); it holds no server types, so the server adapter wraps it unchanged.

### Chunked prefill

A prefill runs in chunks of 1024 tokens against the KV cache (issue #4417), so the number of graph calls follows the prompt and not the context capacity. Each call scores 1024 rows against the whole cache, so its time and scratch memory grow linearly with the capacity, where a one-pass prefill grows quadratically. `prefill.main` takes one chunk, its first cache row and the cache, and returns the chunk's new K/V rows plus the hidden row of its last prompt token; it scores the chunk against `past + chunk` keys and never builds a mask or score with two capacity-sized axes. The C shim (`csrc/xla_prefill_chunk.h`) calls it `ceil(prompt / 1024)` times, copies each chunk's real rows into the cache on the device, and calls `prefill.head` once for the final norm and the LM head. `prefill_embeddings.main` works the same way and takes its chunk's rows of the attention bias. A batch slot is invalid from before the first chunk until the last one, the head and the readback have succeeded, and a prefill writes only its own slot's rows.

`Config::prefill_plan` is the single decision: the emitter, the loader and the artifact identity read it. It keeps one pass, whose attention scores are `[capacity, capacity]`, in these cases:

| One pass | Reason |
|---|---|
| recurrent-state and hybrid models | The state advances through the rows of the padded prompt, and the graph has no state contract between calls. |
| multi-head latent attention (MLA) | Its scores read the expanded latent of the whole prompt, not a K/V slab. |
| packed expert bank | Every graph call dequantizes the whole bank, so N chunks would pay for it N times. Expert banks that are not packed are chunked. |
| DeepStack embeddings entry | Its visual residuals are addressed by prompt position across the whole capacity. Text prompts of the same model are chunked. |
| caller-supplied bidirectional mask | An image block of the Gemma 3 VLM attends forward, past the end of a chunk. Text prompts of the same model are chunked. |
| Gemma 3n | It has its own emitter. |
| capacity within one chunk | There is nothing to split at a capacity of 1024 or less. |

A slot or cache that an earlier prompt used is zeroed before the first chunk: the mask hides finite stale rows, but not a NaN or an infinity.

`prefill.head` contracts the `[V, H]` head of the server layout in place. A one-pass prefill of that layout still makes a transposed f16 copy of the head on every call.

`MLXCEL_XLA_QUANT=packed` dequantizes the packed projections inside the prefill graph, so a prompt of N chunks pays for that N times.

An embeddings prompt still builds its attention bias as `[capacity, capacity]` f32 on the host (4 GiB at 32768); only the chunk's rows go to the device.

The embeddings entry refuses, before any device call, an attention bias that lets a prompt position attend past the end of its own chunk.

On CUDA the chunks of one prefill share their scratch memory (issue #4469). IREE's registry driver gives freed pool memory back at every synchronization, and each chunk ends with one, so `xla_open_model_device` creates the driver itself with a `release_threshold`. The limit is the K/V of all rows at full capacity plus 8 GiB: `2 * 4 * capacity * rows * layers * heads * width` bytes for the K/V, where `rows` is 1 for `mlxcel generate` and the slot count for the server. The capacity buckets of a server share one device, so `capacity` is their sum. On Ministral 3 3B with four slots the limit is 11.5 GiB for the default buckets (256 and 4096) and 21.4 GiB for one capacity of 16896. The K/V are part of it because the driver compares the limit with everything in the pool, live buffers included, and a ragged decode step leaves its K/V results there. Above the limit the pool returns memory at the next synchronization, as before; a decode step holds the old and the new K/V, so at a large capacity it still does.

The kept memory goes back to the driver (`iree_hal_device_trim`) when a chunked prefill ends or fails, before a bucket allocates its K/V, when no bucket has a request left, and at the end of a `mlxcel generate` request. Until then other allocations cannot use it: an image or audio encoder that starts while a text request decodes has less free GPU memory than with IREE's default, at most the limit minus the K/V in use (8.2 GiB while the 4096 bucket decodes in the example). A device on which no bucket runs in chunks, the encoder contexts of `xla_aux.c` and every other backend keep IREE's defaults. The numbers are in [the benchmark page](../../../docs/benchmark_results/xla-chunked-prefill-gb10-2026-12-25.md#scratch-kept-across-the-chunks-4469).

### Sampling (Stage 2d)

The engine reads the per-row logits back to the host (the logits graph variant)
and samples there, so it honors **temperature, top-k, top-p, min-p, and a seed**.
Greedy (`temperature 0`) is host argmax of the logits, token-exact with the
single-sequence argmax path. Reading the full `[B, vocab]` logits per step is a
small fraction of the decode matmuls; on-device sampling is a later optimization.

### Serving (Stage 2c/2d)

On an `xla-iree` build, `mlxcel-server` serves through this engine when
`MLXCEL_BACKEND=xla` is selected: a server-side `XlaServeWorker` adapts the engine
to the server's backend-neutral `BatchEngine` contract (the MLX scheduler
implements the same contract), so the HTTP path is unchanged.

```bash
MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda ./target/release/mlxcel-server \
  -m <Llama-3.2-1B-Instruct dir> --port 8080
# then POST /v1/completions (temperature / top_p / top_k / seed are honored).
```

The serve path accepts text and qualified LLaVA image requests. LLaVA image
decoding and the production MLX vision/projector path run in a bounded host
preprocessing stage, then the resulting prepared embeddings enter the same IREE
batch engine as text requests. The `xla-diagnostics` feature supplies the CUDA
host runtime used by the reproducible mixed-runtime gate above. Sampling
(temperature / top-k / top-p / min-p / seed), history-based penalties
(repetition / frequency / presence / DRY), stop strings, `max_tokens`, and the
model's EOS ids are honored. Requests the engine cannot serve faithfully are
rejected with a clear error: logprobs, structured / JSON-schema output, and
unsupported audio/video inputs. `--max-batch-size` maps to the engine's bundled
`B_max` (`>= 8` -> 8, else 4).

Prove the engine without the server with the reference-equivalence + throughput
example (every request's batched stream must equal its independent single-seq
reference):

```bash
# CPU (prebuilt dist):
IREE_DIST=/path/to/iree-dist cargo run --release --features xla-iree \
  --example xla_batch_bench -- --batch 4 --requests 8 --maxcap 24
# CUDA (GB10): source-built runtime + cuda iree-compile (as above), then:
MLXCEL_XLA_DEVICE=cuda cargo run --release --features xla-iree \
  --example xla_batch_bench -- --device cuda --batch 8 --requests 16 --maxcap 48
```

## Per-architecture validation harness (#496)

Validating an architecture has two tiers, split so the cheap one can gate every
change while the expensive one stays opt-in. Both are reusable, so adding a family
is turnkey.

**Structural (byte-exact, pure Rust, no GPU).** The emitter must reproduce a
frozen StableHLO golden for each registered architecture, byte for byte. This is
the fast regression gate that catches a graph which drifted from its validated
form. It is the `src/validation.rs` module, run as a normal test:

```bash
cargo test -p mlxcel-xla --lib validation
```

`validation::REGISTERED` lists the fixtures, each with its goldens in
`assets/<arch>/` (the dense families included). The check honors `MLXCEL_XLA_PRECISION`:
the goldens are the default `f32` graphs, so a byte-exact run under `f16` / `bf16`
is rejected with a clear message instead of a confusing diff.

**Execution (token-exact + reference-exact).** One command produces the HF fp32
oracle and runs both run gates (needs a real IREE build and a checkpoint):

```bash
export IREE_DIST=/path/to/iree-dist          # or IREE_CUDA_HOME=... for CUDA
scripts/xla/validate_arch.sh --model <checkpoint dir> --device local-task
```

It (0) runs the structural pre-gate, (1) produces the oracle with
`spike/openxla/oracle_continuation.py` (loads the checkpoint in fp32,
dequantizing an MLX 4-bit / 8-bit checkpoint offline first with the same affine
formula as `src/weights.rs`), (2) runs `xla_oracle_check` (single-seq greedy ==
HF oracle), and (3) runs `xla_batch_bench` (every batched request == its
single-seq reference). It exits non-zero if any run gate fails.
HF is a reference, not ground truth: a divergence is reported with the logit
margins and candidates of both sides. A near-tie on both sides passes and
anything else needs analysis (issue #4248, `spike/openxla/README.md`).
`--require-hf-oracle` refuses to run without HF or on a repeating reference.
`--structural-only` runs just the pure-Rust pre-gate (no IREE, no GPU).

On a host without the HF oracle venv (e.g. macOS / Metal), the `xla_traj_dump`
example dumps the engine's greedy trajectory at the ambient `MLXCEL_XLA_PRECISION`
as the same oracle JSON, so the token-exact gate can compare one precision against
another (issue #575 checks `f16` against an XLA-`f32` reference this way):

```bash
MLXCEL_XLA_PRECISION=f32 MLXCEL_XLA_DEVICE=metal cargo run --release \
  --features xla-iree --example xla_traj_dump -- \
  --model models/llama-3.2-1b-4bit --max-new 64 --out /tmp/f32.json
MLXCEL_XLA_PRECISION=f16 MLXCEL_XLA_DEVICE=metal cargo run --release \
  --features xla-iree --example xla_oracle_check -- \
  --model models/llama-3.2-1b-4bit --oracle /tmp/f32.json --device metal
```

### Adding a family is turnkey

1. Emit correctly: a dense family that differs from Llama only in configuration
   is a facts row in `mlxcel_model_spec::dense_family` plus a table row in
   `src/emitter/dense_family.rs`, with a reader in
   `src/emitter/dense_family_readers.rs` only for fields no other family has.
   Anything else extends `Config::from_json` and the emitter for the
   architecture (the structural invariant tests in `emitter/mod.rs` cover the new
   switches: RoPE kind, q/k/v bias, tied / untied head, soft-caps).
2. Prove it: `scripts/xla/validate_arch.sh --model <checkpoint>` must report a
   clean token-exact + reference-exact pass on a real checkpoint.
3. Freeze goldens (optional, for a byte-exact CI guard): emit each graph with
   `validation::emit_graphs(config_json, kinds)` and write them to
   `assets/<arch>/*.mlir`; an already-registered family re-freezes in place with
   `MLXCEL_FREEZE_GOLDENS=1 cargo test -p mlxcel-xla --lib validation::tests::freeze_goldens`.
4. Register: add an `ArchFixture` to `validation::REGISTERED`; the byte-exact test
   then guards it forever.

Not every family bundles goldens: Qwen2.5 (`assets/qwen2.5-0.5b/`) is emitted at
load and covered by the emitter's structural tests plus the execution tier, with
no committed `.mlir`. The harness still drives its emit through `emit_graphs`.

## Performance and the low-precision decision

This backend is a portability / parity path, not a performance path. On Apple
Silicon, MLX is and remains the production backend; XLA runs the same StableHLO
graphs that target CUDA/Linux on a Mac, for development and cross-checking.

### Measured (M1 Ultra, Llama-3.2-1B-Instruct, greedy)

| | Metal | CPU (`local-task`) |
|---|---|---|
| one decode step, f32 | ~600 ms | ~233 ms |
| one decode step, f16 | ~291 ms (~2.1x) | ~187 ms (~1.25x) |
| end-to-end, f32 | ~1.5 tok/s | ~0.75 tok/s |
| end-to-end, f16 | ~3.0 tok/s | - |
| MLX (reference) | ~186 tok/s | - |

The decode-step figures are `iree-benchmark-module` (pure runtime, no host glue).

### Where the time goes

The Metal decode step is ~600 ms with the GPU busy the whole time (its host-side
`process_time` is ~50 ms), so the time is in the GPU kernels, not invoke overhead
or host round-trips. On the **same** StableHLO graph a 13-thread CPU (~233 ms)
beats the Metal GPU (~600 ms), which is the tell: the bottleneck is IREE's
`metal-spirv` kernel codegen (generic, unfused MSL via SPIRV-Cross), not
bandwidth. ~600 ms is ~110x the ~5 ms/token bandwidth floor MLX runs at.

### What is and is not worth optimizing

- **Graph-level (precision, quantization, op selection): in scope, transferable.**
  Authored once in the portable graph, it helps every IREE target (CPU, CUDA,
  Metal, future NPUs). f16 (landed) is ~1.9x and token-exact, and speeds up the
  CPU path too. For NPUs, low precision / quantization is not a 2x optimization
  but the entry ticket (they are int8 / fp16 native). This is where investment
  pays off.
- **Per-backend kernel codegen (the remaining ~50x to MLX): out of scope.** That
  is upstream IREE's job, is Metal-specific (does not transfer to non-SPIR-V
  NPUs), and MLX already owns Apple-Silicon performance.

So Metal's absolute tok/s is a *pessimistic* proxy for an NPU, which brings its
own optimized kernels; what transfers is the graph, not the Metal tuning.

### Decision (2026-07)

- **In scope:** graph-level low precision. f16 / bf16 is landed. int8 / int4
  weight quantization (the packed in-graph dequant, `MLXCEL_XLA_QUANT=packed`,
  issue #516) is landed too, **token-exact** but **opt-in and off by default**
  because on the one available int-capable target it does not yet pay off (see
  below).
- **Out of scope:** hand-writing Metal kernels or tuning IREE's `metal-spirv`
  codegen to chase MLX.

### Decode fusion and lockstep decode on GB10 (issue #4255, 2026-12)

Three conservative choices in the decode graphs were measured on a GB10 (IREE 3.14.0, CUDA) and all three stay. There is no environment override for any of them. The rule was to change a choice only for an alternative that is correct and faster by more than the run-to-run spread. The numbers describe the GB10 only.

| Choice | Alternative | Result |
|---|---|---|
| A multi-row decode with MoE top-k above 6 uses the IREE default flags (`Config::multi_row_decode_needs_default_fusion`) | Aggressive fusion | GLM-4.5-Air (top-8) did not compile within 600 s at batch 4 or 8. The default flags compile it in 40 s and 50 s. |
| Decodes with per-layer input embeddings use the default flags (Gemma 3n, Gemma 4 E2B / E4B) | Aggressive fusion | iree-compile still fails with `'func.func' op failed to distribute`, single-row and ragged. |
| The uniform batched decode refuses a per-layer attention table | A lockstep prototype on the shared `layer_attn` accessors | Same tokens as the ragged graph and no measurable speed difference on Gemma 4 31B and Llama 4 Scout. |

Decode rates after a 512-token prompt at context capacity 640, greedy, median of three alternating runs with the range in brackets:

| Checkpoint | Batch | Ragged tok/s | Lockstep prototype tok/s |
|---|---|---|---|
| gemma-4-31b-it-4bit, 128 tokens | 4 | 2.473 (2.463 to 2.484) | 2.458 (2.454 to 2.497) |
| gemma-4-31b-it-4bit, 128 tokens | 8 | 5.051 (5.021 to 5.186) | 5.031 (5.024 to 5.196) |
| llama-4-scout-17b-16e-instruct-4bit, 48 tokens | 4 | 1.004 (1.002 to 1.004) | 1.008 (0.998 to 1.037) |
| llama-4-scout-17b-16e-instruct-4bit, 48 tokens | 8 | 1.151 (1.139 to 1.162) | 1.150 (1.146 to 1.152) |

GLM-4.5-Air with the default flags decodes at 1.07 tok/s at batch 4 and 1.12 at batch 8 (one 16-token run each). With its top-k lowered to 6 only to make both flag sets compile, aggressive fusion gave the same tokens and 1.473 against 1.381 tok/s at batch 4, about 7% faster. A top-k selection that does not unroll one argmax-and-mask step per expert might bring that gain to top-8 models; nothing measured here shows that it would.

### Decode fusion on Metal (issue #4452, 2026-12)

`Config::metal_decode_needs_default_fusion` keeps three kinds of decode on the IREE default flags on `metal`, to avoid dispatches that IREE 3.14.0 cannot lower with aggressive fusion. It also covers some sizes that compile either way, for example 72 experts at one row; its doc comment lists them. The flags on the other devices do not depend on it.

| Decode | What aggressive fusion does | Affects |
|---|---|---|
| A key mask that only one attention layer reads, at any row count | Computes the mask inside the softmax dispatch | Tiny fixtures of Cohere2, LFM2, LFM2-MoE, Nemotron-H, PLaMo 2 and Kimi-Linear. Released checkpoints share each mask between layers |
| Four or eight rows with a hidden size above 4096, or with an odd part above 32 (2880 = 64 x 45), when the first layer norms its input | Computes the embedding gather inside the first norm's dispatch | Any family, for example Nemotron-Nano-9B-v2 (4480) |
| An MoE with more than 56 experts, unless the count is an odd multiple of 32 (96, 160) | Can fuse index generation into reductions. The router now reads constant IDs at 64 experts and above (#4475) | Gemma 4 26B-A4B (128 experts, top-8) |

In each case the dispatch needs a workgroup buffer of `index` values, which the SPIR-V conversion rejects, or more than 32 KiB of workgroup memory. The sizes come from compiling two-layer graphs at 59 widths and 27 expert counts, and every fixture at a width of 5120. After an IREE upgrade, check them with `decode_flags_tests::metal_decodes_compile_with_the_production_flags` on a Mac; no CI job runs it.

At 64 or more experts both Metal engines share one constant i32 expert index vector across layers (#4475). An iota inside a reduction can still need an unsupported workgroup buffer of `index` values with the default flags. Softmax routing also uses the existing single-result argmax on Metal at these widths, because the two-result argmax creates its own iota. The extra table has one entry per expert regardless of prefill length. The other targets keep their original graphs.

IREE 3.14.0 cross-compiled all 300 combinations of sigmoid and softmax routing, 64/128/192/256/320 experts, top-k 1/2/4/6/8, f16 and f32, and one-row decode, four-row decode and 256-token prefill. The released configs of Nemotron-3-Nano-30B-A3B, GLM-4.7-Flash, DeepSeek-V2-Lite and GigaChat3 also compiled in f16. These are compile results only. Run the `moe_metal_compile_tests` filter with `--include-ignored --test-threads=1` and set `MLXCEL_XLA_IREE_COMPILE` and `MLXCEL_XLA_IREE_RUN_MODULE` for the Metal compile and CPU pick-order checks.

These non-router cases still fail for Metal with either set of flags:

- Gemma 4 E2B, whose prefill does not compile at any tested capacity (16 to 2048) in f16 or f32. Its eight-row decode fails too.
- PLaMo 2 1B, whose prefill does not compile at 256 tokens in f16 or f32, so the model does not load. Its decodes compile.

A long one-pass prefill can also compile and then exceed the GPU time limit of macOS, which fails the request with `Metal command buffer failed (status 5)`. On an M3 Ultra this happened to Gemma 4 26B-A4B 4-bit at a capacity of 1024 tokens; it works at 256. Before the prefill ran in chunks (issue #4417) it also happened at 2048 and 4096, and to Llama 3.2 1B at 8192. In chunks, Gemma 4 26B-A4B works at 2048 and Llama 3.2 1B at 8192; Gemma 4 26B-A4B was not run again at 4096.

### Buffers over 4 GiB on Metal (issue #4452, 2026-12)

IREE 3.14.0 addresses the part of a Metal buffer past 4 GiB wrong, so a graph that reads or writes there returns wrong tokens or fails the GPU command. `Config::check_metal_buffers` therefore refuses a load on `metal` when one of the first three f32 buffers below is larger than 4 GiB, or the last one larger than 3 GiB:

- The token embedding, `vocab_size` x `hidden_size`: 5.25 GiB for Gemma 4 31B.
- The per-layer embedding: 8.75 GiB for Gemma 4 E2B.
- The K or the V cache, rows x layers x context capacity x KV width: 6 GiB for Gemma 4 12B with four rows of 4096 tokens. The server drops a capacity bucket over the limit with a warning and serves the smaller ones; a lower `MLXCEL_XLA_CONTEXT_CAPACITY`, in a multiple of 16, avoids it elsewhere.
- A stacked expert weight, experts x expert width x `hidden_size`: 3.96 GiB for gpt-oss-120b, whose router does not compile for Metal either. Its limit is lower because results are wrong at 3.98 GiB already.

Measured on an M3 Ultra with inputs that must give equal results, such as copies of one table row on both sides of the limit, or four identical batch rows:

| Buffer | Graph | Result |
|---|---|---|
| Token table 300000 x 4096 (4.58 GiB) | Prefill of both engines, one-row and four-row decode | Rows up to 4 GiB right, rows past it wrong; the four-row decode can also fail the GPU command |
| Token table 262144 x 5376 (Gemma 4 31B, two layers) | Single-sequence prefill | Wrong from id 199729 on |
| Per-layer table 262144 x 8960 (Gemma 4 E2B) | Four-row decode | Wrong from id 119838 on |
| K and V caches of 40 layers x 2048 | Four-row decode | Right at 3.999 GiB; at 4.0002 GiB the fourth row's logits are wrong and cache entries of every row change |
| The same | One-row decode | Right at 3.97 GiB, wrong at 5 GiB |
| Token table 1048576 x 1024 | Single-sequence prefill | Right at exactly 4 GiB; one more row is wrong |
| K and V caches of 32 layers x 1024 (Llama 3.1 8B) | Eight-row decode | Right at exactly 4 GiB (4096 tokens), wrong at 4.001 GiB |
| Expert weight 32 x width x 4096 | Prefill, against the CPU | Right at 3 GiB, wrong at 3.98 and 4.02 GiB |

In the four-row decode the logits of the ids past the limit are wrong as well, and splitting the head into smaller slices did not help. The other devices do not have this check.

The same function refuses a context capacity that is not a multiple of 16 once query heads x capacity x capacity is over 2^27, for example over 2048 tokens with 32 heads, when a prefill entry of the model still runs in one pass (see "Chunked prefill"). IREE 3.14.0 computes such a one-pass prefill wrong on Metal, with no error. A chunked prefill is not affected, because its scores span whole chunks: Llama 3.2 1B gives the same tokens at 2048, 2049, 2500, 3000, 3008, 4096 and 5793 as on the CPU at 2048, for prompts of 1000 to 1500 tokens. The capacities that mlxcel chooses itself (256 to 32768 in powers of two) are not affected, unless the checkpoint's context window caps them; a value in `MLXCEL_XLA_CONTEXT_CAPACITY` or `MLXCEL_XLA_CONTEXT_BUCKETS` can be. K, V and logits of the one-pass Metal prefill against the CPU, with random weights:

| Model shape | Precision | Right | Wrong |
|---|---|---|---|
| 32 heads x 64 (Llama 3.2 1B) | f16 | 1500, 2047, 2064, 3024, 4112, 5008, 6160, 7168, 8192 | 2049, 2050, 2056, 2500, 3000, 4097, 4104, 5793, 6500 |
| 64 heads x 64 | f16 | 1001, 1447, 1456, 3024, 4096, 4608 | 1449, 1500, 2001, 3000 |
| 28 heads x 128 | f16 | 2189, 2192 | 2190 |
| 16 heads x 256 (Gemma 4 12B) | f16 | 1001, 2001, 3024 | 3000 |
| 32 heads x 64 (Llama 3.2 1B) | f32 | 1450, 2047, 2912, 3000 | 2050, 2897, 2898 |

The real Llama 3.2 1B 4-bit agreed while its prefill ran in one pass: its tokens at 3008, 4096, 6144 and 7168 were the same, and at 3000 and 5793 they were wrong. Heads of width 8 were right at some of the refused capacities, but no released model has them. MLA prefills were not measured and follow the same rule.

### int8 packed dequant on GB10 / CUDA: the fusion gate (2026-07-01)

The int8 lever was picked up on a GB10 (Grace-Blackwell, CUDA via the source-built
IREE runtime), the one int-native target available. `MLXCEL_XLA_QUANT=packed` keeps
the MLX 4/8-bit weights resident **packed** (`ui32` + f16 scales/biases) and
reconstructs each weight in the StableHLO graph (`Builder::dequant_affine`: bit
unpack -> `q*scale + bias`), instead of dequantizing to f32 at load.

Measured on the GB10 (Llama-3.2-1B, 4-bit `group_size` 64, greedy, warm vmfb):

| decode path | tok/s | GPU util | note |
|-------------|-------|----------|------|
| f16, dequant-at-load (default) | ~6.7 | 84% | resident f32 weights, f16 matmul inputs |
| packed, dequant-in-graph | ~1.6 | 96% | **token-exact** with the f16 path, ~4.3x slower |

The packed path is **correct** (bit-identical reconstruction, so the greedy token
stream matches the f32/f16 path) but **slower**, because IREE's CUDA codegen does
**not fuse** the unpack+dequant into the matmul: the decode step is ~678 dispatches
and the reconstructed f32 weight is materialized to DRAM every step, so the graph
pays *more* bandwidth + compute, not less (GPU util rises 84% -> 96%). Fusion flags
(`--iree-dispatch-creation-enable-aggressive-fusion`, `--iree-opt-generalize-matmul`,
`--iree-dispatch-creation-enable-early-trunc-fusion`) leave the dispatch count
unchanged (678 -> 677).

So the memory-bandwidth lever is **not** realized by authoring the dequant in the
portable graph alone; it needs the target to fuse dequant->matmul (a
quantized-matmul op / int8 `dot_general` lowering to the hardware's int8 path). That
is the same split the f16 note reaches, now confirmed for int8: the graph-level
change is necessary but the fused kernel is upstream IREE's job. The packed path
therefore lands **behind the `MLXCEL_XLA_QUANT=packed` gate, off by default**, as the
correctness-verified foundation for a fused quantized-matmul follow-up. It also
carries the whole packed ABI (emitter dequant, per-dtype weight upload, the
`ui32`/f16 device buffers) that a fused path reuses. The v1 packed path covers the
standard Llama layout ([`Config::supports_packed_quant`]: non-fused-qkv,
non-fused-gate-up, non-dense-MLP, non-MoE), with or without a per-layer attention
table; embed / lm_head stay f32-resident.

### int8 fusion spike (#573): in-tree vs upstream on GB10

Following the fusion gate above, #573 measured whether any in-tree lever gets IREE's
CUDA codegen to fuse the packed dequant into the matmul (so the reconstructed weight
is not materialized to DRAM every decode step). The signal is the static decode
dispatch count (`iree-compile --compile-to=flow`, count `flow.dispatch`); tok/s is
end-to-end through the mlxcel binary. Reproduce with `scripts/xla/fusion_spike.sh`.

| decode path | flow.dispatch | tok/s | note |
|---|---|---|---|
| packed, in-graph dequant (#568) | 678 | ~1.5 | weight reconstructed + materialized every step |
| f16-resident (#572) | 454 | ~7.6 | no dequant; f16 weight stored directly |

Findings (GB10, IREE 3.11.0rc @ e4a3b04):

- **No iree-compile flag fuses it.** An 11-config flag sweep (aggressive-fusion,
  generalize-matmul, early-trunc-fusion, horizontal-contractions, fuse-multi-use,
  elementwise-multi-reduction, encoding-fusion, data-tiling x2, and all combined)
  leaves the count at 677-678. Data-tiling is a no-op on CUDA: the encoding layout
  resolvers exist only for the `hip` / `rocm` targets.
- **The dequant is a separate dispatch.** A one-matmul microtest (int4 unpack +
  scale then `dot_general`) is 2 dispatches (elementwise dequant producer + matmul)
  and stays 2 under every fusion flag: IREE does not fuse an elementwise producer
  into a matmul operand load on CUDA.
- **`linalg.quantized_matmul` / ukernels are unavailable for CUDA.** The two IREE
  facilities that would carry a fused quantized matmul (data-tiling encodings and
  ukernels) are gated to `hip` / `rocm` / `llvm-cpu`, not the `cuda` target.
- **int8 `dot_general` lowers, but without int8 tensor cores.** A bare `i8 x i8 ->
  i32` matmul compiles to a single CUDA kernel (like the f16 one), but the codegen
  upcasts `i8 -> i32` (17 `sext`, zero `dp4a` / `mma.*.s8`), so an int8 path would
  not beat f16 here.

**ROCm (`hip` / `gfx1151`, IREE 3.12.0rc20260721, issue #851):** Re-running
`scripts/xla/fusion_spike.sh` on `hip` (`--iree-rocm-target=gfx1151`) shows the
same behavior: the packed decode graph emits `1,209` `flow.dispatch` ops under
every fusion flag (`1,208` with aggressive-fusion), `dequant -> matmul` remains 2
unfused dispatches (`0.07 tok/s` vs `11.30 tok/s` for `f16` load-time dequant,
while remaining `64/64` token-exact), `--iree-global-opt-data-tiling` fails in
`flow` lowering (`'tensor.expand_shape' op expected collapsed rank (2) to equal
the number of reassociation maps (3)`), and
`--iree-rocm-encoding-layout-resolver=pad` leaves the `1,209` dispatches
unfused.

**Split.** The graph-level dequant is necessary but the fused kernel is upstream
IREE's job (a CUDA / ROCm quantized-matmul codegen path / encoding resolver / ukernel).
No in-tree representation or flag realizes it on CUDA or ROCm. The
realized low-precision bandwidth win today is **f16-resident weights (#572)**; the
packed int8 path is a correctness-verified foundation but is dominated on CUDA and
ROCm until upstream fusion lands. #574 therefore ships the minimal in-tree packed
representation (folding in the bf16 scales / biases limitation) and tracks the
upstream fused quantized-matmul, rather than forcing an int8-beats-f16 win in-tree.

## File map

| Path | Purpose |
|------|---------|
| `src/lib.rs` | `XlaInferenceSession`: the single-sequence `InferenceSession` impl + greedy drive loop. |
| `src/iree.rs` | (feature `iree`) FFI to the shim; `IreeLlama` (single-seq) and `IreeRaggedLlama` (batched) load weights, compile + run the graphs. |
| `src/checkpoint_shards.rs` | (feature `iree`) `Shards`: every shard mapped once and indexed by tensor name, with per-expert restacking (#4191). |
| `src/checkpoint_root.rs` | `CheckpointRoot`: the per-family wrapper root a checkpoint uses, resolved once with the shared `mlxcel_model_spec::tensor_names` rule (#4191). |
| `src/emitter/dense_family.rs` | (issue #4194) The declarative dense family table, one row per `model_type` family; `dense_family_readers.rs` holds the family-specific config readers. |
| `src/batch.rs` | (feature `iree`) `XlaBatchEngine`: the continuous-batching engine (slots + queue + admit/decode/evict) and `XlaReferenceEngine` (single-seq reference for validation). The backend-neutral `Scheduler` bookkeeping is unit-tested without IREE. |
| `src/validation.rs` | (issue #496) Reusable per-architecture structural harness: the `ArchFixture` registry + `check_arch` byte-exact golden gate + `emit_graphs` freeze primitive. Pure Rust; runs under `cargo test`. The execution tier lives in `scripts/xla/validate_arch.sh` + `spike/openxla/oracle_continuation.py`. |
| `csrc/xla_iree.c` | C shim over the IREE runtime C API (one session, resident weights, threaded KV; single-seq `prefill`/`decode` plus the ragged `prefill_slot`/`decode_ragged` with a device-side per-slot KV write). |
| `build.rs` | (feature `iree`) compiles the shim against `IREE_DIST` headers. The runtime link recipe lives in the **root** `mlxcel/build.rs` (a dependency's link-args do not propagate to the binary). |
| `assets/llama-3.2-1b/` | The #451-emitted `prefill` / `decode_step` StableHLO graphs (on-device-argmax variant) plus the ragged `decode_ragged_b{4,8}` graphs, compiled to vmfbs at load. |

### CUDA native GEMV standalone numerical check

`csrc/qmv4_cuda_oracle.cu` exercises the six production exports independently of
IREE and model loading. It covers K=64,128,192,1024,2048,4032,4096,4160,8192,18944,
N=1,7,8,9,17, both reduction layouts, and unequal fused output sizes. Exactly
representable dyadic inputs must equal an independent FP64 host reference
exactly; fractional half inputs use an FP32 forward-error envelope relative to
the FP64 sum of the same half inputs. Output guard slots must remain untouched.
This is a kernel-indexing/numerical check, not a guarantee of token identity
against a graph using f16-rounded weights.

From this crate's directory on a CUDA host:

```bash
nvcc -O3 -std=c++17 -arch=compute_80 -code=compute_80 -I csrc \
  csrc/qmv4_cuda_oracle.cu -o /tmp/qmv4-cuda-oracle
/tmp/qmv4-cuda-oracle
compute-sanitizer --tool memcheck --error-exitcode 77 /tmp/qmv4-cuda-oracle
```

GB10, CUDA 13.0: 600 launches, 8440 outputs passed; maximum absolute error
`1.18613243e-5`, maximum error/envelope ratio `0.0188231017`. The 300 dyadic
launches were exact. Compute Sanitizer reported zero errors.
