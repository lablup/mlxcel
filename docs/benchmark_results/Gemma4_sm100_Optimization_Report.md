# Gemma 4 31B NVFP4 on sm_100: optimization report

Running record of the work to raise `gemma-4-31b-it-nvfp4` throughput on NVIDIA B200 (sm_100), with B300 (sm_103) as the second target. Each step records the hypothesis, the measurement, and the outcome, including attempts that did not pay off, so the method can be reapplied to other models and other datacenter Blackwell parts.

Every measurement in this report is also a row in [`Gemma4_sm100_Optimization_Runs.csv`](Gemma4_sm100_Optimization_Runs.csv) (one row per run and metric, with the step, variant, build profile and CUDA graph setting), so progress charts can be drawn from it directly. The microbenchmark used in Step 2 is `scripts/bench/fp4_gemv_microbench/fp4_gemv_bench.cu`.

## Summary

Release build, B200, back to back on the same checkpoint copy. "Shipped default" sets every switch this work added to its off value and turns CUDA graphs off, which is what the base commit did for Gemma 4.

| Configuration | pp512 prefill | tg128 decode after 512 | pp2048 prefill | tg128 decode after 2048 |
|---------------|---------------|------------------------|----------------|-------------------------|
| Shipped default | 2920 tok/s | 51.7 tok/s | 4335 tok/s | 45.3 tok/s |
| This branch, default | **4491 tok/s** (1.54x) | **83.1 tok/s** (1.61x) | **7655 tok/s** (1.77x) | **79.6 tok/s** (1.76x) |
| This branch, `MLXCEL_NVFP4_W4A4_PREFILL=1` | 10304 tok/s (3.53x) | 83.3 tok/s | 11223 tok/s (2.59x) | 74.0 tok/s (one run) |

Steps 2, 4, 5 and 6 keep W4A16 numerics and change only fp32 summation order; Step 3 changes nothing numerically; Step 7 quantizes activations and is opt-in.

## Environment

| Item | Value |
|------|-------|
| GPU | NVIDIA B200, compute capability 10.0, 179 GiB HBM3e |
| Host | 8 CPU cores (cgroup cpuset of a 224-core host), Ubuntu 24.04.4 |
| CUDA | 13.4 (driver 615.71.09) |
| mlxcel | 0.9.0, branch base `339ad1f7` |
| Build | `cargo build --release --features cuda` (auto-detected `MLX_CUDA_ARCHITECTURES=100`) |
| Checkpoint | [`nvidia/Gemma-4-31B-IT-NVFP4`](https://huggingface.co/nvidia/Gemma-4-31B-IT-NVFP4), ModelOpt 0.37.0, copied to local disk |
| Harness | `mlxcel-bench-decode`, synthetic 512-token prompt, 128 generated tokens, `--ignore-eos`, greedy (pp512/tg128, same shape as the GB10 sweep) |

Build prerequisite found on this host: the MLX CMake configure fails with `LAPACK_INCLUDE_DIRS` NOTFOUND until `liblapacke-dev` is installed (already documented in `docs/installation.md`).

## Checkpoint anatomy and the decode byte budget

The checkpoint is ModelOpt NVFP4 (W4A4 calibration: `weight_scale`, `weight_scale_2` and a static `input_scale` per linear, FP8 KV cache declared). ModelOpt excluded every `self_attn` projection and the tied `lm_head` from quantization, so they stay bf16. mlxcel loads it without conversion: the direct triplet transcode turns each ModelOpt linear into MLX native NVFP4 at load, bit-exact.

Bytes streamed per decoded token, from the shard headers:

| Component | Format | Bytes per token |
|-----------|--------|-----------------|
| MLP gate/up/down, 60 layers | NVFP4 (group 16, e4m3 scales) | about 11.7 GB |
| Attention q/k/v/o, 60 layers | bf16 | about 17 GB |
| Tied `lm_head` (262144 x 5376) | bf16 | about 2.8 GB |

At the B200's 8 TB/s that is a single-stream ceiling of roughly 250 tok/s. More than half of the bytes are the unquantized attention projections.

## Step 0: baseline

| Run | Prefill pp512 (tok/s) | Decode tg128 (tok/s) |
|-----|-----------------------|----------------------|
| release, CUDA graphs off (default for Gemma 4, #688) | 2900 | 51.3 |
| release, `MLX_USE_CUDA_GRAPHS=1` | 2990 | 63.7 |
| test-fast profile, graphs off | 2904 | 51.7 |
| test-fast profile, graphs on | 2951 | 59.0 |

Notes:

- Greedy output with CUDA graphs on is coherent and token-identical to graphs off on this host (80-token sample). The #688 collapse did not reproduce on sm_100 at this commit; re-enabling capture for Gemma 4 is a candidate, pending a wider determinism check.
- A first release run on the NFS-backed copy measured 60.3 tok/s with graphs off; later runs on the local copy measured 51.3 repeatedly. Unexplained so far; every comparison below uses back-to-back runs on the same copy.
- `test-fast` matches release for prefill and for graphs-off decode, but trails it by about 7% with graphs on, where host-side graph building is a larger share. Use `test-fast` for correctness iteration only and quote release numbers.
- Model load takes 120 to 180 s whether the checkpoint is on NFS or local disk, so the time goes into the load path itself (transcode), not I/O.

## Step 1: where decode time goes

`nsys profile -t cuda,nvtx` over the measured 64-token decode window (graphs off), summarized per token:

| Kernel | Launches per token | GPU time per token | Share |
|--------|--------------------|--------------------|-------|
| `fp_qmv_single` (NVFP4 MLP GEMV) | 177 | 7.78 ms | 41.8% |
| `gemv_single` (bf16 attention and `lm_head`) | 227 | 3.70 ms | 19.9% |
| `rms_norm_small` | 414 | 2.44 ms | 13.1% |
| `kernel_sdpav_1pass` | 49 | 1.33 ms | 7.1% |
| rope, elementwise, copies | about 750 | about 2.0 ms | about 11% |

The GPU is busy 97.2% of the decode window (18.6 ms of kernel time in a 19.1 ms token), so decode is kernel-time bound, not launch or host bound. The NVFP4 GEMV streams its 11.7 GB at about 1.5 TB/s, a fifth of the HBM bandwidth.

Nsight Compute is not usable in this container: performance counters are restricted by the host driver (`ERR_NVGPUCTRPERM`, also under `sudo`). Kernel analysis below therefore uses a standalone microbenchmark.

## Step 2: NVFP4 GEMV on tensor cores

Microbenchmark: the exact decode shapes (gate/up 21504 x 5376, down 5376 x 21504, NVFP4 group 16, bf16 activations), eight weight copies rotated per iteration so every launch streams from HBM rather than the 126 MB L2, error measured against an fp64 host reference. Times are per launch.

| Variant | gate/up | down | Outcome |
|---------|---------|------|---------|
| upstream `fp_qmv_single` (in-model, from nsys) | about 44 us | about 44 us | one warp per row, 16 B weight load per lane per step |
| load-only, same access pattern, no math | 10.8 us (6.0 TB/s) | 10.8 us (6.0 TB/s) | memory floor |
| V1: R rows per warp, U-step unrolled loads, f16 bit-trick dequant, fp32 FMA | 29.4 us | 33.3 us | issue bound |
| V2: V1 with integer-only dequant into the fp32 subnormal range | 32.6 us | 35.3 us | no better; F2F was not the limit |
| TC1: `mma.sync` bf16, A = bf16(e2m1 x e4m3) via byte-permute LUT, one warp per 16 rows | 40.7 us | 95.9 us | too few warps in flight (336 for down) |
| TC2: TC1 with K split across the warps of a block | 29.1 us | 35.5 us | issue bound again: about 5.2 instructions per weight, 100 PRMT and 64 LOP3 per step |
| TC3: TC2 with scales and x staged in shared memory | 30.7 us | 36.9 us | no gain |
| **TC4: f16 `mma.sync`, hardware `cvt.rn.f16x2.e2m1x2`, x staged once per block as f16 x 2^e** | **21.4 us** | **25.6 us** | selected; about 2 instructions per weight |
| TC5: TC4 with persistent blocks | 22.1 us | 26.7 us | no gain |
| TC6: TC4 with several 16-row tiles per block | 20.7 us | 30.5 us | worse for down (fewer blocks) |
| TC7: TC4 with x converted by a separate kernel | 17.5 us | 24.3 us | the separate kernel costs 3.5 to 7.1 us, so no net gain |

Findings that carry over to other models:

- On B200 the CUDA-core NVFP4 GEMV is bound by instruction issue, not bandwidth: integer and permute instructions issue at half the fp32 rate, and a software e2m1 decode needs several of them per weight.
- The scattered 2-byte scale loads and the per-lane x loads cost as much as the weights: weights alone 12.2 us, plus scales 13.9 us, plus scales and x 17.4 us in the TC access pattern.
- `cvt.rn.f16x2.e2m1x2` exists only on architecture-specific targets (`sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`); `-arch=sm_100a` alone still emitted `compute_100` PTX that rejects it, so the build needs `-gencode arch=compute_100a,code=sm_100a`.
- e2m1 times an e4m3 block scale has at most six significant bits and stays in f16's normal range (2^-10 to 2688), so pre-scaling the weight in f16 is exact and the mma k slots of one lane may come from different scale groups.
- The activation vector is converted to f16 times a power of two chosen from its largest magnitude, which keeps every bf16 input exact; only the fp32 accumulation order differs from the stock kernel.

### Integration

`src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/quantized/qmm/fp_qmv.cu` overlays the upstream file with TC4 as `fp_qmv_tc_single`. It is selected for compute capability 10.x, nvfp4 (group 16), a single input row, `K % 128 == 0`, `N % 16 == 0` and f16 or bf16 activations, with 4, 8 or 16 warps per block chosen from K; `MLXCEL_FP_QMV_TC=0` restores the stock kernel. `src/lib/mlxcelverse/CMakeLists.txt` adds the architecture-specific image to that one translation unit, as it already did for `fp_quantize.cu`; a plain image keeps a byte-permute software unpack so the kernel stays correct there.

Model, pp512/tg128, release build, two repetitions each:

| Arm | Graphs off decode | Graphs on decode | Prefill |
|-----|-------------------|------------------|---------|
| `MLXCEL_FP_QMV_TC=0` (stock) | 51.73, 51.29 tok/s | 63.15, 63.31 tok/s | 2904 to 2975 tok/s |
| TC4 | 61.70, 57.24 tok/s | **79.36, 79.45 tok/s** (+26%) | 2737 to 2983 tok/s |

With graphs off the decode rate moves with host state between repetitions; with graphs on it repeats to 0.1%. nsys with graphs off puts the NVFP4 GEMV at 4.53 ms per token (25.6 us per launch, against 7.78 ms before) and total kernel time at 15.32 ms per token (was 18.60).

### Validation

- Microbenchmark: relative error against the fp64 reference is 1.64e-3 (gate/up) and 1.66e-3 (down) for both the stock arithmetic and TC4; both are the bf16 rounding of the output.
- Greedy generation through `mlxcel-server`, 8 prompts, up to 200 tokens, stock against TC4: 5 of 8 identical over the whole length; the other 3 first differ at tokens 76, 117 and 150, each at a near-tie (the chosen token's logprob is -0.625 to -0.75 in both arms).
- The teacher-forced `examples/logit_trace` could not be used. It did not compile on the branch base (`Gemma4MtpTargetAdapter::new_with_block_size` was renamed in #3643; fixed here by calling `fallback_with_block_size`), and once built it loses the context for Gemma 4: the stock arm scores a mean NLL of 10.6 and 22% top-1 on `docs/architecture.md` in the `chain` arm and NLL 7 to 26 per position in the generic arm, while `mlxcel generate` on the same checkpoint is coherent. The harness still passes caches that the scheduler-owned Gemma 4 forward from #3643 no longer reads. Two runs of the stock arm were byte-identical, so the harness is deterministic, just not measuring a model with context.

## Step 3: CUDA graphs for Gemma 4 on compute capability 10.x

Gemma 4 loads forced `MLX_USE_CUDA_GRAPHS=0` on every CUDA device because of #688, a decode collapse to `<pad>` observed on GB10 (12.1) whose root cause was never found. On the B200 it does not reproduce:

- Greedy output through `mlxcel-server` with graphs on is token-identical to graphs off for all 8 prompts (200 tokens each), on a first pass and on a repeated pass. A repeated pass differs from the first pass at token 38 of one prompt in both arms alike; that comes from the prompt-prefix cache changing the prefill of a repeated prompt, not from graph capture.
- Captured decode is the faster configuration by a wide margin: 63.2 against 51.7 tok/s on the stock kernels and 79.4 against 61.7 (57.2) with TC4.

A side observation that changes how to read profiles: with graphs on the step takes 12.6 ms, less than the 15.3 ms of kernel time nsys measures with graphs off. Small kernels run much shorter back to back inside a graph (a single-row 5376-wide RMSNorm measures 1.75 us in a captured microbenchmark against 6.1 us per launch in the uncaptured model), and independent nodes can overlap. Graphs-off kernel times therefore overstate the small kernels, and `--cuda-graph-trace=node` slows the captured step down to 54.6 tok/s, so neither is a faithful per-kernel breakdown of the configuration that ships.

`cuda_graph_hazard_cleared_on` in `src/loading/mod.rs` now leaves capture on for Gemma 4 when the device reports compute capability 10.x (B200, B300); GB10 and every other or unknown capability keep the #688 default, and an explicit `MLX_USE_CUDA_GRAPHS` still wins either way. Result with no environment set: 80.33 tok/s decode, 2964 tok/s prefill (test-fast build).

## Step 4: split short-KV decode attention across the GPU

`kernel_sdpav_1pass` took about 27 us per sliding-window layer, 1.3 ms per token, to read roughly 10 MB of keys and values at a 640-token context. Its grid is one 1024-thread block per query head and row, 32 blocks for Gemma 4 31B on a 148-SM B200. Upstream switches to the 2-pass kernel (keys split over 32 more blocks) only above 1024 keys, which a 1024-token sliding window never reaches.

The SDPA overlay now sends decode to the 2-pass kernel on compute capability 10.x when the 1-pass grid would be under 64 blocks and the KV length is at least `MLXCEL_SDPA_VECTOR_SPLIT_MIN_KL` (default 256; 0 restores upstream behaviour).

| Arm | tg128 decode |
|-----|--------------|
| `MLXCEL_SDPA_VECTOR_SPLIT_MIN_KL=0` | 79.48 tok/s |
| default (split from 256 keys) | **82.95 tok/s** (+4.4%) |

The 2-pass kernel sums the softmax in a different order. With the split forced on from 16 keys (so the short validation prompts reach it), greedy output through `mlxcel-server` matches the 1-pass arm for 4 of 8 prompts; the other 4 first differ at tokens 20, 117, 119 and 150, each a near-tie (chosen-token logprob -0.625 to -1.0 in both arms).

## Step 5: multi-row NVFP4 GEMV for verify blocks and small batches

With the Gemma 4 31B assistant drafter (`mlx-community/gemma-4-31B-it-assistant-bf16`, 926 MiB), MTP speculative decoding measured 53.1 tok/s at block 4, below classic decode. A verify forward runs the MLP at M = 4, and the stock `fp_qmv_single` handles M > 1 by launching one grid row per input row, each streaming the whole weight again: a verify block paid four MLP weight reads.

`fp_qmv_tc_multi` puts up to eight input rows in the eight columns of the mma B operand, so the weights are read once. It builds A as bf16(e2m1 x e4m3), exact like the f16 product of the single-row kernel, and takes x as bf16 directly, so it needs no shared-memory stage. Its k order, warp split and accumulation match `fp_qmv_tc_single`, and a microbenchmark confirms the outputs are bit-identical to the single-row kernel for every row (0 mismatches over both shapes, with 30x outliers in x). That keeps a verify block byte-identical to the decode steps it replaces, which the MTP exactness probe requires.

| Microbenchmark | gate/up 21504 x 5376 | down 5376 x 21504 |
|----------------|----------------------|-------------------|
| per-row kernel, M = 2 | 431.9 us | 545.9 us |
| `fp_qmv_tc_multi`, M = 1 to 8 | 34.4 to 34.9 us | 41.1 to 41.5 us |

MTP, `speculative_bench` default prompt, 256 tokens (classic decode on the same prompt: 89.1 tok/s):

| Arm | Block | tok/s | Acceptance | Mean accepted |
|-----|-------|-------|------------|---------------|
| stock multi-row (`MLXCEL_FP_QMV_TC=0`) | 4 | 53.1 | 59.3% | 1.78 |
| `fp_qmv_tc_multi` | 2 | 75.3 | 83.3% | 0.83 |
| `fp_qmv_tc_multi` | 3 | 79.6 | 67.6% | 1.35 |
| `fp_qmv_tc_multi` | 4 | 78.8 | 61.3% | 1.84 |

MTP is still slower than classic decode on this host. A round at block 4 emits about 2.84 tokens and costs about 3.2 classic steps. nsys (graphs off) shows the GPU busy only 68% of the MTP window and the multi-row kernel at 38.5 us per call against 21 to 25 us for the single-row one. The next levers are a hardware-unpack (f16) multi-row kernel that keeps the bit identity, and the host time between drafter and verify launches.

An f16 multi-row variant with the hardware unpack and a per-row power-of-two x scale is also bit-identical to the single-row kernel and is 10 to 15% faster at M = 2 to 4 (31.5 against 36.0 us for gate/up at M = 4) but slower at M = 8 (49.6 against 41.6 us for down). The MTP window is host bound, so that saves about 0.7 ms of a 36 ms round; it was not integrated.

The multi-row kernel also serves small decode batches in `mlxcel-server`. Eight concurrent greedy requests match their sequential outputs for 5 of 8 prompts with it, and 7 of 8 without it (`MLXCEL_FP_QMV_TC=0`); batched decode was not row-invariant before this change either, since other batched ops (cuBLAS GEMMs at M = 8, batched attention) change the arithmetic, and the multi-row kernel is row-invariant by construction.

## Step 6: NVFP4 prefill through dequantize + cuBLASLt

nsys over a 2048-token prefill: `qmm_sm80_kernel` is 63% of the kernel time, 1.72 ms per 2048 x 21504 x 5376 projection, about 275 TFLOPS. It is the Ampere-generation `mma.sync` kernel with the dequantization inside its mainloop. The other large item is `ternary_g_nd` (11%, 233 us per call), left for later.

For NVFP4 `QuantizedMatmul` calls with at least `MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS` input rows (default 64, 0 disables) on compute capability 10.x, the quantized overlay now dequantizes the weight to the activation dtype with MLX's own `fp_dequantize` into a temporary and runs a cuBLASLt GEMM. The weights the GEMM sees are exact (e2m1 times e4m3 is exact in bf16 and f16), so the numerics stay W4A16; only the fp32 accumulation order changes. A 2D transposed weight without a global scale is required, which is how the Gemma 4 sidecar layout arrives.

| Workload | `qmm_sm80` | dequant + cuBLASLt |
|----------|------------|--------------------|
| pp512 prefill | 2933 tok/s | **4536 tok/s** (+55%) |
| pp2048 prefill | 4430 tok/s | **7661 tok/s** (+73%) |
| tg128 decode after pp512 | 82.56 tok/s | 82.58 tok/s |

Validation: with the path forced from 2 rows (so the short validation prompts take it), greedy output through `mlxcel-server` matches the `qmm_sm80` arm for 4 of 8 prompts over 200 tokens; the other 4 first differ at tokens 117 to 167, each a near-tie (chosen-token logprob -0.625 to -0.75).

The native FP4 tensor-core path (W4A4 through cuBLASLt block-scaled `qqmm`, with the checkpoint's `input_scale`) is the next step for prefill; the GEMM above runs on bf16 tensor cores, and B200's FP4 rate is about four times that.

## Step 7: native FP4 prefill (W4A4), opt-in

`MLXCEL_NVFP4_W4A4_PREFILL=1` sends the same prefill-sized NVFP4 calls to the block-scaled FP4 tensor cores, following upstream `QQMatmul`: a device-side tensor amax of x, `fp_quantize` of x to NVFP4 with that amax as its global scale, both scale planes swizzled into cuBLASLt's 128 x 4 tiles, and `qqmm_impl` with alpha = amax / (448 x 6). The weight's own e4m3 block scales are absolute here because the ModelOpt `weight_scale_2` stays outside, so the weight side gets a unit global scale of 448 x 6.

Two defects showed up on the way, and both generalise beyond this model:

- **Scalars in the managed small pool.** The CUDA allocator serves 8-byte and smaller requests from a `cudaMallocManaged` pool. With 4-byte amax, alpha and beta buffers, the amax atomics took 7.5 ms per call and every GEMM added synchronous copies: 364 tok/s for pp512. The scalars are now 16-byte buffers. Upstream `QQMatmul` allocates its alpha and beta with `sizeof(float)` the same way.
- **One node per registration.** The CUDA encoder clears its registered inputs and outputs every time it adds a node, and orders nodes by those registrations. Registering the amax buffer once for two launches left the reduction unordered against its initialisation and against the kernel writing x, so on some calls amax was 0 and the GEMM returned zeros; the model output collapsed. Each launch now registers its own inputs and outputs.

`src/lib/mlxcel-core/examples/nvfp4_w4a4_probe.rs` checks the NVFP4 `QuantizedMatmul` paths against `x @ dequantize(w).T` in f32 for 1, 4, 64 and 256 rows (`PROBE_SHAPES`, `PROBE_ROWS`, `PROBE_OUTLIER` adjust it). With W4A4 off, every path (single-row and multi-row tensor-core GEMV, dequantize + cuBLASLt) measures 1.66e-3, the bf16 rounding of the output. With W4A4 on, the error is 9.5e-2 for gaussian x and 5.2e-2 to 6.9e-2 with 100x outlier channels, the cost of 4-bit activations, consistent over repeated runs.

| Workload | W4A16 (Step 6) | W4A4 |
|----------|----------------|------|
| pp512 prefill | 4552 tok/s | **10069 tok/s** (2.2x) |
| pp2048 prefill | 7662 tok/s | **11253 tok/s** (1.47x) |

Greedy output with W4A4 forced from 2 rows is coherent for all 8 prompts and identical to the W4A16 arm for 2; the others first differ at tokens 5 to 25, earlier than any W4A16-preserving step, because every prompt token's MLP input is now 4-bit. Whether that costs quality needs a teacher-forced measurement, which the broken Gemma 4 logit trace cannot give yet, so W4A4 stays off by default.

## Build times on this host

The container is limited to 8 cores of a 224-core host (cgroup cpuset). Measured from the cgroup's CPU counter:

| Build | Wall time | Shape |
|-------|-----------|-------|
| release, clean | 24 min 28 s | |
| release, after a CMakeLists or overlay change | 19 min 19 s | 6.5 min on all 8 cores (MLX C++/CUDA), then 12.5 min on one core (Rust fat LTO, `codegen-units = 1`) |
| test-fast, after a CMakeLists or overlay change | 9 min 39 s | 7 min on 8 cores, then 2.5 min on one core |
| test-fast, Rust-only change | 1 min 48 s | |

More cores shorten only the parallel MLX part; the single-core Rust phase dominates release rebuilds. Kernel work is therefore iterated in a standalone microbenchmark and in `test-fast`, and release builds are kept for the numbers quoted here.

## Plan

| Item | State |
|------|-------|
| Decode NVFP4 GEMV on tensor cores (W4A16 numerics) | done, Step 2 |
| CUDA graph capture for Gemma 4 on compute capability 10.x | done, Step 3 |
| Decode attention on short KV (2-pass split) | done, Step 4 |
| Multi-row NVFP4 GEMV for MTP verify and small batches | done, Step 5; MTP itself still below classic decode |
| MTP: hardware-unpack multi-row kernel, host time between drafter and verify | open |
| Small kernels around attention: RMSNorm (hidden and per-head), RoPE, elementwise; fusion candidates | open; needs a per-kernel view of the captured step |
| bf16 attention GEMVs: q/k/v in one launch, small-N shapes at 4.1 to 4.7 TB/s | open |
| NVFP4 prefill on bf16 tensor cores (dequantize + cuBLASLt) | done, Step 6 |
| Native NVFP4 (W4A4) prefill through cuBLASLt block-scaled FP4 | done as opt-in, Step 7; default-on waits for a quality measurement |
| Prefill `ternary_g_nd` (11% of a 2048-token prefill) | open |
| Reduced-precision attention projections and `lm_head` (over half the decode bytes) | open; changes numerics |
| Arch-specific builds (`100a`, `103a`); B300 compile check | partly done: `fp_qmv.cu` and `fp_quantize.cu` already get the arch-specific image |
| Teacher-forced logit trace for Gemma 4 | open, separate defect: on the branch base the stock arm of `examples/logit_trace` scores mean NLL 10.6 (31B, `chain`) and 6.0 to 19 per position on `gemma-4-e4b-it-4bit` (generic arm, 512-token prefill), so every Gemma 4 trace is currently unusable; `reset_runtime_state` is called per chunk, so the cause is elsewhere |
