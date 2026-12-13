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

## Against vLLM and SGLang (serving)

Same checkpoint copy, one B200, OpenAI chat endpoint, `vllm bench serve` as the client for all three engines (random dataset, 512 input and 128 output tokens, `--ignore-eos`, 16 prompts at concurrency 1 and 4x concurrency otherwise, after a warmup batch). vLLM 0.34.0 (torch 2.14 cu130) ran with `--quantization modelopt --max-model-len 8192 --gpu-memory-utilization 0.85` and chose an FP8 KV cache from the checkpoint, the FlashInfer TRT-LLM attention kernels and full CUDA graphs. SGLang 1.0.0 ran with `--quantization modelopt_fp4 --context-length 8192 --mem-fraction-static 0.85`, `trtllm_mha` attention and decode CUDA graphs. mlxcel is this branch's `test-fast` build.

| Engine | TPOT, c=1 | TTFT, c=1 | Output tok/s, c=1 | c=8 | c=32 | TPOT, c=32 |
|--------|-----------|-----------|-------------------|-----|------|------------|
| SGLang 1.0.0 | **6.90 ms** | 67.7 ms | 135.6 | **921.8** | 2390.1 | **9.48 ms** |
| vLLM 0.34.0 | 8.18 ms | **30.8 ms** | 119.7 | 827.4 | **2531.7** | 10.43 ms |
| mlxcel-server, `--parallel 32 --ctx-size 65536` | 22.54 ms | 171.7 ms | 42.1 | 99.5 | 153.0 | 187.55 ms |
| mlxcel-server, defaults (4 slots) | 24.02 ms | 631.3 ms | 34.7 | 93.1 | 91.4 | 40.65 ms |
| mlxcel-bench-decode (engine path, not a server) | 12.0 ms | 113 ms prefill | 83 | | | |

**Where it stands after Step 96** (512x128 with Gemma sampling, SGLang 1.0.0 with the same sampling from Steps 81 and 84; mlxcel `--parallel c --ctx-size 131072`, `test-fast` build):

| c | mlxcel tok/s (TPOT) | SGLang tok/s (TPOT) | ratio |
|---|---|---|---|
| 8 | 892.5 (7.73 ms) | 903.5, 900.1 (7.60 ms) | 99% |
| 16 | 1439.0 (8.67 ms) | 1515 (8.4 ms) | 95% |
| 32 | 2107.8 (10.21 ms) | 2398 (9.6 ms) | 88% |
| 64 | 2855.6 to 2885.9 (14.7 to 14.9 ms) | 3412 (13.3 ms) | 84% |

The median 64-row decode step under nsys is 11.37 ms against SGLang's 10.98 (11.22 ms after Step 97). Per step, mlxcel is behind on the MLP GEMMs (about +170 us), the global layers' head norm and RoPE (+141 us, partly because that kernel shares the GPU with the k/v GEMM on another stream), the sliding attention (55.0 against 52.5 us a layer, +125 us) and the sampler (+40 us), and ahead on the q/k/v GEMM. The rest of this section is the comparison as it stood at the start of the work.

The served path is the gap. Single-stream server decode (22.5 ms) is almost twice the engine path's (12.0 ms), and batched decode cost grows close to linearly with the batch (22.5, 74.9 and 187.6 ms per step at 1, 8 and 32 rows), where vLLM and SGLang stay between 6.9 and 10.4 ms. Making mlxcel faster than vLLM starts with the server's batched decode path, then single-stream decode and prefill.

Published numbers for this model on B200 or B300 at batch 1 do not exist that we could find: the only B200 figure for the NVFP4 checkpoint is NVIDIA's Dynamo / TensorRT-LLM agentic run at concurrency 192 with MTP (57 tok/s per user, 1097 output tok/s per GPU, 64K median input; https://docs.nvidia.com/dynamo/latest/recipes/gemma-4-31b). The nearest single-user points are a vendor page reporting 110 tok/s for the NVFP4 checkpoint under vLLM on one GB300 and SGLang's cookbook reporting 79.6 tok/s for 31B on two H200 at TP2.

### Option mapping

| vLLM | mlxcel | Notes |
|------|--------|-------|
| `max_num_seqs` | `--parallel` (slots) and `--max-batch-size` (concurrent decode rows) | Auto resolves to 4 slots, which capped the default run at 4 concurrent requests. |
| `max_num_batched_tokens` | no single knob: `--prefill-chunk-size` / `-b` (2048, 512 while others decode), `--max-batch-prefill` (prompts per batched prefill, 4), `--max-batch-prefill-tokens` (padded-token cap) | vLLM mixes decode tokens and prefill chunks in one step under one token budget; mlxcel alternates decode ticks and prefill chunks (`--prefill-grant-interval`; a mixed step exists only as the experimental `MLXCEL_MIXED_STEP`). |
| `max_model_len` | `--ctx-size` / `-c` | Split evenly over explicit `--parallel` slots; one shared budget under auto/unified. |
| `gpu_memory_utilization` | `--kv-cache-budget` | Paged KV pool cap. |
| `kv_cache_dtype` | `--cache-type-k` / `--cache-type-v` | vLLM took FP8 from the checkpoint; mlxcel defaulted to fp16. |

### Why 32 slots ran out of memory in mlxcel but not in vLLM

`--parallel 32` with the default context, and also with `--ctx-size 262144` (8192 tokens per slot), failed every request including the 2-token warmup with `cudaMallocAsync ... out of memory`, and an explicit `--kv-cache-budget 60000000000` did not help. The startup log points at the fused paged-decode slab: "8192 blocks per layer" for 32 slots of 8192 tokens, allocated for all 60 layers in fp16. At 32 tokens x 16 heads x 256 x 2 (K and V) x 2 bytes = 524 KB per block that is about 257 GB, more than the GPU. With 2048 tokens per slot (`--ctx-size 65536`) the slab is 2048 blocks per layer, about 64 GB, and the server ran at 91 GB in use.

vLLM fits the same request in 0.85 of the GPU because its hybrid KV manager gives the 50 sliding-window layers only their 1024-token window, keeps the cache in FP8, and grows the pool by block rather than preallocating each slot's maximum. mlxcel sizes the slab as if every layer were full attention at the slot's whole window, in fp16, and the `auto` block budget it logs (about 2.6M blocks) does not reflect the memory actually available. Both are open items below.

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
- The teacher-forced `examples/logit_trace` did not compile on the branch base (`Gemma4MtpTargetAdapter::new_with_block_size` was renamed in #3643; main fixed the same call in #3659). Once built, its absolute NLL on raw markdown looked implausible (31B mean NLL 8.3, top-1 25%; e4b 5.9, 36%) and was first read as a harness defect. It is not one: the mlx-lm reference script (`scripts/mlx_lm_logit_trace.py`, run with `mlx[cuda13]` 0.32.5 on this host) scores `gemma-4-e4b-it-4bit` at NLL 5.936 and 36% top-1 against mlxcel's 5.921 and 36%, and on easy text both checkpoints are where a healthy model is (counting: 31B NLL 0.15 and 95% top-1; README prose: 31B 75% top-1, e4b 79%). These instruction-tuned checkpoints assign high loss to raw text they do not continue; the trace is usable for comparing arms, which is what it is for.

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

Greedy output with W4A4 forced from 2 rows is coherent for all 8 prompts and identical to the W4A16 arm for 2; the others first differ at tokens 5 to 25, earlier than any W4A16-preserving step, because every prompt token's MLP input is now 4-bit. Whether that costs quality needs a teacher-forced measurement; until one is recorded here, W4A4 stays off by default.

## Step 8: multi-row GEMV up to 32 rows for server batched decode

nsys over 25 s of the server decoding 8 concurrent requests showed the GPU busy 25% of the time. Of the kernel time, 55% was `qmm_sm80_kernel` at 212.6 us per call: a batched decode step folds its rows into M = 8, which is not below the `qmv_below` cutoff of 8, so the MLP went to the Ampere-style GEMM. The host side spent 3.45 s in 43169 `cudaFree` calls and 2.93 s in `cudaGraphExecUpdate`.

`fp_qmv_tc_multi` now carries up to four groups of eight B columns that share each dequantized A fragment, so 2 to 32 rows read and unpack the weights once. `QuantizedMatmul::eval_gpu` sends NVFP4 calls with 2 to 32 rows on compute capability 10.x to it ahead of the other paths, and the dequantize + cuBLASLt path now starts at 33 rows (`MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS` default 33). The probe confirms every row count from 1 to 32 at 1.66e-3 relative error, with each row bit-identical to the same row launched alone.

| mlxcel-server, `--parallel 32 --ctx-size 65536` | c=1 | c=8 | c=32 |
|-------------------------------------------------|-----|-----|------|
| TPOT before | 22.54 ms | 74.89 ms | 187.55 ms |
| TPOT after | 23.10 ms | **50.27 ms** | **144.02 ms** |
| Output tok/s before | 42.1 | 99.5 | 153.0 |
| Output tok/s after | 41.1 | **142.9** | **191.9** |

The remaining gap to vLLM and SGLang (8 to 10 ms TPOT at the same concurrency) is host time: synchronous frees and per-step graph updates.

## Step 9: release the allocator cache between server steps only under memory pressure on CUDA

The batch scheduler released MLX's whole buffer cache after every prefill (and after snapshot boundaries, model-owned slot releases and the warm-up), so the next decode step allocated its buffers again and updated every captured graph whose addresses moved. The decode loops already avoid this on CUDA (`MLXCEL_CACHE_CLEAR_INTERVAL` defaults to 0 there, #627); the scheduler's release was the remaining unconditional one. On Metal the release is the right design: it mirrors mlx-lm's `BatchGenerator` (a `mx.clear_cache()` per prefill chunk), bounds unified-memory residency, and an M1 Ultra measurement showed no decode cost even from releasing every step.

`mlxcel_core::memory::clear_cache_between_steps` now takes the policy from `MLXCEL_STEP_CACHE_CLEAR`: `pressure` by default on CUDA (release only above 80% of the allocator limit), `always` elsewhere. All seven scheduler call sites use it.

| mlxcel-server, `--parallel 32 --ctx-size 65536` | c=1 TPOT | c=8 TPOT | c=32 TPOT |
|-------------------------------------------------|----------|----------|-----------|
| `always` (before) | 23.10 ms | 48.64 ms | 153.23 ms |
| `pressure` | **17.89 ms** | **42.58 ms** | 190.54 ms |
| `pressure` + `MLXCEL_CACHE_LIMIT=16GB` | | 43.07 ms | **138.81 ms** |

At 32 concurrent requests the GPU sat at 172 to 175 GB of 179 GB in every arm, also with `--kv-cache-budget 30000000000`, so the KV pool is not what fills memory: MLX's buffer cache keeps freed buffers up to 95% of device memory, and batched decode changes its buffer sizes every step (rows and KV lengths move), so the cache reaches the limit and the allocator releases and reallocates under load. Bounding the cache (`MLXCEL_CACHE_LIMIT=16GB`, GPU at 129 GB) brought c=32 to 138.8 ms. A profile at c=8 after this step still shows 99.7k `cudaFree` and 99.4k `cudaMallocManaged` calls and 1.04M `cudaGraphAddKernelNode` calls in the window, with graphs executing 16.6% of the time.

That is the structural gap to vLLM and SGLang, which plan memory once at startup, keep a fixed KV pool sized per layer type (sliding layers hold only their window, FP8 KV), replay CUDA graphs captured per padded batch-size bucket with fixed input buffers, run each decode step's attention and GEMMs for the whole batch in single launches, and overlap the scheduler's host work with the GPU. mlxcel's server builds a new graph and new buffers per step.

## Main regression from #3334 (fixed upstream in #3676)

After rebasing on main the engine-path decode fell from 83 to 60 tok/s on this branch. Bisected on the stock arm (every switch this branch adds turned off, CUDA graphs on): the parent of #3334 decodes at 63.16 and 63.14 tok/s, #3334 itself at 49.94 and 51.02. #3334 put FP16 Gemma 3 and Gemma 4 sliding layers in window-bounded paged blocks on every backend. On CUDA that replaced one `sdpa_vector` per sliding layer (1.34 ms per token) with a paged-attention plus merge kernel pair (about 2.2 ms), and the paged v2 launcher builds four host arrays per layer per step, which land in managed memory and force graph updates: the GPU went from 96.6% to 77.9% busy. Issue #3675 and PR #3676 (merged) default paged sliding off on CUDA (`MLXCEL_PAGED_SLIDING`), and the branch rebased on it decodes at 83.25 and 83.15 tok/s again. Making the paged path fast on CUDA is #3667 and #3668 under epic #3671.

## Step 10: requantize the bf16 attention projections (opt-in)

`MLXCEL_DENSE_ATTN_QUANT=mxfp8|nvfp4` requantizes the dense text attention projections at load and registers their layout so Gemma 4's `quant_params_for` loads them (an 8-bit group-32 plane has the same packed shape as a 4-bit group-64 one, so the shapes alone cannot tell). The dequantize + cuBLASLt prefill path now also takes MXFP8.

| Attention projections | pp512 prefill | tg128 decode | Resident | Trace vs bf16: top-1 changes on decided positions (gap >= 2) |
|-----------------------|---------------|--------------|----------|----------------------------------------------------|
| bf16 (checkpoint) | 4444 tok/s | 84.2 tok/s | 32.6 GB | |
| MXFP8 | 3658 tok/s | 87.8 tok/s | 24.4 GB | 0.68% (2 of 295), none above a gap of 3.1 |
| NVFP4 | 3768 tok/s | 90.6 tok/s | 20.5 GB | 14.9% (44 of 295), some above a gap of 10 |

The trace uses chunk mode (64 tokens x 8 chunks of README prose, no separate prefill); the weights it compares are the same ones decode multiplies, since every dequantization involved is exact. NVFP4 attention changes decided predictions, which is presumably why ModelOpt excluded attention from quantization; MXFP8 changes only near-ties. The decode gain is small because, with CUDA graphs on, decode is no longer dominated by attention weight bytes, and prefill pays a dequantization per attention projection. It stays opt-in; MXFP8 is the safer choice.

## Step 11: where the NVFP4 GEMV time goes (investigation, no code change)

With CUDA graphs on, the TC4 GEMV takes 22.1 us for gate/up (21504 x 5376) and 29.5 us for down (5376 x 21504), 2.9 and 2.2 TB/s. A read-only kernel streaming the same 65 MB reaches 11.7 us (5.2 TB/s); at 1.4 GB it reaches 6.9 TB/s, so a 65 MB read cannot reach peak bandwidth on its own. Ablations of the TC4 kernel in the microbenchmark (gate/up shape, per launch):

| Variant | Time | Reading |
|---------|------|---------|
| TC4 as shipped | 22.1 us | |
| without the x / scale staging prologue | 22.8 to 26.0 us depending on data | the prologue costs 3 to 5 us |
| without the e2m1 unpack and scale multiply | 25.8 us (from 27.2 in the same run) | about 1.5 us |
| without the `mma.sync` instructions | 27.1 us (from 28.8) | about 1.7 us |
| weight loads only (no prologue, unpack, mma or shared-memory reads) | 22.0 us (from 30.1) | the loads alone take as long as the whole kernel |
| software prefetch, 2 or 4 steps in flight | 26.1, 24.1 us | slower |
| each warp takes 2 to 7 consecutive steps | 22.3 to 32.2 us | no gain |
| a block owns 2 to 8 row tiles and stages x once | 24.6 to 30.9 us | slower |
| weights re-laid out in fragment order (each warp load reads 512 contiguous bytes) | 21.7 us (w4), 21.1 us (w8); down 23.7 us (w16) | 2 to 20%, bit-identical |

The loads, not the arithmetic, set the time, and adding loads in flight per warp does not shorten it. At about 9 blocks of 4 warps per SM with 1 KB per warp step in flight, Little's law puts the observed load latency at about 1.8 us, twice what the plain read sees. The fragment-ordered layout recovers part of that (down projection 29.5 to 23.7 us) but needs every consumer of the weight, including the prefill dequantization, to read the new layout, so it is parked.

The graph-node trace (`nsys --cuda-graph-trace=node`, 82 decoded tokens) also counts 1759 kernels per decoded token, 29 per layer, 651 of them averaging under 5 us. The microbenchmark floor of a near-empty kernel in a graph is 1.4 us, so kernel boundaries alone account for about 2.5 ms of the 12 ms token. Reducing the kernel count (fusing the norms, RoPE, residual adds and copies around each projection) and overlapping kernel prologues with the previous kernel's tail (programmatic dependent launch) are the next steps; each GEMV kernel's 2 to 5 us ramp is part of the same cost.

## Step 12: what vLLM does differently at batch 1 (reviewed, W4A4 decode parked)

`nsys --cuda-graph-trace=node` over one vLLM 0.34.0 generation (512-token prompt, 128 tokens, same checkpoint, same B200) counts 934 kernels and 8.08 ms of kernel time per decoded token; mlxcel runs 1759 kernels in about 12 ms. Per layer, vLLM runs:

| vLLM kernel | Per token | Time | What it is |
|-------------|-----------|------|-----------|
| `Sm100BlockScaledPersistentDenseGemmKernel` (FlashInfer CUTLASS, tcgen05) | 60 | 22.0 us | MLP gate and up as one W4A4 NVFP4 GEMM (43008 x 5376) |
| `Sm100BlockScaledSplitKGemmKernel` | 60 | 12.8 us | MLP down, W4A4, split-K |
| `nvjet` 64x8 split-K, 128x8 (cuBLAS) | 70, 50 | 21.1, 28.5 us | bf16 attention projections, q/k/v merged |
| `triton_red_fused_add_rms_norm_scaled_fp4_quant`, `triton_red_fused_add_mul_rms_norm` | 60 each | 7.8, 8.5 us | residual add, RMSNorm and the FP4 activation quantization in one kernel |
| `cvt_fp16_to_fp4`, `triton_poi_fused_gelu_mul_scaled_fp4_quant` | 120, 60 | 1.9, 1.7 us | activation quantization, GELU x up fused with it |
| `fmhaSm100f...QkvE4m3...` (TRT-LLM) | 50 + 10 | 6.9, 9.8 us | attention over an FP8 KV cache |
| fused q/k norm + RoPE + cache write (`triton_per_fused_...rms_norm...`) | 59 x 3 | 1.4 to 3.6 us | |

Three differences carry the gap. The MLP runs as W4A4 on the tensor cores' FP4 path with gate and up merged (34.8 us per layer against mlxcel's 76.9 us of W16A4 GEMV); the checkpoint's `input_scale` exists for this. Every RMSNorm is fused with the residual add before it and the quantization after it. And q/k norm, RoPE and the KV write are fused per layer.

Exact kernel durations with graphs off (82 tokens) put mlxcel's decode token at: bf16 attention GEMV 3.87 ms, NVFP4 MLP GEMV 4.61 ms, RMSNorm 3.43 ms. The RMSNorm share is the surprise: `rms_norm_small` over one 5376-wide row takes 6.6 us in the model against 1.75 us in a warm-L2 microbenchmark; the norm weight and the input come from L2 or HBM cold after a 65 MB GEMV, and the kernel's two dependent load rounds each pay that latency (a 10 KB cold read adds 2.7 us in isolation). Keeping the weights in managed or device memory makes no difference (7.55 against 7.59 us).

W4A4 decode was tried behind `MLXCEL_NVFP4_W4A4_DECODE=1` (not merged): one kernel computes the tensor amax, the FP4 codes, the tiled block scales and alpha (5.6 us, replacing five kernels that took 14 us), the tiled weight scales are swizzled once and cached, and cuBLASLt runs the block-scaled GEMM (gate/up 15.1 us, down 15.8 + 5.2 us split-K reduce). Kernel time per layer drops from 76.9 to 68.0 us and decode with graphs off rises from 63.8 to 66.1 tok/s, but with graphs on it falls from 83.1 to 73.1 tok/s: each cuBLASLt call is stream-captured into a child graph on every step. The weight-scale cache does not move W4A4 prefill (pp512 10214 against 10434 tok/s, pp2048 11297 against 11252). The W4A4 MLP needs a block-scaled kernel that is a plain graph node, not cuBLASLt; Step 17 replaces cuBLASLt with CUTLASS for that.

## Step 13: fuse the Gemma sandwich norms

Step 12 measured RMSNorm at 3.43 ms of each decoded token with CUDA graphs off: 180 single-row `rms_norm_small` launches at about 6.6 us each in the model against 1.75 us warm in a microbenchmark. The kernel reads the row and then the weight after its first reduction, so a decode step pays two dependent rounds of cold loads behind each 65 MB GEMV.

A Gemma 4 dense layer runs five small ops after attention: post-attention norm, residual add, pre-feed-forward norm, then post-feed-forward norm, residual add and the layer scalar multiply. Two CUDA kernels in `src/lib/mlxcelverse/kernels/gemma_norm.cpp` now cover them, called from `finish_layer` in `src/models/gemma4.rs`:

- `gemma_norm_add_norm`: `after_attn = x + norm1(h)` and `mlp_in = norm2(after_attn)`, two outputs.
- `gemma_norm_add_scale`: `(after_attn + norm(mlp_out)) * layer_scalar`.

Each block issues every load it needs (both inputs and both weights) before its first reduction and keeps the row in registers, one 16-byte vector per lane. Rounding follows the separate ops (fp32 normalize, round to bf16, multiply by the weight in bf16, round the add and the multiply), so only the order of the sum of squares differs. vLLM's `fused_add_rms_norm` instead writes the residual and re-reads it in a strided loop, which has no width limit; this one is limited to rows of at most 8192 (all Gemma 4 widths), and wider rows, MoE layers, the sub-op timer and the exactness probe take the separate ops. `MLXCEL_GEMMA_FUSED_NORMS=0` turns it off.

| Run (pp512/tg256, graphs on, 3 alternating repetitions) | Decode (tok/s) |
|---|---|
| Separate ops | 83.00, 83.15, 83.24 |
| Fused | 88.48, 88.67, 88.45 |

Decode improves 6.5%, from 83.1 to 88.5 tok/s, and prefill is unchanged (about 4550 tok/s). Greedy output of a 62-token chat reply is byte-identical with and without the fusion. Unit tests compare both kernels with the separate ops at widths 1024 to 8192 in bf16 and f16 (at least 99% of elements bit-identical) and check that mixed dtypes and wider rows decline.

Re-measured with a 200-token warmup (see Step 14 for why), the gain holds: 83.0 and 83.1 tok/s separate, 88.4 and 89.3 fused.

A first version allowed two vectors per lane at 1024 lanes (rows up to 16384); that launch needs more than 64 registers per lane and failed graph instantiation with "too many resources requested for launch", which the 16384-wide test caught.

## Step 14: fuse the attention prologue (rejected; CUDA graphs already hide it)

After Step 13 the largest group of small kernels sat before attention: per layer, `rms_norm_small` for the q, k and v heads, `rope_single` (or `rope_single_freqs` on the full layers) for q and k, and the copies between the `[1, 1, H, D]` and `[1, H, 1, D]` views, about 3 ms per token with graphs off. A CUDA kernel `gemma_qkv_norm_rope` did all of it for a single-token step, one block per head, with MLX's rounding (normalized value rounded to bf16 before the weight multiply, `inv_freq` as `exp2(-d * log2(base))` or `1 / freqs[i]` in double, pairs `(i, i + D/2)` in fp32). Its parity test against the separate ops passed for both 31B layer shapes, and greedy output was unchanged.

| Measurement (pp512/tg256 unless noted) | Separate ops | Fused prologue |
|---|---|---|
| Graphs off, pp64/tg64 | 61.4 tok/s | 75.4 tok/s |
| Graphs on, warmup 20 tokens | 88.4, 88.4, 88.7 | 81.2, 82.1, 82.4, 80.7 |
| Graphs on, warmup 200 tokens | 88.4 | 88.4 |
| Graphs on, pp64, warmup 20 | 92.0 | 90.8 |

With graphs off the kernel replaced five launches with one (median 5.5 us against about 16 us for what it replaced) and decode rose 23%. With graphs on, the path that ships, it gained nothing in steady state, so it was parked in [`src/lib/mlxcelverse/parked/`](../../src/lib/mlxcelverse/parked/README.md) rather than merged.

Two measurement lessons came out of it:

- **Host-written inputs produce a launch tail.** The first version passed eps, `log2(base)`, a placeholder table and the position as new one-element host arrays on every call. About 15% of its launches then took 250 to 900 us (median 9.5 us), the GPU stalling on a page the CPU had just written; MLX's own `rope_single_freqs` and `set_mm_device_pointers` show the same tail at p99. Moving the constants into template args as bit patterns and sharing one position array per step cut the slow launches from 151 to 13 per trace window. Any new custom kernel on the decode path should take its constants as template args, not as per-call arrays.
- **Warmup length changes A/B results.** `mlxcel-bench-decode` warms up with 20 tokens by default. With that warmup the fused path measured 7 to 9% slower; with 200 tokens it measured equal. Kernel compilation is not the cause (the warmup already compiles every variant, and no template arg depends on position); the short warmup leaves first-touch costs inside the measured window. From here on, A/B comparisons use `--warmup-tokens 200`. Step 13 was re-checked that way and holds.

## Step 15: deeper loads in the NVFP4 GEMV; gate and up in one GEMV (rejected)

Step 11 put the MLP GEMVs at 22.1 us (gate or up, 21504 x 5376) and 29.6 us (down, 5376 x 21504), 2.9 and 2.2 TB/s against a read-only floor of 11.7 and 14.6 us. vLLM's batch-1 path reaches the down projection in 12.8 us with split-K, and CUTLASS's block-scaled GEMV (`cutlass/gemm/kernel/gemv_blockscaled.h`, shipped with FlashInfer) gets its memory depth by having each thread issue several 16-byte weight loads before using any. Four variants were microbenchmarked on random weights, timing a rotation of six weight copies so the 126 MB L2 holds none of them:

| Variant | gate/up 21504 x 5376 | down 5376 x 21504 | bf16 output vs Step 2 |
|---|---|---|---|
| Step 2 kernel (4 warps; 16 warps for K = 21504) | 22.1 us | 29.6 us | reference |
| TMA bulk copy + mbarrier pipeline | 31 to 50 us | 36 to 58 us | identical |
| Split-K, partials summed by the last block | not measured | 24.5 us (7 splits) | identical |
| Gate and up stacked into one N = 43008 GEMV | 37.6 us for both (44.2 separately) | n/a | identical |
| `nv` steps loaded per warp iteration | 21.3 us (4 warps x 2) | **23.9 us** (8 warps x 3) | down identical; gate/up about 1 row in 1000 one ulp off |

The deeper load matched split-K on the down projection without a workspace or a second pass, so it went in: `fp_qmv_tc_single` and `fp_qmv_tc_multi` take `nv` as a template argument, and `fp_qmv_tc_config` picks 8 x 3 when K / 128 is a multiple of 3 and at least 128 steps, 4 x 2 below 64 steps, and the old layouts otherwise. Both kernels use the same split, so a token verified in an MTP block still sums each row as it does alone. A new test (`nvfp4_vector_and_multi_row_paths_sum_rows_identically`) holds that: random inputs never exposed a different summation order after bf16 rounding, so it uses weight columns `[A, A, B]` against activations `[xb, -xb, xs]`, where the large terms cancel exactly and the surviving small terms depend on the partial-sum grouping. With the multi-row path given the old 16 x 1 split, the test fails at K = 16512.

| pp512/tg256, graphs on, warmup 200 | Decode tok/s |
|---|---|
| Before (Step 13) | 88.4 to 88.9 |
| Deeper loads | 91.0, 91.2, 91.3 |
| Deeper loads + gate/up stacked at load | 91.4, 91.4, 91.3 |

Greedy text is unchanged. Stacking gate and up at load (the projections becoming views of one plane, one GEMV per decode step) was bit-identical and worth 37.6 against 44.2 us alone, but on top of the deeper loads it added 0.15 tok/s while raising the load-time peak from 38.6 to 40.4 GB, so it was parked in [`src/lib/mlxcelverse/parked/`](../../src/lib/mlxcelverse/parked/README.md) with the other patches.

## Step 16: one GEMV for q, k and v (no gain; the graph already runs them concurrently)

With graphs on, the sliding layers' bf16 projections looked slow per kernel: q (N = 8192) at 26.9 us and k, v (N = 4096) at 17.4 us each, 2.5 to 3.3 TB/s, against 5.7 TB/s for the full layers' N = 16384 q. Gemma 4 already has a concatenated projection behind `MLXCEL_GEMMA4_ENABLE_FUSED_QKV`, documented as slower on 31B decode. It was slower for a plain reason: the q branch and the k/v branch each called the fused projection, and MLX does not merge two identical matmul nodes, so the whole GEMV ran twice. The attention now hands the k and v from the q branch's call to the k/v branch.

With that fix the sliding layers run one N = 16384 GEMV at 29.0 us in place of 61.7 us of separate kernels (1.6 ms of kernel time per token), and greedy text is unchanged, but decode does not move:

| pp512/tg256, graphs on, warmup 200 | Decode tok/s |
|---|---|
| Separate q/k/v | 91.21, 90.89, 90.92 |
| Fused, one GEMV | 91.05, 91.37, 91.01 |

The trace explains it. MLX's CUDA graph for a decode step spreads its nodes over about 110 streams, and about 5 ms of kernel time per token overlaps with other kernels. The q, k and v GEMVs are independent nodes, so they already run at the same time and share the memory bandwidth; their per-kernel rates understate the combined rate, and merging them only changes how the same bytes are scheduled. The same holds for the gate and up projections, which is why stacking them in Step 15 gained 0.2%. Kernel sums from `--cuda-graph-trace=node` overstate the time per token for the same reason; only the union of busy intervals or the measured tok/s says what a change is worth.

The fused projection stays opt-in. The fix is kept because without it the opt-in path computes the projection twice on every backend.

## Step 17: W4A4 decode through a CUTLASS graph node (opt-in, slower so far)

Step 12's W4A4 decode lost with graphs on because cuBLASLt's call is captured as a child graph on every step. CUTLASS 4.4.2, which MLX already fetches, has the same sm100 block-scaled kernel vLLM and SGLang reach through FlashInfer. `mlxcel_nvfp4_w4a4_gemm` (in `fp_qmv.cu`) builds it with one CTA per 128 x 64 output tile (`KernelTmaWarpSpecialized1SmNvf4Sm100`; the block-scaled builder only takes N tiles of 64 to 256), puts the weight in operand A and the quantized rows in operand B, takes alpha as a device pointer, and adds the kernel to the graph with `add_kernel_node_ex`. The 128 x 4 tiled scale layout Step 12's activation kernel writes is the layout CUTLASS reads, so `MLXCEL_NVFP4_W4A4_DECODE=1` keeps that kernel and the cached weight scales and calls CUTLASS in place of cuBLASLt (cuBLASLt stays the fallback for shapes CUTLASS does not take).

Standalone, on random data with six weight copies rotating:

| Projection | CUTLASS W4A4 | W4A16 GEMV (Step 15) |
|---|---|---|
| gate or up, 21504 x 5376 | 17.0 us | 21.3 us |
| gate and up stacked, 43008 x 5376 | 25.5 us | 36.5 us |
| down, 5376 x 21504 | 20.4 us | 23.9 us |

The down projection has only 42 output tiles for 148 SMs. CUTLASS's stream-K scheduler in split-K mode does not help it: 21.3 us at 2 splits and worse beyond, because the 64-wide N tile makes each split's fp32 partial 1.4 MB, which also has to be zeroed before every launch (without that reset the second launch on the same workspace hangs).

| pp512/tg256, graphs on, warmup 200 | Decode tok/s |
|---|---|
| W4A16 (default) | 90.98, 90.94, 90.90 |
| W4A4, cuBLASLt (Step 12, warmup 20) | 73.1 |
| W4A4, CUTLASS node | 81.41, 82.73, 81.01 |

The GEMM is faster and the path is still slower, for reasons outside the GEMM. The activation kernel runs once per projection (gate and up quantize the same row twice) at 6.3 us, since every block reads the whole row for the amax; it puts a quantize-then-GEMM dependency where W4A16's gate and up GEMVs ran concurrently; and the weight global-scale multiplies and the GELU stay separate kernels. vLLM avoids each of these: a static `input_scale` from the checkpoint instead of a dynamic amax, the FP4 quantization fused into the RMSNorm before the MLP and into GELU x up before the down projection, and gate and up as one GEMM. Those are the next steps; the trace comparison of W4A4 against W4A16 waits until the path is worth turning on.

## Step 18: SGLang's decode, layer by layer; direct bf16 GEMV (default)

SGLang 1.0.0 was profiled on the same B200 and checkpoint (`--quantization modelopt_fp4`, 128 greedy tokens, `nsys --cuda-graph-trace=node`). It runs a token in 6.82 ms of GPU time (union of kernel intervals) with 937 kernels; mlxcel after this step needs 11.9 ms and 1472 kernels. SGLang runs every kernel of a layer on one stream, back to back, and a layer takes 103 us. The same layer takes mlxcel 156 to 179 us across about 110 streams:

| Part of one layer (sliding) | SGLang | mlxcel |
|---|---|---|
| q, k, v projections (bf16) | one 16384-row GEMV, 25.3 us | three concurrent GEMVs, 27.6 us span |
| q/k norm, RoPE, KV write, attention | 15.4 us: fused q/k norm, fused RoPE, FP8 KV write, TRT-LLM FMHA on FP8 K/V | 22.4 us |
| o projection (bf16) | 13.6 us | 16.4 us |
| RMSNorms and residual adds | about 8 us, five kernels | about 17 us, three kernels |
| MLP | 43 us: activation quantize 1.5, gate+up W4A4 21.8, GELU x up 2.1, quantize 2.8, down W4A4 14.9 | 71 to 94 us: gate and up W4A16 (concurrent or not, by graph order), global-scale multiplies, GELU, down |

The MLP is the largest single gap, about 30 to 50 us a layer (2 to 3 ms a token). FlashInfer's persistent CuTe DSL block-scaled GEMM does the down projection in 14.9 us on 42 CTAs, where Step 17's CUTLASS kernel needs 20.4 us for the same 42 output tiles, so the tile count alone does not explain Step 17's down time.

The attention projections were the cheapest gap to close. SGLang reaches them through FlashInfer's `DirectDenseGemmKernel` (https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/gemm/kernels/dense_bf16_gemm_direct.py): one or two output rows per CTA, each thread owning a fixed set of 16-byte slices of the row and requesting all of them before using any. MLX's `gemv_single` gives a 256-thread block eight rows and walks K in a loop with one load in flight per thread. The new `gemv.cu` overlay adds `gemv_direct` with the same shape as FlashInfer's kernel (96, 128 or 256 threads, two to eight slices per thread, two rows per CTA when the weight holds at least 2M values) and routes a single bf16 or f16 vector to it when K fits; other shapes, batched calls and `MLXCEL_GEMV_DIRECT=0` keep `gemv_single`. Accumulation stays fp32, in a different order, so outputs are not bit-identical to `gemv_single`; the greedy reference text is unchanged.

| Projection, graphs on | gemv_single (Step 16) | gemv_direct |
|---|---|---|
| q, sliding (8192 x 5376) | 26.9 us | 18.5 us |
| k or v, sliding (4096 x 5376) | 17.4 us | 10.3 to 17.4 us (concurrent) |
| o (5376 x 8192) | 16.7 us | 16.4 us |

| pp512/tg256, graphs on, warmup 200 | Decode tok/s |
|---|---|
| `MLXCEL_GEMV_DIRECT=0` | 90.90, 90.99 |
| default (direct) | 92.68, 92.84, 92.80 |
| default, fused QKV (`MLXCEL_GEMMA4_ENABLE_FUSED_QKV=1`) | 92.70 |

`bf16_vector_matmul_matches_f32_reference_across_gemv_layouts` checks every layout (96 and 256 threads, one and two rows per CTA, and the `gemv_single` fallback at K = 2688) against an f32 reference; an nsys run of the test confirms each kernel variant is launched. The change is in MLX's generic GEMV, so every model decoding bf16 or f16 projections on CUDA takes it.

## Step 19: W4A4 MLP as one primitive with static activation scales (opt-in)

Step 17's W4A4 decode lost because everything around the GEMM stayed: a dynamic amax per projection, gate and up quantizing the same row twice, and separate global-scale and GELU kernels. Step 18's SGLang trace shows the shape that wins (43 us a layer), and `MLXCEL_NVFP4_W4A4_MLP=1` now builds it as one MLX primitive (`MlxcelNvfp4GeluMlp` in the CUDA `quantized.cpp` overlay), called from `gemma4::MLP::forward` for up to 32 rows:

1. `mlxcel_nvfp4_quant_static` quantizes the MLP input once with the checkpoint's static `input_scale` (kept through the load only under this switch). With no amax pass, each thread owns one 16-value group.
2. Gate and up run as Step 17's CUTLASS block-scaled FP4 GEMM against that one quantization. ModelOpt gives gate and up the same `input_scale` and `weight_scale_2` in every layer of this checkpoint, so one `alpha = input_scale * weight_scale_2` in the epilogue serves both; the loader declines the path for a checkpoint where they differ.
3. The same quantization kernel, in its GeGLU form, computes gelu_tanh(gate) x up and quantizes it with the down projection's static scale.
4. The down GEMM applies its own alpha in the epilogue.

One layer, graphs on (nsys node trace):

| Part | W4A16 (Step 18) | W4A4 MLP | SGLang |
|---|---|---|---|
| MLP, input quantization to down output | 71 to 94 us | 59 us | 43 us |
| gate and up GEMMs | 22 us each, concurrent or not | 23.8 and 20.5 us concurrent (32 us span) | 21.8 us, one GEMM |
| down GEMM | 25 us | 19.2 us | 14.9 us |
| layer | 156 to 179 us | 145 us | 103 us |

| pp512/tg256, graphs on, warmup 200 | Decode tok/s |
|---|---|
| W4A16 (default) | 92.77, 92.71 |
| `MLXCEL_NVFP4_W4A4_MLP=1` | 98.04, 99.51 |

Quality. `nvfp4_w4a4_gelu_mlp_tracks_the_dequantized_reference` checks the primitive on random weights against an f32 reference of the dequantized weights: relative L2 error 0.15 to 0.17 per row of a five-row block (FP4 activation noise from two quantizations), and a doubled down alpha fails it. On the model the picture is mixed and not decisive. A 24-token chunk-mode trace (short chunks keep every forward at 32 rows or fewer, so the path is taken) disagrees with W4A16 on 16.9% of decided positions, with the candidate's perplexity 16.7% lower; the contiguous chain trace on README text was unusable (the reference predicts one token at most positions, perplexity 3.7e5). Against vLLM's greedy text on eight chat prompts, both mlxcel arms part from vLLM within the first few hundred characters (539 matching characters in total for W4A16, 595 for W4A4, out of 4266), and agree with each other longer (937) than with vLLM, since vLLM's attention and KV path differ too. W4A4 activations are what ModelOpt calibrated this checkpoint for and what vLLM and SGLang run, but the measurements here do not show it to be better or worse than W4A16, so the path stays opt-in.

Remaining MLP gap to SGLang: gate and up as one GEMM (Step 17 measured 25.5 us stacked; it needs gate and up as adjacent planes, as the parked merge patch loads them), the down GEMM (19.2 against 14.9 us on the same 42 output tiles), and the GeGLU quantization kernel (4.4 us on 11 blocks).

## Step 20: gate and up as one W4A4 GEMM

Under `MLXCEL_NVFP4_W4A4_MLP=1` the loader now stacks each layer's gate and up NVFP4 planes into one (gate rows first) and points both projections at views of it, as the parked W4A16 merge did, so the weights are not held twice; the W16 fallback for more than 32 rows reads the views unchanged. The primitive runs one 43008-row block-scaled GEMM into a [rows, 2N] buffer, and the GeGLU quantization reads gate and up from the two halves of each row. The math is the same as two GEMMs: the primitive's test and the greedy text are identical to Step 19's.

| One layer, graphs on | Step 19 | Step 20 | SGLang |
|---|---|---|---|
| gate and up GEMM | two, 32 us span | one, 24.6 to 27.5 us | one, 21.8 us |
| MLP, input quantization to down output | 59 us | 55 us | 43 us |
| layer | 145 us | 139 us | 103 us |

| pp512/tg256, graphs on, warmup 200 | Decode tok/s | Load-time peak |
|---|---|---|
| W4A16 (default) | 93.08, 92.71 | 38.6 GB |
| W4A4 MLP, stacked gate/up | 101.13, 103.43, 102.47, 101.39 | 40.4 GB |

The two quantization kernels stay at 3.5 us (input, 336 groups) and 6.3 us (GeGLU, 1344 groups) whether a group is one thread's work or split over four lanes with a shuffle for the amax, so their time is not the per-thread arithmetic; the four-lane form is kept since it is no slower. What remains between this MLP and SGLang's is these two kernels (about 10 us against SGLang's 4.3), the down GEMM (19.3 against 14.9 us on the same 42 output tiles) and the gate/up GEMM (about 3 to 5 us).

## Step 21: decode attention that reads each KV head once (default)

A layer-by-layer trace put the attention core, not the MLP, at the head of the gap: on a sliding layer the q/k norms, RoPE, cache writes and `sdpa_vector`'s two passes took 27.7 us against SGLang's 15.4, and the ten full-attention layers (head dim 512, which `sdpa_vector` does not take) ran the materializing fallback: a batched cuBLAS GEMV for the scores, a softmax, a second GEMV and three elementwise kernels, about 30 us each. `kernel_sdpav_2pass_1` spent 12 to 14 us reading about 8 MB of keys and values at 513 keys. It gives each query head its own blocks, so with 32 query heads over 16 KV heads every key is read twice, and each warp walks its keys one dependent round at a time; loading four keys per warp before scoring them made it slower (15.5 us), so the time was not the load latency of a single warp.

The new kernels follow FlashInfer's decode layout. `mlxcel_sdpa_decode_split` gives a block one KV head, up to four of the query heads that share it, and one slice of the keys (at least 16, about four blocks per SM); each warp takes every fourth key of the slice with 16-byte loads, two keys in flight, and keeps an online softmax per query head, and the warps meet in shared memory to write one partial per query head and slice. `mlxcel_sdpa_decode_combine` folds the slices with one block per query head, splitting the slices over four thread groups so a thread loads a quarter of them. Sinks are applied in the combine. It takes single-query decode at head dim 256 and 512 with a GQA factor of 1, 2, 4 or 8, and `supports_sdpa_vector` now accepts head dim 512 for that shape only.

| Kernel time, isolated (513 keys of a 768-slot cache) | Before | After |
|---|---|---|
| head dim 256, 32 query / 16 KV heads | 13.9 + 4.6 us (2-pass) | 4.6 + 3.3 us |
| head dim 512, 32 query / 4 KV heads | about 30 us (GEMV, softmax, GEMV, elementwise) | 7.1 + 3.3 us |
| In the model (535 to 575 keys) | 16.5 us sliding, about 30 us full | 9.1 us sliding, 12.2 us full |

Slices of 8 keys made the head-dim-512 split 10.2 us, because 65 slices of 4 query heads wrote 4 MB of partials; 16 keys is the default (`MLXCEL_SDPA_DECODE_MIN_CHUNK`).

| pp512/tg256, graphs on, warmup 200 | `MLXCEL_SDPA_DECODE_GQA=0` | default |
|---|---|---|
| W4A16 | 93.36, 85.66 | **99.67, 99.34** |
| `MLXCEL_NVFP4_W4A4_MLP=1` | 102.69, 102.96 | **110.18, 110.44** |

The arithmetic is the same online softmax in fp32 with a different summation order. `single_query_decode_sdpa_matches_grouped_reference` checks four shapes (GQA 1, 2 and 8, head dim 256 and 512, a KV view into a larger cache, a key count that does not divide into the slices) against the materializing reference within 1% of the peak output, and fails when the combine drops one slice. A decode-width trace (`MLXCEL_TRACE_BATCH_ROWS=1`, 512 tokens of context, 192 positions) disagrees with the old kernels on 0 of 121 decided positions, and greedy output on three chat prompts is identical for 400 tokens.

Two side findings. Split-K for the W4A4 down GEMM (CUTLASS's stream-K scheduler in split-K mode, 3 splits so 126 CTAs instead of 42) left it at 20.0 us, so that GEMM is not short of SMs; it was reverted. It needed a counter-clearing node before the GEMM, and MLX's encoder hands its pending inputs to the next node added, so the GEMM had to declare its operands again after that node or the graph ran it unordered (wrong results, sometimes a hang). Separately, every engine tried degenerates on this instruction-tuned checkpoint when given raw text without its chat template (vLLM: "when when when la la la" from the first tokens; mlxcel: repeated words after 100 to 150 tokens, the same in both attention arms), so greedy comparisons here use the chat template.

The Metal backend already has its own GQA-aware decode kernels; the ROCm overlay keeps the upstream vector kernels and could take the same change, which needs hardware to measure.

## Step 22: programmatic dependent launch (parked)

After Step 21 a sliding layer still spends about 50 of its 137 us outside weight streaming, and single-row kernels cost far more in the model than alone: a one-block RMSNorm over 5376 values takes 1.7 to 2.0 us in an isolated graph of 200 launches but 5.6 to 6.6 us in the model, where its weight and residual come from DRAM. SGLang's kernels use programmatic dependent launch (PDL): a kernel starts while its predecessor drains, loads what the graph does not write (weights) and then issues `griddepcontrol.wait` before reading activations.

The patch adds PDL to the CUDA command encoder. A launch site marks the next kernel; in a graph that kernel's edge from its kernel predecessor becomes programmatic (`cudaGraphKernelNodePortProgrammatic`), and outside graphs it gets the stream-serialization attribute. Marked: the direct bf16 GEMV (weight rows loaded before the wait when the graph does not produce the matrix), the Gemma norm kernels (weights first, inputs declared through a source tag that `custom_kernel.cpp` checks against the graph), the decode SDPA split and combine, the NVFP4 activation quantization and the W4A4 CUTLASS GEMMs (`CUTLASS_ENABLE_GDC_FOR_SM100`).

| pp512/tg256, warmup 200 | `MLXCEL_CUDA_PDL=0` | PDL |
|---|---|---|
| W16 decode | 98.31, 98.58 | 100.31, 101.04 |
| W4A4 decode | 108.54, 109.49 | 108.79, 108.05 |
| pp2048 prefill | 7569, 7616 | 7569, 7604 |

Greedy output was wrong with PDL on: the first chat answer turned to `<pad>` within 20 tokens. Without CUDA graphs (stream attribute) it was correct. Bisecting by launch site with a bitmask: the GEMV alone and the combine alone were correct, the SDPA split alone (three predecessors: RoPE of q and the two cache copies) was wrong, and so were the norms alone. Limiting programmatic edges to nodes with a single kernel dependency fixed the split but not the norms, and under W4A4 the GEMV and combine together were wrong again. Each kernel was checked in SASS to issue `ACQBULK` before its first load; turning off the graph-exec update, moving the norms' wait ahead of the weight loads and removing their trigger all left the output wrong. Standalone graphs with the same edge shapes (a programmatic edge plus full edges from a slower branch, an 8192-block primary that triggers at its start) ordered correctly every time, so the hazard is in how this graph's nodes rely on each other beyond their declared edges, and it was not found.

With at most 2.5% on W16 decode and nothing on W4A4, the patch is parked (`src/lib/mlxcelverse/parked/cuda-pdl-graph-edges.patch`, with its site bitmask and two temporary debug switches) rather than merged. Fusing the single-row kernels removes the same latency without depending on PDL, which is the next step.

## Step 23: scalars out of managed memory (default)

The single-row norms cost 5.6 to 6.6 us in the model against 2 us alone, and Step 22's isolation pointed at what they read rather than how they were scheduled. The MLX CUDA allocator puts every buffer of eight bytes or less in a scalar pool of managed memory, and leaves host-created buffers under 16 KB in unified memory. On a discrete GPU a kernel read of such a buffer is a PCIe round trip: a graph of 200 one-warp kernels that each read two floats took 1.39 us per kernel from device memory and 3.36 to 3.46 us from the managed pool (B200, PCIe 5).

Three things in the decode chain read managed scalars every step: the fused Gemma norms read `eps` and the row count from one-element arrays built per call (two dependent round trips per norm, two norms per layer), the post-feed-forward norm reads `layer_scalar`, and the opt-in W4A4 MLP reads its static input scales in the quantization kernels and its GEMM alphas in the CUTLASS epilogue.

- The norm kernels take `eps` as a template argument (its float bits) and the row count from `h`'s shape, so they read no scalar arrays.
- `mlxcel_core::utils::device_resident_scalar` makes a one-element array that a kernel reads through a pointer live in device memory: it computes the value broadcast to eight elements on the GPU (a GPU allocation of that size is a device buffer) and returns a view of the first element with the original shape and dtype, unchanged bit for bit. Gemma 4 uses it for `layer_scalar` and the W4A4 scales and alphas, and every NVFP4 checkpoint's `global_scale` sidecar now loads through it.

| pp512/tg256, graphs on, warmup 200 | Before (Step 22 runs with `MLXCEL_CUDA_PDL=0`) | Norm eps and rows | Plus device scalars |
|---|---|---|---|
| W16 decode | 98.31, 98.58, 99.99 | 102.23, 101.34 | 101.27, 101.74 |
| W4A4 decode (`MLXCEL_NVFP4_W4A4_MLP=1`) | 108.54, 109.49 | 111.57, 111.23 | **117.09, 115.46** |

W16 gained from the norms only; its NVFP4 GEMV folds `global_scale` into its own scales, so moving that sidecar changed nothing there. Greedy chat output is byte-identical to the build before the change in both modes, and `device_scalar_tests` checks value, dtype and shape for f32, bf16 and f16 scalars of rank 0 to 2.

Two allocator-level versions were slower and were not kept. Moving every host-created buffer above eight bytes to device memory (instead of from 16 KB) brought W16 decode from 100.0 to 76.6 tok/s, because the move synchronizes the encoder and small host arrays are created every step. Allocating every kernel-written scalar in device memory instead of the pool brought W16 from 101.3 to 72.6 and W4A4 from 111.2 to 80.9: per-step scalars the host reads (sampled tokens) then need a synchronizing move to unified memory. The fix therefore stays at the arrays that are known to be read by kernels and never by the host.

Running the scoped Gemma 4 tests for this step found a regression from Step 21: `full_head_verify_rows_are_byte_equal_to_decode_queries` failed with `MLXCEL_SDPA_DECODE_GQA=1` and passed with `=0`. Speculative verify scores each draft row as one query with an array mask, and a masked query still took the materializing fallback while unmasked decode took the new split kernel, so the two summed in different orders (bf16 outputs differed in the last bit). The decode kernel now takes an additive mask in the query dtype, with broadcast dimensions read at stride 0; a zero entry leaves the score unchanged, so verify rows and decode rows go through the same arithmetic again. A masked query with a window is not routed there (the mask would need the same slice as the keys), and the head-dim-512 route is limited to bf16 and f16 queries, since an f32 query was accepted by the dispatch and then rejected by the kernel. All 316 Gemma 4 unit tests pass.

The Metal backend has unified memory and does not have this cost; the helper still runs there (one eight-element multiply per scalar at load). ROCm builds share the CUDA allocator and would see the same PCIe reads on a discrete card, unmeasured.

## Step 24: the next layer's input norm in the post-feed-forward kernel (default)

Each dense layer ended with the fused post-feed-forward kernel (`gemma_norm_add_scale`, Step 13) writing `h`, and the next layer began with `input_layernorm(h)`, a separate `rms_norm_small` launch that read the row back (about 6 us in the decode chain). `gemma_norm_add_scale_norm` does both: it writes `h` and, from the same registers, the next layer's input norm of `h`. The layer loop in `Gemma4Model` hands each layer its successor's `input_layernorm` and passes the result on; the next layer uses it instead of its own norm. It is not used across the per-row verify path, at the layer that may trim the KV-shared tail (its input changes shape there), or where the unfused path runs (MoE layers, the per-layer input gate, the sub-op timer, the probe). `MLXCEL_GEMMA_FUSED_NEXT_NORM=0` turns it off.

The first version changed greedy output from the first token. Unit tests on random rows passed (at least 99% of elements bit-identical), and in the model the fused norm matched `input_layernorm` at every decode layer but one, and differed in the last bit at two layers of a 20-token prefill. A decode-width trace disagreed with the off arm on 3 of 122 decided positions. The reason was the sum of squares: these kernels summed over 672 one-vector lanes with an xor-shuffle tree, while MLX's `rms_norm_small` sums the same row over 128 lanes of six vectors each, then with `cg::reduce`. Two equal inputs could therefore get normalizers one ulp apart, and with this fusion that difference reaches the next layer's attention input instead of staying inside one layer.

All three Gemma norm kernels now reproduce MLX's order. The launch shape is chosen as MLX's `dispatch_num_chunks` chooses it (128 lanes of six vectors at 5376, bf16). Each of those lanes adds its squares in MLX's sequence, reading from shared memory, followed by MLX's two-stage `cg::reduce`. Every vector still has its own thread for the loads; running the 128-lane shape directly cost 7% of decode (W16 88 to 96 tok/s). The unit tests now require every element to be bit-identical to the separate ops (bf16 and f16, 1 to 512 rows, widths 1024 to 8192). In the model the fused norm equals `input_layernorm` at every layer in both modes, the decode-width trace agrees with the off arm at all 192 positions, and W16 greedy output is unchanged from before Step 23.

| pp512/tg256, graphs on, warmup 200 | Off (`MLXCEL_GEMMA_FUSED_NEXT_NORM=0`) | On, exact |
|---|---|---|
| W16 decode | 100.89, 102.49 | **104.17, 104.44** |
| W4A4 decode (`MLXCEL_NVFP4_W4A4_MLP=1`) | 110.92, 114.32 (inexact build) | **117.17, 118.16** |

The inexact first version ran at 105.2 (W16) and 119.2 to 121.4 (W4A4); the exact order costs about 1%. W4A4 greedy output now differs from the Step 23 baseline. W4A4 is the mode that runs the fused norms on the prefill rows its quantization kernels see. The exact kernels make every fused norm equal the separate op, so this is the earlier kernels' rounding being removed, not a new difference: with the exact kernels, W4A4 output with fused norms equals the output with `MLXCEL_GEMMA_FUSED_NORMS=0`.

The kernels are CUDA-only. Metal has its own `rms_norm` and none of these fusions, and ROCm would need the same `cg::reduce` order checked against its own `rms_norm` before reusing them.

## Step 25: small checkpoint weights in device memory (no gain)

Step 23 found that a kernel reading an array from MLX's managed scalar pool pays about 2 us more than one reading device memory. The same allocator also keeps every host-created array under 16 KB in unified memory, which covers every norm weight of this model (5376 or 256 values). `device_resident` (the Step 23 helper, generalized from one element to any small array; it copies through a GPU op so the result is allocated as a GPU output) was applied at load to every checkpoint weight under 16 KB, behind a temporary switch.

| pp512/tg256, graphs on, warmup 200 | Small weights as loaded | Small weights in device memory |
|---|---|---|
| W16 decode | 104.03, 96.31 | 103.84, 104.05 |
| W4A4 decode | 117.87, 117.93 | 117.81, 118.75 |

Greedy output is unchanged and the arms are inside run-to-run noise. Unified memory that is only read stays resident on the GPU after the first touch, so only the managed scalar pool costs time. The load-time hook was removed; the generalized `device_resident` stays, with tests for one-element, small and large arrays of each dtype (`utils_device_scalar_tests.rs`).

## Step 26: deterministic split-K for the W4A4 down GEMM (parked, third attempt)

The down projection runs on 42 of 148 SMs, so split-K was tried again, this time with CUTLASS's stream-K scheduler in deterministic split-K mode (each split adds its partial in K order) behind `MLXCEL_NVFP4_W4A4_SPLITK=N`. This repeats Steps 17 and 21, which were found in this report only after the measurement; the result is the same.

| W4A4 decode, pp512/tg256 | Splits 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| tok/s | 117.88 | 116.10 | 115.15 | 114.14 |

At 3 splits the GEMM takes 20.0 us on 126 CTAs (19.5 us on 42 without split-K) and the workspace-clearing kernel adds 1.6 us per launch. Greedy output changes with any split count, as expected for a different summation order. The down GEMM is not short of SMs; its gap to SGLang's 14.9 us has to come from the kernel itself (FlashInfer's persistent CuTe DSL GEMM). The change is kept as `parked/cuda-w4a4-split-k.patch` so it is not tried a fourth time.

## Step 27: L2 prefetch of the output projection (parked)

At decode, the attention core and its prologue (about 15 us per layer) barely read HBM, while the output projection that follows starts cold. A CUDA kernel issuing `cp.async.bulk.prefetch.L2` over `o_proj`'s weight plane was launched once `q_proj`'s output existed and tied to the projection's output with `mlx::core::depends`, behind `MLXCEL_L2_PREFETCH=1`. Greedy output is unchanged (prefetches are hints).

| pp512/tg256, graphs on, warmup 200 | Off | On |
|---|---|---|
| W16 decode | 103.87 | 103.35 |
| W4A4 decode | 118.68 | 115.07 |

The prefetch runs while the k and v GEMVs are still streaming, so it competes with them for HBM, and in W16 the bf16 plane is 88 MB of the 126 MB L2. Launching it later (after the attention core) would leave too little time for 88 MB at about 5 TB/s. Parked as `parked/cuda-l2-weight-prefetch.patch`; the kernel and the `depends` tie are reusable for a smaller plane.

## Step 28: the W4A4 GEMMs on SM pairs (default under W4A4)

The W4A4 GEMMs were timed alone, chained 40 deep so they run back to back, at the real shapes and with K or the row count cut down:

| W4A4 GEMM (1SM, 128x64x256 tile) | CTAs | us |
|---|---|---|
| down, K = 512 | 42 | 3.3 |
| down, K = 2048 | 42 | 4.4 |
| down, K = 21504 | 42 | 19.1 |
| gate+up, 512 rows | 8 | 6.0 |
| gate+up, 43008 rows | 336 | 26.2 |

The down projection grows linearly with K at about 82 GB/s per CTA over a fixed 2.8 us, so 42 CTAs reach 3.4 TB/s: it is limited by how many bytes each CTA keeps in flight, not by the HBM. This conflicts with Step 26, where splitting K over 126 CTAs left it at 20 us; that was not resolved here. The bytes in flight are set by the pipeline stages, and each stage carries a 64-column activation tile (64 is the smallest N CUTLASS accepts for block-scaled MMA; 16 and 32 fail its static assertions) of which one column is used at decode.

CUTLASS's 2SM kernel (`KernelTmaWarpSpecialized2SmNvf4Sm100`, 256x64x256 tile on a 2x1 cluster) splits each 256-row tile over an SM pair, so each SM holds half the activation tile and fits more stages. The down projection still runs on 42 SMs (21 pairs).

| W4A4 GEMM | 1SM | 2SM |
|---|---|---|
| gate+up (43008 x 5376) | 26.2 us | **22.7 us** |
| down (5376 x 21504) | 19.1 us | **17.6 us** |

| W4A4 decode, pp512/tg256, graphs on, warmup 200 | 1SM | 2SM |
|---|---|---|
| tok/s | 117.74, 117.79 | **121.16, 121.50** |

Greedy output is identical and the logit trace agrees at every position (each output is still one MMA chain along K). It is the default for W4A4 GEMMs whose row count is a multiple of 256; `MLXCEL_NVFP4_W4A4_2SM=0` restores the 1SM kernel. Prefill is unchanged (pp512 4682 against 4668 tok/s). Apple Silicon and ROCm have no counterpart; the 2SM UMMA is specific to sm_100.

## Step 29: a direct NVFP4 GEMV for the W16 path (parked)

The W16 path's NVFP4 GEMV (`fp_qmv_tc_single`) runs the down projection at 2.3 TB/s (25.6 us), while the bf16 `gemv_direct` reaches 5.6 TB/s on `o_proj`. `fp4_gemv_direct` applies `gemv_direct`'s layout to NVFP4: two rows per CTA, every 16-byte weight slice and its two scale bytes loaded before use, no shared-memory staging of x, dequantization with `cvt.rn.f16x2.e2m1x2` and fp32 FMAs per scale group (`MLXCEL_FP4_GEMV_DIRECT=1`).

| W16 path | `fp_qmv_tc_single` | `fp4_gemv_direct` |
|---|---|---|
| gate or up (21504 x 5376) | 25.3 us | 26.0 us |
| down (5376 x 21504) | 25.6 us | 22.8 us |
| decode tok/s | 104.07 | 99.75 |

A 16-byte FP4 slice is 32 values, four times a bf16 slice, and dequantizing and multiplying them on CUDA cores costs about 100 instructions per slice, so the kernel is issue-bound before it is bandwidth-bound. Greedy text changes wording after the first paragraph (different rounding). Parked as `parked/cuda-fp4-gemv-direct.patch`; a faster W16 GEMV needs the tensor cores, as `fp_qmv_tc_single` uses them, with its weight loads pipelined across iterations.

## Step 30: 32-byte weight loads in the bf16 GEMV (default on sm_100)

FlashInfer's `DirectDenseGemmKernel`, which SGLang runs for the attention projections, differs from `gemv_direct` (Step 18) mainly in its cache hints (streaming loads for the weight) and a 64-register cap. A standalone graph of 60 launches over six weight copies (cold L2) measured those and Blackwell's 32-byte vector load (`ld.global.v8.u32`):

| `o_proj` 5376 x 8192, bf16 | us | TB/s |
|---|---|---|
| `gemv_direct` (16-byte, 256 threads x 4, two rows) | 15.82 | 5.57 |
| same with `ld.global.cs` | 15.85 | 5.56 |
| same with `L2::256B` prefetch | 15.96 | 5.52 |
| 32-byte slices, 256 threads x 2 | 14.70 | 5.99 |
| 32-byte slices, 128 threads x 4 | **14.41** | **6.11** |

| Shape | 16-byte | 32-byte, best layout |
|---|---|---|
| q, sliding (8192 x 5376) | 14.44 us | 14.92 us |
| k or v (4096 x 5376) | 8.16 us | 8.79 us |
| o, full (5376 x 16384) | 28.72 us | 26.37 us |
| q, full (16384 x 5376) | 27.13 us | 27.35 us |

At K = 5376 a row is 336 32-byte slices, which no warp-multiple block size divides, and the guarded layouts lose; the 16-byte kernel already reaches 6.1 to 6.5 TB/s there. `gemv_direct32` therefore takes only K = 128 x 16 x (4 to 8) with two rows per CTA, on compute capability 10.x (`MLXCEL_GEMV_DIRECT32=0` turns it off).

| pp512/tg256, graphs on, warmup 200 | Off | On |
|---|---|---|
| W4A4 decode | 122.18, 122.18 | **123.23, 123.26** |
| W16 decode | 104.07 | 104.41 |

The summation order differs, so greedy output changes after the first sentence. Against an fp64 reference on random weights, both kernels have the same maximum error (7.6e-7 and 7.8e-7 at outputs up to 6.6), and their bf16 outputs agree on all 5376 rows. The decode-width trace disagrees with the 16-byte kernel on 2 of 123 decided positions (gap up to 8.9), the same size as Step 24's last-bit normalizer differences (3 of 122); this model amplifies one-ulp changes. `bf16_vector_matmul_matches_f32_reference_across_gemv_layouts` now also covers the 32-byte kernel at K = 8192 and 16384. The change is in MLX's generic GEMV, so every model with K in that range takes it on sm_100.

## Step 31: deeper W4A4 pipelines and an L2 prefetch of the down weights (no gain)

CUTLASS's stage counts for these GEMMs are 7 (1SM, 128x64x256), 8 (2SM, 256x64x256) and 17 (2SM with a 128-wide K tile, half-size stages); every variant fills the 227 KB of shared memory and keeps about the same weight bytes in flight per SM (112 to 136 KB), so the tile K does not raise the per-CTA rate. Prefetching the down projection's 58 MB plane into L2 from inside the W4A4 MLP primitive (a `cp.async.bulk.prefetch.L2` kernel node, as in Step 27) was tried at two points:

| W4A4 decode, pp512/tg256 | tok/s |
|---|---|
| no prefetch | 122.86, 122.77 |
| prefetch after gate+up (alongside the down quantization) | 121.43, 121.22 |
| prefetch alongside gate+up | 119.34, 119.83 |

Both lose: the copy competes with gate+up for HBM, and starting it after gate+up leaves the GEMM's own loads queued behind it. Reverted.

## Step 32: rolling TMA L2 prefetch in the W4A4 mainloop (parked)

FlashInfer's CuTe DSL block-scaled GEMM (`dense_blockscaled_gemm_sm100.py`, `use_prefetch`) and CUTLASS's own SM103 mainloop issue a TMA L2 prefetch (`cp.async.bulk.prefetch.tensor`) for the k-tile `prefetch_dist` steps ahead of each shared-memory load, which raises the bytes a CTA has in flight past what its stages hold. `W4A4PrefetchMainloop` subclasses CUTLASS's SM100 block-scaled collective and overrides only `load` to do the same for the weight operand and its scale factors.

| W4A4 decode, pp512/tg256 | Distance 0 | 4 | 8 | 16 |
|---|---|---|---|---|
| prefetch in both GEMMs | 122.85, 124.01 | 109.75 | 108.79, 109.08 | 112.18, 112.09 |
| prefetch in the down GEMM only | 125.02 | 108.82 | 110.48 | 111.43 |

Greedy output is unchanged (prefetches are hints), but every distance costs 10 to 13%, even on the 42-CTA down projection alone, which loses about 13 us a layer. The cause was not isolated (no performance counters on this host); the prefetches may serialize with the loads in the TMA unit or address the 2SM tile wrongly. Parked as `parked/cuda-w4a4-tma-l2-prefetch.patch`.

## Step 33: a row-wide bf16 GEMV, the norm kernel's cost, and gaps between kernels (no gain)

`gemv_wide` gives each thread one 16-byte slice of a row, makes the block as wide as the row (K / 8 threads, up to 1024) and puts four rows in a CTA. A standalone graph benchmark with a cold L2 favors it at most of this model's shapes (16384 x 5376 in 25.6 against 27.2 us, 8192 x 5376 in 14.0 against 14.4, 2048 x 5376 in 4.9 against 5.8, 5376 x 8192 in 14.2 against 15.8), and in the model nsys shows the shorter kernels (sliding-layer q 19.0 to 14.6 us, k and v 16.2 to 9.4 us). Decode does not move: W4A4 123.83 and 122.52 tok/s with it, 124.43 and 122.70 without, and 122.97 and 122.71 with the fused q/k/v weight. q, k and v already run concurrently on three streams and share the bandwidth, so a faster kernel in isolation finishes the three no sooner. Parked as `parked/cuda-gemv-wide.patch`.

The JIT'd post-feed-forward norm kernel (Step 24) was also compiled with nvcc from the source NVRTC saw: 4.77 us in a chained graph, the same as in the model, so NVRTC's code generation is not the cost. Removing the scale load saves 0.13 us, the bounds-checked vector loads 0.29 us and the first store 0.08 us; the rest is the two exact reductions (Step 24 measured 3.29 us for two reductions on their own).

Finally, the graph-node trace puts the gaps shorter than 5 us between kernels at about 118 us per token (1.5%). The token is kernel time, not launch gaps, so fewer kernels only help where the fused kernel is shorter than the pieces.

## Step 34: 8-wide activation tiles for the W4A4 decode GEMMs (default under W4A4)

FlashInfer's CuTe DSL kernels, timed directly at this model's shapes (one activation row, cold weights, CUDA graph of 60 launches), show where the down projection's gap comes from:

| FlashInfer tactic (swap_ab, 1x1 cluster unless noted) | down 5376 x 21504 | gate+up 43008 x 5376 |
|---|---|---|
| 128 x 8 tile (its default for M = 1) | 14.9 us | 22.1 us |
| 128 x 16 | 15.6 to 15.7 us | 22.1 us |
| 128 x 32 | 16.8 us | 23.0 us |
| 128 x 64 | 19.0 us | 27.6 us |
| 256 x 64, 2x1 cluster | 17.9 us | 23.9 us |
| 128 x 8 with its rolling TMA prefetch | 19.0 us | 25.1 us |
| 128 x 8, split-K over a 1x1x2 cluster (DSMEM reduction) | 13.3 us | n/a |

Its 64-wide tiles take what mlxcel's CUTLASS kernels take (1SM 19.1, 2SM 17.6 us), so the difference is the tile width on the activation side, not the kernel. A decode step has one activation row, and a 64-wide tile spends a third of each pipeline stage on zero-filled activation rows and their scales; an 8-wide stage is almost all weight, which fits 10 stages instead of 7. The table also settles Step 32: prefetch is off in FlashInfer's default tactic and costs it the same 25% it cost here.

CUTLASS v4.4.2 rejects block-scaled N tiles below 64 (`sm100_common.inl`, `sm100_blockscaled_mma_warpspecialized.hpp`), though the tcgen05 MMA takes N = 8. Whole-file overlays of the two headers (`overlays/cuda/cutlass/include`, first on the mlx target's include path) accept 8 and 16: the scale-factor TMA tensor repeats each 128-row block across the tiles it holds through a zero stride, as upstream already does for 64. The TMEM scale address is not shifted per tile, so `mlxcel_nvfp4_w4a4_gemm` only takes the narrow tiles when the rows fit in the first one (8-wide up to 8 rows, 16-wide up to 16, the 64-wide kernels above that, so prefill is unchanged). `MLXCEL_NVFP4_W4A4_NARROW=0` restores the 64-wide tiles.

| W4A4 decode, pp512/tg256 | 64-wide (2SM) | 8-wide | 16-wide | 16-wide 2SM |
|---|---|---|---|---|
| tok/s | 124.88, 123.03, 122.55, 122.58 | 125.81, 125.50, 125.25, 126.11, 123.98 | 125.51, 125.45 | 125.20, 124.10 |
| down GEMM (nsys) | 17.6 to 18.2 us | 15.9 us | | |
| gate+up GEMM (nsys) | 22.7 to 23.5 us | 23.2 us | | |

Greedy output and the logit trace are identical (0 of 192 positions differ, 0 of 131 decided): the tile width does not change the K order. `nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` checks that a row comes out bit for bit the same through the 8-, 16- and 64-wide tiles, and fails when the 8-wide tile is allowed past its first tile. The W16 default is unaffected (104.03 tok/s).

Split-K on top of the 8-wide tile (CUTLASS stream-K in deterministic split-K mode, 2 to 4 splits) was tried once more, since FlashInfer's split-K kernel is the fastest row in the table: the GEMM runs on 84 CTAs and still takes 15.9 us, the workspace-clearing kernel adds its node, and decode falls to 120.2, 119.0 and 118.9 tok/s. FlashInfer's split-K reduces through distributed shared memory inside a cluster, with no workspace or second kernel; CUTLASS's stream-K scheduler is not that kernel. Apple Silicon and ROCm have no counterpart (the tcgen05 block-scaled MMA is sm_100).

## Step 35: one row per CTA and sm_100's mixed-precision FMA in the bf16 GEMV (default on sm_100)

FlashInfer's direct bf16 GEMM, timed in the same cold-L2 graph benchmark, runs 4 to 7% ahead of mlxcel's port of it at every attention shape (5376 x 8192 in 13.67 against 14.4 us, 8192 x 5376 in 13.68 against 14.45, 4096 x 5376 in 7.62 against 8.17, 5376 x 16384 in 25.23 against 26.4), and at the same layout (256 threads, four slices, one row) mlxcel's kernel takes 16.1 us to its 13.7. The cache hint is not it (`ld.global.cs`, `.nc.L1::no_allocate`, `.lu` and `__ldg` all within 0.3 us). Its SASS is: the products are `FHFMA.BF16`, sm_100's mixed-precision FMA (PTX `fma.rn.f32.bf16`), one instruction per product, where converting both bf16 operands and an FFMA take about three (mlxcel's kernel compiled to 357 SHF, 284 PRMT and 217 IMAD around 328 FFMA). The product of two 16-bit floats is exact in fp32 and the add rounds once, so the result is bit for bit the converted FFMA's.

`dot8` now uses `fma.rn.f32.bf16` (and `.f16`) on sm_100, which changes no output of the existing layouts. With the products cheap, the layout that wins also changes: one output row per CTA with three or four 16-byte slices per thread (`pick_row_layout`), against the two-row layouts and `gemv_direct32`, all with the FMA:

| Shape (rows x K), cold L2 | two rows per CTA (Step 18/30) | one row, 3 or 4 slices |
|---|---|---|
| 8192 x 5376 (q) | 14.32 us (96 x 7) | 13.41 us (224 x 3) |
| 4096 x 5376 (k, v) | 8.11 us | 7.41 us |
| 2048 x 5376 (full-layer k) | 5.53 us | 4.48 us |
| 16384 x 5376 (full-layer q) | 26.83 us | 25.10 us |
| 5376 x 8192 (o) | 14.21 us (`gemv_direct32`) | 13.48 us (256 x 4) |
| 5376 x 16384 (full-layer o) | 25.96 us (`gemv_direct32`) | 25.32 us (512 x 4) |
| 4096 x 4096, 14336 x 4096, 4096 x 14336, 8192 x 2048 | 6.57, 18.20, 19.32, 6.38 us | 6.00, 17.44, 17.72, 6.07 us |

Without the FMA the one-row layout is the slower one (16.1 against 15.8 us at 5376 x 8192), so it is used only on compute capability 10 and later; `MLXCEL_GEMV_ROW_CTA=0` restores the previous layouts.

| Decode, pp512/tg256 | `MLXCEL_GEMV_ROW_CTA=0` | default |
|---|---|---|
| W16 | 105.15, 105.31 | 106.16, 106.12 |
| W4A4 | 125.71, 125.31 | 125.63, 126.72 |
| MTP with the bf16 assistant drafter (`MLXCEL_MTP_ALLOW_INEXACT=1`, 240 tokens) | 83.21, 82.20 | 84.66, 84.16 |

The model gains less than the table: q, k and v run concurrently and share the bandwidth (Step 33), so only o_proj's 0.7 to 1 us is on the critical path. The summation order changes with the slice split: on the W16 path the logit trace disagrees at 2 of 125 decided positions (1.6%, five of nine disagreements at rank 2), the size Step 30 accepted for 32-byte loads; on the W4A4 path, whose activation quantization amplifies the difference and whose README trace is already at a perplexity near 4e5, 20 of 131. Greedy text changes wording after the first paragraph. Llama 3.2 3B and Qwen3 0.6B (4-bit) produce the same greedy text with and without it, and MTP acceptance with the drafter is unchanged (79 of 123). `bf16_vector_matmul_matches_f32_reference_across_gemv_layouts` now covers K = 4096 and 14336 and f16, and fails when the f16 FMA pairs the wrong halves. Apple Silicon and ROCm have no counterpart; the instruction is sm_100's.

## Step 36: the W4A4 input quantization inside the post-attention norm kernel (parked)

vLLM runs the residual add, the RMSNorm and the FP4 activation quantization as one kernel (`triton_red_fused_add_rms_norm_scaled_fp4_quant`, Step 12). The same here: `gemma_norm_add_norm_fp4` adds the NVFP4 quantization of `normed` to the add_norm kernel (Step 13), with `mlxcel_nvfp4_quant_static`'s arithmetic through inline PTX (`cvt.rn.satfinite.e4m3x2.f32` for the block scale, `cvt.rn.satfinite.e2m1x2.f32` for the values; NVRTC compiles for `sm_100a`), each 16-value group split across two threads and joined with one shuffle, scales written straight into the tiled layout. `mlxcel_nvfp4_w4a4_gelu_mlp_prequantized` takes the packed input and skips its own quantization.

It is bit-identical: the W4A4 logit trace is byte for byte the same with and without it, and a unit test (rows 1, 5 and 21, bf16 and f16) gets the same MLP output from the fused quantization as from the MLP's own. It is slower:

| W4A4 decode, pp512/tg256 | separate quantization | fused |
|---|---|---|
| tok/s | 126.84, 126.40 | 125.24, 125.39 |
| norm kernel (nsys) | 5.2 us | 6.2 us |
| quantization launch | 1.7 us (42 CTAs) | none |

The norm kernel is one CTA per row, so at decode the scale conversion, the value conversion and the scattered scale writes run on one SM after the second reduction, on the critical path; the separate launch did the same work across 42 CTAs. The net saving per layer, 0.7 us in kernel time, does not show, and decode loses 1%. Parked as `parked/gemma4-w4a4-norm-fp4-quant.patch`; it becomes worth retrying with a norm that spans more than one CTA (a cluster sharing the reduction) or once a separate launch costs nothing (PDL).

## Step 37: main's paged decode path (#3668) and a paged split-KV decode kernel

Merging main brought the server refactoring epic (#3671), and with it #3668's default: Gemma 4 on CUDA keeps its sliding layers in the paged pool (`MLXCEL_PAGED_SLIDING`), so `mlxcel generate`, `mlxcel-bench-decode` and the server all decode through the paged pool and the paged v2 attention kernels. The compute path is shared, so the regression showed in the CLI as well: W4A4 decode fell from 126.3 to 75 tok/s. Three causes, fixed in this order:

1. The raw-completion engine (`DirectEngine`) refused the lookahead pipeline for Gemma 4. `Engine::can_unwind_lookahead` asks a model-owned family to rewind its own state, and Gemma 4's scheduler-owned layer state does not claim that, although every layer is pool-backed and the pool trim undoes a speculative append exactly. The scheduler already accepted this case for pipelined decode-graph ticks (`pool_layer_state_unwinds`); the engine now applies the same rule. Without it the host waited for each token before building the next forward (126 to 79 tok/s with the dense ring forced on the same path).
2. Each paged step built its page-table arrays from host data, which MLX's CUDA allocator places in managed memory. `DirectEngine` now opens a step-input scope (`MLXCEL_STEP_INPUTS`, #3667) around each submitted step, as the scheduler does, so those arrays are staged into one device buffer.
3. The paged v2 kernels cost 17 us (partial) plus 6.5 us (merge) per sliding layer, against 5.5 plus 3.2 us for the dense ring's split `sdpa_vector`. `paged_decode_split.cpp` adds a paged counterpart of the dense split pair for head dims 256 and 512: each CTA takes a group of query heads that share a KV head (up to four) and a slice of the visible tokens, reads the slice's page rows into shared memory once, streams K and V in 16-byte vectors with two keys in flight, and a combine pass writes the output in the query's dtype. The FP8 E4M3 pool has its own kernel name (a JIT cache key per dtype). `MLXCEL_PAGED_DECODE_SPLIT=0` restores v2.

| Per sliding layer (nsys, W4A4) | partial or split | merge or combine |
|---|---|---|
| dense ring, `mlxcel_sdpa_decode_split` | 5.5 us | 3.2 us |
| paged v2 | 17.0 us | 6.5 us |
| paged split, page rows read through global memory | 10.2 us | 3.6 us |
| paged split, page rows in shared memory | 6.4 us | 3.5 us |

The full-attention layers (head dim 512) went from 24.4 plus 6.5 us to 11.9 plus 6.4 us. In a standalone benchmark with the L2 flushed before each launch, the split kernel takes 8.8 us (D 256) and 14.4 us (D 512) at 80 tokens and 12.8 and 20.5 us at 689.

| pp512/tg256, tok/s | paged (default) | dense ring (`MLXCEL_PAGED_SLIDING=0`) |
|---|---|---|
| W4A16 | 108.41, 108.50 | 109.84 |
| W4A4 MLP | 115.60, 116.10, 116.32 | 126.48, 127.48, 127.52 |
| W4A4 prefill | 4072 to 4098 | 4684 to 4694 |

Server, `serving_compare.py` 512x128 with the default FP8 paged pool and W4A4: TPOT at one request 13.50 ms with v2 and 12.89 ms with the split kernel, TTFT 144.0 to 122.9 ms; at eight requests both give 254.4 output tok/s (27.3 against 27.5 ms TPOT).

Logit trace (`MLXCEL_TRACE_BATCH_ROWS=1`), dense ring as the reference: on README.md (192 positions) the split kernel disagrees at 2 of 124 decided positions (largest gap 8.125) and v2 at 0; on docs/architecture.md (256 positions) both disagree at 1 of 168 (gaps 5.375 and 2.625), with perplexity 4.1% lower and 0.15% higher than the reference. To tell a kernel bug from rounding, a diagnostic run launched both kernels at every paged call of the README trace (11136 calls) and compared them: the largest difference was 0.0625 on outputs of magnitude about 21, half a bf16 step there (v2 returns f32, the split kernel bf16), median 0.027. That run's trace is identical to the split run's, so the two README positions come from that rounding, carried through the following layers. A unit test (`paged_decode_split_matches_the_gathered_window`, bf16 and FP8 pools, GQA groups of 2 and 8, unaligned sliding starts, lengths across page boundaries) gives RMS 4.8e-4 to 4.9e-4 against the gathered window and fails when the page row lookup is broken.

The W4A4 gap that remains is not kernel time: nsys gives 7.81 ms of GPU work per token paged and 7.64 ms dense, while the walls without the profiler are 8.65 and 7.91 ms. Both arms rebuild their MLX CUDA graphs each step (about 330 `cudaGraphAddKernelNode` calls per token), and the paged step splits into 5.1 graphs per token against 4.1, so the host falls behind the GPU on the paged path. The engine's decode-graph replay (#3668), which launches a whole captured step at once, is used only by the server's scheduler; bringing it to the raw-completion engine is the next step.

Two attempts on the v2 kernel changed nothing: vector loads with two keys in flight in its CUDA port (bit-identical, parked as `src/lib/mlxcelverse/parked/cuda-paged-v2-vector-loads.patch`), and passing the page-table scalars as template arguments instead of reading them from managed memory. In the standalone benchmark neither more loads in flight nor removing the page indirection moved the v2 partial kernel either, which is why the replacement is a different decomposition rather than a tuned v2.

## Step 38: decode-graph replay in the raw-completion engine, and why the first replay was slower

Step 37 left the W4A4 gap on the host: every paged decode step rebuilt its MLX CUDA graphs (about 330 `cudaGraphAddKernelNode` per token). #3668 already answers a server decode step by launching a captured graph (`DecodeGraphs`), and #3669 pipelines it, but only the scheduler used either. `DirectEngine::decode_pipelined` (`mlxcel generate`, `mlxcel-bench-decode`, the inference session) now submits each greedy step through `Engine::submit_graph_padded` and feeds the next step its token on the device (`step_inputs::stage_i32_from_device`), the same three halves the scheduler's `graph_pipeline` has; a pipelined replay is read from its pinned readback and waited for before any teardown. `MLXCEL_DECODE_GRAPH_PIPELINE=0` keeps the eager pipeline.

Three things stood between that and a speedup:

1. `MlxcelNvfp4GeluMlp` (the W4A4 MLP primitive, Step 19) had no `is_equivalent`, and the default is `false`, so the replay check refused every W4A4 step as a parameter mismatch and evaluated it. It has no parameters and now says so.
2. With every step replayed, decode fell to 72 tok/s. nsys showed the q/k/v `rms_norm_small` kernels of each layer stretched to 150 to 225 us, together with unified-memory migrations (`copyKind` 11 and 12, cause "page fault") of about 38 pages, roughly 18 a token in each direction. Logging `cudaMallocManaged` showed the pages hold small managed allocations: the 512 and 1024-byte q/k norm weights and other arrays under 16 KB, which `cudaMallocManaged` packs several to a page. The graph reads its captured buffer of each small host-built constant (a content-keyed leaf) on every replay while the host keeps allocating and writing the next step's arrays in the same pages, so each host write pulls the page back and the graph's next read faults it in. The capture (`step_graph.cpp`) now points each such leaf at a fresh device copy for the capture and restores it afterwards; the graph keeps the copies (a capture holds every buffer it read that is not address-keyed), and the model's arrays are untouched, so the key does not change. During the capture every allocation is also a fresh device buffer, outputs of 8 bytes or less included, which otherwise come from MLX's managed scalar pool (allocator overlay, `mlxcel_set_small_outputs_on_device`). `MLXCEL_STEP_GRAPH_DEVICE_CONSTANTS=0` captures the managed buffers.
3. Those device scalars, once freed, went into the allocator's cache, where a host scalar request took them and moved each into a new `cudaMallocManaged` allocation: 62 more such calls in the measured pass, and prefill fell from 4050 to 2000 tok/s. A device scalar is now freed instead of cached.

Two dead ends on the way: moving every checkpoint weight under 16 KB to device memory at load (Step 25's hook) left replay at 80 tok/s, because the Gemma 4 q/k norm weights the graph reads are not among the loaded weights it reaches; a preferred location (CPU or GPU) on the scalar pool gave 80 and 60 tok/s. And `array::data` moves a device buffer to unified memory (`Buffer::raw_ptr`), so the first version of the copy, which read through it, put every copy back into managed memory; the copy reads the CUDA buffers directly.

| pp512/tg256 | eager pipeline (`MLXCEL_DECODE_GRAPH_PIPELINE=0`) | replayed | dense ring |
|---|---|---|---|
| W4A4 decode, tok/s | 115.60, 115.84 | 129.46, 129.49, 129.40, 128.76 | 125.95 |
| W4A4 prefill, tok/s | 4064, 4103 | 4246, 4233 | 4654 |
| W4A16 decode, tok/s | 108.47, 108.46 | 107.14, 106.82 | 109.84 |

W4A4 decode is the fastest this model has run here, above the dense ring. W4A16 does not gain: its step is GPU-bound, and replay is about 1% slower there. With `MLXCEL_DECODE_GRAPHS=verify`, which replays and also evaluates every step and fails it on a token mismatch, 300 greedy tokens ran without a mismatch for both W4A4 and W4A16, and the text is byte-identical to replay's. It differs from the eager pipeline's text after about 40 tokens: graph steps always take the fused paged read and plan it for the page tier, a different (equally valid) structure than the eager step's.

The server did not move: TPOT at one request 12.77 ms (W4A4) and 14.69 ms (W16), at eight 254.0 and 221.6 output tok/s. `vllm bench serve` sends no temperature, so the server samples with its default and no step is a graph step; with `--client-args "--temperature 0"` it is 12.32 ms and 270.8 tok/s (25.54 ms TPOT), still far from the 7.7 ms a token the bench decodes in. The server's own per-step cost is the next thing to look at.

## Step 39: the fused next-layer norm on the paged decode path

The Step 38 profile had the GPU busy 7.43 ms of each 7.60 ms token, so the rest of the gap is kernel time. Norm kernels came to about 1.3 ms of it, and one stood out: a one-CTA `rms_norm_small` over the 5376-wide hidden state, 6.3 us, 61 times a token. Step 24 fused each layer's input norm into the previous layer's post-feed-forward kernel (`gemma_norm_add_scale_norm`), but only in the ordinary forward. The per-kernel counts showed prefill (512 rows) running the fused kernel and decode (1 row) running `gemma_norm_add_scale` plus a separate `rms_norm_small`: Gemma 4's paged decode goes through `forward_batched_decode` (`gemma4_batched.rs`, since #3671 made the paged pool the default), which never got the fusion. It now passes the next layer's input norm, and after the last layer the final norm, to `finish_layer_with_next`, and the next layer takes the normalized input from it. `MLXCEL_GEMMA_FUSED_NEXT_NORM=0` still turns it off.

| pp512/tg256, decode replayed | Step 38 | fused next norm | `MLXCEL_GEMMA_FUSED_NEXT_NORM=0` |
|---|---|---|---|
| W4A4 decode, tok/s | 129.40 | 134.30 | 129.07 |
| W4A4 prefill, tok/s | 4246 | 4170 | 4128 |
| W4A16 decode, tok/s | 106.82 | 110.34 | |

The fused norm is bit-identical: 300 greedy tokens are byte-identical with the fusion on and off, for W4A4 and W4A16, and identical to Step 38's replay.

## Step 40: the server's decode pipeline was off for every `--parallel` launch

The server replayed its decode graphs (`mlxcel_batch_decode_graph_replays_total` counted every step) but `mlxcel_batch_decode_graph_pipelined_replays_total` stayed at zero, and nsys showed each token taking 11.9 ms for 8.1 ms of kernels: every replay was synchronous. `BatchScheduler::lookahead_params_with` refused the lookahead pipeline whenever `max_kv_size` was set, and the server sets it to the per-slot context (`--ctx-size / --parallel`, 512 in the profile, 2048 in `serving_compare`) whenever slots are split. The rule dates from `--max-kv-size` trimming the window mid-decode; since #1472 the bound only trims with `--context-shift`, and without it the finish step stops the row at the bound (`ContextBound::stop_due`), which the pipeline runs on every committed token. The speculative append past the stopping token lands at position bound - 2 and is unwound like any other. The gate now refuses only a bound that trims. New test: `a_stopping_kv_bound_keeps_the_lookahead_pipeline` (pipelined and synchronous rows stop at the same token under a bound; a shifting bound stays synchronous); the 503 scheduler tests pass.

| `serving_compare`, 512x128, `--temperature 0` | before (Step 38) | pipeline under the per-slot bound |
|---|---|---|
| W4A4 TPOT c=1 | 12.32 ms | 8.58, 8.57 ms |
| W4A4 c=8 output tok/s (TPOT) | 270.8 (25.54 ms) | 200.0 (33.77 ms) once, then 314.9 (21.31 ms); 311.7 alone, 297.4 with `MLXCEL_DECODE_GRAPH_PIPELINE=0` |
| W16 TPOT c=1 | 14.69 ms (default sampling) | 10.17 ms |

The one 200.0 run did not reproduce in two reruns.

## Step 41: the FP8 split kernel decodes E4M3 in hardware, once per key

The server stores KV as FP8 (the checkpoint's `kv_cache_quant_algo`), and its split attention kernel took 13.6 us per sliding layer and 58 us per global layer against 6.3 and 11.7 us on the bench's bf16 pool, about 0.8 ms a token. It decoded each E4M3 byte with a branchy scalar function, and inside the query-head loop. It now converts each key and value vector to f32 once per key, through `cvt.rn.f16x2.e4m3x2` on sm_89 and later (two bytes per instruction; every E4M3 value is exact in f16, so the decoded values are unchanged) and the scalar decode elsewhere. Sliding layer 13.6 to 5.9 us, global layer 58 to 11.3 us; the server's GPU span fell to 7.38 ms a token. New test: `paged_decode_split_fp8_is_bit_identical_to_its_decoded_values` (an FP8 pool and a bf16 pool holding its decoded values give bit-identical attention, with keys scaled into E4M3's subnormal range).

| `serving_compare`, 512x128 | TPOT c=1 | TTFT c=1 | c=8 output tok/s | TPOT c=8 |
|---|---|---|---|---|
| W4A4, `--temperature 0` | 7.56 ms | 122.9 ms | 303.8 | 21.06 ms |
| W16, `--temperature 0` | 9.19 ms | 124.6 ms | 340.9 | 19.35 ms |
| W4A4, client default sampling | 9.93 ms | 124.8 ms | 311.2 | 21.53 ms |
| SGLang 1.0.0 (top of this report) | 6.90 ms | 67.7 ms | 921.8 | |

At one request the greedy server is within 10% of SGLang. With the client's default sampling (no temperature sent, so the server samples and no step is a graph step) it is 9.93 ms. At eight requests it is three times slower: 21 ms a step for eight rows, where SGLang's 921.8 tok/s implies about 8.7 ms.

## Step 42: W4A4 on by default for ModelOpt NVFP4 on sm_100

The ModelOpt NVFP4 export ships a static activation `input_scale` per projection, the calibration for FP4 activations, and vLLM and SGLang run these checkpoints as W4A4. `MLXCEL_NVFP4_W4A4_MLP` is now on by default on compute capability 10.x and off with `0` (`false`, `off`, `no`). Elsewhere it stays off whatever the switch says, since the CUTLASS SM100 block-scaled kernels run only on sm_100: GB10 (sm_121) has FP4 tensor cores but needs an SM120 port, and its decode is bound by 273 GB/s of memory bandwidth, where W4A4 and W4A16 read the same 4-bit weights. MXFP4 checkpoints carry no activation scale and never take this path; their counterpart would be MXFP8 activations (W4A8), a separate change.

| pp512/tg256, B200 | default | `MLXCEL_NVFP4_W4A4_MLP=0` |
|---|---|---|
| decode, tok/s | 134.56 | 110.13 |
| prefill, tok/s | 4204 | 4176 |

From this step on, measurements without `MLXCEL_NVFP4_W4A4_MLP` are W4A4 and W16 arms set it to `0`.

## Step 43: a multi-row direct GEMV for the eight-row step (parked)

At eight requests the server's step took 10.3 ms for 9.8 ms of kernels (nsys, three rounds of eight concurrent 512x128 greedy requests). The attention projections, whose weights are bf16 in this checkpoint, leave the direct GEMV at more than one row and go to cuBLAS: split-K `nvjet` GEMMs plus `splitKreduce`, about 4.1 ms a step against 2.8 ms for the same weights at one row. `gemv_direct_rows` took 2 to 8 rows on sm_100: one weight row per CTA in `pick_row_layout`'s layout, held in registers and dotted with every activation row, each row summed in the one-row kernel's order, so a batched row is bit for bit that row alone (and its test fails under cuBLAS). At eight rows it was slower: o_proj 35.9 us against cuBLAS's 16.3, the step 14.3 ms, `serving_compare` c=8 261.4 against 303.8 tok/s. Eight FMAs per weight element on the CUDA cores cap it below the tensor-core GEMM. Parked as `cuda-gemv-multi-row.patch`; two to four rows were not measured.

## Step 44: the split attention kernel scores four keys at a time

The same profile had the FP8 split attention at 26.7 us per sliding layer and 33.2 us per global layer at eight rows, against 5.9 and 11.3 at one. Each warp took two keys per iteration, and each key went through its own lane reduction, running-max update and rescale of the accumulators, a serial chain per key. More CTAs per SM (8, 16) or more keys in flight alone barely moved it (U=4: 23.2 us; eight CTAs per SM: 26.0). Now each warp loads four keys, scores them together (the four reductions interleave), and folds them into the running softmax with one max and one rescale; keys past the slice are zero-filled and weighted by exp2(-inf).

| Keys per warp iteration (nsys, server) | sliding, 8 rows | global, 8 rows | step, 8 rows | bench decode, 1 row |
|---|---|---|---|---|
| 2, per-key update (Step 41) | 26.7 us | 33.2 us | 10.28 ms | 134.57 tok/s |
| 2, block update | 22.7 us | 31.4 us | 10.06 ms | 134.57 |
| 4, block update (default) | 19.0 us | 27.1 us | 9.83 ms | 134.73 |
| 8, block update | 18.8 us | 25.5 us | 9.78 ms | 126.14 |

Eight keys cost one request 6%, so the kernel takes four. The summation order of the softmax changes. Logit trace at W4A16 (`MLXCEL_NVFP4_W4A4_MLP=0`) on docs/architecture.md, 256 positions, dense ring as the reference (the Step 37 reference trace): 0 of 168 decided positions disagree (largest gap at a disagreement 1.84), where the Step 37 kernel disagreed at 1 of 168. At the W4A4 default on README.md, the kernel before and after this change disagree at 19 of 161 decided positions: the FP4 activation quantization turns small attention differences into different quantized inputs, so W4A4 traces are far noisier than W4A16 ones for any change in front of the MLP. The paged split tests (RMS about 4.9e-4 against the gathered window) and the bit-identity test of Step 41 pass.

Server, `serving_compare` 512x128 greedy: c=1 TPOT 7.56 and 7.55 ms (unchanged), c=8 435.5 and 435.1 output tok/s, TPOT 14.28 and 14.26 ms, against 303.8 tok/s and 21.06 ms at Step 41. The step itself only went from 10.28 to 9.83 ms; Step 41's c=8 run had a median TPOT of 16.65 ms under its 21.06 mean, so slow requests inflated it, and this run's median is 14.26. What removed them is not isolated.

## Step 45: the same sampler on both servers

`vllm bench serve` sends no sampling parameters unless told to, so every earlier server comparison let each engine pick its own default. SGLang 1.0.0 defaults to `--sampling-defaults model` and served Gemma 4 with the checkpoint's `generation_config.json` (temperature 1.0, top_k 64, top_p 0.95, min_p off). mlxcel read the same three values but filled the missing min_p with llama-server's 0.05. The SGLang column of the first table was therefore sampled, while most mlxcel rows since Step 30 were greedy (`--temperature 0`). Both engines were measured again with the client naming the sampler, 512x128, 16 prompts at c=1 and 32 at c=8:

| Sampler (client) | Engine | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|---|
| greedy (`--temperature 0`) | SGLang 1.0.0 | 6.86 ms | 66.6 ms | 911.4 | 7.52 ms |
| greedy | mlxcel (Step 44) | 7.56 ms | 124.1 ms | 433.3 | 14.32 ms |
| model (`--temperature 1.0 --top-k 64 --top-p 0.95 --min-p 0`) | SGLang 1.0.0 | 6.90 ms | 68.7 ms | 883.7 | 7.58 ms |
| model | mlxcel (Step 44) | 9.90 ms | 125.2 ms | 311.9 | 21.46 ms |

SGLang pays 0.04 ms a token for sampling; mlxcel pays 2.3 ms at c=1 and 7 ms at c=8, because a sampled step takes no decode graph (the samplers draw a fresh key from MLX's key sequence every step, a new buffer each time, so the step signature never repeats) and top-k with top-p at Gemma's 262144-entry vocabulary runs the argpartition chain.

The server default now follows SGLang and vLLM: when `generation_config.json` names any of temperature, top_p, top_k or min_p, the ones it leaves out are off (top_p 1.0, top_k 0, min_p 0.0, temperature 1.0) instead of llama-server's values, and a passed flag (`--min-p` included, now tracked like the others) still wins. A checkpoint naming none of them keeps llama-server's defaults. For Gemma 4 the only change is min_p 0.05 to 0, so a request that names no sampler now samples exactly what SGLang samples. Test `model_sampler_fields_it_leaves_out_are_off_unless_a_flag_sets_them`; `--min-p` is recorded `by_design` in the b10621 manifest.

## Step 46: sampled steps replay as decode graphs

A sampled request took no decode graph: the samplers split a key off MLX's default key sequence every step, a new array at a new address, so the step's signature never repeated. nsys on four sampled 128-token requests (c=1, the model sampler) showed 2.3 ms of idle GPU between the sampler's last kernel and the next forward. Now a decode-graph step with a stochastic draw stages its key: the next word of a host splitmix64 stream (`next_sample_key`, reseeded by `random_seed`, so a seeded run repeats) goes into the step-input buffer like the token ids, and `sample_key_override` makes the Gumbel-max kernel, the rejection kernel and the stock chain's `categorical` read it instead of the default sequence. The greedy gates on `graph_step_params`, `submit_graph_padded` and the scheduler's decline are gone.

Test `a_sampled_step_replays_with_a_fresh_key_each_step` runs eight steps of each sampler (Gumbel-max, rejection, stock chain) through capture and replay and checks one capture, six replays, at least six distinct draws, and replayed tokens equal to the eager run's at the same seed; without the staged key it records five misses and one replay. On the server the profiled run replayed 389 steps (386 pipelined) after one capture.

| `serving_compare` 512x128, model sampler | TPOT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|
| Step 45 | 9.90 ms | 311.9 | 21.46 ms |
| sampled graphs | 8.08 ms | 285.6 | 22.47 ms |

## Step 47: a small-top-k sampling kernel

With the graph replaying, the draw itself was left: top-k 64 with top-p 0.95 at Gemma's 262144-entry vocabulary runs the `argpartition` chain (three sorts and two scans of the row, about 600 us of GPU time a step). The rejection kernel, which `fused_sample` routes for top-k with top-p only up to vocab 32768 (a Metal measurement), took 354 us with a temporary override: one CTA per row walking 262144 entries for several rounds, plus a one-CTA softmax.

SGLang samples this configuration with FlashInfer's `top_k_top_p_sampling_from_probs(filter_apply_order="joint")`, whose support is the rejection kernel's. For `2 <= top_k <= 64` only the k largest logits and the row's normalizer matter, so `sampling_topk.cpp` does it in two launches: one CTA per 4096-entry slice sorts its slice in shared memory and keeps 64 candidates plus the slice's max and exp-sum; one CTA per row sorts the candidates, combines the normalizers, applies top-k, top-p and min-p against the untruncated distribution and draws with one Philox uniform. Partial 67 us, finish 70 us at one row. `MLXCEL_SAMPLING_TOPK=0` restores the previous routing.

Tests: `topk_kernel_draws_from_the_joint_support` (every draw inside the f64 joint support, chi-square at p = 1e-6 over 8192 draws, a 20000-entry row in five slices, f32 and bf16, with top-p and min-p) fails with a normalizer that merges one slice (chi-square 11880); `topk_kernel_repeats_under_a_seed`. The rejection routing tests moved from top-k 40 to 100, which this kernel does not take. Replay verification on the server (`MLXCEL_DECODE_GRAPHS=verify`, which also evaluates every replayed step and fails it on a mismatch): four sampled requests, 385 replays, no mismatch.

| `serving_compare` 512x128, model sampler | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|
| SGLang 1.0.0 (Step 45) | 6.90 ms | 68.7 ms | 883.7 | 7.58 ms |
| Step 45 | 9.90 ms | 125.2 ms | 311.9 | 21.46 ms |
| Steps 46 and 47 | 7.64 ms | 125.1 ms | 429.2 | 14.49 ms |

A sampled request now costs what a greedy one does (7.56 ms, 433.7 tok/s).

## Step 48: W4A4 MLPs in prefill

The W4A4 MLP (on by default for ModelOpt NVFP4 on sm_100 since Step 41) only took forwards of up to 32 rows, so prefill ran its MLPs as dequantize + bf16 GEMM. nsys on a 512-token prefill: 164.8 ms window, 130.2 ms of kernels, 58.2 ms of it in `fp_dequantize`. The CUTLASS block-scaled GEMM and the static-scale activation quantizer take any row count (the 64-wide tile loops over row tiles), so the row caps in `gemma4.rs`, `mlxcel_nvfp4_w4a4_gelu_mlp` and `mlxcel_nvfp4_w4a4_gemm` are gone. Decode and prefill now run the same MLP numerics.

pp512 prefill 4169 to 8229 tok/s in the same-build A/B (5507 in a later single run), decode unchanged (134.4, 133.6).

Quality. Logit trace on docs/architecture.md (1024 positions, prefill in 256-token chunks) against W4A16 (`MLXCEL_NVFP4_W4A4_MLP=0`): the old default (W4A4 decode only, W4A16 prefill) is identical to it in this prefill-only trace (0 of 615 decided positions); W4A4 prefill disagrees at 79 of 615 decided positions (12.8%) and its perplexity is 44% lower (2419.6 to 1347.7), the direction Step 19 saw for chunk-mode W4A4. `nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` now also runs a 300-row call (five 64-row tiles, the last partial) and checks its first 21 rows and its last row bit for bit against smaller calls.

| `serving_compare` 512x128, model sampler | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|
| SGLang 1.0.0 (Step 45) | 6.90 ms | 68.7 ms | 883.7 | 7.58 ms |
| Step 47 | 7.64 ms | 125.1 ms | 429.2 | 14.49 ms |
| Step 48 | 7.64 ms | 56.1 ms | 550.7 | 12.64 ms |

TTFT is below SGLang's for the first time. The c=8 gap is now the decode step at eight rows (12.6 against 7.6 ms).

## Step 49: the first decode step after a prefill replays

nsys on a warm server (five sequential requests, distinct prompts of 417 tokens after the chat template, 8 output tokens) showed every request's first decode step taking 46 ms and its second 14 ms, against 7.3 ms for a replayed step. `write_prefill` wrote a prefill's KV into the paged pool with one `slice_update` per block, per side, per layer: 1680 copies for 28 blocks over 60 layers. Those writes are not inputs of the logits, so evaluating the first token left them lazy and the first decode step evaluated them: about 30 command-buffer commits of host time (`cudaGraphExecUpdate`, kernel node creation), and a step graph no captured decode graph matched, so the step ran eagerly.

Two changes. `write_prefill` merges a multi-block span into runs (blocks whose rows follow each other in one slab are one contiguous range of the slab's token-row view) and writes each run with one `slice_update` per side; a fresh prefill's blocks usually get consecutive rows, so a layer takes one or two writes. `Engine::complete_prefill` (and `Engine::prefill` when it evaluates) queues the pool slabs for evaluation right after the first token is drawn, so the first token does not wait for them and the first decode step does not contain them.

Request timeline (nsys, 8 output tokens): 141 to 104 ms; first decode step 46 to 15 ms, second 14 to 11 ms; prefill unchanged (31.6 ms).

Negative results. One MLX `scatter` per slab instead of the runs: `serving_compare` TTFT c=1 56.1 to 57.7 ms without it, 75.5 and 76.5 ms with it (interleaved runs), cause not isolated (MLX's CUDA scatter moves one element per thread, 57 us for a 1.7 MB FP8 layer before viewing the rows as uint32 words, and the shapes vary with the row split). Queuing the slabs before the first draw instead of after: TTFT 66.1 ms, the first token waits for the writes.

| `serving_compare` 512x128, model sampler | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|
| Step 48 (same session) | 7.64 ms | 57.1 ms | 525.1 | 13.03 ms |
| Step 49 | 7.57 ms | 57.6, 60.1 ms | 519.6, 568.6 | 12.62, 11.97 ms |

The c=8 figure moves by 10% between runs of one build, so this step is judged on the request timeline. Tests: the cache suite (715) passes through the run path; merging blocks whose rows are not contiguous into one run fails `write_prefill_cow_forks_shared_partial_tail_block`, where the copy-on-write fork breaks the row order.

## Step 50: eight-row bf16 projections on the tensor cores

At eight requests the attention projections (bf16 in this checkpoint) were the largest item of the decode step: cuBLAS split-K `nvjet` GEMMs plus `splitKreduce`, about 3.7 ms of a 9.7 ms step, where the same weights take 2.5 ms at one row in `gemv_direct`. Step 43's CUDA-core multi-row GEMV was compute bound (eight FMAs per weight element).

`gemv_mma_rows` (in `gemms/gemv.cu`, taken from `gemm_and_bias` for 2 to 8 rows, bf16 or f16, weight contiguous as [N, K]) puts the rows in the n = 8 columns of an `mma.sync` m16n8k16 and 16 weight rows in its m, so eight rows pad nothing. Each lane reads 16 contiguous bytes of each of its two weight rows and of its activation row per 32-wide k chunk and splits them across two mmas as they are: the fragments' k order is a permutation of memory order shared by both operands, so the dot product is unchanged and neither shared memory nor a repacked weight is needed. A CTA of eight warps owns 16 output columns and splits K across its warps; they add their partial tiles in shared memory. Each warp keeps four chunks (4 KB) in flight.

| Variant (warps per CTA, chunks per warp) | c=8 server step (nsys, greedy, 380 steps) |
|---|---|
| cuBLAS (`MLXCEL_GEMV_MMA=0`) | 9.67 ms |
| 8, 4 (default) | 8.78 ms |
| 4, 8 | 8.77 ms |
| 8, 8 | 9.02 ms |
| 4, 4 | 9.18 ms |
| 16, 2 | 9.20 ms |
| 8, 4 with the next group's loads issued before the current group's mmas | 11.21 ms |

The overlapped variant (register double buffering) is slower at every shape tried (11.2 to 12.1 ms); not investigated further. Per-kernel durations in these traces overlap (q, k and v are independent graph nodes and run concurrently), so the step period is the measure.

| `serving_compare` 512x128, model sampler | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|
| cuBLAS (two runs) | 7.57 ms | 56.6 ms | 566.9, 562.6 | 11.98 ms |
| `gemv_mma_rows` (three runs) | 7.59, 7.60, 7.59 ms | 58.1, 56.9, 55.2 ms | 583.5, 601.5, 610.7 | 11.25, 11.12, 11.02 ms |

Numerics. Teacher-forced trace of `docs/architecture.md`, 512 positions, every position a batched decode step (`MLXCEL_TRACE_BATCH_ROWS`), against the one-row trace. With the W16 MLP, which isolates the projections: cuBLAS at eight rows disagrees on 7.6% of positions (logit delta on the reference's choice p99 2.75, max 14.6), `gemv_mma_rows` on 5.3% (p99 1.16, max 3.25). With the default W4A4 MLP every arm is noisier, because the FP4 activation quantization amplifies small differences: cuBLAS 29.9%, `gemv_mma_rows` 31.3%, and the two eight-row arms disagree with each other on 26.8%. `skinny_matmul_rows_match_f32_reference` checks 2, 3, 5, 8 and 9 rows at four shapes against an f32 product and checks that a row does not depend on the rest of the batch; with the lane mapping broken (a1 and a2 swapped) it fails (62.25 against 86.90).

## Step 51: the eight-row GEMM fed from a cp.async ring, and RoPE one head per thread

An nsys profile of SGLang at eight requests (same greedy client) shows its eight-row bf16 projections in FlashInfer's warp split-K GEMM (`dense_bf16_gemm_warp_splitk`): q, k and v as one N = 16384 GEMM in 27.0 us (about 6.5 TB/s) and o_proj in 16.7 us, with loader warps streaming weight tiles through a deep cp.async ring in shared memory. Its other per-layer kernels: gate/up 22.2 us, down 15.5 us, decode attention 9.6 us (trtllm-gen FMHA, sliding) and 11.1 us (global), and about 24 us of norms, RoPE, quantization and the KV write.

`gemm_rows_cp` follows that design without warp specialization: a CTA of four warps owns 32 output columns, copies each K tile of 256 (16 KB of weight plus the activation rows) into one of five shared-memory stages with `cp.async` (weights with an L2 evict_first hint) and computes on older stages, so four tiles are in flight per CTA without holding registers; each warp takes a quarter of a tile's k with the same mma fragments as `gemv_mma_rows`, and the four partial tiles are added in shared memory. It takes K a multiple of 256 and N of 32; other shapes keep `gemv_mma_rows`.

| c=8 server step (nsys, greedy) | period |
|---|---|
| `gemv_mma_rows` (Step 50) | 8.78 ms |
| `gemm_rows_cp`, 4 stages | 8.56 ms |
| `gemm_rows_cp`, 5 stages (default) | 8.47 ms |
| `gemm_rows_cp`, 8 stages (one CTA per SM) | 9.18 ms |
| 5 stages, q/k/v as one projection (`MLXCEL_GEMMA4_ENABLE_FUSED_QKV`) | 8.82 ms |
| 5 stages, RoPE one head per thread (default) | 8.39 ms |

Per sliding layer, q, k and v (separate graph nodes that run concurrently) now take 28.1 us of wall time from the first launch to the last end, and o_proj 16.4 us: the projections match SGLang's. One fused q/k/v projection (176 MB in 28.5 us) lowers the summed kernel time (11.38 to 9.76 ms a step) but serializes the three branches and adds `copy_g_nd` for the slices (0.28 ms), so the step is slower; not pursued. At one row fused QKV was also slower (133.4 against 134.0 tok/s, two runs each).

MLX's array-offset RoPE kernel had each thread rotate four heads in turn, so eight rows of 32 heads ran 8192 threads; with one head per thread at a single position the kernel went from 4.8 to 3.7 us.

| `serving_compare` 512x128, model sampler | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|
| Step 50 | 7.59 to 7.60 ms | 55.2 to 58.1 ms | 583.5 to 610.7 | 11.02 to 11.25 ms |
| Step 51 (two runs) | 7.57, 7.58 ms | 56.5, 57.4 ms | 618.7, 619.7 | 10.74, 10.71 ms |

Numerics: W16 MLP trace at eight batched rows against one row, 5.3% top-1 disagreement (p99 logit delta 1.50, max 4.88), as for `gemv_mma_rows` and below cuBLAS's 7.6%. `skinny_matmul_rows_match_f32_reference` now covers both kernels (N = 400 and K = 4128 take `gemv_mma_rows`); mlxcel-core rope and GEMM tests (61) and the root rope tests (381) pass.

What is left at eight rows, per sliding layer against SGLang: decode attention about 22 against 9.6 us, q/k norm and RoPE about 10 against 3.7 us on the critical path, and the two sandwich-norm kernels 5.6 to 5.8 against about 2.5 us each (one CTA per row, eight CTAs).

## Step 52: the q/k/v norm and RoPE prologue at eight rows (parked again)

After Step 51 the eight-row layer's critical path runs: q projection (27 us, k and v finish beside it), q norm and RoPE (about 5 us), split attention and combine (21 us), o_proj, the post-attention norm and the MLP. The Step 14 prologue kernel was revived for the batched decode path (`Attention::forward_batched_decode`) and generalized to B rows at per-row positions (read from the step-input buffer, so a replayed decode graph sees the new positions).

| c=8 server (nsys, greedy) | median layer | step |
|---|---|---|
| Separate ops (Step 51) | 126.3 us | 8.39 ms |
| One launch for q, k and v | 130.0 us | 8.62 ms |
| Two launches: k/v after their projections, q after its own | 126.2 us | 8.40 ms |

One launch waits for the q projection, which puts the FP8 conversion and KV scatter (about 4 us) behind it on the critical path. Split in two, the k/v half runs while q is still projecting, as the separate ops already did, and the q launch takes 4 to 5 us, as long as the RMSNorm and RoPE it replaces (2.3 and 2.8 us plus the gap between them). No gain; the batched version replaces the parked Step 14 patch, with a parity test at one row and at four rows with mixed offsets (bf16 and f16, the sliding and global head shapes).

## Step 53: sixteen lanes per key in the paged split attention

After Step 51 the largest per-layer gap at eight requests is the sliding-layer attention: the split kernel takes 17.4 us (plus a 2.3 us combine) and moves 37.7 MB of FP8 K/V, about 2.2 TB/s. SGLang runs TRT-LLM's `fmhaSm100f` kernel (`QkvE4m3`, paged, `SwapsAb`, persistent at 128 CTAs of 512 threads, tensor cores) in 9.5 us. Its prologue (`fused_fp8_qkv_kv_cache` 5.9 us, `fused_rope` 5.9 us) is no faster than ours.

Three changes to the split kernel at eight rows, from the server's nsys (c=8, greedy):

| Variant | sliding split | global split | step |
|---|---|---|---|
| Step 51 (one key per warp, 5-level reduction per key) | 17.4 us | 26.3 us | 8.42 ms |
| Next K/V block loaded into registers before scoring the current one | 25.8 us | 31.1 us | 8.89 ms |
| Same loop restructure, prefetch off | 24.8 us | 27.7 us | 8.80 ms |
| 8 CTAs per SM instead of 4 (9 splits) | 18.3 us | 33.9 us | 8.60 ms |
| 16 lanes per key, both head dims | 14.4 us | 45.4 us | 8.55 ms |
| 8 lanes per key at head dim 256 | 19.7 us | 26.3 us | 8.57 ms |
| 16 lanes per key at head dim 256, 32 at 512 | 14.3 us | 26.3 us | 8.26 ms |

Hoisting the K/V register arrays out of the loop for the prefetch cost more than the prefetch could save, and more splits did not shorten the kernel, so serial memory latency per CTA is not what bounds it. What helped is vLLM's thread-group layout: with 16 lanes per key a warp scores two keys at once, their dot products share one 4-level shuffle reduction (2 shuffles per key and head instead of 5), and the warp merges its two partial softmax states once at the end. Head dim 512 at 16 lanes puts 32 values per lane for four heads per CTA in registers and slows down, so it stays at 32. At one row the launcher picks 37 splits, a CTA sees about 16 keys, and the merge costs more than it saves (c=1 TPOT 7.62 against 7.49 ms), so a single row stays at 32 as well. `MLXCEL_PAGED_SPLIT_LPT` (8, 16, 32) overrides the choice.

Logit trace (W16 MLP, eight rows against the one-row reference, 512 positions): 16 lanes 5.86% top-1 disagreement, 32 lanes 5.27%; the two arms disagree with each other at 11 positions, all decided by less than 0.66. Negative control (the intra-warp merge removed, so half the keys drop out): 33.4%, perplexity +134%. The paged split tests (both head shapes, ragged lengths, native and FP8 pools) pass at 8, 16 and 32 lanes.

| `serving_compare` 512x128, Gemma sampling | c=1 TPOT | c=1 TTFT | c=8 tok/s | c=8 TPOT |
|---|---|---|---|---|
| 32 lanes forced | 7.58 ms | 56.2 ms | 620.5 | 10.72 ms |
| Default (16 lanes from two rows at head dim 256) | 7.58 ms | 57.6 ms | 628.2 | 10.53 ms |

One default run gave 400.8 tok/s at c=8 (TPOT 16.55 ms); the rerun right after gave 628.2, and no other process held the GPU, so it is recorded here and not counted.

## Step 54: tensor-core split attention with register loads (parked)

The first attempt at SGLang's 9.5 us sliding attention moved both products onto `mma.sync.m16n8k16` (f16 in, f32 accumulate) with the operands swapped so keys fill M and the query heads N: S^T = K . Q^T, then O^T = V^T . P^T. The reduction index of an mma can be permuted as long as both operands agree, so each lane reads contiguous bytes (for K, lane (g, t) owns dims [64t, 64t+64) of keys g and g+8; for V, dims [32g, 32g+32) of keys 2t, 2t+1, 2t+8, 2t+9), E4M3 widens to f16 exactly with one `cvt.rn.f16x2.e4m3x2` per pair (a third of the conversions the CUDA-core kernel does), and `movmatrix.sync.aligned.m8n8.trans.b16` turns the S^T accumulator into the B fragment of the second product. The query rounds from bf16 to f16 (exact in range) and the softmax weights are rounded to f16; the denominator sums the rounded weights. The paged split test gives RMS 4.98e-4 against the gathered window (4.90e-4 for the native pool).

Each warp loads a 16-key tile into registers, waits, and computes, as the CUDA-core kernel does. Server nsys at eight rows (sliding split, the combine adds 2.3 us in every row):

| Warps per CTA, CTAs per SM target | sliding split | step |
|---|---|---|
| CUDA-core kernel (Step 53) | 14.4 us | 8.29 ms |
| 8 warps, 4 | 22.1 us | 8.66 ms |
| 4 warps, 4 | 16.8 us | 8.40 ms |
| 2 warps, 4 | 14.2 us | 8.27 ms |
| 1 warp, 4 | 18.6 us | 8.49 ms |
| 1 warp, 8 (9 splits) | 14.4 us (+2.8 combine) | 8.31 ms |
| 2 warps, 8 (9 splits) | 16.4 us (+2.8 combine) | 8.41 ms |

Fewer warps per CTA got faster, which points at how many CTAs fit on an SM at the register count, not at the arithmetic. Moving the arithmetic to the tensor cores did not change the time, so the kernel is bound by memory latency and occupancy rather than by its instructions. Nsight Compute could not confirm it: under `ncu` (2026.3.0) both the server and the unit test binary abort in `cublasLtCreate` (status 1). Parked with Step 55 (`parked/cuda-paged-split-tc-fused-combine.patch`).

## Step 55: what SGLang's attention does differently, and an in-launch combine (parked)

Reading SGLang's decode path (`sglang/srt/layers/attention/trtllm_mha_backend.py`) and FlashInfer's launcher for the TRT-LLM generation kernels (`flashinfer/data/include/flashinfer/trtllm/fmha/fmhaKernels.cuh`, `computeCtaAndClusterConfig`) gives these differences from our split kernel:

- The KV memory layout is the same: SGLang stores [page, slot, head, dim] and hands the kernel an HND view through strides (`_reshape_paged_kv_cache`). Pages are 64 tokens against our 32.
- The sliding layer is not split. With 8 rows x 16 KV heads = 128 base CTAs, `oneWaveSplits = 148 / 128 = 1`, multi-CTA KV mode is disabled and the persistent kernel runs: grid (1, 16, 8), 512 threads, 9.47 us, no reduction kernel. We ran 4 splits (512 CTAs) plus a 2.3 us combine.
- When it does split (the global layer, grid (4, 4, 8), 11.05 us; one row's sliding layer, (3, 16, 1) as a 3-CTA cluster, 6.58 us), the partials are folded in the same launch: through a counter buffer (`multiCtasKvCounterPtr`) or in cluster shared memory.
- The tensor cores read FP8 directly: Q is cast to E4M3 (`q.to(torch.float8_e4m3fn)`) and the kernel is `QkvE4m3OBfloat16`, so no conversion runs. K and V come in 256-key tiles (`Kv256`) through a multi-stage pipeline in a 512-thread CTA.

The cheap item first: fold the combine into the split kernel. Each CTA writes its partials, issues `__threadfence()`, and counts itself in on a per-stream counter slot (one per row and head block); the last of the Splits CTAs reads every partial with `__ldcg`, writes the output, and resets the slot, so the persistent buffer stays zeroed across launches and CUDA graph replays. The paged split tests pass, the FP8 bit-identity test included.

| Variant | sliding | global | step |
|---|---|---|---|
| Split + combine kernel | 14.4 + 2.3 us | 26.3 + 3.1 us | 8.29 ms |
| Fused, scalar fold | 17.4 us | 46.3 us | 8.45 ms |
| Fused, weights in shared memory, float4 fold | 16.8 us | 34.5 us | 8.31 ms |

The last CTA runs the whole fold by itself after every other CTA has finished, so the fold sits on the critical path, and at 2048 outputs x 9 splits for the global layer it costs more than the combine kernel's 256 CTAs do. Parked with Step 54; with one split per row (Step 56) the sliding layer has nothing to fold.

## Step 56: tensor-core attention through a cp.async ring

Step 54 left the kernel waiting on memory, and SGLang's structure answers that: few CTAs, each keeping several tiles of K and V in flight. The ring kernel (`TCR_SOURCE` in `paged_decode_split.cpp`) keeps Step 54's tensor-core arithmetic but gives every warp a ring of 16-key stages in dynamic shared memory, filled with `cp.async.cg` (16 bytes per instruction, sixteen per lane per tile, zero-filled past the slice) while it computes the stage `Stages - 1` behind. Fragments come from shared memory. The dims a lane owns are permuted so the 16-byte fragment loads of a quarter warp hit distinct banks: lane t reads K chunk 4i + t of a 320-byte row (keys g and g+8 then land in opposite 64-byte halves), and lane g reads V chunk 8i + g of a 272-byte row (keys 2t + r land 32 bytes apart). After the loop the ring is reused for the cross-warp merge.

Server nsys at eight rows (CTAs per SM target 1 gives one split per row at 128 CTAs; the combine adds 2.3 us whenever it runs):

| Warps x stages, splits | sliding attention | step |
|---|---|---|
| CUDA-core kernel (Step 53), 4 splits | 14.4 + 2.3 us | 8.29 ms |
| 4 x 3, 4 splits | 20.3 + 2.4 us | 8.59 ms |
| 4 x 2, 4 splits | 21.0 + 2.4 us | 8.62 ms |
| 4 x 3, 2 splits | 16.8 + 2.3 us | 8.40 ms |
| 4 x 4, 2 splits | 16.6 + 2.3 us | 8.41 ms |
| 4 x 4, 1 split | 14.3 + 2.3 us | 8.27 ms |
| 8 x 2, 2 splits | 13.9 + 2.3 us | 8.27 ms |
| 8 x 2, 1 split | 11.0 + 2.3 us | 8.12 ms |
| 8 x 3, 1 split | 10.8 + 2.3 us | 8.10 ms |
| 8 x 3, 1 split, output written by the split kernel | 10.8 us | 7.98 ms |

Fewer splits were faster at every warp count, the opposite of the register-load kernels, because the ring hides memory latency inside a CTA and extra splits only add partial traffic. Four warps per CTA (one per scheduler) still left the mma, shared-load and conversion latencies exposed; eight warps of three stages fill 227 KB, the B200's per-block limit. With one split a CTA holds the whole softmax, so it normalizes and writes the output itself and the combine kernel goes away (the `MLXCEL_TCR_DIRECT` form of the source). The sliding attention goes from 16.7 to 10.8 us against SGLang's 9.5.

The ring kernel is the default for an FP8 pool at head dim 256 on devices with 227 KB of opt-in shared memory per block (sm_90 and later); `MLXCEL_PAGED_SPLIT_RING=0` keeps the CUDA-core kernel. Slices fill about one wave (`sm_count / (head blocks x rows)`), so one row still splits and runs the combine. Head dim 512 (the global layers, 26.3 + 3.1 us against SGLang's 11.1) stays on the CUDA-core kernel: at 512 a warp would need 64 registers of Q fragments and 128 of accumulators, and a stage is 17.7 KB.

The logit trace needed an FP8 pool to reach the change: `MLXCEL_TRACE_BATCH_ROWS` decodes through `Pooled`'s pool, which stays native unless asked, and the first ring trace came out byte-identical to the base for that reason. `MLXCEL_TRACE_PAGED_KV_FP8=1` (new) stores that pool as E4M3, as the server's FP8 KV mode does. W16 MLP, eight rows, 512 positions against the one-row bf16 reference:

| Arm (FP8 pool) | top-1 disagreement | decided (gap >= 1) | perplexity |
|---|---|---|---|
| CUDA-core kernel, 16 lanes per key | 12.3% | 14 / 372 | +9.5% |
| CUDA-core kernel, 32 lanes per key (summation order only) | 14.3% | 16 / 372 | +9.9% |
| Ring kernel | 13.9% | 17 / 372 | +5.8% |
| Ring kernel, `movmatrix` removed (negative control) | 48.2% | 153 / 372 | +48.8% |

The ring arm sits inside the spread the CUDA-core kernel shows from summation order alone, and the negative control (P^T passed untransposed, so each head's weights land on the wrong keys) fails. The FP8 pool itself costs 12 to 14% against the bf16 reference; that is the storage format, the same for every arm. The split tests pass with the ring path forced to one split (`paged_decode_split_matches_the_gathered_window`, FP8 RMS 4.98e-4); `paged_decode_split_fp8_is_bit_identical_to_its_decoded_values` now checks head dim 256 to RMS 1e-3, since the FP8 pool takes the ring kernel there and the native pool does not.

`serving_compare` 512x128 with Gemma sampling, four runs per arm at c=8 interleaved (c=1 from the first two pairs). Single c=8 runs of the same binary spread from 572 to 632 tok/s (a run's 32 requests arrive in four waves, and where their prefills land changes the decode batch), so the table gives the mean and range; TPOT, which counts decode steps only, follows the 3.5% shorter step.

| Arm | c=1 TPOT | c=1 TTFT | c=8 tok/s (mean, range) | c=8 TPOT (mean, range) |
|---|---|---|---|---|
| CUDA-core kernel (`MLXCEL_PAGED_SPLIT_RING=0`) | 7.57 ms | 56.8 ms | 604.0 (572.2 to 632.0) | 10.79 ms (10.51 to 11.18) |
| Ring kernel (default) | 7.54 ms | 57.4 ms | 619.6 (601.9 to 650.7) | 10.42 ms (10.16 to 10.62) |

SGLang on the same bench: c=1 TPOT 6.90 ms, c=8 884 tok/s at TPOT 7.58 ms. Remaining at eight rows per sliding layer: the attention at 10.8 against 9.5 us, and at the global layers 26.3 + 3.1 against 11.1 us, which is next.

## Step 57: the ring kernel at head dim 512

After Step 56 the global layers (head dim 512, 4 KV heads, 32 query heads) were the largest attention gap: 26.3 us of split plus 3.1 us of combine at eight rows, against 11.1 us for SGLang's multi-CTA kernel. Step 56's one-warp-per-tile layout does not fit at 512: a warp would hold 64 registers of query fragments and 128 of accumulators, and a stage takes 17.7 KB.

The same source now covers 512 by having two warps share each tile. Both score the tile (the 32 query fragments stay in registers, and the score product is the cheaper half), and each accumulates half of the output dims, so a warp keeps 64 accumulator registers as at 256. The pair copies the tile together (sixteen 16-byte `cp.async` per lane, as before) into one ring per pair, and syncs once per tile on a named barrier (`bar.sync 1 + pair, 64`): after its own copies for the tile land, and before refilling the stage the other warp read last. The row strides follow the 256 rule (K D + 64 bytes, V D + 16), which keeps the quarter-warp fragment loads on distinct banks. Four pairs of three stages fill 207 KB, and the cross-pair merge reuses the ring. At 256 the code is unchanged (one warp per tile, `__syncwarp`).

Server nsys at eight rows (four head blocks of eight query heads per row; the slice count fills about one wave):

| Global layer | split | combine | step |
|---|---|---|---|
| CUDA-core kernel (Step 53; Step 56 step period) | 26.3 us | 3.1 us | 7.98 ms |
| Ring, 1 slice (32 CTAs, output written directly) | 22.5 us | none | |
| Ring, 2 slices | 13.8 us | 2.5 us | |
| Ring, 4 slices (the wave rule, 128 CTAs) | 10.4 us | 2.6 us | 7.81 ms |
| Ring, 8 slices | 16.0 us | 2.8 us | 7.86 ms |

Four slices is SGLang's own choice for this layer (grid (4, 4, 8)); the ring split matches its 11.05 us, and the combine launch is what remains. `MLXCEL_PAGED_SPLIT_RING512=0` keeps head dim 512 on the CUDA-core kernel.

The logit trace needed one more setting to reach the change. A row of the 8-row trace holds under 512 tokens, below the batched floor of the paged dispatch (`MLXCEL_PAGED_V2_MIN_KV_TOKENS_PER_REQUEST`), so the full-attention layers took the gather path and SDPA; the server's decode-graph step passes floor 0 and always runs the fused kernel. The first ring-512 trace came out byte-identical to the arm with the ring off for that reason (nsys on the trace showed `mlxcel_sdpa_decode_split` at the global layers and 18 one-row paged launches). With the floor at 0, FP8 pool, W16 MLP, eight rows, 512 positions against the one-row bf16 reference:

| Arm (FP8 pool, floor 0) | top-1 disagreement | decided (gap >= 1) | perplexity |
|---|---|---|---|
| Ring at 256, CUDA-core at 512 | 13.5% | 16 / 372 | +9.3% |
| Ring at 256 and 512 | 13.1% | 18 / 372 | +9.2% |
| Ring at 512, each warp reading the first half of V (negative control) | 27.1% | 66 / 372 | +56.0% |

The two arms differ at 4.5% of positions against each other, the spread summation order alone gave in Step 56 (3.9 to 4.9%), and the negative control fails. The paged split tests pass at both head dims; the FP8 bit-identity test now expects RMS below 1e-3 at 512 as well unless the ring is off (d 512 measured 9.7e-5), and `paged_decode_split_matches_the_gathered_window` gives 4.83e-4 at 512 (4.75e-4 for the native pool).

`serving_compare` 512x128 with Gemma sampling, interleaved pairs at c=8 (c=1 from the first pair). One ring run gave 414.8 tok/s at TPOT 15.90 ms, the same kind of outlier Step 53 recorded (400.8 at 16.55 ms) with no other GPU process; it is listed in the CSV and left out of the mean, and a fifth pair was run in its place.

| Arm | c=1 TPOT | c=1 TTFT | c=8 tok/s (mean, range) | c=8 TPOT (mean, range) |
|---|---|---|---|---|
| CUDA-core at 512 (`MLXCEL_PAGED_SPLIT_RING512=0`), 5 runs | 7.58 ms | 56.2 ms | 638.6 (614.5 to 655.0) | 10.23 ms (10.00 to 10.46) |
| Ring at 512 (default), 4 runs | 7.46 ms | 55.5 ms | 646.1 (607.0 to 663.0) | 10.10 ms (9.95 to 10.47) |

The 2% shorter step shows as 1.3% in TPOT, inside the run-to-run range. Against SGLang (c=1 TPOT 6.90 ms, c=8 884 tok/s at TPOT 7.58 ms) attention is no longer the gap at either layer type: what remains is outside it (sandwich norms, the q/k norm and RoPE prologue, the step-boundary gap).

## Step 58: prefill attention at head dim 256 and 512 on cuDNN (fixes a precision loss)

With attention at parity in decode, the serving gap moved to prefill. A c=8 nsys run with the benchmark's sampling (temperature 1, top-k 64, top-p 0.95) shows the decode step at 8.02 ms (7.81 greedy; the top-k sampler adds about 0.25 ms) and, at the start of each wave of eight requests, nine intervals of about 41 ms: the eight prompts prefill one at a time (Gemma 4 does not implement `supports_batched_prefill`), and a request whose first token came early waits for the other seven before its decode starts. That wait is in its TPOT. On the same benchmark SGLang's TTFT at c=8 is 168 to 194 ms against our 275 to 297.

Inside one 420-token prefill (41.6 ms between sampler launches, 31.4 ms of kernels): the W4A4 MLP 5.2 ms, the bf16 attention projections about 5 ms, and attention unfused, about 270 us per layer: a batched QK^T, the causal mask built with `where`, a softmax, a chain of seven elementwise kernels and the PV product. MLX's CUDA SDPA hands a multi-query call to cuDNN only up to head dim 128 (`supports_sdpa_cudnn` in the overlay), so every Gemma 4 layer (256 sliding, 512 global) took MLX's ops fallback. `MLXCEL_NVFP4_W4A4_PREFILL=1` did not move the prefill (41.2 ms): the projections it targets are not where the time is.

cuDNN 9.26 on the B200 runs both widths. Allowing it at 256 alone took the prefill to 35.1 ms. The teacher-forced trace (full-forward prefill, W16 MLP) then disagreed with the base on 9.5% of decided positions at a perplexity 35% lower, too large for a kernel swap, so both arms were traced against the decode-path reference (`lw1`, one row, 256-token chunks):

| Prefill arm against the decode-path reference | top-1 disagreement | decided (gap >= 1) | perplexity |
|---|---|---|---|
| Ops fallback at 256 and 512 (before) | 23.0% | 47 / 372 | +50.8% |
| cuDNN at 256, fallback at 512 | 3.7% | 0 / 372 | +2.8% |
| cuDNN at 256 and 512 (this step) | 5.5% | 5 / 372 | -10.2% |

The trace sees an attention change of this kind: halving the scale on the cuDNN path (negative control, 512-token chunks against the fallback arm) moved 504 of 810 decided positions. The fallback was the arm that was off. It rounds the scores to bf16 before the softmax, and Gemma 4 attends at unit scale (q and k are RMS-normed, `scale = 1`), so its scores run in the tens, where bf16 keeps two or three significant digits. A kernel probe at unit scale measured the fallback at 1.5e-2 (256) and 2.3e-2 (512) RMS against an f32 score-matrix reference, and cuDNN at 1.3e-3 and 1.2e-3; at scale 1/sqrt(d) the two are within 2x of each other, which is why nothing caught it. Decode never took the fallback (the paged and dense decode kernels keep f32 scores), so prompts were processed less accurately than generated tokens: the KV cache a prompt leaves and the first token were affected, not later tokens' attention arithmetic.

On compute capability 10.x a multi-query call now goes to cuDNN up to head dim 512 (`MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0` restores 128). A single query keeps its routing. Other devices keep the 128 limit because only the B200 was checked; Hopper and GB10 (sm_121) run the same fallback, so the precision loss stands there (follow-up issue). `wide_head_dim_prefill_attention_matches_the_f32_reference_at_unit_scale` (`sdpa_plan_bucket_tests.rs`) bounds both widths at 2.5e-3 RMS on 10.x: 1.0e-3 and 9.9e-4 with the change, 3.8e-3 and 7.1e-3 without.

The same 420-token prefill: 41.6 to 34.8 ms, kernels 31.4 to 21.4 ms (cuDNN about 17 us per layer). The rest of the interval, about 13 ms, is host time, mostly four gaps (4.8, 1.7, 1.0 and 0.4 ms) before the first kernels of the forward: building and dispatching the 60-layer prefill graph, paid once per request. Batching the eight prefills into one forward (`supports_batched_prefill` for Gemma 4) would pay it once per wave, and is the next step.

`serving_compare` 512x128 with Gemma sampling, interleaved pairs (c=1 from the first pair):

| Arm | c=1 TPOT | c=1 TTFT | c=8 tok/s | c=8 TPOT | c=8 TTFT |
|---|---|---|---|---|---|
| Fallback (`MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0`), 4 runs | 7.47 ms | 56.6 ms | 659.9 (658.5 to 663.0) | 9.97 ms | 278.6 ms |
| cuDNN (default), 3 runs | 7.35 ms | 50.2 ms | 739.4 (738.4 to 740.1) | 9.39 ms | 187.7 ms |
| SGLang (Step 51 bench) | 6.90 ms | 67.7 ms | 884 to 911 | 7.52 to 7.58 ms | 168 to 194 ms |

The fourth cuDNN run gave 589.0 tok/s at TPOT 11.39 ms and TTFT 231.6 ms, the third run of this kind (Steps 53 and 57); it is in the CSV and not in the mean. c=8 TTFT is now inside SGLang's range. The c=8 TPOT gap (9.39 against 7.55 ms) is the 8.0 ms decode step against SGLang's, plus the serial prefill wait.

## Step 59: batched prefill for Gemma 4 (opt-in), and plan buckets for new prompt lengths

Step 58 left about 13 ms of host time in every prefill and eight serial prefills per wave of eight requests. This step runs a cohort of concurrent prompts as one `[B, L]` forward, which pays that host time once per wave instead of per request. The cohort turned out slower in serving, so it is shipped off. Chasing why found a per-new-length cost that every request pays, which two shared fixes remove.

**The cohort forward.** Shared pieces, so any family over scheduler-owned `LayerState` rows can reuse them: `LayerState::update_and_fetch_rows` writes row `r` of a `[B, H, L, D]` key/value block into the `r`-th row's own cache (dense, rotating, paged-sliding and chunked storages) and concatenates what the rows return. `LayerStateForward::row_last_pos` lets a padded cohort ask for each row's own last position, so the LM head runs on `B` rows instead of `B * L` (2.2 GB of logits for eight 512-token rows otherwise). `LanguageModel` gained `supports_cohort_last_row` and `supports_padded_cohort_prefill`. The scheduler builds no stacked mask for a model that needs none (`supports_maskless_padded_prefill`). Gemma 4's part is `CohortLayer`, a `CacheInterface` over one layer of every row. Prompts of different lengths right-pad to the longest, causal attention never shows a real position a later pad, and `rewind_padded_prefill` removes the pads afterwards. Tests: `a_cohort_write_lands_each_batch_row_in_its_own_layer_state` (Full and sliding storages), `a_cohort_prefill_matches_each_row_prefilled_alone` (paged and ring caches, lengths 20 and 45 with window 32, prefill logits plus six decode steps) and `a_padded_cohort_prefill_matches_each_row_prefilled_alone` ((45, 38) and (70, 20), offsets and visible lengths checked, because on the tiny fixture the logits alone did not catch a skipped trim).

On the real checkpoint, eight concurrent greedy requests (96 tokens, two rounds) gave 16 of 16 identical outputs, cohort on against off, both with equal-length prompts (one cohort of eight) and with ragged prompts (cohorts "3 requests, padded to 501" and "4 requests, padded to 487"). A negative control that swapped two rows' caches matched on 2 of 16. Concurrent against serial runs differ on both arms at the same token positions (0 of 16 ragged, 3 of 16 equal-length): batch-8 decode jitter, not the prefill.

The first version took equal-length cohorts only, and `serving_compare` formed none: its random dataset passes through the chat template, so no two prompts have the same token count. With padding the cohort forms, and serving got slower (four interleaved pairs, c=8): 733 tok/s per row against 687 as one forward, TPOT 9.03 against 9.40 ms, TTFT 242 against 269 ms.

**Where the prefill time went.** nsys over a ragged run showed prefill intervals of 120 to 250 ms with a single host-silent span of 40 to 65 ms in each, on both arms, followed by `cuLibraryLoadData` and `cuKernelGetFunction`. Two per-shape costs sit there:

- cuDNN SDPA keys its plan cache on exact shapes, so a new prompt length builds two plans (head dim 256 and 512). With `MLXCEL_SDPA_PLAN_DEBUG=1` the ragged run built one pair per new `(B, L)`: `1x466`, `3x501`, `4x487` and so on. A cohort multiplies the distinct shapes.
- The kernels first seen after each gap were cuBLASLt `nvjet` GEMMs. This checkpoint's attention projections are bf16, MLX builds a fresh `CublasGemm` per call, and cuBLASLt pays its heuristic search and kernel load once per new `(M, N, K)`. M is the prompt length, or the cohort's `B * L`. `CUDA_MODULE_LOADING=EAGER` left the gaps in place (15 against 17), so it is not CUDA lazy loading but cuBLASLt's own.

**Two shared plan buckets** (MLX overlays, all models on CUDA):

- `MLXCEL_SDPA_PREFILL_BUCKET` (default 128, `scaled_dot_product_attention.cpp`): a prefill call with no array mask and as many keys as queries is zero-padded to its length rounded up to 128, the true length goes in through cuDNN's padding mask (`set_seq_len_q` / `set_seq_len_kv`), and the output rows are copied back. `bucketed_prefill_attention_matches_the_f32_reference_across_lengths` covers lengths 77, 200 and 256, causal and window 64, three batch rows, head dims 128, 256 and 512.
- `MLXCEL_CUBLAS_M_BUCKET` (default 128, `cublas_utils.cpp`): a single-batch f16/bf16/f32 GEMM with M above 128 queries the heuristic at M rounded up to 128, caches the answer per bucket, and runs at its real M once `cublasLtMatmulAlgoCheck` accepts the algorithm. Nothing is padded. Decode-sized M keeps the exact query. Block-scaled and batched GEMMs are untouched. `bucketed_bf16_gemm_rows_match_the_f64_reference` checks M = 129, 200, 300 and 513 for `x @ w.T` and `x @ w`. A deliberately broken arm that dropped the rows past the last full bucket failed it (relative error 1.92 at M = 129).

The teacher-forced trace (500 tokens x 2, W16 MLP) reached both paths (SDPA at `q=1x32x512` for 501 positions, 822 GEMMs at M = 501 planned at bucket 512). Both were identical to the unbucketed arm: 0 of 777 decided positions, perplexity +0.000%.

In a ragged profile the 30-80 ms gaps went from 17 to 11, and those left are all in the first round, where every shape is new to some cache (decode graph captures for a new batch size among them).

`serving_compare` 512x128 with Gemma sampling, three interleaved rounds (c=1 in the first):

| Arm | c=1 TPOT | c=1 TTFT (p99) | c=8 tok/s | c=8 TPOT | c=8 TTFT |
|---|---|---|---|---|---|
| Buckets off, cohort planned, row loop | 7.34 ms | 50.2 ms (108.7) | 731.9, 720.1, 673.9 | 9.24 ms | 254.0 ms |
| Both buckets, row loop | 7.36 ms | 44.8 ms (47.1) | 721.6, 668.1, 718.8 | 9.29 ms | 259.3 ms |
| Both buckets, cohort forward | 7.39 ms | 45.4 ms (47.3) | 649.5, 630.5, 698.7 | 9.67 ms | 284.3 ms |

An earlier set with the SDPA bucket alone gave the same c=1 TTFT (44.9 ms) and c=8 runs of 670.7, 635.6 and 710.7 (row loop) and 705.7, 704.4 and 701.5 (cohort). At c=1 the buckets take the first request's plan builds out of TTFT (p99 109 to 47 ms). At c=8 they are inside the noise, which includes the recurring low run in every arm. The cohort forward loses about 5% at c=8 with or without them.

Planning cohorts at all costs TTFT: every prompt of a wave waits for the whole cohort before any first token, so mean c=8 TTFT is about 250 ms against Step 58's 188. Gemma 4 therefore reports `supports_batched_prefill` only under `MLXCEL_GEMMA4_COHORT_PREFILL=1`, and the default serving path is Step 58's one prefill per request plus the two buckets. The cohort code stays in tree, tested and opt-in, for longer prompts or a GEMM-bound prefill where one `[B, L]` forward may pay off. Why it loses at 512 tokens is not settled; the plan builds above hit both arms alike, so they do not explain it.

## Step 60: recycled pool rows handed to a prefill in ascending order

Against SGLang's own c=8 profile (`sg8`, same client), the decode step is no longer the gap: under the same nsys mode the median eight-row step is 7.85 ms for mlxcel and 7.89 ms for SGLang (SGLang's kernel sum is 7.37 ms, led by FlashInfer's CUTLASS GEMMs). The c=8 TPOT gap (9.1 against 7.55 ms) sits between decode steps.

An nsys run of the `serving_compare` workload itself (warmup 8, then 32 prompts of 525 tokens at c=8, Gemma sampling) split the 6.09 s measure window into 527 graph decode steps (4.17 s, 7.90 ms each), 8 prefill intervals (1.14 s, 0.72 s of it kernels) and 12 steps of 16 to 115 ms with almost no kernel time (0.70 s wall, 0.07 s busy). The slowest of those held 8649 kernels and no forward: for each of 4 admitted prompts, 2 sides and 60 layers one `unary_v` plus 17 `copy_gg_nd` of 32 tokens (16 full blocks and one of 13), built as a graph with 8645 `cudaGraphAddKernelNode`, 87 `cudaGraphExecUpdate` and 10 `cudaGraphInstantiate` calls.

These are `PagedBlockPool::write_prefill_runs` writes. Step 49 made a prefill write each layer in contiguous runs, one `slice_update` per run and side, but a run only extends while the next block's row follows the last. Freed rows go on a last-in first-out list, and they are freed head first (a sliding layer retiring its window, a prompt-cache entry handing its block table back), so a prompt drawing on them got its rows in descending order and every block became its own run. The first wave of a run gets fresh, ascending rows, which is why the cost only showed after it.

The fix keeps each layer's free list in descending order before a multi-block prefill write (a sort only when it is not already sorted), so the span pops the smallest rows first and rows that were contiguous merge again. The stored bytes do not change; only the physical row a block lands on does, so no logit trace applies. Single-block writes and decode writes keep their order. `write_prefill_reuses_released_rows_in_ascending_order` releases a four-block sequence head first and checks the next prefill gets rows `[0, 1, 2, 3]` and gathers byte-identically; without the sort it gets `[3, 2, 1, 0]` and fails. `slab_growth_appends_without_copy_and_fragmented_gather_round_trips` needed a scattered block table across slabs and got it from that last-in first-out reuse, so its third sequence is now written one block at a time, which keeps the old pop order.

The same nsys run with the fix: the measure window 5.41 s (from 6.09), idle 0.50 s (from 1.18), 4 slow steps for 96 ms (from 12 for 695 ms); 753.9 tok/s against 668.7 for the profiled runs.

A negative result came first: with `MLXCEL_PROMPT_CACHE_ENABLED=0` (three interleaved pairs) c=8 was slower, 669.8 tok/s (665.5, 707.2, 636.6) against 716.2 (711.1, 702.1, 735.3) with the cache on. Its profile has the slow steps cut to 273 ms but 34 single prefills (1.95 s) in place of 8 batched ones (1.14 s): the batched prefill path is not taken without the cache.

`serving_compare` 512x128 with Gemma sampling, four interleaved pairs (c=1 in the first), the base arm being the same build with the sort disabled:

| Arm | c=1 TPOT | c=1 TTFT | c=8 tok/s | c=8 mean | c=8 TPOT | c=8 TTFT (p99) |
|---|---|---|---|---|---|---|
| Base (descending reuse) | 7.39 ms | 45.7 ms | 726.7, 635.0, 724.4, 637.5 | 680.9 | 9.88 ms | 209.1 ms (506) |
| Ascending reuse | 7.31 ms | 45.5 ms | 759.5, 760.1, 760.7, 765.6 | 761.5 | 9.25 ms | 164.9 ms (294) |

c=8 throughput rises 11.8%, and c=8 TTFT is below SGLang's (168 to 194 ms). The four runs spread only 6 tok/s here, but the recurring low run is not gone: the same binary gave 753.0, 640.5 and 669.1 tok/s in Step 61's pairs. Low runs capture decode graphs for batch 7 and 1 as well as 8; one request falls out of step with its wave, and every later wave then pays a second prefill and some partial-batch decode steps. Against SGLang at c=8 (884 to 911 tok/s, TPOT 7.55 ms), the remaining gap is prefill time (1.16 s of the 5.41 s window, 0.82 s of it kernels) and the 7.9 ms step under concurrent prefills.

## Step 61: SDPA prefill bucket zeroes only the padded tail

Step 59's prefill bucket pads q, k and v to a multiple of 128 before cuDNN. `pad_kv_to_bucket` allocated the bucket, filled all of it with zeros and then copied the real rows over the fill, so every row was written twice. On a 525-token Gemma 4 prompt (bucket 640) the fills were `copy_s` launches of 10 to 15 us, three per layer: 1.4 ms of the 28.9 ms of kernels in one prefill. The copy now writes the real rows into fresh memory and a strided zero copy covers rows `len..bucket` only.

`bucketed_prefill_attention_matches_the_f32_reference_across_lengths` passes; pointing the zero copy at offset 0 instead of the tail (zeroing real rows) fails it, so the test reaches the changed branch.

Serving A/B, 512x128, Gemma sampling, interleaved against the Step 60 binary:

| Arm | c=8 runs (tok/s) | mean | TPOT | TTFT | c=1 TPOT |
|---|---|---|---|---|---|
| Step 60 | 753.0, 640.5, 669.1 | 687.5 | 9.80 | 183.3 | 7.33 |
| tail-only zero | 771.3, 768.1, 759.5 | 766.3 | 9.21 | 160.2 | 7.33 |

The Step 60 arm hit the low-run mode twice in three runs (see the corrected Step 60 note); the padding arm did not in three. Compared with Step 60's clean runs (761.5) the gain is about 5 tok/s and 5 ms of TTFT, in line with 1.4 ms less work per prefill.

Cohort prefill rechecked on the Step 60 binary (`MLXCEL_GEMMA4_COHORT_PREFILL=1`, three interleaved pairs): 673.1, 693.5, 722.5 tok/s against 772.4, 762.4, 770.1 with it off, TTFT 239 against 160 ms. Under nsys the cohort run batched 31 prefills into 8, but total prefill GPU busy time stayed at 776 ms against 820 ms: GEMMs got about 20% cheaper per prompt, while the cohort's norms, attention (bucket padded to the longest prompt) and per-layer copies grew, and one cohort had a 42 ms host gap. Batching prompts does not help until per-token prefill work comes down, so it stays opt-in.

## Step 62: W4A4 prefill GEMMs on a 128-wide activation tile

SGLang's FP4 GEMMs cost 6.2 ms for one 525-token prompt and 18.5 ms for a batch of seven (2.6 ms a prompt); mlxcel's W4A4 MLP GEMMs cost 7.2 ms for one prompt and 24 ms for a four-prompt cohort. Every W4A4 GEMM ran on the 2-SM tile that is 64 wide on the activation side, the shape chosen for decode. GEMMs with 128 rows or more now take a 2-SM tile 128 wide (`W4A4Gemm<TD, true, 128>`); `MLXCEL_NVFP4_W4A4_WIDE=0` keeps the 64-wide tile.

| 1024-row chunk (logit trace, nsys) | 64-wide | 128-wide |
|---|---|---|
| gate+up GEMM | 135.6 us | 96.7 us |
| down GEMM | 67.5 us | 51.9 us |

| pp512/tg256 | 64-wide | 128-wide |
|---|---|---|
| prefill, five runs | 16036, 16040, 16240, 16142, 16772 (avg 16246) | 16863, 16877, 17069, 16948, 17072 (avg 16966) |
| decode | 134.47 to 134.98 | 134.54 to 134.82 |

Each output is still one MMA chain along K, so the 1024-token logit trace is byte-identical with and without it (and against Step 61's), and `nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` (300 rows on the new tile against 21 rows on the old one) passes. A 256-wide 2-SM tile ran pp512 at 7225 tok/s and was dropped. In serving the gain is a few ms of TTFT per prompt and was not separable from noise in three pairs.

Parked alongside: giving the static activation quantization eight values a lane for prefill-sized inputs (`parked/cuda-nvfp4-quant-static-two-lanes.patch`). Byte-identical (packing the halves in the wrong order breaks 99.4% of trace positions, so the branch is reached), but pp512 moved within noise in both directions and decode read 0.35% lower in five pairs.

## Step 63: paged split attention takes its split count at runtime

The recurring low c=8 run (640 to 690 tok/s against 760 to 775) happens exactly when the server log shows a decode graph captured for batch 7: one request of a wave arrives after the other seven have started decoding. A client that sends seven requests and then one more 300 ms later, against a fresh server, reproduces it: the first 7+1 wave stalled 2967 to 3473 ms between two tokens, and the first wave at an unseen batch size of 5 or 3 stalled 3.4 and 6.0 s, while a repeat of either pattern stalled only 94 to 224 ms (the late prompt's own prefill).

The stalls are NVRTC compilations. The paged split attention kernels (`paged_decode_split_tcr`, `_fp8`, and the combine) took the split count as a template argument, and the split count follows the batch size and KV tier (`sm_count / (head blocks x rows)`), so every new combination compiled a new split and combine kernel, 1.3 to 1.6 s each, inside a decode step; the PTX cache held 20 `tcr` and 48 `fp8` variants. The split count is only a loop bound and an index stride, so it now comes from the grid (`gridDim.y`) in the split kernels and from the partials' shape in the combine, and it is no longer part of the cache key: one kernel per head dim serves every batch size.

The logit trace at eight rows through the FP8 pool is byte-identical to the template version; reading one split too many (`gridDim.y + 1`) aborts the trace, so the kernel is the one run. `paged_decode_split_matches_the_gathered_window` and `paged_decode_split_fp8_is_bit_identical_to_its_decoded_values` pass. The repro on a second server start (kernels cached once): first 7+1 wave 297 ms, unseen batch sizes 6 and 2 at 186 and 209 ms.

Serving 512x128 c=8, each run with an empty PTX cache (`MLX_PTX_CACHE_DIR`), as a newly deployed server sees it:

| Arm | runs (tok/s) | 7+1 waves |
|---|---|---|
| split count as template argument | 301.9, 774.1, 774.8, 768.2 | run 1 (TTFT 1348 ms, p99 5270 ms) |
| split count at runtime | 769.5, 775.1, 769.6, 769.4 | none |

A late request still costs its wave one prefill and a batch-7 graph capture (about 30 ms), which SGLang avoids by padding to captured batch sizes; Gemma 4 rows keep model-owned layer state, so mlxcel's decode padding does not apply to them yet. The `rs` arm also carried the parked quantization change.

## Step 64: top-k sampling selects by merging, not by sorting whole slices

The serving decode step's exclusive-time attribution against SGLang (Step 63 profiles) put sampling at 256 us per step at batch 8 against SGLang's 59 us: `topk_sample_partial` 185 us and `topk_sample_finish` 71 us. The partial kernel bitonic-sorted every 4096-entry slice in full with a block barrier per stage (78 stages), and the finish kernel sorted all 64 x 64 candidates again, although only the best 64 of each were ever read.

`src/lib/mlxcelverse/kernels/sampling_topk.cpp` now has each warp sort its 256 entries with warp barriers only, then merges the sorted runs pairwise down to one, keeping the best K at each level (a run's best K against the other's reversed best K forms a bitonic sequence holding the K best of both; six half-cleaner stages order it). The finish kernel receives runs that are already sorted and only merges. The comparator is the full sort's (value descending, index ascending), so the selected K and their order are unchanged and so are the drawn tokens. `MLXCEL_TOPK_FULL_SORT=1` keeps the old kernels. This is the shared sampler, so every model that samples with top-k on CUDA gets it.

- Exactness: `topk_merge_path_draws_what_the_full_sort_draws` draws under one seed with both paths over vocab 3000, 20000 and 262144, on rows of 64 repeated levels so index tie-breaks decide places inside and at the edge of the top K. The tokens match byte for byte. Negative control: merging each run against the other's unreversed list fails the test.
- Reach and kernel time (nsys, serving 512x128 c=8): `topk_sample_partial_merge` 84.2 us and `topk_sample_finish_merge` 17.4 us at batch 8, against 185.2 and 70.9 us before. Sampling is 102 us per step, down from 256.
- Serving: c=1 TPOT 7.33 to 7.24 ms. At c=8, unsplit runs went from 767 (full sort) to 779 to 786 tok/s, TPOT 9.21 to 8.98 to 9.04 ms. The interleaved A/B also had 7+1 split runs on both arms (657, 673 full sort; 686, 666 merge). Step 65 is the cause and the fix for those.

## Step 65: a contended prefill no longer cuts off a sliver tail

The split runs that Step 63 did not remove came from the scheduler, not from compilation. With scheduler debug logs on, the late request of a split wave had 526 prompt tokens and was admitted while seven others decoded, so the contended chunk (512) cut it into 512 + 14. The 14-token piece then waited the prefill grant interval of 16 decode ticks (`prefill_grant_wait=16`, about 130 ms) before it ran, and the request finished that much behind its wave. Each later wave inherited the offset as a 7 + 1 split, with one row decoding alone at the end.

`PrefillChunkPolicy::chunk_for_span` (shared, `src/lib/mlxcel-core/src/prefill_plan.rs`) now returns the alone chunk while others decode when the remaining span is at most one and a half contended chunks, so a prompt just over 512 runs as one piece and a long prompt's last piece is never under half a chunk. The scheduler's prefill plan uses it (`prefill_chunk_for_seq`). An explicit `--prefill-chunk-size` pins both states and is still honored as given. The 8192-token ITL protection from PR #2226 is unchanged, since that path still cuts 512-token pieces until the last 768.

- Late-request repro (7 requests, then an 8th 300 ms later, 526-token prompts, 128 tokens out, 4 waves, 2 servers per arm): the late request finished 123 to 214 ms after the other seven before and 73 to 97 ms after, and the wave took 1515 to 1705 ms before and 1371 to 1421 ms after.
- Serving 512x128 c=8, five interleaved runs per arm: 778.0 to 790.2 tok/s with the rule, 778.8 to 787.7 without. None of these ten runs split, so they show no regression but not the fix; the repro above does.
- Tests: `contended_chunk_does_not_cut_a_sliver_tail`, and the scheduler test that pinned 512 + 512 + 512 + 1 for a 1537-token prompt now expects 512 + 512 + 513.

## Step 66: per-head norm and RoPE in two launches

Per decode step at batch 8 (serving nsys, Step 64 binary), Gemma 4 31B ran 181 `rms_norm_small` launches (q, k and v head norms, 675 us), 100 `rope` and 20 `rope_freqs` launches (486 us), and the contiguous copies in front of them. Every one is a 2 to 7 us latency-bound kernel on a few hundred head rows.

`src/lib/mlxcelverse/kernels/head_norm_rope.cpp` (shared, `mlxcel_core::layers::head_norm_rope_batched`) takes the projection's `[B, 1, H * D]` column slices as they are, normalizes each head row with MLX's `rms_norm_small` reduction order and rounding, rotates it from shared memory with MLX's `rope` expressions, and writes `[B, H, 1, D]`. The angle table is computed once per block. Gemma 4's batched decode (`Attention::forward_batched_decode`) uses it; `MLXCEL_HEAD_NORM_ROPE=0` restores the separate ops.

Two findings shaped it:

- **Exactness.** NVRTC contracted `x1 * sin + x2 * cos` into a different fma than nvcc does in MLX's kernels, which moved 4 of 65536 elements by one bf16 ulp and was enough to flip 15.6% of decided positions in the batched trace. The kernel now spells the contraction out, and MLX's one-row `rope_single` contracts the second output the other way round from the batched `rope`, so batch 1 without a table takes that form (`SingleRow`). `head_norm_rope_matches_the_separate_ops` requires every element to match (bf16 and f16, batch 1, 3 and 8, head dims 128, 256 and 512, base and frequency-table rotation). The batched paged-decode trace (256 positions, 8 rows) is byte-identical to `MLXCEL_HEAD_NORM_ROPE=0`. The unpinned version that changed the trace is the negative control and shows the path is reached.
- **Launch split.** One launch for q, k and v cut 224 kernels per step but made the step slower (7864 to 8070 us). The q, k and v projections run on three streams, the q GEMM is the longest (25 us against 16), and the key path had been running beside it. With one launch, everything waited for all three. Now there is one launch for q and one for k and v (7930 us), and the shared angle table took the q launch from 6.8 to 3.2 us (7712 us).

- Serving 512x128 c=8, same binary, 4 interleaved runs: 792.2 to 800.2 tok/s on, TPOT 8.84 to 8.90 ms, against 780.8 to 786.3 off, TPOT 9.02 to 9.04 (the first off run, 763.3, is left out of the range). c=1 TPOT 7.23 against 7.24 ms.
- nsys step median: 7864 us (Step 64) to 7712 us.

## Step 67: fp8 encode inside the KV row scatter

With the fp8 KV cache, every batched decode write ran `to_fp8` on the new key and value rows (one `unary_v` launch per side and layer, 120 per step at batch 8, 2.3 us each) and then the in-place row scatter. The scatter now takes the bf16, f16 or f32 rows and writes E4M3 bytes itself (`mlxcel_kv_scatter_rows_fp8_*` in `kv_inplace_scatter.cpp`, the same `__nv_fp8_e4m3(x).__x` conversion MLX's `ToFP8` uses), so one launch replaces two. `PagedBlockPool::write_decode_rows` takes this path when both sides are fp8 and the layer's scale is 1; a scaled layer keeps encoding first. `MLXCEL_KV_SCATTER_FP8_ENCODE=0` restores the separate cast.

- `write_decode_rows_encodes_fp8_as_the_per_row_write_does` (bf16, f16, f32 sources) compares the pool bytes against per-row writes. With a fresh PTX cache, an arm that encoded E5M2 instead failed it, so the test reaches the new kernel. (With the old cache the stale module was served and the broken arm passed: the module name changed to `mlxcel_kv_scatter_rows_v2` for that reason.)
- The batched paged-decode trace (256 positions, 8 rows, fp8 KV) is byte-identical to the Step 66 separate-op reference.
- nsys at c=8: `unary_v` 120.3 to 7.3 launches per step; the step median moved 7712 to 7699 us.
- Serving 512x128 c=8, same binary, three interleaved pairs: 793.7, 803.6, 802.5 tok/s on (TPOT 8.78 to 8.87 ms) against 781.6, 801.1, 789.0 off (TPOT 8.85 to 8.95). A first A/B run beside a logit trace on the same GPU is discarded.

## Step 68: head norm and RoPE kernel on prefill chunks

The Step 66 kernel now takes `[B, L, H * D]` projections and puts token `t` of row `b` at position `offsets[b] + t`. Gemma 4's uniform path in `Attention::forward` (prefill chunks, no per-row or tree positions) calls it through `fused_uniform_heads`; the per-row, tree and row-rope verify paths keep the separate ops. `head_norm_rope_matches_the_separate_ops_over_a_prefill_chunk` compares it with the scalar-offset `fast::rope` and the proportional rope the prefill path uses (L 526 and 77, head dims 256, 512 and 128, bf16 and f16, every element equal).

- Logit trace, 1024-token prefill chunks: on and `MLXCEL_HEAD_NORM_ROPE=0` byte-identical (2048 positions). Negative control (the angle of token `t` doubled, decode untouched): 41.4% of argmaxes moved, perplexity 5298 to 9865, so the prefill path runs the kernel. The batched decode trace stays byte-identical to the Step 66 reference.
- Prefill GPU time per 526-token prompt: norm plus rope 7.53 to 7.14 ms by kernel sum, but the prefill step's wall time did not move (33.1 ms on both). In prefill these launches run beside the k and v projection GEMMs on other streams, so their duration is shared SM time rather than critical path. The kernel stays for its launch count (two launches per layer instead of five to seven).
- Several heads per block (`HeadsPerBlock` 8, one angle table per token group) made it slower (kernel sum 4.80 to 6.05 ms) and was reverted.

## Step 69: prefill host time (negative results)

A prefill step at c=8 (one 526-token prompt plus the decode rows beside it) took 33 to 35 ms of wall time with the GPU busy for 26 ms. Most of the idle time sits before the prefill's first kernel: the scheduler thread made no CUDA call for 3.1 ms (graph build measured at 1.8 to 2.0 ms with a temporary timer around `engine.prefill`, the rest admission and piece setup), then spent 1.4 ms encoding the first CUDA graph, including a 0.4 ms `cudaGraphExecUpdate`. Three attempts to overlap that with GPU work:

- `MLXCEL_PIPELINE_GRANULARITY=block:8` (existing `pipeline_hint`) also splits decode and broke the decode step graphs: 596 and 582 tok/s against 793 and 802.
- A prefill-only variant (`async_eval` of the hidden state every N layers at 64 rows or more, parked as `parked/gemma4-prefill-layer-eval.patch`): every 8 layers 805 and 805 tok/s, every 15 layers 808 and 808, off 797 and 806. Prefill-step idle stayed between 7.5 and 8.8 ms on every arm.
- `MLX_MAX_OPS_PER_BUFFER`: 50 gave 808.5 and 807.1 tok/s, 300 gave 797.9 and 805.5, the default (100 on B200) 801.2 and 802.5. Left at MLX's default.

The ceiling of this work is about 4.5 ms per prefill, about 3% of a c=8 wave; the larger gap is the prefill's GPU work (26 ms per prompt against SGLang's 12 ms when it prefills eight prompts as one batch).

## Step 70: GPU outputs no longer reuse host-touched buffers; cohort prefill rechecked

**Allocator.** Chasing a fused-kernel launch that took 1.0 to 3.1 ms in its parity test (18 us when run alone) found the cause outside the kernel. Reading an array on the host (`Buffer::raw_ptr`) moves its device buffer to unified memory; once freed it goes back into the buffer cache, which matches on size alone, so a later GPU output could be handed that buffer and its kernel wrote into managed pages sitting on the host. After one parity check, MLX's own `copy_v` and `rbitsc` launches took 1 to 7 ms. The f16 variant had looked 100x slower than bf16 only because it ran second: with the dtype order swapped the bf16 launches were the slow ones, and alone both take about 20 us. The CUDA allocator overlay now frees such a buffer (unified, a page or more) instead of serving a GPU output from it; host requests still reuse unified buffers. `UnifiedAllocStats::dropped` counts the drops.

- `a_gpu_output_never_reuses_a_buffer_a_host_read_moved`: fails with the check disabled (`dropped` stays 0).
- Kernels over 0.5 ms in the head norm and RoPE tests: 25 (51 ms) to 0.
- Serving 512x128 c=8 does not read large arrays on the host, and is unchanged: 800.2, 801.7, 794.7 tok/s against 793.7, 794.5, 797.4.
- Two leads that turned out wrong on the way: copying the kernel's `offsets` into device memory and making the proportional RoPE table device-resident (`device_resident`) changed neither the slow launches nor MLX's `rope_freqs` (48.6 against 51.5 us), so both were reverted.

**Cohort prefill** (`MLXCEL_GEMMA4_COHORT_PREFILL=1`, Step 59) rechecked on the Step 68 code, three interleaved pairs: 811.3, 770.6, 776.2 tok/s on against 797.1, 803.0, 795.9 off. TPOT improves on every run (8.54 to 8.67 against 8.81 to 8.86 ms) and TTFT worsens (172 to 225 against 150 to 157 ms, p99 up to 459). Under nsys the cohorts were 4, 3 and 1 prompts, and a cohort of four kept the GPU busy about 100 ms, 25 ms a prompt against about 26 alone: per prompt the bf16 GEMMs fell from 7.6 to 5.8 ms and the W4A4 GEMMs from 5.8 to 3.9 ms, while attention, padded to the longest prompt, rose from 2.1 to 3.8 ms. It stays opt-in.

## Step 71: multi-row causal prefill folds the batch into the heads

The cohort profile of Step 70 put attention at 3.8 ms a prompt against 2.1 alone, with nothing overlapping the kernels. In isolation, cuDNN's causal SDPA at `B = 4` took 5 to 12x one row's time for 4x the work: 388 against 30 us at head_dim 256 (32 query heads, 16 KV heads, 526 tokens) and 540 against 73 us at head_dim 512. `causal_attention` now runs a multi-row, multi-token causal call on CUDA as one row whose heads are the rows' heads side by side (`[B, H, L, D]` to `[1, B*H, L, D]`, keys and values likewise). Query head `b*H + h` still reads key head `b*Hkv + h/(H/Hkv)`, so each row's GQA pairing is unchanged and the output is bit-identical. Being in the shared function, it applies to every family whose batched prefill takes the maskless causal route; `MLXCEL_SDPA_BATCH_FOLD=0` turns it off.

- `a_batched_causal_prefill_matches_each_row_alone` (bf16, head_dim 128/256/512, with and without a cache offset): bit-identical; it fails when the fold pairs the wrong key heads.
- Batched logit trace (`lt66_off`): byte-identical.
- Folded in isolation: 71 us (head_dim 256) and 245 us (head_dim 512) at `B = 4`.
- In the cohort (nsys, 512x128 c=8): sliding SDPA 231 to 67 us at four rows and 265 to 55 us at three; global 427 to 233 and 335 to 175 us.
- Serving with cohort prefill on, six runs: 721.9, 803.6, 818.4, 798.5, 777.6, 792.7 tok/s (mean 785.5), TPOT 8.47 to 9.08 ms, TTFT 167 to 246 ms; without the fold (three runs) 790.9, 768.0, 785.6. Cohort off: mean 792.4, TPOT 8.82 to 9.05, TTFT 151 to 172. The cohort's TPOT gain is real, but its TTFT cost still outweighs it, so it stays opt-in. The first run of each arm was low on every arm.

## Step 72: where cohort prefill pays (prefill-heavy load)

With Step 71 in, the cohort leaves the GPU busy 5848 ms over the 512x128 c=8 run against 6055 ms without it, about 5 ms a prompt, and the scheduler holds no request back to form one (it drains whatever the prefill queue holds). On a prefill-heavy load (512x2, c=8, two runs each) the cohort serves 30.04 and 32.58 req/s against 28.71 and 27.84, 10 to 15% more prompts a second, at a mean TTFT of 176 and 158 ms against 146 and 151 ms: every row of a cohort gets its first token when the whole cohort finishes. At 512x128, prefill is about 16% of GPU time, so the same saving is worth about 2%, inside the run-to-run spread: leaving out each arm's first run, 798.2 tok/s on against 797.9 off (Step 71 runs). It stays opt-in: it helps prefill-bound serving and costs TTFT at low load. 512x1 cannot be measured with `serving_compare.py`, which rejects a cell with no decode steps.

## Step 73: prefill head norm and RoPE kernel (negative results)

Per-prompt prefill kernel time in the 512x128 c=8 profile, by category over 38 single prefills of about 525 tokens: bf16 GEMMs (the unquantized attention projections) 7.6 ms, norms 6.5 ms, copies 2.5, cuDNN attention 2.1, activation FP4 quantization 2.0. The fused head norm and RoPE's average (47 us for the sliding queries) is inflated by launches that overlap the key and value GEMMs on other streams; its median is 21 us, and at 0.8 TB/s it is still about twice MLX's own elementwise kernels at this size (11 us for a multiply over the same slice). Three attempts, none kept:

- Fused QKV projection (`MLXCEL_GEMMA4_ENABLE_FUSED_QKV=1`, already in the tree): reached (one N = 16384 GEMM per sliding layer), byte-identical batched logit trace, but 123.5 us against 125.8 for the three GEMMs at 1024 tokens; the bf16 GEMMs already run at about 65% of peak at that size.
- Cosine and sine out of the kernel (replaced by constants, wrong output, timing only): no change, so the angles are not the cost.
- One warp per head row, four rows per warp, all loads issued first (parked as `head-norm-rope-warp-per-row.patch`): bit-identical but slower at every shape (sliding queries 21 against 19.5 us, global keys and values 19.7 against 8.5 us, both with device offsets).
- Device-resident RoPE offsets (`rope_offsets_array` as a lazy GPU copy instead of a host array): in the standalone probe the host-resident offsets cost the kernel 5 to 9 us a launch, and the copy removed it; logit traces stayed byte-identical. Serving was unchanged (793.7, 804.5, 786.4 against 796.7, 791.7, 800.5 tok/s; the kernel medians 21.0 and 21.3 us before and after), because its prefill offsets are already in device memory. Reverted.

## Step 74: SGLang's prefill batch limits (negative result)

SGLang puts no row cap on a prefill batch (`prefill_max_requests` defaults to unset) and bounds it by tokens only: `max_prefill_tokens` 16384, and on a GPU with more than 160 GB `chunked_prefill_size` 16384 (`memory_hook.py`; Gemma 4 has no override). mlxcel's defaults are `--max-batch-prefill 4` and a derived 4096-token budget. Matching SGLang (`--max-batch-prefill 64 --max-batch-prefill-tokens 16384`, cohort prefill on in both arms) is reached: the debug log of a 512x2 c=8 run shows cohorts of 7 rows padded to 526 and 527 tokens, after a first request that prefills alone. It is slower on both loads (two runs each, interleaved): 512x2 serves 28.36 and 24.40 req/s at a mean TTFT of 231 and 269 ms against 32.09 and 27.16 req/s at 158 and 189 ms; 512x128 gives 747.6 and 800.3 tok/s (TPOT 8.41, 8.09 ms; TTFT 293, 246 ms) against 789.7 and 805.1 (TPOT 8.63, 8.49; TTFT 194, 186). The lower TPOT does not make up for every row of a 7-row cohort waiting for the whole forward. SGLang's lower prefill cost per prompt therefore does not come from its larger prefill batches; at our kernel costs a 4-row cohort is the better setting. Defaults unchanged.

## Step 75: prefill sandwich norms with one thread per lane (negative result)

The fused sandwich norms take about 19 us at 525 rows in serving (medians: add_scale_norm 19.8 us, add_norm 18.7 us), about 1.1 TB/s for the four 5.6 MB rows they move. They run one 768-thread block per row, a thread per 16-byte vector, and stage the row in shared memory so 128 threads can sum it in MLX's lane order. A second layout for 64 rows and above gave each of 128 threads its six vectors in registers, summed in the same order, without the staging or its barrier. It is bit-identical (the parity tests, now extended to 64, 525 and 2100 rows and to 1024, 2560 and 8192 widths, pass; reversing the lane order fails them at every multi-row size), and the batched and 1024-token prefill logit traces stay byte-identical. It is slower: add_scale_norm 23.6 us and add_norm 23.0 us at 525 rows, c=8 throughput 795.1 and 789.8 tok/s against 797.0 and 805.8 (512x2: 28.71 and 27.33 against 28.55 and 27.91 req/s). Parked as `gemma-norm-lane-per-thread.patch`; the extended tests stay. Step 77 found the two costs behind the loss and adopted the layout.

## Step 76: prefill copies (cuDNN bucketing pads and 16-byte strided copies)

About 2.6 ms of each prompt's prefill GPU time is copies. A DOT export of one Gemma 4 layer's prefill graph shows one graph-level copy, the transpose and reshape of the attention output before `o_proj`; the q-sized copy before attention comes from inside the cuDNN SDPA primitive. That is the prefill length bucketing of Step 59: q, k and v are copied into buffers padded to the next multiple of 128 rows, the tails are zero-filled, and the output is copied back. All of these ran as MLX's general strided copy, `copy_gg_nd`, at four elements (8 bytes) per thread: 5.8 us for a sliding layer's q pad (0.6 to 1.5 TB/s) and 6.3 us for a 942 KB zero tail (0.15 TB/s), because a fill's input stride is 0.

Turning the bucketing off (`MLXCEL_SDPA_PREFILL_BUCKET=0`) removes the pads: 512x2 c=8 served 31.19 and 30.03 req/s against 27.53 and 29.13, and 512x128 803.0 and 807.2 tok/s against 803.6 and 795.0. But the bucketing exists for host time: in a probe, each new prompt length costs 36 ms of cuDNN plan building at head dim 512 without it, against 0.5 ms with it, and the benchmark's prompts are all 525 or 526 tokens, so it never pays that cost. It stays on. cuDNN's dynamic-shape mode with a kernel cache, which would build one plan for all lengths, is refused by the prefill engines on this install (cuDNN 9.26, frontend 1.16): "This engine currently does not support dynamic shape: CUDNN_SDPA_FORT_NATIVE_SDPA_10X_RUNTIME_FUSION_ENGINE".

The kept change is in the shared copy (overlay `copy/copy_general.cu`, every model on CUDA): a same-dtype strided copy whose output's last axis is contiguous and a whole number of 16-byte vectors, and whose input's last axis is contiguous or broadcast, moves one 16-byte vector per thread. In the serving profile the q pads went from 5.8 to 3.2 us and the zero tails from 6.3 to 4.3 us, and all copy kernels together from 173.1 to 142.8 ms over the run, about 0.8 ms a prompt. `half_precision_strided_copies_match_the_f32_copy` compares bf16 and f16 transposes, slices (one starting off a vector boundary), pads and broadcast fills against the f32 copy bit for bit, including widths that are not a whole number of vectors; launching a four-element kernel in place of the wide one fails it (pad), and doing that for broadcast inputs only fails the fill case. Both logit traces (batched and 1024-token prefill) stay byte-identical. Serving, two interleaved runs: 512x128 c=8 805.3 and 803.8 tok/s against 796.8 and 799.1 (TTFT 148.6 and 149.2 ms against 156.8 and 152.5); 512x2 28.07 and 28.91 req/s against 28.55 and 29.28 (within noise).

The pads remain, as copies. Removing them needs the producers (the head norm and RoPE kernels) to write into bucket-padded buffers that SDPA can take without a copy.

## Step 77: prefill sandwich norms, lane layout with lazy weights and one block per row

Step 75's one-thread-per-lane layout lost because of two costs that had nothing to do with the layout. First, each thread loaded both norm weight vectors for all six of its chunks up front, so a thread held four rows of vectors in registers. Second, the kernel read the row count from `h_shape` and strided over rows with the grid capped at 1024 blocks. A standalone probe (bf16, 5376 wide, B200) separates the costs. With the grid set to exactly one block per row, and the row count taken from `gridDim.x`, add_norm at 525 rows went from 16.4 to 9.5 us in the lane layout, while the 768-thread layout stayed at 15.6 us. The weights are now loaded where they are used, so a thread holds two rows of vectors, and the second pass writes over the input registers. At 4096 rows the lane layout takes 84.7 us against 125.6. The change is in the shared kernel (`gemma_norm.cpp`, used by Gemma 4's `finish_layer` and by any model that calls `gemma_norm_add_norm`, `gemma_norm_add_scale` or `gemma_norm_add_scale_norm`). The lane layout applies from 64 rows (`MLXCEL_GEMMA_NORM_LANE_ROWS`, 0 keeps one vector per thread). Decode keeps the 768-thread layout and also gains from the exact grid: 4.9 against 5.3 us (add_norm) and 5.7 against 6.0 us (add_scale_norm) in the serving profile.

The parity tests (64 to 2100 rows, 1024 to 8192 wide, bf16 and f16) pass bit-identically, and both logit traces (batched and 1024-token prefill) stay byte-identical. Reading the second norm's weight from chunk 0 for every chunk fails the tests at every multi-row size (about 20% of the outputs identical). In the 512x128 serving profile, the sandwich norms at 525 and 526 rows take 13.4 to 13.9 us against 18.7 to 19.8 us, and 72.0 against 100.3 ms over the run. Serving, two interleaved runs against the Step 76 binary:

- 512x128 c=8: 803.1 and 809.2 tok/s against 803.2 and 803.3 (TPOT 8.80 and 8.75 against 8.82 and 8.80 ms).
- 512x2 c=8: 29.98 and 29.71 req/s against 28.12 and 29.42 (TTFT 139.7 and 140.8 against 149.9 and 143.3 ms).

The Step 75 parked patch is superseded and removed.

## Step 78: prefill SDPA without the q pad and the output copy-back

The cuDNN prefill bucketing of Step 59 copied q, k and v into buffers padded to the next multiple of 128 rows, and then copied the first rows of the padded output back out. Two of those copies need no new contract, and both are now gone in the shared CUDA SDPA overlay (`scaled_dot_product_attention.cpp`, every model that reaches cuDNN prefill bucketing):

- The output is returned as a view of the padded buffer's leading rows, with its strides, instead of a copy. The consumers already take strided inputs; the usual one, the transpose to `[B, L, H, D]` before the output projection, copies anyway.
- q is read in place when it is a leading slice, at offset 0, of a buffer of exactly the bucket's rows. Its padding rows need no contents, because attention is row-wise in q and those rows reach only output rows the call never returns. The overlay exports `mlxcel_sdpa_prefill_rows(len)`, the one place that knows the bucket. The shared head norm and RoPE kernel (`head_norm_rope.cpp`, CUDA builds) allocates its prefill q output with that many rows and returns the leading `len` rows. Its padding blocks write nothing. `MLXCEL_HEAD_NORM_ROPE_PAD_Q=0` writes exact rows.

k and v are still copied. Every query reads their padding rows, and a NaN there turns into one through the zero softmax weight (0 times NaN). The overlay cannot prove that a buffer's tail is zero, nor that it is free to zero: a rotating cache's tail holds live keys. Dropping those copies needs an explicit producer contract, which is still open.

The 1024-token prefill trace does not reach the padding (1024 is a whole bucket), so the check uses 1000-token chunks (1001 rows with BOS, bucket 1024). That trace is byte-identical with the q pad on and off, and also byte-identical to bucketing off. A profile of it shows the q pad copy (`copy_gg_nd`, 1001 blocks, 7.5 us per layer) only with the pad off. Writing the padded q with the unpadded row stride, so rows land at the wrong offsets, changes the trace. The bucketing, head norm and causal attention tests pass (62).

The serving profile (512x128 c=8) has copy kernels down from 146.6 to 92.2 ms over the run, and 6540 fewer copy launches. Serving, two interleaved runs against the Step 77 binary:

- 512x128 c=8: 815.9 and 811.1 tok/s against 800.8 and 805.5 (TPOT 8.70 and 8.72 against 8.82 and 8.76 ms; TTFT 143.2 and 147.8 against 152.6 and 151.5 ms).
- 512x2 c=8: 30.52 and 29.90 req/s against 28.54 and 30.15.

## Step 79: large prefill cohorts after Steps 77 and 78, and the activation quantization (negative results)

Step 74 found SGLang's prefill limits (64 rows, 16384 tokens, `MLXCEL_GEMMA4_COHORT_PREFILL=1`) slower than the default 4 rows. After the norm and copy cuts of Steps 77 and 78, the same comparison, five interleaved rounds on the Step 78 binary:

- 512x128 c=8: default 813.9, 809.4, 818.0, 806.4 and 809.3 tok/s (mean 811.4, TPOT 8.69 to 8.79 ms, TTFT 142 to 148 ms); large cohorts 803.2, 839.4, 781.8, 810.3 and 791.5 (mean 805.2, TPOT 8.13 to 8.36 ms, TTFT 183 to 251 ms).
- 512x2 c=8: default 30.73, 30.58, 29.16, 28.87 and 29.33 req/s (mean 29.73); large cohorts 36.98, 29.06, 29.28, 28.60 and 36.51 (mean 32.09).

Large cohorts now win decode (TPOT about 0.4 ms lower, because fewer prefill passes interrupt the decode batch) and lose TTFT. On 512x2 they are bimodal: two runs near 37 req/s and three near 29, which looks like whether the first wave of requests forms one cohort or several, and is worth tracing. Rounds 3 to 5 overlapped a build and, in round 5, a logit trace on the same GPU, so their absolute values carry that noise. The default stays at 4 rows.

The static NVFP4 activation quantization of the W4A4 MLP (`mlxcel_nvfp4_quant_static`, GeGLU form) takes 52 to 54 us at 1001 rows (21504 wide, 86 MB read), about 1.7 TB/s, against 2.5 TB/s for MLX's `rms_norm` at a similar size. Two attempts left it unchanged: an exp-based tanh (so it is not bound by the tanh), and four groups per thread with every load issued first, which was bit-identical (all three logit traces) at a quarter of the grid (so it is not bound by loads in flight either). ncu could not profile it (the process exits under replay), so the limit is still unexplained; candidates are the one-byte scattered block-scale stores. Neither change is kept.

## Step 80: admit a burst together after an idle wake (shared scheduler)

SGLang's c=8 512x128 row has a p99 TTFT (176 ms) within 5% of its mean (168 ms) and a TPOT of 7.60 ms. All eight requests of a wave are prefilled together, and decode then runs 128 steps uninterrupted. mlxcel's TPOT of 8.7 ms includes prefills cut into decode, because its waves come apart. Once the scheduler is idle, it blocks in `recv`, which returns on the first request of a burst, and the next tick prefilled that request alone while the other seven were still arriving. A closed-loop client whose requests all finish on one decode step resubmits them together, so one solo prefill split every later wave too. That is also why Step 79's large cohorts were bimodal on 512x2.

The shared scheduler (`src/server/batch/scheduler/admission.rs`, every model) now keeps receiving after an idle wake, while requests arrive within `MLXCEL_ADMISSION_COALESCE_US` (default 5000) of each other, for at most four gaps. When rows left the batch within the last second, the window also stops once it holds as many requests as rows that left within 50 ms of the last one. So a lone client, whose last batch was one row, never waits. A cold wake (the first burst of a run, or after a pause) runs on the gap alone. That wake is the one that matters: a version that waited only on the count never opened a window for the first wave, split it, and served 751.4 and 808.4 tok/s. A busy scheduler is unchanged, because its next drain comes a whole step after the first arrival.

Measurements (two or three interleaved runs each):

- 4-row prefill batches (default) with a 2 ms window: 816.2 and 811.5 tok/s against 815.3 and 814.3. Eight requests still split into two batches of four, so the window alone changes nothing.
- 2 ms window with large cohorts (64 rows, 16384 tokens, `MLXCEL_GEMMA4_COHORT_PREFILL=1`), 512x128: 847.3, 851.9, 800.7 and 843.0 tok/s (TPOT 7.91 to 7.98 ms). On 512x2 it lost the wave in two of four runs (24.50 and 30.03 req/s against 37.81 and 38.20).
- With large cohorts, the gap sweep on 512x2 gave 37.47 and 36.35 req/s at 5 ms, and 36.48 and 36.50 at 10 ms; 512x128 gave 841.9 and 842.4 at 5 ms, and 843.0 and 841.4 at 10 ms.
- Final rule (5 ms default, count after a recent wave, gap alone when cold) with large cohorts: 512x128 844.5, 844.5 and 844.7 tok/s (TPOT 7.92 to 7.94 ms, TTFT 199.5 ms, p99 211 to 215 ms); 512x2 36.00, 30.52 and 37.56 req/s.
- c=1 512x128 against the merged binary without the window: TTFT 44.7, 45.4 and 45.4 ms against 45.3, 44.8 and 47.3; throughput 134.9, 134.6 and 134.9 against 135.6, 135.3 and 135.0 tok/s.

With large cohorts, mlxcel is now at 844.5 tok/s against SGLang's 900 to 903, from about 811 before. TPOT is 7.93 against 7.60 ms, and TTFT 199.5 against 168 to 171 ms; the remaining gap is the eight-row prefill itself. Large cohorts stay opt-in for now. On 512x2, one run in three still loses the wave, and the decision belongs with a c=1 and mixed-length check.

## Step 81: cohort prefill and SGLang-sized prefill caps by default

With Step 80's window keeping waves whole, large cohorts were checked against the defaults on more shapes (Step 80 binary, two runs each):

| Shape, concurrency | Default (4 rows, 4096 tokens) | Cohorts (64 rows, 16384 tokens) |
|---|---|---|
| 512x128 c=1 | 134.8 and 134.8 tok/s, TTFT 45.4 and 44.9 ms | 134.6 and 134.8 tok/s, TTFT 44.8 and 45.2 ms |
| 512x128 c=16 | 1136.6 and 1152.0 tok/s, TPOT 11.92 and 11.83 ms, TTFT 278 and 266 ms | 1128.9 and 1158.0 tok/s, TPOT 10.87 and 10.71 ms, TTFT 425 and 397 ms |
| 2048x128 c=8 | 211.6 and 211.7 tok/s, TTFT 2926 ms | 388.5 and 388.4 tok/s, TTFT 1005 and 1003 ms |

The 2048-token case is the striking one. Under the default caps, eight 2048-token prompts do not fit one batched prefill, so they are prefilled one by one in contended 512-token chunks between decode steps. The last prompt of a wave waits almost 4 s.

Both changes are now defaults:

- Gemma 4 prefills cohorts by default (`MLXCEL_GEMMA4_COHORT_PREFILL=0` turns it off; text and VL).
- The shared model worker gives any model that supports both batched prefill and padded cohorts SGLang's per-forward limits: 64 rows and 16384 tokens (`prefill_cohort::resolve_prefill_caps`). It does so only when `--max-batch-prefill` is at its default and neither `--max-batch-prefill-tokens` nor `MLXCEL_MAX_BATCH_PREFILL_TOKENS` is set. `MLXCEL_PREFILL_COHORT_CAPS=0` keeps the old defaults. Gemma 4 is the only such model today.

Greedy output with the new defaults matches cohort prefill off plus the old caps: 8 concurrent requests of 96 tokens, two rounds each of ragged and equal-length prompts, 32 of 32 identical.

Default-settings serving, the merged binary before Step 80 against this step, two interleaved runs:

- 512x128 c=8: 846.3 and 845.1 tok/s against 796.2 and 806.3 (TPOT 7.90 and 7.93 against 8.81 and 8.76 ms; TTFT 199 against 160 and 152 ms; p99 TTFT 212 against 334 and 270 ms).
- 2048x128 c=8: 389.7 and 391.3 tok/s against 214.6 and 213.3 (TTFT 1001 and 1000 against 2886 and 2901 ms).
- 512x2 c=8: 37.42 and 37.38 req/s against 29.01 and 29.34.
- 512x128 c=1: 135.1 and 134.9 tok/s, TTFT 44.9 and 45.1 ms.

Against SGLang (903.5 and 900.1 tok/s, TPOT 7.60 ms, TTFT 168 to 171 ms at 512x128 c=8), the default server is now at 94%. The remaining gap is the eight-row prefill (TTFT 199 against 170 ms) and 0.3 ms of decode step.

## Step 82: batched cohort KV write into the pool (negative, parked)

A profile of the Step 81 defaults showed what follows an eight-row cohort prefill: the first row samples at once, and the other seven sample 50 to 60 ms later, after the GPU sits mostly idle (about 2 ms busy per 10 ms). In that window the host evaluates the cohort's K/V writes into the FP8 block pool. They are lazy until after the logits, and per row, layer and side they are a slice, a transpose, an FP8 encode, two reshapes and a `slice_update`: 960 `ConvertFP8`, 960 `Transpose`, 1440 `SliceUpdate` and about 7900 `gpu::eval` per wave.

The change wrote each layer's cohort in one functional `scatter_rows` per side and slab (the decode in-place scatter with copy-or-donate semantics, since fresh and recycled rows must not be written in place), keeping the per-row bookkeeping. Pool bytes and gathers matched the per-row write in unit tests, which failed when the pairs were corrupted. Greedy output was 32 of 32 identical on the checkpoint.

It made things worse in three forms:

| Form | 512x128 c=8 tok/s | TTFT ms | Note |
|---|---|---|---|
| Step 81 | 842.2, 844.4, 841.5, 844.6 | 200 to 204 | |
| Batched write, one-byte scatter kernel | 817.9, 817.3 | 243 | scatter 77 us a side and layer (0.2 TB/s) |
| Plus 16-byte vectorized scatter | 816.3, 815.1 | 242, 246 | kernel no longer visible; same TTFT |
| Plus explicit donation (no slab input registered) | 819.5, 806.0 | 239, 250 | |

At 2048x128 c=8 the batched write gave 381.1 and 378.9 tok/s against 386.8 and 390.6, and 512x2 gave 28.6 and 24.1 req/s against 30.6 and 37.2.

The profile explains part of it. The seven rows now sample 17.6 ms after the prefill instead of 56.6, and the first decode starts 30 to 35 ms after it instead of 51 to 76. But the span from the last decode of the previous wave to the next prefill grew from 34 to 36 ms to 61 to 130 ms, with 8 to 15 ms host stalls carrying no NVTX range. That pattern fits a full-slab copy (a fresh multi-hundred-megabyte allocation) when a slab cannot be donated, but it was not confirmed.

With the batched write off (the 16-byte kernels still on, used by decode), the binary matched Step 81: 844.0 and 843.1 tok/s, TPOT 7.93 and 7.95 ms. The patch was parked here; Step 83 found that the loss was host time staging the pair arrays, not slab copies, and landed it.

A side finding for anyone editing these kernels: MLX's CUDA JIT caches compiled modules on disk by module name. A negative control that edited the scatter kernel source still passed until the module name changed. Bump the module name (`mlxcel_kv_scatter_rows_v2`) with any kernel source change.

## Step 83: batched cohort KV write with reused pair arrays, and the admission window ignores warm-ups

Step 82's batched write lost because of host time, not slab copies. Two checks ruled the copies out: an in-place form of the write (no copy possible) served 823.2 and 814.7 tok/s against 849.2 and 846.2 for Step 81, the same loss, and its profile still showed the gap before each prefill growing. A timing trace of the scheduler and the cohort prefill (start, graph built, logits evaluated, each row finished) then split the eight-row cohort's host time:

| Phase | Step 81 (per-row write) | Step 82 (batched write) |
|---|---|---|
| prefill start to graph built | 12 ms | 127 ms |
| graph built to logits evaluated | 142 ms | 148 ms |
| logits to first row sampled | 37 ms | 5.6 ms |

Section timers inside `write_prefill_rows` put 28 to 104 ms of each cohort's build in one call: staging the `[n, 2]` int32 pair array for each layer and slab. Outside a decode step `stage_i32` builds the array from host data, which takes a fresh unified (`cudaMallocManaged`) allocation that the host then faults in page by page, about 67 KB a call and 60 to 120 calls per cohort. The CUDA API time in that window was only a few ms, which fits page-fault cost on the CPU rather than driver calls.

Every layer of a kind assigns its rows the same way, so the pairs repeat from layer to layer. `PagedBlockPool` now keeps the device arrays of the last four pair lists and reuses one when the next layer's pairs match exactly, so a cohort uploads a handful instead of one per layer and slab. The traced build fell to 6.7 ms (staging under 1.1 ms), and the first row samples 4 ms after the logits. Since the in-place form then matched the functional one (867.6 and 868.5 tok/s against 869.4 and 868.2), the functional `scatter_rows` stays and the in-place switch was dropped.

The same trace showed a second, smaller loss. As each request completes, the HTTP side sends a prompt-cache warm-up. A closed-loop client's eight warm-ups woke the idle scheduler about 8 ms before its next eight requests, opened the Step 80 window, counted as the burst, and cleared the finished-row count. The real requests then woke a cold window and waited out the full 5 ms gap after the last one. Only generation requests now open the window or count toward the burst (shared scheduler, every model); in the trace the window closed 0.7 ms after the first request instead of 5 ms after the last. On its own it measured 842.8 and 843.2 tok/s at 512x128 c=8, within noise of Step 81.

Measurements on the final binary, interleaved with Step 81:

| Shape | Step 81 | Step 83 |
|---|---|---|
| 512x128 c=8 | 846.7, 839.1 tok/s; TTFT 197.9, 206.6 ms | 867.1, 868.5 tok/s; TTFT 170.7, 169.5 ms |
| 2048x128 c=8 | 389.9, 391.6 tok/s | 394.5, 397.9 tok/s |
| 512x2 c=8 | 37.44, 30.58, 37.41 req/s | 41.67, 42.02, 42.10 req/s |
| 512x128 c=1 | 134.8 tok/s, TTFT 44.7 ms | 134.8 tok/s, TTFT 45.5 ms |
| 512x128 c=16 | 1149.8 tok/s, TTFT 435 ms | 1256.3 tok/s, TTFT 361 ms |

TTFT at 512x128 c=8 now matches SGLang's 168 to 171 ms, and 512x2 no longer drops a wave in any run. Throughput is 868 against SGLang's 900 to 903 tok/s, and the remaining gap is decode: TPOT 7.90 against 7.60 ms. Greedy output and the unit tests are covered in the commit; `MLXCEL_PAGED_PREFILL_ROWS=0` keeps the per-row write as the A/B arm.

## Step 84: decode beyond eight rows, and a narrow ring for multi-wave attention

**c=8 decode step against SGLang.** Under nsys, the median eight-row step is 7.68 ms for mlxcel and 7.49 ms for SGLang, and both GPUs are busy for all but 0.14 and 0.04 ms of it. Attributing each kernel's start-to-start time per step gives a net +180 us: NVFP4 gate+up +146, attention +145, the Gemma norms +130, `o_proj` +111 and down +48, against -212 for the q/k/v projections with their norm, RoPE and KV write, and -102 for the activation quantization. SGLang's kernels overlap their neighbours through programmatic dependent launch (734 overlapping starts a step against 304, and 30 against 100 us of sub-microsecond gaps); that is the parked Step 22 patch, worth about 70 us a step here.

Fewer pipeline stages for the 336-CTA gate+up GEMM (three CTAs an SM, so its 2.27 waves fit one) made it slower: 30.1, 26.3 and 24.6 us at three, four and five stages against 23.4 us at the automatic ten, and the step went from 7.68 to 8.12, 7.89 and 7.79 ms. The GEMM is limited per CTA by its pipeline depth, not by the partial last wave. Not kept.

**Beyond eight rows.** 512x128 against SGLang (one run each):

| c | mlxcel tok/s | SGLang tok/s | ratio | TPOT mlxcel / SGLang (ms) |
|---|---|---|---|---|
| 16 | 1256, 1296 | 1515 | 83 to 86% | 9.9 / 8.4 |
| 32 | 1902 | 2398 | 79% | 11.8 / 9.6 |
| 64 | 2402 | 3412 | 70% | 19.0 / 13.3 |

At c=64 the first run lost 222 of 256 requests to 503 "prefill queue full": the queue bound defaulted to 32 whatever `--parallel` said, and a closed-loop client resubmits a whole wave at once. The default is now the larger of 32 and the slot count (commit abc51245).

The decode step at 64 rows is 15.1 ms against SGLang's 11.0. The sliding-window attention took 85 us a layer (4.2 ms a step): 64 rows of about 580 FP8 tokens are 304 MB a layer, 43 us at 7 TB/s. The ring kernel's 227 KB of shared memory holds one CTA an SM, so 1024 CTAs ran in seven waves, each paying a CTA's fixed start (query and page loads, first copies) and end (merge, output). A launch of more than one wave now takes a narrow ring, four warps of two stages in 76 KB, three CTAs an SM:

| Ring at 64 rows | sliding layer | global layer | c=64 tok/s |
|---|---|---|---|
| eight warps, three stages (before) | 85.2 us | 51.5 us | 2349 |
| four warps, three stages | 78.5 us | 47.0 us | 2467 |
| two warps, three stages | 73.4 us | 72.4 us | 2393 |
| four warps, two stages (kept) | 67.6 us | 47.2 us | 2486 |
| two warps, four stages | 94.3 us | 71.8 us | 2291 |

Serving A/B on the final binary (`MLXCEL_PAGED_RING_NARROW=0` as the off arm, one run each):

| c | on | off | TPOT on / off (ms) |
|---|---|---|---|
| 8 | 868.1 | 867.8 | 7.92 / 7.90 |
| 16 | 1315.8 | 1260.6 | 9.67 / 9.88 |
| 32 | 1953.4 | 1874.2 | 11.62 / 11.88 |
| 64 | 2529.9 | 2475.6 | 17.64 / 18.54 |

Eight rows fit one wave and keep the eight-warp ring. A new test runs 40 rows (640 sliding and 160 global CTAs): RMS against the gathered window 3.246e-4 at head dim 256 and 3.218e-4 at 512, against 3.245e-4 and 3.217e-4 with the narrow ring off; templating the narrow launch with eight warps fails it at RMS 0.61. The logit trace cannot judge this change: its row zero takes the SDPA decode path, so a broken narrow ring traced identical. Greedy serving output cannot either, since two runs of the same binary at 32 concurrent requests agreed on only 14 of 32 completions.

Remaining at c=64 (step 14.3 ms against 11.0): the Gemma norm kernels +995 us (13 us each: at 64 rows and above they take the 128-thread prefill layout, and that layout also runs 16K-row prefills at about 1 TB/s), attention +940 us, q/k/v as three GEMMs where SGLang runs one +330 us, the MLP +317 us and sampling +457 us.

## Step 85: Gemma norms at 64 decode rows take the one-vector layout

Step 77 put the Gemma sandwich norms on the 128-thread lane layout from 64 rows, for prefill. A 64-row decode step is exactly 64 rows, so it took that layout too: 12.4 and 13.2 us for add_norm and add_scale_norm against 5.1 and 5.8 us with a thread per vector (nsys, c=64 serving). The lane layout now starts at 128 rows (`MLXCEL_GEMMA_NORM_LANE_ROWS` still overrides it); prefill chunks of 512 rows and more are unchanged. The c=64 decode step went from 14.3 to 13.4 ms.

| 512x128 | 128-row threshold | 64-row threshold |
|---|---|---|
| c=64, two rounds | 2656.5, 2596.1 tok/s; TPOT 16.59, 16.83 ms | 2531.4, 2508.0 tok/s; TPOT 17.58, 17.95 ms |
| c=8 | 869.5 tok/s, TPOT 7.92 ms | 869.5 tok/s, TPOT 7.91 ms |

The layout does not change the arithmetic (the reduction follows `rms_norm_small` in both), and the norm unit tests, which check bit-identity with the unfused ops at 64 rows among others, pass.

## Step 86: Gemma norm kernels without per-load guards

The lane-layout Gemma norms ran a 16K-row prefill chunk at about 2 TB/s: 343 us for add_norm at 16306 rows of 5376 (bf16, B200), four passes over the row (h, residual, two outputs). A standalone build of the kernel showed why. MLX's `load_vector(p, i, size, fallback)` tests alignment and bounds at every load and keeps an element-wise fallback beside each one, and the kernel held the residual alongside `h` through the first reduction, so a thread used 148 registers and an SM fit three 128-thread blocks. Unguarded 16-byte loads with the residual read where it is added came to 80 registers and 4.3 TB/s at 16K rows (162 against 302 us for the guarded build).

The kernels now check alignment once per launch. Aligned buffers take unguarded 16-byte accesses; the residual is read where it is added and each output vector is stored as it is formed, so a thread holds one row of vectors. Unaligned buffers take an element-wise path that is not unrolled, so it costs the fast path no registers, and that reads the row back from global memory after a barrier for the second sum of squares. A decode row (one vector a thread) still issues its residual and weight loads before the first reduction. The arithmetic and reduction order are unchanged.

| add_norm (nsys, serving) | before | after |
|---|---|---|
| 64 rows | 5.1 us | 4.6 us |
| 1052 rows | 24.5 us | 16.5 us |
| 2048 rows | 55 us | 31.6 us |
| 16306 rows | 343 us | 180 us |

| Serving | after | before |
|---|---|---|
| 512x128 c=64, two rounds | 2631.8, 2618.8 tok/s | 2593.5, 2577.9 tok/s |
| 512x128 c=8 | 876.3 tok/s, TPOT 7.87 ms | 868.9 tok/s, TPOT 7.92 ms |
| 8192x64 c=4 | TTFT 3462 ms | TTFT 3529 ms |

The norm tests pass, including a new one that feeds views one element into their buffers so the element-wise path runs (64 and 300 rows, byte-identical to the unfused ops). Scaling the first normalizer in the element-wise path by 1.001 fails that test, so the test reaches the path.

## Step 87: top-k sampler slices by radix select

At c=64 the sampler's first launch took 540 us a step against about 78 us for SGLang's whole sampler. It runs one 512-thread block per 4096-entry slice of the vocabulary (64 slices a row, 4096 blocks for 64 rows) and each block took about 37 us: every warp bitonic-sorted its 256 entries and 16 sorted runs were merged pairwise, a long chain of barriers for a block that only needs its best 64.

The slice now finds its K-th value directly. Each thread takes eight consecutive entries keyed so that unsigned order is float order; four 8-bit histogram passes in shared memory find the K-th key exactly; the entries above it and, lowest index first, the entries equal to it fill K places; one warp sorts those K. The comparator is unchanged (value descending, index ascending), so the slice hands the second launch the same K entries in the same order as before, and the per-slice max and sum keep their summation order. `MLXCEL_TOPK_FULL_SORT=1` still sorts every slice in full.

| 512x128 | radix select | merge path |
|---|---|---|
| c=64, two rounds | 2701.3, 2712.3 tok/s; TPOT 16.19, 16.24 ms | 2601.9, 2657.3 tok/s; TPOT 17.01, 16.73 ms |
| c=8 | 882.4 tok/s, TPOT 7.82 ms | 876.0 tok/s, TPOT 7.86 ms |

`topk_merge_path_draws_what_the_full_sort_draws` compares the draws under one seed against the full sort, on rows that tie at many values. Reversing the index tie-break in the K-entry sort fails it. Stopping the radix select after two passes passed the test as it was, because its values, 0.25 apart, separate in the top 16 bits; the test now also runs rows of 64 consecutive floats above 1.0, which differ only in the low byte, and the two-pass variant fails on them.

## Step 88: one q/k/v GEMM from 16 decode rows

The NVFP4 checkpoint leaves attention unquantized, so each sliding layer projects q, k and v with three bf16 GEMMs (N = 8192, 4096, 4096), where SGLang runs one N = 16384 GEMM. Gemma 4's concatenated projection (`MLXCEL_GEMMA4_ENABLE_FUSED_QKV`) lost at eight rows in Step 50: the three projections, as separate graph nodes, overlap each other, and slicing q, k and v out of the fused output costs a copy. At more rows the single GEMM wins:

| 512x128, fused against separate | fused | separate |
|---|---|---|
| c=8, two rounds | 868.4, 869.1 tok/s | 882.8, 883.9 tok/s |
| c=16 | 1405.4 | 1337.3 |
| c=32 | 1992.7 | 1931.9 |
| c=64, three rounds | 2722.7, 2748.0, 2705.6 | 2632.9, 2619.0, 2626.3 |
| 8192x64 c=4, TTFT | 3438.5 ms | 3470.9 ms |

The fused plane is now the default for dense attention planes on CUDA (`MLXCEL_GEMMA4_FUSED_QKV=0` or `=1` forces either way), and `FusedQKVLinear::forward_rows` keeps batches under 16 rows (`MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS`) on three GEMMs over row views of the fused weight. The views are rows of the row-major weight, so nothing is copied or stored twice. `forward_canvas` called the fused projection twice (once for q, once for k and v); it now calls it once. Quantized planes and Apple Silicon keep the separate projections.

| 512x128, this step against Step 87 | Step 88 | Step 87 |
|---|---|---|
| c=8 | 879.8 tok/s | 882.7 tok/s |
| c=16 | 1359.1 | 1298.9 |
| c=64, two rounds | 2757.8, 2772.9 | 2680.6, 2680.7 |

`forward_rows_views_match_the_separate_projections` checks that below the threshold each output equals the separate projection byte for byte (1, 8 and 9 rows) and that above it the call is the fused forward; the Gemma 4 unit tests pass.

Attention is the larger remaining gap at c=64: the sliding layer takes 67.6 us against 52.5 us for SGLang's trtllm-gen kernel (same grid, 16 KV heads by 64 rows), and the global layer 47.2 against 29.8 us. Three explanations were ruled out:

| Experiment (c=64 profile) | sliding | global |
|---|---|---|
| Ring as shipped | 67.6 us | 47.2 us |
| Global split 2, 3, 4 ways (plus combine 9.5 to 10.5 us) | 67.5 | 51.5, 57.9, 64.4 |
| Sliding split 2, 3 ways (plus combine 6.0 us) | 68.0, 74.5 | 47.1 |
| FP8 to f16 conversion replaced by a bit copy (wrong output) | 70.2 | 50.1 |

Wave quantization (1024 CTAs at three a SM is 2.3 waves) is not it: more, smaller CTAs ran no faster. The FP8 conversion is not it either. A standalone read of the same bytes with the same grid reaches 5.8 to 5.9 TB/s in both the token-major layout the pool uses and a head-major page layout (57 us for 640 tokens a row, about 52 us at this workload's lengths), so SGLang's kernel runs at the read roofline and the layout is not the difference. What remains is inside the ring kernel's pipeline.

## Step 89: a shorter dependent chain per ring tile

Step 88 left the sliding ring kernel at 67.6 us against SGLang's 52.5 at 64 rows. Builds that drop one part of the work locate the rest (c=64 nsys, average per call):

| Ring kernel variant | sliding | global |
|---|---|---|
| as shipped | 67.6 us | 47.2 us |
| loads and waits only, no compute (wrong output) | 53.5 | 38.4 |
| score MMAs removed | 64.0 | 48.9 |
| PV MMAs removed | 67.0 | 49.6 |
| FP8 conversion removed | 70.2 | 50.1 |

The loads alone run at SGLang's time; 14 us of compute is not hidden behind them, and no single piece of it accounts for that. Step 84's sweep agrees: two warps with four stages kept more bytes in flight than four warps with two and ran slower (94.3 against 67.6 us), so what limits the kernel is how long each warp's chain per tile is against how many warps an SM holds (twelve, at three CTAs of four). Two changes shorten the chain. The score MMAs accumulate into two sets of registers, two dependent chains of D / 32 instead of one of D / 16, added at the end. And the output rescale by the running-max factor, 4 x MT multiplies a tile, is skipped when no lane's max moved, since the factor is then exactly 1.

| c=64 | Step 89 | Step 88 |
|---|---|---|
| sliding attention | 64.1 us | 67.6 us |
| global attention | 46.3 us | 47.2 us |
| 512x128 tok/s, two rounds | 2795.1, 2759.0 (TPOT 15.28, 15.43 ms) | 2792.4, 2741.4 (TPOT 15.52, 15.66 ms) |
| c=8 tok/s | 878.3 | 880.0 |

The two accumulators change the order of the fp32 sum over head dims; the paged attention tests (309, including the ring kernels against the gathered window at 40 rows) pass. The global layer is slow even with loads only (38.4 against 29.8 us), which is a separate problem: 256 CTAs of two warp pairs at 64 rows.

## Step 90: warp pairs for the head-dim-256 ring (negative)

Step 89's reading was that twelve warps an SM cannot hide the ring's chain per tile. The head-dim-512 ring already lets two warps share a tile, both scoring it and each accumulating half the output dims; giving head dim 256 the same layout in the narrow ring holds eight warps a CTA in the same shared memory, 24 an SM. It was correct (the 40-row test against the gathered window passes at the same RMS, and indexing the pair's keys as a single warp's fails it) and slower:

| 512x128 | pairs | single warps (Step 89) |
|---|---|---|
| sliding attention at c=64 | 69.2 us | 64.1 us |
| c=64, two rounds | 2736.6, 2762.9 tok/s | 2806.6, 2803.3 tok/s |
| c=32 | 2033.5 | 2049.9 |
| c=16 | 1411.5 | 1367.3 |
| c=8 | 881.1 | 880.9 |

Each warp of a pair scores the whole tile, so the score MMAs, the K conversion and the softmax are done twice per tile, and doubling the warps did not repay it. The patch is kept out of the tree.

## Step 91: the ring kernel's fixed costs, and four warps a tile at head dim 512

**Where the time goes.** The ring kernel now has a standalone harness: the kernel source pasted into a CUDA file and timed back to back on a synthetic FP8 pool (64 rows, random page order), with a CPU reference for correctness. It reproduces the serving numbers, 63.2 us for the sliding layer and 48.2 us for the global layer at 580 tokens. Sweeping the length shows the problem is not throughput. From 580 to 1024 tokens the sliding kernel adds 35 us for 233 MB, 6.65 TB/s at the margin, but at one token it still takes 12.7 us against 2.2 us for an empty kernel of the same grid. Timestamps per CTA (`%globaltimer`) split that fixed cost: 2.2 us to load the query and the page rows, and at head dim 512 5.2 us in the final merge, where each of the eight heads' 512 outputs recomputed the per-warp max, the factors and the normalizer.

Changes, measured on the harness at 64 rows and 580 tokens (the CPU reference agrees at a relative RMS of 1.1e-3 to 2.0e-3 throughout):

| Change | sliding (d256) | global (d512) |
|---|---|---|
| Step 89 | 63.2 us | 48.2 us |
| Merge: one thread a head computes the factors, then four dims a thread of multiply-adds | 65.9 | 44.6 |
| Ring base aligned to 128 bytes | 61.7 | 44.6 |
| Page rows loaded before the query, so the two loads overlap | 61.1 | 44.5 |
| Head dim 512: the pair splits the scoring (half the head dims each, partial scores added through shared memory) | 61.1 | 42.2 |
| Head dim 512: four warps a tile, eight warps of three stages, two CTAs an SM | 61.1 | 38.7 |
| Load only, no compute (wrong output) | 53.2 | 29.6 at three stages |

The merge change alone made the sliding kernel slower: its two small static arrays moved the dynamic shared memory base to 16 bytes past a 32-byte boundary, and the head-dim-256 loop then ran 4% slower. Offsetting the ring inside the dynamic buffer showed that only 16 mod 32 hurts and that a base at 64 mod 128 (Step 89's layout) is 2.5% slower than at 0 mod 128, so the ring is now declared `__align__(128)`.

At head dim 512 the two warps of a pair both scored every tile. Each now scores half of the head dims and they add their partial scores through 512 bytes of shared memory per warp; addition commutes, so both warps hold the same softmax state. Generalized to four warps a tile, each warp scores and accumulates 128 dims, holds about 110 registers instead of 198, and two eight-warp CTAs fit an SM. Load-only builds showed that with three stages the loads alone reach SGLang's time (29.6 against 29.8 us), so the rest is compute that the loads do not hide; four warps a tile halves each warp's chain per tile. Twelve warps a CTA (registers allow one CTA an SM) gave 46.9 us. Sixteen warps of two stages gave 43.3 us at 64 rows. At one wave (32 rows) sixteen warps of three stages (220 KB, one CTA an SM) beat the pairs: 22.8 to 21.1 us at 580 tokens and 38.4 to 35.6 us at 1100, so one-wave launches take that and wider ones eight warps of three stages. Warp pairs at head dim 256 with split scoring are still slower (63.8 us and up against 61.1), so head dim 256 keeps one warp a tile. `MLXCEL_PAGED_RING512_QUAD=0` keeps the pairs.

| c=64 serving profile | Step 91 | Step 89 |
|---|---|---|
| sliding attention | 61.9 us | 64.1 us |
| global attention | 36.7 us | 46.3 us |
| decode step at 64 rows (median) | 11.93 ms | 12.12 ms (SGLang 10.98) |

| 512x128 tok/s | Step 91 | Step 89 |
|---|---|---|
| c=64, two rounds | 2807.0, 2805.3 (TPOT 15.33, 15.14 ms) | 2771.5, 2792.4 (TPOT 15.45, 15.44 ms) |
| c=32 | 2098.5 | 1981.7 |
| c=16 | 1328.0 | 1331.2 |
| c=8 | 885.9 | 881.0 |

The paged attention tests pass, including the gathered-window tests at 4 rows (one wave, split and combine) and 40 rows (the narrow launch) at both head dims, with the same RMS as before (3.218e-4 at head dim 512, 40 rows). Summing only two of the four partial scores fails them (RMS 0.19 against the gathered window).

Against SGLang the 64-row decode step is now 0.95 ms longer. Attention is 0.6 ms of that: the sliding layer 61.9 against 52.5 us (50 layers) and the global layer 36.7 against 29.8 us (10 layers). The rest is the MLP GEMMs (44.0 against 40.2 us a layer), the global layers' head norm and RoPE (18.6 against 11.4 us) and the sampler.

## Step 92: the ring kernel's copy issue, and two warps a tile again at head dim 512

**Balancing the launch (negative).** Step 91's harness shows the sliding kernel's time rising in steps with the waves of CTAs (16 rows a step at three CTAs an SM on 148 SMs): 38.6 us at 1.01 waves (28 rows), 59.6 at 2.02 (56 rows), 61.1 at 2.3 (64 rows), 94.5 at 4.0 (111 rows). A stream-K launch (one CTA per resident slot, each taking an equal run of the launch's tiles across row boundaries, pieces cut by a run boundary merged by the CTA whose atomic count completes the item) was correct and slower, 67.7 against 61.3 us: CTAs with equal tile counts finished between 52 and 68 us, and the launch as a whole moved about 5 TB/s. The patch is kept out of the tree.

**Where the instructions go.** A compute-only build (no copies) takes 26.6 us and a load-only build 53.2 us, so the full kernel's 61.1 us is not one or the other. The SASS of the main loop showed that each 16-byte copy cost about 40 instructions: the page lookup, a division, two 64-bit products and a branch for keys past the end, sixteen times a tile, as many instructions as the tile's math. A tile's 16 keys lie on at most two pages, so the copy now looks up the one or two pool rows once a tile and adds each key's offset to a page base, and keys past the end keep a valid address and copy zero bytes.

| Harness, 64 rows, 580 tokens | sliding (d256) | global (d512) |
|---|---|---|
| Step 91 | 61.1 us | 38.7 us (four warps a tile) |
| Per-tile page bases, two warps a tile at d512, two stages | 56.4 | 34.7 |
| same, three stages at d512 (two CTAs an SM) | | 33.9 |
| same, four warps a tile at d512 | | 36.7 |

With the cheaper issue, two warps a tile beat four again at head dim 512 (33.9 against 36.7 us at 64 rows, 19.6 against 20.7 us at 32 rows with eight warps of three stages), so pairs are the default again and `MLXCEL_PAGED_RING512_QUAD=1` keeps the four-warp layout. Beyond one wave the head-dim-512 ring now runs four warps of three stages (108 KB, two CTAs an SM). At head dim 256 three warps a CTA beat four at 32 and 64 rows (32.1 and 54.2 against 36.2 and 56.2 us) and lost at 16, 24, 48 and 96 rows, so the four-warp ring stays.

| c=64 serving profile | Step 92 | Step 91 |
|---|---|---|
| sliding attention | 56.6 us | 61.9 us |
| global attention | 32.5 us | 36.7 us |
| decode step at 64 rows (median) | 11.59 ms | 11.93 ms (SGLang 10.98) |

| 512x128 | Step 92 | Step 91 |
|---|---|---|
| c=64, two rounds | 2897.0, 2856.3 tok/s (TPOT 14.78, 14.84 ms) | 2813.8, 2873.6 tok/s (TPOT 15.24, 15.11 ms) |
| c=32, three rounds | 2047.5, 2075.1, 2098.1 (TPOT 10.70, 10.50, 10.41) | 2071.2, 2065.9, 2055.3 (TPOT 10.55, 10.76, 10.64) |
| c=16 | 1437.0 (TPOT 8.68) | 1416.3 (TPOT 8.90) |
| c=8 | 888.6 (TPOT 7.76) | 884.3 (TPOT 7.79) |

The page-boundary arithmetic is new, and the existing tests could not see a mistake in it: each test row's pages were consecutive pool rows, so stepping from a page into the next pool row instead of the row's next page read the right keys. The 40-row test now writes every row's first half before any second half, so a row's pages break in the middle; taking the first key of the second page from the first page's base (`key <= brk`) fails it at RMS 2.9e-2, and the kernel as committed passes at the earlier RMS (3.246e-4 and 3.218e-4). The paged cache tests (179) pass.

## Step 93: SGLang's tiles for the W4A4 MLP GEMMs at 17 to 64 rows

A per-kernel breakdown of the 64-row decode step against SGLang's (median over about 380 steps each, 11.81 against 11.27 ms of kernels) puts the gaps at the sliding attention (+173 us a step), the MLP GEMMs (+264 us: gate+up 25.4 against 22.8 us a layer, down 18.6 against 16.8 us), the head norm, RoPE and KV write (+141 us) and the sampler (about +40 us). The sliding-layer q/k/v GEMM is not one: it takes 29.7 us a call against SGLang's 31.6; mlxcel runs the same cuBLAS kernel for the global layers' q projection, which made its per-step sum look larger.

SGLang's MLP GEMMs are FlashInfer's persistent CuTe DSL kernel, which its autotuner runs at 64 rows as a 256-row tile on an SM pair with a 64-wide activation tile in a 4x1 cluster (gate+up, 132 CTAs) and a 32-wide activation tile in a 4x2 cluster (down, 88 CTAs). mlxcel's CUTLASS kernel is the same kind (sm_100 block-scaled, warp-specialized, CLC tile scheduler): with 215 KB of shared memory and 8 stages, the down projection ran on 21 SM pairs (42 SMs at about 81 GB/s each). A standalone harness of the same `W4A4Gemm` (CUDA graph of 60 launches over four weight copies) reproduces the server's times and checks every output bit against the 64-wide kernel:

| B200, 64 rows | down 5376 x 21504 | gate+up 43008 x 5376 |
|---|---|---|
| 64-wide, 2x1 cluster (before) | 18.20 us | 24.79 us |
| no-smem epilogue (9 stages instead of 8) | 18.01 | 25.44 |
| 64-wide, 4x1 cluster | 18.78 | 23.97 |
| 32-wide on the SM pair, padded scales | 17.17 | 25.17 |
| 32-wide, 2x2 cluster | 17.11 | 26.79 |

A 32-wide tile needed two changes to the CUTLASS overlay. CUTLASS keeps one 128-row scale block for the activation and moves the TMEM scale address by two words for the second 64-wide tile; moving it by one word for a 32-wide tile faults (misaligned address). Instead the 32-wide tile reads a 128-row block of its own: the activation quantization writes row r's scales at padded row (r / 32) * 128 + r % 32, so every tile's scales start its block. Up to 32 rows there is one tile and the layouts agree.

| B200 harness | 17 rows | 32 rows | 48 rows | 64 rows | 96 rows |
|---|---|---|---|---|---|
| down, 64-wide | 18.10 | 18.14 | 18.14 | 18.20 | 18.52 |
| down, 32-wide | 16.81 | 16.84 | 17.11 | 17.18 | 18.20 |
| gate+up, 64-wide | 23.67 | 23.94 | 24.45 | 24.77 | 26.56 |
| gate+up, 4x1 cluster | 23.52 | 23.81 | 23.63 | 23.94 | 29.26 |
| gate+up, 32-wide | 23.32 | 23.50 | 24.98 | 25.17 | 29.36 |

So `mlxcel_nvfp4_w4a4_gemm` now takes the 32-wide tile at 17 to 32 rows, and at 33 to 64 rows the 32-wide tile over padded scales when the weight's 256-row tiles times the 32-row tiles fit in half the SMs (the down projection; the MLP primitive asks `mlxcel_nvfp4_w4a4_wants_pad32` before quantizing) or the 4x1 cluster when the weight has more 256-row tiles than SM pairs (gate+up). `MLXCEL_NVFP4_W4A4_MID=0` keeps the 64-wide 2x1 kernel.

| c=64 serving profile | Step 93 | Step 92 |
|---|---|---|
| gate+up GEMM | 24.4 us (grid 4x84) | 25.4 us |
| down GEMM | 18.0 us (grid 4x21) | 18.6 us |
| decode step at 64 rows (median) | 11.50 ms | 11.59 ms (SGLang 10.98) |

| 512x128 | Step 93 | Step 92 |
|---|---|---|
| c=64, two rounds | 2877.0, 2840.6 tok/s (TPOT 14.67, 14.94 ms) | 2841.8, 2818.3 (15.00, 14.86) |
| c=32, two rounds | 2091.2, 2138.4 (TPOT 10.51, 10.27) | 2131.6, 2053.2 (10.38, 10.69) |
| c=16 | 1422.8 (8.69) | 1432.6 (8.71) |
| c=8 | 887.4 (7.74) | 889.4 (7.75) |

The step gains about 90 us (0.8%), under the serving runs' round-to-round spread. The sums do not change (one MMA chain along K per output), so greedy output is unchanged. `nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` now also compares 40- and 64-row calls against the 300-row call; with the quantization writing unpadded scales while the down GEMM reads padded ones, it fails at 40 rows.

FlashInfer's CuTe DSL kernel itself was not ported: it is compiled from Python at run time, and at the same tile mlxcel's CUTLASS kernel already matched it (Step 34). The remaining MLP gap is about 0.8 us a layer on gate+up.

## Step 94: four heads a block in the head norm and RoPE kernel

Each block of `head_norm_rope` normalized and rotated one head and computed the token's RoPE angle table itself, between two block barriers: for Gemma 4's global-layer queries 256 angles (a double-precision reciprocal of the proportional table, `cos` and `sin`) 32 times a token. A block now takes four heads (64 threads each, each head's reduction in the same order), the heads share one angle table, and the table is computed while the loads are in flight. `MLXCEL_HEAD_NORM_ROPE_HPB=1` restores one head a block.

| c=64 serving profile, per call | Step 94 | Step 93 |
|---|---|---|
| global q (32 heads, d512) | 9.98 us | 10.58 us |
| global k and v | 4.35 | 5.84 |
| sliding q (32 heads, d256) | 4.35 | 4.59 |
| sliding k and v | 3.95 | 3.89 |
| decode step at 64 rows (median) | 11.47 ms | 11.50 ms |

The angles are not what keeps the global query kernel at 10 us: with an approximate reciprocal, `__cosf` and `__sinf` (a diagnostic build, not kept) it took 8.9 us. That launch runs on its own stream beside the key and value projection, so its CUPTI duration includes the GEMM it shares the SMs with; the per-kernel comparison with SGLang's 11 us a global layer overstates the gap. The fused results stay bit for bit those of the separate ops (`head_norm_rope_matches_the_separate_ops` and its prefill variant, at 2, 4 and 16 heads); with every group reading the first group's reduction both fail.

## Step 95: autotuning the W4A4 GEMM tactic

Steps 28, 34, 46 and 93 chose the W4A4 GEMM's tile and cluster by hand from harness sweeps of Gemma 4 31B's two MLP shapes on a B200. Another model's shapes, or another GPU, would need the sweeps again. FlashInfer, which SGLang uses, times its tactics instead (its autotuner, during warm-up). `mlxcel_nvfp4_w4a4_gemm` now does the same for bf16 outputs: the first GEMM of a weight shape and row bucket (8, 16, 24 to 64 in steps of 8, then 128, 256, 512) times every tactic that can take it, on the real weight with scratch activations, and keeps the fastest when it beats the measured rule by 2%. The choice goes to `~/.cache/mlxcel/autotune/w4a4-<device>-sm<count>.tsv` (or `MLXCEL_AUTOTUNE_CACHE`) and loads at the next start; `MLXCEL_AUTOTUNE=0` keeps the rules and `MLXCEL_AUTOTUNE_DEBUG=1` prints each choice. Every tactic sums each output along K in the same order, so tuning changes the time and never the result.

Two measurement details decided whether the tuner agreed with a decode step:

| Down projection 5376 x 21504 at 64 rows, B200 | 32-wide tile | 64-wide tile |
|---|---|---|
| decode step (nsys) | 18.0 us | 18.6 us |
| tuner, one launch between CUDA events | 12.29 us (floor) | 12.29 us |
| tuner, memset L2 flush, batch difference | 25.16 | 24.48 (chosen, step 11.47 to 11.53 ms) |
| tuner, read-only L2 flush, batch difference | 17.64 (chosen) | |

CUDA events on this host resolve about 2 us (every time came out a multiple of 2.048 us), so one launch cannot be timed; the tuner times ten L2 flushes each followed by the GEMM against ten flushes alone. A `memset` flush leaves the L2 full of dirty lines whose write-back slows the GEMM after it, by 7 us on the down projection, enough to pick the wrong tile; a kernel that reads 256 MB evicts the weights without that. With it the tuner's times match the decode step's (gate+up 24.7 us at 64 rows, 23.0 at 8; down 17.6 and 16.1) and it keeps the hand-chosen tactics for Gemma 4 on the B200 (step 11.48 ms against 11.47).

A new key costs about 35 ms once (seven tactics, three rounds of ten launches), and a second start loads the file and times nothing. A tactic tuned at a bucket's top row count runs every count below it, except that the padded 32-wide tile needs the caller to have written padded scales; a cached choice that cannot take the call falls back to the rule. The W4A4 tests (`nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` among them) pass with autotuning on and off.

## Step 96: three warps a CTA for the head-dim-256 ring when that saves a wave

Step 92's harness measured a three-warp narrow ring at head dim 256 faster than the four-warp one at 32 and 64 rows (32.1 and 54.2 against 36.2 and 56.2 us) and slower at 16, 24, 48 and 96, and kept four warps. Three warps of two stages take 57 KB, so four CTAs fit an SM against three; with twelve warps an SM either way, a three-warp CTA's slice takes about 4/3 as long. Counting whole waves with that weight, three warps win when 4 x waves(3) < 3 x waves(4), which reproduces all six measurements: at 64 rows (1024 sliding CTAs on 148 SMs) two waves against three, at 32 rows one against two, at 96 rows three against four (a tie, so four warps). The launch now applies that rule, taking the CTAs an SM from the device's shared memory per SM, so another GPU or head count gets its own answer; `MLXCEL_PAGED_RING_W3=0` keeps four warps and `=1` forces three.

The ring kernels can not be autotuned the way Step 95 tunes the W4A4 GEMM: they are MLX custom kernels launched from the graph, and their time depends on each row's length, which the launch does not know when it picks a variant.

| c=64 serving profile | Step 96 | Step 95 |
|---|---|---|
| sliding attention | 55.0 us | 56.6 us |
| decode step at 64 rows (median) | 11.37 ms | 11.48 ms (SGLang 10.98) |

| 512x128 | Step 96 | Step 95 |
|---|---|---|
| c=64, two rounds | 2855.6, 2855.6 tok/s (TPOT 14.74, 14.87 ms) | 2885.9, 2864.5 (TPOT 14.72, 14.94) |
| c=32 | 2107.8 (TPOT 10.21) | 2066.1 (TPOT 10.54) |
| c=16 | 1439.0 (TPOT 8.67) | 1400.1 (TPOT 8.83) |
| c=8 | 892.5 (TPOT 7.73) | 891.7 (TPOT 7.72) |

c=64 serving moves 30 tok/s between rounds of one binary, more than the 1% the step gained. The 40-row ring test now also runs 64 rows at head dim 256, which takes the three-warp ring (RMS 3.276e-4 against the gathered window); launching it templated for four warps fails that case at RMS 0.447 and passes the 40-row cases, which the rule keeps on four warps. The paged attention tests (309) pass.

## Step 97: the key/value head norm and RoPE folded into the FP8 pool write

Durations against SGLang's at 64 rows (per step, Step 96 profile): mlxcel's cuBLAS GEMMs are 132 us shorter than SGLang's; the q/k/v GEMM's start-to-start time looked longer only because it includes the wait that follows it. The MLP GEMMs are +168 us, attention +107, the head norm, RoPE and KV write +105 and the sampler about +40. The MLP tactics already match SGLang's (Steps 93 and 95), and the remaining difference there is programmatic dependent launch (parked at Step 22), so this step takes the KV write.

A decode step ran three launches per layer for the keys and values: the key/value head norm and RoPE kernel (`head_norm_rope`, bf16 out), then the in-place FP8 scatter into the pool's K slab and into its V slab (3.9 + 3.9 us a sliding layer at 64 rows). That path runs beside the query kernel and is the longer of the two. SGLang does the same work in one kernel (`fused_fp8_qkv_kv_cache`, 5.9 us).

The pool write now takes both sides at once (`inplace_scatter_rows_pair`). When its K and V rows are the transposed outputs of a single-token key/value launch and the slabs are FP8, it builds one kernel (`mlxcel_kv_norm_rope_scatter`) from the same body as the launch with only the two stores changed: each lane's values are rounded to bf16 as before, then encoded as E4M3 exactly as the scatter encoded them, and written at the slab row the pair names. The launch's parameters are kept per launch (keyed weakly by its primitive), so the call sites in Gemma 4 and the paged cache did not change; any other source takes the two scatters. The unfused key/value launch stays in the graph and is evaluated only if something else reads it (the per-row write, KV-shared layers). MLX caches compiled modules on disk by name, so the kernel's name carries a hash of its text.

| c=64 serving profile | Step 97 | Step 96 |
|---|---|---|
| sliding layer K/V: norm + RoPE, write | 4.2 us (one kernel) | 3.9 + 3.9 us |
| global layer K/V | 5.6 us | 4.3 + 4.4 us |
| kernels per step | 754 | 874 |
| decode step at 64 rows (median) | 11.22 ms | 11.37 ms (SGLang 10.98) |

| 512x128 | Step 97 | Step 96 |
|---|---|---|
| c=64, two rounds | 2910.1, 2920.3 tok/s (TPOT 14.62, 14.61 ms) | 2884.0, 2898.5 (14.77, 14.66) |
| c=32 | 2159.3 (TPOT 10.00) | 2128.8 (10.30) |
| c=16 | 1462.0 (TPOT 8.53) | 1445.4 (8.62) |
| c=8 | 891.5 (TPOT 7.72) | 892.0 (7.73) |

The slab bytes do not change. `kv_pool_write_with_the_head_norm_folded_in_matches_the_separate_launches` writes the same rows through the fused kernel and through the evaluated launch plus scatter (bf16 and f16, the sliding and the global geometry, 1 to 8 rows at scattered slab positions) and requires every byte to match, untouched rows included; dropping the key norm weight in the fused kernel only fails it (29308 of 114688 bytes differ). The head norm tests and the paged attention tests (309) pass. `MLXCEL_KV_NORM_SCATTER=0` keeps the separate launches.

## Step 98: prefill activation quantization, one thread per group

Splitting the c=64 measured window (128 requests, 512x128) against SGLang's: mlxcel's window is 5.76 s against 4.80. The decode step accounts for little of it (11.22 against 10.98 ms). Prefill runs at 27.4k tokens/s against 35.2k, and the GPU sits idle for 472 ms against 73, mostly at cohort changes (Step 99). By kernel, the prefill differences are the activation FP4 quantization (268 ms against about 130 for SGLang's `act_and_mul` plus its quantization), attention (181 against 94 ms; cuDNN bf16 against SGLang's FP8 fmha) and the head norms and copies (413 against 268 ms); the bf16 and W4A4 GEMMs are not behind.

The activation quantization kernel splits each 16-value group over four lanes that load 8 bytes each and combine the amax with two shuffles, and every thread divides 64-bit indices twice. That suits a decode row's few hundred groups. At 16k prefill rows it reached about 1.6 TB/s with the GeGLU in front (967 us for the down projection's input) and 1.4 TB/s without (158 us).

From 128 rows (`MLXCEL_QUANT_ROWS_MIN`, `0` off) the quantization runs a second kernel: one thread per group, two 16-byte loads per operand, the row from `blockIdx.y`. Each value, the group amax and every four-value conversion are computed as before, so the bytes do not change. Decode rows stay on the first kernel.

| 16k-row prefill launch | Step 98 | Step 97 |
|---|---|---|
| GeGLU plus quantization (down projection input) | 525 us | 967 us |
| quantization (gate and up input) | 50 us | 158 us |

| 512x128 | Step 98 | Step 97 |
|---|---|---|
| c=64, two rounds | 2937.7, 2896.9 tok/s (TTFT 924, 930 ms) | 2892.3, 2907.8 (959, 947) |
| c=32 | 2183.3 (TTFT 584) | 2163.6 (603) |
| c=16, three rounds | 1430.2, 1474.4, 1477.0 (TTFT 336, 297, 294) | 1465.1, 1462.1, 1463.0 (307, 310, 307) |
| c=8 | 894.7 (TTFT 157) | 891.6 (161) |

TTFT falls by 4 to 35 ms in every round but the first at c=16; throughput moves by less than the rounds differ. The quantization launches overlap other streams' GEMMs in part, so their 440 us saving per prefill launch does not all reach the wall clock.

`nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width` already compared a 300-row call against a 21-row one byte for byte; at the new threshold those take the two kernels, and it passes, also with every row count on the new kernel (`MLXCEL_QUANT_ROWS_MIN=1`). Writing each scale byte one column over in the new kernel fails it (300-row call against 21-row call).

## Step 99: finishing a cohort without holding up its results

When 64 rows finished on one decode step, the scheduler spent 17 to 30 ms in `finalize_completed` with the GPU idle (temporary timers around the loop's phases, c=64). Per row, sending the result took 0.012 ms and releasing the slot nothing; donating the KV to the prompt cache took 0.29 ms: detaching the paged blocks 0.09, the store insert 0.02, and returning the blocks of the entries the insert evicted 0.20. A Gemma 4 31B sequence holds about 1260 blocks across its 60 layers and each is pinned and released, and every release hashed the block id seven times with SipHash: the pool's block map, the row map, and five Turbo4 sidecar maps that are empty outside the Turbo4 modes.

The pool's block-id maps now hash with one multiply by the 64-bit golden ratio (`BlockIdMap` in `cache/paged.rs`), and the sidecar cleanup returns at once when every sidecar map is empty. A donation fell to 0.13 ms a row (detach 0.033, insert 0.025, release 0.070) and the 64-row finalize to 8.6 to 11 ms.

The remaining 8 ms still sat between the first and the last row's result, because each row was sent and then donated before the next was sent. `finalize_completed` now sends every finished row's result first and donates afterwards, so the donations run while the client turns its responses into the next requests. The donation itself and its order between rows are unchanged.

| 512x128 | Step 99 | Step 98 |
|---|---|---|
| c=64, two rounds | 2972.5, 2990.5 tok/s (TPOT 14.27, 14.37 ms) | 2920.6, 2910.7 (14.66, 14.73) |
| c=32 | 2231.6 (TPOT 9.92, TTFT 564) | 2185.2 (9.93, 599) |
| c=16, two rounds | 1477.7, 1478.2 | 1430.6, 1473.7 |
| c=8 | 894.5 | 899.5 |

The block pool's tests (179), the scheduler's (370) and the prompt cache's (421) pass. Nothing on the GPU changes.

## Step 100: a longer admission window at cohort changes (negative result)

With temporary timers around the scheduler loop (c=64), the next cohort's 64 requests reached the scheduler over 30 to 40 ms. Two to four of them were often prefilled alone first (49 to 174 ms): they came in while the scheduler finalized the rows that left, or behind a prompt-cache warm-up that woke it, and neither path opens the Step 80 admission window. Where the window did open, its four-gap cap (20 ms) admitted 24 to 41 of the 64.

The patch opened the same window before a prefill whenever the batch had emptied and fewer requests were queued than rows had just left, and raised the cap to 16 gaps (it still closes on a 5 ms silence or once the expected count is in). Traced, the warm-up cohort was admitted whole (64 in 29 ms), but the measured run still opened with one request (the client sent it more than a gap ahead of the rest), and in mid-run windows a silence longer than 5 ms closed them after about 30 requests. A prefill takes about 31 rows (16k tokens) at a time anyway, so a whole cohort is still two prefills.

| 512x128 | patch | Step 99 |
|---|---|---|
| c=64, two rounds | 3024.1, 2940.9 tok/s | 2956.8, 2981.0 |
| c=32, two rounds | 2174.3, 2183.1 | 2180.5, 2172.9 |
| c=8 | 891.7 | 894.8 |

The means differ by less than the rounds do, so the patch is parked (`src/lib/mlxcelverse/parked/scheduler-cohort-admission-window.patch`).

## Step 101: folded prefill attention in power-of-two pieces

The Step 99 profile of the c=64 window still had the GPU idle for 43.6, 43.9 and 11.1 ms in the middle of prefills, each gap holding a `cuLibraryLoadData`. None was a JIT custom kernel (a temporary timer around `get_jit_module` showed every module built before the first measured request); `MLXCEL_SDPA_PLAN_DEBUG=1` showed 10 cuDNN SDPA plan builds after startup. Step 71 folds a multi-row causal prefill into one row whose head count is rows times heads (`q = 1 x 992 x 640 x 256` for 31 rows), so every new cohort size needs its own plan, one per head dim, at about 22 ms each on the host. Row counts 1, 2, 3, 30 and 31 all appeared for the first time inside the measured window.

`batch_folded_causal_attention` now runs a row count that is not a power of two as power-of-two pieces (31 rows as 16 + 8 + 4 + 2 + 1), so the plans cover at most seven row counts per padded length. Each piece is folded as before, and the pieces are joined in `[B, L, H, D]` order and returned as a transposed view, so the join's copy is the one the caller's transpose to `[B, L, H * D]` would have made. `MLXCEL_SDPA_FOLD_POW2=0` keeps one call per row count. With it, the 10 plan builds after startup were the five piece sizes of the first 31-row cohort at both head dims, and later cohorts built none.

| 512x128 | Step 101 | Step 99 |
|---|---|---|
| c=64, two rounds | 2991.1, 3000.0 tok/s (TTFT 890, 871 ms) | 2980.1, 2925.8 (887, 920) |
| c=32, two rounds | 2205.8, 2209.7 | 2215.0, 2208.8 |
| c=16 | 1470.2 (TTFT 298) | 1425.9 (317) |
| c=8 | 892.4 | 895.1 |

The pieces leave each row's attention unchanged: `a_batched_causal_prefill_matches_each_row_alone` now also runs 7 rows (4 + 2 + 1) and 5 rows (4 + 1) and still requires every row to match that row run alone bit for bit; joining the pieces in reverse order fails it. c=32 shows no cost from the extra launches.

## Step 102: shared-code reach of the fused head norm and sandwich norms

Two of the Gemma 4 kernels apply to other families as they are, so this step moves them behind shared entry points instead of leaving them on the Gemma 4 path alone.

- **Per-head q/k norm plus RoPE** (`head_norm_rope`, Step 66). The kernel gains a `VNorm` template flag: off, the value heads are copied into the `[B, H, L, D]` layout unnormalized, which is the Qwen 3 and Gemma 3 shape (only q and k carry a norm). `head_norm_rope_batched` takes `v_eps: Option<f32>`, and the FP8 pool-write variant of Step 97 carries the flag too. `SplitAttention` gets a `fused_head_norm_rope` hook (default `None`); when a family returns its two norms and its rotation, `batched_decode::forward_split_attention` runs the two fused launches in place of two norms, two rotations and the head transposes, for batched decode and batched prefill. Qwen 3 and Qwen 3 MoE opt in for their base-frequency RoPE (a frequency-table scheme with a magnitude scale keeps the separate ops).
- **Gemma sandwich norms** (`gemma_norm`, Steps 85/86). `gemma_rms_norm_add_norm` and `gemma_rms_norm_add` take `GemmaRMSNorm` (`1 + w`) layers, the latter as the add-scale kernel with a scale of exactly 1. Gemma 2 and Gemma 3 decoder layers (single, batched decode, and the Gemma 3 backbone) use them; Gemma 3 keeps its clipping residual add for f16 activations, where the fused add would round an overflow to infinity instead of saturating.

The W4A4 GEMM autotuner of Step 95 also moves to `MLXCEL_W4A4_AUTOTUNE`, `MLXCEL_W4A4_AUTOTUNE_CACHE` and `MLXCEL_W4A4_AUTOTUNE_DEBUG`: it had reused `MLXCEL_AUTOTUNE`, the switch of the opt-in tactic tuner of issue #906, with the opposite default. Its default cache path now follows `MLXCEL_CACHE_DIR` like that tuner's.

| Check | Result |
|---|---|
| `head_norm_rope_without_a_value_norm_passes_values_through` (Qwen 3 8B and Gemma 3 4B head shapes, bf16/f16) | bit-identical; fails when the pass-through is disabled |
| `gemma_rms_norm_sandwich_matches_the_unfused_ops` (widths 2560, 3584, 5376, 1 to 300 rows) | bit-identical; fails when handed `w` instead of `1 + w` |
| Qwen3-4B-4bit serving, 8 greedy rows twice, fused on / `MLXCEL_HEAD_NORM_ROPE=0` | text identical; nsys shows two `head_norm_rope` launches a layer |
| Qwen3-4B-4bit, 512x128 c=16 | 987.0 against 976.3 tok/s (TPOT 13.39 against 13.50 ms) |
| gemma-3-4b-it-4bit, greedy, on / `MLXCEL_GEMMA_FUSED_NORMS=0` | text identical; `gemma_norm_add_scale` in the profile |
| gemma-3-4b-it-4bit, 512x128 c=16, three runs each | on 556.8, 596.5, 571.7; off 581.0, 593.8, 588.9 tok/s (noise) |
| gemma-2-2b-it-4bit, greedy on / off; c=16 after the first (JIT) run | text identical; 389.8, 383.6 against 389.4, 388.8 tok/s |
| Gemma 4 31B NVFP4, c=64 | 2984 tok/s (Step 101: 2991, 3000) |
| Root lib tests `gemma2 gemma3 qwen3 batched_decode`, core `batched_decode gemma_norm head_norm_rope paged_batch` | 678 and 46 passed |

On the 4-bit affine checkpoints the norms are a small share of a decode step: at c=16 `qmm_sm80_kernel` takes about 80% of GPU time on both Qwen3-4B and Gemma 3 4B, and Gemma 3's batched decode spends another 1.5 s of a 12 s profile in 711k `copy_gg_nd` launches. Those are the larger shared targets these models expose on sm_100 (affine 4-bit GEMM at 9 to 64 rows; Gemma 3's per-row decode copies).

## Step 103: tuning profiles and a serving tuner

Steps 60 to 102 left a dozen process-wide knobs whose best value was measured on this B200 for this checkpoint, and nothing that carries those values to another device or model except the defaults in the code. This step adds a profile catalog and a command that measures one (full description in [`docs/tuning-profiles.md`](../tuning-profiles.md)).

- **Profiles** (`autotune/catalog.rs`). A JSON profile names a device (name, `sm_XY`), a checkpoint signature (`model_type`, quantization label, hidden size, layer count) and knob values. Every `mlxcel` and `mlxcel-server` start takes the first source holding a match: `MLXCEL_TUNING_PROFILE`, the user's `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/`, `MLXCEL_TUNING_CATALOG` directories, the checkpoint's own `mlxcel-tuning.json`, then the catalog built into the binary. A profile may set only registered knobs, only to listed values, only where they apply (device, quantization), and never over a variable the operator set, since a profile can come from a model repository.
- **`mlxcel tune --serving`** (`commands/tune_serving.rs`). Coordinate descent from the defaults: each candidate is a fresh `mlxcel serve` child driven by a built-in streaming load (unique random-word prompts, `ignore_eos`, one warm-up round), and a value is kept only above `--min-gain` (1.5%), then re-measured against the defaults before it is written. Knobs that change arithmetic stay out unless `--include-numeric`. `mlxcel tune --show-profile` prints the signatures and the profile a start would apply.

The full search on Gemma 4 31B NVFP4 (`--parallel 64`, 64 clients, 128 prompts of 512 tokens, 128 output tokens, 8 exact knobs, 28 server starts, about 70 minutes):

| Knob | Values tried (tok/s) | Default |
|---|---|---|
| defaults | 3648.2 (first run) | |
| `MLXCEL_PREFILL_CHUNK` | 1024: 3595.5, 2048: 3582.2, 4096: 3598.7 | unset |
| `MLXCEL_PREFILL_GRANT_INTERVAL` | 8: 3532.1, 16: 3602.8, 32: 3590.0 | 16 |
| `MLXCEL_ADMISSION_COALESCE_US` | 0: 3598.3, 2000: 3541.9, 5000: 3587.9, 10000: 3578.1 | unset |
| `MLXCEL_SDPA_PREFILL_BUCKET` | 0: **3370.2**, 64: 3569.4, 128: 3582.2, 256: 3599.1 | on |
| `MLXCEL_SDPA_FOLD_POW2` | 0: **3507.9**, 1: 3590.0 | 1 |
| `MLXCEL_HEAD_NORM_ROPE_HPB` | 1: 3603.7, 2: 3573.9, 4: 3586.2, 8: 3582.6 | 1 |
| `MLXCEL_GEMMA_NORM_LANE_ROWS` | 64: **3453.1**, 128: 3589.1, 256: 3598.0 | 128 |
| `MLXCEL_QUANT_ROWS_MIN` | 0: **3532.3**, 64: 3609.0, 128: 3598.2, 256: 3589.6 | 128 |

No value beat the defaults by 1.5%, so the profile records the defaults, and it is the built-in catalog entry (`tuning-catalog/b200-gemma4-31b-nvfp4.json`, empty `env`). Turning off a step's change costs what that step measured: the prefill plan buckets 7.6%, the lane-layout norms below 128 rows 5.3%, the power-of-two fold 3.8%, the per-group activation quantization 3.2%. Runs that set a knob to its default value land at 3590 to 3604, 1.5% under the first defaults run, which is the spread the `--min-gain` default is set against. The tuner's tok/s (completion tokens over the measured round's wall time, after a warm-up round) is not the `vllm bench serve` number of the earlier steps (2984 at c=64) and is meant only for comparing runs of one search.

Validation: catalog tests (knob allowlist and scope, source priority, signature matching, every knob documented in `environment-variables.md`, built-in catalog parses) and tuner tests (prompts share no prefix across runs, search space follows device, quantization and `--include-numeric`) pass; a start with a crafted profile applies its allowed knob, skips an `LD_PRELOAD` entry and an out-of-range value, and keeps an operator-set value; a Qwen3-4B tune ran seven starts with a 0.5% spread and kept the defaults.

## Step 104: kernel tactics per device and a kernel tuner

The serving knobs of Step 103 are process-wide. The choices inside a launcher, such as how many heads one block of the fused head norm takes, how many query heads and splits a paged decode CTA takes, and whether the ring runs narrow or with three warps, depend on the GPU's SM count and shared memory, the model's GQA group and head dim, and the row count. This step adds a table those launchers read and a command that fills it (full description in [`docs/tuning-profiles.md`](../tuning-profiles.md#kernel-tactics-in-a-profile)).

- **Tactic table** (`kernels/kernel_tactics.{h,cpp}`). One entry per (op, geometry `(heads << 16) | head_dim`, power-of-two row bucket). The fused head norm + RoPE (`head_norm_rope_hpb`), the FP8 paged ring (`paged_ring_group`, `_splits`, `_narrow`, `_w3`) and the Gemma norm lane layout (`gemma_norm_lane`) read it after their env overrides and before their built-in rules. The ring's choice is now one function, `ring_plan`, which the launcher and the tuner both call.
- **Profiles carry it.** A tuning profile's `kernel_tactics` list is validated (known op, allowed value, row cap) and applied at start when the device matches. `mlxcel tune --serving` keeps an existing list and hands it to its children.
- **`mlxcel tune --kernels`** micro-benchmarks each cell on random operands of the model's shapes (decode buckets 1 to `--parallel`, prefill 512 and 2048). Candidates whose output differs from the rule's are left out unless `--include-numeric`.

Getting the micro-benchmark to predict serving took four corrections. Each one removed a false win:

| Correction | Before it | Evidence |
|---|---|---|
| Capture each cell's launches as one CUDA graph and replay it 16 times a sample | Every candidate measured 28 to 80 us, the host cost of a launch | Head norm then measured 3.8 us, ring 5.6 us |
| Check bit-identity at the tuned context and a long one (8x, 4096 to 32768) | The narrow ring at one row was bit-identical at 576 tokens and not at 4096; the table has no context axis | 10 exact entries dropped to 0 |
| Capture the rule twice (a control); drop candidates equal to the rule's own launch, read from the launcher | A 64-row global-layer candidate identical to the rule won by 9% | Two captures of the same launches: 225.7 and 207.6 us |
| Capture with `MLX_USE_CUDA_GRAPHS=0` (launches chained in order, as in a decode step); time only the tuned context | Overlapped launches measured throughput, and the long context dominated the sum; both favored the wrong split count | Tables chosen that way served slower (below) |

Serving A/B on Gemma 4 31B NVFP4 (512-token prompts, 128 output tokens, two rounds, profile on against off):

| Table | Entries | Kernel claim | c=1 tok/s on / off | c=4 | c=8 |
|---|---|---|---|---|---|
| Exact, one context | 10 | ring 1 row 5.60 to 3.84 us | 141.1 / 140.3 | | |
| Numeric, overlapped | 42 | ring 14 to 36% faster | 139.7 / 140.2 | | 875.8 / 888.6 |
| Numeric, chained, summed contexts | 15 | 3 to 10% faster | | 487.1 / 488.1 | 877.9 / 889.0 |

The first table's +0.6% at c=1 came from entries that change the numbers at long contexts, so it is not kept. With all four corrections, the full tune finds no exact tactic that beats the rules, and with `--include-numeric` one: global layer, one row, 12.0 to 10.9 us, about 0.15% of a decode step and below what serving resolves. The built-in rules were set on this B200 in Steps 60 to 101, so the B200 profile carries no `kernel_tactics`. The table is for devices and checkpoints those rules were not measured on.

Validation: tactic table tests (names, value ranges, bucketing, slot overflow, profile apply) and a reachability test (an entry changes the plan `paged_ring_plan` reports, only for its bucket and geometry; with the launcher's table lookup stubbed out the test fails); kernel shape tests for Gemma 4 and Qwen 3; launcher tests `paged_fp8` 13, `head_norm_rope` 4, `gemma_norm` 7, `paged_batch` 31 pass.

## Step 105: tensor-core affine 4-bit matrix-vector kernel

Step 104's tactic tuner was meant to carry the affine 4-bit `qmm_sm80` change at 9 to 64 rows. Measuring first showed the problem starts at one row. Qwen3-4B 4-bit decode on this B200 ran at 158 tok/s with `qmv_kernel` at 62.5% of GPU time, and kernel time by row count (nsys, Qwen3-4B shapes, bf16, weights rotated out of L2) was:

| Shape (N x K) | 1 row `qmv` | 2 rows multirow | 4 rows | 8 to 16 rows `qmm_sm80` | 64 rows |
|---|---|---|---|---|---|
| gate/up 9728 x 2560 | 22.3 us | 37.8 | 68.5 | 70.7 to 71.2 | 85.0 |
| down 2560 x 9728 | 46.1 us | 75.9 | 126.6 | 228.5 to 229.7 | 274.4 |
| k/v 1024 x 2560 | 4.25 us | 12.8 | 28.0 | 34.2 to 34.3 | 53.4 |

That is 0.3 to 0.6 TB/s for the single row, and a cost that grows with the row count where one weight read should serve every row. For comparison, a max-reduction reads 14 MB in about 6 us here and the NVFP4 tensor-core kernel (`fp_qmv_tc_single`) reads 21504 x 5376 at 1.9 TB/s where affine `qmv` manages 0.96. Unrolling `qmv`'s loads (bit-identical) and the existing row blocking took gate/up to 13.7 us and down to 22 us at best, which is not the fix.

`affine_qmv_tc` (overlay `quantized/qmm/qmv.cu`) uses `fp_qmv_tc_single`'s layout:
- A block owns 16 weight rows, its warps split K in 128-column steps, and each lane loads 16 bytes of two rows per step.
- Each nibble pair becomes `1024 + q` (f16) or `128 + q` (bf16) by a mask and an OR, minus the constant (exact). `q * scale + bias` is then one fused multiply-add in the activation dtype.
- `mma.sync m16n8k16` multiplies with fp32 accumulation. The nibble order pairs values (i, i + 4), so each lane permutes its activations to match with two byte permutes.
- Input row j rides in mma column j % 8 of tile j / 8, up to eight tiles share the dequantized fragment, and the block layout depends on the weight shape only. So a row is bit-identical at any row count from 1 to 64.

`QuantizedMatmul::eval_gpu` tries it first for 4-bit affine on compute capability 10.x. Kernel time:

| Shape | 1 row | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| gate/up 9728 x 2560 | 10.0 us | 13.1 | 13.4 | 15.3 | 18.5 | 38.2 | 58.4 |
| down 2560 x 9728 | 14.2 us | 19.9 | 20.3 | 21.8 | 20.6 | 46.9 | 88.1 |
| k/v 1024 x 2560 | 3.1 us | 5.3 | 5.4 | 5.6 | 4.4 | 14.1 | 25.8 |

(The 2-to-64-row and 32/64-row columns were measured before the layout rule settled on eight warps above 512 blocks and sixteen below; the 1- and 16-row columns are under the final rule.) The layout sweep that set the rule:

| Shape | 8 x 1 | 8 x 4 | 16 x 1 | 16 x 2 | 32 x 1 |
|---|---|---|---|---|---|
| 1024 x 2560, 1 / 16 rows | 3.72 / 5.04 | 3.67 / 4.98 | 3.23 / 5.26 | 3.14 / 4.43 | 3.10 / 5.08 |
| 9728 x 2560 | 10.03 / 18.48 | 10.41 / 16.61 | 10.73 / 17.77 | 10.18 / 19.22 | 13.97 / 22.26 |
| 2560 x 9728 | 19.56 / 38.16 | 17.88 / 24.90 | 13.71 / 24.40 | 14.17 / 20.64 | 13.25 / 20.37 |

Serving (`vllm bench serve`, 512 x 128, `--parallel 32`, two rounds, kernel on / `MLXCEL_AFFINE_QMV_TC=0`):

| Model | c=1 tok/s | c=8 | c=16 | c=32 |
|---|---|---|---|---|
| Qwen3-4B 4-bit | 311.4, 310.2 / 227.9, 227.9 | 1550.8, 1517.4 / 581.6, 581.5 | 1874.2, 1948.0 / 1000.1, 998.0 | 473.4, 477.8 / 465.8, 468.1 |
| Gemma 3 4B 4-bit | 232.5, 236.4 / 223.9, 229.1 | 565.0, 561.0 / 542.9, 544.1 | 631.1, 629.4 / 619.7, 614.7 | 669.7, 671.0 / 444.3, 655.0 |

Single-stream `mlxcel-bench-decode`: Qwen3-4B 262.6 to 306.5 and 314.7 tok/s; Gemma 3 4B 262.4 to 265.1 and 268.6. Gemma 3's matmul GPU time halves (197 to 102 ms over the run) while its wall time barely moves, so its single-stream decode and its 8-to-16-client serving (TPOT 12.8 to 22.8 ms) are bound elsewhere. Qwen3-4B's collapse at c=32 is the same in both arms. Both are open.

Numerics (`examples/logit_trace`, Qwen3-4B, 8 chunks of 128 teacher-forced tokens through width-one batched decode, against a float32 oracle that `scripts/mlx_lm_logit_trace.py --float32` builds by dequantizing every layer):

| Arm | top-1 disagreements with float32 | on decided positions | largest gap at a disagreement |
|---|---|---|---|
| `affine_qmv_tc`, 1 row | 15 / 1024 | 0 / 393 | 0.154 |
| `affine_qmv_tc`, 4 rows | 15 / 1024 (identical trace to 1 row) | 0 / 393 | 0.154 |
| stock (`MLXCEL_AFFINE_QMV_TC=0`), 1 and 4 rows | 19 / 1024 | 0 / 393 | 0.472 |
| mlx-lm 0.32.2 on CUDA | 18 / 1024 | 0 / 393 | 0.126 |

The kernel is closer to the weights than the kernels it replaces, and the reverted arm differs from it at 16 positions, so the trace reaches the change.

Validation: `affine_qmv_tc_tests` checks the product against the dequantized weight multiplied in f32 (three shapes covering both layouts and an odd step count, groups 32/64/128, bf16 and f16, 1 to 64 rows) and checks that rows 1 to 33 of a product equal the same rows of a 64-row product, byte for byte. Making the layout depend on the row count fails the second test; that negative control also failed the first, which exposed that a forced two-step layout dropped K's last step when the step count was odd (now it falls back to one step; the module passes under forced layouts 42, 84 and 162). The existing `qmv_` (10) and `quantized` (72) tests pass; Qwen3-4B and Gemma 3 4B generate correctly.

## Step 106: the affine kernel's block layout in the kernel tuner

Step 105 fixed `affine_qmv_tc`'s block layout by a shape rule measured on Qwen3-4B. The layout now reads the Step 104 tactic table as op `affine_qmv_layout`, keyed by the weight shape (`(N / 16) << 10 | K / 128`), and `mlxcel tune --kernels` measures it at each dense projection shape of an affine 4-bit checkpoint (q, k/v, o, gate/up, down, vocabulary), read from `config.json`. The overlay reaches the table, which lives in mlxcel-core, through a weak reference, so libmlx still links without it. `MLXCEL_AFFINE_QMV_TC_CONFIG` still wins over a table entry.

Two choices keep the Step 105 contracts:

- One layout per shape for every row count. The launcher reads the entry at one row for any count from 1 to 64, so a row's result still does not depend on how many rows ride with it. The tuner times a candidate over the whole decode bucket set at once (one launch at each of 1, 2, 4, ..., 64 rows per sample).
- Every layout sums the same fp32 products in another order, so no candidate is bit-identical to the rule, and the Step 104 gate would drop them all. For this op the gate is one bf16 rounding step instead: each output within 2^-7 relative of the rule's, plus 1e-4 of the largest output. The other ops keep the bit-identical gate.

Tuner on Qwen3-4B 4-bit, B200 (sum of one launch at each of 1 to 64 rows, us):

| Shape (N x K) | Rule | Rule, second capture | Tuned | Layout |
|---|---|---|---|---|
| q 4096 x 2560 | 76.13 (16x2) | 76.56 | 67.70 | 8x4 |
| k/v 1024 x 2560 | 49.12 (16x2) | 48.75 | kept | 16x2 |
| o 2560 x 4096 | 94.23 (16x2) | 94.87 | 85.03 | 8x4 |
| gate/up 9728 x 2560 | 143.60 (8x1) | 143.57 | 120.91 | 4x1 |
| down 2560 x 9728 | 172.99 (16x2) | 172.83 | 163.98 | 8x1 |
| vocabulary 151936 x 2560 | 1449.33 (8x1) | 1448.76 | 1101.99 | 2x1 |

The vocabulary projection gains most (24%, 9496 blocks of 16 rows); the Step 105 rule was measured on the layer shapes only. The head-norm cells keep the rule, as in Step 104.

Serving with the tuned profile (`MLXCEL_TUNING_PROFILE`, server log `5 kernel tactics set`) against profiles off, Qwen3-4B, 512 x 128, release build, two alternating rounds:

| Concurrency | Rule tok/s | Tuned tok/s | Rule TPOT ms | Tuned TPOT ms |
|---|---|---|---|---|
| 1 | 310.7, 311.3 | 312.8, 312.1 | 2.87, 2.87 | 2.85, 2.85 |
| 8 | 1552.4, 1521.1 | 1431.9, 1553.1 | 3.63, 3.70 | 3.60, 3.59 |
| 16 | 1936.9, 1939.6 | 2001.9, 1981.7 | 5.54, 5.54 | 5.33, 5.33 |

TPOT drops in every pair (c=16 -3.8%, c=8 -2%, c=1 -0.7%). The 1431.9 at c=8 is a throughput outlier with a lower TPOT than both rule rounds: output throughput also counts prefill and queueing.

Teacher-forced trace (Qwen3-4B, 1024 positions; `examples/logit_trace.rs` now applies a profile named in `MLXCEL_TUNING_PROFILE`, and none otherwise):

| Arm | top-1 disagreements with float32 | on decided positions | largest gap at a disagreement |
|---|---|---|---|
| tuned layouts, 1 row | 16 / 1024 | 0 / 393 | 0.076 |
| tuned layouts, 4 rows | 16 / 1024 (same trace as 1 row) | 0 / 393 | 0.076 |
| rule layouts (Step 105), 4 rows | 15 / 1024 | 0 / 393 | 0.154 |

The tuned arm differs from the rule arm at 8 positions, none decided, so the trace reaches the table; a rerun of the rule arm is identical to Step 105's.

Validation: `affine_qmv_tc_table_entries_change_the_layout_for_every_row_count` sets an entry and checks that the launcher takes it, that the output changes and stays within one rounding step, and that rows 1 to 33 under the entry equal a 64-row product byte for byte; with the launcher's table lookup stubbed it fails. Tests for the shape key, the allowed values, the shapes read from `config.json` (Qwen3-4B; NVFP4 and 8-bit list none) and the candidate filter pass, as do the Step 104 tactic tests and the Step 105 kernel tests.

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
| Small kernels around attention: RMSNorm (hidden and per-head), RoPE, elementwise; fusion candidates | hidden-size sandwich norms done, Step 13 (83.1 to 88.5 tok/s); attention prologue fusion measured no gain with graphs on, Step 14 |
| NVFP4 MLP GEMV memory depth | done, Step 15 (down 29.6 to 23.9 us, decode 88.5 to 91.2 tok/s); gate/up stacking measured +0.2%, parked |
| bf16 attention GEMVs: q/k/v in one launch | measured, Step 16: one GEMV saves 1.6 ms of kernel time and no wall time, since the graph already runs q, k and v concurrently; stays opt-in |
| bf16 GEMV memory depth (FlashInfer direct GEMV) | done, Step 18 (90.9 to 92.8 tok/s), all CUDA bf16/f16 single-vector GEMVs |
| W4A4 MLP with static activation scales, one primitive | done as opt-in, Steps 19 and 20 (92.7 to 101 to 103 tok/s with gate and up as one GEMM); quality not shown better or worse than W4A16 |
| Decode attention: KV read once per KV head, head dim 512 on a fused path | done, Step 21 (93 to 99.5 tok/s W4A16, 103 to 110 W4A4) |
| W4A4 down GEMM split-K (stream-K scheduler) | measured, Step 21: 42 to 126 CTAs left it at 20 us; reverted |
| Programmatic dependent launch (encoder, GEMV, norms, SDPA, W4A4) | parked, Step 22: +2.5% W16 decode, 0 on W4A4, wrong output with some site combinations |
| Kernel-read scalars in managed memory (norm eps/rows, layer scalar, W4A4 scales, NVFP4 global scales) | done, Step 23 (W16 about 101.5, W4A4 115 to 117 tok/s) |
| Next layer input norm fused into the post-feed-forward kernel; Gemma norm kernels made bit-identical to MLX `rms_norm` | done, Step 24 (W16 about 104.3, W4A4 about 117.7 tok/s) |
| Every checkpoint weight under 16 KB moved to device memory at load | no gain, Step 25; hook removed, `device_resident` kept |
| W4A4 down GEMM deterministic split-K, 2 to 4 splits | slower, Step 26 (third attempt after Steps 17 and 21); parked |
| L2 prefetch of `o_proj` during the attention core | slower, Step 27 (W4A4 118.7 to 115.1); parked |
| W4A4 GEMMs on SM pairs (CUTLASS 2SM, 256x64 tile) | done, Step 28 (W4A4 117.8 to 121.3 tok/s, bit-identical) |
| Direct NVFP4 GEMV with CUDA-core dequantization (W16 path) | slower, Step 29 (104.1 to 99.8); parked |
| 32-byte weight loads in the bf16 GEMV for K 8192 to 16384 | done, Step 30 (W4A4 122.2 to 123.3 tok/s) |
| L2 prefetch of the W4A4 down plane; 128-wide K tile for more stages | slower or equal, Step 31; reverted |
| Rolling TMA L2 prefetch in the W4A4 mainloop (FlashInfer `use_prefetch`) | 10 to 13% slower, Step 32; parked |
| Row-wide bf16 GEMV (one 16-byte slice per thread, 4 rows per CTA) | faster alone, no decode change (q/k/v already concurrent), Step 33; parked |
| 8-wide activation tile for W4A4 decode GEMMs (FlashInfer's M = 1 tactic) | +2%, down 17.6 to 15.9 us, bit-identical, Step 34; default under W4A4 |
| Split-K on the 8-wide tile (CUTLASS stream-K) | 120.2 against 125.5 tok/s, Step 34 (fourth split-K attempt; only a cluster DSMEM reduction like FlashInfer's is left untried) |
| bf16 GEMV with `fma.rn.f32.bf16` and one row per CTA (FlashInfer direct GEMM's SASS) | W16 +0.9%, o_proj 14.4 to 13.5 us; trace 2/125 decided, Step 35; default on sm_100 |
| W4A4 input quantization fused into the post-attention norm (vLLM's fused add/RMSNorm/FP4 quant) | bit-identical but 125.3 against 126.6 tok/s, Step 36; parked (one-CTA norm puts the quantization on one SM) |
| Paged decode after main's #3668 (CLI and server on the paged pool): lookahead for pool-backed layer state, step-input staging in `DirectEngine`, paged split-KV kernel | done, Step 37 (W4A4 75 to 116 tok/s; dense ring 126.5; server c=1 TPOT 13.50 to 12.89 ms) |
| Vector loads in the paged v2 partial kernel; page-table scalars as template arguments | no gain, Step 37; parked / reverted |
| Decode-graph replay (#3668) in the raw-completion engine, to remove the per-step MLX graph rebuild | done, Step 38 (W4A4 115.6 to 129.5 tok/s; W16 108.5 to 107); needed `is_equivalent` on the W4A4 primitive and device copies of captured constants |
| Server per-step overhead (c=1 greedy TPOT 12.3 ms against 7.7 ms a token in the bench) | done, Steps 40 and 41: the per-slot KV bound kept every `--parallel` launch off the pipeline, and the FP8 split kernel decoded E4M3 in software (c=1 greedy 7.56 ms) |
| W4A4 as the default for ModelOpt NVFP4 | done, Step 42 (sm_100 only; GB10 needs an SM120 port, MXFP4 has no activation scale) |
| Server c=8 (21 ms a step for eight rows against SGLang's about 8.7 ms) | partly, Steps 43 and 44: multi-row GEMV slower than cuBLAS at eight rows (parked); four keys per warp with one softmax update in the split attention (c=8 303.8 to 435.5 tok/s, TPOT 14.3 ms); open: attention projections on cuBLAS split-K (about 4 ms a step), prefill interleaving |
| Server decode graphs for sampled (non-greedy) requests | open, Step 41 (9.93 ms against 7.56 greedy) |
| Next-layer input norm fused on the paged decode path (`forward_batched_decode`), plus the final norm | done, Step 39 (W4A4 129.4 to 134.3, W16 106.8 to 110.3 tok/s; bit-identical) |
| Remaining gap to SGLang per layer: MLP W4A4 path (43 against 71 to 94 us), attention prologue with FP8 KV, norm count, one-stream ordering | open, Step 18 table |
| NVFP4 prefill on bf16 tensor cores (dequantize + cuBLASLt) | done, Step 6 |
| Native NVFP4 (W4A4) prefill through cuBLASLt block-scaled FP4 | done as opt-in, Step 7; default-on waits for a quality measurement |
| Prefill `ternary_g_nd` (11% of a 2048-token prefill) | open |
| Reduced-precision attention projections and `lm_head` (over half the decode bytes) | open; changes numerics |
| Arch-specific builds (`100a`, `103a`); B300 compile check | partly done: `fp_qmv.cu` and `fp_quantize.cu` already get the arch-specific image |
| Server batched decode: MLP rows 9 to 32 fell to qmm_sm80 | done, Step 8 (TPOT at c=8 74.9 to 50.3 ms) |
| Server batched decode host time: unconditional cache release between steps | done, Step 9 (c=8 TPOT 48.6 to 42.6 ms; c=1 23.1 to 17.9 ms) |
| Server architecture: static memory plan, per-layer-type KV pool, bucketed CUDA graph replay with fixed buffers, whole-batch kernels, host/GPU overlap, token-budget scheduling | proposed as an epic; the remaining gap to vLLM and SGLang is structural |
| Requantized attention projections (opt-in, Step 10) | done; MXFP8 +4% decode at near-tie-only changes, NVFP4 rejected on quality |
| tcgen05 `kind::f8f6f4` GEMV (FP4 weights expanded inside the tensor core, FP8 activations, W4A8) | planned; changes numerics, measured with the logit trace |
| Server single-stream decode 22.5 ms against 12.0 ms on the engine path | next |
| Paged KV slab sized as full attention at the slot window in fp16; sliding layers and FP8 KV not used; `auto` budget unrelated to free memory | open |
| Teacher-forced logit trace for Gemma 4 | usable; an apparent defect turned out to be the instruction-tuned checkpoints' high loss on raw text (see Step 2 validation) |
| Gemma 4 batched prefill (one `[B, L]` forward per cohort) | done as opt-in, Step 59 (`MLXCEL_GEMMA4_COHORT_PREFILL=1`); about 5% slower at c=8, cause not settled |
| Plan and heuristic caches keyed on exact prefill shapes (cuDNN SDPA, cuBLASLt) | done, Step 59: length buckets for both, default on; c=1 p99 TTFT 109 to 47 ms |
| Prefill KV writes split per block after the first wave (recycled pool rows reused in descending order) | done, Step 60: ascending reuse, c=8 680.9 to 761.5 tok/s |
| W4A4 prefill GEMMs on the decode-shaped 64-wide tile | done, Step 62: 128-wide 2-SM tile at 128 rows or more, pp512 +4.4% |
| Low c=8 runs when a request joins its wave late (NVRTC compiles per batch size in paged split attention) | done, Step 63: split count at runtime, first 7+1 wave 3 s to 0.3 s |
| Top-k sampler cost at batch 8 (256 us against SGLang 59) | done, Step 64: merge-based selection, 102 us |
| 7+1 split waves from a contended prefill cut 512 + 14 | done, Step 65: no sliver tail under contention |
| Per-head q/k/v norm and RoPE launches (300 per step at batch 8) | done, Step 66: two fused launches per layer, c=8 +1.8% |
| fp8 encode inside the KV row scatter (Step 67) | done: 113 cast launches per step removed, c=8 about +10 tok/s |
| Head norm and RoPE kernel on prefill chunks (Step 68) | done: bit-identical, prefill wall time unchanged |
| Overlap prefill graph build with GPU work (Step 69) | parked: within noise |
| GPU outputs never reuse host-touched unified buffers (Step 70) | done: test slowdowns gone, serving unchanged |
| Cohort prefill recheck (Step 70) | opt-in: TPOT better, TTFT worse |
| Multi-row causal prefill folds batch into heads (Step 71) | done: cohort attention 3.4x faster, bit-identical |
| Cohort prefill on prefill-heavy load (Step 72) | opt-in: +10 to 15% req/s at 512x2, neutral at 512x128 |
| Prefill head norm and RoPE kernel, fused QKV (Step 73) | negative: no serving change; warp-per-row parked |
| SGLang prefill batch limits, 64 rows and 16384 tokens (Step 74) | negative: slower than 4 rows on 512x2 and 512x128 |
| Prefill sandwich norms, one thread per lane (Step 75) | superseded by Step 77 |
| 16-byte strided copies for prefill bucketing pads (Step 76) | done: copies 173 to 143 ms per profile; bucket-off and cuDNN dynamic shape measured, not kept |
| Prefill sandwich norms, lane layout with lazy weights and exact grid (Step 77) | done: 525-row norms 18.7 to 13.4 us; 512x2 TTFT about 6 ms lower |
| SDPA prefill output view and in-place padded q (Step 78) | done: copies 146.6 to 92.2 ms per profile; 512x128 813.5 against 803.2 tok/s |
| Bucket-padded k and v with a zero-tail producer contract | open |
| Large prefill cohorts after Steps 77/78 (Step 79) | mixed: TPOT 0.4 ms lower, TTFT higher; 512x2 bimodal (37 or 29 req/s); default kept |
| Static NVFP4 activation quantization at prefill (Step 79) | open: 1.7 TB/s; exp tanh and four groups per thread both unchanged |
| Idle-wake admission window (Step 80) | done, default 5 ms: with large cohorts 512x128 844.5 tok/s, TPOT 7.93 ms; c=1 unchanged |
| Cohort prefill and SGLang-sized caps by default (Step 81) | done: 512x128 c=8 845.7 tok/s, 2048x128 c=8 390.5 tok/s, 512x2 37.4 req/s; c=1 unchanged |
| Batched cohort KV write into the pool (Step 82) | parked, then done in Step 83 |
| Batched cohort KV write with reused pair arrays; warm-ups do not open the admission window (Step 83) | done: 512x128 c=8 868 tok/s, TTFT 170 ms (SGLang 168 to 171); 512x2 42 req/s; c=16 1256 tok/s; c=1 unchanged |
| c=8 decode against SGLang; fewer W4A4 stages (Step 84) | measured: +180 us a step, spread; fewer stages slower |
| Default prefill queue below `--parallel` (Step 84) | done: at least the slot count |
| Narrow ring for multi-wave paged attention (Step 84) | done: c=16 +4.4%, c=32 +4.2%, c=64 +2.2%; c=8 unchanged |
| Gemma norms at 64 decode rows (Step 85) | done: c=64 +3.5 to 4.9%, c=8 unchanged |
| Gemma norm kernels in large prefills (Step 86) | done: 16K rows 343 to 180 us, c=64 +1.5%, 8K TTFT -1.9% |
| One q/k/v GEMM from 16 rows (Step 88) | done: c=16 +4.6%, c=64 +3.1%, c=8 unchanged |
| Attention ring kernel at 64 rows | Step 89: sliding 67.6 to 64.1 us; Step 91: global 46.3 to 36.7 us; Step 92 (copy issue): sliding 56.6 us, global 32.5 us; Step 96: sliding 55.0 us; open: sliding 55.0 against 52.5 us SGLang, global 32.5 against 29.8 |
| Head norm and RoPE, four heads a block sharing the angle table | done, Step 94: global q 10.6 to 10.0 us, global k/v 5.8 to 4.4 us, step 11.50 to 11.47 ms; the angles cost about 1 us of the global query kernel |
| Head-dim-256 ring: three warps a CTA when it saves a wave | done, Step 96: sliding layer 56.6 to 55.0 us at 64 rows; c=32 TPOT 10.54 to 10.21 ms |
| W4A4 GEMM tactic autotuning (FlashInfer-style, cached per device) | done, Step 95: on by default; keeps the hand-chosen tactics for Gemma 4 on the B200; the ring kernels can not take it (MLX custom kernels in the graph, time set by each row's length), so Step 96 chose their warps by a wave rule instead; the cuBLAS bf16 GEMMs already beat SGLang's per call |
| W4A4 MLP GEMMs at 17 to 64 rows (SGLang: 32-wide down tile, 4x1 gate+up cluster) | done, Step 93: down 18.6 to 18.0 us, gate+up 25.4 to 24.4 us in serving, step 11.59 to 11.50 ms; open: gate+up 24.4 against 22.8 us |
| Decode padding for Gemma 4 rows (model-owned layer state) | open |
| Key/value head norm and RoPE folded into the FP8 pool write | done, Step 97: 120 fewer launches a step, step 11.37 to 11.22 ms, c=32 TPOT 10.30 to 10.00 ms, same slab bytes |
| Prefill activation FP4 quantization | done, Step 98: one thread per group from 128 rows, 16k-row launch 967 to 525 us (GeGLU) and 158 to 50 us, same bytes |
| Cohort finalize: block-id hashing, results before donation | done, Step 99: 64-row finalize 20-30 to 9-11 ms, results no longer wait on donations, c=64 2915 to 2981 tok/s |
| cuDNN plan builds for new prefill cohort sizes | done, Step 101: folded prefill attention in power-of-two row pieces, no plan builds after the first cohort, c=64 2953 to 2996 tok/s |
| Shared-code reach of Gemma 4 kernels | done, Step 102: fused q/k norm + RoPE in `forward_split_attention` (Qwen 3, Qwen 3 MoE), Gemma sandwich norms in Gemma 2/3, bit-identical; W4A4 autotuner env renamed |
| Affine 4-bit GEMM at 9 to 64 rows on sm_100 (`qmm_sm80`, ~80% of Qwen3-4B / Gemma 3 4B c=16 decode) | done, Step 105: `affine_qmv_tc` for 1 to 64 rows; Qwen3-4B serving c=1 +37%, c=8 2.6x, c=16 1.9x; Gemma 3 4B bound elsewhere (open) |
| `affine_qmv_tc` block layout per device and shape | done, Step 106: tactic table op `affine_qmv_layout`, tuned by `mlxcel tune --kernels`; Qwen3-4B TPOT -3.8% at c=16 |
| Tuning profiles and `mlxcel tune --serving` (per device and checkpoint, catalog sources) | done, Step 103: Gemma 4 B200 search keeps the defaults (no knob above 1.5%); built-in catalog entry recorded |
| Kernel tactics per device (heads per block, GQA group, splits, ring width by row bucket) and `mlxcel tune --kernels` | done, Step 104: B200 rules already best for Gemma 4 (no exact entry; one numeric entry at 0.15%); four micro-benchmark corrections recorded |
| c=64 measured window against SGLang (5.76 against 4.80 s) | open: prefill 27.4k against 35.2k tokens/s (attention cuDNN bf16 181 against FP8 fmha 94 ms, head norms and copies 413 against 268 ms), GPU idle 472 against 73 ms at cohort changes (64-row finalize 18 ms, done in Step 99; one- or two-row prefills ahead of the cohort: a longer admission window was within noise, Step 100) |
| 64-row decode step against SGLang (11.22 against 10.98 ms after Step 97) | open: MLP GEMMs +168 us a step (gate+up 24.3 against 23.1 us, down 18.0 against 17.1; the tactics match, so likely SGLang's programmatic dependent launch), attention +107 us, sampler +40 us |
