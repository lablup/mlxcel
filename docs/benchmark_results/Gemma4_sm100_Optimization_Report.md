# Gemma 4 31B NVFP4 on sm_100: optimization report

Running record of the work to raise `gemma-4-31b-it-nvfp4` throughput on NVIDIA B200 (sm_100), with B300 (sm_103) as the second target. Each step records the hypothesis, the measurement, and the outcome, including attempts that did not pay off, so the method can be reapplied to other models and other datacenter Blackwell parts.

Every measurement in this report is also a row in [`Gemma4_sm100_Optimization_Runs.csv`](Gemma4_sm100_Optimization_Runs.csv) (one row per run and metric, with the step, variant, build profile and CUDA graph setting), so progress charts can be drawn from it directly. The microbenchmark used in Step 2 is `scripts/bench/fp4_gemv_microbench/fp4_gemv_bench.cu`.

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

Model, pp512/tg128, `test-fast` build (release numbers follow in the next update):

| Arm | Graphs off decode | Graphs on decode | Prefill |
|-----|-------------------|------------------|---------|
| `MLXCEL_FP_QMV_TC=0` (stock) | 51.29 tok/s | 60.40 tok/s | 2623 to 2952 tok/s |
| TC4 | 57.11 tok/s (+11%) | 79.44 tok/s (+32%) | 2882 to 2987 tok/s |

### Validation

- Microbenchmark: relative error against the fp64 reference is 1.64e-3 (gate/up) and 1.66e-3 (down) for both the stock arithmetic and TC4; both are the bf16 rounding of the output.
- Greedy generation through `mlxcel-server`, 8 prompts, up to 200 tokens, stock against TC4: 5 of 8 identical over the whole length; the other 3 first differ at tokens 76, 117 and 150, each at a near-tie (the chosen token's logprob is -0.625 to -0.75 in both arms).
- The teacher-forced `examples/logit_trace` could not be used. It did not compile on the branch base (`Gemma4MtpTargetAdapter::new_with_block_size` was renamed in #3643; fixed here by calling `fallback_with_block_size`), and once built it loses the context for Gemma 4: the stock arm scores a mean NLL of 10.6 and 22% top-1 on `docs/architecture.md` in the `chain` arm and NLL 7 to 26 per position in the generic arm, while `mlxcel generate` on the same checkpoint is coherent. The harness still passes caches that the scheduler-owned Gemma 4 forward from #3643 no longer reads. Two runs of the stock arm were byte-identical, so the harness is deterministic, just not measuring a model with context.

## Plan

1. Decode NVFP4 GEMV on tensor cores, numerics unchanged (W4A16, fp32 accumulation).
2. RMSNorm and the small elementwise kernels around it (2.4 ms per token in 414 launches).
3. CUDA graph capture for Gemma 4 on sm_100, after a determinism check.
4. Native NVFP4 (W4A4) through the block-scaled tensor-core path: cuBLASLt `qqmm` for prefill, using the checkpoint's `input_scale`; this changes numerics and is gated on a logit-trace comparison.
5. Optional reduced-precision attention projections and `lm_head` (they are over half the decode bytes), gated the same way.
6. Build for `100a`/`103a` so architecture-specific instructions are available; B300 (sm_103) is compile-checked only on this host.
