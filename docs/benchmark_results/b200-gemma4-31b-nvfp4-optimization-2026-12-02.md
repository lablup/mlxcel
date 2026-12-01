# Gemma 4 31B NVFP4 on B200: optimization log

Running record of the work to raise `gemma-4-31b-it-nvfp4` throughput on NVIDIA B200 (sm_100), with B300 (sm_103) as the second target. Each step records the hypothesis, the measurement, and the outcome, including attempts that did not pay off, so the method can be reapplied to other models and other datacenter Blackwell parts.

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

## Step 2: NVFP4 GEMV kernel (in progress)

Microbenchmark: the exact decode shapes (gate/up 21504 x 5376, down 5376 x 21504, NVFP4 group 16, bf16 activations), eight weight copies rotated per iteration so every launch streams from HBM rather than the 126 MB L2, error measured against an fp64 host reference.

| Variant | gate/up | down | Notes |
|---------|---------|------|-------|
| upstream `fp_qmv_single` (in-model, from nsys) | about 44 us | about 44 us | one warp per row, 16 B weight load per lane per step |
| load-only (same access pattern, no math) | 10.8 us (6.0 TB/s) | 10.7 us (6.1 TB/s) | the memory floor for this access pattern |
| V1: R rows per warp, U-step unrolled loads, f16 bit-trick dequant, fp32 FMA | 29.4 us (R=4, U=2) | 33.3 us (R=2, U=4) | 1.3x to 1.5x over upstream, error unchanged |
| V2: as V1, integer-only dequant into fp32 subnormal range (no F2F) | 32.6 us | 35.3 us | no better than V1 |

Conclusion so far: once loads are deep enough, the CUDA-core GEMV is instruction-issue bound (about 14 values per SM per clock, roughly nine instructions per weight), not bandwidth bound and not bound by any single slow instruction. Reaching the 6 TB/s floor needs the per-weight instruction count cut several-fold, which points at the tensor cores: dequantize to 16-bit and run `mma.sync`, where the only per-weight CUDA-core work is the dequant.

## Plan

1. Decode NVFP4 GEMV on tensor cores, numerics unchanged (W4A16, fp32 accumulation).
2. RMSNorm and the small elementwise kernels around it (2.4 ms per token in 414 launches).
3. CUDA graph capture for Gemma 4 on sm_100, after a determinism check.
4. Native NVFP4 (W4A4) through the block-scaled tensor-core path: cuBLASLt `qqmm` for prefill, using the checkpoint's `input_scale`; this changes numerics and is gated on a logit-trace comparison.
5. Optional reduced-precision attention projections and `lm_head` (they are over half the decode bytes), gated the same way.
6. Build for `100a`/`103a` so architecture-specific instructions are available; B300 (sm_103) is compile-checked only on this host.
