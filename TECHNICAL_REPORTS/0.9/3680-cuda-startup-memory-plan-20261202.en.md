# Technical Report: PR #3680 - CUDA server startup memory plan with per-layer paged KV slabs

**Date**: 2026-12-02
**Status**: Merged (closes #3664, part of epic #3671)
**Languages**: Rust, C++ (bridge accessor)
**Risk Level**: Medium (changes CUDA server startup sizing; Metal and ROCm are unreachable by construction)

## Summary

A CUDA `mlxcel-server` now plans its memory once, after the weights load and before the scheduler starts. It profiles one prefill to measure the activation peak, reads the device's total and free memory, sizes the paged KV pool per layer from the model's own KV geometry, bounds MLX's buffer cache and installs an allocator limit. The run refuses to serve, with a message naming the numbers and the knobs, when `--parallel` sequences at the per-slot context do not fit. A new `--gpu-memory-utilization` flag (env `MLXCEL_GPU_MEMORY_UTILIZATION`, default 0.90) sets the share of the device the plan sizes against. On GB10, Gemma 4 31B NVFP4 at `--parallel 32 --ctx-size 262144` starts, logs its slab sizes and KV capacity, and serves the c=32 512/128 cell with zero failed requests and no NVRM error.

## 1. Problem

Before this change the paged pool used one uniform slab size for every layer, and the block budget counted every layer as if it had the same KV width. Gemma 4 31B has 50 sliding layers (window 1024, 16 KV heads x 256) and 10 full-attention layers (4 KV heads x 512), so the uniform estimate both over-reserved the sliding layers and gave the full layers slabs too small for 32 sequences of 8192 tokens. Fused decode then fell back to multi-slab gathers. Nothing bounded MLX's buffer cache on CUDA, and nothing compared the plan against free memory on a shared unified-memory host.

## 2. Design

### 2.1 Per-layer geometry

`LanguageModel::paged_layer_geometry()` returns one `PagedLayerGeometry` per layer: kind (full, sliding with its window, or no storage), KV heads, head dim, a `shared_kv` flag and whether the layer lives in the pool. Gemma 4 (text, VL and unified wrappers) implements it from its config. Since #3676 Gemma 4 sliding layers use dense ring caches on CUDA, so they are reported `outside_pool()`. The plan reserves their bytes (`window` tokens per sequence) outside the pool budget. Models that return `None` keep the previous budget and slab size, pinned by a test.

### 2.2 Per-layer slabs

`PagedBlockPool` keeps a slab size per layer (`set_layer_slab_blocks`). A full layer gets `ceil(per_slot_ctx / block) * parallel` blocks and a pooled sliding layer `(ceil(window / block) + 2) * parallel`. Both also get the rows the prompt cache may pin. Non-pooled layers keep the floor. A layer whose rows outgrow its planned slab logs one `paged KV planning miss` warning.

### 2.3 Budget arithmetic

`kv_budget = utilization * total - (weights + max(activation peak, cache limit) + v2 workspace)`. A second bound is `free - max(peak, cache) - workspace - (1 - utilization) * total`, and the smaller of the two wins. Two corrections came out of the GB10 runs:

- The first version added the activation peak and the cache limit. The cache holds freed activations that the next forward reuses, so the same bytes were counted twice, and the 262144 run refused to start, needing 47.00 GiB of KV against 34.29 GiB available. The plan now reserves the larger of the two.
- The profile peak now excludes what the profile forward leaves alive (its own KV and logits), which the plan already counts per layer.

On a unified-memory CUDA device (GB10, Thor, Orin), the driver's free figure excludes reclaimable page cache, including a checkpoint just read from disk, so the plan takes the kernel's `MemAvailable` when it is larger.

### 2.4 Cache bound

Unless `MLXCEL_CACHE_LIMIT` is set, the cache bound is `1.25 * activation peak` kept within 2 to 8 GiB. The 8 GiB cap comes from the sweep in section 3.3 under the issue's rule: keep the derived formula only if it is within 3% of the best TPOT.

### 2.5 K == V is not applicable to Gemma 4

The issue proposed one shared slab for layers whose K and V are the same tensor. In Gemma 4 only the raw projection is shared. K then gets `k_norm` (RMSNorm with weight) and partial rotary RoPE (factor 0.25 on full layers), and V gets `v_norm` (`RMSNormNoScale`) and no RoPE, so the cached K and V differ. A shared slab would corrupt attention, so this was not implemented. `shared_kv` remains in the geometry type for byte accounting only, and no model sets it.

### 2.6 Gating

The plan runs only when `gpu_backend_kind() == Cuda`, the model reports geometry, `--kv-cache-budget` is `auto`, the backend is not dense, and `MLXCEL_PAGED_SLAB_BLOCKS` is unset. Metal and ROCm never reach it. A test walks `GpuBackendKind::ALL`.

## 3. Validation (GB10, sm_121, 128 GB unified)

The host was shared with other sessions' builds and tests during every run (load average 15 to 25), so the timing numbers are indicative only. The gate is correctness and the 262144 acceptance run.

### 3.1 Acceptance at 262144 context

`mlxcel-server -m models/gemma-4-31b-it-nvfp4 --parallel 32 --ctx-size 262144`, default flags:

```
Startup memory plan (--gpu-memory-utilization 0.90): weights 30.39 GiB, activation peak 11.21 GiB, cache limit 8.00 GiB, KV need 47.00 GiB, KV budget 51.59 GiB (utilization cap 67.86 GiB, free-memory cap 51.59 GiB), allocator limit 93.25 GiB profile_tokens=2048
Paged KV slabs: 10 full layers x 9011 blocks, 50 dense (outside the pool) layers
KV capacity: 262144 full-attention tokens (32 sequences at 8192 tokens per slot), sliding layers sized for 32 sequences
```

The c=32 512/128 cell completed 128/128 requests with 0 failures (TPOT median 608 ms, output 45.0 tok/s). Host-wide used memory (MemTotal - MemAvailable, other tenants included) peaked at 96.9 GiB, under `0.90 * 121.69 + 2 = 111.5 GiB`. The NVRM count was 461 before and after.

### 3.2 Before and after, `--parallel 32 --ctx-size 32768`, 2 interleaved rounds

The before arm is main at `927e71510`. Each cell shows paired deltas, after minus before, per round.

| c | TPOT median ms (before / after) | TTFT median ms | output tok/s | TPOT delta per round |
|---|---|---|---|---|
| 1 | 170.6, 159.8 / 163.8, 159.5 | 857, 823 / 837, 817 | 5.6, 6.0 / 5.9, 6.0 | -4.0%, -0.2% |
| 8 | 298.3, 283.0 / 289.1, 285.0 | 3699, 3626 / 3779, 3667 | 23.1, 26.0 / 25.2, 25.7 | -3.1%, +0.7% |
| 32 | 573.9, 558.6 / 559.2, 599.9 | 13968, 13636 / 14064, 13678 | 47.1, 48.3 / 48.1, 44.2 | -2.6%, +7.4% |

The deltas change sign between rounds at c=8 and c=32, so they are within the noise of a loaded host. Neither direction is claimed.

### 3.3 Cache-limit sweep (branch binary, 2 rounds)

| cache bound | c=8 TPOT median ms | c=32 TPOT median ms |
|---|---|---|
| derived 1.25 x peak (14.0 GiB) | 289.1, 285.0 | 559.2, 599.9 |
| 4 GiB | 285.2, 288.8 | 557.6, 586.1 |
| 8 GiB | 281.8, 285.3 | 545.9, 545.7 |
| 16 GiB | 287.1, 281.4 | 565.1, 554.1 |
| 32 GiB | plan refused (round 1), 287.5 | plan refused (round 1), 549.2 |

The 8 GiB bound was best at both concurrencies. The derived 14 GiB came within 1.2% at c=8 but trailed by 6.2% at c=32, so the derived formula was capped at 8 GiB. In round 1 the 32 GiB arm refused to start: free memory was lower, and a 32 GiB cache left 27.79 GiB against a 29.50 GiB KV need. That is the plan's intended refusal. n=2 on a shared host is thin evidence; the B200 follow-up should re-sweep.

### 3.4 Tests

- mlxcel `memory_estimate` 76, `memory_plan` 8, `model_worker` 46, `gemma4` 314 (41 ignored), `cli_input` 170.
- mlxcel-core `cache::paged` 158, `paged_geometry` 1, `memory::` 27, `per_layer_slab` 1.
- Scoped clippy with `--features cuda` and `cargo fmt --check` are clean, and `check_env_var_docs.py` passes.
- The geometry test checks the 31B fixture against the hand calculation within 1%, and the None-geometry test pins the old values.

## 4. Deferred

These are deferred to the B200 follow-up measurement issue:

- the B200 c=32 TPOT target (138.8 ms)
- the `nvidia-smi` peak check
- the B200 run of the 262144 acceptance

The shared K/V slab is not applicable (section 2.5).
