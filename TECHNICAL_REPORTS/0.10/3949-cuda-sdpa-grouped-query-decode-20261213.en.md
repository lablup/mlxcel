# Technical Report: PR #3949 - Read each KV row once in the deterministic decode SDPA

**Date**: 2026-12-13
**Status**: Needs Follow-up (open at the time of writing; Refs #3928, which stays open because acceptance criterion 1 is not met: Qwen3-4B at 3K keys is 1.8 percent behind the default; the default is not flipped; measured on GB10 sm_121 only, on base `85a9a7f0e` plus the change and not re-measured on the current base `eeeadb5bf`; Metal not run)
**Languages**: CUDA C++, C++, Rust (tests), Python (tooling)
**Risk Level**: Low (the new kernel gives the bits of the upstream pass, so output does not change for any caller; throughput changes for every one-row two-pass caller of `sdpa_vector` with a whole group of 2, 4 or 8 query heads per KV head, with `MLXCEL_SDPA_VECTOR_GQA=0` as the kill switch)

## Executive Summary

`MLXCEL_SDPA_DETERMINISTIC=1` makes CUDA temperature-0 decode reproducible by moving the one-row decode SDPA off cuDNN's stream-K engine onto MLX's `sdpa_vector`. Past 1024 keys that route runs a two-pass kernel whose first pass launches one block set per query head, so a model with four query heads per KV head reads every key and value row four times. Re-measured on the decode loop with a null arm, the switch was 3 to 9 percent behind the default at 7K to 16K keys on Qwen3-4B and Llama-3.2-1B. This PR adds `kernel_sdpav_2pass_1_gqa` to the CUDA SDPA overlay: one block set per KV head serves its whole query group from one read, with four key rows requested ahead, in the same per-head arithmetic order, so its output is bit-identical to the upstream pass. Over 5 interleaved rounds on GB10 the switch is now inside the null arm's range in 10 of 12 cells; Qwen3-4B at 3K keys stays 1.8 percent behind (null arm -0.2), so the default is not flipped and the recommendation in `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md` is to keep the switch opt-in. The PR also adds two cuDNN measurement aids, an environment-variable A/B driver and an ignored op-level bench, and records that no cuDNN engine with stream-K off is competitive at long context.

---

## 1. Problem Statement

### 1.1 Background
On CUDA, one-row decode SDPA goes to cuDNN once the KV cache reaches 256 positions (`use_cudnn_for_decoding` in `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp`). On GB10 the heuristics' first engine for the decode graph is a stream-K engine (`_k38=1`), which reduces the softmax across warps in an unordered way, so temperature-0 output changes from run to run (#3898 reported 7 distinct Mellum replies out of 10). #2128 added `MLXCEL_SDPA_DETERMINISTIC=1`, which routes that decode to `sdpa_vector` (a fixed-order split over 32 key blocks) and bars stream-K engines on the other forward cuDNN graphs. The maintainer kept it opt-in because of its throughput cost, and #3928 asked for a route that is deterministic without that cost, plus a decision on the default.

### 1.2 Existing Issues
- **Repeated KV reads**: `kernel_sdpav_2pass_1` launches one block set per query head and reads K and V at `head_idx / gqa_factor`. With grouped-query attention each KV row is read `gqa_factor` times. On a one-row decode the key axis is all the work, so at long context the read of the cache is the cost.
- **Measured cost of the switch**: in this PR's first 5-round series (the build before the read-ahead, `before-read-ahead` in the data), the switch with the upstream pass was -2.0 and -6.4 percent on Qwen3-4B at 7K and 16K keys and -4.5 and -8.9 percent on Llama-3.2-1B, all outside a tight null arm. On Qwen3-1.7B (two query heads per KV head) it was never behind.
- **Earlier numbers timed the wrong thing**: the table in `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md` predates MLX pin `5a48f9cc` and timed whole generations, including prefill.
- **cuDNN alternative unexplored per engine**: there was no way to select or time the individual stream-K-off cuDNN engines without a rebuild.

### 1.3 Risk Assessment
| Risk | Impact | Likelihood |
|------|--------|------------|
| Grouped pass changes output bits on some shape | High (every one-row two-pass caller is affected, not only the switch) | Low: bit-identity is asserted against the per-head kernel for group sizes 2, 4 and 8, head_dim 64/96/128, one and two sequences, with and without sinks, and both switch arms printed the same text in every end-to-end cell |
| Throughput regression for a default-route caller of the two-pass vector kernel | Low | Low: the grouped pass is ahead of or level with the upstream pass in every measured cell; kill switch available |
| Users read "within noise" as "default can flip" | Medium | Medium: the record states the one resolved gap and the unmeasured group-8 shape |
| Measurement aids used as a deployment mode | Low | Low: documented as measurement arms; they act only with the switch on |

---

## 2. Technical Review

### 2.1 Where the time went
`nsys` with `MLX_USE_CUDA_GRAPHS=0` (nsys does not attribute graph-captured kernels and did not list cuDNN's decode engine), a 15.3K to 15.9K token prompt, 60 generated tokens, one run per row:

| Model | First pass | Average per call |
|-------|-----------|------------------|
| Llama-3.2-1B (32/8, head_dim 64) | upstream `kernel_sdpav_2pass_1` | 196.9 us |
| Llama-3.2-1B | grouped, no read-ahead | 170.4 us (172.7 us in a second session) |
| Llama-3.2-1B | grouped, 4 rows read ahead | 154.7 us |
| Qwen3-4B (32/8, head_dim 128) | upstream | 332.3 us |
| Qwen3-4B | grouped, no read-ahead | 295.3 us (296.8 us in a second session) |
| Qwen3-4B | grouped, 4 rows read ahead | 301.1 us |

The second pass is 2 to 3 us per call. At 15.5K keys a decode step reads 32 MB of K and V per layer on Llama-3.2-1B and 65 MB on Qwen3-4B, so the grouped pass moves about 205 GB/s (Llama, with read-ahead) and 220 GB/s (Qwen3-4B) of GB10's nominal 273 GB/s. The route is bound by the cache read, which explains three things: the grouped pass gains 11 to 14 percent rather than the factor of 4 its read count suggests (the upstream pass's repeated reads mostly hit cache), the read-ahead helps head_dim 64 (128-byte rows, more time between reads per warp) and not head_dim 128, and there is little left for any kernel to gain.

### 2.2 End-to-end decode (final series)
`mlxcel generate --profile --temp 0 --no-chat-template -n 200`, decode-loop rate, fresh process per run, 5 rounds, each round running every arm once plus a repeat of the default (the null arm) in an order rotated per round, all 12 cells of a round inside one `gpu-lock` hold. Cells are the median of 5 paired per-round deltas in percent, with the range:

| Model | Keys | null arm | switch, upstream pass | switch, grouped pass | grouped vs upstream |
|-------|------|----------|-----------------------|----------------------|---------------------|
| Qwen3-1.7B | 262 to 462 | +0.2 (-2.6 to +0.6) | +1.0 (-2.8 to +1.5) | +0.9 (-6.7 to +1.7) | -0.5 (-4.0 to +0.4) |
| Qwen3-1.7B | 3090 to 3290 | -0.7 (-1.4 to +0.2) | +0.9 (-1.2 to +5.4) | +0.5 (-1.4 to +1.5) | -0.2 (-6.5 to +1.8) |
| Qwen3-1.7B | 7794 to 7994 | -0.3 (-0.9 to +0.8) | +1.3 (-0.1 to +5.4) | +0.9 (-2.2 to +5.0) | -0.4 (-3.4 to +2.4) |
| Qwen3-1.7B | 15877 to 16077 | +0.0 (-0.6 to +2.3) | -0.3 (-0.6 to +2.8) | +0.4 (-1.2 to +2.4) | -0.4 (-0.6 to +1.8) |
| Qwen3-4B | 262 to 462 | -0.1 (-0.5 to +10.1) | +0.4 (-4.4 to +11.7) | -0.0 (-4.8 to +10.4) | -0.4 (-5.2 to +2.9) |
| Qwen3-4B | 3090 to 3290 | -0.2 (-1.6 to +0.6) | -2.0 (-3.1 to -0.2) | -1.8 (-3.0 to -1.7) | +0.1 (-1.5 to +0.6) |
| Qwen3-4B | 7794 to 7994 | -0.2 (-0.9 to +4.9) | -3.1 (-3.5 to +1.7) | -1.7 (-3.0 to +5.3) | +1.9 (+0.2 to +3.6) |
| Qwen3-4B | 15877 to 16077 | -1.1 (-6.8 to +2.5) | -6.0 (-10.1 to -5.2) | -1.1 (-6.6 to +2.3) | +6.2 (-0.2 to +10.0) |
| Llama-3.2-1B | 251 to 451 | -0.6 (-13.4 to +0.9) | +4.5 (+0.6 to +13.5) | +4.2 (+2.0 to +9.7) | -0.0 (-3.4 to +1.4) |
| Llama-3.2-1B | 3041 to 3241 | -0.1 (-5.4 to +7.7) | +0.6 (-1.9 to +10.7) | +3.6 (+2.4 to +22.5) | +3.0 (+2.0 to +19.6) |
| Llama-3.2-1B | 7548 to 7748 | -0.5 (-4.1 to +0.3) | -4.9 (-7.7 to -0.6) | +0.7 (-11.7 to +2.3) | +5.7 (-4.3 to +7.0) |
| Llama-3.2-1B | 15333 to 15533 | -0.3 (-2.5 to +8.2) | -9.4 (-9.8 to -4.8) | -0.7 (-1.2 to +6.8) | +9.6 (+7.9 to +12.2) |

How to read it:
- The grouped pass overlaps the null arm's range in 10 of 12 cells, and no median is more than 1.8 percent behind the default.
- Qwen3-4B at 3K keys is behind and resolved: -1.8 (-3.0 to -1.7) against a null arm of -0.2 (-1.6 to +0.6). The upstream pass sits at -2.0 there, so the gap is not first-pass kernel time. The record's hypothesis is the vector route's fixed cost (two kernel launches and three temporaries against one cuDNN graph); that was not isolated.
- Llama-3.2-1B at a few hundred keys is ahead with either pass (+4.2 grouped, +4.5 upstream). Below 1024 keys `sdpa_vector_fallback` uses the one-pass kernel, so this is not this PR's gain.
- In this series only the Llama 16K upstream-pass deficit (-9.4) is resolved against the null arm; the other three (-3.1, -6.0, -4.9) overlap the wide null ranges of this run. The before-read-ahead series, with a tighter null arm, resolves all four (see 1.2). The two series ran on different builds and must not be subtracted from each other.
- Paired directly, the grouped pass is +9.6 (+7.9 to +12.2) against the upstream pass on Llama-3.2-1B at 16K keys, and +6.2 (-0.2 to +10.0) on Qwen3-4B, whose range touches zero. On Qwen3-1.7B the two are level.
- The host was building other work between lock holds (one null range is -13.4 to +0.9), so a cell must be read with its own null arm.

### 2.3 cuDNN engines with stream-K off
With `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1`, `MLXCEL_SDPA_PLAN_SKIP=N` and `MLXCEL_SDPA_PLAN_DEBUG=1`, the decode graphs at 2826 and 15653 keys list:

| Shape (query heads / KV heads / head_dim) | Candidates in heuristics order |
|-------------------------------------------|--------------------------------|
| 16/8/128, 32/4/128 | stream-K `eng8_k40=0_k41=2_k24=2_k38=1_k27=0`, then one stream-K-off engine |
| 32/8/64 | the same stream-K engine first, then three stream-K-off engines |

Op-level per-call times (`tests/cuda_sdpa_decode_bench.rs`, 16 cold caches, fastest of 7 batches over 2 processes per arm): at 15653 keys no stream-K-off engine beat the vector route, and each took 1.0 to 2.4 times the stream-K engine's time. At 2826 keys the differences are inside the bench's noise except on 32/4/128 (Mellum's shape), where the one stream-K-off engine was ahead of the vector route (100 against 148 us); that cell was not followed up end to end. Per-shape engine selection therefore has nothing to select at long context, which is where the cost was.

Side finding: the head_dim 64 decode graph also starts with a stream-K engine and gave 2 distinct outputs over 300 repeats of one call at 2826 keys in each process that measured it. That is a candidate cause for the Llama-3.2-1B variability #2174 recorded without a cause. It is recorded in `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`.

### 2.4 Reproducibility
Five fresh `mlxcel generate --temp 0` processes per arm, comparing the SHA-256 of the generated text:

| Fixture | Keys | Switch on | Default |
|---------|------|-----------|---------|
| Llama-3.2-1B 4-bit, #2174 prompt, 800 tokens | 67 to 867 | 1 output (also with `MLX_USE_CUDA_GRAPHS=0`) | 3 outputs (3 with graphs off) |
| Llama-3.2-1B 4-bit, 3K-token raw prompt | 3041 to 3441 | 1 output (also with graphs off) | 1 output |
| Qwen3-1.7B 4-bit, 3K-token raw prompt | 3090 to 3490 | 1 output | 2 outputs |
| Qwen3-4B 4-bit, 3K-token raw prompt | 3090 to 3490 | 1 output | 3 outputs |
| Mellum2.1-12B-A2.5B-Thinking-MTP bf16, 2505-token chat prompt, 600 tokens with reasoning shown | 2505 to 3105 | 1 output | 4 outputs |

Limits: five runs are a bounded observation, not a proof. The Mellum prompt substitutes for the unrecorded 2,336-token #3898 prompt. The #2174 fixture stays below 1024 keys, so it exercises the one-pass kernel, not the grouped pass. On Llama-3.2-1B at 3K the default did not vary, so that row says nothing about the default. The A/B rounds add 10 switch processes per cell (5 per first pass), one output per cell in all 12 cells, while the default and its null repeat gave up to 7 distinct outputs over 10 processes.

### 2.5 Compatibility and scope
- **Who takes the grouped pass**: `sdpa_vector_2pass_fallback` when `qL == 1`, `kL > 1024`, the query head count is exactly `kv_heads * gqa_factor`, head_dim is 64, 96 or 128, group size is 2, 4 or 8, and `MLXCEL_SDPA_VECTOR_GQA` is not `0`. This is every caller of the two-pass vector kernel, not only the switch: on the default route, a one-row call past 1024 keys whose K and V are not evaluated slices of a cache buffer is rejected by `use_cudnn_for_decoding` and takes it too (calls with an array mask never reach the vector kernels, since `supports_sdpa_vector` excludes them). Because the output bits are those of the upstream pass, only throughput changes for them.
- **Not affected**: two and three query rows (the per-head pass, which has a causal variant), head_dim 256/288 (dispatch unchanged; per-thread state times group size does not fit registers well), other group sizes, the one-pass kernel below 1024 keys, Metal, and the server's pool-backed paged decode, which uses mlxcel's own paged-attention kernels.
- **Measurement aids**: `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1` and `MLXCEL_SDPA_PLAN_SKIP=N` act only with `MLXCEL_SDPA_DETERMINISTIC=1`. A skip value that bars every candidate falls back to the default selection with the one-time stream-K warning, which now names `MLXCEL_SDPA_PLAN_SKIP` as the cause. `MLXCEL_SDPA_PLAN_DEBUG=1` now also prints each candidate tag and the tag a graph was built with; that extension is in code and described in the `MLXCEL_SDPA_PLAN_SKIP` row, while the `MLXCEL_SDPA_PLAN_DEBUG` row itself is unchanged.
- **head_dim 96**: instantiated and covered by the op-level bit-identity and CPU-reference tests (8 query heads over 2 KV heads), not measured end to end.
- No new dependencies, no API change.

### 2.6 Code Quality
- The kernel is a copy of `kernel_sdpav_2pass_1` with the per-head state widened to `[G][v_per_thread]` and the reduction looped over the group through the same shared tiles. It writes the same intermediate layout, so `kernel_sdpav_2pass_2` is shared unchanged.
- The group kernel has its own narrower head-dim dispatch (`dispatch_gqa_headdim`) inside the existing `dispatch_headdim`, so head_dim 256/288 instantiate no group variant.
- The bit-identity test builds its reference by repeating each KV head once per query head, which forces group size 1 and therefore the kernel being replaced. The CPU reference test is f64 host arithmetic, so it does not share rounding with any device path.

---

## 3. Technical Decisions

### 3.1 Keep the upstream summation order instead of a faster order
**Context:** The switch exists for bitwise reproducibility, and the PR wants the grouped pass on for every caller without changing anyone's output.

**Alternatives considered:**

| Option | Pros | Cons |
|--------|------|------|
| Tiled pass (one thread per key for scores, softmax weights per 256-key tile, one warp per key for values) | Far fewer instructions per key | Slower: 225.7 us (Llama) and 430.4 us (Qwen3-4B) per call; 6 to 19 percent behind the default end to end at 7K to 16K keys in one round. One thread per key row puts 32 rows behind every warp load, and the read binds |
| Grouped pass over contiguous key runs | Simpler addressing | Changes the summation order, so loses bit-identity; no gain in one end-to-end round |
| **Chosen: grouped pass, strided key order, read-ahead of 4** | Same bits as upstream, so on for every caller with a kill switch; reads each KV row once per KV head | Gains bounded by memory bandwidth (11 to 14 percent at the kernel); read-ahead helps head_dim 64 only |

**Rationale:** Bit-identity turns a kernel change into a throughput-only change: tests can assert exact equality against the kernel it replaces, the end-to-end runs can hash outputs across arms, and existing switch users see the same output as before.

### 3.2 Do not select a cuDNN engine per shape
**Context:** #3928 listed a deterministic cuDNN engine selected per shape as a candidate.

**Rationale:** head_dim 128 has exactly one stream-K-off engine and head_dim 64 has three; none beat the vector route at 15.6K keys, where the cost was. The aids that measured this stay as environment variables so the result can be re-checked on a future cuDNN without a rebuild.

**Trade-off:** The 32/4/128 shape at 2.8K keys, where the stream-K-off engine was faster at op level, is left unexplored.

### 3.3 Do not flip the default
**Context:** The maintainer's bar was "within the null arm's noise at every context length listed".

**Rationale:** Qwen3-4B at 3K keys misses it (-1.8 resolved). Eight query heads per KV head (Mellum) has no end-to-end null-arm A/B; the repeatability runs put the switch 1.9 percent behind at 2.5K keys (range -4.9 to +5.2, no null arm), and the op-level bench puts the vector route behind the stream-K engine for that shape past 1000 keys. A flip also changes temperature-0 output for every head_dim 64 to 128 CUDA model past 256 keys, so it belongs in its own change with `MLXCEL_SDPA_DETERMINISTIC=0` as its kill switch and its own release note.

**Trade-off:** The default stays nondeterministic for now, though switch users at 7K to 16K keys on four-heads-per-KV models no longer pay a resolvable cost.

### 3.4 Measure environment arms in fresh processes with a null arm
**Context:** MLX latches `MLXCEL_SDPA_DETERMINISTIC`, `MLXCEL_SDPA_VECTOR_GQA` and `MLX_USE_CUDA_GRAPHS` into statics at first use, so an arm can only change in a new process, and GB10 single-run decode is noisy.

**Rationale:** `scripts/generate_env_ab_rounds.py` runs each arm plus a repeat of the first arm per round in a rotated order, under `gpu-lock`, and records the decode-loop rate and a SHA-256 of the output, so the same runs count as repeatability samples. A delta inside the null arm's range is reported as unresolved.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]  one-row decode, kL > 1024, switch on
  grid (H_q, 1, B*32)  kernel_sdpav_2pass_1: block set per query head,
                       reads K/V[head/G]  -> every KV row read G times
  kernel_sdpav_2pass_2

[After]
  use_gqa = qL == 1 && H_q == H_kv*G && D in {64,96,128} && G in {2,4,8}
            && MLXCEL_SDPA_VECTOR_GQA != 0
  grid (H_kv, 1, B*32) kernel_sdpav_2pass_1_gqa<T, D, G>: block set per KV head,
                       G query heads per read, 4 key rows in flight per warp
  kernel_sdpav_2pass_2 (unchanged, same intermediate layout)
```

### 4.2 Key Code Changes

| File | Change |
|------|--------|
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cu` | `kernel_sdpav_2pass_1_gqa<T, D, G>` and `SDPAV_GQA_READ_AHEAD` (4); `sdpa_vector_gqa_supported` with the `MLXCEL_SDPA_VECTOR_GQA` kill switch; `dispatch_gqa_headdim` and `dispatch_gqa_factor`; routing in `sdpa_vector_2pass_fallback` |
| `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/scaled_dot_product_attention.cpp` | `sdpa_deterministic_keeps_cudnn_decode()` gates `use_cudnn_for_decoding`; `sdpa_plan_skip()` in `deselect_stream_k_engines`; candidate and built-plan debug prints; updated comments |
| `tests/cuda_sdpa_determinism.rs` | 4 new tests (7 total): group sizes 4 and 8 repeatable over 2000 calls; vector kernels against an f64 CPU reference over group sizes 1 to 8, head_dim 64/96/128, one and two sequences, 300/1025/1100/4001 keys; grouped pass bit-identical to the per-head pass, with and without sinks |
| `tests/cuda_sdpa_decode_bench.rs` (new, ignored) | Per-call time and output hash of the decode call, one arm per process |
| `scripts/generate_env_ab_rounds.py` (new) | Interleaved `mlxcel generate` rounds with per-arm environments and a null arm |
| `docs/environment-variables.md` | Rows for `MLXCEL_SDPA_VECTOR_GQA`, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP` |
| `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md` | Re-measurement section |
| `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md` and data dir | Record, raw CSVs, candidate tags |

### 4.3 Data Model Changes
None.

---

## 5. Learning Points

### 5.1 Bit-identity makes a kernel swap safe to turn on everywhere
**Concept:** A replacement kernel that keeps the exact floating-point operation order of the original is observationally equivalent, so correctness can be asserted with exact equality.

**Application in this PR:** The grouped pass keeps the key partition (32 blocks of 8 warps, every 256th key to the same warp), the running max and rescale, and the fixed-order reduction of warp partials. Loading K and V once and looping over the group does not reorder any per-head sum. The test expands KV heads to force the old kernel as the reference, and the end-to-end arms compare text hashes.

### 5.2 Bandwidth-bound kernels do not scale with read count
**Concept:** Removing redundant reads helps only to the extent they missed cache.

**Application in this PR:** A 4x reduction in nominal reads gave 11 to 14 percent, because the repeated reads mostly hit L2 and the kernel already moved 190 to 220 GB/s of 273. Read-ahead (more loads in flight per warp) helped the narrow-row head_dim 64 case and not head_dim 128.

### 5.3 A null arm is part of the measurement
**Concept:** On a shared, launch-bound host, the same binary and environment can differ by several percent between runs; a delta is resolved only when its range clears the null arm's.

**Application in this PR:** Several upstream-pass deficits that looked large (-3.1, -6.0, -4.9) are unresolved in the final series because its null ranges were wide, while the tighter earlier series resolves them. The report keeps the two series apart.

---

## 6. Further Learning

### Key Terms
| Keyword | Description | Relevance |
|---------|-------------|-----------|
| Stream-K | cuDNN work decomposition that splits the reduction axis across CTAs and combines partials in an unordered way | Source of the nondeterminism |
| `sdpa_vector` two-pass | 32-block split of the key axis, partials reduced in a fixed order by pass 2; used past 1024 keys | The deterministic route this PR speeds up |
| GQA factor | Query heads per KV head | 2 for Qwen3-1.7B, 4 for Qwen3-4B and Llama-3.2-1B, 8 for Mellum |
| Null arm | A repeat of the baseline arm in each round | The noise floor for every delta |
| `MLXCEL_SDPA_VECTOR_GQA` | Kill switch for the grouped pass, default on | Restores the upstream pass without a rebuild |

### Related PRs/Issues
- Issue #3928: this work (stays open).
- Issue #2128: introduced `MLXCEL_SDPA_DETERMINISTIC`.
- Issue #3898: Mellum temperature-0 replies varying across runs.
- Issue #2174: Llama-3.2-1B variability without a recorded cause; the head_dim 64 stream-K engine is now a candidate.

---

## 7. Change Summary

### Statistics
| Item | Value |
|------|-------|
| Files changed | 16 |
| Lines added | +2226 |
| Lines deleted | -9 |
| Tests added | 4 in `tests/cuda_sdpa_determinism.rs`, plus the ignored bench `tests/cuda_sdpa_decode_bench.rs` |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Performance | 1 | Grouped-query first pass with read-ahead for the two-pass vector decode kernel |
| Diagnostics | 3 | `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP`, extended `MLXCEL_SDPA_PLAN_DEBUG` output |
| Tests and tooling | 3 | 4 determinism/reference tests, op-level bench, A/B rounds driver |
| Documentation | 3 | Environment variables, upstream note, benchmark record with data |

### Related Commits
| Hash | Type | Message |
|------|------|---------|
| `448991500` | perf | read each KV row once in the deterministic decode SDPA |

---

## 8. Follow-up Actions

### Required (for #3928)
- [ ] Close or explain the Qwen3-4B 3K-key gap: a decode-loop A/B with a null arm on a quiet host at 1K to 4K keys. If the cost is the second kernel launch and the temporaries, fold the intermediates into one allocation or raise the one-pass threshold for the grouped kernel.
- [ ] Measure an eight-query-heads-per-KV-head model (Mellum) end to end with a null arm at 3K to 16K keys.
- [ ] If both come back inside the null range, flip the default in its own change (`sdpa_deterministic()`), with `MLXCEL_SDPA_DETERMINISTIC=0` as the kill switch and a release note for the temperature-0 output change.

### Not validated in this PR
- The exact #3898 Mellum prompt (not recorded); a same-length prompt was used.
- The read-ahead in an interleaved end-to-end run (profile evidence only, one run per build).
- Two sequences end to end (op-level tests only).
- The grouped pass on the #2174 fixture (it stays below 1024 keys).
- Metal, the lib suites, head_dim 256 models (dispatch unchanged), head_dim 96 end to end.
- The 32/4/128 shape at 2.8K keys, where a stream-K-off cuDNN engine was faster at op level. The `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE` row and the `.cpp` comment say that route was slower "wherever it was measured", which this cell contradicts; the wording could be narrowed to long context.

### Monitoring
- Throughput of default-route callers that reach the two-pass vector kernel; `MLXCEL_SDPA_VECTOR_GQA=0` isolates the grouped pass if a regression is suspected.

---

## Appendix

### A. Test Results
- From the PR body, on GB10 with `--test-threads=1`: `tests/cuda_sdpa_determinism.rs` 7 passed, and 7 passed with `MLXCEL_SDPA_VECTOR_GQA=0`. With `MLXCEL_SDPA_DETERMINISTIC=0` the two Qwen3-1.7B-shape repeatability tests fail, as expected (the default route is the one that varies).
- Five fresh processes per fixture under the switch gave one output on all five fixtures (table in 2.4).
- In all 12 A/B cells and 5 rounds the grouped and upstream passes printed the same text, on float16 and bfloat16 checkpoints.
- Clippy `-D warnings` on the two test targets, `cargo fmt --check`, the three `scripts/ci` checks and the two benchmark-data checks clean.
- Orchestrator gate: passed on 448991500 code (base eeeadb5bf; GB10, `--profile test-fast --features cuda`, gpu-lock, `--test-threads=1`): clippy `-D warnings` (lib and tests) clean; `cuda_sdpa_determinism` 7 passed with the grouped pass and 7 passed with `MLXCEL_SDPA_VECTOR_GQA=0`; lib filters sdpa 5, attention_mask 11, mellum 34, qwen3:: 13 passed, 0 failed, 6 ignored; contract checks (incl. kernel dtype-key, port-dispatch, NVRTC headers, benchmark raw-log and CSV schema) and `cargo fmt --check` green

### B. Performance Benchmarks
Setup: mlxcel `85a9a7f0e` plus the change, `--profile test-fast --features cuda`, MLX pin `5a48f9cc`, NVIDIA GB10 (sm_121, `MLX_CUDA_ARCHITECTURES=121`), kernel 7.0.0-1019-nvidia, driver 580.178.04, CUDA 13.0, cuDNN 9.27.0, shared host, every GPU run under `gpu-lock`. Full tables in section 2 and in the record.

### C. References
- `docs/benchmark_results/cuda-sdpa-deterministic-decode-gb10-2026-12-13.md` and `docs/benchmark_results/data/cuda-sdpa-deterministic-decode-gb10-2026-12-13/`
- `docs/upstream/mlx-cuda-sdpa-stream-k-nondeterminism.md`
- `docs/environment-variables.md` (`MLXCEL_SDPA_DETERMINISTIC`, `MLXCEL_SDPA_VECTOR_GQA`, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`, `MLXCEL_SDPA_PLAN_SKIP`)
- Issue #3928 and the PR body of #3949
