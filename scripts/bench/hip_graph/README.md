# HIP decode graph feasibility (#3999)

This is an isolated probe. Production dispatch, eager fallback and autotuner settings are unchanged. The comparison uses one preallocated stream workload, not a captured MLX model. The model measurements characterize how much of a token interval might be available for optimization.

## Capture boundary

| Operation | Constraint |
| --- | --- |
| JIT, tuning, allocation | Finish compilation and select the tactic before capture. Pin the exact weight, scratch, input, output, KV and page-table allocations for the entire graph lifetime. Never capture allocator bookkeeping, deferred frees or cache eviction. |
| BLAS | Exclude until the selected library path, handle, workspace and scalar lifetimes are proven capture-safe. The synchronous pointer wrappers in `device.cpp` rely on host alpha and beta living in the launch functor. |
| KV and sampling | Stage the current token, position and fresh per-row key into fixed device storage before every launch. The probe updates an indexed slot and a deterministic key-dependent value. It does not test attention, Philox or a real sampler. Keep host readback, EOS checks, page growth, copy-on-write, and slot remapping outside. |
| Events and cancellation | Use a single nonblocking stream. Perform completion callbacks, blocking synchronization and host decisions outside. On cancellation discard the result, drain submitted work and only then retire the executable, addresses and pinned staging. |
| Failures | A rejected begin can run eager immediately. On failed end or instantiate, release capture state and verify the stream and unmodified step before retrying. A launch or completion error after submission requires draining and reporting failure to avoid applying a KV or RNG update twice. |

The ROCm overlay's `CommandEncoder::decode_capture_end_record` launches the recorded step once. Its two slots alone cannot validate model, context bucket, batch layout, dtype, device/runtime, tactic, KV layout and arena generation. Invalidation must precede any address or topology change. The process-global `g_decode_capturing` suppresses worker callbacks, so concurrent streams also need isolation. Keep the separate `use_hip_graphs()` rebuild path disabled. See [device.cpp](../../../src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/device.cpp) and [eval.cpp](../../../src/lib/mlxcelverse/overlays/rocm/mlx/backend/rocm/eval.cpp). CUDA step graph results cannot establish these HIP invariants.

## Reproduction

Run from the repository root with a fresh output directory and release binaries. Use the same GPU guard for every measurement.

```bash
export D=$(mktemp -d) BIN="$PWD/target/release" MODELS="$PWD/models"
export P=scripts/bench/hip_graph
/opt/rocm/bin/hipcc --offload-arch=gfx1151 -O3 "$P/probe.hip" -o "$D/probe"
scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- timeout 225 bash -ec '
    export MLXCEL_CACHE_DIR="$D/cache"
    mkdir -m700 "$MLXCEL_CACHE_DIR"
    python3 -c "import resource,subprocess,sys; subprocess.run([sys.argv[1]], check=True); print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)" "$D/probe" >"$D/probe.log"
    for m in e2b 31b; do
        python3 "$P/collect.py" "$BIN/mlxcel-server" "$MODELS/gemma-4-$m-it-4bit" "$D/$m"
    done'
for m in e2b 31b; do
    python3 "$P/hip_timeline.py" "$D/$m/trace" >"$D/$m.csv"
done
python3 -m unittest discover -s "$P"
```

The standalone binary returns 77 on absent hardware or unsupported capture begin. Other HIP errors are fatal. It forces a rejected null-stream begin before eager work, checks all outputs against unsigned CPU arithmetic and exercises cancellation after each pair. Capture includes recording and instantiation. Both paths pay for pinned input transfer and synchronization. Eight warm-up iterations precede timing, with alternating order across five pairs. Break-even is the ceiling of capture microseconds divided by the paired per-step saving, or −1 for no gain. Memory is the signed free-device-memory delta around instantiation. This coarse runtime counter can miss host allocations and does not measure peak residency.

## gfx1151 results

AMD Radeon 8060S Graphics, wave32, ROCm 10.1.0. The server was built with `cargo build --release --features rocm --bin mlxcel-server` at `38937f1f4669eb826f6ed04eb4b4c38f50b98115`, with the harness based on `2386e2be7`. Gemma 4 IT affine 4-bit group 64 with FP16 KV. The downloaded config revisions are `238767527555cb75a05732a84dff5d6ba0dd6809` (E2B) and `696d436c404745a59f30e4939a658162b0a9e57f` (31B). No tactic overrides were set. For a tuned follow-up, prepopulate the model's cache with [the paired harness](../../../docs/notes/rocm-paired-benchmark.md), export the same cache directory and `MLXCEL_AUTOTUNE=cache` in both arms, and invalidate graphs if the chosen tactic changes.

[Raw probe measurements](results/probe.csv), medians [minimum, maximum] across the five pairs. The process peaked at 211,512 KiB host RSS. The null stream returned `hipErrorStreamCaptureUnsupported`. Every CPU comparison and post-launch drain passed. The signed device-memory delta was +2 MiB in all ten pairs.

| Rows | Eager µs | Replay µs | Capture µs | Break-even steps |
| --- | --- | --- | --- | --- |
| 1 | 279.904 [274.451, 283.260] | 261.264 [260.631, 262.110] | 223.289 [190.588, 3066.153] | 12 [9, 176] |
| 4 | 284.059 [282.672, 284.675] | 262.985 [262.289, 263.311] | 178.275 [174.888, 192.001] | 9 [9, 10] |

Recording and instantiating the first graph in the process cost 3.066 ms. Four rows ran second in the same process. This order prevents attributing the lower capture times to batch size. Both shapes launch exactly 128 tiny kernels, changing only threads per kernel.

### Serving trace

[Input and output evidence](results/serving.jsonl) stores monotonic frame timestamps in ns, token IDs and process high-water RSS in KiB. The native completion endpoint used four slots with one or four concurrent clients, 128 input tokens generated by `make_prompt` with seeds 3999 through 4002, 12 output tokens, greedy top-1, ignored EOS and prompt reuse disabled. The first request group per shape and process was discarded. Each plain observation is the median across clients of elapsed time from first to last frame divided by 11. Five observations per workload are independent of the separate, single instrumented trace. Concurrency is offered load. The scheduler can change the active batch between steps.

[E2B](results/e2b.csv) and [31B](results/31b.csv) traces record complete client-zero frame intervals while all clients are generating. Columns are counts or ns. Start timestamps use the client monotonic clock. Idle is wall time less the union of observed dispatches and any DMA records. Each API idle column intersects that idle time with the union of matching host calls. The classes can overlap, so adding the columns would double count. A launch overlapping idle can include runtime and queue work unavailable to graphs. Polling includes event and stream queries. Sync covers explicit synchronization and event waits. Alloc includes HIP malloc and free, and load covers HIP module loads or compilation APIs. These are HIP observations and cannot see arbitrary host-side JIT or allocator work. A missing copy trace is indicated by `copy_trace=0`. In that case zero recorded copies cannot exclude shared-memory sampling reads. Greedy argmax and delivery are included in the end-to-end interval. No readback time is credited to graphs.

The GPU guard accepted the run on 2026-12-14 with 107 clean samples. An earlier run was discarded after a model timeout. Serving peak RSS includes warm-up and does not measure device allocation. Percentages use summed trace intervals as their denominator. The launch column is the fraction of traced wall time with both a HIP launch call in progress and no observed GPU work.

| Model / clients | Plain ms/token [min, max] | Peak RSS KiB | Trace intervals | Idle | Launch | Decision for #4000 |
| --- | --- | --- | --- | --- | --- | --- |
| E2B / 1 | 12.040 [11.832, 12.748] | 4,832,176 | 11 | 30.38% | 8.93% | Defer. First candidate for a stable-arena experiment. |
| E2B / 4 | 29.221 [28.185, 30.190] | 4,881,848 | 9 | 24.78% | 6.36% | Defer until batch composition and token parity are controlled. |
| 31B / 1 | 88.166 [87.893, 88.451] | 17,229,912 | 11 | 7.77% | 0.42% | Defer. Limited direct launch exposure. |
| 31B / 4 | 371.154 [370.480, 371.311] | 17,229,912 | 10 | 5.29% | 0.20% | Defer. Investigate allocator stalls first. |

The 31B four-client trace had 85.91 ms of allocator calls and 20.05 ms of explicit synchronization overlapping GPU idle, compared with 6.57 ms of launch overlap. No measured window contained a HIP module load or an explicit copy call. Neither trace emitted a memory-copy CSV. Greedy token IDs matched across all single-client runs including profiling. Four-client eager runs yielded two distinct output groups for E2B and four for 31B across five unprofiled observations. The traced 31B requests added a fifth variant. The cause is unresolved. Do not use this workload as a deterministic parity oracle without fixing the schedule.

No model was replayed. Instrumentation itself changed E2B single-client latency from a 12.040 ms median to 14.075 ms, larger than the 1.26 ms per interval spent in launches coincident with idle. The study cannot establish positive end-to-end amortization. Require a fixed-address, single-sequence replay with matched tokens and KV offsets, uninstrumented paired timing including capture costs, and bounded memory under cancellation before changing production dispatch. No rollback is needed.

## Production decision for #4000

Keep every ROCm bucket eager, including batch one. Exclude graph replay from
tuning candidates. A standalone HIP executable owns its buffers throughout
the probe. The direct engine can replace a slab during copy-on-write and
recycle a slot after cancellation. Replaying an old pointer could then
write into another request. The current bridge cannot establish that the
captured addresses and owners survive those transitions.

Revisit E2B batch one first. Require an engine trace of stable allocations,
fresh staged inputs on every step, and invalidation before pool reuse.
Compare logits and tokens with eager execution through rewind, cancellation
and immediate reuse. Include capture, teardown and cold starts in the
break-even calculation. A mismatch or unsupported layout must fall back
before a graph writes to the cache. Keep 31B out of the search until a new
trace shows a meaningful launch bottleneck.

Run the ROCm bridge regression in a fresh process to exercise the cached
environment settings.

```sh
MLXCEL_DECODE_GRAPHS=always MLXCEL_DECODE_GRAPH_PIPELINE=1 \
  cargo test -p mlxcel-core --features rocm --lib rocm_bridge_stays_eager
```
