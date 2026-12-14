# Gemma 4 QKV on Radeon 8060S, 2026-12-14

Keep automatic QKV fusion disabled on ROCm. Every tested threshold admitted a 128-token prefill where both K and V differed bytewise from independent BF16 projections. This is a parity result. It does not establish the size of the numerical error or a change in model quality. See [#3985](https://github.com/lablup/mlxcel/issues/3985).

## Which layers can use the dense row threshold?

Counts below come from the text attention tensor headers across all local shards. Dimensions are output by input. All three checkpoints have a different eligibility pattern.

| Checkpoint and revision | Sliding and full attention | Consequence |
| --- | --- | --- |
| Gemma 4 31B IT NVFP4 `4135a98a9b728a548947683219633b25682223ac` | 50 sliding layers with BF16 Q 8192 × 5376 and K, V 4096 × 5376. Ten full layers with Q 16384 × 5376, K 2048 × 5376 and no V tensor | The 50 sliding layers can use a dense packed QKV projection. The full layers share K and V. |
| Gemma 4 31B IT MXFP4 `727417543e2bf99528c00d70d35a76cc0df5b0ab` | Same 50/10 split. The sliding Q weights are U32 8192 × 672 with U8 scales 8192 × 168. K and V have 4096 rows each | Group-32 quantized projections bypass the dense row branch even with forced fusion. |
| Gemma 4 E2B IT 4bit `238767527555cb75a05732a84dff5d6ba0dd6809` | Twelve sliding and three full layers store QKV. Twenty tail layers store only Q. All have U32 packed weights of width 192 and BF16 scales and biases of width 24 | Group-64 affine QKV is a serving control. Shared tails reuse earlier KV. |

Gemma 4 checks the explicit `MLXCEL_GEMMA4_FUSED_QKV` value before the legacy presence flag `MLXCEL_GEMMA4_ENABLE_FUSED_QKV`. With both unset only CUDA can auto-enable eligible dense planes. In the core layer, mixed pack widths and per-plane global scales keep separate projections. Bias and adapters also preclude the below-threshold dense weight-view path. The probe rejects scaled, biased or non-BF16 input. Passing the MXFP4 first shard produced the expected rejection on q_proj.weight. FP16 was unavailable in these checkpoints.

## Projection results

Radeon 8060S gfx1151, ROCm 10.1.0. The probe links the ROCm release libraries at `38937f1f4` and exercises `FusedQKVLinear::forward_rows` directly. It loads layer zero from the NVFP4 checkpoint, generates deterministic BF16 activations, warms independent projections and the selected arm separately, and compares contiguous output bytes outside timing. The timed region includes graph creation, all three outputs and device synchronization. It excludes materializing the contiguous CPU reference and all downstream attention work.

[Projection samples](projections.csv) give five timings in microseconds per cell. Each arm has five fresh processes per threshold in alternating order. The table takes each process median, then the median and range across processes. Delta is the median paired percentage change in elapsed time. Positive means slower. The padded case slices eight extra input elements off the last axis, leaving gaps between rows.

| Batch × length | Separate µs | Packed, minimum 16 µs | Delta |
| --- | ---: | ---: | ---: |
| 1 × 1 | 853 (815–1194) | 869 (821–1235) | +0.7% |
| 2 × 1 | 870 (867–1319) | 941 (852–1202) | -0.1% |
| 4 × 1 | 882 (856–1243) | 863 (857–1192) | -0.3% |
| 8 × 1 | 889 (856–911) | 903 (848–1139) | +1.9% |
| 15 × 1 | 1151 (922–1164) | 945 (874–1168) | -1.4% |
| 16 × 1 | 924 (876–1163) | 884 (857–1132) | -3.0% |
| 17 × 1 | 1082 (898–1146) | 955 (867–1153) | +0.6% |
| 32 × 1 | 1157 (1019–1236) | 1143 (863–1145) | -2.1% |
| 64 × 1 | 950 (943–1313) | 903 (876–1164) | -5.7% |
| 1 × 16 | 990 (871–1235) | 954 (867–1195) | +1.0% |
| 1 × 32 | 1140 (967–1172) | 1101 (892–1152) | -1.7% |
| 1 × 64 | 1194 (964–1273) | 913 (882–1163) | -7.7% |
| 1 × 128 | 1342 (1084–1369) | 1005 (948–1226) | -10.4% |
| 4 × 4 padded | 1154 (871–1205) | 1146 (872–1204) | -0.1% |

The Q row stride changes from 8192 to 16384 when one packed projection runs. Below threshold, the packed arm runs three weight views. The forced-off arm retains three independent weights for every threshold. The mismatch mask uses Q=1, K=2 and V=4. Run `python3 check.py` in this directory to check every threshold, stride, mismatch mask and memory delta against the captured experiment.

Across all thresholds where a packed GEMM ran, 16 decode rows were faster in 18/25 pairs (median −3.3%), while 16 prefill rows were faster in only 8/25 (+3.0%). At 64 rows, 24/35 decode pairs (−5.3%) and 27/35 prefill pairs (−4.8%) improved. At 128 prefill tokens 33/35 pairs improved, but all 35 packed comparisons returned mask 6. All other cells matched bytewise. There is no reliable shared threshold for decode and prefill that preserves parity.

[Loading and memory](load.csv) include 35 processes per arm. Loading the three layer weights took 83.6 ms (73.5–312.0) with fusion off and 87.9 ms (72.7–327.0) with fusion on. These times exclude mapping and header parsing. Materializing one concatenation took another 19.8 ms (16.9–28.3). The probe keeps the independent weights to compare outputs, so the extra 16384 × 5376 × 2 bytes (168 MiB) are visible in both active and peak allocations. MLX peaks were 190,119,936 and 366,280,704 bytes respectively. Inference can release the source planes when no longer referenced. Do not multiply this transient overhead by the number of layers to estimate resident memory.

## Serving control

[E2B serving samples](server.csv) use four slots, 128 prompt tokens, 16 greedy output tokens, FP16 KV, seed 3985, minimum rows 16 and five alternating fresh-server pairs. The paired benchmark helper warms each concurrency level. Before measurement, `mlxcel tune --op paged-decode-splits` chose 16 splits for head dimension 256 and 14 for dimension 512 for both batch sizes at context 128. Both arms share that cache. The server log does not confirm individual cache hits.

| Clients | Fusion | TTFT ms | TPOT ms | Aggregate tokens/s |
| ---: | --- | ---: | ---: | ---: |
| 1 | Off | 42 (40–45) | 12 (12–13) | 70 (66–74) |
| 1 | On | 43 (41–47) | 13 (13–14) | 66 (63–69) |
| 4 | Off | 308 (295–324) | 28 (27–30) | 87 (87–89) |
| 4 | On | 303 (294–320) | 28 (28–28) | 89 (86–90) |

Values are medians and ranges across five runs, using per-run p50 latency. Greedy token digests matched in 4/5 single-client and 3/5 four-client pairs. Each digest covers all requests in submission order. Without repeat controls the mismatches cannot be attributed solely to fusion. Peak server RSS reached 4,883,976 KiB off and 4,876,052 KiB on.

The full 31B NVFP4 server did not finish loading within the earlier 20-minute trial. Full-model 31B logits, dense serving latency, FP16 and other GPUs remain unmeasured. The E2B control uses a different attention representation. The isolated projection timings cannot justify changing the server default.

## Reproduce

Use the release server and libraries built with ROCm at `38937f1f4`. Use the example and benchmark scripts from this change. The release probe was linked directly to those existing artifacts with the following command. Set `dir` to the absolute release directory and adjust dependency hashes for a new build.

```bash
rustc --edition 2024 -O -C lto=fat -C codegen-units=1 -L dependency=$dir/deps --extern mlxcel_core=$dir/deps/libmlxcel_core-927ca3968d2b5a5b.rlib --extern safetensors=$dir/deps/libsafetensors-e59fdea0d494fd43.rlib --extern memmap2=$dir/deps/libmemmap2-681f10b485e6a26d.rlib $(sed -n 's/cargo:rustc-link-search=/-L /p' $dir/build/mlxcel-core-*/output) -C link-arg=-Wl,-rpath,/opt/rocm/lib examples/gemma4_qkv_sweep.rs -o /tmp/gemma4-qkv
```

Run the following from the checkout in an idle GPU guard. Use `scripts/rocm_gpu_guard.sh --idle-secs 4 --max-wait 3600 --max-attempts 1 -- bash run.sh` for each group of rounds. Set `models` and `dir` to absolute paths. The measured groups were 1–3 and 4–5. The guard monitored the measurement interval separately from linking. The server control populated a fresh tuning cache before measuring, then used cache mode with no online search. The standalone probe directly calls the layer and does not run the server tuner.

```bash
set -eu
export MLXCEL_AUTOTUNE=cache MLXCEL_TUNING_PROFILE=off
for pair in 1 2 3 4 5; do
  for minimum in 1 2 4 8 16 32 64; do
    order="0 1"
    if ((pair % 2 == 0)); then order="1 0"; fi
    for enabled in $order; do
      MLXCEL_GEMMA4_FUSED_QKV=$enabled MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS=$minimum \
        /tmp/gemma4-qkv "$models/gemma-4-31b-it-nvfp4/model-00001-of-00004.safetensors" \
        >>"pair-$pair.csv" 2>>"pair-$pair.log"
    done
  done
done
# Negative control. Expect rejection before any projection.
if MLXCEL_GEMMA4_FUSED_QKV=1 MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS=16 \
    /tmp/gemma4-qkv "$models/gemma-4-31b-it-mxfp4/model-00001-of-00004.safetensors"; then
  exit 1
fi
PYTHONPATH=scripts python3 docs/benchmark_results/data/gemma4-qkv-gfx1151-2026-12-14/serve.py \
  "$dir" "$models/gemma-4-e2b-it-4bit" "$(mktemp -d)" >server-raw.csv
```

Each probe line has the first seven fields after pair in projections.csv, followed by zero-based sample index and elapsed microseconds. The archived table pivots the sample index into five columns. Load and memory fields come from stderr.
