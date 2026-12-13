# Data for the deterministic CUDA decode SDPA record (GB10, 2026-12-13)

The record is `../../cuda-sdpa-deterministic-decode-gb10-2026-12-13.md`.

| File | Contents |
|---|---|
| `end-to-end.csv` | One row per `mlxcel generate --profile` process of the A/B rounds (`scripts/generate_env_ab_rounds.py`). `series` is `final` (the committed kernel) or `before-read-ahead` (the grouped pass without the read-ahead). `arm` is `default`, `default-null` (the same again), `det-old` (`MLXCEL_SDPA_DETERMINISTIC=1 MLXCEL_SDPA_VECTOR_GQA=0`) or `det-gqa` (`MLXCEL_SDPA_DETERMINISTIC=1`). `tok_s` is the decode loop's rate, `sha` the first 16 hex digits of the SHA-256 of the generated text. |
| `repeatability.csv` | The same columns for the fresh-process repeatability fixtures, 5 processes per arm. `mellum.txt` rows in the `before-read-ahead` series hid the reasoning and generated 256 tokens; they are the attempt the record does not count. |
| `nsys-kernels-16k-graphs-off.csv` | `nsys stats --report cuda_gpu_kern_sum` rows (kernels at 1 percent of GPU time or more, and every SDPA kernel) for one run per arm at 15.3K to 15.9K keys with `MLX_USE_CUDA_GRAPHS=0`. `old` is the upstream first pass, `gqa` the grouped pass before the read-ahead, `tiled` the dropped tiled pass, `default` the cuDNN route (whose decode engine nsys does not list). |
| `nsys-read-ahead.csv` | The first-pass kernel row of two more runs per model: `v1` is the grouped pass before the read-ahead, `ra` with it. |
| `microbench-cold-16-caches.csv` | `tests/cuda_sdpa_decode_bench.rs` output, one process per arm, before the read-ahead. Columns: tag, arm, query heads, KV heads, head_dim, keys, buffer extent, caches, median, fastest and slowest batch (microseconds per call), output hash, distinct outputs over 300 repeats. In the arm label `det=2` is what `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE=1` selects now. |
| `microbench-cudnn-candidates.csv` | The same bench for the stream-K-off cuDNN candidates, two processes per arm. `skip=N` is `MLXCEL_SDPA_PLAN_SKIP`. For head_dim 128 `skip=1` and `skip=2` leave no stream-K-off candidate and fall back to the stream-K engine, so those rows repeat the default. |
| `cudnn-candidates.txt` | Candidate and built-engine tags printed by `MLXCEL_SDPA_PLAN_DEBUG=1`, with repeat counts. |
