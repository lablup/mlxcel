# Tuning profiles

mlxcel has two kinds of tuning, for two kinds of knobs.

| | Kernel tactics (issue #906) | Tuning profiles |
|---|---|---|
| Decides | one launch's configuration per shape bucket (a tile, a split count) | process-wide knobs read once at startup (scheduler windows, kernel thresholds, attention buckets) |
| Measured by | micro-benchmarks of the kernel alone, `mlxcel tune --op ...` | serving the model, `mlxcel tune --serving` |
| Stored | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/autotune/` | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/`, the model directory, shared catalogs, the binary |
| Applied | with `MLXCEL_AUTOTUNE=cache` or `1` | at every start whose device and checkpoint match a profile |

The W4A4 NVFP4 GEMM also tunes its own tactic the first time it sees a weight shape (`MLXCEL_W4A4_AUTOTUNE`, on by default); that cache lives beside the tactic cache.

This page covers tuning profiles.

## What a profile is

A JSON file that names a device, a checkpoint and a set of knob values:

```json
{
  "schema": 1,
  "name": "NVIDIA B200 gemma4 (nvfp4)",
  "device": {"name": "NVIDIA B200", "arch": "sm_100"},
  "model": {"model_type": "gemma4", "quantization": "nvfp4", "hidden_size": 5376, "num_hidden_layers": 60},
  "workload": {"parallel": 64, "concurrency": 64, "input_len": 512, "output_len": 128},
  "env": {"MLXCEL_ADMISSION_COALESCE_US": "2000"},
  "measured": {"mlxcel_version": "0.10.0", "date": "2026-12-12", "output_tok_s": 3000.0, "baseline_tok_s": 2950.0}
}
```

The model is matched by what decides which kernels run (`model_type`, the quantization label, and the layer shape), not by path or repository name, so every copy of a checkpoint and every fine-tune of the same architecture and format matches. Absent fields match anything. The quantization label is `nvfp4`, `mxfp4`, `fp8` and so on for checkpoints with a `quantization_config`, `affine4` / `affine8` for MLX affine checkpoints, and `none` for unquantized ones. `mlxcel tune --show-profile -m <model>` prints the signature of a checkpoint and the device.

A file may hold one profile or a list of them (one per device, for example).

## Where profiles are found

Every `mlxcel` and `mlxcel-server` start looks, in this order, and takes the first source holding a match; within a source the most specific match (most matched fields) wins:

1. `MLXCEL_TUNING_PROFILE=<file>`: that file only. `MLXCEL_TUNING_PROFILE=off` disables profiles entirely.
2. Your own measurements: `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/*.json`, which is where `mlxcel tune --serving` writes.
3. Shared catalogs: every `*.json` in the directories of `MLXCEL_TUNING_CATALOG` (`:`-separated), for a team's NFS directory or a checked-out catalog repository.
4. The checkpoint's own `mlxcel-tuning.json`, published in the model repository. `mlxcel download` fetches it like any other file, so a publisher can ship measured settings for the devices they tested.
5. The catalog built into the binary (`src/lib/mlxcel-core/tuning-catalog/`).

The startup log names the profile, its source and every value it set.

## What a profile may set

Only the registered knobs (`KNOBS` in `src/lib/mlxcel-core/src/autotune/catalog.rs`), each only to one of its allowed values, and only where it applies (a CUDA knob on CUDA, an NVFP4 knob on an NVFP4 checkpoint). A profile can come from a file you did not write, so anything else is logged and skipped: it cannot set `LD_PRELOAD`, a cache path, or an out-of-range value. A variable you set yourself always wins over the profile.

| Knob | Values | Scope |
|---|---|---|
| `MLXCEL_PREFILL_CHUNK` | 1024, 2048, 4096 | any |
| `MLXCEL_PREFILL_GRANT_INTERVAL` | 8, 16, 32 | any |
| `MLXCEL_ADMISSION_COALESCE_US` | 0, 2000, 5000, 10000 | any |
| `MLXCEL_SDPA_PREFILL_BUCKET` | 0, 64, 128, 256 | CUDA |
| `MLXCEL_SDPA_FOLD_POW2` | 0, 1 | CUDA |
| `MLXCEL_HEAD_NORM_ROPE_HPB` | 1, 2, 4, 8 | CUDA |
| `MLXCEL_GEMMA_NORM_LANE_ROWS` | 64, 128, 256 | CUDA |
| `MLXCEL_QUANT_ROWS_MIN` | 0, 64, 128, 256 | CUDA sm_100, NVFP4 |
| `MLXCEL_PAGED_SPLIT_LPT` | 8, 16, 32 | CUDA, changes arithmetic |
| `MLXCEL_PAGED_RING_NARROW` | 0, 1 | CUDA, changes arithmetic |

Each knob is documented in [`environment-variables.md`](environment-variables.md). Adding a knob means adding its registry entry (the `every_knob_is_documented` test requires a row there).

## Measuring a profile

```bash
mlxcel tune --serving -m models/<model> --parallel 64 --ctx-size 131072
```

Each candidate is a fresh `mlxcel serve` child (the knobs are read once per process) driven by a built-in streaming load: `--clients` concurrent clients (default `--parallel`), `--prompts` requests (default twice the clients), prompts of about `--input-len` tokens made of random words that share no prefix, `--output-len` greedy tokens with `ignore_eos`. One round of requests warms each child before it is measured. The search is coordinate descent from the defaults: each knob tries its values on top of the best set so far, and a value is kept only when output tokens per second improve by more than `--min-gain` (1.5%). The winner and the defaults are then measured again, and the winner is written only if the two-run means still differ by the gain; otherwise the profile records the defaults. Knobs that change arithmetic are left out unless `--include-numeric` is given, `--knob NAME` restricts the search, `--serve-arg` passes extra arguments to every child, and `--dry-run` prints the plan.

The profile goes to the user tuning directory (or `--output`), so the next start on this machine uses it. To share it, copy it into the model repository as `mlxcel-tuning.json`, into a `MLXCEL_TUNING_CATALOG` directory, or propose it for the built-in catalog with the measurement it records.

A full search over the eight exact knobs on Gemma 4 31B NVFP4 at 64 clients takes about 30 server starts.
