# Tuning profiles

mlxcel has two kinds of tuning, for two kinds of knobs.

| | Kernel tactics (issue #906) | Tuning profiles |
|---|---|---|
| Decides | one launch's configuration per shape bucket (a tile, a split count) | process-wide knobs read once at startup (scheduler windows, kernel thresholds, attention buckets) |
| Measured by | micro-benchmarks of the kernel alone, `mlxcel tune --op ...` | serving the model, `mlxcel tune --serving` |
| Stored | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/autotune/` | `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/`, the model directory, shared catalogs, the binary |
| Applied | with `MLXCEL_AUTOTUNE=cache` or `1` | at every start whose device and checkpoint match a profile |

The W4A4 NVFP4 GEMM also tunes its own tactic the first time it sees a weight shape (`MLXCEL_W4A4_AUTOTUNE`, on by default); that cache lives beside the tactic cache.

This page covers tuning profiles, which carry process-wide knobs, a per-row-bucket table of launch parameters for mlxcel's own CUDA kernels (see [Kernel tactics in a profile](#kernel-tactics-in-a-profile)), and measured FP4 precision selections (see [Precision entries](#precision-entries)).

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

Only the registered knobs (`KNOBS` in `src/lib/mlxcel-core/src/autotune/catalog.rs`), each only to one of its allowed values, and only where it applies (a CUDA knob on CUDA, an NVFP4 knob on an NVFP4 checkpoint, a Glimmer knob on a Glimmer checkpoint on Apple silicon). A profile can come from a file you did not write, so anything else is logged and skipped: it cannot set `LD_PRELOAD`, a cache path, or an out-of-range value. A variable you set yourself always wins over the profile.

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
| `MLXCEL_GLIMMER_ROW_INVARIANT` | 0, always | Apple silicon, `muse_glimmer` checkpoints, changes arithmetic; only matters with a drafter (`--serve-arg=--model-draft ...`), see [`speculative-acceptance.md`](speculative-acceptance.md#muse-glimmer-choosing-the-verify-kernel-mlxcel_glimmer_row_invariant) |

Each knob is documented in [`environment-variables.md`](environment-variables.md). Adding a knob means adding its registry entry (the `every_knob_is_documented` test requires a row there).

## Measuring a profile

```bash
mlxcel tune --serving -m models/<model> --parallel 64 --ctx-size 131072
```

Each candidate is a fresh `mlxcel serve` child (the knobs are read once per process) driven by a built-in streaming load: `--clients` concurrent clients (default `--parallel`), `--prompts` requests (default twice the clients), prompts of about `--input-len` tokens made of random words that share no prefix, `--output-len` greedy tokens with `ignore_eos`. One round of requests warms each child before it is measured. The search is coordinate descent from the defaults: each knob tries its values on top of the best set so far, and a value is kept only when output tokens per second improve by more than `--min-gain` (1.5%). The winner and the defaults are then measured again, and the winner is written only if the two-run means still differ by the gain; otherwise the profile records the defaults. Knobs that change arithmetic are left out unless `--include-numeric` is given, `--knob NAME` restricts the search, `--serve-arg` passes extra arguments to every child, and `--dry-run` prints the plan.

The profile goes to the user tuning directory (or `--output`), so the next start on this machine uses it. To share it, copy it into the model repository as `mlxcel-tuning.json`, into a `MLXCEL_TUNING_CATALOG` directory, or propose it for the built-in catalog with the measurement it records.

A full search over the eight exact knobs on Gemma 4 31B NVFP4 at 64 clients takes about 30 server starts. When the output profile already holds kernel tactics (below), every serving child applies them, so the knobs are searched on top of the tuned kernels, and the written profile keeps them.

## Kernel tactics in a profile

On wave32 ROCm, the experimental head normalization and RoPE port uses the same `head_norm_rope_hpb` profile entries. Run `MLXCEL_HEAD_NORM_ROPE=1 mlxcel tune --kernels --quick -m models/<model> --parallel 4` for head widths 128, 256 or 512. Leave `MLXCEL_HEAD_NORM_ROPE_HPB` unset. With an available HIP Gemma norm port, enable `MLXCEL_GEMMA_FUSED_NORMS=1` and unset `MLXCEL_GEMMA_NORM_LANE_ROWS` to include its layout search. The tuner measures eager launches and checks exact candidate outputs. Set `MLXCEL_HEAD_NORM_ROPE=1` again when serving to use the port. To compare one and two waves per head, set `MLXCEL_ROCM_HEAD_NORM_ROPE_WAVES` consistently during tuning and serving and keep the two profiles in separate output files. Unset the opt-in to restore separate operations.

Some launch parameters of mlxcel's CUDA kernels depend on how many rows a launch has (a decode step's batch, a prefill chunk's tokens) and on the device (its SM count, shared memory, clocks), so one process-wide value cannot be right everywhere. Each launcher reads a table keyed by (op, geometry, row bucket) before falling back to its built-in rule (`src/lib/mlxcelverse/kernels/kernel_tactics.h`). Rows round up to the next power of two, so an entry for 64 rows serves 33 to 64; a bucket with no entry keeps the rule, and an explicitly set environment variable for the same knob still wins.

| Op | Geometry | Values | Replaces |
|---|---|---|---|
| `head_norm_rope_hpb` | heads, head dim | 1, 2, 4, 8 | 4 heads a block (`MLXCEL_HEAD_NORM_ROPE_HPB`) |
| `paged_ring_group` | GQA group, head dim | divisors of the group up to 8 | the largest such divisor |
| `paged_ring_splits` | GQA group, head dim | 1 to 256 | one wave of CTAs |
| `paged_ring_narrow` | GQA group, head dim | 0, 1 | narrow ring beyond one wave (`MLXCEL_PAGED_RING_NARROW`) |
| `paged_ring_w3` | GQA group, head dim 256 | 0, 1 | the whole-wave rule of Step 96 (`MLXCEL_PAGED_RING_W3`) |
| `gemma_norm_lane` | hidden width | 0, 1 | lane layout from 128 rows (`MLXCEL_GEMMA_NORM_LANE_ROWS`) |
| `affine_qmv_layout` | weight shape, `(N / 16) << 10 \| (K / 128)` | 21, 22, 41, 42, 81, 82, 83, 84, 161, 162, 321 (10 x warps + steps a load) | eight warps from 512 blocks of 16 rows, else sixteen (`MLXCEL_AFFINE_QMV_TC_CONFIG`) |

The `paged_ring_*` ops are the FP8 paged decode tensor-core ring (`paged_decode_split.cpp`). A profile lists entries as `"kernel_tactics": [{"op": "paged_ring_narrow", "geometry": 131328, "rows": 1, "value": 1}, ...]` (geometry is `heads_or_group << 16 | head_dim`). `affine_qmv_layout` is the block layout of the affine 4-bit tensor-core matrix-vector kernel (`affine_qmv_tc` in the CUDA overlay's `qmm/qmv.cu`); its entries use `rows` 1, and the launcher reads that entry for every row count from 1 to 64, so a shape keeps one layout and a row's result stays independent of the batch. Entries are validated like knobs (known op, allowed value, power-of-two bucket) and applied only from a profile that names the device arch it was measured on.

```bash
mlxcel tune --kernels -m models/<model> --parallel 64
```

measures the table for one checkpoint's shapes, reading only its `config.json`: the head norm at its query and KV head counts, the paged ring at each attention layer type (Gemma 4's sliding and global layers are two), the Gemma norms at the hidden width, and, for an affine 4-bit checkpoint, the affine tensor-core kernel at each dense projection shape (q, k/v, o, gate/up, down, vocabulary), for decode buckets 1 to `--parallel` rows and prefill buckets of 512 and 2048 tokens, with `--context` tokens visible to each decode row (default `--input-len` + `--output-len` / 2). The table has no context axis, so a paged ring candidate must be bit-identical to the rule at that context and at a long one (eight times it, 4096 to 32768 tokens), and is timed at the tuned context alone (summed with the long one, the long context dominated and picked a split count that served 1% slower): on Gemma 4 31B the narrow ring at one row is bit-identical to the rule at 576 tokens and not at 4096. Every candidate's launches are captured as one CUDA graph and replayed, so a sample times the kernels rather than MLX's per-launch host work (about 30 us a launch against kernels of 4 to 20 us). The launches are captured with MLX's own CUDA graphs off (`MLX_USE_CUDA_GRAPHS=0`, set by the command), which chains them in launch order as in a decode step, where each attention launch waits on the layer before; with independent launches overlapping, a sample measured throughput instead and favored fewer splits, which on Gemma 4 31B measured 14 to 36% faster and served 0.5 to 1.6% slower. The rule is captured twice, and a candidate is kept only when it beats both captures by more than the measured spread (two captures of the same launches differed by up to 9%); candidates equal to the rule's own launch, which the launcher reports, are not timed against it. A candidate whose output is not bit-identical to the rule's (most different split counts or head groups change the reduction order) is left out unless `--include-numeric` is given, so by default a tuned table changes speed only. The affine layout is the exception: every layout sums the same products in fp32 in another order, so none is bit-identical to another, and a layout is admitted when each output is within one bf16 rounding step (2^-7 relative, plus 1e-4 of the largest output) of the rule's. One layout serves all row counts, so a candidate is timed over the whole decode bucket set at once, one launch of each row count per sample. The entries are written into the same profile as `--serving` uses, keeping its knobs; `--quick` samples about a quarter as long.

### FP4 kernel crossover measurements

On a supported CUDA device, compare W4A16 and W4A4 at the packed projection
sizes found in a local checkpoint. Add `--dry-run` to list the cells without
allocating synthetic operands. The explicit `--fp4-crossover` flag chooses
this comparison. Ordinary `--kernels`, including `--include-numeric`, keeps
its existing tactic search.

```bash
mlxcel tune --kernels --fp4-crossover -m models/gpt-oss-20b-mxfp4 \
  --parallel 4 --input-len 512 --quick > crossover.json
```

The command reads SafeTensors headers and eligibility metadata. It replays
BF16 inputs and synthetic packed values and scales through a dense projection
or a complete routed SwiGLU block. A bank must have compatible gate, up and
down projections and a known expert count per token. Missing calibration,
unsupported kernels and excluded expert planes cannot authorize a comparison.
The sweep includes activation quantization, the route-dependent sort, scale
handling, scatter and weighted combine. The replay plan supplies equally
distributed and concentrated expert IDs and their per-expert counts without
reading counters back from a running model.

Decode covers powers of two up to the requested concurrency and its exact
endpoint. Verification uses four rows per sequence. Whole and chunked
prefill use the requested prompt size and half that size rounded up. Mixed
cells combine one prompt with the remaining decode rows. These are isolated
projection timings, so they do not measure server throughput or model quality.

Leave `MLXCEL_FP4_TRACE` unset. An untimed child checks actual CUDA dispatch
and records resident and additional peak MLX allocator bytes for each arm.
The timing process warms each arm and interleaves repetitions using the
kernel profiler's median, spread and minimum improvement rule. In the JSON,
`comparisons` identifies the GPU, layout, shape, phase, expert load and actual
kernel names. The two arms are ordered W4A16 then W4A4. A missing kernel,
fallback, unmeasured row or disagreement between loads keeps the affected
row out of the `shortlist`. The list is input to quality evaluation only.
The comparison writes neither a launch tactic nor a precision profile.

## Tuning a combined profile

Use `mlxcel tune --all` to measure kernel tactics and serving knobs together.
The ordinary searches keep arithmetic fixed. To also search FP4 precision,
add `--include-numeric`, an explicit quality budget and a local evaluation
corpus. This consent applies to the gated FP4 search. Numeric knobs from
standalone kernel or serving sweeps are excluded from the combined search.

```bash
model=models/gpt-oss-20b-mxfp4-q4
mlxcel tune --all -m "$model" --parallel 1 --clients 1 --dry-run
mlxcel tune --all -m "$model" --parallel 1 --clients 1 \
  --input-len 512 --output-len 64 --prompts 4 \
  --include-numeric --eval-corpus corpus.txt --max-ppl-increase 2% \
  --max-trials 8 --output profile.json
MLXCEL_TUNING_PROFILE="$PWD/profile.json" mlxcel tune --show-profile -m "$model"
```

A dry run writes nothing. Use at least one prompt and one parallel slot per
client. Use `--knob` to limit the serving sweep and `--quick` to shorten kernel
sampling. The final comparison always has three measured rounds after a warmup.
Each arm starts a fresh server on the requested port. The default and forced
W4A16 controls disable profile lookup. The finalist loads only the private
trial file. All children inherit the caller's TF32 setting, including an unset
`MLX_ENABLE_TF32`. Keep the same setting when loading the profile.

The child searches retain existing knobs and tactics without a new winner.
The precision worker loads the staged combination before evaluating candidates
and checking the winner once on held-out text. An existing precision section
requires numeric consent and a new validated winner or a separate output path.
The combined run discards its private progress files on exit. Use standalone
`--precision` for resumable exploration.

The final comparison reports median time to first token, time per subsequent
token, total request latency and output tokens per second over streaming HTTP.
The MLX allocator peak comes from the child server's `mlxcel_mlx_peak_bytes`
gauge and includes model loading. Latency is the default objective for one
client and throughput for multiple clients. To publish, the combination must
beat the unchanged default beyond both the measured relative spread and
`--min-gain`. A failed quality check, missing dispatch policy, child failure,
timeout or concurrent edit leaves the destination untouched. Only a complete
winner replaces it atomically. Use `MLXCEL_TUNING_PROFILE=off` to bypass it.

For [GB10 examples and limitations](benchmark_results/fp4-tuning-gb10-2026-12-30/README.md),
compare the measured input length, concurrency, clock limits and checkpoint
identity with your deployment. A matching profile can apply outside its measured
workload. Recheck it after a clock policy change or a substantial workload shift.
To inspect the reason for a miss, start a fresh process with the same environment.

```bash
MLXCEL_TUNING_PROFILE="$PWD/profile.json" mlxcel tune --show-profile -m "$model"
# Keep the kernel and serving settings but override activation precision.
MLXCEL_TUNING_PROFILE="$PWD/profile.json" MLXCEL_FP4_MODE=w4a16 \
  mlxcel generate -m "$model" -p "The city is" -n 16
# Bypass the entire profile.
MLXCEL_TUNING_PROFILE=off mlxcel generate -m "$model" -p "The city is" -n 16
```

## Running a precision search

An FP4 checkpoint (NVFP4 or MXFP4) can run with higher precision activations (W4A16) or with FP4 activations (W4A4). W4A4 is faster in some phases and changes the numbers in all of them. `mlxcel tune --precision` is the search for the fastest assignment that stays within a quality budget. Use `--dry-run` to inspect the plan without loading weights. Remove it to run the offline search.

```bash
mlxcel tune --precision --dry-run -m models/gpt-oss-20b-mxfp4-q4 \
  --max-ppl-increase 2% --eval-corpus corpus.txt --clients 1
```

The plan names the formats and kernels that are eligible on this device and build, the baselines and starting candidates, the workload, the largest number of trials, the output file, and every group of projections that is excluded with the reason. It reads the checkpoint's JSON configuration and index, the safetensors headers and the evaluation text. On a CUDA build it also identifies the device, as every `mlxcel` command does when it starts, but allocates no GPU buffer. Eligibility uses the same checkpoint declarations, activation policy and kernel registry as the runtime, but some architectures bypass the shared FP4 paths, so only an [execution trace](fp4-execution.md#execution-evidence) proves that W4A4 ran.

| Option | Meaning |
|---|---|
| `--precision` | Selects this search. It is the consent to change arithmetic, so `--include-numeric` is not needed. It cannot be combined with `--serving`, `--kernels`, `--op`, `--rocm-qmm`, `--show-profile`, `--knob`, `--serve-arg`, `--quick` or `--context`. |
| `--max-ppl-increase PERCENT` | Largest accepted perplexity increase over forced W4A16, from `0%` to `100%` with at most four decimals. |
| `--eval-corpus FILE` | UTF-8 text file, at most 64 MiB, that quality is measured on. |
| `--max-trials N` | Most candidates to measure, 1 to 256, 16 by default. The two baselines (forced W4A16 and the unchanged default) are not counted. |
| `--objective latency\|throughput` | What to improve. By default latency with one client and throughput with more. |
| `--input-len`, `--output-len`, `--clients`, `--parallel`, `--prompts` | The workload, with the meaning and defaults they have for `--serving`. |
| `--output FILE` | The profile the search updates, by default the one `--serving` and `--kernels` use for this device and checkpoint. |

The percent sign is required. `2` and `0.02` are both rejected, because each could be read as 2% or as something a hundred times larger or smaller. Negative, infinite and NaN budgets are rejected too.

There is no default budget. In a screening run on GPT-OSS 20B, two W4A4 assignments of one checkpoint raised perplexity by 8.45% and 1.80% on the same text. That does not support one number for every checkpoint, so the amount of quality to give up is yours to state. There is no default corpus either: mlxcel ships no evaluation text, and a result on an unnamed text could not be reproduced. A run without both inputs is refused before anything is measured. A dry run accepts their absence and lists them as missing. Reports record the text's SHA-256 and size, never the text or its path.

### Selection and interruption

The offline worker turns decode graph replay off and changes no arithmetic
setting. It measures under the environment you start it with, so an ordinary
start in the same environment follows the result. `MLX_ENABLE_TF32` is one of
these settings: a search with `MLX_ENABLE_TF32=0` gives an entry for starts with
that value only, and does not resume one that ran without it. The search prints
how closely its W4A16 reference repeats. Unset explicit FP4 overrides. One search
targets one eligible format.
The worker uses a counter-only CUDA trace. Full trace logging in a timed loop
can distort the comparison.

The search measures the unmodified default and a forced W4A16 reference.
It tests prefill-only and full W4A4, with and without outer layer protection
on deep models. With trial budget left it considers measured row buckets,
coarse layer blocks and narrower ranges or projection groups from a promising
policy. Each trial must pass the tuning split before timing. Only tuning text
supplies timing inputs. Quality checks use 32 to 128 continuation tokens per
history. Timings use the requested output length. After a warmup, the worker measures at least three
synchronous batches, counting prefill and fixed-length batched decode. These
are engine timings and exclude HTTP, sampling and tokenization. The objective
must improve on the default beyond both the measured spread and
`--min-gain` (default 0.015). A lower allocator peak breaks near ties between
challengers.

A JSON file next to the output with suffix `.precision-progress.json` records
the search inputs, rejected trials, dispatch, timings and memory. Rerun the
same command to resume an interrupted tuning pass. Keep this local file
private and use a different output path for incompatible runs. The worker
seals the search before it opens the held-out split. It checks just one
winner, never tries a runner-up after a failure, and leaves the old profile
untouched if the check fails or nothing beats the default. A sealed file
cannot resume. Use fresh validation text for a new experiment.

## Precision entries

A profile can also hold measured FP4 precision selections, in a `precision` section next to `env` and `kernel_tactics`. `mlxcel generate`, `mlxcel serve`, `mlxcel-server`, `mlxcel run` and chat look for one when they start and follow it where it fits (see [Applying an entry](#applying-an-entry)). A successful precision search writes one. `mlxcel tune --show-profile -m MODEL` reports the entry that fits a checkpoint, or why none does.

A knob only changes speed, so a profile may match every checkpoint of an architecture. A precision selection changes the numbers, and its quality was measured on one set of weights, so an entry applies only where its whole identity is equal. It is looked up by that identity in every visible file, and the choice of the ordinary profile is not affected.

```json
"precision": {"schema": 1, "entries": [{
  "identity": {"checkpoint": {...}, "adapters": [], "execution": {...}},
  "report": {...},
  "provenance": {"date": "2026-12-29", "candidates_measured": 12}
}]}
```

`report` is the search result with its controls and the winning trial only: the budget, the workloads, the corpus SHA-256 and size, the quality and timing measurements with their spread, and the kernels that ran. An entry holds no corpus text, prompt, path, host name or free text. Two checkpoints of one architecture share the default output file, and each keeps its own entries there.

### Applying an entry

A start looks once, when it loads the model. A matching entry then decides which projections ask for W4A4 in which phase, from the weight load until the model is freed. The kernels still decide: a checkpoint exclusion, a missing scale, an unsupported shape or a kernel the device lacks keeps that launch on W4A16. Nothing is measured, searched or read per request or per token. Without a matching entry nothing changes, and no shipping default depends on this.

The start prints one line when it follows an entry (`precision profile applied:` with the candidate and the file), and one when an entry for this checkpoint exists and is not followed (`precision profile not applied:` with the reason). It says nothing when there is no entry for the checkpoint. `--show-profile` prints the whole decision: precision by phase, row counts, protected layers, the workloads and the quality it was measured with. To see what ran instead of what was planned, start with `MLXCEL_FP4_TRACE=1`. Its `stage=execution` records name the phase, the requested mode and the mode and kernel the launch really had.

The first row that applies decides:

| Order | What is set | Precision |
|---|---|---|
| 1 | `MLXCEL_FP4_MODE=w4a16` or `w4a4` (an empty or misspelled value counts as `w4a16`) | Exactly that mode. No entry is followed |
| 2 | Any of `MLXCEL_NVFP4_W4A4_PREFILL`, `MLXCEL_NVFP4_W4A4_DECODE`, `MLXCEL_NVFP4_W4A4_MLP`, `MLXCEL_FUSED_MOE_NVFP4`, `MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS`, `MLXCEL_DENSE_ATTN_QUANT`, with any value, `0` included | What these controls give without a profile, also beside `MLXCEL_FP4_MODE=auto`. No entry is followed |
| 3 | `MLXCEL_TUNING_PROFILE=off` | The built-in defaults |
| 4 | A matching entry, with `MLXCEL_FP4_MODE` unset or `auto` | The entry |
| 5 | Nothing | The built-in defaults |

The other settings an entry is bound to (`PRECISION_SETTINGS`) have to be as they were during the measurement. The knobs a profile sets in `env` are none of these, so a profile cannot refuse its own entry.

`mlxcel tune --precision` measures under the settings of its own environment. A start under the same settings follows the entry; any other start names the setting that differs. Entries from a build that always measured with `MLX_ENABLE_TF32=0` still need that value, or a new search.

To go back to higher precision activations, restart with:

```sh
MLXCEL_FP4_MODE=w4a16 mlxcel serve -m models/gpt-oss-20b-mxfp4-q4
```

`MLXCEL_TUNING_PROFILE=off` goes back to the built-in defaults instead, and drops the profile's speed knobs too. Deleting the entry from the file does it for good.

A selection holds for every forward of the model or for none. These starts follow no entry, and say so when there is one:

| Start | Why |
|---|---|
| `--draft-model` (MTP, DFlash or a full model) | The drafter runs on the same thread, and two of the round loops run the target outside the engine, which is what tells a forward its phase. `--prompt-lookup` has no drafter and follows an entry |
| `--lora` and `--lora-scaled` on a server without `--lora-fuse` | A request can change the scales, and the entry holds for the adapters it was measured with. With `--lora-fuse` they are fixed, and an entry measured with them applies. Adapters therefore never change under a selection, and no sequence or cached prefix can mix the two |
| `--tp-size`, `--pp-layers` and the other pipeline options, `--node-role` | The process has only a part of the model or of the work |
| `--surgery`, `--rope-*`, `--yarn-*` | The model that runs is not the checkpoint on disk |
| Block diffusion and encoder-decoder models, and `--generation-mode` other than `ar` | They generate in their own loop, which the start knows only after loading. It loads the weights a second time, without the entry |
| `mlxcel generate --output-audio`, and page models such as IndicOCR | The model runs outside the text engine for some or all of its forwards |
| FP8 KV that the model turns out not to store | The entry was measured with FP8 KV. The start loads the weights a second time, without the entry |
| `MLXCEL_BACKEND=xla`, embedding, rerank, audio, image and music workers | They do not run these kernels, and do not look |

A forward the engine does not label, such as a vision or audio encoder, runs as W4A16 under a selection. A server that wakes from `--sleep-idle-seconds` loads the model again and looks again; its prompt cache was cleared when it went to sleep. The external prefix store keeps KV computed under a selection under its own key, by candidate, fused adapters, device architecture and kernel sources, and the keys of a start without a selection are what they always were. `--slot-save-path` files hold tokens and no KV.

Decode graph replay stays on under a selection. The mode of each launch is part of the graph that is compared before a replay, so a step in another phase or at other row counts never reuses it. With `MLXCEL_FP4_TRACE=1` a selection does not replay, so that every launch is reported.

### What an entry is bound to

| Bound | Why |
|---|---|
| Name, size and SHA-256 of every weight file | The quality was measured on these weights. A fine-tune has the same architecture and another loss |
| `config.json`, `hf_quant_config.json`, `model.safetensors.index.json`, `engram_token_map.json`, each present or absent | They decide how the weights are read. Some ModelOpt checkpoints declare FP4 only in `hf_quant_config.json` |
| LoRA adapters: config, weights, scale and order | They change the activations that W4A4 quantizes. A selection ends when a request changes a scale |
| Backend, device name and architecture | Kernels, and the row counts where W4A4 pays off, differ by device |
| KV cache format, and whether the last layer is exempt from it | Lossy KV changes the activations and the reference |
| The settings that select an FP4 route, a weight layout, a load dtype, int8 activations or a lossy KV detail (`PRECISION_SETTINGS` in `autotune/precision/identity.rs`) | Each changes which arithmetic runs. A value counts as written, so `1` and `true` differ. `MLXCEL_FP4_MODE=auto` counts as unset |
| mlxcel version, MLX commit, SHA-256 of the native kernel sources, cuBLASLt version, FP4 kernels available on the device | A new build can hold other kernels. A difference here alone is reported as *stale*, which asks for a new measurement |

| Left out | Why |
|---|---|
| Paths, host names, file times, repository names | They say nothing about content. An identical copy on another machine matches |
| An immutable revision instead of the weight bytes | A local directory does not prove which revision it holds, and edits keep the name |
| Tokenizer, chat template, generation and image processor files | They choose the input, not the arithmetic. The corpus fingerprint names the text that was scored, and a changed tokenizer changes what a user sends, as another prompt does. The exception is an Engram model without `engram_token_map.json`, which derives that map from `tokenizer.json`: there it is bound |
| Scheduler knobs, attention kernels, kernel tactics, graph capture | They change the order of sums, if anything, by about as much as a change of batch size does. Binding them would make every serving retune invalidate the entry |
| Drafter checkpoints | Speculative decoding verifies every token with the target model |
| cuBLAS, cuDNN and NVRTC versions | They run no FP4 kernel. An update can change the order of sums in other products |
| CUDA driver, clocks, memory size | They change speed. The recorded timing is evidence and is not checked again |
| Rust sources between two builds of one version | Not covered. A developer who changes FP4 code without changing the version or a native source must measure again |
| Multi-host and pipeline roles | Not covered. A process that loads a part of the model must not look an entry up |

### When there is no identity

Anything ambiguous refuses every entry: a shard the index names and the directory lacks, a `.safetensors` file the index does not name, several weight files or one numbered shard without an index, `.gguf` or `.npz` files beside the weights, an external embedding table (`ple-store.json`), a malformed or unreadable configuration file, a dangling link, and a file that changes while it is read. An option that changes the model while it is loaded (`--surgery`, `--rope-*`, `--yarn-*`) refuses them too, because the model that runs is then not the checkpoint on disk. A device that reports no architecture has no identity either, which includes every Mac.

### What a start pays

Hashing reads every weight byte, which a start must not do. The digest of each weight file is kept under `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/checkpoint-digests/` with the size, inode, modification time and change time the file had, and is used only while all four are the same. A start that finds no valid digest gets a refusal instead of a long read; a tuner and `--show-profile` hash what is missing. `--show-profile` assumes fp16 KV and no adapters, but computes the digests for any trusted entry that fits the checkpoint, so it also prepares a start with other KV. Adapters are small and always hashed. The checkpoint is looked at only when a profile has a precision entry, and in a start the weights only when a trusted entry fits in everything else. Nothing runs per token.

| Checkpoint, on a GB10 | Reading all weights once | Lookup in a start, digests cached |
|---|---|---|
| gpt-oss-20b-mxfp4-q4, 3 shards, 11.2 GB, local disk | 17 s | 1 ms |
| Nemotron 3 Nano 30B NVFP4, 5 shards, 19.3 GB, NFS | 10 s | 14 to 21 ms |

The local figure is with an empty page cache. The NFS figure is not: only the client's cache was emptied, and the server may have had the files in memory.

An edit in place, a replaced shard and a restored modification time all move the change time, so they are noticed. The following are not noticed: a write by someone who can set the system clock or write the block device, a write through a memory mapping that was open before the hash and is flushed later, corruption below the file system, and a file swapped between the lookup and the load. The clock and the block device need more than your rights. The mapping and the swap need only write access to the checkpoint, which every member of a shared model store may have. Digests in a directory that others can write are ignored. A file touched less than two seconds before it is hashed is not cached. On Windows there is no change time, so nothing is cached and a start cannot use an entry.

### Which files may supply an entry

Sources are searched in the order given in [Where profiles are found](#where-profiles-are-found), and the first with a match decides. Two entries in one source that match and ask for different things are refused.

| Source | May supply an entry |
|---|---|
| `MLXCEL_TUNING_PROFILE=<file>` | Yes, you named it |
| Your tuning directory | Yes, if the file belongs to you or root, is not a link, and neither others nor a shared group can write it or a directory above it |
| Built-in catalog | Yes |
| `MLXCEL_TUNING_CATALOG` directories | No. It is reported |
| `mlxcel-tuning.json` in the model directory | No. It is reported |

The last two can be written by someone else, and their knobs are limited to registered values that change speed. A precision entry decides how much quality is given up, so copy the file into your tuning directory, or name it, to adopt it.

Profile files over 8 MiB, sections over 32 entries, entries beyond the 32nd of a file, strings over 256 bytes and strings with control characters are refused. A section or entry that is corrupt or has another schema is reported and does not affect the rest of the file.

### Writing a profile

All tuners write through one path. It takes a lock (a hidden `.lock` file beside the profile), reads the file as it is now, changes only the sections that tuner owns, and replaces the file atomically, so an interrupted write leaves the previous file and two tuners do not lose each other's results. A file that is not one readable profile for this device and checkpoint is left as it is, and the tuner stops with an error before it measures anything. Earlier versions replaced such a file without a word.

## ROCm quantized matmul profiles

Use the offline HIP search for the exact BF16 projection shapes of a local
checkpoint. The quick pass chooses the smallest supported projection at
exactly `--parallel` rows. On Qwen3-8B this selects the 1024 by 4096 KV
projection. The full pass includes decode rows up to that limit and prefill
at 128 and 512 rows. It reads the model configuration and creates seeded
synthetic operands. It leaves the existing serving knobs and normalization
tactics in the output file intact. Each run replaces the `rocm_qmm` section,
so give an exploratory quick run a separate output file.

```bash
model=models/qwen3-8b-4bit
profile="$PWD/qwen-kv.json"
mlxcel tune --kernels --rocm-qmm --quick --parallel 9 -m "$model" \
  --output "$profile"
jq '.rocm_qmm' "$profile"
MLXCEL_TUNING_PROFILE="$profile" MLXCEL_AUTOTUNE=cache \
  MLXCEL_ROCM_QMM_TRACE=1 mlxcel generate -m "$model" \
  --no-chat-template -p 'A B C D E F G H I' --temp 0 -n 8
```

Every route rounds its product to BF16, so routes that sum in a different
order are not bit-identical to each other. The built-in rule already crosses
such a boundary: between 8 and 9 rows it moves from QMV to WMMA. The tuner
therefore measures each candidate against the exact float32 product of the
same activations and dequantized weights, and admits a candidate that differs
from the rule only when its relative RMS error is at most 1.5 times the
rule's and its largest element error at most twice the rule's. A
bit-identical candidate is always admitted, and nonfinite results never are.
Pass `--rocm-qmm-exact` to admit bit-identical routes only.

On gfx1151 with real Qwen3-8B weights (layers 0, 17 and 35, all seven
projections, seeded activations with outlier channels, rows 2 to 32; see
`examples/qmm_route_error.rs`), the relative RMS error against the exact
product was 2.2e-3 for QMV and 1.7e-3 for WMMA and dequantization plus GEMM
at every row count. Dequantization plus GEMM differed from WMMA by 1.1e-4.
QMV and WMMA differed by 2.3e-3, the same difference the rule produces at the
8 to 9 row boundary. A full profile at nine rows (QMV for gate and up,
dequantization plus GEMM for the 4096-wide projections) scored 1,800 tokens
of WikiText-2 in nine-token chunks, so every forward ran at nine rows. Mean
next-token KL divergence from the untuned run was 1.1e-3 (99th percentile
5.7e-3), top-1 agreement 98.7%, and perplexity 273.77 against 273.43. Two
untuned runs were bitwise identical. The same size of change follows from any
route change at nine rows: forcing only the dequantization plus GEMM cells
(1.1e-4 from the rule per product) gave KL 1.06e-3 and perplexity 273.44, and
forcing QMV on every nine-row cell, which is the arithmetic an eight-row batch
already gets from the rule, gave KL 1.07e-3 and perplexity 273.61. A tuned
profile therefore changes the output no more than moving a batch from eight
to nine rows does under the default rule.

The kernel tuner compares QMV, native wave32 WMMA for affine group 64 on
eligible devices, and BF16 dequantization plus GEMM when rocBLAS is available.
It excludes low-CU WMMA, nontransposed or batched weights, unsupported
architectures and layouts, and weights requiring more than 256 MiB of dense
BF16 scratch. A candidate's measured extra MLX allocation must fit within
one sixteenth of device memory and 1 GiB. This per-launch check cannot
predict peak memory across multiple in-flight projections. MXFP4 has only
one supported route here and the tuner reports a skip without writing a
profile. NVFP4 uses group 16 without bias and searches dense MLP shapes.
Biased affine4 accepts groups 32, 64 and 128.

Every admitted candidate goes through warm-up and interleaved sampling.
A selection must beat two measurements of the built-in rule by the
dispersion-adjusted threshold and win a second sweep. An empty cell list
keeps defaults. No environment variables change between candidates.
Run each process-wide override in a fresh process. Explicit ROCm QMM, QMV,
WMMA, NVFP4, hardware override or BLAS settings suppress profile dispatch.

The profile stores the architecture, runtime version, BLAS and WMMA
capabilities, mlxcel-core version, kernel ABI, dtype, layout and quantization.
Each cell stores exact M, N, K, group and route. The effective stride class
is row-contiguous after backend normalization. Unsupported cells or a stale
signature invalidate the section. Retune after an upgrade. An explicit
`MLXCEL_AUTOTUNE=off` skips this section. Use `MLXCEL_TUNING_PROFILE=off`
to ignore all profiles. With neither set, matching tuning profiles follow
normal startup selection.

For an isolated dispatch check use the example in a fresh process. On a
profile containing only the 9-row KV tactic, only M=9 should print a
`QMM tactic=` line. Routes 1, 2 and 3 denote QMV, WMMA and dequantization
plus GEMM respectively. Disable tracing before timing.

```bash
QMM_PROFILE_MODEL="$model" MLXCEL_TUNING_PROFILE="$profile" \
  MLXCEL_ROCM_QMM_TRACE=1 SHAPE=1024,4096 CHECK=1 QMM_REPORT=1 \
  target/release/examples/qmm_rows_sweep 8,9,10 2 1
```

See the [gfx1151 profile smoke](../benchmarks/rocm_3996_gfx1151/README.md)
for a full search and fresh-process checks. The quick KV shape did not
appear in the tested Qwen generation. The full search covered additional
projections that did receive hits.

## ROCm automatic serving slots

Leave automatic parallelism at four on gfx1151 for the tested E2B and
Qwen3 workloads. The [slot sweep](../benchmarks/rocm_4001_gfx1151/README.md)
compares the same requests at six slot counts. Changes in greedy output
disqualify a candidate even when aggregate throughput rises.

A serving tune measures knobs at a fixed width. On ROCm it checks memory
before loading each candidate server and rejects explicitly requested
knobs outside their device, model or numerical scope. The normal profile
lacks cross-width evidence and cannot change the server's slot count.
A serving retune clears old slot evidence. Retest after changing any
launch settings, model weights, prompt mix or runtime.

For a local experiment, first use the same model, context, unified KV
setting, kernel profile and flags in every arm. Run the sweep with at
least five matched rounds. Compare the intended workload and a held-out
mix against four slots. Inspect peak memory, errors, tail latency and
generated token IDs. Discard a faster candidate if tokens change, the
gain is within the observed spread or it misses the latency budget.
Use a separate file for each workload.

Only after that check, copy the exact device and model fields from the
tuning output into a dedicated profile. Include the measured slot count
in `workload.parallel`, the package version in `measured.mlxcel_version`
and the actual candidate and four-slot rates in `measured.output_tok_s`
and `measured.baseline_tok_s`. Add a top-level `rocm_slots` object with
the following fields. The server trusts this measurement declaration.
It cannot inspect the traffic that produced it.

| Field | Value from the qualifying run |
| --- | --- |
| `uma` | Boolean shared-memory classification, true for gfx1151 |
| `ctx_size`, `kv_unified` | Context argument and effective unified KV setting |
| `pairs`, `greedy_matches` | Number of matched pairs and whether every token matched |
| `slab_plan`, `prefill_rows`, `kv_scatter` | Booleans for the bounded slab plan, batched prefill and decode scatter |

For a profile measured at 16384 tokens with unified KV, start a fresh server.

```bash
MLXCEL_AUTOTUNE=cache MLXCEL_TUNING_PROFILE="$profile" \
  mlxcel-server -m "$model" --ctx-size 16384 --kv-unified
```

Look for `ROCm tuning profile selected` in startup notices. Only an
explicit profile with all six device and model fields can select 1, 2,
4, 8, 16 or 32 slots. The check requires five or more pairs, exact greedy
agreement, a measured gain, a matching version and settings, and a fresh
memory estimate. It reserves 25% on known APUs and 10% on known discrete
GPUs in addition to workspace and allocator cache. Missing information,
unknown hardware or an explicit slab override keeps the previous automatic
choice. Explicit parallel and batch limits take precedence.

To roll back, set `MLXCEL_TUNING_PROFILE=off` and restart. Use
`--parallel 4 --kv-unified` to pin the slot count while retaining
unified KV.

### Running an isolated precision trial

On the synchronous model worker, wrap model loading and inference in
`mlxcel_core::fp4_runtime::with_selection(&selection, || ...)`. This uses
`PrecisionSelection::candidate`. A search worker can use `with_candidate`
before it has a measured selection. Each worker must install its own scope.
Do not hold a scope across an async suspension. Ending a scope restores the
previous selection, including when the callback unwinds. No environment
setting changes. A start that follows a tuning profile uses
`mlxcel::precision_startup::load_with_precision` instead, which also applies
the rules of [Applying an entry](#applying-an-entry).

The engine labels prefill, chunked prefill, decode and speculative verification
at forward time. Separate forwards within one scheduler tick keep their own
phases. For a single launch sharing rows of different phases, wrap the call
in `fp4_runtime::enter(InferencePhase::MixedBatch)` and keep the guard alive
through graph construction. Unknown phases use W4A16. Trials bypass decode
graph replay; a selection, which cannot change under a loaded model, does not. Dense operations count input rows and routed operations count
tokens before top-k expansion. Protecting any constituent of a fused block
prevents that block from using W4A4. Checkpoint exclusions, incompatible
layouts, missing scales and unsupported kernels still take precedence.

For a teacher-forced comparison, save the candidate object alone as
`candidate.json`. The phase flag labels the measured forward explicitly.
It does not simulate a server workload. Run the same width with a phase
that requests W4A16 as a negative control.

```sh
MLXCEL_FP4_TRACE=1 MLX_ENABLE_TF32=0 cargo run --profile test-fast --features cuda \
  --example logit_trace -- --precision-candidate candidate.json --phase prefill \
  models/gpt-oss-20b-mxfp4 README.md 512 2 8 > prefill.jsonl 2> prefill.trace
```

### Measuring a candidate with retained KV

Use the `precision_quality` example in a fresh CUDA process with exclusive
access to the model and its dispatch counters. Supply a candidate JSON object
as in the trial above. The fourth argument is the allowed fractional increase
in perplexity, so `0.02` here has the same meaning as `--max-ppl-increase 2%`
in the tuner. Leave the global FP4 and legacy route overrides unset. Leave
`MLX_ENABLE_TF32` as the serving process will have it.

```sh
cargo build --features cuda --profile test-fast --example precision_quality
MLXCEL_DECODE_GRAPHS=0 MLXCEL_FP4_TRACE=1 \
  target/test-fast/examples/precision_quality models/gpt-oss-20b-mxfp4 \
  README.md candidate.json 0.02 tuning > quality.json 2> quality.trace
```

Use `held_out` in place of `tuning` only after choosing a finalist. A rejected
candidate writes its measurements and reason to stdout and exits with an
error. A worker failure or missing evidence also exits with an error. No
profile is written. On a shared GB10 run the command under `gpu-lock`.

The worker encodes the corpus once without special tokens, splits the token
sequence in half and uses nonoverlapping histories from each half. With the
default plan, provide at least 1,252 tokens. Each history starts with the
tokenizer's BOS when defined. The report records the BOS, corpus and scored
history fingerprints, logits dtype, plan and tolerances. Only the tuning
half supplies ranking prompts. Keep the checkpoint, tokenizer and plan fixed
when comparing reports.

Each arm starts with a fresh cache for each history. One prompt is 32 tokens
and one is 512 tokens in chunks of 128. Each prompt feeds 32 single-token
decode steps and two four-token verification forwards. These continuations
reuse the exact KV state that arm produced, including the last chunk. The
worker scores the final logit row of every prompt piece and all continuation
rows against the next corpus token. The W4A16 control, its repeat, the
unmodified default and the candidate see the same histories. Full vocabulary
logits supply the per-forward p99 and maximum absolute errors.

The gate pools negative log likelihood by token count and compares perplexity
with forced W4A16. It also reports the change from the unmodified default.
The fixed thresholds require at least eight reference positions with a
top-two gap of 2.0 or more, zero flips at those positions, exact W4A16
repeatability and no non-finite logits or losses. Missing dispatch evidence,
a requested phase falling back entirely to W4A16 or unexpected W4A4 also
disqualifies the trial. The per-forward mask identifies kernel sites, so a
guarded projection alongside an eligible W4A4 projection is allowed.
Inspect the execution trace for individual backend names and fallback
details. This check measures numerical quality. Run latency trials separately
with verbose tracing off.
