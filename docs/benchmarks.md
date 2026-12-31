# Benchmarks

This page documents how benchmark claims should be recorded for `mlxcel`. It is
intentionally conservative: do not publish aggregate speedup numbers without the
raw per-model rows and the exact software/hardware versions used to produce them.

## Contents

- [What to record](#what-to-record)
- [How decode tok/s is counted](#how-decode-toks-is-counted)
- [Result retention and release consolidation](#result-retention-and-release-consolidation)
- [Current result snapshot](#current-result-snapshot)
- [Comparing two CSVs](#comparing-two-csvs)
- [Serving claims in CUDA performance PRs (issue #3663)](#serving-claims-in-cuda-performance-prs-issue-3663)
- [Suggested benchmark commands](#suggested-benchmark-commands)
- [Fused decode kernels: the measure-then-keep gate (issue #905)](#fused-decode-kernels-the-measure-then-keep-gate-issue-905)
- [Fused tanh-GELU f32: the same measure-then-keep gate](#fused-tanh-gelu-f32-the-same-measure-then-keep-gate)
- [Comparing implementations behind one fused kernel (issue #2834)](#comparing-implementations-behind-one-fused-kernel-issue-2834)
- [Warm vs cold last-level cache (issue #906)](#warm-vs-cold-last-level-cache-issue-906)
- [Speculative decoding (MTP)](#speculative-decoding-mtp)
- [Recommended output layout](#recommended-output-layout)
- [Caveats](#caveats)

## What to record

For every benchmark run, include:

- hardware model and memory size;
- operating system version;
- `mlxcel` version or commit;
- pinned MLX commit/version;
- comparison runtime version (`mlx-lm`, `mlx-vlm`, or another baseline);
- model checkpoint name and quantization format;
- prompt length, requested decode length, batch size, and warmup policy;
- cache mode and server/generation flags;
- the per-model prefill and decode rows, committed as a CSV result file;
- for op-level microbenchmarks, the memory mode (warm or cold last-level cache) and the rotation count, per the section below.

Averages are useful only after the raw rows are available. Avoid statements such
as "faster than X" unless the comparable model set and exclusions are explicit.

The checkpoint name is a claim about what was measured, and it is worth as much
as the evidence behind it. [`docs/model-catalog.md`](model-catalog.md) records
what each directory under `models/` actually holds, on what evidence, and which
names the same checkpoint has been measured under before, which is how a row in
a past-dated CSV joins to a current one after a rename.

Confirm the binary matches the tree before measuring. `bench_decode.sh` stamps
`mlxcel_commit` from git rather than from the executable, so a sweep run without
rebuilding after a pull or a rebase records provenance its binary does not have.
The harness now refuses to run in that state, and `BENCH_ALLOW_STALE_BINARY=1`
opts out for a bisect.

## How decode tok/s is counted

`decode_tok_s` is the number of tokens produced inside the timed decode window divided by the length of that window (issue #2929). Most paths sample and evaluate the first token as part of prefill, so it lands in `prefill_ms`, and the decode window that follows holds the remaining N-1 forward steps. Those paths divide N-1 tokens by `decode_ms`. A path that produces every token inside its window divides N. The shared helper is `mlxcel_core::generate::decode_tok_per_sec`, and every generation path's stats go through it.

| Path | First token | Numerator |
|------|-------------|-----------|
| Engine direct completion (`mlxcel-bench-decode`, `bench_decode.sh`, plain `generate`), speculative engine, MTP (single and batched, counted per row), DFlash, the `mlxcel-bench-engine` server probe | produced in prefill, outside the window | N-1 |
| MIR self-speculation (`mlxcel-bench-decode --generation-mode linear_speculative`) | causal argmax during prefill | N-1 |
| MIR block diffusion (`mlxcel-bench-decode --generation-mode diffusion`), pipeline-parallel `generate`, diffusion generators (`diffusion_gemma`, `llada2_moe`) | produced inside the window | N |

`decode_ms` and `generated_tokens` do not depend on this rule. Only the rate does. At N = 128 the two conventions differ by 128/127, 0.79%.

The server's `/metrics` histogram `mlxcel_request_decode_tok_s` uses the same rule (issue #2938). Each finished request carries its decode-window duration (`generation_only_ms`, measured from the first token to the finish) and the tokens produced inside it (`decode_window_tokens`), and the histogram observes `decode_tok_per_sec(decode_window_tokens, generation_only_ms)`. The batch scheduler's first token comes out of prefill, so a request of N tokens contributes N-1 window tokens, the same figure `timings.predicted_per_second` reports on the native `/completion` response. A request whose window holds no tokens (a single-token completion) records no rate. Florence-2 and Nemotron-Parse run their encoder pass and decode loop in one model-owned call, so they report whole wall time with no window count, and the histogram skips them rather than recording a wall-time rate. The llama-server `llamacpp:tokens_predicted_total` and `llamacpp:tokens_predicted_seconds_total` counters keep upstream's accumulation of every completion token over `generation_only_ms`.

The server's `predicted_per_second` follows the same rule, as llama-server does (see `src/server/types/native_completion.rs`). mlx-lm and mlx-vlm do not: their `generation_tps` restarts the clock after the first token but counts all N tokens ([mlx-lm `stream_generate`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py), [mlx-vlm `stream_generate`](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/generate/dispatch.py)), so for the same run they read N/(N-1) higher. `scripts/bench_mlxlm.py` converts their value to `(N - 1) / window` before writing the CSV, which keeps the "vs mlx-lm" columns comparing like with like. Convert a number taken straight from `mlx_lm.generate --verbose` or `mlx_lm.benchmark` the same way before setting it next to an mlxcel row.

Rows recorded before 2026-11-10 used N for every path except the speculative engine, which already used N-1. Their `decode_ms` is unaffected, so an old rate can be restated as `(generated_tokens - 1) / decode_ms`. The CSVs under `benchmarks/` and `docs/benchmark_results/` are kept as recorded.

## Result retention and release consolidation

Start at the [benchmark result index](benchmark_results/README.md). Keep final public/hardware reports and their minimal machine-readable measurement rows. Completed investigations belong in **one decision archive per release**, not a permanent directory of attempts. A measured rejection, a default-off decision and an inconclusive comparison are results too.

During development, write a focused `<feature>-<hw>-<date>.md` record with the measured commit, environment, checkpoint, command, arm-attribution evidence, repetitions/dispersion, conclusion and unmeasured cells. Keep a report standalone while its evidence is needed for unfinished validation. At release time, condense completed investigations into `benchmark_results/versions/v<version>.md`, retain final CSVs and necessary correctness/provenance evidence, and delete superseded reports and run captures. Do not concatenate whole reports or create opaque archive bundles.

Use stable section anchors; update code, ADR and documentation references before deleting a report. Link the detailed original through an immutable commit permalink so historical issue/PR readers can recover its reproduction commands and instrumentation. Do not rewrite Git history. Legacy archive placement is by the first stable tag containing the report, not a guess at the measured binary version; preserve actual measured provenance separately and never combine incompatible hardware, workloads or metric definitions.

Raw server/build/lint logs, stdout/stderr captures, empty files and JSONL/NDJSON record streams do not belong anywhere under `benchmark_results/`. Convert final measurement rows to CSV; keep transient output in ignored `bench-results/` or outside the checkout. Reusable drivers and inputs belong in `scripts/` and `tests/fixtures/`, not a campaign's `data/` directory. `make verify-benchmark-raw-logs` checks the whole result tree; the legacy exception lists are empty and must not be repopulated for new captures.

## Current result snapshot

Keep public result summaries in a single place so aggregate numbers do not drift
between documents. The current benchmark reports are:

- [Benchmark Report - 2026-05-19](benchmark_results/benchmark-report.md)
- [Model compatibility and performance on GB10 at 0.8.1](benchmark_results/model_tests_gb10.md): the full text and VLM sweep at pp512/tg128 (2026-11-03 and 2026-11-04), with the modality ladders in the reports below.
- [Native batched decode on M3 Ultra — 2026-10-27](benchmark_results/native-batched-decode-m3ultra-2026-10-27.md): 21 checkpoints, 23 configurations, with raw traces and serving evidence.
- [CUDA quantized matmul batch fold on RTX Spark N1X, 2026-10-31](benchmark_results/versions/v0.8.0.md#cuda-qmm-fold-batch-n1x-2026-10-31)
- [MoE expert overlap in batched decode on RTX Spark N1X, 2026-10-31](benchmark_results/versions/v0.8.0.md#moe-distinct-experts-n1x-2026-10-31)
- [Few-row quantized matmul for batched decode on M1 Ultra, 2026-10-30](benchmark_results/versions/v0.8.0.md#few-row-qmm-batched-decode-m1ultra-2026-10-30): Llama 3.1 8B 4-bit 8-row decode step 56.5 ms to 39 ms, B=8/B=1 serving ratio 1.35x to 1.95x.

That combined report is the cross-hardware surface, but it is older than the
per-host tables it summarizes. The newest full sweeps in
[`benchmark_results/model_tests.md`](benchmark_results/model_tests.md) are
M5 Max and M1 Ultra on mlxcel 0.7.0-beta.1 (fixed pp512/tg128 text and VLM
sweeps plus embeddings, with speculative and batched serving on M5 Max), and
GB10 (CUDA) and Strix Halo `gfx1151` (ROCm) on mlxcel 0.8.1 (text, VLM,
embeddings/rerank, and image generation/editing on GB10; 44-model text and
batch ladder on Strix Halo), so cross-host ratios currently mix versions. Take
per-host numbers from the per-hardware tables and the combined report only for
the comparison shape, until the hosts are re-measured on the same release.

Use those tables for release notes, README updates, or capacity planning. This
page should stay focused on methodology, required metadata, and caveats.

Decode-gap investigations (root-cause analyses of where mlxcel trails the
reference runtime) live alongside the snapshot:

- [MoE decode gap investigation](benchmark_results/versions/v0.3.0.md#moe-decode-gap-investigation)
- [Fused decode-MoE kernel: design and roadmap](benchmark_results/versions/v0.3.0.md#fused-moe-decode-kernel-design)
- [Gemma3n decode profile: is a compiled fusion justified?](benchmark_results/versions/v0.3.2.md#gemma3n-decode-profile)
- [Gemma3n decode profile on M5 Max](benchmark_results/versions/v0.3.2.md#gemma3n-decode-profile-m5max)
- [Gemma 4 31B QAT/non-QAT MTP exactness on M5 Max](benchmark_results/versions/v0.8.0.md#gemma4-31b-mtp-exactness-2026-09-26)
- [Unified engine baseline: CLI vs server B=1 decode, prefill chunk and KV storage (GB10)](benchmark_results/versions/v0.8.0.md#unified-engine-baseline-gb10-2026-10-07)
- [Unified engine final measurement: pre-epic CxxGenerator vs the engine, batched serving, prefill chunk under live decode (GB10)](benchmark_results/versions/v0.8.0.md#unified-engine-final-gb10-2026-10-08)
- [Penalty pipelining and server prompt lookup: penalty requests across three builds, prompt lookup at B=1, under concurrency and on long paged prompts (GB10)](benchmark_results/versions/v0.8.0.md#server-prompt-lookup-gb10-2026-10-11)

Embedding and rerank throughput (`/v1/embeddings`, `/v1/rerank`) has its own
ladder, driven by `scripts/bench_embeddings.py`:

- [Embedding and rerank throughput on GB10 - 2026-08-26](benchmark_results/versions/v0.7.0.md#embeddings-rerank-gb10-2026-08-26)
- [Embedding and rerank throughput on M5 Max - 2026-09-04](benchmark_results/versions/v0.7.0.md#embeddings-rerank-m5max-2026-09-04)
- [Embedding and rerank throughput on GB10 - 2026-11-04](benchmark_results/embeddings-rerank-gb10-2026-11-04.md)

Image generation and edit throughput (`/v1/images/generations`,
`/v1/images/edits`) has its own ladder, driven by `scripts/bench_imagegen.py`:

- [Image generation throughput on GB10 - 2026-11-04](benchmark_results/imagegen-gb10-2026-11-04.md)

### Record every version the measurement depends on

A benchmark row depends on three moving parts, and one column used to carry all
three depending on which script wrote it. They are now separate:

| Column | Written by | Holds |
|--------|-----------|-------|
| `mlxcel_version` | `bench_decode.sh`, `bench_embeddings.py`, `bench_imagegen.py` | this repository's crate version, from `Cargo.toml` |
| `mlxcel_commit` | the same three | the 8-character source revision measured, `-dirty` when tracked files were modified |
| `mlx_commit` | the same three | the 8-character pinned MLX C++ revision the binary links |
| `mlx_version` | historical CSVs only | the MLX library version, back when the column was hardcoded to it |
| `baseline_version` | `bench_mlxlm.py` | the Python baseline, as `mlx-lm-<v>` or `mlx-vlm-<v>`; on a ROCm host `+mlx-<v>` follows, since MLX there is a source build whose version carries its commit |
| `mlx_rocm_overlay_commit` | `bench_decode.sh`, ROCm rows only | the 8-character source commit of the MLX ROCm overlay (`src/lib/mlxcelverse/overlays/rocm/UPSTREAM`); `mlx_commit` stays the upstream pin |
| `hip_version` | `bench_decode.sh`, ROCm rows only | the HIP runtime version from `hipconfig --version`; the ROCm release is in the `hardware` string |
| `backend` | the same three | the versioned execution stack: `cuda-13.0` from `nvcc --version`, `rocm-<release>`, or `metal`. Set `MLXCEL_BENCH_BACKEND` to override it for a build the probe cannot name, such as `cuda-rust-0.1`, `vulkan-1.4` or `openxla-2026.11`. Added on 2026-11-04; earlier CSVs have no value |
| `decode_path` | `bench_decode.sh` | the decode loop the runner timed: `engine` (the batch-native engine's raw-completion client, the loop `mlxcel generate` and the server's B=1 row run, epic #2166 Phase 6) on every row since #2176; empty on earlier rows, which timed the retired `CxxGenerator` |

Do not drop these when transcribing the speculative or batched-serving tables by
hand.

Each column answers a question the others cannot. `mlxcel_version` reads
`Cargo.toml`, which does not move between releases, so every sweep taken across a
development cycle records the same value however far `main` has travelled;
`mlxcel_commit` is what dates it. An MLX pin bump changes kernels without moving
either, so `mlx_commit` is what catches that. Before attributing a cross-hardware
gap to hardware, check that the hosts agree on all three; when they do not, say
so where the table is published.

Historical CSVs predating the split keep whichever name matches what they
actually hold: 88 carry `mlxcel_version`, 15 pre-2026-06-12 files carry a real
`mlx_version` (the column was hardcoded to the MLX release then), and 26 Python
baseline files carry `baseline_version`.

## Comparing two CSVs

Do not write the join by hand. `scripts/compare_bench_csv.py` holds the preconditions that a comparison has to satisfy, and it refuses rather than returning a number when one fails.

```bash
# the runtime against its own earlier sweep
scripts/compare_bench_csv.py --before benchmarks/metal_m5max_vlm_2026-09-06.csv \
    --after benchmarks/metal_m5max_vlm_2026-09-09.csv --allow-commit-change

# the runtime against a reference, which has to be the same host and day
scripts/compare_bench_csv.py --before benchmarks/pylm_m5max_vlm_2026-09-09.csv \
    --after benchmarks/metal_m5max_vlm_2026-09-09.csv --reference
```

It refuses a VLM row paired with a text one, refuses two different `mlxcel_commit` values unless the version change is what you are measuring, refuses a reference measured more than a day apart, drops pairs whose `prompt_tokens` disagree by more than 10%, and excludes embedders and rerankers from a generation roster. Names resolve through `docs/model-catalog.tsv`, whose `aliases` column is `;`-separated. It also warns when a baseline row has been superseded by a newer reading in another CSV for the same host and harness, which is the case that reads as a change and is not one.

Every drop is reported with its reason. A pair count alone hides what it left out.

The tool exists because six published figures from the 2026-09 campaign were wrong in exactly these ways, and each comparison had been written separately with a different subset of the checks. Replaying them against the tool: the 0.35x cross-host deficit and the 298% margin both refuse outright, the 61% parity figure exits non-zero on the harness mismatch, and the pair count disagreement between two hosts resolves because the roster policy is in one place. The corrected margins reproduce, 105% on M5 Max and 108% on M1 Ultra.

## Serving claims in CUDA performance PRs (issue #3663)

A CUDA performance PR that claims a serving change reports it with `scripts/bench/serving_compare.py`, not a hand-run client. The script starts each engine's server (mlxcel-server, and on hosts that have them vLLM and SGLang), measures every cell with the same `vllm bench serve` client (OpenAI chat endpoint, random dataset, `--ignore-eos`, one warmup, 16 prompts at c=1 and `4 * c` otherwise, one seed for every engine), and prints the comparison table in the layout the CUDA serving epic (#3671) uses. It keeps the raw client JSON under `bench_results/serving/<UTC timestamp>/` and appends one row per cell to `docs/benchmark_results/serving_compare.csv`. A cell with a failed request, an early EOS, or (for mlxcel) no decode steps in `/metrics` prints `NOT COMPARABLE` and writes no row.

```bash
# mlxcel only, before and after a change, on a host without vLLM or SGLang servers
gpu-lock run --tag serving-compare -- python3 scripts/bench/serving_compare.py \
    --engine mlxcel --model models/gemma-4-31b-it-nvfp4 --concurrency 1,8,32 --shapes 512x128

# all three engines, the epic's reference comparison
gpu-lock run --tag serving-compare -- python3 scripts/bench/serving_compare.py \
    --engine mlxcel --engine vllm --engine sglang \
    --model nvidia/Gemma-4-31B-IT-NVFP4 --concurrency 1,8,32 --shapes 512x128
```

The client install, server command templates, `--external` for a server started under a profiler, outputs and guard rules are in [`scripts/bench/serving_compare.md`](../scripts/bench/serving_compare.md). Single runs on GB10 are noisy, so a before/after claim still needs repeats and paired deltas as described above.

## Suggested benchmark commands

The repository contains benchmark helper scripts under `scripts/`. The exact
arguments may evolve, so inspect each script before publishing results.

The commands below are the ones the 2026-09-03/04 M5 Max campaign actually ran,
so they reproduce on another host as written. `bench_decode.sh` takes the model
path as a POSITIONAL argument and auto-names its CSV from the detected hardware
and date; it has no `-m` and no `--runs`.

```bash
# Single-model decode benchmark. Writes
# benchmarks/{backend}_{hw}_{date}_single_{model}.csv
./scripts/bench_decode.sh --cooldown 30 --big-cooldown 30 models/<checkpoint>

# Full text suite. Writes benchmarks/{backend}_{hw}_{date}.csv
./scripts/bench_decode.sh all --cooldown 30 --big-cooldown 30

# Full VLM suite. Writes benchmarks/{backend}_{hw}_vlm_{date}.csv
./scripts/bench_decode.sh all --vlm --cooldown 30 --big-cooldown 30

# Cap the weight budget so checkpoints that cannot fit are classified
# SKIP:oom_estimate up front instead of being launched and recorded as
# FAIL:bench. The factor is (0.85 * system_memory) / desired_budget; on a
# 128 GB host 1.209 yields a ~90 GB budget.
BENCH_MEM_OVERHEAD_FACTOR=1.209 ./scripts/bench_decode.sh all --cooldown 30 --big-cooldown 30

# Paired A/B of two builds of the OpenXLA / IREE backend on one HAL device.
# The two arms run interleaved, medians are reported with the number of rounds
# the new arm won, and the greedy text has to match. --old takes a git ref
# (built in a temporary worktree) or a path to an already-built binary; --new
# defaults to the working tree. Three cases are refused rather than measured:
# two arms holding the same bytes, a zero prefill window (whole-run accounting,
# #3042), and differing text. `--help` lists the device, capacity and quant
# flags. The script applies the matching setup-*.sh env when it is not exported.
# A ref arm builds in its own temporary worktree of about 2 GB; the script
# removes those worktrees on every exit path, including an interrupt, and says
# which ones it removed. --keep-worktrees leaves them for inspection. The
# summary line reports the median over every round it measured and refuses to
# print one when a round is missing.
./scripts/xla/ab_decode_pair.sh --model models/llama-3.2-1b-instruct-4bit \
    --device hip --old origin/main --tokens 128 --rounds 6

# Speculative / MTP sweep. Prints a Markdown table on stdout and writes no CSV;
# transcribe it into benchmarks/{backend}_{hw}_spec_{date}.csv.
./target/release/speculative_bench --sweep --max-tokens 128

# Prompt lookup (`generate --prompt-lookup`): plain decoding against both
# drafting policies, arms interleaved per repetition, plus the verify-width
# cost the policies are built on. Method and GB10 results:
# docs/benchmark_results/versions/v0.8.0.md#prompt-lookup-governor-gb10-2026-10-02.
# Restore the historical driver and its prompt fixtures into a temporary tree.
REPRO=$(mktemp -d)
git archive 2dc8ed47b30dc204d892328098e8cc34ec02ddc1 \
    docs/benchmark_results/data/prompt-lookup-governor-gb10-2026-10-02/harness \
    | tar -x -C "$REPRO"
mkdir -p bench-results
CASES=qwen3-8b-4bit:edit_json:400,qwen3-8b-4bit:story:800 REPS=3 BENCH_OUT=bench-results/prompt-lookup \
    python3 "$REPRO/docs/benchmark_results/data/prompt-lookup-governor-gb10-2026-10-02/harness/ab.py"
cargo run --release --features cuda --example verify_width_cost -- models/mlx/qwen3-8b-4bit

# Batched serving ladder, against a server started with
# --parallel 4 --max-batch-prefill 4. Writes no CSV; transcribe into
# benchmarks/{backend}_{hw}_batch_{date}.csv.
# --metrics also prints, per level, the batch scheduler's decode steps, mean
# batch occupancy, interleaved prefill chunks and mixed steps, and the mean
# decode step ms from /metrics (issue #2156).
python3 scripts/bench_serving_concurrency.py --port <port> \
    --concurrency 1,2,4 --prompt-tokens 512 --max-tokens 128 --metrics

# CUDA graphs per decode step, and the kernels held by the graphs that were
# cut short, from an nsys trace taken with --cuda-graph-trace=node (issue
# #3387). The script's docstring has the collection commands. Method and GB10
# results: docs/benchmark_results/cuda-graph-commit-audit-gb10-2026-11-27.md.
scripts/nsys_cuda_graph_launches.py trace.sqlite

# Embedding and rerank ladder. One server per checkpoint; writes its own CSV.
python3 scripts/bench_embeddings.py --bin target/release/mlxcel-server \
    --out benchmarks/{backend}_{hw}_embeddings_{date}.csv --repeats 5 --port 18091

# Image generation and edit ladder. One image-only server per checkpoint;
# writes its own CSV. Add --task edit --image <reference> for the edit route.
python3 scripts/bench_imagegen.py --bin target/release/mlxcel-server \
    --out benchmarks/{backend}_{hw}_imagegen_{date}.csv --repeats 3 --port 18092

# Continuous-batching sweep over every model dir. Takes ONE positional
# argument, the output log path, and no flags.
./scripts/bench_all_models.sh <output_file>

# Single-stream (B=1) decode, CLI path (the engine's raw-completion client) next to the server path
# (the BatchScheduler, driven in-process), at a 256- and an 8192-token prompt.
# One pass is a functional check; for numbers use the interleaved rounds with a
# null arm. ADR 0007 lists the baseline and A/B commands it is decided by.
make bench-engine MODEL=models/mlx/qwen3-1.7b-4bit
scripts/engine_bench_rounds.py --model models/mlx/qwen3-1.7b-4bit --rounds 5 \
    --null-every-arm --arm cli="--path cli" --arm server="--path server" \
    --out baseline-qwen.jsonl
# Each benchmark process is killed after --run-timeout seconds (default 3600,
# 0 disables). Arm names ending in -null are reserved for the generated null
# arms and are rejected.

# CLI vs server token parity (first divergent token per pair), same prompt and
# SamplingConfig, B=1 dense and paged, MLXCEL_SDPA_DETERMINISTIC=1. The prompt
# must render to at least two tokens (one with --no-prompt-cache-case); an
# empty or one-token prompt is rejected before any model loads.
make engine-parity MODEL=models/mlx/qwen3-1.7b-4bit

# Sampling step, no model attached. Gumbel-max (#900) covers the no-filter
# path; the rejection kernel (#901) covers top-k / top-p / min-p.
cargo run --release --features metal,accelerate --example gumbel_sampling_microbench
cargo run --release --features metal,accelerate --example rejection_sampling_microbench
```

Both sampling harnesses print, before the table, the dispatch outcome each arm
recorded, from the same record `mlxcel-server` announces at INFO. Read those
lines before you read the numbers. Issue #899 shipped a production benchmark
that compared the fallback against itself across a full sweep and returned a
clean-looking null result, because nothing said which path had run; a sampling
sweep whose two arms report the same path is measuring nothing.

### ROCm hosts (issue #1810)

On Linux, when `nvidia-smi` finds no GPU, `bench_decode.sh` spends a one-token
`mlxcel generate` run on the smallest checkpoint (or the named one) and reads the
backend, `gfx` target, device name and device memory from the lines `generate`
prints, with `rocminfo` as the fallback. A ROCm run is then written as
`benchmarks/rocm_<hw>_<date>.csv`, where `<hw>` is `strixhalo-gfx1151` on the
Radeon 8060S host and `amd-<gfx>` elsewhere, and the 85% memory guard is taken
against device memory: on the UMA carve-out the GPU has 96 GiB while the host
sees about 31 GiB. `bench_mlxlm.py` tags the host the same way, so the pair
compares with `compare_bench_csv.py --reference`. MLX has no ROCm wheel, so the
Python baseline needs a source build of MLX with the ROCm backend: point
`MLXLM_PYTHON` at its interpreter. Stop other GPU tenants first; the published
gfx1151 baseline records how it checked
([rocm-baseline-gfx1151-2026-09-30.md](benchmark_results/versions/v0.8.0.md#rocm-baseline-gfx1151-2026-09-30)).

```bash
MODELS_DIR=models/mlx ./scripts/bench_decode.sh all --cooldown 30 --big-cooldown 30
MLXLM_PYTHON=<mlx-rocm-venv>/bin/python LD_LIBRARY_PATH=/opt/rocm/lib \
    MODELS_DIR=models/mlx ./scripts/bench_mlxlm.py all --cooldown 30 --big-cooldown 60 --big-threshold-gb 10
```

`bench_mlxlm.py`'s `--big-cooldown` replaces the normal cooldown after a big
model where `bench_decode.sh` adds it, so 60 there matches 30 + 30 here.

`bench_decode.sh --temperature T [--top-p P]` measures sampled decode, which is where the fused samplers run (greedy never dispatches them); the CSV has no sampling column, so the auto-generated filename gains `_t<T>` and `_p<P>`.

`scripts/rocm_gpu_guard.sh -- <command>` is that check as a script: it waits
for 90 s with `/sys/class/kfd/kfd/proc` empty and no compiler process, runs the
command under a 1 Hz monitor, reruns it if any sample shows another GPU process
or a compiler, and appends every sample to `--log`, which is the evidence a
published page cites.

Guards on one host take turns: each holds an `flock` on `ROCM_GPU_GUARD_LOCK` (default `/tmp/mlxcel-rocm-gpu-guard.lock`) from before its first idle wait until it exits, so two guards started together run one after the other instead of rejecting each other's command as contention (issue #2146), and parallel jobs no longer need different `--idle-secs` values. Any user's guard can share the lock file: it is created world-writable if missing and opened read-only. `--max-wait` is one budget for the lock wait and the idle waits together, counted from guard start without the time the command runs; a guard that runs out of it while waiting for the lock exits 75 without running the command. The command runs without the lock descriptor and with `ROCM_GPU_GUARD_LOCK_HELD` set, so a guard nested inside it (one whose ancestor is that guard) skips the lock rather than deadlocking; guards nested in the same outer guard are not serialized among themselves, and nesting through `sudo` needs `--preserve-env=ROCM_GPU_GUARD_LOCK_HELD`. The guard needs `flock` (util-linux) and exits 2 without it. Any local user can open the default lock file and so hold it, or pre-create it unreadable; on a host shared with untrusted users, point `ROCM_GPU_GUARD_LOCK` at a path only the benchmarking users can reach.

#### Sessions on a shared host (issue #2244)

A guard takes the lock for one command, so a gate or a measurement that guards each run separately queues again for every run, and other units' compiles and test runs fill the gaps between them. Hold the lock once for the whole session instead: `scripts/rocm_gpu_guard.sh --hold [--max-wait SECS] -- COMMAND` takes the lock through the same wait (exit 75 when `--max-wait` runs out), does no idle wait and no monitoring, exports `ROCM_GPU_GUARD_LOCK_HELD`, runs COMMAND in the foreground, exits with its status and releases the lock on exit, INT and TERM. Guards started inside COMMAND skip the lock but keep their idle wait and monitor, so each run is still checked. `--idle-secs`, `--max-attempts` and `--log` are rejected with `--hold` (exit 2); under an outer guard `--hold` just runs COMMAND.

- Build first, without the lock: a hold taken before a compile makes everyone else wait through it, and the compiler would also keep the inner guards from finding an idle window.
- Gate: `make verify-rocm-held` builds the test, release and clippy artifacts unlocked, then runs `make verify-rocm` under one `--hold`, so its rebuilds are cache hits. Do not run a bare `make verify-rocm` on a shared host: it runs GPU tests with no lock and invalidates other guards' idle windows (#2192's parity guard was rejected 28 times that way).
- Measurement: wrap the whole session in one hold and keep a guard on each run inside it, for example `scripts/rocm_gpu_guard.sh --hold -- bash -c 'for i in 1 2 3; do scripts/rocm_gpu_guard.sh --log run$i.log -- ./scripts/bench_decode.sh ...; done'`.
- `scripts/rocm_gpu_guard.sh --status` prints whether the lock is held and by whom, read from `ROCM_GPU_GUARD_LOCK.holder` (pid, start time, mode, command line), which every holder writes after it takes the lock and removes on exit; a file naming a pid that is gone is reported as stale. Exit 0 when the lock is free, 1 when it is held. A lock taken by plain `flock` has no holder file.

The lock is not a queue: `flock` does not serve waiters in order. If `--hold` sessions still starve, file a FIFO ticket queue with the measurements.

### ROCm per-kernel decode profile (issue #2061)

`scripts/rocm_decode_profile.sh` answers where ROCm decode time goes, per
kernel. For each model it takes one plain `mlxcel-bench-decode` run and one
under `rocprofv3 --kernel-trace --hip-graph-trace --stats -f csv`, both at the
default pp512/tg128 shape and both through `rocm_gpu_guard.sh`. The bench runs
with `MLXCEL_BENCH_PHASE_MARKS=1`, which prints the host-clock time of its
warmup, measured prefill, measured decode and end
(`src/bin/bench_decode/phase_marks.rs`), and
`scripts/rocm_decode_profile.py` keeps the dispatches that start inside the
measured decode. From those it writes a per-kernel table
(`<run>_decode_kernels.csv`: calls, GPU time, share of decode GPU time, kernel
class, #1814 port unit) and a summary (`<run>_summary.json`: decode GPU time and
host gap per token, profiler overhead, share per port unit), next to
rocprofv3's own whole-process `<run>_kernel_stats.csv`.

```bash
cargo build --release --features rocm --bin mlxcel-bench-decode
scripts/rocm_decode_profile.sh models/mlx/Meta-Llama-3.1-8B-Instruct-4bit models/mlx/Qwen3-30B-A3B-4bit
scripts/rocm_decode_profile.sh --temperature 0.7 --top-p 0.95 --no-plain models/mlx/Meta-Llama-3.1-8B-Instruct-4bit
python3 scripts/rocm_decode_profile.py report benchmarks/rocm_profiles/gfx1151_<commit>
```

Results go to `benchmarks/rocm_profiles/gfx1151_<commit>/`; the full traces go
to a temporary directory (`--trace-dir` to keep them) because they run to
hundreds of MB. Read shares rather than absolute times from the profiled run:
the tracer slows decode, and the summary records by how much against the plain
run. `--temperature` and `--top-p` exist so a profile can see the sampler; the
greedy default never dispatches it.

A port unit's share of decode GPU time implies a speedup ceiling of
`1 / (1 - share)` (`ceiling_gpu_share` in the summary), but that share ignores
the host launch gaps between dispatches, so it underrates a port that replaces
many small dispatches with one kernel (issue #2148). The summary therefore also
charges each idle stretch of the decode window to the dispatch that ends it
(`scripts/rocm_decode_gaps.py`): per role `role_host_gap_ms_per_token`, and per
port unit its host gap per token and per dispatch, its share of decode wall
time (kernels plus the gaps in front of them) and `ceiling_wall`, the speedup
bound that share implies. With a plain run the gaps are scaled to the plain
run's host gap (the tracer inflates host gaps, not kernel time) and divided by
its wall time per token: `plain_ceiling_wall_est`. That is the bound to compare
a port's measured speedup against; `report` prints it beside the GPU-share
ceiling. The same fields exist for the roles reached with shipped defaults
(`reached_default_*`). The published profile and how each kernel
name was attributed to a port unit are in
[rocm-decode-profile-gfx1151-2026-09-30.md](benchmark_results/versions/v0.8.0.md#rocm-decode-profile-gfx1151-2026-09-30).

### An op-level number is not a decode number (issue #901)

`examples/rejection_sampling_microbench.rs` reports two speedups per row, and
the second one is the one to read.

`iso_x` is the classic op-level measurement: build, `eval`, `synchronize`, once
per iteration. `pipe_x` reproduces what a decode loop does, which is a software
pipeline: build the next forward and the next sample, `async_eval` both, then
read the PREVIOUS step's token, with one synchronize at the end of the run.

The two disagree whenever the operation under test forces a synchronization on
its caller, because `iso` has already paid for a sync at every iteration and is
structurally blind to one more. The first cut of #901 read a device flag back to
host inside the sampler; `iso` scored it 1.14x to 1.17x faster at vocab 152064
while end-to-end decode on Qwen3-0.6B measured 1.7x SLOWER. A large `iso_x` with
a poor `pipe_x` means the operation is synchronizing.

The general rule this leaves behind: an op-level harness measures an operation
in isolation, and "in isolation" silently includes "with the caller's pipeline
already drained". Any operation that touches host memory, reads a flag, or
branches on device state needs a pipelined arm before its number means
anything. `the_production_sampling_call_never_synchronizes` in
`src/lib/mlxcel-core/src/sampling_rejection_tests.rs` is the cheaper form of the
same check: it enqueues a large chain of matmuls and asserts the sampler returns
before that chain drains, so a regression fails a test rather than a benchmark.

### Checkpoint dedup in `bench_decode.sh all` (issue #1615)

`all` mode enumerates `"$MODELS_DIR"/*/`, and one checkpoint routinely sits
under more than one directory name: an alias from a re-download, or a symlink
into a shared model store. Without dedup, each alias is loaded, prefilled,
decoded, and cooled down separately, and lands in the CSV as a distinct row.
On the M1 Ultra host this repository is developed against, `models/mlx` holds
15 duplicate groups covering 16 redundant directories and 124.5 GB of
redundant weights, and the duplication was present in every committed sweep
back to `metal_m5max_2026-04-04.csv`. Three of the groups reached
`docs/benchmark_results/model_tests_m1ultra.md` and
`docs/benchmark_results/model_tests_m5max.md` as separate table rows.

`all` mode now dedups by checkpoint identity before the first model runs. The
identity key is `sha256(config.json)` plus the sorted `(basename, byte size)`
list of every `*.safetensors` shard: one small file read plus a `stat` per
shard, no weight hashing. This deliberately does not collapse checkpoints
that differ only in quantization or weight dtype, since their `config.json`
differs in the `quantization` block; `bitnet-b1.58-2b-4t` and
`bitnet-b1.58-2b-4t-4bit` hash to different keys on this host. A directory
that resolves (via `realpath`, falling back to `cd && pwd -P`) to the same
physical path as another candidate is also collapsed, so a symlink into a
shared model store never doubles a row, independent of the content key. A
directory with no `config.json` is never grouped by content and is always
measured, exactly as it was before this dedup pass existed.

Within a duplicate group the survivor is the first directory the sweep's own
enumeration order reaches. That order is the glob over paths carrying a
trailing slash, so where one name is a prefix of another the longer name wins:
`pixtral-12b-4bit` survives over `pixtral-12b`, and `qwen2.5-7b-4bit` over both
`qwen2.5-7b` and `qwen2.5-7b-instruct-4bit`. This is deterministic and stable,
and it happens to keep the names the published comparison tables already use.
Every other member is skipped and recorded as its
own CSV row with the trailing status `SKIP:duplicate_of=<survivor-name>`, so
the row count for an `all` sweep still equals the directory count and the
alias set stays visible in the CSV rather than silently disappearing. The
collapsed groups are also printed to stderr once, before the first model is
measured. `--no-dedup` restores the pre-#1615 behavior exactly: every
directory is measured, no alias rows are emitted, and nothing is printed
before the sweep starts. Single-model mode (`bench_decode.sh models/<name>`)
never dedups; an explicit path always measures exactly the directory named.

## Fused decode kernels: the measure-then-keep gate (issue #905)

The two fused decode kernels from issue #905, residual-add + RMSNorm and q/k
RoPE + KV-append layout, land under a measure-then-keep policy: each keeps its
wiring only if it beats the graph it replaced at op level on the adopting
backend and does not lose on the other. `examples/fused_norm_rope_microbench.rs`
produces that evidence. It loads no model, sweeps hidden sizes 2048 / 4096 /
8192 against batch 1 / 4 / 8, and prints both a human-readable table and a CSV
block.

```bash
caffeinate -i cargo run --release --features metal,accelerate \
    --example fused_norm_rope_microbench

caffeinate -i cargo run --release --features cuda \
    --example fused_norm_rope_microbench
```

A speedup below 1.00 for either op is the signal to flip
`FUSED_ADD_RMSNORM_DEFAULT` or `FUSED_ROPE_APPEND_DEFAULT` in
`src/lib/mlxcel-core/src/layers.rs`, which leaves the kernel available and
opt-in through `MLXCEL_FUSED_ADD_RMSNORM=1` / `MLXCEL_FUSED_ROPE_APPEND=1`
instead of removing it. Both constants are `cfg!(feature = "rocm")`: off on
Metal and CUDA builds, on in a ROCm build (#2145).

On CUDA the norm fusion stays off after an end-to-end measurement on GB10
(#3586): six checkpoints that reach a fused caller, CUDA graphs on, CLI B=1 and
server B=1 and B=4 at 128 and 2048 prompt tokens. Greedy output was
token-identical in all 36 cells. B=1 decode was 0.13 to 0.64 % slower with the
fusion in 10 cells of the first five rounds, slower in at least four of the
five rounds and above the null spread (4 cells of Qwen2.5 7B and Llama 3.1 8B
4-bit stayed reproducible after three more), MLX peak memory was 2.8 to 58 MiB
(0.02 to 0.63 %) higher in 19 cells of five models, and TTFT and prefill did not
change beyond the noise. The maintainer kept the fusion opt-in
([results](benchmark_results/cuda-fused-norm-default-gb10-2026-11-30/README.md)).

The op-level number is a lower bound on the end-to-end effect. Both fusions also
remove a full-width intermediate from the MLX graph per call, which shows up as
allocator and dependency-tracking pressure rather than as kernel time, so the
end-to-end decode sweep (one dense model and one MoE model, batch 1 and 4, with
each kill switch flipped for the A/B) is the deciding measurement. Record both
in `docs/benchmark_results/fused-norm-rope-<hw>-<date>.md`.

## Fused tanh-GELU f32: the same measure-then-keep gate

The fused `gelu_tanh_f32` kernel (Metal port #2857, CUDA port #2780) lands under
the same policy: it keeps its wiring only if it beats the graph it replaced at
op level. `examples/fused_gelu_tanh_microbench.rs` produces that evidence. It
loads no model and times the eager chain, the `compile_shapeless` chain and the
fused kernel on the three shapes the tanh-switched encoders feed.

```bash
caffeinate -i cargo run --release --features metal,accelerate \
    --example fused_gelu_tanh_microbench
# CUDA host: quiet GPU, PTX cache warm (the first call compiles the kernel)
cargo run --release --features cuda --example fused_gelu_tanh_microbench
```

On CUDA the op-level figure is not the whole claim: #2780 was filed because the
`compile_shapeless` chain ran as more than one kernel there, so the issue's
acceptance is the end-to-end image prefill of the tanh-switched families against
their erf arm, within the null floor, measured as in the
[GELU erf-vs-tanh record](benchmark_results/versions/v0.8.0.md#gelu-erf-vs-tanh-2026-10-23).
The GB10 measurement is
[fused-gelu-tanh-f32-cuda-gb10-2026-11-11](benchmark_results/fused-gelu-tanh-f32-cuda-gb10-2026-11-11.md).

The harness interleaves its trials and reports the per-arm minimum, because
background load only ever adds time and a single non-interleaved pass on a
loaded host inverted the ordering. It prints why and exits when
`fused_gelu_tanh_f32_available()` is false, which is the case with
`MLXCEL_DEVICE=cpu`. Record the result in
`docs/benchmark_results/fused-gelu-tanh-f32-<hw>-<date>.md`.

## Comparing implementations behind one fused kernel (issue #2834)

The cuda-oxide experiment put a second implementation behind `fused_add_rms_norm` (#2833), selected by process environment. Comparing it with the existing kernel needed three things the tools above do not give, and they are reusable for any A/B whose arms are environment switches:

- **The route has to be proven per run.** `mlxcel_core::fused_norm_route::fused_norm_route_snapshot()` returns the adapter's counters (`None` in a build without it). `examples/oxide_fused_norm_checkpoint_bench.rs` runs the same engine probes as `mlxcel-bench-engine`, plus a batch of concurrent requests on the in-process scheduler, and records the counters, MLX peak memory and the token ids of every pass; `--expect-route` turns a wrong route into a failed run. `examples/logit_trace` prints the route after a trace in such a build.
- **Arms that differ by environment.** `scripts/oxide_fused_norm_rounds.py run` rotates `graph`, `fused`, `oxide` and a `fused-null` arm as fresh processes under `gpu-lock`; `summarize` prints medians, per-round paired deltas and the null floor, and applies the 2 % rule frozen in the #2834 protocol.
- **Kernel time from one instrument.** `src/lib/mlxcel-core/examples/oxide_fused_norm_bench.rs` times the three implementations through MLX (`iso`, `pipe`, `cold`), and `spike/cuda-oxide-fused-norm/scripts/standalone-bench.sh` launches the same artifact with the driver API alone. Profile both with `nsys profile --trace=cuda` and read the kernel table with `scripts/nsys_kernel_table.py`. On GB10 kernels inside CUDA graphs are missing from that table, so the MLX capture needs `MLX_USE_CUDA_GRAPHS=0`; that is not the production mode, so take kernel durations from it and end-to-end numbers from a graphs-on run.

Protocol, commands and results: [cuda-oxide benchmark evidence](mlxcelverse/cuda-oxide-benchmark-evidence.md) and `docs/benchmark_results/cuda-oxide-fused-norm-gb10-2026-11-27/`.

## Warm vs cold last-level cache (issue #906)

An op-level microbenchmark that allocates its inputs once and reuses them on
every timed iteration measures a warm cache. After the first iteration the
working set is resident in the last-level cache (Apple's System Level Cache,
NVIDIA's L2), so the remaining iterations read at cache bandwidth. For a
bandwidth-bound kernel that is a different measurement from the one production
takes: the KV pool is far larger than any last-level cache and is touched once
per decode step, so the representative read comes from DRAM.

The gap matters most for exactly the kernels this epic touches. Paged KV
gather, paged decode attention, and rmsnorm are bandwidth-bound, so a warm-cache
number for them is an upper bound rather than an estimate. Compute-bound
kernels (large-M quantized GEMM) barely move between the two modes, which is
itself a useful signal: a kernel whose warm and cold numbers agree is not
limited by memory.

### How the harnesses do it

`mlxcel_core::bench_rotation` allocates several copies of the input and
advances one copy per timed iteration. The rotation count is
`ceil(2 * last_level_cache / per_iteration_read_bytes)`, clamped to 64, so the
whole rotation set exceeds the cache and a buffer has been evicted by the time
the rotation returns to it. The 2x headroom covers the cache being shared with
the rest of the system and with the kernel's own output traffic.

Cache sizing is an estimate by device family, because macOS exposes no SLC size
through `sysctl`: 8 MiB for a base M-series, 24 MiB for a Pro, 48 MiB for a
Max, 96 MiB for an Ultra (two dies, two SLCs). The estimates are biased high,
since over-estimating only costs memory for extra rotation buffers while
under-estimating silently reintroduces the warm-cache bias. Reading the CUDA L2
size needs `cudaDeviceProp::l2CacheSize` through an FFI helper that does not
exist yet, so on a CUDA host set `MLXCEL_BENCH_LLC_BYTES` to the device's real
L2 size. Set the same variable on Apple Silicon when the published SLC figure
for the specific chip is known.

Note that a large working set needs no rotation at all: once a single iteration
reads more than the last-level cache holds, the rotation count collapses to 1 and
the cold mode costs nothing. On an M1 Ultra (96 MiB SLC) that crossover lands at
batch 4 / context 16384. The two modes diverge at small batch and short context,
which is also where a warm measurement is most misleading.

### What it actually measured on Apple Silicon

Measured before assuming, because the size of the effect turned out to matter
less than its shape. On an M1 Ultra at batch 1 / context 4096 (rotation 12),
medians over five repetitions each:

| Path | Warm | Cold | Delta |
|---|---|---|---|
| `contig_sdpa` | 438.3 us | 433.7 us | -1.0% |
| `gatherA_sdpa` | 509.4 us | 535.0 us | +5.0% |

The median barely moves. What moves is the spread: warm `gatherA_sdpa` ranged
425.6 to 542.1 us (27%, including one 708 us first-iteration outlier), while cold
ranged 525.1 to 546.0 us (4.0%).

So on this part the case for cold mode is reproducibility, not a large correction
to the number. Unified memory with very high bandwidth blunts the cache cliff that
motivates the technique. Do not carry that conclusion to CUDA: a discrete GPU with
a private L2 behind PCIe has a much sharper cliff, and the same rotation there
should be expected to move the median considerably more. Full numbers and the
load conditions they were taken under are in
[autotuner-m1ultra-2026-07-30](benchmark_results/versions/v0.5.0.md#autotuner-m1ultra-2026-07-30).

### Running and recording

```bash
# Warm (historical default, unchanged).
caffeinate -i cargo run --release --features metal,accelerate \
    --example page_gather_microbench

# Cold last-level cache.
caffeinate -i cargo run --release --features metal,accelerate \
    --example page_gather_microbench -- --cold-l2
```

The harness prints `memory mode=...` in its header, `mode=` and `rotation=` per
config, and appends `mode` and `rotation` as the last two columns of its `CSV:`
rows. Every recorded result must state which mode produced it; a warm number
and a cold number for the same kernel are not comparable and must never appear
in the same column of a report.

`examples/qmm_gemv_microbench.rs` has carried its own ad-hoc version of this
since it landed (a fixed 128 MiB target, 2 to 12 weight copies round-robin).
`bench_rotation` is the generalization of that idea with the cache size
detected rather than assumed.

## Speculative decoding (MTP)

MTP speculative decoding pairs a decode target with a small assistant drafter
that proposes a block of tokens, which the target then verifies in a single
forward pass. At `temperature 0` the accelerated output is byte-identical to
classic decode **where the runtime exactness probe says it is**, so on a probe
that passes the only metric that moves is decode throughput; confirm correctness
by diffing the two completions. The probe is not a formality: whether a `T = K`
verify block is bit-equal to `K` single-token steps depends on which MLX kernel
each quantized projection dispatches to at `M = K` versus `M = 1`, which varies
by Apple GPU generation, quantization mode and block width. The Qwen 3.5 family
declines to classic decode when the probe fails (#1186), and since #1188 the
Gemma 4 arms run the same probe: on a failing probe the gate first retries with
`qmv_wide` disabled and keeps it off when that restores exactness (about 23% on
this family's verify forward), and declines otherwise. Gemma 4 rows measured
before that gate landed are the fast kernel, not the byte-identical one; the
row's record says which. One caveat the probe inherits: a passing probe is
measured evidence, not proof, and the M1 Ultra prose-prompt divergence recorded
on 2026-08-19 (three-host sweep) is the known case to re-test against it.

For each pairing, record both the baseline (no drafter) and the MTP run:

- decode tok/s for each, and the speedup ratio (MTP divided by baseline);
- mean acceptance length (accepted draft tokens per verify), read from the
  `MTP round-loop diagnostics` log line;
- the block size (`--draft-block-size`), and whether the singleton burst
  engaged or was declined.

Measure with the `speculative_bench` harness or the server:

```bash
# In-process harness: baseline vs MTP on the same target.
./target/release/speculative_bench --target <target_dir> --kind none --max-tokens 256
./target/release/speculative_bench --target <target_dir> --draft <drafter_dir> --kind mtp --max-tokens 256

# Server (production path): time a fixed temperature-0 completion with and
# without the drafter. The server logs decode tok/s and acceptance per request.
mlxcel serve -m <target> --draft-model <drafter> --draft-kind mtp
```

The offline `mlxcel generate` command also supports the MTP round-loop path (issue #166) for Gemma 4 text, VLM, and Unified targets. Pass `--draft-model <drafter>`, with `--draft-kind mtp` when the drafter's `model_type` does not say; a drafter with no offline round loop on the target is refused before it loads.

Parity: at `temperature 0` with no repetition, frequency, presence, or DRY penalties, the offline MTP output matches the non-speculative path within the documented f16 / #203 batched-kernel jitter class (on some hardware, notably M1 Ultra, near-tie token choices can differ). When any sampling penalty is active, only the first bonus token samples from the penalized distribution; subsequent tokens in each verify window are accepted or rejected greedily, so non-greedy or penalized requests are not byte-identical to the non-speculative path. This matches the known limitation of the server burst path.

### Judging a change that moves the numbers

Byte-identity answers one question well and nothing else: is this arithmetic
path bit-equal to its reference. Once the answer is no, and on Apple GPU
generation 15 and newer it is no for reasons the caller did not choose, the
tool is spent. Perplexity answers a different question, whether a model's
predictive distribution got worse on a corpus, and a kernel reordering can
leave it unmoved while flipping percents of the greedy tokens a user sees.

`examples/logit_trace` covers the gap. It is teacher-forced, so both arms are
scored over the same token stream and no comparison is lost to divergence; a
free-running comparison collapses at the first flipped token, and on a real
pairing that left 16 comparable positions out of 250. Each configuration
writes its own trace, which is what lets process-global switches like
`MLXCEL_QMV_WIDE` be compared at all, and
`scripts/compare_logit_traces.py` reads two traces.

For FP4 work, use the [independent arithmetic oracle, actual-execution trace and fixed paired-run recipe](fp4-execution.md#repeatable-correctness-and-quality-evidence). A requested mode or matching automatic/forced output is not proof that a W4A4 kernel ran.

The [GB10 FP4 tuning measurements](benchmark_results/fp4-tuning-gb10-2026-12-30/README.md)
pair retained-KV quality checks with separate streaming server timings. They
include rejected configurations, allocator peaks and the host's clock conditions.
When reproducing the results, record any stability cap, its activation state and
the observed clocks during the run. An advertised maximum does not establish
the operating frequency.

For native batched decode, set `MLXCEL_TRACE_BATCH_ROWS=N`. The harness assigns fresh sequence ids, prefills N independent corpus rows with distinct context lengths, advances every traced position through a width-one `forward_batched_with_ids` call, and emits only row zero. This makes `N=1` and `N=4` directly comparable while exercising the serving decode shape. Combined with `MLXCEL_TRACE_IMAGE`, row zero runs the actual image embedding prefill (including its MRoPE delta) and the remaining rows use text-only prefixes, covering the mixed Qwen-VL serving shape.

Set `MLXCEL_TRACE_MLA_STATS=1` to print the `mlxcel_core::mla::stats` dispatch counters to stderr after the trace (`# mla_paths path=count ...`). A trace whose arm claims the absorbed MLA path must show a nonzero `absorbed_fused`, `absorbed_composed` or `absorbed_prefill`; the same rule as the benchmark harness's `paths=` field. With a nonzero `PREFILL`, `CHUNK_TOKENS` is the traced forward width, so `CHUNK_TOKENS=4 PREFILL=1024` is the speculative-verify shape and `CHUNK_TOKENS=16 PREFILL=1024` is a wider verify block. Each chunk's stderr line reports the traced forward's wall time separately from the context pass, which turns the same run into a multi-token continuation measurement.

For tensor-parallel decode, also set `MLXCEL_TRACE_TP_SIZE=N`. The harness then uses the production TP loader for both the B=1 and B=4 arms, rather than tracing a single-device model with only the batch width changed. The TP selector supports the standard text arm and cannot be combined with `MLXCEL_TRACE_LORA`.

```bash
MLXCEL_TRACE_TP_SIZE=2 MLXCEL_TRACE_BATCH_ROWS=1 ./target/release/examples/logit_trace MODEL CORPUS.txt 64 4 8 512 > tp2-b1.tsv
MLXCEL_TRACE_TP_SIZE=2 MLXCEL_TRACE_BATCH_ROWS=4 ./target/release/examples/logit_trace MODEL CORPUS.txt 64 4 8 512 > tp2-b4.tsv
python3 scripts/compare_logit_traces.py tp2-b1.tsv tp2-b4.tsv

# Omit MLXCEL_TRACE_TP_SIZE to keep the existing single-device trace.
MLXCEL_TRACE_BATCH_ROWS=1 ./target/release/examples/logit_trace MODEL CORPUS.txt 64 4 8 512 > b1.tsv
MLXCEL_TRACE_BATCH_ROWS=4 ./target/release/examples/logit_trace MODEL CORPUS.txt 64 4 8 512 > b4.tsv
python3 scripts/compare_logit_traces.py b1.tsv b4.tsv
```

```bash
cargo build --release --features metal,accelerate --example logit_trace
./target/release/examples/logit_trace  MODEL CORPUS.txt 5 60 8 512 > a.tsv
MLXCEL_QMV_WIDE=0 \
./target/release/examples/logit_trace  MODEL CORPUS.txt 5 60 8 512 > b.tsv
python3 scripts/compare_logit_traces.py b.tsv a.tsv
```

Two traces that differ do not say which arm is more accurate. For an unquantized bf16 or f16 checkpoint, `scripts/make_f32_reference.py` writes an f32 copy to use as the reference for both arms. Keep the copy outside `models/`, so that sweeps do not pick it up. It takes up to twice the space of the original, and running the script again recreates it.

```bash
python3 scripts/make_f32_reference.py MODEL /tmp/model-f32
./target/release/examples/logit_trace  /tmp/model-f32 CORPUS.txt 32 32 8 300 > f32.tsv
./target/release/examples/logit_trace  MODEL CORPUS.txt 32 32 8 300 > a.tsv
python3 scripts/compare_logit_traces.py f32.tsv a.tsv
```

Gemma 4 verify changes need the actual MTP path. Set `MLXCEL_TRACE_GEMMA4=chain|block|verify`: `chain` runs each traced token as an M=1 decode; `block` reproduces the ordinary block arithmetic; `verify` enables the MTP verification corrections. Both block arms prefill through the real target adapter, including its rotating-cache buffer. `MLXCEL_TRACE_START_TOKEN` starts the measured continuation after a fixed corpus context. `MLXCEL_TRACE_CONTIGUOUS=1` prefills once and advances the same forced token stream across chunks, exercising buffered full-accept progression as context grows (rejection/rollback is covered by generation tests); with a Gemma 4 mode it requires a nonzero start/prefill.

Without a Gemma 4 mode, `MLXCEL_TRACE_CONTIGUOUS=1` with `PREFILL` and the start token at 0 feeds one stream through one cache, `CHUNK_TOKENS` tokens per forward, and writes every row under its stream position. Traces of one corpus at different widths are then comparable row by row, which shows whether a model's cache depends on how its tokens are batched (DeepSeek-V4's compressor did, #4601). The comparison needs equal position counts, so drop the reference rows the narrower trace does not have.

```bash
# 2048 tokens in one forward, and one token at a time.
MLXCEL_TRACE_CONTIGUOUS=1 ./target/release/examples/logit_trace MODEL CORPUS.txt 2048 1 8 0 > full.tsv
MLXCEL_TRACE_CONTIGUOUS=1 ./target/release/examples/logit_trace MODEL CORPUS.txt 1 2048 8 0 > step.tsv
python3 scripts/compare_logit_traces.py full.tsv step.tsv
```

```bash
# Same 256 teacher-forced tokens in all arms, behind 1536 tokens of context.
cargo build --profile test-fast --features metal,accelerate --example logit_trace
for arm in chain block verify; do
  MLXCEL_QMV_WIDE=0 MLXCEL_TRACE_GEMMA4="$arm" \
  MLXCEL_TRACE_START_TOKEN=1536 MLXCEL_TRACE_CONTIGUOUS=1 \
  ./target/test-fast/examples/logit_trace MODEL docs/architecture.md 4 64 8 1536 > "$arm.tsv"
done
python3 scripts/compare_logit_traces.py chain.tsv block.tsv --decided 2
python3 scripts/compare_logit_traces.py chain.tsv verify.tsv --decided 2
```

Vision-tower changes need image-conditioned text, since nothing else moves. `MLXCEL_TRACE_IMAGE=PATH` renders the checkpoint's chat template around one image and `MLXCEL_TRACE_IMAGE_PROMPT` (default `Describe the image.`), prepares the prompt through the same `prepare_vlm_embeddings` path `mlxcel generate` uses, and teacher-forces the first `CHUNK_TOKENS` tokens of the text file as the reply, written as chunk 0. `scripts/mlx_vlm_image_logit_trace.py` scores the same target tokens with mlx-vlm for a reference arm (`--float32` dequantizes and runs in float32, the practical mode on a CPU-only `mlx`); its `# prompt_tokens` and `# prompt_ids` lines should match the mlxcel trace's, or the two processors disagree before the tower runs. Where they disagree on purpose (the families below), `--mlxcel-prompt` makes the reference score the mlxcel trace's own `# prompt_ids` with mlx-vlm's preprocessed pixels, so the two arms differ only in the forward pass; it prints mlx-vlm's own length as `# mlx_vlm_prompt_tokens` and refuses a prompt whose image-token count differs from mlx-vlm's.

```bash
MLXCEL_TRACE_IMAGE=tests/fixtures/test_image_shapes.png \
./target/test-fast/examples/logit_trace MODEL reply.txt 128 1 8 > fixed.tsv
python3 scripts/mlx_vlm_image_logit_trace.py MODEL tests/fixtures/test_image_shapes.png fixed.tsv --float32 > ref.tsv
python3 scripts/compare_logit_traces.py ref.tsv fixed.tsv --decided 2
# A family listed below as a deliberate divergence: score mlxcel's prompt.
python3 scripts/mlx_vlm_image_logit_trace.py MODEL tests/fixtures/test_image_shapes.png fixed.tsv --float32 --mlxcel-prompt > ref.tsv
```

A change to how video tokens are positioned needs video-conditioned text (#3234). `MLXCEL_TRACE_VIDEO=PATH` is the same arm behind one clip: it samples the clip as the Qwen-VL video path of `mlxcel generate --video` does (`MLXCEL_TRACE_VIDEO_FPS`, default the processor's rate), renders the template around one video and `MLXCEL_TRACE_VIDEO_PROMPT`, and hands the runtime the clip's `second_per_grid`. The `# video_timing` line records the frame count, the sampled fps and `second_per_grid`. `MLXCEL_TRACE_VIDEO_FRAMES_DIR=DIR` writes the sampled frames so the reference encodes those frames rather than sampling the clip again, and `scripts/mlx_vlm_image_logit_trace.py --video --video-fps SAMPLED_FPS` reads them; pass it the trace's `sampled_fps`, since the reference processor derives `second_per_grid_ts` from that rate and any other value makes the arms disagree about positions rather than about the forward pass. `MLXCEL_TRACE_VIDEO_UNTIMED=1` withholds the timing, which gives the unit-spaced positions Qwen2.5-VL used before #3234: the reverted arm. Only the flat video layout is covered (Qwen2-VL, Qwen2.5-VL, Qwen4-exp-VL, MiMo-V2-VL); the Qwen3-VL family's per-group timestamped layout is refused.

```bash
MLXCEL_TRACE_VIDEO=clip.mp4 MLXCEL_TRACE_VIDEO_FRAMES_DIR=frames \
./target/test-fast/examples/logit_trace MODEL reply.txt 128 1 8 > fixed.tsv
MLXCEL_TRACE_VIDEO=clip.mp4 MLXCEL_TRACE_VIDEO_UNTIMED=1 \
./target/test-fast/examples/logit_trace MODEL reply.txt 128 1 8 > untimed.tsv
# SAMPLED_FPS is the `sampled_fps` field of fixed.tsv's `# video_timing` line.
python3 scripts/mlx_vlm_image_logit_trace.py MODEL frames fixed.tsv --video --video-fps SAMPLED_FPS > ref.tsv
python3 scripts/compare_logit_traces.py ref.tsv fixed.tsv --decided 2
python3 scripts/compare_logit_traces.py ref.tsv untimed.tsv --decided 2
```

The mlx-community Inkling 2 4-bit export is in the Transformers layout, which mlx-vlm 466069f5 cannot load. Pass `--inkling2-mlx-community` to `scripts/mlx_lm_logit_trace.py` (text) or `scripts/mlx_vlm_image_logit_trace.py` (image) to score it: the flag rewrites the export once, through `scripts/inkling2_mlx_community_remap.py`, into a temporary directory (`INKLING2_REMAP_DIR` moves it) and loads that. The rewrite only renames tensors, splits the fused `gate_up_proj`, sets `weight_scale_2 = global_scale / 2688` and declares each expert projection's NVFP4 or MXFP8 mode. The export has no `processor_config.json`, so the image script takes the missing processor files from `--inkling2-native-dir` (default: a sibling `inkling-2-mini`). Results: `docs/benchmark_results/inkling2-mini-4bit-image-trace-m3ultra-2026-11-24.md`.

Image prompts against mlx-vlm 0.7.8 and transformers (#2547), for `tests/fixtures/test_image_shapes.png` (448x448) and `Describe the image.`:

| Checkpoint | mlxcel | mlx-vlm | transformers | Remaining difference |
|---|---|---|---|---|
| internvl3-1b | 292 (was 262) | 268 | 292 with the checkpoint template | template |
| minicpm-v-4.6-bf16, local copy without `chat_template.jinja` | 82 (was 78) | 76 | none (no template) | template |
| minicpm-v-4.6-bf16 with the upstream `chat_template.jinja` | 84 | 84 | 86 | template and thinking default |
| minicpm-v-4.6-bf16 with the upstream `chat_template.jinja`, thinking off | 86 | 84 | 86 | none against transformers (identical ids); mlx-vlm keeps its marker's parentheses and drops the empty think block |
| gemma-3-4b-it-4bit | 272 (was 273) | 274 | 272 | BOS and image order |
| paligemma2-3b-6bit | 1030 | 1030 | | none |
| gemma-4-e2b-it-4bit | 278 | 271 | | `enable_thinking` default (kept, see below) |
| gemma-4-e2b-it-4bit, thinking off | 271 | 271 | | none (identical ids) |
| minicpm-o-4.5-4bit, copy without a template | 78 | | | built-in ChatML template; `mlxcel-server` `prompt_tokens` 78, equal to `mlxcel generate` |

The thinking-off rows set `MLXCEL_TRACE_ENABLE_THINKING=0` on the mlxcel trace and `--enable-thinking false` on `scripts/mlx_vlm_image_logit_trace.py`; mlx-vlm and transformers render with `enable_thinking` off when it is not passed, which is why those columns do not move. The MiniCPM-o row is the `mlx-community/MiniCPM-o-4_5-4bit` checkpoint with `chat_template.jinja` and the `chat_template` key of `tokenizer_config.json` removed, so the built-in fallback renders the turn; `mlxcel generate` and one `mlxcel-server` `/v1/chat/completions` request built the same 78-token prompt (one ChatML user turn, one assistant opener), and the server usage block reports `prompt_tokens` 78. At the default 64 tokens both replies were reasoning-only, because thinking is on by default and the model opens its reasoning channel first; the CLI with `-n 400` named the red square, the blue circle and the green triangle (#2761).

What was fixed in mlxcel, in `prepare_vlm_embeddings` and so for `mlxcel generate`, `mlxcel-server` and the trace alike:

- InternVL: the checkpoint ships Qwen2's ChatML template with no image branch, and the image block was spliced after the first token, between `<|im_start|>` and `system`. It now opens the last user turn and is followed by `\n`, where InternVL's `model.chat` (`'<image>\n' + question`), the transformers InternVL template (`<IMG_CONTEXT>\n`) and mlx-vlm (`<image>\n`) all put it. A question that starts with a newline keeps that placement too: Qwen2 fuses the opener's `\n` with the question's leading newlines into one token, so the text after the opener is re-encoded behind the block as `"\n" + question`, the ids the reference render produces (291 tokens for `\n\nLeading newlines`). The trace also rendered the list-shaped turn through that template, which failed and fell back to the bare question with no chat turn at all; it now renders the way `mlxcel generate` does.
- MiniCPM-V 4.6: the MiniCPM-o expansion left out the `<image_id>0</image_id>` prefix (`use_image_id: true`), the `\n` between the image item and the question, and filled the block with `<unk>` instead of `<|image_pad|>`; with the upstream template it would also have left the template's own `<|image_pad|>` marker in the prompt. The 4.6 expansion now follows `MiniCPMV4_6Processor`. On a checkpoint without a template, `mlxcel-server` used to render the generic `User: ...\n\nAssistant: ` prompt, which the expansion then wrapped in a ChatML turn as well (88 tokens); MiniCPM-V 4.6 and MiniCPM-o now fall back to a built-in ChatML template, so the server renders the same turn the CLI builds (82). A checkpoint that ships its own template keeps it.
- Gemma 3: transformers expands `<start_of_image>` in the text before tokenizing, so the wrapper's `\n\n` fuses with the template's `user\n` into one `\n\n\n` token. The token-level expansion kept `\n` and `\n\n` apart, one token too many; adjacent newline runs are now re-encoded. The OpenXLA host preprocessor runs the same merge through the same helper since #2761 (it built 273), and the newline-run table is probed once per model instead of on every image request.

Deliberate divergences from mlx-vlm, each following transformers or the checkpoint:

- InternVL template: mlx-vlm replaces the checkpoint's template with its own plain-text `User: ...\nAssistant:\n`, which is neither the checkpoint's ChatML template nor InternVL's conversation template. mlxcel keeps the checkpoint's template (its Qwen system turn included), as `tokenizer.apply_chat_template` does.
- MiniCPM-V 4.6 without a template: mlx-vlm sends the bare `(<image>./</image>)\nQUESTION` with no chat turn; mlxcel wraps the turn in the checkpoint family's ChatML user and assistant openers, in `mlxcel generate` and `mlxcel-server` alike. With the upstream template, mlx-vlm keeps the parentheses of its `(<image>./</image>)` marker and strips the empty think block, transformers renders the image item without parentheses and closes an empty `<think>` block, and mlxcel renders the template with `enable_thinking=true` (the server-wide think-marker default, `server::chat_front`) and opens `<think>`. The mlx-community repository ships `chat_template.jinja`; the local copy in the model store lacks it.
- Thinking default: mlxcel renders image prompts with the same `enable_thinking` default as text prompts, on when the tokenizer has think markers (`server::chat_front::apply_thinking_default`), while transformers and mlx-vlm leave it off. This is deliberate (#2761): a per-family or image-only default would render the same checkpoint differently with and without an image, and a client turns it off per request with `chat_template_kwargs.enable_thinking`. It accounts for all of the gemma-4-e2b gap and the template part of the MiniCPM-V 4.6 gap above; with thinking off on both sides the prompts are the reference's ids.
- Gemma 3: mlx-vlm tokenizes a render that already starts with `<bos>` with special tokens on, so its prompt carries two BOS tokens; transformers' `apply_chat_template` and mlxcel carry one. mlx-vlm also places the image after the question; mlxcel keeps the image first, the order of the Gemma 3 model card and of mlxcel's other image paths (#797).

Teacher-forced over each family's reply (`examples/logit_trace MODEL REPLY 64 1 8`, so 60 to 64 positions), against the float32 mlx-vlm reference on CPU, decided positions at a gap of 2 logits. Before is the pre-fix build against mlx-vlm's own prompt; after is the fixed build against the same reference scoring mlxcel's prompt (`--mlxcel-prompt`). InternVL and MiniCPM-V use the greedy reply mlx-vlm produced in float32 on CPU; Gemma 3 uses the InternVL reply (the stream only has to be shared between arms):

| Checkpoint | Before: top-1, decided, perplexity mlxcel vs reference | After |
|---|---|---|
| internvl3-1b | 8 / 64, 0 / 38, 1.7881 vs 1.3916 | 0 / 64, 0 / 39, 1.5853 vs 1.5869 |
| minicpm-v-4.6-bf16 (local copy) | 17 / 60, 2 / 39, 4.6649 vs 1.2230 | 2 / 60, 0 / 47, 4.2442 vs 4.2325 |
| gemma-3-4b-it-4bit | 21 / 64, 5 / 40, 4.2819 vs 3.9110 | 4 / 64, 0 / 48, 6.2651 vs 6.0156 (#2760, transformers mask in both arms; was 20 / 64, 5 / 43, 4.8500 vs 5.1620) |

For InternVL and MiniCPM-V the earlier gaps were the prompts, not the forward pass: once both arms read the same tokens the decided-position disagreement is zero and perplexity agrees within 0.3%. The reference's own perplexity moves with the prompt too (MiniCPM-V's reply was generated under mlx-vlm's bare prompt and is less likely behind a chat turn). Gemma 3 still disagreed on 5 of 43 decided positions with identical prompts, and the cause was the attention mask on both sides: mlxcel prefilled image prompts with a fully bidirectional mask on every layer, and the reference ran causally. transformers (`create_masks_for_vision_model`) runs causal attention plus bidirectional attention inside each image block on the full-attention layers, and the same intersected with the sliding window on the sliding layers. Since #2760 mlxcel builds that mask (PaliGemma keeps its prefix-LM mask), the OpenXLA path (`MLXCEL_BACKEND=xla`) builds the same mask on the host and bands it on sliding layers in the graph (#2781), and the reference arm passes it to mlx-vlm's language model; the traced sequence (335 tokens) is shorter than the 1024-token window, so the one mask mlx-vlm applies to every layer is exact. Against that reference the build before #2760 disagreed on 18 / 64 positions and 7 / 48 decided ones (4.8500 vs 6.0156), and the fixed build disagrees on 0 / 48 decided positions; its 4 remaining top-1 differences are all positions the reference had at a gap under 1 logit, with its choice at rank 2.

KV cache storage changes need the storage under test and the cache state it is reached from. `MLXCEL_TRACE_KV_CACHE_MODE` takes a `--kv-cache-mode` value (for example `fp16+turbo4`) and injects the per-layer modes the server would resolve into the model's own caches; it applies to model-owned families such as Gemma 3 and Gemma 4 and fails on a model whose caches it cannot reach. `MLXCEL_TRACE_DECODE_STEP=1` feeds the last context token through its own single-token forward, which grows a sliding `RotatingKVCache` ahead of `offset` before the traced multi-token append (the state a speculative verify block runs in, #1793); it needs a nonzero `PREFILL` and no `MLXCEL_TRACE_GEMMA4` mode. Runtime warnings go to stderr (`RUST_LOG` overrides the `warn` default), so an arm that reaches a fallback branch shows it.

Audio tower changes need an audio prompt. `MLXCEL_TRACE_AUDIO=CLIP.wav` with `MLXCEL_TRACE_AUDIO_PROMPT=PROMPT.txt` traces a Gemma 4 checkpoint behind one clip instead of the chunked corpus: `PROMPT.txt` is the rendered chat-template prompt with the `<|audio|>` placeholder and the model turn opened, and the corpus argument is the transcript that follows it. The clip goes through the server's own path (resample to 16 kHz, duration-based placeholder count, mel extractor, audio tower, embedder), prompt and transcript run as one single-pass prefill, and only the transcript rows are written, as chunk 0.

Every chunk starts at the tokenizer's BOS, chunk 0 included: without `PREFILL` the BOS is prepended to the traced forward, and with it the BOS leads the context pass (alone, for a chunk with no history), so the traced forward keeps the chunk's width. The trace records this in a `# bos_anchor` metadata line. Traces written before #1785 lack that line and left chunk 0 unanchored, which on a model trained behind a document separator collapses the first chunk (Laguna XS 2.1 read perplexity about 1000 there against about 18 in an anchored chunk), so do not compare an older trace with a newer one at chunk 0; regenerate both arms with the same build of the harness. `scripts/laguna_oracle_trace.py` follows the same rule.

The metric to gate on is **disagreement on decided positions**: the fraction
of positions where the reference's own top two were more than a stated gap
apart and the candidate still picked something else. A position the reference
was indifferent about has no right answer to get wrong, and pooling those with
decided ones hides the only distinction that matters. Byte-identity is the
limit case, zero disagreements at every gap.

Four things decide whether the answer means anything.

**Trace at the width the code under test runs at.** A forward over `N`
positions runs the quantized projections at `M = N`, and MLX picks a different
kernel per `M`, so the chunk width selects what is measured rather than how
much. The same `MLXCEL_QMV_WIDE` comparison on gemma-4-12b-it-4bit reads 20.6%
top-1 disagreement at width 8, 19.5% at 16, and 0.0% at both 32 and 256,
because `use_qmv_wide` splits at `M >= 2` while the batch limit sends larger
`M` to a matrix-matrix kernel both arms share. An MTP verify block is the block
size, a decode step is 1, a prefill is the prompt length.

**Separate context length from forward width.** The sixth argument prefills a
context whose rows are not traced, so a narrow forward can be measured against
a realistic history. It matters: the same comparison at width 5 with no context
and at width 5 behind 512 tokens are different measurements, and only the
second one is the shape a verify actually runs at. Behind 512 tokens the two
kernels disagree on 4.0% of positions overall but 0.585% of decided ones, and
three quarters of the disagreements are the reference's runner-up.

**Run the arm without the change and watch it fail.** A comparison where only
the fixed arm was measured shows that the code works, not that the measurement
would have noticed if it did not, and those are different claims. Revert the
change, keep everything else identical, and confirm the metric moves. Until
that second arm exists there is one reading, not a comparison.

**Check that the input reaches the branch that changed.** A conditional path
has a threshold, and the threshold is usually written in the checkpoint's own
config, so this is knowable before the probe is written rather than after it
passes. The `nemotron_nas` rope-scaling fix is the worked example: the config
carries `original_max_position_embeddings: 8192`, so a 1300-token probe passed
without touching the replaced scaling at all, and its pass came from the head
layout and GQA paths that a different commit had fixed. A 9500-token probe did
reach the branch, but was only ever run against the fixed build, which
established that the code works and left the probe's own discrimination
untested. The evidence arrived at 14737 tokens with that one file reverted:
the needle went unfound. Length selected which frequency band was live exactly
the way forward width selects which kernel is dispatched above, and the same
mistake is available in both.

### The output half of an A/B

A throughput arm says the change is faster. It does not say the model still
answers the same, and that half has three ways of reading as a result when it
is nothing of the kind. `scripts/ab_output_equality.sh` runs it so none of them
is available:

```bash
git stash && cargo build --release --features metal,accelerate --bin mlxcel
/bin/cp target/release/mlxcel target/release/mlxcel.before
git stash pop && cargo build --release --features metal,accelerate --bin mlxcel
./scripts/ab_output_equality.sh --baseline target/release/mlxcel.before \
                                --arm target/release/mlxcel \
                                --model models/mlx/granite-4.0-h-tiny-4bit
```

**Sampling makes the comparison meaningless in both directions.** A checkpoint's
`generation_config.json` can turn sampling on with no flag from the caller, and
then the two files being compared are two samples rather than two
implementations: an untouched arm reads as a failure, and a genuinely broken one
can pass. The script passes `--temp 0` to both arms and never takes it from the
caller.

**A blank content channel is not a blank generation.** `mlxcel generate`
suppresses the `<think>` channel by default, so a reasoning model whose
generation ends before the channel closes prints nothing, and comparing empty
against empty passes while comparing no tokens at all. Read the other way it is
worse: the blank looks like a broken checkpoint, or like breakage caused by the
arm under test. That reading was one step away twice in one day, on
`glm-4.1v-9b-thinking-4bit` and then on
`nvidia-nemotron-3-nano-30b-a3b-4bit` during the RMS-norm A/B, where it would
have inverted the verdict. The script passes `--show-reasoning` to both arms, so
every generated token is in the comparison. The CLI now names the case as well:
when tokens were generated and none reached the content channel, `generate` and
the chat REPL print `[All N generated tokens went to the reasoning channel ...]`
instead of an empty line.

**An output difference is only attributable to the arm if the baseline agrees
with itself.** Some families are not bitwise stable run to run (the f16
reduction-order jitter class), and on those a difference between arms says
nothing about the change. The script runs the baseline twice as a control and
reports `INCONCLUSIVE`, exit status 2, when the two baseline runs disagree,
rather than reporting the arm as different. On such a checkpoint the
teacher-forced logit trace above is the tool, not this one.

### Gemma 4 Unified (12B) + 4-bit assistant

`mlx-community/gemma-4-12b-it-4bit` as the target and
`mlx-community/gemma-4-12B-it-assistant-4bit` as the drafter, `temperature 0`,
warm, arms alternated with a warm-up discarded, eight samples per arm, the
host's background indexers suspended, spreads at or under 1.9% of the median
on M5 Max, 2.9% on M3 Ultra and 1.9% on M1 Ultra.

| Host | Output | Prompt | Tokens | Block | acceptance | classic | MTP | speedup |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M5 Max (128 GB) | enumeration | "Count from 1 to 200, one number per line, with no other text." | 400 | 4 | 0.997 | 43.1 | 135.4 | **3.14x** |
| M5 Max (128 GB) | source code | "Write a Python function that computes the nth Fibonacci number, with a docstring and type hints." | 300 | 5 | 0.784 | 43.5 | 121.0 | **2.79x** |
| M5 Max (128 GB) | prose | "Explain how speculative decoding accepts or rejects draft tokens." | 400 | 5 requested, 4 effective | 0.489 | 43.3 | 82.4 | **1.90x** |
| M3 Ultra (512 GB) | enumeration | "Count from 1 to 200, one number per line, with no other text." | 400 | 4 | 0.980 | 63.4 | 165.5 | **2.61x** |
| M3 Ultra (512 GB) | source code | "Write a Python function that computes the nth Fibonacci number, with a docstring and type hints." | 300 | 5 | 0.733 | 64.2 | 138.5 | **2.16x** |
| M3 Ultra (512 GB) | prose | "Explain how speculative decoding accepts or rejects draft tokens." | 400 | 5 requested, 4 effective | 0.544 | 64.0 | 111.2 | **1.74x** |
| M1 Ultra (128 GB) | enumeration | "Count from 1 to 200, one number per line, with no other text." | 400 | 4 | 0.997 | 34.2 | 50.4 | **1.48x** |
| M1 Ultra (128 GB) | source code | "Write a Python function that computes the nth Fibonacci number, with a docstring and type hints." | 300 | 5 | 0.815 | 34.9 | 43.5 | **1.25x** |
| M1 Ultra (128 GB) | prose | "Explain how speculative decoding accepts or rejects draft tokens." | 400 | 5 requested, 4 effective | 0.525 | 34.5 | 32.7 | **0.95x** |

Acceptance is the column that explains the rest within a host. The enumeration
row accepts almost every draft (3.990 tokens emitted per verify against a
block of 4 on M5 Max, 3.912 on M3 Ultra, 3.990 on M1 Ultra) and the prose row
accepts about half (2.463, 2.625 and 2.574). The prompt is the only thing that
differs between those rows.

Read the hosts down the columns rather than across the speedups. All three
M3 Ultra rows sit below their M5 Max twins while both arms are faster in
absolute terms: classic decode runs at about 63 to 64 tok/s there against 43,
so the baseline the ratio divides by gained more than the MTP arm did. The
speedup is a property of the pair, not a ranking of the hosts, and comparing a
ratio against one measured on other silicon says nothing. The Qwen pairing
below moves the other way on the same two hosts, which is the point: the size
of the host effect is not transferable between pairings either.

The M1 Ultra rows say the arithmetic above is not the mechanism. Both of its
arms are *slower* than M5 Max, not faster, and the ratios fall further than
M3 Ultra's did, to an outright regression on prose. What all three hosts do
share is a single quantity, and it is the one worth measuring: the cost of a
verify round in units of that host's own classic decode step, which is the
round's wall time divided by `1 / classic tok/s`.

| Host | Block | round cost, in classic steps | emitted per verify to break even |
| --- | ---: | ---: | ---: |
| M5 Max (128 GB) | 4 | 1.27 (enumeration), 1.29 (prose) | ~1.28 |
| M5 Max (128 GB) | 5 | 1.31 (source code) | ~1.31 |
| M3 Ultra (512 GB) | 4 | 1.50 (enumeration), 1.51 (prose) | ~1.51 |
| M3 Ultra (512 GB) | 5 | 1.61 (source code) | ~1.61 |
| M1 Ultra (128 GB) | 4 | 2.70 (enumeration), 2.72 (prose) | ~2.71 |
| M1 Ultra (128 GB) | 5 | 3.15 (source code) | ~3.15 |

On each host two prompts with nothing in common agree on the round cost to
within 1%, which is the control that this is a property of the host and the
block width rather than of the prompt. Those two are the enumeration and prose
rows, which both run at effective block 4; the code row is listed separately
because it clears the expansion gate and runs at 5, and it costs more per
round there, as widening a block should. The block-5 entries are derived
rather than separately timed: emitted per verify comes from each host's width
sweep below and the ratio from the published row, which agree to within 0.4%
on both hosts. It also orders the three hosts exactly
as the speedups do, and it explains the M3 Ultra reading above without
appealing to which arm gained more: the verify simply costs relatively more
there than on M5 Max.

The break-even column is what the regression comes from. A round has to emit
more tokens than it costs in classic steps, so M5 Max needs 1.28 tokens per
verify and clears it on every prompt here by a wide margin, M3 Ultra needs
1.51, and M1 Ultra needs 2.71 at block 4. M1 Ultra's own prose row emits
2.574, landing just under that, which is the whole of its 0.95x.

The mechanism is the `use_qmv_wide` split documented in
`src/models/speculative_exactness.rs`: from Apple GPU generation 15 a
quantized projection at `M >= 2` runs one wide pass, while generation 13 has
no such path and runs the block as narrow passes whose cost grows with the
width. M1 Ultra is generation 13 and pays nearly per-position for the verify
that the other two amortise.

Acceptance also moves between hosts on an identical prompt and pairing (0.784,
0.733 and 0.815 on the code row), though not always: the enumeration row reads
0.997 on both M5 Max and M1 Ultra, to three digits. Sampling is not the
source, since at `temperature 0` both arms are greedy. The explanation
consistent with everything else on this page is that the hosts resolve the
target's own near-tie positions differently, which changes the continuation
and therefore what there is to accept at all. That is the divergence the
exactness probe reports below, seen from the acceptance side. It has not been
traced per host, so treat it as the reading of the numbers rather than a
measured cause, and expect acceptance to be a per-host figure rather than one
carried between rows.

Reproduce or extend the table with `scripts/bench_speculative.sh`. It carries
the prompts, the block widths and the protocol, detects the host, prints rows
in the shape above, and refuses to start until nothing else is using the GPU.
It keeps watching while it measures, because the entry gate guards only the
start: a load that arrives later is otherwise left to the spread check alone,
and a steady load evades that check by depressing every sample equally. A run
whose spread exceeds 4% of the median, or that spent over a fifth of its time
contended, is reported as untrustworthy rather than averaged, because a
contaminated median is indistinguishable from a real regression once it
reaches a document.

On a Mac that is also somebody's desktop, the thing most likely to fail those
checks is the machine's own housekeeping. Spotlight indexing, Photos analysis
and cloud sync are idle-triggered, so they start up exactly when a host is
left alone to measure something, and they reach several hundred percent CPU
without `pmset -g therm` reporting anything. Run the sweep through
`scripts/with_indexers_paused.sh`, which suspends them for the length of one
command and resumes them however it ends:

```bash
./scripts/with_indexers_paused.sh ./scripts/bench_speculative.sh --reps 4
```

It uses SIGSTOP and SIGCONT only, so the suspended work continues from where
it left off, and three separate paths resume it, including one that survives
a SIGKILL of the wrapper itself. `INDEXER_EXTRA_NAMES` takes a list, one name
per line, of anything else this particular host needs quiet, since which chat
and mail clients sit on top of the indexers is a property of the machine.
Time Machine is the one contender it deliberately does not touch: end a
running backup with `tmutil stopbackup` before the sweep, which lets it resume
incrementally later, rather than freezing a backup session for an hour.

The M1 Ultra rows were measured this way on 2026-08-19. The record is
`benchmark_results/speculative-decoding-m1ultra-2026-08-19.md`, including the
two rows the guard rejected and remeasured, and the derivation of the
round-cost figures above.

The block-width tables further down come from `scripts/bench_block_width.sh`,
run the same way:

```bash
./scripts/with_indexers_paused.sh ./scripts/bench_block_width.sh gemma
./scripts/with_indexers_paused.sh ./scripts/bench_block_width.sh qwen
```

It visits every width once per round and rotates which width starts the round,
because measuring one width to completion before the next puts any drift over
the run onto whichever widths were measured late — indistinguishable from
those widths being slower, which is the question the sweep is asking.

**Record the host and the prompt.** Both move the ratio by more than most code
changes do. The prompt decides acceptance, and the host decides which kernel
each quantized projection dispatches to and therefore what a verify block
costs, which is why the same pairing can pay on one generation and regress on
another. A row without both cannot be reproduced or compared, and rows from
different protocols do not belong in the same table.

The block width is not a tuning knob worth much, but where it peaks is a
per-host fact rather than a constant. Both sweeps below run the code row
through `scripts/bench_block_width.sh`, which visits every width once per
round with a rotating start so that drift over the run cannot land on
whichever width happened to be measured last.

On M5 Max the peak is 5:

| width | decode tok/s | spread | acceptance | emitted per verify | vs peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 98.4 | 1.6% | 0.847 | 2.694 | -19.0% |
| 4 | 114.8 | 1.2% | 0.790 | 3.360 | -5.5% |
| 5 | 121.5 | 0.2% | 0.784 | 3.646 | **peak** |
| 6 | 117.6 | 0.3% | 0.752 | 3.785 | -3.2% |

Nothing in that ordering is ambiguous: 5 stands 5.8% above 4 and 3.3% above
6, against spreads of 0.2 to 1.6%. The first run of this sweep refused widths
5 and 6 at 7.4% and 5.1% spread; re-measured they returned 121.5 and 117.6
against that run's 121.4 and 117.5, which is the guard behaving as its own
note predicts: contention widened the spread without moving the median.
Widths 8, 10 and 12 have not been run on this host with the script, so the
older claim that throughput keeps falling across them stands unverified here.

The consequence is that on this host the shipped default is not the peak. The
Gemma assistant checkpoint is configured for a 4-token verify block and `mtp`
defaults `--draft-block-size` to 4, so a user who passes no width at all runs
at effective block 4 and measures 114.6 tok/s, against 121.2 for an explicit
5: a 5.8% gap, with spreads of 0.1% and 0.3% and no overlap between the two
sets of samples. That is the opposite of the M3 Ultra result below, where the
same default lands exactly on that host's peak, so neither host's answer
generalises and the flag is worth passing only where a sweep has been run.

On M3 Ultra it peaks at 4 instead, and what follows is a plateau rather than
a fall:

| width | decode tok/s | spread | acceptance | emitted per verify | vs peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 129.1 | 0.7% | 0.843 | 2.670 | -10.1% |
| 4 | 143.6 | 0.6% | 0.803 | 3.398 | **peak** |
| 5 | 138.0 | 0.9% | 0.733 | 3.477 | -3.9% |
| 6 | 138.8 | 0.5% | 0.738 | 3.737 | -3.3% |
| 8 | 135.1 | 0.6% | 0.683 | 3.934 | -5.9% |
| 10 | 126.2 | 2.7% | 0.628 | 4.041 | -12.1% |
| 12 | 127.7 | 2.8% | 0.658 | 4.333 | -11.1% |

Widths 5 to 8 sit within 6% of the peak, and the ordering inside that band is
not resolved by these samples: 6 reads 0.6% above 5, less than the spread
either was measured with. The 10 and 12 rows read 1.2% apart against spreads
of 2.7 and 2.8%, which the follow-up sweep below settles. Only three things
separate cleanly here: width 4 above the band, and 3, 10 and 12 below it. So
this host says "peak at 4, then a plateau", not the clean ranking M5 Max
gives. Width 5 reads 138.0 here against the
138.5 the table above measured at block 5, a 0.4% agreement inside the
spread, so the sweep and the published row are the same measurement twice.

The mechanism is in the last two columns. Emitted per verify climbs towards
`1 / (1 - acceptance)` and flattens — 2.670, 3.398, 3.477, 3.737, 3.934,
4.041, 4.333 across the range — while the verify forward keeps costing more
per position, so past the peak each widening buys less than it pays for.

Width 4 is also the shipped default, and that is not a coincidence: the Gemma
assistant checkpoint is configured for a 4-token verify block, and `mtp`
defaults `--draft-block-size` to the same 4. So a user who passes no width at
all lands exactly on this host's peak, measuring 143.5 tok/s against the
sweep's 143.6.

The 5 in the code and prose rows above is this benchmark's own request, not
the runtime's choice. `scripts/bench_speculative.sh` passes 5 because 5 is
where M5 Max peaked, and a width baked into the protocol is what makes rows
comparable between hosts. `effective_mtp_block_size` treats a request above
the drafter's configured depth as a *ceiling* rather than a setting: it stays
at 4 until at least 8 rounds have completed and the configured prefix has been
fully accepted in at least 65% of the last 32, then expands to the request.
That is the whole of why the code row reads "5" and the prose row reads
"5 requested, 4 effective" — the code prompt clears the expansion gate and
prose does not.

The consequence is worth stating plainly, because it runs the opposite way
from the usual caveat. On M3 Ultra the protocol's width 5 is 3.9% *slower*
than the default the shipped configuration would have used, so the 138.5 and
2.16x in the table above understate what this host gives a user who tunes
nothing: about 143.5 tok/s and 2.24x against the same classic arm. The table
keeps 5 so its rows stay comparable across hosts, and the gap is recorded here
rather than tuned away in one row.

M1 Ultra gives a third answer, which is that on this host the width does not
matter until it starts to hurt:

| width | decode tok/s | spread | acceptance | emitted per verify | vs peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 43.3 | 1.9% | 0.876 | 2.743 | **peak** |
| 4 | 42.9 | 3.9% | 0.799 | 3.398 | -0.9% |
| 5 | 43.0 | 3.0% | 0.815 | 3.934 | -0.9% |
| 6 | 41.4 | 1.0% | 0.760 | 4.153 | -4.3% |
| 8 | 38.7 | 1.2% | 0.669 | 4.530 | -10.6% |
| 10 | 35.9 | 1.3% | 0.614 | 5.155 | -17.1% |
| 12 | 33.8 | 3.2% | 0.519 | 5.155 | -21.9% |

Widths 3, 4 and 5 sit within 0.9% of each other against spreads of 1.9, 3.9
and 3.0%, so "peak at 3" is not a claim these samples support. The honest
reading is a band of three tied widths and a fall from 6, where every
subsequent gap is far outside its spread. The default lands inside that band:
passing no width measures 42.85 tok/s over four runs and reports
`block_size=4` with the width-4 row's acceptance and emitted per verify to
three digits, 1.5% under the protocol's explicit 5 and inside the spread
either was measured with. Three hosts, three answers, and the flag is worth
passing only where a sweep has been run.

Width 5 reads 43.0 here against the 43.5 the table above measured at block 5,
1.1% apart and inside the spread. Width 12 is the one entry on this page that
turns the code prompt into a **regression**, 0.97x. The 10 and 12 rows share
an emitted per verify of 5.155 because at 300 tokens both land on 58 rounds,
so that tail is coarser than the rest.

Putting the round cost from the section above at each width turns the
qualitative claim into a slope. It is affine in the block width, and fitting
`cost = a + b K` across each sweep gives `1.14 + 0.090 K` classic steps for
this pairing on M3 Ultra and `1.35 + 0.346 K` on M1 Ultra, with largest
residuals of 0.08 and 0.20. The fixed parts are close; the per-position parts
differ by 3.8x. That factor is the `use_qmv_wide` split priced: generation 15+
absorbs another block position into one wide pass, generation 13 pays for
another narrow one. It is also why the usable band keeps moving left as the
hosts get older, and why only the oldest reaches a width that loses outright.
M5 Max is not fitted, because its sweep covers widths 3 to 6 only, too short a
lever arm to separate a slope from an intercept.

Remeasuring the tail on its own, at 0.4 to 0.6% spread, settles what the sweep
above left open. It rises monotonically and there is no kink at 12:

| width | decode tok/s | spread | acceptance | emitted per verify |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 126.6 | 0.6% | 0.628 | 4.041 |
| 11 | 127.2 | 0.4% | 0.649 | 4.211 |
| 12 | 128.0 | 0.4% | 0.658 | 4.333 |
| 13 | 128.8 | 0.4% | 0.650 | 4.397 |

The 10 and 12 readings agree with the sweep above to within 0.3%, so 12 really
does sit above 10, by 1.1%, and 11 sits between them. None of it is worth
tuning for, since all four are 11% or more below the peak at 4.

A kernel boundary does sit at 12 on this host even so, and throughput hides it.
`get_qmv_batch_limit` reads the architecture generation *and* the size letter,
and this host reports `applegpu_g15d`. Its generation 15 and generation 17
branches both require `arch_size != 'd'`, so a `d` part falls through them to
the generation 13 `case 'd'` table, which reads 32, 18 or 12 by projection
shape where a non-`d` generation 15 part would read 13, 15 or 13.
`use_qmv_wide` has no such letter test, so the same host takes the generation
15 wide path regardless. Two gates, two different answers.

For this target that puts the boundary at exactly 12. The gate, up, down and
`lm_head` projections (3840x15360, 15360x3840 and 3840x262144) fall in the
last branch and leave the qmv family at `M = 12`, while q, k, v and o fall in
the 4096 branch and stay until 18. A verify runs at `M = K`, so requesting
width 12 is what moves the three largest projections onto qmm. Timing the
verify forward alone, as `verify_forward_ms / rounds`, with `MLXCEL_QMV_WIDE`
on and off:

| width | verify forward, qmv_wide on | qmv_wide off | off / on |
| ---: | ---: | ---: | ---: |
| 10 | 25.49 ms | 46.98 ms | 1.84x |
| 11 | 26.47 ms | 50.69 ms | 1.92x |
| 12 | 27.03 ms | 45.81 ms | **1.70x** |
| 13 | 27.15 ms | 45.34 ms | **1.67x** |

Three samples per cell, spreads of 0.2 to 0.5%. The off column climbs to width
11 and then falls 9.6%, which is qmm arriving: past the boundary the flag no
longer reaches the three big projections and only attention is left for it to
change. The on column crosses the same boundary smoothly, because qmm and
qmv_wide cost about the same there, and that is why the width sweep shows
nothing at 12. Read the two columns as a pair; each was measured with its own
flag setting, and turning the flag off changes the generated text, so the
throughput and acceptance figures are not comparable across them.

Two things follow. The tail of a width sweep on this host is measuring a
different dispatch than it would on a non-`d` generation 15 part, where the
boundary would sit at 13. And the rule of thumb below is about two independent
gates rather than one: the generation alone decides `qmv_wide`, while the
generation and the size letter together decide where qmv gives way to qmm.

The accelerated output is byte-identical to classic decode where the startup
exactness probe says it is, which the runtime measures rather than assumes: an
affine 4-bit target on Apple GPU generation 13/14 is byte-identical for block
widths below 12, while generation 15 and newer (M3, M4, M5) diverge from block
width 2 because MLX routes `M >= 2` quantized projections to a different
reduction. The 12 is the `d` entry for this target's largest projections
rather than a generation constant: the same table reads 6 for those shapes on
a non-`d` generation 13 part, and 18 for this target's attention projections
on either. A probe that diverges under `qmv_wide` retries with it disabled
and keeps the narrow kernel when that restores exactness (#1199), which is
what happens on every generation 15+ host measured so far; only a probe
that diverges both ways falls back to classic decode, unless
`MLXCEL_MTP_ALLOW_INEXACT=1` is set. B=1 (single-request)
MTP runs by default for every MTP target; the Gemma 4 Unified target cannot batch
at all, so B=1 is also its only decode path. The batch-capable 31B + bf16
assistant measures ~1.2 to 1.4x on M5 Max and 1.95x to 2.65x on M3 Ultra (see
below); it runs by default from Apple GPU generation 15 since #1217. Set
`MLXCEL_ENABLE_MTP_B1=0` to opt out on hardware where the B=1 verify forward
does not pay for itself.

The Gemma 4 rows above were measured before the #1188 gate landed, so they are
the fast kernel rather than the byte-identical one; with the gate in place the
default on generation 15+ is the byte-identical kernel, and reproducing the
fast rows needs `MLXCEL_QMV_WIDE=1` together with `MLXCEL_MTP_ALLOW_INEXACT=1`
(the pin keeps the gate's retry from dropping `qmv_wide`, and the override
engages MTP anyway). `MLXCEL_MTP_ALLOW_INEXACT=1` alone does not reach them:
the retry runs before the override is consulted, pins the process narrow, and
produces output byte-identical to the default env, measured at the
byte-identical rows' own throughput (verified live on M3 Ultra 2026-08-22,
117 vs 139 tok/s on the 12B pairing; see
[qmv-wide-pin-tax-m3ultra-2026-08-22](benchmark_results/versions/v0.6.0.md#qmv-wide-pin-tax-m3ultra-2026-08-22)).
Keeping byte-identity on the code row, by dropping `qmv_wide`, measures 93.2
tok/s instead of 121.0 on M5 Max, or 2.14x instead of 2.79x, and 117.5 tok/s
instead of 138.5 on M3 Ultra, 1.83x instead of 2.16x.
That is 23% of throughput on one host and 15% on the other, which is not the
same quantity as the 17 to 20% the probe quotes for the Qwen pairing: the
probe is costing the verify forward, while these figures are end-to-end decode,
where the drafter step and the accepted-token emission are unaffected. Quote
whichever one the question is about, and not the other.

On M1 Ultra there is no such cost, because generation 13 never takes
`qmv_wide` in the first place, but a divergence still got through while the
arms were unprobed, and it is the case that tests the probe now that #1188
routes these arms through it: the mechanism there cannot be `qmv_wide`, so
what the probe reads on that host (and whether the prose row still diverges
behind a pass) needs its own run. The two arms have now been diffed at
`temperature 0` on the three
prompts above on one host from each of three GPU generations, with the probed
Qwen pairing run beside them as the control:

| Host | Pairing | Probe | source code | enumeration | prose |
| --- | --- | --- | --- | --- | --- |
| M1 Ultra (gen 13) | Gemma 4 12B + 4-bit assistant | none (#1188) | identical | identical | **diverges** |
| M1 Ultra (gen 13) | Qwen 3.8 27B + 4-bit MTP head | passes, no fallback | identical | not run | not run |
| M3 Ultra (gen 15) | Gemma 4 12B + 4-bit assistant | none (#1188) | **diverges** | identical | **diverges** |
| M3 Ultra (gen 15) | Qwen 3.8 27B + 4-bit MTP head | passes after dropping `qmv_wide` | identical | not run | not run |
| M5 Max (gen 17) | Gemma 4 12B + 4-bit assistant | none (#1188) | **diverges** | identical | **diverges** |

M1 Ultra's divergence is on prose, 892 bytes into a 1755-byte generation:

```
classic: ...tokens in parallel (as long as they are provided as inp
MTP:     ...tokens in parallel (the attention mechanism allows this
```

M3 Ultra diverges on prose as well, at byte 581 of 1802, and on source code at
byte 22 of 1078, which is six words in:

```
classic: Here are two ways to write this function. The first is
MTP:     Here are two ways to implement this. The first is the
```

M5 Max parts later on the same prompt, at byte 54 of 1025, and its two arms
agree on the opening that M3 Ultra's disagreed about:

```
classic: ...ways to implement this. The first is the standard **iterative** ap
MTP:     ...ways to implement this. The first is the **efficient** approach (u
```

Each arm is byte-identical to itself across three runs on each host, and on
M3 Ultra and M5 Max all nine cross-arm pairings differ on every divergent row,
so this is the block-versus-chain path and not run-to-run noise. Both hosts'
runs used `--show-reasoning`, since Gemma 4 suppresses that channel by
default: these prompts emit nothing on it, so the diff covers the whole
emission and not just the visible answer. The identical rows are results
rather than silent fallbacks, because the MTP arm ran 102 verify rounds at
effective block 4 with acceptance 0.980 to produce M3 Ultra's and 100 rounds
at acceptance 0.997 to produce M5 Max's.

Block width is not what separates the rows. Enumeration stays identical at
block 4 and at block 5 on both M3 Ultra and M5 Max, and source code diverges
at both on each.

What does order them is acceptance, and it orders every cell measured so far:

| acceptance | Host | Prompt | result |
| ---: | --- | --- | --- |
| 0.997 | M1 Ultra | enumeration | identical |
| 0.997 | M5 Max | enumeration | identical |
| 0.980 | M3 Ultra | enumeration | identical |
| 0.815 | M1 Ultra | source code | identical |
| 0.784 | M5 Max | source code | **diverges** |
| 0.733 | M3 Ultra | source code | **diverges** |
| 0.544 | M3 Ultra | prose | **diverges** |
| 0.525 | M1 Ultra | prose | **diverges** |
| 0.489 | M5 Max | prose | **diverges** |

Nine cells across three GPU generations with no inversion, and a boundary
between 0.784 and 0.815. The M5 Max source-code row was measured *after* this
ordering was proposed, specifically because its 0.784 fell in what was then a
gap between 0.733 and 0.815; it diverged, which is what the ordering predicted
and what narrowed the gap.

Acceptance also breaks the obvious objection that the prompt is doing the work
by proxy. Source code is one prompt and it goes both ways: identical on
M1 Ultra at 0.815, divergent on M5 Max at 0.784 and on M3 Ultra at 0.733. The
verdict follows the acceptance the pairing happens to reach on that host, not
the prompt text.

The mechanism is the one measured further up this page. Comparing the two
kernels position by position, they disagree on 4.0% of positions overall but
**0.585% of decided ones**: a kernel difference only changes an emitted token
where the target was near-indifferent between its top two. Low acceptance is
what a stream of near-indifferent positions looks like from the drafter's
side, so a low-acceptance generation is one that keeps walking past exactly
the positions where the two paths can part. Enumeration survives generation 17
not because the kernels agree there but because it almost never offers them a
position to disagree at.

Treat it as a nine-point ordering rather than a threshold: the boundary is
bracketed, not located, and nothing here says a tenth measurement could not
land inside the bracket on either side.

No host does what the rule of thumb above predicts for it. Generation 13
should be byte-identical below width 12 and one prompt is not; generations 15
and 17 should diverge from width 2 and one prompt does not, on both. The rule
holds at the op level and does not carry to the model level in either
direction, for the reason the acceptance ordering gives: whether a generation
ever reaches a position where the two kernels can disagree is a property of
the continuation, and the hardware only decides what happens once it gets
there. This is the argument for #1188: the probe measures the property on the
pairing at startup instead of predicting it from the hardware, and the probed
Qwen pairing comes out identical on both hosts that were checked, on M3 Ultra
by failing under `qmv_wide` and disabling it for the process. One generation
per arm reproduces any of this, and the M3 Ultra source-code row parts 22
bytes in.

What the rest of a process pinned narrow pays is measured in
[qmv-wide-pin-tax-m3ultra-2026-08-22](benchmark_results/versions/v0.6.0.md#qmv-wide-pin-tax-m3ultra-2026-08-22)
(issue #1261): batched decode loses at most 1% at B = 2 to 8, because both
MTP families decode batches as per-row `M = 1` forwards that never reach
`qmv_wide`; the one real collateral cost is about 15 ms per prompt-cache-hit
request, whose short adopted-suffix prefill lands in the qmv window.

Two things will make that diff lie if they are not handled. The MTP arm prints
its drafter loader lines *after* `Generating...` and immediately after the
echoed prompt, so a naive diff reports a divergence at byte 1 that is only the
banner; strip it before comparing. And Gemma 4 hides its reasoning channel
unless `--show-reasoning` is passed, so a pairing that spends its budget there
compares as two empty strings and passes vacuously. The Qwen check needs that
flag for exactly this reason; these three Gemma prompts do not use the channel
at all, which is itself something to confirm rather than assume.

### Qwen 3.5 / 3.6 / 3.8 with the model's own MTP head

Qwen ships the MTP head as part of the family rather than as a companion
checkpoint, either split out (`Qwen3.8-27B-MTP-bf16`, `-4bit`) or carried inside
the target. For a base checkpoint that keeps the head, pass the same directory
as `--draft-model` (#2400): only the `mtp.*` tensors are read through the
checkpoint index, so no split directory is needed. The resolver auto-detects
the head from `mtp_num_hidden_layers` (root or `text_config`, depending on the
export) or from `num_nextn_predict_layers`, or from the `mtp.*` tensors
themselves, so `--draft-kind mtp` is optional; an explicit kind still wins and
warns on a mismatch. Same protocol, `qwen3.8-27b-4bit` with
`qwen3.8-27b-mtp-4bit`, the code prompt above, 300 tokens, eight samples per
arm:

| Host | Path | decode tok/s | speedup |
| --- | --- | ---: | ---: |
| M5 Max (128 GB) | classic decode (no drafter) | 32.7 | 1.00x |
| M5 Max (128 GB) | MTP, block 3 (the drafter's declared width) | 53.4 | **1.63x** |
| M3 Ultra (512 GB) | classic decode (no drafter) | 35.7 | 1.00x |
| M3 Ultra (512 GB) | MTP, block 3 (the drafter's declared width) | 59.5 | **1.67x** |
| M1 Ultra (128 GB) | classic decode (no drafter) | 23.8 | 1.00x |
| M1 Ultra (128 GB) | MTP, block 3 (the drafter's declared width) | 23.4 | **0.98x** |

On M5 Max the MTP figure is a median over eight samples that ranged from 50.8
to 55.2, an 8.2% spread against 0.3% on the classic arm of the same run.
Contention would have moved both arms, so this belongs to the pairing rather
than the host: acceptance and effective block come out identical every run at
`temperature 0`, and what varies is where the adaptive B=1 controller (#333)
lands when it profiles the opening bursts. The median is stable even so,
reading 1.61x, 1.64x and 1.63x across three independent sweeps. A single run
of this pairing on that host is worth roughly 1.55x to 1.69x, so a move
smaller than that is not a result.

That spread is the one part of this pairing that did not carry over. The same
sweep on M3 Ultra measured 0.7% on both arms, so the width of the interval
above is a property of the pairing *on that host*, not of the pairing alone.
Read the M3 Ultra row at its face value and re-measure the spread before
quoting an interval for any third host: the controller has a different set of
opening bursts to profile on each one.

Two things about those two ratios. They are measured **with** the
byte-identity guarantee: the exactness probe fires on M5 Max and on M3 Ultra
and drops `qmv_wide`, which costs the verify forward about 17 to 20%. Both
Qwen rows are therefore already paying what the Gemma rows above do not, which
is most of why they sit lower:
on M3 Ultra the byte-identical Gemma code row is 1.83x against Qwen's 1.67x,
where the fast-kernel Gemma row reads 2.16x. And the block width is genuinely
optimal at 3 to 4 rather than merely default: 48 of the target's 64 layers are
GatedDeltaNet, a recurrence that processes tokens in sequence, so the verify
cost grows nearly linearly with the block instead of amortising the way an
attention-only target's does. Widths 5, 6 and 8 measured 48.0, 46.8 and 35.7
in an earlier run on M5 Max, where the gap between widths 3 and 6 sat inside
that host's run-to-run range and only width 8 was clearly outside it.

The M3 Ultra sweep separates what that range swallowed:

| width | decode tok/s | spread | acceptance | emitted per verify | vs peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 54.6 | 0.5% | 0.875 | 1.869 | -8.2% |
| 3 | 59.5 | 0.9% | 0.753 | 2.492 | **peak** |
| 4 | 57.4 | 0.7% | 0.689 | 3.051 | -3.5% |
| 5 | 52.1 | 0.6% | 0.607 | 3.398 | -12.4% |
| 6 | 49.4 | 0.4% | 0.546 | 3.691 | -17.0% |
| 8 | 40.7 | 0.3% | 0.412 | 3.833 | -31.6% |

"Optimal at 3 to 4" is a measurement here rather than a restatement of the
declared width: 3 is the peak, 4 is 3.5% back, and every gap in the table is
far outside the 0.9% spread it was measured with, including the 3-to-6 one
M5 Max could not resolve. The drop is also steeper than the Gemma pairing's
over the same widths, which is what the GatedDeltaNet recurrence predicts —
a verify cost growing with the block rather than amortising across it.

M1 Ultra is a wash on this pairing at the declared width and a loss at every
other one. Its acceptance is the highest of anything on this page (0.855,
2.694 tokens emitted per verify at block 3) and it still does not clear that
host's round cost:

| width | decode tok/s | spread | acceptance | emitted per verify | vs peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 23.6 | 1.2% | 0.935 | 1.929 | **peak** |
| 3 | 23.1 | 1.3% | 0.855 | 2.694 | -2.3% |
| 4 | 21.9 | 1.1% | 0.781 | 3.322 | -7.1% |
| 5 | 20.1 | 1.7% | 0.673 | 3.691 | -14.8% |
| 6 | 17.7 | 0.7% | 0.567 | 3.785 | -25.3% |
| 8 | 14.2 | 2.1% | 0.424 | 3.934 | -40.0% |

Against a classic arm of 23.79 that is 0.99x at the peak and 0.60x at width 8.
"Optimal at 3 to 4" is not a statement about this host: the peak is the
narrowest width measured, every step up is a clean loss outside its own
spread, and passing no `--draft-block-size` lands on 3 and measures 23.3 tok/s
with the width-3 row's acceptance and emitted per verify, so the 0.98x in the
table above is what an untuned user gets.

The round cost fitted over these six widths is `0.46 + 0.771 K` classic steps,
largest residual 0.06. Beside the Gemma pairing's `1.35 + 0.346 K` on the same
host, the per-position cost has slightly more than doubled while the fixed
part fell, which prices the GatedDeltaNet claim above rather than asserting
it: a recurrence processing tokens in sequence charges nearly full freight for
each extra block position where an attention-only target amortises it. The
host effect and the target effect compose, and this pairing carries both, a
generation-13 host and a recurrent target, which is why it is the only entry
on this page that loses at every width.

Neither caveat the generation 15+ hosts carry applies here. Generation 13
never takes `qmv_wide`, so the probe passes as it stands and there is no 17 to
20% being paid, and both arms measured 0.2% and 1.3% rather than M5 Max's
8.2%. This is
the same pairing that measured 0.59x to 0.70x on that host in
`benchmark_results/qwen38-mtp-m1ultra-2026-08-16.md` with the bf16 drafter;
quantizing the drafter to 4-bit (#1185 Phase 3) is what moved it to
break-even, and it did not move it past. Nothing measured here argues for
enabling this pairing on generation 13.

### Gemma 4 12B long-context exactness

The [M1 Ultra 12B investigation](benchmark_results/versions/v0.8.0.md#gemma4-12b-mtp-exactness-m1-ultra-2026-10-15) reproduces a long buffered verify mismatch despite passing short startup draws. Matching sliding-ring order, maskless single-query full attention and classic prefill chunking restores the measured width-4 path: zero disagreements on 256 teacher-forced positions (155 decided), and three byte-identical 256-token completions behind 1,238–1,638-token prompts. The active-Metal 12B startup guard now includes the long buffered draw; unsupported layouts still decline rather than bypassing exactness, and existing CUDA/31B policies are preserved. Three counterbalanced release repetitions retain all 27 output hashes, but forced-width MTP is slower on M1 Ultra (paired median ratios 0.837x/0.903x/0.815x). The scheduler-setup-to-probe-pass interval increases from 1.245 s to 7.041 s. Eligibility/profitability defaults are unchanged. This is M1 Ultra evidence, not M5 or CUDA validation. See the record for pinned validation switches, artifact provenance, dispersion and measurement limitations.

### Gemma 4 31B + bf16 assistant

**Current exactness (2026-09-26, #1983/#1279):** both QAT and non-QAT 31B now pass the startup probe after the automatic narrow-kernel retry on M5 Max, without `MLXCEL_MTP_ALLOW_INEXACT`. Non-QAT widths 2, 3 and 4 all pass. The fix matches full-attention query/mask geometry, sliding-cache physical ring order, and classic prefill chunking. It is limited to singleton linear verification; batched MTP falls back to classic; nonlinear tree rounds are disabled, so dispatch uses the supported linear path. See the [matched QAT/non-QAT measurements](benchmark_results/versions/v0.8.0.md#gemma4-31b-mtp-exactness-2026-09-26) for long-context logit metrics, greedy parity and current test-fast throughput. The static hardware preference remains subordinate to measured exactness and adaptive profitability.

Current M5 Max / 128 GiB, test-fast profile, width 4, three 256-token outputs (one observation per scenario and arm):

| Target | Classic after (tok/s range) | MTP (tok/s range) | Paired MTP/classic range | Greedy parity |
| --- | ---: | ---: | ---: | --- |
| 31B QAT 4-bit | 8.97–17.28 | 10.87–19.76 | 0.85–1.21x | 3/3 byte-identical |
| 31B non-QAT 4-bit | 12.20–13.77 | 15.99–17.80 | 1.18–1.38x | 3/3 byte-identical |

Run-order drift and thermal pressure limit throughput conclusions; these are observations, not a guaranteed speedup. See the linked report for individual samples, baseline comparisons and host evidence.

The M3 Ultra figures below are **historical measurements before the exactness gate and this correction**. They describe that implementation's throughput and do not establish the speed of today's exact path.

The 31B text target is batch-capable, which is the case the B=1 static gate
(`mtp_b1_default`) governs. Until issue #1217 that gate ran the singleton path
only where `has_neural_accelerator` held, on the reading that this pairing's
speedup came from batched (B>1) verify windows and that the bf16 assistant's
single-stream acceptance was too low to offset its extra drafter forward. Both
halves of that reading were measured before #1194, #1199, #1203, #1208 and
#1215, and neither survived re-measurement.

M3 Ultra, 2026-08-20, block 4, greedy, under the protocol above
(`scripts/bench_speculative.sh gemma31b`):

| Host | Output | Tokens | Block | acceptance | emitted/verify | classic | MTP | speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 Ultra (512 GB) | enumeration | 400 | 4 | 1.000 | 3.990 | 31.5 | 83.6 | **2.65x** |
| M3 Ultra (512 GB) | source code | 300 | 4 | 0.882 | 3.646 | 31.8 | 76.6 | **2.41x** |
| M3 Ultra (512 GB) | prose | 400 | 4 | 0.656 | 2.956 | 31.7 | 61.9 | **1.95x** |

Single-stream acceptance is 0.66 to 1.00, not too low, and the singleton path
gains on every prompt. All three rows measure a verify round at 1.51 to 1.52
classic decode steps and emit 2.96 to 3.99 tokens, so they clear break-even by
roughly double. The width sweep fits `0.83 + 0.170 K` classic steps, largest
residual 0.06, and peaks at width 5 with width 4 tied inside its spread.

Beside the 12B pairing's `1.14 + 0.090 K` on the same host, the bf16 drafter
costs about 1.9x as much per extra block position and the two lines cross near
K = 4, which is the only reason the block-4 round costs match. Do not carry a
round cost between these two pairings at any other width.

The static gate introduced then reads Apple GPU generation: on from generation 15 (M3, M4,
M5), classic decode on generation 13 (M1, M2). M4 is grouped by the shared
`use_qmv_wide` dispatch rather than measured. Generation 13 was not re-measured
for want of a host, and carrying the slope ratio above onto its
`1.35 + 0.346 K` puts a block-4 round near 3.6 classic steps, which the emitted
tokens would only just cover, so its founding 0.75 to 0.96x reads as sound
rather than stale and it keeps declining. Full record and method:
`benchmark_results/mtp-b1-gate-m3ultra-2026-08-20.md`.

The pairing is also wired into `speculative_bench` (`REACHABLE_PAIRINGS`), which
runs once the `gemma-4-31b-it-4bit` and `gemma-4-31B-it-assistant-bf16`
checkpoints are present in the model store. Checkpoint presence alone was not
enough until #1613: `run_mtp` matched `LoadedModel::Gemma4Unified` only, so the
31B target (which loads as `Gemma4VLM`) was rejected after load with both
checkpoints on disk. The harness now selects the adapter per variant the way
`src/server/batch/speculative_burst.rs` does, so the Gemma 4 text, VLM and
Unified wrappers and the Qwen 3.5 text, MoE and VLM wrappers are all
benchable, and the catalog carries a Qwen 3.8 27B pairing against the
`qwen3_5_mtp` head as well.

### Adaptive B=1 MTP policy

Since issue #333 the server no longer decides the B=1 MTP path from the static
per-hardware gate alone. It profiles the first few B=1 bursts of each (target,
drafter, hardware) pairing (acceptance length, verify latency, drafter latency,
batch size, prompt shape) and settles to a data-driven verdict: a clearly
favorable profile enables MTP even where the static gate would decline, a
clearly unfavorable one declines it, and an ambiguous profile keeps the static
per-hardware default above. The settled verdict (enable/decline plus the coarse
acceptance rate, never prompt data) is cached under
`${MLXCEL_CACHE_DIR:-$HOME/.cache/mlxcel}/mtp-policy/`, so profiling is a
one-time cost per pairing and survives restarts. MTP stays mathematically
exact: the policy only chooses when to run it, so it neither creates nor removes
the byte-identity the exactness probe above establishes. `MLXCEL_ENABLE_MTP_B1` pins the decision in
either direction (and suppresses profiling); `MLXCEL_MTP_ADAPTIVE=0` restores
the pre-#333 static gates. When recording benchmark numbers, discard the
profiling window and report the settled-verdict steady state.

## Recommended output layout

Add benchmark artifacts under a dedicated directory before publishing a release,
for example:

```text
benchmarks/
  2026-05-08_m1-ultra_text.csv
  2026-05-08_m1-ultra_vlm.csv
  README.md
```

Each CSV should be machine-readable and accompanied by a short Markdown note
that describes methodology, exclusions, and known failures.

## Caveats

- **Thermals matter.** Apple Silicon decode throughput changes with sustained
  load; record cooldown and run order.
- **MLX pin matters.** Kernel selection can change when the pinned MLX commit
  changes.
- **VLM comparisons are separate from text comparisons.** Vision preprocessing,
  image resolution, and prompt construction differ by family.
- **CUDA numbers are not interchangeable across GPUs.** Publish the SM target
  and driver/toolkit versions with the result.
- **Duplicate checkpoints in `models/` are a per-host artifact.** `bench_decode.sh
  all` now dedups by checkpoint identity (see above), so the group a symlink or
  a re-downloaded alias falls into depends on what the local `MODELS_DIR`
  actually holds. A CSV row's survivor name is not a claim about which alias
  is canonical upstream, only about which directory this particular sweep
  measured.
