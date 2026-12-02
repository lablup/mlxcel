# PR #3677: Add a serving comparison harness against vLLM and SGLang

**Date**: 2026-12-02
**Status**: In review (PR open, draft; closes #3663, part of epic #3671)
**Languages**: Python, Markdown
**Risk Level**: Low (new benchmark tooling only; no server or library code changes)

## Executive Summary

PR #3677 adds `scripts/bench/serving_compare.py`, one command that reproduces the cross-engine serving table the CUDA serving epic (#3671) judges its work by. For each of mlxcel-server, vLLM, and SGLang it launches the server from a fixed template, waits for health, measures every (shape, concurrency) cell with the same `vllm bench serve` client, and stops the server. Each cell keeps its raw client JSON, and a cell that is not what it claims (failed requests, an early EOS, or an mlxcel run whose `/metrics` shows no decode steps) is printed as `NOT COMPARABLE` and never reaches the CSV. The driver was proven end to end on GB10 for mlxcel with a small Gemma 4 checkpoint. The B200 reproduction of the reference table (acceptance criterion 1) and any vLLM or SGLang server launch remain unverified.

## 1. Problem Statement

The targets for epic #3671 came from a hand-run comparison on one B200 with `nvidia/Gemma-4-31B-IT-NVFP4`: SGLang 1.0.0 at 6.90 ms TPOT c=1 and 2390 output tok/s at c=32, vLLM 0.34.0 at 8.18 ms and 2532 tok/s, and mlxcel-server at 17.89 ms and 159 tok/s, with 190.5 ms TPOT at c=32. Every other sub-issue of the epic must report that table before and after its change. Without one command, each PR would pick a slightly different client, prompt shape, warmup, or prompt count, and the before/after numbers would not be comparable to each other or to the reference.

The existing tools did not cover this. `scripts/bench_serving_concurrency.py` drives mlxcel-server only, has no TPOT or ITL percentiles in the `vllm bench serve` definition, and writes no CSV. `scripts/bench_mixed_step_admission.py` covers admission during decode only. Nothing in `scripts/bench/` drove more than one engine.

## 2. Technical Decisions

### 2.1 One third-party client for every engine

All three engines are measured by `vllm bench serve` from the vLLM venv, including mlxcel-server. Writing an mlxcel client was rejected in the issue: the comparison is credible only when a client none of the engines owns measures all of them, and this client produced the target numbers. The driver itself is standard library only and shells out to the client and the servers, so it runs on hosts where only the client venv exists. A missing client exits 2 with the install pointer instead of failing per cell.

### 2.2 The attribution guard decides what reaches the CSV

`comparability_reason` is the single gate between a client result and a CSV row, following the `NOT COMPARABLE` convention of `examples/sparse_paged_decode_bench.rs` and `scripts/bench_mixed_step_admission.py`. It rejects a cell when:

- any request failed, or `completed < num_prompts` when the client omits `failed`;
- the client reported any error string;
- `total_output_tokens < num_prompts * output_len`, which means an EOS ended a request early despite `--ignore-eos`;
- for mlxcel only, `mlxcel_batch_decode_steps_total` did not move across the measured run, or `/metrics` was unreachable.

The last rule exists because a fast mlxcel number can come from a path that is not the batched decode path the epic is changing. It reuses `parse_metrics` and `batch_delta` from `scripts/bench_serving_metrics.py` rather than a second scraper. A consequence is that the mlxcel template always passes `--metrics` (mlxcel-server serves `/metrics` only with that flag), and an `--external` mlxcel server started without it yields only `NOT COMPARABLE` cells. A client that exits non-zero is a separate state, `FAILED`, and also writes no row.

### 2.3 The warmup uses a different seed

Each cell runs a discarded warmup of `c` prompts before the measured run. The client's random dataset draws prompt offsets from the seed in order, so a warmup on the measured seed would send the first `c` measured prompts ahead of time, and each engine's prefix cache would serve them in the measured run (25% of requests at c=8 and c=32). The warmup therefore uses `--seed + 1`, while the measured seed stays identical across engines. A check against the vLLM 0.34.0 client and the Gemma 4 tokenizer confirmed that the `seed + 1` warmup prompts share no prompt with the measured set.

### 2.4 Context windows follow the requested shapes

The issue's templates (`vllm serve --max-model-len 8192`, `mlxcel-server --parallel 32 --ctx-size 65536`) do not fit the default long-prompt shape `8192x128`. With an explicit `--parallel 32`, mlxcel splits `--ctx-size` into 2048-token slots. `mlxcel_ctx_size` and `vllm_max_model_len` keep the epic's values whenever every requested shape fits with 256 tokens of template headroom, which covers the acceptance command (`--shapes 512x128`), and otherwise raise the window to the next power of two: 16384 for vLLM and 524288 (16384 per slot) for mlxcel. The reference configuration is therefore unchanged for the shape it was measured at, and the long shape is served instead of failing at admission.

### 2.5 Operator arguments replace template flags

`--mlxcel-args`, `--vllm-args`, and `--sglang-args` are appended, but a long flag that the extra args set again removes the template's copy first, because mlxcel-server's clap parser rejects a repeated value flag. `--host` and `--port` are refused inside the extra args since the driver probes them. The override matches long flags by name only, so a short alias (for example `-m` against `--model`) is not detected and would still produce a duplicate.

### 2.6 Server lifecycle owns the whole process group

Each server starts in its own session, so its pid is the process group id. Stopping sends SIGTERM to the group, polls the group rather than the leader (vLLM and SGLang keep GPU-holding children that can outlive it), and sends SIGKILL after 30 s. SIGINT and SIGTERM are ignored during the stop, so a second Ctrl-C or a supervisor's SIGTERM cannot skip the SIGKILL and leave a process holding the GPU; the driver's own SIGTERM handler routes into the same cleanup as Ctrl-C. A port already in use is refused before launch. A server that exits during a cell aborts that engine with its log tail instead of running the remaining cells against a closed port; this came out of the failed 31B run described in section 3. Any unreported cell or aborted engine makes the exit status 1, and an interrupt returns 130.

### 2.7 Outputs and their placement

Raw client JSON goes to `bench_results/serving/<UTC timestamp>/` (newly gitignored, separate from the existing `/bench-results/` entry), with per-engine server and client logs beside it. A Markdown table per shape is printed in the epic's column layout. CSV rows go to `docs/benchmark_results/serving_compare.csv` with the issue's 19 columns, appended one cell at a time so an interrupted run keeps finished cells. `server_args` is written with repo-relative and `~` paths so rows from different hosts do not embed home directories. The PR does not commit a CSV; the file is created by the first run that someone chooses to commit.

## 3. Verification

Re-run for this report on spark-101 at `2b3c5f4ad`:

| Check | Result |
|---|---|
| `python3 -m py_compile scripts/bench/serving_compare.py` | OK |
| `python3 -m unittest scripts/bench/serving_compare_test.py` | 19 tests OK |
| `python3 -m unittest discover -s tests -p 'test_bench_serving_compare.py'` | OK |

The unit tests cover the guard on synthetic result JSON, both server and client command builders, the flag override, the process-group stop with a child that outlives the leader, the CSV columns, the table layout, `--dry-run`, and the missing-client error. `tests/test_bench_serving_compare.py` re-exports them so the CI `unittest discover -s tests` run picks them up.

From the PR body (not re-run here): a real run on GB10 with `cargo build --release --features cuda --bin mlxcel-server` and `--engine mlxcel --model models/gemma-4-e2b-it-4bit --concurrency 1,8 --shapes 512x128,8192x128` exited 0 with four CSV rows, every cell passing the guard (c=1 512x128: 16 completed, 0 failed, 2048 output tokens). The vLLM 0.34.0 client installed with `uv pip install vllm` on the aarch64 host and drove mlxcel-server.

| Engine | Shape | TPOT c=1 | TTFT c=1 | output tok/s c=8 | TPOT c=8 |
|---|---|---|---|---|---|
| mlxcel 0.9.0 | 512x128 | 12.64 ms | 53.4 ms | 166.0 | 46.50 ms |
| mlxcel 0.9.0 | 8192x128 | 14.28 ms | 1182.8 ms | 58.0 | 44.05 ms |

These are single runs on a shared host and prove the driver works. They are not a baseline.

The Gemma 4 31B NVFP4 run at c=1,8,32 did not produce a table on GB10. The first attempt lost mlxcel-server to the host OOM killer during c=1 after `NV_ERR_NO_MEMORY` kernel lines began, and the guard reported `NOT COMPARABLE: 3 of 16 requests failed` with no CSV row. That run is why the driver now aborts an engine whose server dies; the retry exercised that path (`exited with code -9 before it became healthy`, exit 1). Whether the cause was host memory pressure from other jobs or `--parallel 32 --ctx-size 65536` not fitting the 31B on GB10 is not established. A third attempt was skipped because repeated NVRM out-of-memory events precede GB10 freezes.

## 4. Open Findings and Unverified Parts

### 4.1 Measured prompt sets nest across concurrency levels

The warmup seed fix (section 2.3) separates the warmup from its own cell, but the cells of one shape all use the measured seed, and the server stays up across cells. The random dataset draws offsets sequentially and builds prompt `i` from `offset_i + i`, so a larger prompt count reproduces the smaller one as its prefix. Checked against the vLLM 0.34.0 `RandomDataset` with the Gemma 4 tokenizer:

- the 16 measured prompts of c=1 equal the first 16 of the 32 at c=8;
- the 32 of c=8 equal the first 32 of the 128 at c=32;
- each 8192-token prompt shares its first 500 tokens with the 512-token prompt of the same index.

With the default ladder, half of the c=8 requests and a quarter of the c=32 requests repeat a prompt the same server already served, and every 8192 request starts with a prefix from the 512 shape. vLLM's automatic prefix caching, SGLang's radix cache, and mlxcel's prompt cache may serve those prefixes, which would lower TTFT and raise throughput for whichever engine retains them. This is derived from the client source; the effect on any engine's numbers was not measured. Possible fixes are a per-cell seed offset that is still identical across engines, or a server restart per cell. The B200 reference table may have the same exposure, depending on how it was run.

### 4.2 Not verified

- No vLLM or SGLang server was launched by the driver. Their templates, SGLang's `/v1/models` health path, and the process-group stop against real vLLM and SGLang children are covered only by `--dry-run` and unit tests.
- Acceptance criterion 1 (the B200 table within 10% for all three engines) is deferred to the B200 measurement follow-up.
- The 31B NVFP4 mlxcel configuration has not completed a run on GB10.

## 5. Change Summary

| Item | Value |
|---|---|
| Files changed | 6 before this report |
| Lines added | +1411 |
| Lines deleted | 0 |
| New driver | `scripts/bench/serving_compare.py` (standard library, reuses `scripts/bench_serving_metrics.py`) |
| Operator doc | `scripts/bench/serving_compare.md` (venv setup, templates, cells, outputs, guard rules, `gpu-lock` wrapping) |
| Integration | `docs/benchmarks.md` section "Serving claims in CUDA performance PRs" names the script as the method |
| Tests | `scripts/bench/serving_compare_test.py` (19 tests), re-exported by `tests/test_bench_serving_compare.py` |
| Other | `.gitignore` entry for `/bench_results/` |
| Runtime code in mlxcel | None |

## 6. Learning Points

- A shared client is necessary but not sufficient for comparability. Seeds, warmup content, and cache state between cells decide whether two engines saw the same work, and a seeded synthetic dataset can repeat prompts across cells without any sign in the output.
- An attribution guard is cheapest at the point where a result becomes a row. Putting it in one pure function made it testable on synthetic JSON, and the 31B failure showed it catching a partial run that would otherwise have produced a plausible-looking c=1 number.
- Server processes from Python inference engines are trees, not single processes. Signalling and polling the process group, and ignoring further signals during the stop, is what keeps a benchmark from leaving a GPU-holding child behind.

## 7. Follow-up Actions

- Run the three-engine reference on a B200 and compare it with the epic's table (acceptance criterion 1).
- Decide whether to make each cell's prompts disjoint (section 4.1) before the epic's sub-issues start reporting before/after tables with this harness.
- Re-run the 31B NVFP4 mlxcel configuration on an idle, freshly booted GB10 to settle whether `--parallel 32 --ctx-size 65536` fits.
