# Serving comparison: mlxcel-server against vLLM and SGLang

`scripts/bench/serving_compare.py` reproduces the cross-engine serving table that CUDA performance PRs report (issue #3663, epic #3671). One command starts each engine's server, measures every (shape, concurrency) cell with the same client, stops the server, and prints the table.

## Why one client

Every engine is measured by `vllm bench serve` from the vLLM venv, including mlxcel-server and SGLang. The comparison is only credible when all engines are measured by the same third-party client, and `vllm bench serve` is what produced the epic's target numbers. The client is never a variable: change the server, not the client. Writing our own client was rejected for that reason.

The driver itself is standard library only. It shells out to the client and to the servers.

## Install (isolated venvs)

Each engine lives in its own venv so their torch and CUDA pins never meet. This is the setup used on the B200 host for the epic's reference numbers (torch 2.14, cu130):

```bash
# vLLM 0.34.0: the server for the vLLM arm and the client for every arm
uv venv ~/venvs/vllm
uv pip install --python ~/venvs/vllm vllm

# SGLang 1.0.0
uv venv ~/venvs/sglang
uv pip install --python ~/venvs/sglang "sglang[all]"

# Optional: mlx-lm reference runs
uv pip install "mlx[cuda13]" mlx-lm

# mlxcel-server
cargo build --release --features cuda --bin mlxcel-server
```

Only the client is needed to benchmark mlxcel alone. `uv pip install vllm` also installs on an aarch64 GB10 host (vLLM 0.34.0, torch 2.14.0); `vllm bench serve` runs there as a client even though the vLLM server is not used. Point the driver at a venv elsewhere with `--vllm-venv DIR`, or at the `vllm` executable directly with `--client PATH`. When the client is missing the driver exits with status 2 and says where it looked.

## Running

On hosts with `gpu-lock`, wrap the whole run so no other GPU job shares the device:

```bash
gpu-lock run --tag serving-compare -- python3 scripts/bench/serving_compare.py \
    --engine mlxcel --engine vllm --engine sglang \
    --model nvidia/Gemma-4-31B-IT-NVFP4 --concurrency 1,8,32 --shapes 512x128
```

`--dry-run` prints every server, health, version, warmup and measured client command and exits without launching anything or creating the output directory:

```bash
python3 scripts/bench/serving_compare.py --dry-run \
    --engine mlxcel --engine vllm --engine sglang --model nvidia/Gemma-4-31B-IT-NVFP4
```

To benchmark a server you started yourself (for example under `nsys`), pass `--external URL` with exactly one `--engine`; the driver skips the launch and the stop. Start an mlxcel server with `--metrics`, or every mlxcel cell is NOT COMPARABLE:

```bash
python3 scripts/bench/serving_compare.py --engine mlxcel \
    --external http://127.0.0.1:8080 --model models/gemma-4-31b-it-nvfp4
```

### Server commands

| Engine | Default command | Health endpoint |
|---|---|---|
| mlxcel | `target/release/mlxcel-server -m MODEL --parallel 32 --ctx-size 65536 --metrics --host H --port P` | `/health` |
| vLLM | `VLLM_VENV/bin/vllm serve MODEL --quantization modelopt --max-model-len 8192 --gpu-memory-utilization 0.85 --host H --port P` | `/health` |
| SGLang | `SGLANG_VENV/bin/python -m sglang.launch_server --model-path MODEL --quantization modelopt_fp4 --host H --port P` | `/v1/models` |

`--mlxcel-args`, `--vllm-args` and `--sglang-args` append to these commands, and a flag they set again replaces the template's flag and value (mlxcel-server rejects a repeated value flag, so `--mlxcel-args='--ctx-size 131072'` replaces `--ctx-size` instead of repeating it). `--host` and `--port` belong to the driver, which probes them, and are refused there. Their values start with `--`, so pass them with `=` (`--mlxcel-args='--max-batch-prefill 4'`). `--mlxcel-bin`, `--vllm-venv` and `--sglang-venv` set the executable paths. `H` and `P` are `--host` (default 127.0.0.1, so no engine exposes an unauthenticated endpoint beyond the host) and `--port` (default 8000). `--metrics` is part of the mlxcel command because the guard reads `/metrics`. Two windows are sized from the requested shapes so the long-prompt shape fits; both keep the epic's values when every shape fits (input + output + 256 template tokens). vLLM's `--max-model-len` stays 8192 or becomes the next power of two (16384 for `8192x128`). mlxcel's explicit `--parallel 32` splits `--ctx-size` into 32 per-slot windows of 2048 tokens at 65536, so a longer shape raises `--ctx-size` to 32 times the next power of two (524288 for `8192x128`). A `--parallel` or `--max-batch-size` in `--mlxcel-args` replaces the 32 (`--parallel 64` gives 1048576).

Each launched server runs in its own process group with its log in `OUT_DIR/<engine>_server.log`. The driver waits up to `--startup-timeout` seconds (default 900, since model load is slow) for the health endpoint; a server that exits or does not become healthy aborts that engine with the log tail and the driver moves to the next engine. A port already in use is an error before launch. The server is stopped with SIGTERM to its process group and SIGKILL to the group after 30 s, also on Ctrl-C and on SIGTERM to the driver. The whole group is waited on, not only the leader, because vLLM and SGLang keep GPU-holding child processes that can outlive it, and further interrupts are ignored while the stop runs so the SIGKILL is never skipped.

### Cells

The default ladder is `--concurrency 1,8,32` and `--shapes 512x128,8192x128` (input x output tokens). Per cell:

1. One warmup run with `--num-prompts` equal to the concurrency, discarded. Every cell and every warmup gets its own client seed, derived from `--seed`, the shape and the concurrency (`cell_seed`), and identical for every engine. The random dataset draws its prompts in order from the seed alone and the server stays up between cells, so one shared seed would make c=1's prompts the first 16 of c=8's, c=8's the first 32 of c=32's, and give each 8192-token prompt the leading tokens of the 512-token prompt at its index; a warmup on the measured seed would also send the first `c` measured prompts ahead of time. Prefix caches would serve those repeats.
2. The measured run with `--num-prompts 16` at c=1 and `4 * c` otherwise.

Both runs use `--backend openai-chat --endpoint /v1/chat/completions --dataset-name random --random-input-len I --random-output-len O --ignore-eos --max-concurrency c` and the same per-cell seed (from `--seed`, default 0) for every engine. `--client-args` appends to the client command, `--tokenizer` names a tokenizer when the client cannot load one from `--model`, and `--cell-timeout` (default 3600 s) bounds each client run.

## Outputs

- **Raw JSON**: one `vllm bench serve` result per cell, `OUT_DIR/<engine>_<I>x<O>_c<c>.json`. `--out-dir` defaults to `bench_results/serving/<UTC timestamp>/`, which is gitignored. Client output goes to `OUT_DIR/<engine>_client.log`.
- **Table**: a Markdown table per shape on stdout, in the epic's column layout (`TPOT c=1 | TTFT c=1 | output tok/s c=8 | output tok/s c=32 | TPOT c=32` for the default ladder). Times are means.
- **CSV**: one row per comparable cell appended to `--csv` (default `docs/benchmark_results/serving_compare.csv`, created with a header if missing), with columns `run_id,date,engine,engine_version,git_sha,gpu,model,input_len,output_len,concurrency,num_prompts,mean_ttft_ms,p99_ttft_ms,mean_tpot_ms,p99_tpot_ms,mean_itl_ms,output_tok_s,request_tok_s,server_args`. `engine_version` comes from `mlxcel-server --version`, `vllm --version`, or `import sglang; sglang.__version__`; `git_sha` is this checkout's HEAD. `server_args` is the launch command with repo-relative and `~` paths (`external:URL` with `--external`). Rows are appended as each cell finishes, so an interrupted run keeps the finished cells.

## Attribution guard

A cell is reported only when the run is what it claims to be, following the `NOT COMPARABLE` convention of `examples/sparse_paged_decode_bench.rs` and `scripts/bench_mixed_step_admission.py`. The driver prints `NOT COMPARABLE: <reason>`, shows `NOT COMPARABLE` in the table, and writes no CSV row when:

- any request failed (`failed > 0` or `completed < num_prompts` in the result JSON);
- the completed output tokens are fewer than `num_prompts * output_len`, which means an EOS ended a request early and `--ignore-eos` was not honoured;
- for mlxcel, the `mlxcel_batch_decode_steps_total` counter scraped from `/metrics` before and after the measured run did not move, or `/metrics` was unavailable.

A client that exits non-zero marks the cell `FAILED` on stdout and writes no row. A launched server that exits during a cell (for example an OOM kill, exit code -9) aborts that engine after the cell, with the server log tail, instead of running the remaining cells against a closed port; the cells not run show as `not run` in the table. The process exits 1 when any cell was not reported or any engine aborted, 130 when interrupted.

## Tests

```bash
python3 -m py_compile scripts/bench/serving_compare.py
python3 -m unittest scripts/bench/serving_compare_test.py
```

The tests feed the guard synthetic result JSON and check the command builders, the CSV columns, the table layout and `--dry-run` without a server or GPU. `tests/test_bench_serving_compare.py` re-exports them so `python3 -m unittest discover -s tests` covers them in CI.
