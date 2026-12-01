# mlxcel (Python client)

A thin, pure-Python client for the [mlxcel](https://github.com/lablup/mlxcel) OpenAI-compatible inference server. It spawns and manages a local `mlxcel serve` process (managed mode) or connects to an already-running one (connect mode), auto-discovers the served model id, and exposes the raw `openai` client for the full API surface.

This is Phase 1 of Python integration: it builds entirely on the existing HTTP server, so it needs no native extension and no changes to the Rust inference core.

## Install

```bash
pip install ./python          # from a repo checkout
pip install "./python[dev]"     # with pytest, ruff, mypy for development
```

Requires Python 3.11+. The client itself is pure Python (`openai>=1.40`, `httpx>=0.27`). Managed mode finds the `mlxcel` binary on `PATH`, from `binary=` / `MLXCEL_BIN`, or in the per-user cache; when none of those exist it downloads the pinned release on first use (`MLXCEL_NO_DOWNLOAD=1` disables that).

## Usage

```python
import mlxcel

# Managed mode: spawn and supervise a local server.
with mlxcel.LLM("mlx-community/Qwen3-4B-4bit") as llm:
    print(llm.generate("def fib(n):", max_tokens=128, temperature=0.7))

    for delta in llm.stream("Write a haiku about autumn"):
        print(delta, end="", flush=True)

    print(llm.chat([{"role": "user", "content": "Hello"}], max_tokens=64))

    print(llm.model)  # resolved model id (auto-discovered)
    print(llm.models())  # ["<id>"]
    ids = llm.tokenize("hello world")
    print(llm.detokenize(ids))

    # Escape hatch: the full OpenAI surface (tools, response_format, logprobs).
    oai = llm.openai_client
    oai.chat.completions.create(model=llm.model, messages=[...], tools=[...])

# Connect mode: talk to an already-running server.
llm = mlxcel.LLM(base_url="http://localhost:8080/v1")  # TCP
llm = mlxcel.LLM(socket="/tmp/mlxcel.sock")  # Unix socket
```

Async usage mirrors the sync API via `mlxcel.AsyncLLM` (`await llm.generate(...)`, `async for delta in llm.stream(...)`).

## Examples

Runnable scripts live in [`examples/`](examples/). Each expects the `mlxcel` binary on `PATH` (or `MLXCEL_BIN`) and a model available locally or downloadable from Hugging Face; run them from the repo root:

- [`quickstart.py`](examples/quickstart.py) — managed-mode tour: spawn a local server, then `generate`, `chat`, `models`, and `tokenize`/`detokenize`. `python python/examples/quickstart.py`
- [`streaming.py`](examples/streaming.py) — print `stream` and `chat_stream` deltas as they arrive. `python python/examples/streaming.py`
- [`structured_output.py`](examples/structured_output.py) — schema-constrained JSON via `response_format`, plus the same request through the raw `openai_client`. `python python/examples/structured_output.py`

## Modes

- **Managed mode** (default when `model=` is given): the client spawns `mlxcel serve`, waits until `/health` returns ready, forwards server logs to the `mlxcel.server` Python logger, and stops the process on exit.
- **Connect mode** (when `base_url=` or `socket=` is given without a model): no subprocess; the client just talks to the server.
- To select a model on a multi-model server, pass `model_id="served-id"` to either client. This sets the model on inference requests and skips `/v1/models` discovery; unlike `model=`, it does not spawn a server.
- Passing a model together with `base_url=` or `transport=` raises `MlxcelError`. `socket=` alongside a model is the bind path for the spawned server.

On POSIX, managed mode defaults to a Unix domain socket for low-overhead local IPC. Keep socket paths short (`sun_path` is about 104 bytes on macOS, 108 on Linux); the default lives under `/tmp`. Pass `socket=` to override. Windows uses TCP.

When a managed start finds something at the socket path, it removes a socket nobody listens on (a leftover from a server that crashed) and starts. It does not replace a socket another server is listening on, or an entry that is not a socket (a file, a directory, a symlink): the start raises `MlxcelServerError` and the entry is left as it is. The check is not a lock against another process creating the path at the same moment.

## Server options (`**server_kwargs`)

In managed mode, extra keyword arguments to `LLM` / `AsyncLLM` are forwarded to the spawned `mlxcel serve` process: `ctx_size`, `n_predict`, `alias`, and `warmup` map to the matching CLI flags, `extra_args=[...]` appends raw CLI arguments verbatim, and `shutdown_grace` sets the termination grace period on close.

```python
with mlxcel.LLM(
    "mlx-community/Qwen3-4B-4bit",
    ctx_size=8192,
    warmup=False,
    extra_args=["--parallel", "1"],
) as llm:
    print(llm.generate("hello", max_tokens=32))
```

## Sampling parameters

`generate`, `stream`, `chat`, and `chat_stream` accept OpenAI sampling fields directly: `max_tokens`, `temperature`, `top_p`, `stop`, `seed`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `response_format`. Server-specific knobs (`top_k`, `min_p`, `repetition_penalty`, DRY settings) are forwarded in the request body; you can also pass an explicit `extra_body={...}`.

## Errors

- `MlxcelError`: base class.
- `MlxcelServerError`: launch, readiness, or crash failures (carries the server stderr tail).
- `MlxcelTimeoutError`: readiness timeout.

HTTP and API errors surface as native `openai` SDK exceptions (for example `openai.APIStatusError`), not as `Mlxcel*` types.

## Tests

```bash
pip install -e "./python[dev]"
ruff check python
ruff format --check python
mypy python/src
pytest python/tests -m "not e2e"      # unit + lifecycle, no binary needed
```

The end-to-end test (`-m e2e`) is skipped unless `MLXCEL_BIN` points at a built binary:

```bash
MLXCEL_BIN=/path/to/mlxcel pytest python/tests/test_e2e.py -m e2e
```
