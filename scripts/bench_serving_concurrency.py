#!/usr/bin/env python3
"""Concurrency load generator for the mlxcel OpenAI-compatible server.

Fires N concurrent streaming chat-completion requests against a running
``mlxcel-server`` and reports, per concurrency level, the mean/p50/p95
time-to-first-token (TTFT), the mean per-request decode throughput, and the
aggregate server throughput (all completion tokens divided by the wall-clock
span of the level). This is the serving-side companion to the offline
``bench_decode.sh`` / ``bench_longprompt.sh`` prefill benchmarks (epic #623
#624).

The benchmark uses the Python standard library. A thread pool sized to the
concurrency level runs one blocking HTTP/1.1 request per worker through
``http.client``.

Examples:
    # Sweep the default concurrency ladder (1, 2, 4, 8):
    python3 scripts/bench_serving_concurrency.py

    # Single concurrency level against a non-default port:
    python3 scripts/bench_serving_concurrency.py --concurrency 4 --port 8081

    # Longer prompts and more decode tokens:
    python3 scripts/bench_serving_concurrency.py --prompt-tokens 2048 --max-tokens 256

    # Prompt lookup (issue #2255): a reply that copies the prompt, against a
    # server started with --draft-kind prompt-lookup and one without it.
    python3 scripts/bench_serving_concurrency.py --concurrency 4,8 \
        --max-tokens 256 --prompt-style copy

    # Shared-prefix (cascade) scenario: every client sends the same 2K system
    # prompt and a distinct short question, with the decode path printed per
    # level so the arm can be attributed (issue #903).
    python3 scripts/bench_serving_concurrency.py \
        --shared-prefix-tokens 2048 --prompt-tokens 32 \
        --concurrency 4,8 --max-tokens 256 --metrics
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import math
import socket
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator

from bench_serving_metrics import (
    BATCH_METRICS,
    batch_delta,
    format_batch_delta,
    parse_metrics,
)

# Base sentence repeated to synthesize a prompt of an approximate token length.
# The server tokenizes it; the client only needs a roughly-sized input, so a
# words-per-token heuristic is sufficient here.
_BASE_SENTENCE = (
    "The quick brown fox jumps over the lazy dog while the benchmark harness "
    "measures prefill and decode throughput under concurrent streaming load. "
)
# Rough tokens-per-word factor for English BPE tokenizers; only used to size the
# synthetic prompt, never for reporting.
_TOKENS_PER_WORD = 1.3


class _LevelSockets:
    """Interrupt this level's blocking reads when its coroutine stops early."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] | None = []

    def register(self, sock: socket.socket) -> bool:
        with self._lock:
            if self._sockets is None:
                return False
            self._sockets.append(sock)
            return True

    def interrupt(self) -> None:
        with self._lock:
            sockets, self._sockets = self._sockets, None
        for sock in sockets or ():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                # A worker may already have finished and closed its socket.
                pass


@dataclass
class RequestResult:
    """Outcome of a single streaming request."""

    ok: bool
    ttft_s: float | None = None
    decode_tok_s: float | None = None
    completion_tokens: int = 0
    total_s: float = 0.0
    start_s: float = 0.0
    end_s: float = 0.0
    error: str | None = None
    delta_times: list[float] | None = None


@dataclass
class LevelSummary:
    """Aggregated results for one concurrency level."""

    concurrency: int
    ok_count: int
    fail_count: int
    ttft_ms: list[float] = field(default_factory=list)
    decode_tok_s: list[float] = field(default_factory=list)
    total_completion_tokens: int = 0
    wall_s: float = 0.0

    @property
    def aggregate_tok_s(self) -> float:
        """Total completion tokens divided by the level's wall-clock span."""
        return self.total_completion_tokens / self.wall_s if self.wall_s > 0 else 0.0


def _percentile(values: list[float], pct: float) -> float:
    """Return the ``pct`` percentile (0-100) of ``values`` (nearest-rank)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    # Multiply first: an inexact pct / 100 can push ceil() up one rank.
    rank = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered) / 100) - 1))
    return ordered[rank]


def build_prompt(prompt_tokens: int) -> str:
    """Build a synthetic prompt of roughly ``prompt_tokens`` tokens."""
    words_per_copy = len(_BASE_SENTENCE.split())
    target_words = max(words_per_copy, int(prompt_tokens / _TOKENS_PER_WORD))
    copies = max(1, target_words // words_per_copy + 1)
    return (_BASE_SENTENCE * copies).strip()


def style_prompt(paragraph: str, style: str) -> str:
    """Apply ``--prompt-style``: ``plain`` sends the paragraph as is; ``copy``
    asks the model to repeat it, so the reply copies the prompt (the shape
    prompt-lookup speculative decoding accelerates, issue #2255)."""
    if style == "copy":
        return f"Repeat the following paragraph exactly: {paragraph}"
    return paragraph


def resolve_model(host: str, port: int, override: str | None) -> str:
    """Resolve the served model id, preferring an explicit override.

    Falls back to querying ``/v1/models`` and finally to ``"default"`` so the
    script works even when the server does not enforce the model name.
    """
    if override:
        return override
    try:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        if resp.status == 200:
            data = json.loads(body)
            models = data.get("data") or []
            if models and isinstance(models[0], dict) and models[0].get("id"):
                return str(models[0]["id"])
    except (OSError, ValueError):
        pass
    return "default"


def _stream_data(response: http.client.HTTPResponse) -> Iterator[bytes]:
    """Yield complete SSE events, joining multiple data fields in each."""
    parts: list[bytes] = []
    for raw in response:
        line = raw.rstrip(b"\r\n")
        if not line:
            if parts:
                yield b"\n".join(parts)
                parts.clear()
        elif line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
        elif line == b"data":
            parts.append(b"")
    # EOF before the blank line leaves the last event incomplete.


def stream_request(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    system_prompt: str = "",
    temperature: float = 0.0,
    seed: int | None = None,
    sockets: _LevelSockets | None = None,
    *,
    capture_delta_times: bool = False,
) -> RequestResult:
    """Issue one streaming chat completion and time it (blocking).

    Runs on a worker thread. Counts completion tokens from the final ``usage``
    chunk when the server emits one, otherwise from the number of non-empty
    content deltas as a proxy. The chat server sends a finish reason followed
    by an optional usage frame and [DONE]. Only complete replies contribute
    to the benchmark. The admission benchmark opts into absolute arrival
    times for nonempty text and reasoning deltas. The default path still
    reads the clock only for the first delta.

    ``system_prompt``, when non-empty, is byte-identical across every request of
    the level. That is what makes the prompt cache hand the same refcounted KV
    blocks to each sequence, which is the precondition for shared-prefix
    (cascade) decode to have anything to hoist (issue #903).
    """
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            **({} if seed is None else {"seed": seed}),
        }
    )
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    start = time.perf_counter()
    ttft: float | None = None
    delta_times: list[float] | None = [] if capture_delta_times else None
    delta_tokens = 0
    usage_tokens: int | None = None
    finished = False
    conn = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        if sockets is not None:
            # Register before sending. A cancelled level must not send a
            # late request, and getresponse() may detach a closing socket.
            conn.connect()
            if not sockets.register(conn.sock):
                conn.close()
                return RequestResult(ok=False, error="concurrency level cancelled")
        conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", "replace")[:200]
            return RequestResult(ok=False, error=f"HTTP {resp.status}: {body}")

        for data in _stream_data(resp):
            if data.strip() == b"[DONE]":
                if not finished:
                    return RequestResult(ok=False, error="chat stream missing finish_reason")
                break
            try:
                event = json.loads(data)
            except ValueError:
                return RequestResult(ok=False, error="invalid JSON in chat stream")
            if not isinstance(event, dict):
                return RequestResult(ok=False, error="invalid chat stream event")
            # Once streaming starts, generation errors arrive inside HTTP 200.
            # Discard partial output so it cannot inflate successful throughput.
            error = event.get("error")
            if error is not None:
                message = error.get("message", error) if isinstance(error, dict) else error
                return RequestResult(ok=False, error=f"chat stream error: {message}"[:200])
            usage = event.get("usage")
            if isinstance(usage, dict):
                # Preserve numeric strings. The server count is a usize.
                # Invalid counts fall back to deltas, including values that
                # would overflow when computing a floating-point rate.
                count = usage.get("completion_tokens")
                if isinstance(count, str):
                    try:
                        count = int(count)
                    except ValueError:
                        count = None
                if type(count) is int and 0 <= count < 1 << 64:
                    usage_tokens = count
            choices = event.get("choices", [])
            if not isinstance(choices, list):
                return RequestResult(ok=False, error="invalid chat stream choices")
            for choice in choices:
                if not isinstance(choice, dict):
                    return RequestResult(ok=False, error="invalid chat stream choice")
                reason = choice.get("finish_reason")
                if reason == "error":
                    return RequestResult(ok=False, error="chat stream finished with an error")
                if reason is not None:
                    if not isinstance(reason, str) or not reason.strip():
                        return RequestResult(ok=False, error="invalid chat finish_reason")
                    finished = True
                delta = choice.get("delta")
                if delta is None:
                    continue
                if not isinstance(delta, dict):
                    return RequestResult(ok=False, error="invalid chat stream delta")
                # Reasoning models stream their thinking channel as
                # `reasoning_content` deltas; counting only `content` would
                # report no TTFT and no decode rate at all for a request
                # that spends its whole budget thinking (issue #1261 hit
                # exactly this on Qwen 3.8). Both channels are decoded
                # tokens, so both count.
                content = delta.get("content")
                reasoning = delta.get("reasoning_content")
                if (content is not None and not isinstance(content, str)) or (
                    reasoning is not None and not isinstance(reasoning, str)
                ):
                    return RequestResult(ok=False, error="invalid text in chat stream")
                if content or reasoning:
                    if ttft is None or delta_times is not None:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - start
                        if delta_times is not None:
                            delta_times.append(now)
                    delta_tokens += 1
        else:
            return RequestResult(ok=False, error="chat stream ended before [DONE]")
    except (OSError, http.client.HTTPException) as exc:
        return RequestResult(ok=False, error=str(exc))
    finally:
        if conn is not None:
            conn.close()

    end = time.perf_counter()
    completion_tokens = usage_tokens if usage_tokens is not None else delta_tokens
    total_s = end - start
    decode_tok_s: float | None = None
    if ttft is not None and completion_tokens > 1:
        decode_span = total_s - ttft
        if decode_span > 0:
            decode_tok_s = (completion_tokens - 1) / decode_span
    return RequestResult(
        ok=True,
        ttft_s=ttft,
        decode_tok_s=decode_tok_s,
        completion_tokens=completion_tokens,
        total_s=total_s,
        start_s=start,
        end_s=end,
        delta_times=delta_times,
    )


async def run_level(
    concurrency: int,
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    system_prompt: str = "",
    temperature: float = 0.0,
    seed: int | None = None,
) -> LevelSummary:
    """Run ``concurrency`` requests in parallel and aggregate the results.

    With a shared system prompt the per-client user questions are made distinct,
    so the requests share a prefix and diverge after it, which is the shape the
    shared-prefix decode benchmark needs. Identical user text would let the
    prompt cache serve the whole prompt and measure nothing.
    """
    loop = asyncio.get_running_loop()
    # The default executor can queue part of a level on the client, making
    # the reported concurrency higher than the load the server actually sees.
    sockets = _LevelSockets()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        tasks = [
            loop.run_in_executor(
                pool,
                stream_request,
                host,
                port,
                model,
                f"{prompt} Question {i}: what is item {i} in the list above?"
                if system_prompt
                else prompt,
                max_tokens,
                timeout,
                system_prompt,
                temperature,
                None if seed is None else seed + i,
                sockets,
            )
            for i in range(concurrency)
        ]
        results: list[RequestResult] = await asyncio.gather(*tasks)
    except BaseException:
        # A context manager would synchronously join outstanding workers on
        # the event loop, even on cancellation or the first request exception.
        pool.shutdown(wait=False, cancel_futures=True)
        sockets.interrupt()
        raise
    else:
        pool.shutdown()

    ok = [r for r in results if r.ok]
    fail = [r for r in results if not r.ok]
    summary = LevelSummary(
        concurrency=concurrency,
        ok_count=len(ok),
        fail_count=len(fail),
    )
    for r in ok:
        if r.ttft_s is not None:
            summary.ttft_ms.append(r.ttft_s * 1000.0)
        if r.decode_tok_s is not None:
            summary.decode_tok_s.append(r.decode_tok_s)
        summary.total_completion_tokens += r.completion_tokens
    if ok:
        summary.wall_s = max(r.end_s for r in ok) - min(r.start_s for r in ok)
    for r in fail:
        print(f"    request error: {r.error}")
    return summary


# Prometheus counters that say which attention path the decode loop ran. A
# shared-prefix benchmark whose cascade counter never moves measured the flat
# path under a cascade label; issue #899 shipped exactly that mistake.
_PATH_METRICS = (
    'mlxcel_paged_decode_launches_total{path="fused_v2"}',
    'mlxcel_paged_decode_launches_total{path="gather"}',
    'mlxcel_paged_decode_launches_total{path="cascade"}',
    "mlxcel_cascade_shared_tokens_total",
    "mlxcel_cascade_member_sequences_total",
    "mlxcel_cascade_failures_total",
    "mlxcel_prompt_cache_hits_total",
)


def scrape_metrics(host: str, port: int, names: tuple[str, ...]) -> dict[str, float]:
    """Read the counters in ``names`` from ``/metrics``.

    Returns an empty dict when the endpoint is unavailable, so the load
    generator still works against a build without it.
    """
    try:
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", "replace")
        conn.close()
        if resp.status != 200:
            return {}
    except (OSError, ValueError):
        return {}
    return parse_metrics(body, names)


def scrape_paths(host: str, port: int) -> dict[str, float]:
    """Read the decode-path and batch-step counters from ``/metrics``."""
    return scrape_metrics(host, port, _PATH_METRICS + BATCH_METRICS)


def print_path_delta(before: dict[str, float], after: dict[str, float]) -> None:
    """Print what each decode-path counter did across one level."""
    if not before and not after:
        print("    decode paths: /metrics unavailable, path attribution unknown")
        return
    parts = []
    for name in _PATH_METRICS:
        delta = after.get(name, 0.0) - before.get(name, 0.0)
        parts.append(f"{name.split('mlxcel_')[-1]}={delta:+.0f}")
    print("    decode paths: " + "  ".join(parts))
    cascade = after.get(
        'mlxcel_paged_decode_launches_total{path="cascade"}', 0.0
    ) - before.get('mlxcel_paged_decode_launches_total{path="cascade"}', 0.0)
    if cascade <= 0:
        print(
            "    NOTE: no cascade launch in this level. Whatever this level "
            "measured, it was not cascade attention."
        )


def print_table(summaries: list[LevelSummary]) -> None:
    """Print the per-level summary table to stdout."""
    header = (
        f"{'conc':>4}  {'ok':>3}  {'fail':>4}  "
        f"{'ttft_ms(mean)':>13}  {'ttft_ms(p95)':>12}  "
        f"{'decode_tok_s(mean)':>18}  {'aggregate_tok_s':>15}"
    )
    print("\n" + header)
    print("-" * len(header))
    for s in summaries:
        ttft_mean = statistics.mean(s.ttft_ms) if s.ttft_ms else 0.0
        ttft_p95 = _percentile(s.ttft_ms, 95)
        decode_mean = statistics.mean(s.decode_tok_s) if s.decode_tok_s else 0.0
        print(
            f"{s.concurrency:>4}  {s.ok_count:>3}  {s.fail_count:>4}  "
            f"{ttft_mean:>13.1f}  {ttft_p95:>12.1f}  "
            f"{decode_mean:>18.1f}  {s.aggregate_tok_s:>15.1f}"
        )
    print()


def parse_concurrency(spec: str) -> list[int]:
    """Parse a comma-separated concurrency spec into a list of positive ints."""
    levels: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError(f"concurrency must be positive, got {value}")
        levels.append(value)
    if not levels:
        raise ValueError("no concurrency levels parsed")
    return levels


async def _amain(args: argparse.Namespace) -> int:
    model = resolve_model(args.host, args.port, args.model)
    prompt = style_prompt(build_prompt(args.prompt_tokens), args.prompt_style)
    system_prompt = (
        build_prompt(args.shared_prefix_tokens) if args.shared_prefix_tokens else ""
    )
    levels = parse_concurrency(args.concurrency)

    print(f"Server:       http://{args.host}:{args.port}")
    print(f"Model:        {model}")
    print(
        f"Prompt:       ~{args.prompt_tokens} tokens ({len(prompt)} chars), "
        f"style {args.prompt_style}"
    )
    if system_prompt:
        print(
            f"Shared prefix: ~{args.shared_prefix_tokens} tokens "
            f"({len(system_prompt)} chars), identical across every client"
        )
    print(f"Max tokens:   {args.max_tokens}")
    print(f"Temperature:  {args.temperature} (seed {args.seed})")
    print(f"Concurrency:  {levels}")

    summaries: list[LevelSummary] = []
    for level in levels:
        print(f"\n>>> concurrency={level} ...")
        before = scrape_paths(args.host, args.port) if args.metrics else {}
        summary = await run_level(
            level,
            args.host,
            args.port,
            model,
            prompt,
            args.max_tokens,
            args.timeout,
            system_prompt,
            args.temperature,
            args.seed,
        )
        if args.metrics:
            after = scrape_paths(args.host, args.port)
            print_path_delta(before, after)
            for line in format_batch_delta(batch_delta(before, after)):
                print(line)
        summaries.append(summary)

    print_table(summaries)
    # Exit nonzero only when every request across the sweep failed.
    any_ok = any(s.ok_count > 0 for s in summaries)
    return 0 if any_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Concurrency load generator for the mlxcel OpenAI-compatible server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Server port (default: 8080)")
    parser.add_argument(
        "--model",
        default=None,
        help="Model id (default: resolved from /v1/models, else 'default')",
    )
    parser.add_argument(
        "--concurrency",
        default="1,2,4,8",
        help="Comma-separated concurrency levels (default: 1,2,4,8)",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
        help="Approximate synthetic prompt length in tokens (default: 512)",
    )
    parser.add_argument(
        "--prompt-style",
        choices=("plain", "copy"),
        default="plain",
        help=(
            "plain: send the synthetic paragraph as is (default). copy: wrap it "
            "as 'Repeat the following paragraph exactly: ...', so the reply "
            "copies the prompt; compare a --draft-kind prompt-lookup server "
            "against one without it."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max tokens to generate per request (default: 128)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request socket timeout in seconds (default: 600)",
    )
    parser.add_argument(
        "--shared-prefix-tokens",
        type=int,
        default=0,
        help=(
            "Approximate length of a system prompt sent identically by every "
            "client, so the requests share a KV prefix and diverge after it "
            "(0 = off, the default). This is the shape shared-prefix (cascade) "
            "decode exists for; see docs/cascade-attention.md."
        ),
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help=(
            "Scrape /metrics around each level and print which attention path "
            "the decode loop ran, plus the batch counters (decode steps, "
            "occupancy, prefill chunks, mean decode step ms). Use it whenever "
            "the run is meant to compare cascade against flat: a level whose "
            "cascade counter did not move did not measure cascade."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature of every request (default: 0.0, greedy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Request seed; client i of a level sends seed + i, so every row is "
            "a seeded row with its own stream (default: unseeded)"
        ),
    )
    args = parser.parse_args()
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
