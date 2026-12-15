#!/usr/bin/env python3
# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise a disposable Mooncake Store with a local Llama 3.2 1B checkpoint.

Run in the pinned bridge environment, never against a shared master. Each
completion starts a new server. Evidence goes to a new private directory.
"""

import argparse
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from mooncake_bridge import handle, listen, stop
from mooncake_store import Client, Miss, connected

CHUNK_BYTES = 8_391_424  # XPM1 + 16 XPS1 shards, KV width 512


def peak_rss(process, label):
    status = Path(f"/proc/{process.pid}/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                print(label, line, flush=True)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


@contextmanager
def run(label, args):
    with open(label + ".log", "x") as f:
        p = subprocess.Popen(list(map(str, args)), stdout=f, stderr=subprocess.STDOUT)
        try:
            print(label, p.pid, flush=True)
            yield p
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=25)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            Path(label + ".exit").write_text(str(p.returncode))
            if p.returncode not in (0, -signal.SIGTERM) and not (
                label == "master" and p.returncode == -signal.SIGKILL
            ):
                raise RuntimeError(f"{label} exit {p.returncode}")


def http(port, path, body=None, timeout=5):
    req = urllib.request.Request(
        "http://127.0.0.1:" + str(port) + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            assert r.status == 200
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code != 503:
            print(e.code, e.read()[:1000], flush=True)
        raise


def ready(p, pn, path="/health"):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline and p.poll() is None:
        try:
            http(pn, path)
            return
        except (OSError, urllib.error.URLError):
            time.sleep(0.4)
    raise RuntimeError("not ready")


def model(
    label,
    bridge=None,
    split=256,
    branch=False,
    namespace="fixture-v1",
    expected=None,
    timeout_ms=2000,
):
    pn = port()
    args = [
        binary,
        "-m",
        MODEL.resolve(strict=True),
        "--host",
        "127.0.0.1",
        "--port",
        pn,
        "--parallel",
        "2",
        "--max-batch-size",
        "2",
        "--decode-storage-backend",
        "paged",
        "--no-warmup",
        "--metrics",
    ]
    # Match the publication boundary even in the cold and outage controls.
    args += ["--prefill-chunk-size", split]
    if bridge:
        args += [
            "--external-prefix-mooncake",
            "--external-prefix-dir",
            bridge,
            "--external-prefix-namespace",
            namespace,
            "--external-prefix-restore-timeout-ms",
            timeout_ms,
        ]
    with run(label, args) as p:
        ready(p, pn)
        cmdline = Path(f"/proc/{p.pid}/cmdline").read_bytes().split(b"\0")
        assert cmdline[cmdline.index(b"-m") + 1] == os.fsencode(MODEL)
        print(label, "model", MODEL, flush=True)
        req = {
            "model": MODEL.name,
            "prompt": " red blue green yellow" * 194
            + ("\nThe capital of Italy is" if branch else "\nThe capital of France is"),
            "temperature": 0.0,
            "max_tokens": 16,
            "logprobs": 1,
            "ignore_eos": True,
        }
        start = time.monotonic()
        raw = http(pn, "/v1/completions", req, 10 if label == "offline" else 180)
        elapsed = time.monotonic() - start
        Path(label + ".json").write_bytes(raw)
        r = json.loads(raw)
        usage = r["usage"]
        print(label, usage, elapsed, flush=True)
        assert usage["prompt_tokens"] == 783 and usage["completion_tokens"] == 16
        c = r["choices"][0]
        log = Path(label + ".log").read_text()
        assert "worker_model_id=" + MODEL.name in log
        assert c["finish_reason"] == "length"
        assert len(c["logprobs"]["token_logprobs"]) == 16
        assert all(math.isfinite(x) for x in c["logprobs"]["token_logprobs"])
        assert c["text"] and len(c["logprobs"]["tokens"]) == 16
        deadline = time.monotonic() + 12
        while True:
            stats = http(pn, "/v1/cache/stats")
            Path(label + ".stats").write_bytes(stats)
            tier = json.loads(stats).get("external_prefix")
            if (
                not bridge
                or not tier
                or not any(
                    tier[k]
                    for k in [
                        "staging_bytes",
                        "pending_reads",
                        "pending_writes",
                        "reserved_blocks",
                        "source_pins",
                    ]
                )
            ):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("staging did not drain")
            time.sleep(0.1)
        Path(label + ".metrics").write_bytes(http(pn, "/metrics"))
        print(label, tier, flush=True)
        if bridge:
            assert (
                tier["lookups"] == 1
                and tier["tokens_adopted"] == expected
                and tier["local_hit_tokens"] == 0
            )
            assert "Mooncake Store TCP, registered host staging" in log
            assert tier["restores"] == int(expected > 0)
            assert tier["bytes_read"] == expected * 32768
            assert tier["bytes_written"] == tier["chunks_published"] * CHUNK_BYTES
            metrics = Path(label + ".metrics").read_text()
            for key in (
                "tokens_adopted",
                "chunks_published",
                "bytes_read",
                "bytes_written",
            ):
                assert (
                    counter(metrics, f"mlxcel_external_prefix_{key}_total") == tier[key]
                )
            if expected:
                suffix = usage["prompt_tokens"] - expected
                assert tier["suffix_tokens"] == suffix
                assert tier["last_restore"] == {
                    "manifest_frontier_tokens": 256 if label == "gap" else 768,
                    "verified_frontier_tokens": expected,
                    "attached_frontier_tokens": expected,
                    "local_hit_tokens": 0,
                    "suffix_tokens": suffix,
                }
        else:
            assert not tier
        assert counter(
            Path(label + ".metrics").read_text(), "mlxcel_batch_prefill_tokens_total"
        ) == usage["prompt_tokens"] - (expected or 0)
        assert json.loads(stats)["hits"] == 0
        peak_rss(p, label)
        return c


def parity(a, b):
    assert a["text"] == b["text"] and a["logprobs"]["tokens"] == b["logprobs"]["tokens"]
    delta = max(
        abs(x - y)
        for x, y in zip(
            a["logprobs"]["token_logprobs"],
            b["logprobs"]["token_logprobs"],
            strict=True,
        )
    )
    print("same 16 tokens; max delta", delta, flush=True)
    assert delta == 0


def get_ports():
    with socket.socket() as a, socket.socket() as b:
        for s in a, b:
            s.bind(("127.0.0.1", 0))
        return [str(s.getsockname()[1]) for s in (a, b)]


def counter(text, key):
    values = [
        float(line.split()[-1])
        for line in text.splitlines()
        if line.split("{")[0].split(" ")[0] == key
    ]
    assert values, key
    return sum(values)


class Fault:
    """Alter exactly one item in the second chunk, after the lookup phase."""

    def __init__(self, sdk, mode):
        self.sdk = sdk
        self.mode = mode
        self.fetches = 0

    def __getattr__(self, name):
        return getattr(self.sdk, name)

    def batch_get_into(self, keys, offsets, sizes):
        if not keys[0].startswith("mlxcel:xps1:"):
            return self.sdk.batch_get_into(keys, offsets, sizes)
        self.fetches += 1
        if self.fetches != 2:
            return self.sdk.batch_get_into(keys, offsets, sizes)
        assert len(keys) == 16
        if self.mode == "evict":
            assert self.sdk.remove(keys[8], True) == 0
        result = list(self.sdk.batch_get_into(keys, offsets, sizes))
        if self.mode == "partial":
            assert result == sizes
            result[8] = -1
        assert result[8] < 0 and result[:8] + result[9:] == sizes[:8] + sizes[9:]
        print("fault", self.mode, result, flush=True)
        return result


def inject(rpc, directory, mode):
    # Use the production handler and a real client. Keep injection entirely
    # outside the long-running bridge; the normal bridge is stopped here.
    signal.signal(signal.SIGTERM, stop)
    with connected(rpc) as sdk, listen(directory) as server:
        client = Client(Fault(sdk, mode))
        print("injector ready", flush=True)
        server.settimeout(180)
        while True:
            peer, _ = server.accept()
            with peer:
                peer.settimeout(5)
                try:
                    handle(peer, client)
                except Miss:
                    peer.sendall(b"MISS")
                assert client.active is None
                print(
                    f"read_bytes={client.read_bytes} submitted_bytes={client.submitted_bytes} "
                    "active_leases=0",
                    flush=True,
                )


def wait_log(proc, label, token):
    deadline = time.monotonic() + 15
    while proc.poll() is None and time.monotonic() < deadline:
        if token in Path(label + ".log").read_text():
            return
        time.sleep(0.1)
    raise RuntimeError(label + " not ready")


def tier(label):
    return json.loads(Path(label + ".stats").read_text())["external_prefix"]


def counters(label):
    text = Path(label + ".log").read_text()
    assert "active_leases=1" not in text
    records = re.findall(
        r"read_bytes=(\d+) submitted_bytes=(\d+) active_leases=0", text
    )
    assert records
    return tuple(map(int, records[-1]))


def experiment(directory, cold):
    rpc, metrics = get_ports()
    master = [
        Path(sys.executable).with_name("mooncake_master"),
        "--rpc_address=127.0.0.1",
        f"--rpc_port={rpc}",
        "--metrics_host=127.0.0.1",
        f"--metrics_port={metrics}",
        "--rpc_thread_num=2",
    ]
    cmd = [
        sys.executable,
        Path(__file__).with_name("mooncake_bridge.py"),
        "--port",
        rpc,
    ]
    bridge = cmd + ["--directory", directory]
    split = model("split", split=768, branch=True)
    parity(cold, split)
    with run("master", master) as server:
        deadline = time.monotonic() + 10
        while True:
            assert server.poll() is None and time.monotonic() < deadline
            try:
                with socket.create_connection(("127.0.0.1", int(rpc)), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        with run("owner", cmd + ["--owner-mib", "256"]) as owner:
            wait_log(owner, "owner", "segment ready")
            with run("writer_bridge", bridge) as first:
                wait_log(first, "writer_bridge", "staging ready")
                model("writer", directory, expected=0)
                assert tier("writer")["chunks_published"] == 3
                assert counters("writer_bridge") == (3 * CHUNK_BYTES, 3 * CHUNK_BYTES)
            # Even the publishing bridge and its SDK client have exited.
            with run("reader_bridge", bridge) as second:
                wait_log(second, "reader_bridge", "staging ready")
                full = model("reader", directory, branch=True, expected=768)
                parity(cold, full)
                parity(split, full)
                assert counters("reader_bridge") == (3 * CHUNK_BYTES, 0)
                parity(
                    cold,
                    model(
                        "other", directory, namespace="other", branch=True, expected=0
                    ),
                )
            for mode in ("partial", "evict"):
                label = mode + "_bridge"
                with run(
                    label, [sys.executable, __file__, "--inject", rpc, directory, mode]
                ) as proc:
                    wait_log(proc, label, "injector ready")
                    partial = model(mode, directory, branch=True, expected=256)
                    assert tier(mode)["lookup_hits"] == 1
                    parity(cold, partial)
                    wait_log(proc, label, "fault " + mode)
                    evidence = Path(label + ".log").read_text()
                    assert "active_leases=0" in evidence.split("fault " + mode)[-1]
                    # Three manifests, one full batch and 15 successful items
                    # in the second. Never fetch past the gap.
                    assert counters(label) == (3 * 640 + 31 * 524424, 0)
                    assert proc.poll() is None
            with run("live", bridge) as live:
                wait_log(live, "live", "staging ready")
                parity(cold, model("gap", directory, branch=True, expected=256))
                assert tier("gap")["chunks_published"] >= 1
                parity(full, model("repaired", directory, branch=True, expected=768))
                server.kill()
                assert server.wait(timeout=5) == -signal.SIGKILL
                offline = model(
                    "offline", directory, branch=True, expected=0, timeout_ms=250
                )
                parity(cold, offline)
                reasons = tier("offline")["fallbacks"]
                assert reasons["store_error"] + reasons["timeout"] == 1
                assert live.poll() is None


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--inject":
        inject(int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
        sys.exit(0)
    if not __debug__:
        raise RuntimeError("run without -O to enable parity assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--control", action="store_true", help="baseline binary without Mooncake"
    )
    args = parser.parse_args()
    binary = args.server.resolve(strict=True)
    MODEL = args.model.resolve(strict=True)
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    os.chdir(args.output)
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        cold = model("disabled", branch=True)
        if not args.control:
            experiment(Path(tmp), cold)
