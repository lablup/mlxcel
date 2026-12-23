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
"""Qualify a disposable LMCache 0.5.9 service and a local Llama 3.2 1B checkpoint.

Run with the bridge virtualenv's Python. Uses loopback ports and writes evidence
into a new private directory. Never attach this fixture to a shared manager.
"""

import argparse
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

FRAME_BYTES = 8_391_424  # XPM1 + 16 XPS1 shards, KV width 512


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
            if p.returncode not in (0, -signal.SIGTERM):
                raise RuntimeError(f"{label} exit {p.returncode}")


LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http(port, path, body=None, timeout=5):
    req = urllib.request.Request(
        "http://127.0.0.1:" + str(port) + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with LOCAL_HTTP.open(req, timeout=timeout) as r:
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
    split=False,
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
    if split:
        args += ["--prefill-chunk-size", "512"]
    if bridge:
        args += [
            "--external-prefix-lmcache-dir",
            bridge,
            "--external-prefix-namespace",
            namespace,
            "--external-prefix-restore-timeout-ms",
            timeout_ms,
        ]
    with run(label, args) as p:
        ready(p, pn)
        req = {
            "model": MODEL.name,
            "prompt": " red blue green yellow" * 130 + "\nThe capital of France is",
            "temperature": 0.0,
            "max_tokens": 16,
            "logprobs": 1,
            "ignore_eos": True,
        }
        start = time.monotonic()
        raw = http(
            pn, "/v1/completions", req, 10 if label in ("stalled", "offline") else 180
        )
        elapsed = time.monotonic() - start
        Path(label + ".json").write_bytes(raw)
        r = json.loads(raw)
        usage = r["usage"]
        print(label, usage, elapsed, flush=True)
        assert usage["prompt_tokens"] == 527 and usage["completion_tokens"] == 16
        c = r["choices"][0]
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
            if expected:
                assert tier["suffix_tokens"] == usage["prompt_tokens"] - expected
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
    assert delta <= 0.5
    return delta


def get_ports():
    with socket.socket() as a, socket.socket() as b:
        for s in a, b:
            s.bind(("127.0.0.1", 0))
        return [str(s.getsockname()[1]) for s in (a, b)]


def counter(text, key):
    return sum(
        float(line.split()[-1])
        for line in text.splitlines()
        if line.split("{")[0].split(" ")[0] == key
    )


def capture(hp, tag):
    value = http(hp, "/metrics").decode()
    Path(tag + ".manager.metrics").write_text(value)
    Path(tag + ".manager.status").write_bytes(http(hp, "/status"))
    return value


def wait_metric(hp, key, count, tag):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        m = capture(hp, tag)
        if counter(m, key) >= count:
            return m
        time.sleep(0.2)
    raise RuntimeError(key)


def experiment(folder):
    grpc, hp = get_ports()
    directory = folder / "socket"
    manager = [
        str(Path(sys.executable).with_name("lmcache")),
        "server",
        "--transport",
        "grpc",
        "--host",
        "127.0.0.1",
        "--port",
        grpc,
        "--http-host",
        "127.0.0.1",
        "--http-port",
        hp,
        "--chunk-size",
        "256",
        "--supported-transfer-mode",
        "engine_driven",
        "--l1-size-gb",
        "1",
        "--no-l1-use-lazy",
        "--eviction-policy",
        "LRU",
    ]
    with_disk = manager + [
        "--l2-adapter",
        json.dumps({"type": "fs", "base_path": str(Path.cwd() / "disk")}),
    ]
    bridge = [
        sys.executable,
        Path(__file__).resolve().with_name("lmcache_bridge.py"),
        directory,
        "--port",
        grpc,
        "--http-port",
        hp,
        "--layers",
        "16",
        "--kv-width",
        "512",
    ]
    cold = model("disabled")
    split = model("splitcold", split=True)
    parity(cold, split)
    digest = sample_key(folder, cold)
    with run("manager", with_disk) as server:
        ready(server, hp, "/lmc_version")
        with run("sidecar", bridge) as sidecar:
            deadline = time.monotonic() + 75
            while sidecar.poll() is None and time.monotonic() < deadline:
                if "ready 8391424" in Path("sidecar.log").read_text():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError("bridge readiness")
            a = model("writer", directory, expected=0)
            parity(cold, a)
            assert (
                json.loads(Path("writer.stats").read_text())["external_prefix"][
                    "chunks_published"
                ]
                == 2
            )
            before = wait_metric(
                hp, "lmcache_mp_l2_store_completed_requests_total", 2, "afterstore"
            )
            b = model("dram", directory, expected=512)
            parity(cold, b)
            assert parity(split, b) == 0
            host = capture(hp, "afterdram")
            assert (
                counter(host, "lmcache_mp_lookup_hit_l1_tokens_total")
                - counter(before, "lmcache_mp_lookup_hit_l1_tokens_total")
                == 512
            )
            cleared = json.loads(
                http(hp, "/cache/clear", {"tier": "l1", "force": False})
            )
            assert cleared == {"status": "ok", "cleared": {"tier": "l1"}}
            print(cleared, flush=True)
            clear = capture(hp, "afterclear")
            c = model("diskreader", directory, expected=512)
            assert parity(b, c) == 0
            disk = capture(hp, "afterdisk")
            assert (
                counter(disk, "lmcache_mp_lookup_hit_l2_tokens_total")
                - counter(clear, "lmcache_mp_lookup_hit_l2_tokens_total")
                == 512
            )
            assert (
                counter(disk, "lmcache_mp_l2_load_completed_requests_total")
                - counter(clear, "lmcache_mp_l2_load_completed_requests_total")
                == 2
            )
            other = model("different", directory, namespace="fixture-v2", expected=0)
            parity(cold, other)
            # Insert an obsolete frame under a real key in a separate namespace.
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(10)
                sock.connect(str(directory / "bridge.sock"))
                sock.sendall(struct.pack("!4sI32s", b"XPP1", FRAME_BYTES, digest))
                sock.sendall(bytes(FRAME_BYTES))
                assert sock.recv(4, socket.MSG_WAITALL) == b"OKAY"
            hits = counter(
                capture(hp, "beforestale"), "lmcache_mp_lookup_hit_l1_tokens_total"
            )
            assert (
                parity(
                    cold, model("stale", directory, namespace="obsolete", expected=0)
                )
                == 0
            )
            assert (
                counter(
                    capture(hp, "afterstale"), "lmcache_mp_lookup_hit_l1_tokens_total"
                )
                == hits + 256
            )
            assert fallback("stale")["store_error"] == 1

            # Hold the service past the worker deadline, then drop it entirely.
            peak_rss(sidecar, "before outage")
            server.send_signal(signal.SIGSTOP)
            try:
                assert (
                    parity(
                        cold, model("stalled", directory, expected=0, timeout_ms=100)
                    )
                    == 0
                )
                reasons = fallback("stalled")
                assert reasons["timeout"] + reasons["store_error"] == 1
            finally:
                server.send_signal(signal.SIGCONT)
            server.terminate()
            server.wait(timeout=30)
            assert (
                parity(cold, model("offline", directory, expected=0, timeout_ms=250))
                == 0
            )
            # Same bridge, same endpoints, empty manager. Re-register, then
            # prove ordinary prefill publishes new chunks for the next reader.
            with run("restarted", manager) as restarted:
                ready(restarted, hp, "/lmc_version")
                deadline = time.monotonic() + 60
                while (
                    "ready 8391424"
                    not in Path("sidecar.log")
                    .read_text()
                    .split("manager unavailable:")[-1]
                    or "manager unavailable:" not in Path("sidecar.log").read_text()
                ):
                    if sidecar.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError("no re-registration")
                    time.sleep(0.2)
                assert parity(cold, model("rewarm", directory, expected=0)) == 0
                assert fallback("rewarm")["miss"] == 1
                assert parity(split, model("recovered", directory, expected=512)) == 0
                peak_rss(sidecar, "after recovery")
                sidecar.terminate()
                sidecar.wait(timeout=20)


def fallback(label):
    return json.loads(Path(label + ".stats").read_text())["external_prefix"][
        "fallbacks"
    ]


def sample_key(folder, cold):
    # Observe one lookup from an empty APC without encoding keys in Python.
    directory = folder / "sample"
    directory.mkdir()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(directory / "bridge.sock"))
            listener.listen(1)
            listener.settimeout(150)
            result = pool.submit(
                model, "capture", directory, namespace="obsolete", expected=0
            )
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(5)
                op, size, digest = struct.unpack(
                    "!4sI32s", conn.recv(40, socket.MSG_WAITALL)
                )
                assert op == b"XPG1" and size == FRAME_BYTES
                conn.sendall(b"MISS")
        assert parity(cold, result.result()) == 0
        return digest


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to enable parity assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binary = args.server.resolve(strict=True)
    MODEL = args.model.resolve(strict=True)
    os.umask(0o077)
    args.output.mkdir(mode=0o700)
    os.chdir(args.output)
    os.environ["LMCACHE_TRACK_USAGE"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        experiment(Path(tmp))
