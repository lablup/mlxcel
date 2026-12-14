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
"""Collect warmed SSE boundaries for an eager server. Run under rocm_gpu_guard."""
import concurrent.futures
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench_rocm_pair import make_prompt, post  # noqa: E402


def request(port, prompt):
    stamps = []
    ids = []
    with post(port, "completion", dict(prompt=prompt, temperature=0, top_k=1, top_p=1,
                                       stream=True, ignore_eos=True, cache_prompt=False,
                                       n_predict=12)) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            frame = json.loads(line[5:])
            if frame.get("stop"):
                if frame["tokens_predicted"] != 12 or frame["tokens_evaluated"] != 128:
                    raise ValueError(frame)
                return dict(times=stamps, ids=ids)
            if frame.get("tokens") or frame.get("content"):
                stamps.append(time.monotonic_ns())
                ids.extend(frame.get("tokens", []))
    raise RuntimeError("missing stop")


def collect(binary, model, dest, profile):
    dest.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(port), "--parallel", "4"]
    if profile:
        cmd = ["rocprofv3", "--kernel-trace", "--hip-trace", "--memory-copy-trace",
               "-f", "csv", "-d", str(dest), "-o", "decode", "--"] + cmd
    with (dest / "server.log").open("w") as log, subprocess.Popen(
            cmd, stdout=log, stderr=log) as proc:
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f"see {dest}/server.log")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                        break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError("server readiness")
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                for batch in (1, 4):
                    prompts = [make_prompt(port, 128, 3999 + i) for i in range(batch)]
                    for run in range(2 if profile else 6):
                        rows = list(pool.map(lambda p: request(port, p), prompts))
                        status = Path(f"/proc/{proc.pid}/status").read_text()
                        peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1])
                        (dest / f"{batch}-{run}.json").write_text(
                            json.dumps(dict(rows=rows, peak_rss_kib=peak)) + "\n")
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=18 if profile else 6)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if profile and not (dest / "decode_hip_api_trace.csv").is_file():
                raise RuntimeError(f"missing trace, see {dest}/server.log")


if __name__ == "__main__":
    # Unwind the server context if the outer GPU guard's timeout expires.
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    binary, model, output = sys.argv[1:]
    for mode in ("plain", "trace"):
        collect(binary, model, Path(output) / mode, mode == "trace")
