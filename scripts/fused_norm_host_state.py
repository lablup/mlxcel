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
"""Per-run host state for `oxide_fused_norm_rounds.py` (#3586).

Each measured process gets one `host-state.csv` row that says whether the host
was idle while it ran, so `summarize` can drop a round instead of a reader
having to trust that it was. The pre-run gate reuses the process lists of
`bench_hostgate.py` (compilers, the CI runner's job executor, foreign model
processes, the NVRM and MemAvailable trip wires) rather than keeping a second
copy, and adds the two conditions this host showed it needs: the GPU lock must
be free, and the one-minute load must be under `--max-load` (another project's
test binary once held 16 of the 20 cores with no compiler in sight).

During the run a sampler thread looks once a second at the CI job executor
(`Runner.Worker`), at foreign GPU users, at compiler-like processes and at the
one-minute load. A foreign GPU user is a `gpu-lock` holder other than this
run's tag, a foreign model process, or a CUDA compute process other than the
measured one (`nvidia-smi --query-compute-apps`). The lock holder counts only
while the measured process is alive and after it was seen holding the lock:
before that the process is queued on the lock and runs nothing, and after it
exits the next queued job takes the lock, so a sample there would describe
another job, not contention with this one (`gpu-lock run` execs the command,
so the measured pid is the lock holder's). A run is idle when no sample saw a
CI job, a foreign GPU user or a compiler, and the load never exceeded
`--max-load`.
"""
import csv
import datetime
import os
import platform
import subprocess
import threading
import time

import bench_hostgate as gate

FIELDS = ["model", "arm", "round", "cell", "started_utc", "ended_utc", "load1_start",
          "load1_end", "load1_max", "kernel", "driver", "mlx_cuda_architectures",
          "ci_job_samples", "foreign_gpu_samples", "busy_samples", "samples",
          "nvrm_total_start", "nvrm_total_end", "idle"]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load1():
    return os.getloadavg()[0]


def driver_version():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.splitlines()[0].strip() if out else ""


def lock_holder():
    """The `gpu-lock status` line: `free`, or `<pid> <time> <mode> <tag>`."""
    try:
        return subprocess.run(["gpu-lock", "status"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def foreign_lock(tag):
    holder = lock_holder()
    if holder == "free":
        return False
    parts = holder.split()
    return not (len(parts) >= 4 and parts[3] == tag)


def compute_pids():
    """PIDs of CUDA compute processes, or an empty set if nvidia-smi fails."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return {int(x) for x in out.split() if x.strip().isdigit()}


def wait_idle(tag, max_load, samples, interval, max_wait_s, log):
    """Block until `samples` consecutive checks see an idle host; bounded.

    Raises SystemExit after `max_wait_s` instead of starting a run that
    `summarize` would have to drop anyway. The NVRM and memory trip wires come
    from `bench_hostgate` unchanged; the driver one never decays and raises."""
    waited = 0.0
    quiet = 0
    while quiet < samples:
        reasons = []
        if gate.ci_job_running():
            reasons.append("Runner.Worker")
        reasons += gate.busy_procs() + gate.foreign_model_procs()
        if foreign_lock(tag):
            reasons.append(f"gpu-lock: {lock_holder()}")
        if load1() > max_load:
            reasons.append(f"load1 {load1():.2f} > {max_load}")
        if reasons:
            quiet = 0
            if int(waited) % 60 == 0:
                print(f"  [gate] waiting: {', '.join(reasons)}", file=log, flush=True)
        else:
            quiet += 1
        if quiet < samples:
            time.sleep(interval)
            waited += interval
        if waited > max_wait_s:
            raise SystemExit(f"host did not go idle within {max_wait_s} s; stopping "
                             "(rerun from this round once it is quiet)")
    gate.driver_gate(log=log)
    gate.mem_gate(log=log, max_wait_s=max_wait_s)
    return waited


class Sampler:
    """One-second samples of host activity while the measured process runs."""

    def __init__(self, tag, max_load, proc):
        self.tag = tag
        self.max_load = max_load
        self.proc = proc
        self.holding = False
        self.ci = self.foreign = self.busy = self.n = 0
        self.load_max = load1()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _foreign_gpu(self):
        holder = lock_holder().split()
        mine = len(holder) >= 4 and holder[3] == self.tag
        alive = self.proc.poll() is None
        if mine and alive:
            self.holding = True
        lock = self.holding and alive and holder != ["free"] and not mine
        others = compute_pids() - {self.proc.pid}
        # Read liveness again: a process that exited during the reads above
        # released the lock, and the next job may already hold it.
        if self.proc.poll() is not None:
            return False
        return bool(lock or others or gate.foreign_model_procs())

    def _loop(self):
        while not self._stop.is_set():
            self.n += 1
            self.ci += gate.ci_job_running()
            self.foreign += self._foreign_gpu()
            self.busy += bool(gate.busy_procs())
            self.load_max = max(self.load_max, load1())
            self._stop.wait(1.0)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=30)
        return False

    def idle(self):
        return self.ci == 0 and self.foreign == 0 and self.busy == 0 \
            and self.load_max <= self.max_load


def append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def record(path, *, model, arm, round_no, cell, started, ended, load_start, sampler,
           cuda_arch, nvrm_start):
    append(path, {
        "model": model, "arm": arm, "round": round_no, "cell": cell,
        "started_utc": started, "ended_utc": ended, "load1_start": f"{load_start:.2f}",
        "load1_end": f"{load1():.2f}", "load1_max": f"{sampler.load_max:.2f}",
        "kernel": platform.release(), "driver": driver_version(),
        "mlx_cuda_architectures": cuda_arch, "ci_job_samples": sampler.ci,
        "foreign_gpu_samples": sampler.foreign, "busy_samples": sampler.busy,
        "samples": sampler.n, "nvrm_total_start": nvrm_start,
        "nvrm_total_end": gate.nvrm_counts()[1], "idle": str(sampler.idle()).lower(),
    })


def load_idle(path):
    """{(model, round): all runs idle} from a host-state CSV; empty if absent."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["model"], row["round"])
            out[key] = out.get(key, True) and row["idle"] == "true"
    return out
