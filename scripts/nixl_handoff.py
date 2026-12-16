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

"""One native handoff, one disposable NIXL/UCX agent, one host registration.

Run only as a worker child. The parent relays a bounded descriptor over
authenticated control, not the KV bytes. The source waits for import ACK.
An ambiguous failure destroys the whole address space without returning
memory to an allocator or running destructors on an outstanding request.
"""

import ctypes
import hashlib
from pathlib import Path
from importlib.metadata import version
import os
import secrets
import signal
import struct
import sys
import time

LIMIT = 64 << 20
MAX_DESCRIPTOR = 8192
HEADER = struct.Struct("!QQ")


def require(condition):
    if not condition:
        raise ValueError("invalid NIXL handoff")


def read_exact(stream, length):
    data = stream.read(length)
    require(len(data) == length)
    return data


def run():
    # Bound even a stopped or unresponsive registration if the worker dies.
    # Check the original parent again after arming to close the startup race.
    parent = int(os.environ["MLXCEL_NIXL_PARENT"])
    libc = ctypes.CDLL(None)
    libc.prctl.argtypes = (
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    )
    libc.prctl.restype = ctypes.c_int
    require(libc.prctl(1, signal.SIGKILL, 0, 0, 0) == 0)  # PR_SET_PDEATHSIG
    require(os.getppid() == parent)
    role, size = sys.argv[1:]
    size = int(size)
    require(role in ("source", "read") and 0 < size <= LIMIT)
    # Keep native library diagnostics out of the binary reply.
    reply = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    stream = sys.stdin.buffer
    os.environ.update(UCX_TLS="tcp,cuda_copy", UCX_NET_DEVICES="lo")
    require(version("nixl-cu13") == "1.6.0")
    from nixl_cu13 import nixl_agent, nixl_agent_config

    if role == "read":
        length, = struct.unpack("!I", read_exact(stream, 4))
        require(HEADER.size < length <= MAX_DESCRIPTOR)
        remote_ptr, remote_size = HEADER.unpack(read_exact(stream, HEADER.size))
        require(remote_size == size and 0 < remote_ptr <= (1 << 64) - size)
        metadata = read_exact(stream, length - HEADER.size)

    agent = nixl_agent(secrets.token_hex(16), nixl_agent_config(backends=["UCX"]))
    # This wheel contains two UCX plugins. Check what was actually mapped,
    # not an adjacent copy that the dynamic loader did not select.
    with open("/proc/self/maps") as maps:
        libs = {
            Path(parts[5])
            for line in maps
            if "/" in line and len(parts := line.rstrip("\n").split(maxsplit=5)) == 6
        }
    for prefix, digest in (
        ("libplugin_UCX.so", "62fd461ae5865576910cb63333032baa38990be256e04a49323c1941a52d516e"),
        ("libucp-", "051ad55e0e146b3b818dc41548c74c6f9402b0ea33f239f57f363bf00eeea206"),
    ):
        path, = (p for p in libs if p.name.startswith(prefix))
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest)
    buf = ctypes.create_string_buffer(size)
    ptr = ctypes.addressof(buf)
    if role == "source":
        require(stream.readinto(buf) == size)
    reg = agent.register_memory([(ptr, size, 0, "")], "DRAM", backends=["UCX"])
    if role == "source":
        descriptor = HEADER.pack(ptr, size) + agent.get_agent_metadata()
        require(len(descriptor) <= MAX_DESCRIPTOR)
        reply.write(struct.pack("!I", len(descriptor)) + descriptor)
        reply.flush()
        require(read_exact(stream, 1) == b"A")
    else:
        peer = agent.add_remote_agent(metadata)
        local = agent.get_xfer_descs([(ptr, size, 0)], "DRAM")
        remote = agent.get_xfer_descs([(remote_ptr, size, 0)], "DRAM")
        req = agent.initialize_xfer("READ", local, remote, peer, backends=["UCX"])
        require(agent.query_xfer_backend(req) == "UCX")
        deadline = time.monotonic() + 30
        state = agent.transfer(req)
        while state == "PROC" and time.monotonic() < deadline:
            time.sleep(0.0005)
            state = agent.check_xfer_state(req)
        require(state == "DONE")
        req.release()
        agent.remove_remote_agent(peer)
    agent.deregister_memory(reg)
    if role == "read":
        reply.write(buf)
        reply.flush()


if __name__ == "__main__":
    signal.alarm(60)
    try:
        run()
    except BaseException as error:
        # Keep the traceback (and its registered buffers) live until _exit.
        try:
            print("NIXL handoff failed:", type(error).__name__, file=sys.stderr, flush=True)
        except OSError:
            pass
        finally:
            os._exit(1)
