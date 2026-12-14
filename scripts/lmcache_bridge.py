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
"""Optional single-flight codec-v1 sidecar for LMCache 0.5.9 (engine driven)."""

import argparse
import json
import os
import signal
import socket
import struct
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import torch
from lmcache.v1.client.transfer_context.inline import EngineDrivenContextInline
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata

VERSION = "0.5.9"
TOKENS = 256
HEADER = struct.Struct("!4sI32s")
TIMEOUT = 5.0


def wait(future):
    return future.result(timeout=TIMEOUT)


@contextmanager
def registered(args, size):
    with urlopen(
        f"http://127.0.0.1:{args.http_port}/lmc_version", timeout=TIMEOUT
    ) as r:
        if json.load(r) != VERSION:
            raise RuntimeError("incompatible LMCache server")
    # One opaque tensor, never numerically converted. The native manifest and
    # all shard envelopes travel atomically with the KV, including BF16 bits.
    hidden = (size + 1023) // 1024
    shape = torch.Size((2, 1, TOKENS, hidden))
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[torch.float16])
    model = f"mlxcel-xpm1-{size}"
    instance = os.getpid()
    client = RequestClientFactory.create(f"grpc://127.0.0.1:{args.port}")
    try:
        if wait(client.get_chunk_size()) != TOKENS:
            raise RuntimeError("incompatible LMCache chunk size")
        payload = RegisterEngineDrivenContextPayload(
            instance_id=instance,
            model_name=model,
            world_size=1,
            block_size=16,
            num_layers=1,
            hidden_dim_size=hidden,
            dtype_str="float16",
            use_mla=False,
            chunk_size=TOKENS,
            num_physical_slots=TOKENS,
        )
        ack = wait(client.register_kv_cache_engine_driven_context(payload))
        try:
            if ack.shm_name:
                raise RuntimeError("expected inline transport")
            ctx = EngineDrivenContextInline(
                EngineDrivenContextMetadata(layout, 16, False), client, TIMEOUT
            )
            yield client, ctx, instance, model, shape
        finally:
            # Cleanup must not mask termination or the original RPC error
            # when the manager has already gone away.
            with suppress(OSError, RuntimeError):
                wait(client.unregister_kv_cache_engine_driven_context(instance))
    finally:
        client.close()


def transfer(session, digest, data):
    client, ctx, instance, model, shape = session
    # The chain digest already commits to all preceding tokens and namespace.
    # Pack it into eight synthetic IDs, zero-pad, and keep the salt constant
    # (LMCache exports it as a metric label). Never disclose prompt IDs.
    key = IPCCacheServerKey(
        model_name=model,
        world_size=1,
        worker_id=0,
        token_bytes=digest.ljust(4 * TOKENS, b"\0"),
        start=0,
        end=TOKENS,
        request_id=uuid.uuid4().hex,
        cache_salt="mlxcel-v1",
    )
    try:
        if data is not None:
            tensor = torch.frombuffer(data, dtype=torch.float16).reshape(shape)
            wait(client.prepare_store(key, instance))
            if not ctx.commit_store(key, instance, [tensor]):
                raise RuntimeError("store failed")
            return True
        wait(client.lookup(replace(key, worker_id=None), 1))
        hit = wait(client.wait_prefetch_status(key.request_id, TIMEOUT))
        if hit == 0:
            return None
        if hit != TOKENS:
            raise RuntimeError("partial LMCache object")
        valid = False
        try:
            chunks = ctx.prepare_retrieve(key, instance, 1)
            if chunks is None or len(chunks) != 1:
                raise RuntimeError("incomplete retrieve")
            chunk = chunks[0]
            if chunk.shape != shape or chunk.dtype != torch.float16:
                raise RuntimeError("invalid tensor layout")
            owned = chunk.contiguous().numpy().tobytes()
            valid = True
            return owned
        finally:
            wait(client.commit_retrieve(key, instance, not valid))
    finally:
        wait(client.end_session(key.request_id))


def receive(conn, buf):
    view = memoryview(buf)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError
        view = view[count:]


def check_registration(session):
    # gRPC can silently reconnect to a fresh manager. A plain ping or a
    # lookup miss doesn't prove that our inline layout is still registered.
    client, _, instance, _, _ = session
    rpc = "register_kv_cache_engine_driven_context"
    if not wait(client.ping_registered(instance, rpc)):
        raise RuntimeError("LMCache lost the engine registration")


def serve(listener, args, size):
    # One outstanding request. Drop the SDK context on RPC failure so that a
    # restarted manager must negotiate a fresh registration before the next hit.
    while True:
        try:
            with registered(args, size) as session:
                check_registration(session)
                print("ready", size, "LMCache", VERSION, flush=True)
                while True:
                    try:
                        conn, _ = listener.accept()
                    except TimeoutError:
                        check_registration(session)
                        continue
                    with conn:
                        conn.settimeout(TIMEOUT)
                        header = bytearray(HEADER.size)
                        try:
                            receive(conn, header)
                            op, length, digest = HEADER.unpack(header)
                            if op not in (b"XPG1", b"XPP1") or length != size:
                                continue
                            data = None
                            if op == b"XPP1":
                                data = bytearray(session[-1].numel() * 2)
                                receive(conn, memoryview(data)[:size])
                        except (EOFError, OSError):
                            continue
                        start = time.monotonic()
                        check_registration(session)
                        result = transfer(session, digest, data)
                        print(
                            op.decode(),
                            "miss" if result is None else "ok",
                            round((time.monotonic() - start) * 1000, 2),
                            "ms",
                            flush=True,
                        )
                        try:
                            conn.sendall(b"MISS" if result is None else b"OKAY")
                            if isinstance(result, bytes):
                                conn.sendall(memoryview(result)[:size])
                        except OSError:
                            pass  # The worker's deadline won.
                        finally:
                            del result, data
        except (OSError, RuntimeError, ValueError) as exc:
            print(
                "manager unavailable:", type(exc).__name__, str(exc)[:160], flush=True
            )
            time.sleep(1)


def terminate(signum, frame):
    # Unwind the registration and socket context managers on service stop.
    raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--http-port", type=int, required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument(
        "--kv-width", type=int, required=True, help="KV heads times head dimension"
    )
    args = parser.parse_args()
    if version("lmcache") != VERSION:
        parser.error("requires lmcache==0.5.9")
    size = 128 + args.layers * (32 + 136 + 4 * TOKENS * args.kv_width)
    if not (1 <= args.layers <= 256 and args.kv_width > 0 and size <= 128 << 20):
        parser.error("unsupported geometry or encoded chunk larger than 128 MiB")
    signal.signal(signal.SIGTERM, terminate)
    os.umask(0o077)
    args.directory.mkdir(mode=0o700, exist_ok=True)
    meta = args.directory.stat()
    if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        parser.error("socket directory must be private (0700) and owned by this user")
    path = args.directory / "bridge.sock"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        try:
            listener.listen(4)
            listener.settimeout(1.0)
            serve(listener, args, size)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
