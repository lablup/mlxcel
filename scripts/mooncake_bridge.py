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
"""Serialize local prefix requests and isolate native Mooncake calls."""

import argparse
import fcntl
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from mooncake_store import Chunk, Client, Conflict, Miss, StoreFailure, connected

HEADER = struct.Struct("!4s32sII")
TIMEOUT = 5


def receive(peer, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = peer.recv_into(view)
        if not n:
            raise EOFError
        view = view[n:]
    return data


def handle(peer, client):
    op, key, layers, size = HEADER.unpack(receive(peer, HEADER.size))
    chunk = Chunk(key, layers, size)
    if op == b"MCL1":
        data = client.lookup(chunk)
    elif op == b"MCG1":
        data = client.fetch(chunk, receive(peer, chunk.manifest_size))
    elif op == b"MCP1":
        manifest = receive(peer, chunk.manifest_size)
        client.publish(chunk, manifest, receive(peer, layers * size))
        data = b""
    else:
        raise ValueError("unknown operation")
    peer.sendall(b"OKAY")
    peer.sendall(data)


def worker(control, args):
    with connected(args.port, args.owner_mib << 20) as sdk:
        client = Client(sdk)
        while True:
            try:
                control.sendall(b"R")
            except ConnectionError:
                # Shutdown can close the control socket during an SDK call.
                # The lease has drained; leave through normal SDK teardown.
                return
            if args.owner_mib:
                try:
                    control.recv(1)
                except ConnectionError:
                    pass
                return
            _, fds, _, _ = socket.recv_fds(control, 1, 1)
            if not fds:
                return
            with socket.socket(fileno=fds[0]) as peer:
                peer.settimeout(TIMEOUT)
                try:
                    try:
                        handle(peer, client)
                    except Conflict:
                        peer.sendall(b"CONF")
                    except (ValueError, Miss):
                        peer.sendall(b"MISS")
                except (EOFError, ConnectionError, TimeoutError):
                    pass
                finally:
                    print(
                        f"read_bytes={client.read_bytes} submitted_bytes={client.submitted_bytes} "
                        f"active_leases={int(client.active is not None)}",
                        flush=True,
                    )


def ready(control):
    if control.recv(1) != b"R":
        raise ConnectionError("SDK worker unavailable")


@contextmanager
def supervised():
    # A Python timeout alone cannot interrupt a blocking native RPC. Only
    # replace the worker after reaping it, including on a stuck SDK close.
    control, child = socket.socketpair()
    with control, child:
        fd = child.fileno()
        proc = subprocess.Popen(
            [sys.executable, __file__, *sys.argv[1:], "--control", str(fd)],
            pass_fds=(fd,),
        )
        child.close()
        try:
            control.settimeout(TIMEOUT + 1)
            ready(control)
            yield control
        finally:
            control.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print("SDK teardown timed out, terminating child", file=sys.stderr)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


@contextmanager
def listen(directory):
    euid = os.geteuid()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != euid
        or info.st_mode & 0o077
    ):
        raise ValueError("expected a private, owner-only directory")
    canonical = directory.resolve(strict=True)
    for ancestor in canonical.parents:
        ameta = ancestor.lstat()
        if stat.S_ISLNK(ameta.st_mode) or not stat.S_ISDIR(ameta.st_mode):
            raise ValueError("socket directory ancestor must be a real directory")
        if ameta.st_uid not in (euid, 0):
            raise ValueError("socket directory ancestor must be owned by this user or root")
        if ameta.st_mode & 0o022 and not (
            ameta.st_uid == 0 and (ameta.st_mode & stat.S_ISVTX)
        ):
            raise ValueError("socket directory ancestor must not be group/world writable")
    path = canonical / "mooncake.sock"
    lock_fd = os.open(
        canonical / "mooncake.lock",
        os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW,
        0o600,
    )
    with (
        os.fdopen(lock_fd, "a") as lock,
        socket.socket(socket.AF_UNIX) as server,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket():
            path.unlink()
        old_umask = os.umask(0o077)
        try:
            server.bind(str(path))
        finally:
            os.umask(old_umask)
        try:
            server.listen(64)
            yield server
        finally:
            path.unlink(missing_ok=True)


def serve(args):
    if args.control is not None:
        with socket.socket(fileno=args.control) as control:
            try:
                worker(control, args)
            except StoreFailure as error:
                raise SystemExit(str(error)) from error
    elif args.owner_mib:
        with supervised() as control:
            print("segment ready", flush=True)
            control.settimeout(None)
            control.recv(1)
            raise StoreFailure("segment owner exited")
    else:
        with listen(args.directory) as listener:
            while True:
                running = False
                try:
                    with supervised() as control:
                        running = True
                        print(
                            "Mooncake Store TCP, registered host staging ready",
                            flush=True,
                        )
                        while True:
                            peer, _ = listener.accept()
                            with peer:
                                socket.send_fds(control, [b"Q"], [peer.fileno()])
                                ready(control)
                except (ConnectionError, TimeoutError) as error:
                    # No SDK connection: fail the next request locally, then
                    # attempt a fresh setup. Never spin on an offline master.
                    print(error, file=sys.stderr)
                    if not running:
                        peer, _ = listener.accept()
                        peer.close()


def stop(*_):
    raise SystemExit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--owner-mib", type=int, default=0)
    mode.add_argument("--directory", type=Path)
    parser.add_argument("--control", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not 1 <= options.port <= 65535:
        parser.error("expected port in 1..65535")
    if options.directory is None and not 64 <= options.owner_mib <= 65536:
        parser.error("expected 64..65536 MiB")
    if options.control is None:
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    else:
        # Service stops and Ctrl-C can target the whole group. Let the
        # supervisor close the control socket and drain the current lease.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    serve(options)
