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
"""Single-flight Mooncake Store client for the optional prefix bridge."""

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version

VERSION = "0.3.14"
MAX_BATCH = 16
STAGING = 16 << 20
MAX_CHUNK = 128 << 20


class Miss(Exception):
    """No complete, verified chunk; do not expose a partial batch."""


class Conflict(Miss):
    """The manifest key already contains a different commitment."""


class StoreFailure(Exception):
    """Discard this SDK client before serving another request."""


@contextmanager
def connected(port, segment_bytes=0):
    if version("mooncake-transfer-engine") != VERSION:
        raise StoreFailure("unexpected Mooncake version")
    from mooncake.store import MooncakeDistributedStore

    sdk = MooncakeDistributedStore()
    host = "127.0.0.1"
    if (
        sdk.setup(
            host, "P2PHANDSHAKE", segment_bytes, STAGING, "tcp", "", f"{host}:{port}"
        )
        != 0
    ):
        raise StoreFailure("setup failed")
    try:
        yield sdk
    finally:
        if sdk.close() != 0:
            raise StoreFailure("close failed")


@dataclass(frozen=True)
class Chunk:
    key: bytes
    layers: int
    size: int  # One encoded shard, including its XPS1 header.

    def __post_init__(self):
        if not (
            len(self.key) == 32
            and 1 <= self.layers <= 256
            and 136 < self.size <= STAGING
            and self.total <= MAX_CHUNK
        ):
            raise ValueError("chunk exceeds bridge limits")

    @property
    def total(self):
        return self.manifest_size + self.layers * self.size

    @property
    def manifest_size(self):
        return 128 + self.layers * 32

    @property
    def name(self):
        return "mlxcel:xpm1:" + self.key.hex()

    def references(self, manifest):
        if (
            len(manifest) != self.manifest_size
            or manifest[:36] != b"XPM1" + self.key
            or int.from_bytes(manifest[84:88], "little") != self.layers
        ):
            raise Miss("invalid manifest")
        return [manifest[i : i + 32] for i in range(128, len(manifest), 32)]


def batches(chunk, refs):
    width = min(MAX_BATCH, STAGING // chunk.size)
    for start in range(0, len(refs), width):
        hashes = refs[start : start + width]
        yield start, ["mlxcel:xps1:" + d.hex() for d in hashes], hashes


class Client:
    def __init__(self, sdk):
        self.sdk = sdk
        self.active = None
        self.read_bytes = self.submitted_bytes = 0

    @contextmanager
    def lease(self, count, size):
        length = count * size
        if self.active is not None or not (
            0 < count <= MAX_BATCH and 0 < length <= STAGING
        ):
            raise StoreFailure("invalid staging lease")
        buf = ctypes.create_string_buffer(length)
        base = ctypes.addressof(buf)
        if self.sdk.register_buffer(base, length) != 0:
            raise StoreFailure("register failed")
        self.active = buf
        try:
            # Both batch calls are synchronous completion fences. Cancellation
            # of a socket request must never unmap an in-flight SDK buffer.
            yield [base + i * size for i in range(count)]
        finally:
            if self.sdk.unregister_buffer(base) != 0:
                # Keep the allocation reachable until SDK teardown.
                raise StoreFailure("unregister failed")
            self.active = None

    def read(self, keys, size, hashes=None):
        with self.lease(len(keys), size) as offsets:
            result = self.sdk.batch_get_into(keys, offsets, [size] * len(keys))
            if len(result) != len(keys):
                raise StoreFailure("short read result vector")
            self.read_bytes += sum(n for n in result if 0 < n <= size)
            if any(n == -900 for n in result):
                raise StoreFailure("master RPC failed")
            if any(n != size for n in result):
                raise Miss("missing or wrong-sized object")
            if hashes is not None:
                for p, digest in zip(offsets, hashes, strict=True):
                    data = (ctypes.c_ubyte * size).from_address(p)
                    if sha256(data).digest() != digest:
                        raise Miss("shard digest mismatch")
            return self.active.raw

    def put(self, keys, size, data):
        if len(data) != size * len(keys):
            raise ValueError("wrong batch length")
        with self.lease(len(keys), size) as offsets:
            self.active.raw = data
            result = self.sdk.batch_put_from(keys, offsets, [size] * len(keys))
            if len(result) != len(keys):
                raise StoreFailure("short put result vector")
            self.submitted_bytes += len(data)
            if any(n == -900 for n in result):
                raise StoreFailure("master RPC failed")
            if any(n != 0 for n in result):
                raise Miss("partial publication")

    def lookup(self, chunk):
        manifest = self.read([chunk.name], chunk.manifest_size)
        refs = chunk.references(manifest)
        for _, keys, _ in batches(chunk, refs):
            result = self.sdk.batch_is_exist(keys)
            if len(result) != len(keys) or any(n < 0 for n in result):
                raise StoreFailure("lookup failed")
            if any(n != 1 for n in result):
                raise Miss("evicted shard")
        return manifest

    def fetch(self, chunk, manifest):
        # Use only the references observed at lookup, even if a new manifest
        # was published under the same key after eviction.
        refs = chunk.references(manifest)
        return b"".join(
            self.read(keys, chunk.size, hashes)
            for _, keys, hashes in batches(chunk, refs)
        )

    def publish(self, chunk, manifest, shards):
        refs = chunk.references(manifest)
        if len(shards) != chunk.size * chunk.layers:
            raise ValueError("wrong shard length")
        for start, keys, hashes in batches(chunk, refs):
            batch = shards[start * chunk.size : (start + len(keys)) * chunk.size]
            for i, digest in enumerate(hashes):
                if (
                    sha256(batch[i * chunk.size : (i + 1) * chunk.size]).digest()
                    != digest
                ):
                    raise Miss("wrong publication digest")
            self.put(keys, chunk.size, batch)
            # Duplicate puts can report success while retaining older bytes.
            self.read(keys, chunk.size, hashes)
        self.put([chunk.name], chunk.manifest_size, manifest)
        if self.read([chunk.name], chunk.manifest_size) != manifest:
            raise Conflict("conflicting publication")
