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
"""Fault injection at the Mooncake completion boundary; no SDK required."""

import ctypes
import socket
import sys
import unittest
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import mooncake_store
from scripts.mooncake_store import (
    STAGING,
    Chunk,
    Client,
    Conflict,
    Miss,
    StoreFailure,
    batches,
)


class MemoryStore:
    def __init__(self):
        self.objects = {}
        self.registered = set()

    def register_buffer(self, base, length):
        self.registered.add(base)
        return 0

    def unregister_buffer(self, base):
        self.registered.remove(base)
        return 0

    def batch_is_exist(self, keys):
        return [int(key in self.objects) for key in keys]

    def batch_put_from(self, keys, offsets, sizes):
        for key, p, size in zip(keys, offsets, sizes, strict=True):
            self.objects.setdefault(key, ctypes.string_at(p, size))
        return [0] * len(keys)

    def batch_get_into(self, keys, offsets, sizes):
        result = []
        for key, p, size in zip(keys, offsets, sizes, strict=True):
            obj = self.objects.get(key)
            if obj is None:
                result.append(-704)
            else:
                ctypes.memmove(p, obj, min(size, len(obj)))
                result.append(len(obj))
        return result


class StoreTests(unittest.TestCase):
    def setUp(self):
        fixtures = (
            Path(__file__).resolve().parents[1]
            / "src/distributed/external_prefix/fixtures"
        )
        self.manifest = (fixtures / "0-manifest.bin").read_bytes()
        self.shards = b"".join(
            (fixtures / f"0-layer-{i}.bin").read_bytes() for i in range(2)
        )
        self.chunk = Chunk(self.manifest[4:36], 2, len(self.shards) // 2)
        self.keys = next(batches(self.chunk, self.chunk.references(self.manifest)))[1]
        self.sdk = MemoryStore()
        self.client = Client(self.sdk)

    def tearDown(self):
        self.assertIsNone(self.client.active)
        self.assertFalse(self.sdk.registered)

    def publish(self):
        self.client.publish(self.chunk, self.manifest, self.shards)

    def test_first_writer_wins(self):
        self.publish()
        self.publish()
        other = self.shards[:-1] + bytes([self.shards[-1] ^ 1])
        changed = self.manifest[:-32] + sha256(other[self.chunk.size :]).digest()
        with self.assertRaises(Conflict):
            self.client.publish(self.chunk, changed, other)
        seen = self.client.lookup(self.chunk)
        self.assertEqual(seen, self.manifest)
        self.assertEqual(self.client.fetch(self.chunk, seen), self.shards)

    def test_no_manifest_on_partial_write_or_failed_readback(self):
        put = self.sdk.batch_put_from

        def partial(keys, offsets, sizes):
            put(keys[:1], offsets[:1], sizes[:1])
            return [0, -1]

        self.sdk.batch_put_from = partial
        with self.assertRaises(Miss):
            self.publish()
        self.assertEqual(list(self.sdk.objects), self.keys[:1])
        self.sdk.batch_put_from = put
        self.sdk.objects[self.keys[0]] = bytes(self.chunk.size)
        with self.assertRaises(Miss):
            self.publish()
        self.assertNotIn(self.chunk.name, self.sdk.objects)

    def test_eviction_after_lookup_and_wrong_lengths(self):
        self.publish()
        seen = self.client.lookup(self.chunk)
        del self.sdk.objects[self.keys[0]]
        with self.assertRaises(Miss):
            self.client.fetch(self.chunk, seen)
        with self.assertRaises(Miss):
            self.client.lookup(self.chunk)
        for delta in [-1, 0, 1]:
            self.sdk.objects[self.keys[0]] = bytes(self.chunk.size + delta)
            with self.assertRaises(Miss):
                self.client.fetch(self.chunk, seen)

    def test_rpc_failure_short_vector_and_exception_release(self):
        self.publish()
        for result in [[self.chunk.size, -900], [self.chunk.size], []]:
            self.sdk.batch_get_into = lambda *_, value=result: value
            with self.assertRaises(StoreFailure):
                self.client.fetch(self.chunk, self.manifest)
            self.assertFalse(self.sdk.registered)

        def fail(*_):
            self.assertIsNotNone(self.client.active)
            self.assertEqual(len(self.sdk.registered), 1)
            raise RuntimeError("SDK exception")

        self.sdk.batch_get_into = fail
        with self.assertRaisesRegex(RuntimeError, "SDK exception"):
            self.client.fetch(self.chunk, self.manifest)

    def test_lookup_distinguishes_eviction_from_broken_client(self):
        self.publish()
        for result, error in [
            ([1, 0], Miss),
            ([0, -900], StoreFailure),
            ([1], StoreFailure),
            ([1, 1, 1], StoreFailure),
        ]:
            with self.subTest(result=result):
                self.sdk.batch_is_exist = lambda _, value=result: value
                with self.assertRaises(error):
                    self.client.lookup(self.chunk)
                self.assertFalse(self.sdk.registered)

    def test_mixed_read_accounts_only_completed_objects(self):
        self.publish()
        before = self.client.read_bytes
        del self.sdk.objects[self.keys[1]]
        with self.assertRaises(Miss):
            self.client.fetch(self.chunk, self.manifest)
        self.assertEqual(self.client.read_bytes - before, self.chunk.size)
        self.assertFalse(self.sdk.registered)
        self.publish()
        self.assertEqual(self.client.fetch(self.chunk, self.manifest), self.shards)

    def test_invalid_put_completions_never_commit(self):
        for result in ([0], [0, 0, 0], [-1, -900]):
            with self.subTest(result=result):
                self.sdk.batch_put_from = lambda *_, value=result: value
                before = self.client.submitted_bytes
                with self.assertRaises(StoreFailure):
                    self.publish()
                expected = len(self.shards) if len(result) == 2 else 0
                self.assertEqual(self.client.submitted_bytes - before, expected)
                self.assertFalse(self.sdk.registered)
                self.assertNotIn(self.chunk.name, self.sdk.objects)

    def test_registration_failures_stop_reuse(self):
        register = self.sdk.register_buffer
        self.sdk.register_buffer = lambda *_: -1
        with self.assertRaisesRegex(StoreFailure, "register failed"):
            self.publish()
        self.assertFalse(self.sdk.registered)
        self.assertIsNone(self.client.active)
        self.sdk.register_buffer = register
        self.sdk.unregister_buffer = lambda *_: -1
        with self.assertRaisesRegex(StoreFailure, "unregister failed"):
            self.publish()
        # On failure the buffer stays alive until the worker closes the SDK.
        self.assertEqual(self.sdk.registered, {ctypes.addressof(self.client.active)})
        with self.assertRaisesRegex(StoreFailure, "invalid staging lease"):
            self.publish()
        self.sdk.registered.clear()  # simulate SDK close
        self.client = Client(self.sdk)

    def test_multibatch_failure_stops_before_manifest(self):
        size = self.chunk.size
        chunk = Chunk(self.chunk.key, 17, size)
        shards = [bytes([i]) * size for i in range(17)]
        refs = [sha256(data).digest() for data in shards]
        manifest = (
            self.manifest[:84]
            + (17).to_bytes(4, "little")
            + self.manifest[88:128]
            + b"".join(refs)
        )
        put = self.sdk.batch_put_from

        def fail_last(keys, offsets, sizes):
            if len(keys) == 1:
                return [-1]
            return put(keys, offsets, sizes)

        self.sdk.batch_put_from = fail_last
        with self.assertRaises(Miss):
            self.client.publish(chunk, manifest, b"".join(shards))
        self.assertNotIn(chunk.name, self.sdk.objects)
        self.assertEqual(len(self.sdk.objects), 16)
        self.assertEqual(self.client.read_bytes, 16 * size)
        self.assertEqual(self.client.submitted_bytes, 17 * size)
        self.assertFalse(self.sdk.registered)
        self.sdk.batch_put_from = put
        self.client.publish(chunk, manifest, b"".join(shards))
        self.assertEqual(
            self.client.fetch(chunk, self.client.lookup(chunk)), b"".join(shards)
        )

    @unittest.skipUnless(sys.platform == "linux", "Linux bridge uses SCM_RIGHTS")
    def test_shutdown_during_read_drains_lease_before_worker_exit(self):
        with patch.dict(sys.modules, mooncake_store=mooncake_store):
            from scripts import mooncake_bridge as bridge

        self.publish()
        read = self.sdk.batch_get_into
        supervisor, control = socket.socketpair()
        caller, peer = socket.socketpair()
        with supervisor, control, caller, peer:
            supervisor.settimeout(2)
            control.settimeout(2)
            caller.settimeout(2)
            socket.send_fds(supervisor, [b"Q"], [peer.fileno()])
            chunk = self.chunk
            caller.sendall(
                bridge.HEADER.pack(b"MCL1", chunk.key, chunk.layers, chunk.size)
            )

            def shutdown(keys, offsets, sizes):
                self.assertEqual(supervisor.recv(1), b"R")
                supervisor.close()
                self.assertEqual(self.sdk.registered, set(offsets))
                return read(keys, offsets, sizes)

            self.sdk.batch_get_into = shutdown
            with patch.object(bridge, "connected", return_value=nullcontext(self.sdk)):
                bridge.worker(control, SimpleNamespace(port=1, owner_mib=0))
            self.assertFalse(self.sdk.registered)
            self.assertEqual(bridge.receive(caller, 4), b"OKAY")
            self.assertEqual(bridge.receive(caller, len(self.manifest)), self.manifest)

    def test_batch_bounds(self):
        for n, size, expected in [(17, 144, [16, 1]), (3, STAGING // 2, [2, 1])]:
            chunk = Chunk(bytes(32), n, size)
            groups = list(batches(chunk, [bytes(32)] * n))
            self.assertEqual([len(keys) for _, keys, _ in groups], expected)
        for n, size in [(1, STAGING + 1), (9, STAGING), (257, 144), (0, 144)]:
            with self.assertRaises(ValueError):
                Chunk(bytes(32), n, size)


if __name__ == "__main__":
    unittest.main()
