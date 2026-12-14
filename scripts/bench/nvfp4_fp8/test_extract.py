# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import struct
import tempfile
import unittest
from pathlib import Path

from extract import read_tensor


class GateFixture(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.shard = Path(root.name) / "example.safetensors"
        header = json.dumps(
            {"s": {"shape": [], "dtype": "F32", "data_offsets": [0, 4]}}
        ).encode()
        self.shard.write_bytes(struct.pack("<Q", len(header)) + header + b"ABCD")

    def test_reads_bytes_at_declared_offset(self):
        self.assertEqual(read_tensor(self.shard, "s", "F32", [], 4), b"ABCD")

    def test_rejects_mismatched_metadata(self):
        for dtype, shape, width in (("U8", [], 4), ("F32", [1], 4), ("F32", [], 1)):
            with self.assertRaises(ValueError):
                read_tensor(self.shard, "s", dtype, shape, width)

    def test_rejects_truncated_shard(self):
        self.shard.write_bytes(self.shard.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_tensor(self.shard, "s", "F32", [], 4)


if __name__ == "__main__":
    unittest.main()
