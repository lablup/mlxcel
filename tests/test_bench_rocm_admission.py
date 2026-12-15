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

"""Offline tests for the guarded ROCm admission replay."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_rocm_admission as bench  # noqa: E402


class TestAdmission(unittest.TestCase):
    def test_probe_is_distinct_from_client_latency(self):
        text = """unrelated queue_depth=9
        DEBUG mlxcel::admission_probe: admission_wake expected=0 received=4 queue_depth=3
        DEBUG mlxcel::admission_probe: admission_prefill \x1b[3mwait_us\x1b[0m=51"""
        self.assertEqual(bench.probe(text), [
            dict(expected=0, received=4, queue_depth=3), dict(wait_us=51)])
        self.assertEqual(bench.probe("server without probe"), [])

    def test_client_rejects_incomplete_stream(self):
        response = dict(output_tokens=6, input_tokens=32, stop="limit",
                        truncated=False, token_ids=[1] * 6, ttft_ms=15)
        with patch.object(bench, "stream", return_value=response):
            with bench.ThreadPoolExecutor(1) as pool:
                args = (pool, 0, [{}], [0], Path("/dev/null"))
                self.assertEqual(bench.trace(*args)["ids"], [[1] * 6])
                response["token_ids"].pop()
                with self.assertRaises(ValueError):
                    bench.trace(*args)

    def test_pairs_by_run_and_case(self):
        ref = dict(case="cold", gap=5000, run=1, ids=[[1]], ttft_ms=[15], tok_s=8, events=[])
        alt = dict(ref, gap=0, ids=[[2]], ttft_ms=[7], tok_s=9)
        row = next(bench.summarize([alt, ref, dict(ref, run=2), dict(alt, run=2, tok_s=7)]))
        self.assertEqual(row["changed_streams"], 2)
        self.assertEqual(row["tok_s"], [7, 8, 9])
        self.assertEqual(row["wait_us"], {})
        with self.assertRaises(ValueError):
            list(bench.summarize([ref, dict(alt, run=2)]))
        with self.assertRaises(ValueError):
            list(bench.summarize([ref, ref]))


if __name__ == "__main__":
    unittest.main()
