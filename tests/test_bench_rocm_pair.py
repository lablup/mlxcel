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

"""Focused tests for the RDNA comparison harness. No GPU or server required."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_rocm_pair as bench  # noqa: E402


class TestPair(unittest.TestCase):
    def test_direct(self):
        result = bench.parse_direct("""
  Prompt tokens:    512
  Generated tokens: 128
  Prefill:          200.00 ms (2560.00 tok/s)
  Decode:           1270.00 ms (100.00 tok/s)
  MLX peak memory:  3.82 GB
""")
        self.assertEqual(result["pp_tok_s"], 2560)
        self.assertEqual(result["tok_s"], 100)
        self.assertEqual(result["peak_mlx_gb"], 3.82)
        with self.assertRaises(ValueError):
            bench.parse_direct("Prompt tokens: 512")

    def test_grouped_query_attention(self):
        cfg = {"head_dim": 256, "num_attention_heads": 32, "num_key_value_heads": 16}
        self.assertEqual(list(bench.geometries(cfg)), [(256, 32, 16)])
        cfg.update(global_head_dim=512, num_global_key_value_heads=4)
        self.assertEqual(list(bench.geometries({"text_config": cfg})), [(256, 32, 16), (512, 32, 4)])

    def test_stream(self):
        chunks = [{"tokens": [7]}, {"tokens": [9]}, {"stop": True, "tokens_predicted": 2,
                   "tokens_evaluated": 512, "stop_type": "limit"}]
        wire = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
        with patch.object(bench, "post", return_value=io.BytesIO(wire)), \
                patch.object(bench.time, "monotonic", side_effect=[1, 1.5, 1.75]):
            result = bench.stream(0, {})
        self.assertEqual(result["token_ids"], [7, 9])
        self.assertEqual(result["ttft_ms"], 500)
        self.assertEqual(result["tpot_ms"], 250)
        with patch.object(bench, "post", return_value=io.BytesIO(b"")):
            with self.assertRaises(ValueError):
                bench.stream(0, {})

    def test_paired_changes_exclude_unmatched_failures(self):
        rows = []
        for run in range(1, 7):
            for arm in bench.arm_order(run):
                ids = [4, 3] if arm == "after" and run == 2 else [4, 9]
                rows.append(dict(run=run, arm=arm, model="test", path="serve", sampler="greedy",
                                 clients=1, slots=4, target=512, mixed=False,
                                 tok_s={"before": 100, "after": 115, "repeat": 102}[arm],
                                 failures=int(run == 6 and arm == "before"),
                                 requests=[dict(token_ids=ids, output_tokens=2, prompt_sha256="same")]))
        result, = bench.compare(rows)
        self.assertEqual(result["pairs"], 5)
        self.assertEqual(result["greedy_mismatches"], 1)
        self.assertAlmostEqual(result["tok_s"]["null_max_pct"], 2)
        self.assertAlmostEqual(result["tok_s"]["delta_pct"], 15)
        self.assertTrue(result["tok_s"]["resolved"])
        self.assertNotEqual(bench.arm_order(1)[0], bench.arm_order(2)[0])
        self.assertFalse(next(bench.compare(rows[:3]))["tok_s"]["resolved"])

    def test_tails(self):
        self.assertEqual(bench.percentiles(range(1, 101)), {"p50": 50, "p95": 95, "p99": 99})
        self.assertEqual(bench.percentiles([]), {})


if __name__ == "__main__":
    unittest.main()
