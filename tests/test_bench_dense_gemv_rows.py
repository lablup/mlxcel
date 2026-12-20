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
"""Parsing and summary for scripts/bench_dense_gemv_rows.py (issue #3774)."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bench_dense_gemv_rows.py"
spec = importlib.util.spec_from_file_location("bench_dense_gemv_rows", SCRIPT)
bench = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bench  # dataclasses resolve annotations through it
spec.loader.exec_module(bench)

PROBE = """MLXCEL_DENSE_GEMV_ROWS=unset
f16   qkv       1    0.055 ms   1.00x bitwise=true
f16   qkv       7    0.170 ms   3.09x bitwise=true
bf16  lm_head   2    0.623 ms   1.77x bitwise=false
"""

LADDER = """Server:       http://127.0.0.1:8117

conc   ok  fail  ttft_ms(mean)  ttft_ms(p95)  decode_tok_s(mean)  aggregate_tok_s
-----------------------------------------------------------------------------------
   1    1     0           45.0          45.0               180.9            180.9
   2    2     0           60.0          61.0               132.1            264.2
   4    4     0           80.0          90.0                70.9            283.8
"""


class ParseTests(unittest.TestCase):
    def test_probe_rows_are_read_and_headers_ignored(self):
        rows = bench.parse_probe(PROBE)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], bench.ProbeRow("f16", "qkv", 7, 0.170, True))
        self.assertFalse(rows[2].bitwise)

    def test_ladder_reads_aggregate_throughput(self):
        rows = bench.parse_ladder(LADDER)
        self.assertEqual([r.concurrency for r in rows], [1, 2, 4])
        self.assertEqual(rows[1].aggregate_tok_s, 264.2)

    def test_partial_ladders_are_refused(self):
        failed = LADDER.replace("   2    2     0", "   2    1     1")
        with self.assertRaises(ValueError):
            bench.parse_ladder(failed)
        with self.assertRaises(ValueError):
            bench.parse_ladder(LADDER + "    request error: timed out\n")
        with self.assertRaises(ValueError):
            bench.parse_ladder(LADDER + "HARNESS-FAILED rc=1\n")
        with self.assertRaises(ValueError):
            bench.parse_ladder("no table here")


class ArmTests(unittest.TestCase):
    def test_arm_tokens(self):
        self.assertEqual(bench.parse_arm("default"), "default")
        self.assertEqual(bench.parse_arm("0"), "0")
        for bad in ("-1", "six", "../x", ""):
            with self.assertRaises(ValueError):
                bench.parse_arm(bad)

    def test_default_arm_unsets_the_variable(self):
        base = {"PATH": "/bin", bench.ENV_VAR: "3"}
        self.assertNotIn(bench.ENV_VAR, bench.arm_env("default", base))
        self.assertEqual(bench.arm_env("0", base)[bench.ENV_VAR], "0")
        self.assertEqual(base[bench.ENV_VAR], "3")

    def test_route_chips_are_m1_and_m2_only(self):
        for brand in ("Apple M1", "Apple M1 Ultra", "Apple M2 Max"):
            self.assertTrue(bench.is_gemv_route_chip(brand), brand)
        for brand in ("Apple M3 Max", "Apple M4", "Apple M10", "Intel(R) Core(TM) i9"):
            self.assertFalse(bench.is_gemv_route_chip(brand), brand)


class SummaryTests(unittest.TestCase):
    def test_summary_takes_medians_per_arm_and_skips_warmups(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "boot1-arm-default-probe.txt").write_text(PROBE)
            (out / "boot2-arm-0-probe.txt").write_text(PROBE.replace("0.170", "0.120"))
            (out / "boot1-arm-default-m-bf16-ladder1.txt").write_text(LADDER)
            (out / "boot1-arm-default-m-bf16-ladder2.txt").write_text(LADDER.replace("264.2", "260.0"))
            (out / "boot1-arm-default-m-bf16-ladderwarmup.txt").write_text(LADDER.replace("264.2", "1.0"))
            (out / "boot2-arm-0-m-bf16-ladder1.txt").write_text(LADDER.replace("264.2", "166.5"))
            (out / "boot2-arm-0-m-bf16-ladder2.txt").write_text("HARNESS-FAILED rc=1\n")
            text = bench.summarize(out)
        self.assertIn(f"| dtype | shape | B | unset ({bench.DEFAULT_CAP}) | 0 |", text)
        self.assertIn("| f16 | qkv | 7 | 0.170 | 0.120 |", text)
        self.assertIn("| m-bf16 | 2 | 262.1 (n=2) | 166.5 (n=1) |", text)
        self.assertIn("bf16 lm_head B=2", text)
        self.assertIn("boot2-arm-0-m-bf16-ladder2.txt", text)

    def test_empty_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                bench.summarize(Path(tmp))


if __name__ == "__main__":
    unittest.main()
