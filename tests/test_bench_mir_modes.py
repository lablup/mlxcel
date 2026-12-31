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

"""Tests for the MIR benchmark CLI and fixed-length decode comparison."""
import argparse
import csv
import io
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import bench_mir_modes as bench


AR = """Runtime device: GPU
[Profile Results]
  Prompt tokens:    10
  Generated tokens: 4
  Prefill:          321.00 ms (31.15 tok/s)
  Decode:           150.00 ms (20.00 tok/s)
[token ids (4): 1 2 3 4]
"""
MIR = """[Generated 4 tokens in 0.10s = 40.00 tok/s]
[MIR Profile]
  Prompt: 10 tokens in 0.345s = 28.99 tok/s
  Block length: 16
  Tokens per pass: 2.00
[token ids (4): 1 2 3 4]
"""


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        chip = patch.object(bench, "chip_name", return_value="Apple M5 Max")
        self.chip_name = chip.start()
        self.addCleanup(chip.stop)

    def test_device_without_a_chip_name(self):
        self.chip_name.return_value = None
        args = argparse.Namespace(binary="mlxcel", bench_decode=False, tokens=4, cooldown=0)
        done = subprocess.CompletedProcess([], 0, AR, "")
        with patch("subprocess.run", return_value=done):
            self.assertEqual(bench.run(args, "mir", "test", "ar", None).device, "GPU")

    def test_profile(self):
        self.assertEqual(bench.parse_profile(AR, "ar")[0], 20)
        self.assertEqual(bench.parse_profile(MIR, "diffusion")[2:4], (2, "16"))
        with self.assertRaises(ValueError):
            bench.parse_profile(AR, "linear_speculative")

    def test_warmed_benchmark(self):
        def generate(command, **kwargs):
            self.assertIn("--ignore-eos", command)
            self.assertNotIn("generate", command)
            self.assertEqual(command[command.index("--warmup-tokens") + 1], "32")
            text = "  Block length: 16\n  Tokens per pass: 2.00\n" + AR
            return subprocess.CompletedProcess(command, 0, text, "")

        argv = ["bench", "mlxcel-bench-decode", "mir", "--blocks", "default", "--bench-decode",
                "--prompt", "test", "--warmup-tokens", "32", "--tokens", "4"]
        with patch("sys.argv", argv), patch("subprocess.run", generate), redirect_stdout(io.StringIO()):
            bench.main()
            argv[-1] = "5"
            with self.assertRaisesRegex(SystemExit, "expected 5 tokens"):
                bench.main()

    def test_comparison(self):
        def generate(command, **kwargs):
            self.assertIn("--profile", command)
            self.assertNotIn("--diffusion-block-length", command)
            self.assertEqual(command[command.index("-p") + 1], "code, please")
            mode = command[command.index("--generation-mode") + 1]
            text = AR if mode == "ar" else MIR
            if mode == "diffusion":
                text = text.replace("3 4]", "3 5]")
            return subprocess.CompletedProcess(command, 0, text, "")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.csv"
            argv = ["bench", "mlxcel", "mir", "--blocks", "default", "--baseline", "gemma",
                    "--prompt", "code, please", "--reps", "2", "--csv", str(path)]
            with patch("sys.argv", argv), patch("subprocess.run", generate), redirect_stdout(io.StringIO()):
                bench.main()
            with path.open(newline="", encoding="utf-8") as output:
                rows = list(csv.DictReader(output))
            self.assertEqual(len(rows), 8)
            self.assertEqual([row["same_as_mir_ar"] for row in rows[::2]],
                             ["yes", "yes", "prefix 3", "n/a"])
            self.assertEqual(rows[-1]["device"], "Apple M5 Max")
            self.assertEqual(rows[-1]["model"], "gemma")
            self.assertEqual(rows[-1]["mode"], "ar")


if __name__ == "__main__":
    unittest.main()
