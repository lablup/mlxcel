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

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_bench_csv.py"


def run_comparison(
    before: str,
    after: str,
    *options: str,
    before_date: str = "2026-09-09",
    after_date: str = "2026-09-09",
    before_prompt: int = 512,
    after_prompt: int = 512,
    other_csvs: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as temp_dir:
        header = "model,decode_tok_s,prompt_tokens,date\n"
        for name, prompt, date in ((before, before_prompt, before_date), (after, after_prompt, after_date)):
            (Path(temp_dir) / name).write_text(header + f"qwen3-0.6b,100,{prompt},{date}\n", encoding="utf-8")
        for index, rows in enumerate(other_csvs):
            path = Path(temp_dir) / "benchmarks" / f"cuda_gb10_other_{index}.csv"
            path.parent.mkdir(exist_ok=True)
            path.write_text(header + rows, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--before", before, "--after", after, *options],
            cwd=temp_dir,
            capture_output=True,
            text=True,
        )


class SupersededPromptTests(unittest.TestCase):
    def compare(self, *csvs: str, options: tuple[str, ...] = ()) -> str:
        result = run_comparison(
            "cuda_gb10_before.csv", "cuda_gb10_after.csv", *options,
            before_date="2026-09-01", after_date="2026-09-09",
            before_prompt=100, after_prompt=105, other_csvs=csvs,
        )
        result.check_returncode()
        self.assertIn("pairs 1 ", result.stdout)
        return result.stdout

    def test_uses_baseline_prompt_and_honors_tolerance_boundary(self) -> None:
        for options, limit in (((), 110), (("--prompt-tolerance", "0.20"), 120)):
            with self.subTest(options=options):
                output = self.compare(f"qwen3-0.6b,150,{limit},2026-09-03\n", options=options)
                self.assertIn("WARNING: 1 of the 1 baselines", output)
                output = self.compare(f"qwen3-0.6b,150,{limit + 1},2026-09-03\n", options=options)
                self.assertNotIn("WARNING:", output)

    def test_longer_prompt_cannot_mask_a_comparable_reading(self) -> None:
        comparable = "qwen3-0.6b,150,100,2026-09-03\n"
        longer = "qwen3-0.6b,200,32768,2026-09-05\n"
        for csvs in ((comparable, longer), (comparable + longer,)):
            with self.subTest(csvs=csvs):
                output = self.compare(*csvs)
                self.assertIn("150.00  (2026-09-03, cuda_gb10_other_0.csv)", output)
                self.assertNotIn("200.00", output)


class ReferenceHostTests(unittest.TestCase):
    def test_rejects_different_known_hosts_before_printing_a_summary(self) -> None:
        result = run_comparison(
            "pylm_m5max_vlm_2026-09-09.csv", "metal_m1ultra_vlm_2026-09-09.csv", "--reference"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("same host", result.stderr)
        self.assertIn("m5max", result.stderr)
        self.assertIn("m1ultra", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_accepts_different_runtimes_on_the_same_host_or_an_unknown_host(self) -> None:
        for before, after in (
            ("pylm_m5max_vlm_2026-09-09.csv", "metal_m5max_vlm_2026-09-09.csv"),
            ("pylm_strixhalo-gfx1151_2026-09-09.csv", "rocm_strixhalo-gfx1151_2026-09-09.csv"),
            ("before.csv", "cuda_gb10_2026-09-09.csv"),
            ("metal_m5max_2026-09-09.csv", "after.csv"),
            ("pylm_unknown_2026-09-09.csv", "metal_m5max_2026-09-09.csv"),
        ):
            with self.subTest(before=before, after=after):
                result = run_comparison(before, after, "--reference")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("pairs 1 ", result.stdout)

    def test_allows_cross_host_comparisons_without_reference(self) -> None:
        result = run_comparison("metal_m5max_vlm_2026-09-09.csv", "metal_m1ultra_vlm_2026-09-09.csv")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("pairs 1 ", result.stdout)

    def test_reports_harness_mismatch_first(self) -> None:
        result = run_comparison(
            "pylm_m5max_vlm_2026-09-09.csv", "metal_m1ultra_2026-09-09.csv", "--reference"
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("vlm harness", result.stderr)
        self.assertEqual(result.stdout, "")


class ReferenceDateTests(unittest.TestCase):
    def compare(self, before_date: str, after_date: str, *options: str) -> str:
        result = run_comparison(
            "before.csv", "after.csv", "--reference", *options, before_date=before_date, after_date=after_date
        )
        result.check_returncode()
        return result.stdout

    def test_accepts_one_day_across_month_and_year_boundaries(self) -> None:
        for before, after in (("2026-08-31", "2026-09-01"), ("2026-01-01", "2025-12-31")):
            with self.subTest(before=before, after=after):
                output = self.compare(before, after)
                self.assertIn("pairs 1 ", output)
                self.assertNotIn("measured more than", output)

    def test_excludes_a_pair_only_above_the_date_limit(self) -> None:
        for before, after in (("2026-08-31", "2026-09-02"), ("2026-09-02", "2026-08-31")):
            with self.subTest(before=before, after=after):
                output = self.compare(before, after)
                self.assertIn("no comparable pairs", output)
                self.assertIn("measured more than 1 day(s) apart (1)", output)

                output = self.compare(before, after, "--max-date-gap-days", "2")
                self.assertIn("pairs 1 ", output)
                self.assertNotIn("measured more than", output)

    def test_skips_gap_check_when_a_date_is_missing(self) -> None:
        for before, after in (("", "2026-09-01"), ("2026-09-01", "")):
            with self.subTest(before=before, after=after):
                self.assertIn("pairs 1 ", self.compare(before, after))

    def test_accepts_dates_with_whitespace_or_without_hyphens(self) -> None:
        for before, after in ((" 2026-09-01 ", "2026-09-02"), ("20260901", "20260902")):
            with self.subTest(before=before, after=after):
                self.assertIn("pairs 1 ", self.compare(before, after))
