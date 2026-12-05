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


class ReferenceDateTests(unittest.TestCase):
    def compare(self, before_date: str, after_date: str, *options: str) -> str:
        with tempfile.TemporaryDirectory() as temp_dir:
            for name, date in (("before.csv", before_date), ("after.csv", after_date)):
                (Path(temp_dir) / name).write_text(
                    f"model,decode_tok_s,prompt_tokens,date\nqwen3-0.6b,100,512,{date}\n",
                    encoding="utf-8",
                )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--before",
                    "before.csv",
                    "--after",
                    "after.csv",
                    "--reference",
                    *options,
                ],
                cwd=temp_dir,
                capture_output=True,
                text=True,
                check=True,
            )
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
