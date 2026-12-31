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

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_logit_traces.py"


class TraceAlignmentTests(unittest.TestCase):
    def compare(self, candidate, *, ref_bos=None, cand_bos=None):
        def trace(coordinates, bos):
            header = f"# bos_anchor\t{bos}\n" if bos is not None else ""
            rows = "".join(f"{chunk}\t{pos}\t7\t0.5\t7,8\t3,0\n" for chunk, pos in coordinates)
            return header + rows

        return self.compare_tsv(trace([(0, 0), (0, 1)], ref_bos), trace(candidate, cand_bos))

    def compare_tsv(self, reference, candidate):
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "ref.tsv").write_text(reference, encoding="utf-8")
            (Path(temp_dir) / "cand.tsv").write_text(candidate, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), "ref.tsv", "cand.tsv"],
                cwd=temp_dir,
                capture_output=True,
                text=True,
            )

    def test_rejects_first_reference_row_without_a_top_two_gap(self):
        first = "0\t0\t7\t0.5\t7\t3\n"
        later = "2\t9\t7\t0.5\t7\t3\n"
        full = "0\t0\t7\t0.5\t7,8\t3,0\n"
        for prefix, coordinate in ((first, "(0, 0)"), (full, "(2, 9)")):
            with self.subTest(coordinate=coordinate):
                result = self.compare_tsv(prefix + later, first + later)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("reference", result.stderr)
                self.assertIn("top-two gap", result.stderr)
                self.assertIn("TOPK>=2", result.stderr)
                self.assertIn(coordinate, result.stderr)

    def test_alignment_errors_take_precedence_over_missing_reference_gap(self):
        reference = "# bos_anchor\t1\tchunks\tall\n0\t0\t7\t0.5\t7\t3\n"
        for candidate, error in (
            (reference.replace("0\t0\t7", "0\t1\t7"), "coordinates"),
            (reference.replace("7\t0.5", "8\t0.5"), "corpus token"),
            (reference.replace("1\tchunks", "2\tchunks"), "bos_anchor"),
        ):
            with self.subTest(error=error):
                result = self.compare_tsv(reference, candidate)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn(error, result.stderr)
                self.assertNotIn("TOPK", result.stderr)

    def test_accepts_top_one_candidate(self):
        result = self.compare_tsv("0\t0\t7\t0.5\t7,8\t3,0\n", "0\t0\t7\t0.5\t7\t3\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("on decided positions", result.stdout)
        self.assertIn("every position agrees", result.stdout)

    def test_rejects_two_traces_without_positions(self):
        result = self.compare_tsv("# model\tref\n", "# model\tcand\n")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("no positions to compare", result.stderr)

    def test_reports_zero_non_finite_values_and_rejects_invalid_traces(self):
        finite = "0\t0\t7\t0.5\t7,8\t3,0\n"
        result = self.compare_tsv(finite, finite)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("non-finite values", result.stdout)
        self.assertIn("reference 0", result.stdout)
        for invalid in (
            finite.replace("0.5", "nan"),
            finite.replace("3,0", "3,inf"),
        ):
            with self.subTest(invalid=invalid):
                result = self.compare_tsv(finite, invalid)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("non-finite values", result.stderr)
                self.assertIn("candidate 1", result.stderr)

    def test_rejects_equal_targets_from_different_positions_or_chunks(self):
        for candidate in ([(0, 0), (0, 2)], [(0, 0), (1, 1)]):
            with self.subTest(candidate=candidate):
                result = self.compare(candidate)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("index 1", result.stderr)
                self.assertNotIn("verdict:", result.stdout)

    def test_compares_repeated_tokens_at_matching_coordinates(self):
        result = self.compare([(0, 0), (0, 1)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("every position agrees", result.stdout)

    def test_rejects_different_bos_anchors_with_identical_rows(self):
        for candidate in ("none\tchunks\tnone", "2\tchunks\tall", "1\tchunks\tnone"):
            with self.subTest(candidate=candidate):
                result = self.compare(
                    [(0, 0), (0, 1)], ref_bos="1\tchunks\tall", cand_bos=candidate
                )
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertIn("bos_anchor", result.stderr)
                self.assertNotIn("verdict:", result.stdout)

    def test_compares_matching_or_unspecified_bos_anchors(self):
        anchored = "1\tchunks\tall"
        unanchored = "none\tchunks\tnone"
        for reference, candidate in (
            (anchored, anchored),
            (unanchored, unanchored),
            (None, anchored),
            (anchored, None),
        ):
            with self.subTest(reference=reference, candidate=candidate):
                result = self.compare([(0, 0), (0, 1)], ref_bos=reference, cand_bos=candidate)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("every position agrees", result.stdout)
