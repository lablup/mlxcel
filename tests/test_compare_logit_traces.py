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
        reference = [(0, 0), (0, 1)]
        with tempfile.TemporaryDirectory() as temp_dir:
            for name, coordinates, bos in (
                ("ref.tsv", reference, ref_bos),
                ("cand.tsv", candidate, cand_bos),
            ):
                header = f"# bos_anchor\t{bos}\n" if bos is not None else ""
                rows = "".join(f"{chunk}\t{pos}\t7\t0.5\t7,8\t3,0\n" for chunk, pos in coordinates)
                (Path(temp_dir) / name).write_text(
                    header + rows,
                    encoding="utf-8",
                )
            return subprocess.run(
                [sys.executable, str(SCRIPT), "ref.tsv", "cand.tsv"],
                cwd=temp_dir,
                capture_output=True,
                text=True,
            )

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
