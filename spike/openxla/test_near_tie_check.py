#!/usr/bin/env python3
"""Model-free tests for the near-tie judge (issues #3343 and #4248)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import near_tie_check as nt

# A fake vocabulary: id -> text piece. Decoding concatenates the pieces.
VOCAB = {1: "The", 2: " cat", 3: " sat", 4: "\n", 5: "there", 6: " dog"}


def decode(ids: list[int]) -> str:
    return "".join(VOCAB[i] for i in ids)


REF = [1, 2, 3, 4]


def side(*top: tuple[int, float], cap: float | None = None) -> dict:
    """A recorded stream whose step 2 has these best candidates."""
    empty: list = []
    return {
        "ref_token_ids": REF,
        "ref_top5_ids": [empty, empty, [i for i, _ in top], empty],
        "ref_top5_logits": [empty, empty, [v for _, v in top], empty],
        "final_logit_softcap": cap,
    }


# The oracle picks 3 and the stream 6, almost level on both sides.
ORACLE = side((3, 19.0), (6, 18.99), (5, 17.9))
STREAM = side((6, 19.0), (3, 18.98), (5, 17.9))


def judge(oracle: dict, stream: dict | None, got: int = 6) -> int:
    return nt.judge(oracle, stream, got, 2, nt.DEFAULT_NEAR_TIE_MARGIN)[0]


class IdsPathTests(unittest.TestCase):
    def test_exact_and_shorter_stream_are_exact(self) -> None:
        self.assertIsNone(nt.first_divergence_ids(REF, REF))
        self.assertIsNone(nt.first_divergence_ids([1, 2], REF))

    def test_first_divergence_index(self) -> None:
        self.assertEqual(nt.first_divergence_ids([1, 2, 6, 4], REF), 2)


class TextPathTests(unittest.TestCase):
    def test_matching_text_is_exact(self) -> None:
        self.assertEqual(nt.first_divergence_text("The cat sat\n", REF, decode), (None, 3))

    def test_text_that_stops_inside_a_token_is_exact(self) -> None:
        self.assertEqual(nt.first_divergence_text("The cat", REF, decode), (None, 2))

    def test_divergence_on_a_word_boundary(self) -> None:
        index, _ = nt.first_divergence_text("The cat dog", REF, decode)
        self.assertEqual(index, 2)

    def test_divergence_inside_a_word_is_ambiguous(self) -> None:
        # Oracle "The" + " cat"; the stream "Thecats" could be one longer token.
        with self.assertRaises(nt.AmbiguousDivergence):
            nt.first_divergence_text("Thecats", [1, 2], decode)

    def test_empty_text_compares_nothing(self) -> None:
        self.assertEqual(nt.first_divergence_text("", REF, decode), (None, 0))

    def test_strip_mlxcel_cli(self) -> None:
        out = "banner\nPROMPT cat sat\n[Generated 3 tokens]\n"
        self.assertEqual(nt.strip_mlxcel_cli(out, "PROMPT"), " cat sat")
        with self.assertRaises(ValueError):
            nt.strip_mlxcel_cli("banner", "PROMPT")


class JudgeTests(unittest.TestCase):
    """The cases of `src/lib/mlxcel-xla/src/divergence_tests.rs`."""

    def test_exact(self) -> None:
        self.assertEqual(nt.judge(ORACLE, None, None, None, 0.05)[0], nt.EXIT_EXACT)

    def test_a_tie_on_both_sides_is_a_near_tie(self) -> None:
        self.assertEqual(judge(ORACLE, STREAM), nt.EXIT_NEAR_TIE)

    def test_equal_logits_are_a_near_tie(self) -> None:
        oracle = side((3, 19.0), (6, 19.0))
        stream = side((6, 19.0), (3, 19.0))
        self.assertEqual(judge(oracle, stream), nt.EXIT_NEAR_TIE)

    def test_malformed_candidates_are_not_judged(self) -> None:
        for first, second in ((3, 6), (6, 3)):
            for ids, logits in (
                ([first, second], [18.99, 19.0]),
                ([first, second], [19.0, 19.0000001]),
                ([first, second, 5], [19.0, 18.99, 20.0]),
                ([first, second, 5], [19.0, 18.99]),
                ([first, second], [19.0, 18.99, 17.9]),
                ([first, second, 5], [19.0, 18.99, -math.inf]),
            ):
                with self.subTest(ids=ids, logits=logits):
                    bad = side()
                    bad["ref_top5_ids"][2] = ids
                    bad["ref_top5_logits"][2] = logits
                    oracle, stream = (bad, STREAM) if first == 3 else (ORACLE, bad)
                    self.assertEqual(judge(oracle, stream), nt.EXIT_MISMATCH)

    def test_a_tie_on_one_side_needs_analysis(self) -> None:
        sure = side((3, 24.0), (6, 18.0), (5, 17.9))
        self.assertEqual(judge(sure, STREAM), nt.EXIT_MISMATCH)
        self.assertEqual(judge(ORACLE, side((6, 24.0), (3, 18.0))), nt.EXIT_MISMATCH)

    def test_different_candidates_need_analysis(self) -> None:
        other = side((3, 19.0), (5, 18.99), (6, 18.98))
        self.assertEqual(judge(other, STREAM), nt.EXIT_MISMATCH)
        self.assertEqual(judge(ORACLE, STREAM, got=5), nt.EXIT_MISMATCH)

    def test_missing_or_malformed_logits_are_not_judged(self) -> None:
        nan = side((6, float("nan")), (3, 1.0))
        malformed = {**ORACLE, "ref_top5_logits": "nope"}
        for oracle, stream in (
            (ORACLE, None),
            ({"ref_token_ids": REF}, STREAM),
            (ORACLE, nan),
            (malformed, STREAM),
        ):
            status, message = nt.judge(oracle, stream, 6, 2, 0.05)
            self.assertEqual(status, nt.EXIT_MISMATCH)
            self.assertIn("NOT JUDGED", message)

    def test_the_logit_cap_is_undone(self) -> None:
        def cap(x: float) -> float:
            return 30 * math.tanh(x / 30)

        def pair(cap_value: float | None) -> tuple[dict, dict]:
            best, second = cap(24.08), cap(24.0)
            return (
                side((3, best), (6, second), cap=cap_value),
                side((6, best), (3, second), cap=cap_value),
            )

        self.assertEqual(judge(*pair(None)), nt.EXIT_NEAR_TIE)
        self.assertEqual(judge(*pair(30.0)), nt.EXIT_MISMATCH)

    def test_saturated_logits_are_not_a_tie(self) -> None:
        for top in (30.0, 29.98, 27.0):
            sides = side((3, top), (6, top), cap=30.0), side((6, top), (3, top), cap=30.0)
            self.assertEqual(judge(*sides), nt.EXIT_MISMATCH, top)


class MainTests(unittest.TestCase):
    def test_a_trajectory_dump_brings_its_own_logits(self) -> None:
        stream = {**STREAM, "ref_token_ids": [1, 2, 6, 4], "prompt_ids": [2, 5]}
        oracle = {**ORACLE, "prompt_ids": [2, 5]}
        other = {**stream, "prompt_ids": [2, 7]}
        with tempfile.TemporaryDirectory() as root:
            paths = []
            for name, value in (("oracle", oracle), ("stream", stream), ("other", other)):
                paths.append(str(Path(root, name)))
                Path(paths[-1]).write_text(json.dumps(value))
            for extra, want in (
                (["--ids-json", paths[1]], nt.EXIT_NEAR_TIE),
                (["--ids-json", paths[2]], nt.EXIT_USAGE),
                (["--ids", "1,2,6,4"], nt.EXIT_MISMATCH),
                (["--ids", "1,2,3"], nt.EXIT_EXACT),
            ):
                argv = ["near_tie_check.py", "--oracle", paths[0], *extra]
                with (
                    mock.patch.object(sys, "argv", argv),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    self.assertEqual(nt.main(), want, extra)


if __name__ == "__main__":
    unittest.main()
