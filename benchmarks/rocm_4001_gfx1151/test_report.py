# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
import unittest

from report import summarize, tails


def fixture(slots, token=2):
    request = {
        "prompt_sha256": "fixture",
        "seed": 3,
        "token_ids": [1, token],
        "output_tokens": 2,
        "ttft_ms": 5,
        "tpot_ms": 3,
    }
    return {
        "model": "fixture",
        "case": "single",
        "slots": slots,
        "run": 1,
        "requests": [request],
        "failures": 0,
        "tok_s": 35,
        "wait_us": None,
        "peak_vram_bytes": 1024,
        "spill_log_lines": 0,
    }


class SlotComparison(unittest.TestCase):
    def test_different_tokens_do_not_disappear(self):
        rows = list(summarize([fixture(8, 7), fixture(4)]))
        self.assertEqual([r[5] for r in rows], [0, 1])
        self.assertEqual(tails([]), ["", "", ""])
        self.assertEqual(tails(range(1, 101)), [50, 95, 99])

    def test_incomplete_and_duplicate_rounds(self):
        for other in (
            dict(fixture(2), run=2),
            fixture(4),
            dict(fixture(2), failures=1),
        ):
            with self.assertRaises(ValueError):
                list(summarize([fixture(4), other]))

    def test_unpaired_or_unobservable_stream(self):
        for error in ({"seed": 1}, {"output_tokens": 3}, {"prompt_sha256": "other"}):
            row = fixture(1)
            row["requests"][0].update(error)
            with self.assertRaises(ValueError):
                list(summarize([fixture(4), row]))
