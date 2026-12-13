#!/usr/bin/env python3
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
"""Regression tests for the prompt-cache replay's warm/cold comparison."""

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_prompt_cache_replay.py"
spec = importlib.util.spec_from_file_location("bench_prompt_cache_replay", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def frame(delta=None, finish=None):
    return {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}


USAGE = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
DONE = "[DONE]"


def replay(*events):
    lines = [f"data: {e if e == DONE else json.dumps(e)}\n\n" for e in events]
    with patch.object(bench, "post", return_value=io.BytesIO("".join(lines).encode())):
        return bench.stream("http://unused", [], 2)


class ReplayTests(unittest.TestCase):
    def test_rejects_generation_errors_after_http_success(self):
        # The chat route emits the error before its finish and [DONE] frames.
        with self.assertRaisesRegex(ValueError, "generation failed"):
            replay(frame({"content": "partial"}), {"error": {"message": "generation failed"}},
                   frame(finish="error"), DONE)
        with self.assertRaisesRegex(ValueError, "error"):
            replay(frame(finish="error"), USAGE, DONE)

    def test_rejects_truncated_streams_instead_of_hashing_partial_text(self):
        output = frame({"content": "partial"})
        finish = frame(finish="stop")
        for missing, events in [
            ("finish", [output, USAGE, DONE]),
            ("usage", [output, finish, DONE]),
            ("DONE", [output, finish, USAGE]),
        ]:
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, missing):
                replay(*events)

    def test_content_and_reasoning_are_distinct_but_chunk_boundaries_are_not(self):
        def run(*deltas, finish="stop"):
            return replay(*(frame(d) for d in deltas), frame(finish=finish), USAGE, DONE)

        plain = run({"content": "answer"})
        split = run({"content": "an"}, {"content": "swer"})
        thought = run({"reasoning_content": "an"}, {"content": "swer"})
        self.assertEqual(plain["sha"], split["sha"])
        self.assertNotEqual(plain["sha"], thought["sha"])
        self.assertNotEqual(plain["sha"], run({"content": "answer"}, finish="length")["sha"])
        self.assertEqual(thought["content"], "swer")
        self.assertEqual(plain["cached_tokens"], 0)  # cache disabled: no prompt_tokens_details
        self.assertIsNotNone(plain["ttft_s"])

    def test_tool_call_ids_and_argument_framing_do_not_change_the_answer(self):
        def run(call_id, fragments, name="read_file", index=0):
            start = {"index": index, "type": "function", "id": call_id, "function": {"name": name}}
            args = [{"index": index, "function": {"arguments": part}} for part in fragments]
            events = [frame({"tool_calls": [call]}) for call in [start, *args]]
            return replay(*events, frame(finish="tool_calls"), USAGE, DONE)

        warm = run("call_123", ['{"path":', '"a"}'])
        cold = run("call_456", ['{"path":"a"}'])
        self.assertEqual(warm["sha"], cold["sha"])
        self.assertIsNotNone(warm["ttft_s"])
        self.assertNotEqual(warm["sha"], run("call_123", ['{"path":"b"}'])["sha"])
        self.assertNotEqual(warm["sha"], run("call_123", ['{"path":"a"}'], name="grep")["sha"])
        self.assertNotEqual(warm["sha"], run("call_123", ['{"path":"a"}'], index=1)["sha"])

    def test_verify_rejects_a_reference_that_still_used_cache_after_reset(self):
        request = {"session": "A", "turn": 1, "edited": False, "messages": []}
        row = {"cached_tokens": 8, "content": "ok", "sha": "same", "ttft_s": 0.1, "prompt_tokens": 10}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "argv", ["replay", "--out", f"{tmp}/out.json", "--verify"]),
            patch.object(bench, "build_workload", return_value=[request]),
            patch.object(bench, "post"),
            patch.object(bench, "get_json", return_value={}),
            patch.object(bench, "stream", side_effect=[row.copy(), row.copy()]),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(ValueError, "A1.*8 cached tokens"):
                bench.main()
