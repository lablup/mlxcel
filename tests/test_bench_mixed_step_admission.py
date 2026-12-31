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

"""Admission latency windows and SSE outcomes without a server or GPU."""

import io
import pathlib
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import bench_mixed_step_admission as bench  # noqa: E402


class StreamTest(unittest.TestCase):
    text = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    finish = b'data: {"choices":[{"finish_reason":"stop"}]}\n\n'
    done = b"data: [DONE]\n\n"

    def request(self, body):
        response = io.BytesIO(body)
        response.status = 200
        with patch.object(bench.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            result = bench.stream_tokens("localhost", 8080, "model", "hi", 8, 5, "stream0")
            connection.return_value.close.assert_called_once()
            return result

    def test_reasoning_and_text_share_one_timeline(self):
        body = (
            b": ping\r\n\r\n"
            b'data: {"choices":[{"delta":{"content":""}}]}\n\n'
            b'data: {"choices":\r\ndata: [{"delta":{"reasoning_content":"why"}}]}\r\n\r\n'
            + self.text
            + self.finish
            + b'data: {"choices":[],"usage":{"completion_tokens":8}}\n\n'
            + self.done
        )
        with patch.object(bench.time, "perf_counter", side_effect=[1.0, 1.25, 1.75, 2.0]):
            trace = self.request(body)
        self.assertTrue(trace.ok)
        self.assertEqual(trace.ttft_s, 0.25)
        self.assertEqual(trace.token_times, [1.25, 1.75])
        self.assertEqual(trace.end_s, 2.0)

    def test_reasoning_alone_counts_but_empty_content_does_not(self):
        reasoning = b'data: {"choices":[{"delta":{"reasoning_content":"why"}}]}\n\n'
        trace = self.request(reasoning + self.finish + self.done)
        self.assertTrue(trace.ok)
        self.assertIsNotNone(trace.ttft_s)
        self.assertEqual(len(trace.token_times), 1)

        empty = b'data: {"choices":[{"delta":{"content":""}}]}\n\n'
        trace = self.request(empty + self.finish + self.done)
        self.assertFalse(trace.ok)
        self.assertIsNone(trace.ttft_s)
        self.assertEqual(trace.token_times, [])

    def test_concurrency_benchmark_does_not_timestamp_every_delta(self):
        response = io.BytesIO(self.text * 3 + self.finish + self.done)
        response.status = 200
        with (
            patch.object(bench.http.client, "HTTPConnection") as connection,
            patch.object(bench.time, "perf_counter", side_effect=[1.0, 1.25, 2.0]),
        ):
            connection.return_value.getresponse.return_value = response
            result = bench.stream_request("localhost", 8080, "model", "hi", 8, 5)
        self.assertTrue(result.ok)
        self.assertEqual(result.ttft_s, 0.25)
        self.assertIsNone(result.delta_times)

    def test_partial_and_empty_streams_have_no_latency_samples(self):
        for body in (
            b"",
            self.text,
            self.text + self.finish,
            self.text + self.done,
            self.finish + self.done,
            self.text + b'data: {"error":{"message":"lost"}}\n\n' + self.finish + self.done,
            self.text + b'data: {"choices":[{"finish_reason":"error"}]}\n\n' + self.done,
        ):
            with self.subTest(body=body):
                trace = self.request(body)
                self.assertFalse(trace.ok)
                self.assertTrue(trace.error)
                self.assertIsNone(trace.ttft_s)
                self.assertEqual(trace.token_times, [])


class AdmissionTest(unittest.TestCase):
    @staticmethod
    def metrics(slots, chunks=0, grants=0):
        values = dict.fromkeys(bench._TICK_METRICS, 0)
        values["mlxcel_batch_prefill_chunks_total"] = chunks
        values["mlxcel_batch_prefill_grants_total"] = grants
        if slots is not None:
            values["mlxcel_slots_total"] = slots
        response = io.BytesIO("".join(f"{k} {v}\n" for k, v in values.items()).encode())
        response.status = 200
        return response

    def report(self, streams, admitted, grants=0, expect_grant="any"):
        traces = {t.label: t for t in [*streams, admitted]}
        slots = len(streams) + 1
        argv = ["bench", "--model", "mock", "--expect", "baseline", "--streams", str(len(streams))]
        argv.extend(["--expect-grant", expect_grant])
        output = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.object(bench.http.client, "HTTPConnection") as connection,
            patch.object(bench, "stream_tokens", side_effect=lambda *args: traces[args[6]]),
            redirect_stdout(output),
        ):
            connection.return_value.getresponse.side_effect = [
                self.metrics(slots), self.metrics(slots, chunks=2, grants=grants)
            ]
            status = bench.main()
        return status, output.getvalue()

    def test_insufficient_or_unknown_slot_capacity_stops_before_streaming(self):
        argv = ["bench", "--model", "mock", "--expect", "baseline", "--streams", "4"]
        for slots in (None, 3, 4, "NaN"):
            with self.subTest(slots=slots):
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(bench.http.client, "HTTPConnection") as connection,
                    patch.object(bench, "stream_tokens") as stream,
                    redirect_stdout(output),
                ):
                    connection.return_value.getresponse.return_value = self.metrics(slots)
                    self.assertEqual(bench.main(), 2)
                stream.assert_not_called()
                self.assertIn("NOT COMPARABLE: mlxcel_slots_total", output.getvalue())

    def test_only_complete_gaps_inside_each_window(self):
        trace = bench.StreamTrace("stream0", token_times=[0.0, 0.25, 1.0, 1.5, 2.0, 3.0])
        self.assertEqual(trace.itls_ms(hi=1.0), [250.0, 750.0])
        self.assertEqual(trace.itls_ms(lo=1.0, hi=2.0), [500.0, 500.0])
        self.assertEqual(trace.itls_ms(lo=0.5, hi=1.75), [500.0])

    def test_one_slow_stream_is_visible_despite_fast_pooled_percentiles(self):
        streams = []
        for i in range(4):
            times = [j / 100 for j in range(101)]
            for j in range(1, 101):
                times.append(times[-1] + (0.5 if i == 3 and j in (65, 95) else 0.01))
            streams.append(bench.StreamTrace(f"stream{i}", end_s=3.5, token_times=times + [3.1]))
        admitted = bench.StreamTrace("admitted", start_s=1.0, token_times=[3.0])
        status, report = self.report(streams, admitted)
        self.assertEqual(status, 0)
        self.assertIn("p50 10.0 ms  p95 10.0 ms  mean 12.4 ms  n=400", report)
        self.assertIn("p95 inflation during admission: 1.00x", report)
        self.assertNotIn("overlap with the full batch is unconfirmed", report)
        rows = [line.strip() for line in report.splitlines() if "  quiet:" in line]
        self.assertEqual(len(rows), 4)
        for i, gap in enumerate((10.0, 10.0, 10.0, 500.0)):
            self.assertIn(
                f"stream{i}  quiet: n=100 p99 10.0 ms max 10.0 ms  "
                f"admission: n=100 p99 {gap} ms max {gap} ms",
                rows,
            )

    def test_empty_windows_are_not_reported_as_zero_latency(self):
        # The 1.2–1.3 gap falls after the admitted request's first delta.
        stream = bench.StreamTrace("stream0", end_s=2.0, token_times=[0.9, 1.2, 1.3])
        admitted = bench.StreamTrace("admitted", start_s=1.0, token_times=[1.1, 1.4])
        status, report = self.report([stream], admitted)
        self.assertEqual(status, 0)
        self.assertIn("TTFT: 100 ms", report)
        self.assertIn("stream0  quiet: n=0 n/a  admission: n=0 n/a", report)

    def test_grant_disabled_control_keeps_timings_without_claiming_overlap(self):
        stream = bench.StreamTrace("stream0", end_s=2.0, token_times=[0.9, 1.2, 1.3])
        for first in (1.4, 2.1):
            with self.subTest(first=first):
                admitted = bench.StreamTrace("admitted", start_s=1.0, token_times=[first])
                status, report = self.report([stream], admitted, expect_grant="off")
                self.assertEqual(status, 0)
                self.assertIn("TTFT:", report)
                self.assertIn("overlap with the full batch is unconfirmed", report)
                self.assertIn("admission: n=1 p99 100.0 ms max 100.0 ms", report)

    def test_admission_clamps_to_first_stream_end_and_max_can_exceed_p99(self):
        first = bench.StreamTrace("stream0", end_s=2.5, token_times=[0.0, 2.0])
        times = [0.0] + [1.0 + i / 100 for i in range(100)] + [2.49, 3.0]
        second = bench.StreamTrace("stream1", end_s=3.1, token_times=times)
        admitted = bench.StreamTrace("admitted", start_s=1.0, token_times=[4.0])
        status, report = self.report([first, second], admitted, grants=1)
        self.assertEqual(status, 0)
        self.assertIn("admission: n=100 p99 10.0 ms max 500.0 ms", report)
        self.assertIn("overlap with the full batch is unconfirmed", report)
        self.assertIn("admitted_first_token_after_last_stream: True", report)

        # A grant after the first stream ended cannot prove prefill ran
        # inside the clamped window, even with another stream still live.
        admitted.token_times = [2.75]
        status, report = self.report([first, second], admitted, grants=1)
        self.assertEqual(status, 0)
        self.assertIn("overlap with the full batch is unconfirmed", report)
        self.assertIn("admitted_first_token_after_last_stream: False", report)

    def test_failed_admission_suppresses_measurements(self):
        stream = bench.StreamTrace("stream0", end_s=2.0, token_times=[0.9, 1.2])
        admitted = bench.StreamTrace("admitted", ok=False, error="lost", start_s=1.0)
        status, report = self.report([stream], admitted)
        self.assertEqual(status, 2)
        self.assertIn("NOT COMPARABLE", report)
        self.assertNotIn("quiet window", report)
