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

"""Serving benchmark stream outcomes and batch-counter deltas (issue #2156).

Covers scripts/bench_serving_metrics.py and the --metrics wiring of
scripts/bench_serving_concurrency.py on canned HTTP responses. No server or GPU
is needed.

Run with:
    python3 -m pytest tests/test_bench_serving_concurrency.py
"""

import io
import json
import pathlib
import sys
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench_serving_concurrency as bsc  # noqa: E402
import bench_serving_metrics as bsm  # noqa: E402


def metrics_text(decode_steps, decode_tokens, mixed, chunks, pred_s, pred_tok, fused=0):
    """A /metrics body shaped like src/server/routes/metrics.rs renders it."""
    return f"""# HELP mlxcel_batch_decode_tokens_total Cumulative decode tokens generated
# TYPE mlxcel_batch_decode_tokens_total counter
mlxcel_batch_decode_tokens_total {decode_tokens}
# HELP mlxcel_batch_decode_steps_total Total decode steps executed
# TYPE mlxcel_batch_decode_steps_total counter
mlxcel_batch_decode_steps_total {decode_steps}
mlxcel_batch_decode_lookahead_steps_total 999
mlxcel_batch_prefill_chunks_total {chunks}
mlxcel_batch_mixed_steps_total {mixed}
mlxcel_paged_decode_launches_total{{path="fused_v2"}} {fused}
# HELP llamacpp:tokens_predicted_total Number of generation tokens processed
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total {pred_tok}
# HELP llamacpp:tokens_predicted_seconds_total Total time spent generating tokens
# TYPE llamacpp:tokens_predicted_seconds_total counter
llamacpp:tokens_predicted_seconds_total {pred_s}
llamacpp:n_decode_total not-a-number
"""


class StreamResultTest(unittest.TestCase):
    @staticmethod
    def response(*events, raw=None):
        if raw is None:
            frames = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            raw = (frames + "data: [DONE]\n\n").encode()
        response = io.BytesIO(raw)
        response.status = 200
        return response

    def request(self, *events, raw=None):
        response = self.response(*events, raw=raw)
        with patch.object(bsc.http.client, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            result = bsc.stream_request("localhost", 8080, "model", "hi", 8, 5)
            connection.return_value.close.assert_called_once()
            return result

    def test_incomplete_stream_discards_tokens_and_timings(self):
        partial = b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
        stop = b'data: {"choices":[{"finish_reason":"stop"}]}\n\n'
        usage = b'data: {"choices":[],"usage":{"completion_tokens":8}}\n\n'
        for body in (
            b"",
            partial,
            partial + b'data: {"error":{"message":"lost connection"}}',
            partial + stop + usage,
            partial + stop + b"data: [DO",
            partial + b"data: [DONE]\n\n",
        ):
            with self.subTest(body=body):
                result = self.request(raw=body)
                self.assertFalse(result.ok)
                self.assertTrue(result.error)
                self.assertEqual(result.completion_tokens, 0)
                self.assertIsNone(result.ttft_s)
                self.assertIsNone(result.decode_tok_s)

    def test_malformed_frame_fails_only_its_request(self):
        valid = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        for invalid in (
            None,
            [],
            {"choices": {}},
            {"choices": [None]},
            {"choices": [{"delta": "bad"}]},
            {"choices": [{"delta": {"content": 1}}]},
            {"choices": [{"delta": {"reasoning_content": []}}]},
            {"choices": [{"finish_reason": "  "}]},
            {"choices": [{"finish_reason": 1}]},
        ):
            with self.subTest(invalid=invalid):
                self.assertFalse(self.request(invalid, valid).ok)
        broken = b'data: {"choices":\n\n' + self.response(valid).getvalue()
        self.assertFalse(self.request(raw=broken).ok)
        self.assertTrue(self.request(valid).ok)

    def test_crlf_keepalives_and_split_data_fields(self):
        result = self.request(
            raw=b": ping\r\n\r\n"
            b'data: {"choices":\r\ndata: [{"delta":{"content":"ok"}}]}\r\n\r\n'
            b'data: {"choices":[{"finish_reason":"stop"}]}\r\n\r\n'
            b"data: [DONE]\r\n\r\n"
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.completion_tokens, 1)

    def test_error_after_finish_discards_usage(self):
        result = self.request(
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"usage": {"completion_tokens": 42}},
            {"error": {"message": "lost the final chunk"}},
        )
        self.assertFalse(result.ok)
        self.assertIn("lost the final chunk", result.error)
        self.assertEqual(result.completion_tokens, 0)

    def test_server_failure_after_partial_output(self):
        # The chat router sends the error object before the finish chunk.
        result = self.request(
            {"choices": [{"delta": {"content": "par"}}]},
            {"error": {"type": "server_error", "message": "Generation error: decode exploded"}},
            {"choices": [{"delta": {}, "finish_reason": "error"}]},
        )
        self.assertFalse(result.ok)
        self.assertIn("decode exploded", result.error)
        self.assertEqual(result.completion_tokens, 0)
        self.assertIsNone(result.ttft_s)

    def test_error_without_finish_chunk(self):
        result = self.request({"error": {"message": "no output"}})
        self.assertFalse(result.ok)
        self.assertIn("no output", result.error)

    def test_error_finish_without_error_object(self):
        result = self.request(
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {}, "finish_reason": "error"}]},
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.completion_tokens, 0)

    def test_length_finish_keeps_usage(self):
        result = self.request(
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {}, "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 8}},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.completion_tokens, 8)
        self.assertIsNotNone(result.ttft_s)

    def test_bad_usage_falls_back_to_content(self):
        for bad_count in ("bad", None, {}, float("inf"), -2, False, 2.5, 10**400):
            with self.subTest(count=bad_count):
                result = self.request(
                    {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
                    {"choices": [], "usage": {"completion_tokens": bad_count}},
                )
                self.assertTrue(result.ok)
                self.assertEqual(result.completion_tokens, 1)

    def test_usage_accepts_zero_and_numeric_strings(self):
        for count in (0, "7"):
            with self.subTest(count=count):
                result = self.request(
                    {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
                    {"usage": {"completion_tokens": count}},
                )
                self.assertTrue(result.ok)
                self.assertEqual(result.completion_tokens, int(count))

    def test_stop_without_usage_counts_deltas(self):
        result = self.request(
            {"choices": [{"delta": {"content": "done"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.completion_tokens, 1)

    def test_cli_excludes_failed_streams_from_metrics_and_exit_status(self):
        partial = {"choices": [{"delta": {"content": "partial"}}]}
        error = {"error": {"message": "decode failed"}}
        complete = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        argv = ["bench", "--model", "test", "--concurrency", "4"]
        for successes in (0, 1):
            responses = [
                self.response(partial, error),
                self.response(partial, None),
                self.response(raw=f"data: {json.dumps(partial)}\n\n".encode()),
            ]
            responses.append(self.response(complete) if successes else self.response(partial, error))
            with (
                self.subTest(successes=successes),
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdout", new_callable=io.StringIO),
                patch.object(bsc.http.client, "HTTPConnection") as connection,
                patch.object(bsc, "print_table") as table,
            ):
                connection.return_value.getresponse.side_effect = responses
                self.assertEqual(bsc.main(), 0 if successes else 1)
                (summary,) = table.call_args.args[0]
                self.assertEqual(summary.ok_count, successes)
                self.assertEqual(summary.fail_count, 4 - successes)
                self.assertEqual(summary.total_completion_tokens, successes)
                self.assertEqual(len(summary.ttft_ms), successes)


class ParseMetricsTest(unittest.TestCase):
    def test_picks_only_named_samples_and_skips_comments(self):
        got = bsm.parse_metrics(metrics_text(10, 40, 0, 4, 1.5, 44), bsm.BATCH_METRICS)
        self.assertEqual(
            got,
            {
                "mlxcel_batch_decode_steps_total": 10.0,
                "mlxcel_batch_decode_tokens_total": 40.0,
                "mlxcel_batch_mixed_steps_total": 0.0,
                "mlxcel_batch_prefill_chunks_total": 4.0,
                "llamacpp:tokens_predicted_seconds_total": 1.5,
                "llamacpp:tokens_predicted_total": 44.0,
            },
        )

    def test_unparsable_value_is_skipped(self):
        got = bsm.parse_metrics(
            metrics_text(1, 1, 0, 0, 0, 0), ("llamacpp:n_decode_total",)
        )
        self.assertEqual(got, {})

    def test_labelled_sample_matches_by_full_name(self):
        name = 'mlxcel_paged_decode_launches_total{path="fused_v2"}'
        got = bsm.parse_metrics(metrics_text(1, 1, 0, 0, 0, 0, fused=32), (name,))
        self.assertEqual(got, {name: 32.0})


class BatchDeltaTest(unittest.TestCase):
    def delta(self, before, after):
        return bsm.batch_delta(
            bsm.parse_metrics(before, bsm.BATCH_METRICS),
            bsm.parse_metrics(after, bsm.BATCH_METRICS),
        )

    def test_four_requests_side_by_side(self):
        # 4 requests x 128 tokens: 127 decode steps of 4 rows after the
        # prefill-sampled first tokens, 4 prefill chunks, each request
        # generating for 3.81 s. A 30 ms step seen by every request.
        before = metrics_text(100, 100, 0, 1, 2.0, 100)
        after = metrics_text(227, 608, 0, 5, 2.0 + 4 * 3.81, 612)
        d = self.delta(before, after)
        self.assertEqual(d.decode_steps, 127)
        self.assertEqual(d.decode_tokens, 508)
        self.assertEqual(d.prefill_chunks, 4)
        self.assertEqual(d.mixed_steps, 0)
        self.assertAlmostEqual(d.predicted_s, 15.24)
        self.assertEqual(d.predicted_tokens, 512)
        self.assertAlmostEqual(d.occupancy, 4.0)
        # The raw ratio counts every step once per request.
        self.assertAlmostEqual(d.request_seconds_per_step_ms, 15240 / 127)
        self.assertAlmostEqual(d.step_ms, 15240 / 508)
        self.assertAlmostEqual(d.step_ms * d.occupancy, d.request_seconds_per_step_ms)

    def test_single_request_step_ms_is_the_raw_ratio(self):
        d = self.delta(
            metrics_text(0, 0, 0, 0, 0, 0), metrics_text(127, 127, 0, 1, 3.429, 128)
        )
        self.assertAlmostEqual(d.occupancy, 1.0)
        self.assertAlmostEqual(d.step_ms, 27.0)
        self.assertAlmostEqual(d.request_seconds_per_step_ms, 27.0)

    def test_guard_steps_lower_the_occupancy(self):
        # Zero-row guard steps add a step and no rows (decode_tick.rs).
        d = self.delta(
            metrics_text(0, 0, 0, 0, 0, 0), metrics_text(10, 30, 2, 0, 0.9, 30)
        )
        self.assertAlmostEqual(d.occupancy, 3.0)
        self.assertEqual(d.mixed_steps, 2)
        self.assertAlmostEqual(d.step_ms, 30.0)

    def test_no_decode_steps_yields_none_not_a_division_error(self):
        d = self.delta(metrics_text(5, 5, 0, 0, 1, 5), metrics_text(5, 5, 0, 3, 1, 5))
        self.assertIsNone(d.occupancy)
        self.assertIsNone(d.step_ms)
        self.assertIsNone(d.request_seconds_per_step_ms)
        self.assertIn("decode_step_ms=n/a", bsm.format_batch_delta(d)[1])

    def test_missing_endpoint_is_reported(self):
        self.assertIsNone(bsm.batch_delta({}, {}))
        self.assertEqual(
            bsm.format_batch_delta(None),
            ["    batch steps: /metrics unavailable, step cost unknown"],
        )

    def test_counter_absent_before_counts_from_zero(self):
        after = bsm.parse_metrics(metrics_text(8, 16, 0, 2, 0.4, 18), bsm.BATCH_METRICS)
        d = bsm.batch_delta({}, after)
        self.assertEqual(d.decode_steps, 8)
        self.assertAlmostEqual(d.step_ms, 25.0)

    def test_printed_lines(self):
        d = self.delta(
            metrics_text(0, 0, 0, 0, 0, 0), metrics_text(127, 508, 0, 4, 15.24, 512)
        )
        lines = bsm.format_batch_delta(d)
        self.assertEqual(
            lines[0],
            "    batch counters: decode_steps=+127  decode_tokens=+508  "
            "mixed_steps=+0  prefill_chunks=+4  tokens_predicted_seconds=+15.240",
        )
        self.assertEqual(
            lines[1],
            "    batch steps: occupancy=4.00  decode_step_ms=30.00  "
            "(predicted_seconds/steps=120.00 ms)",
        )


class HarnessWiringTest(unittest.TestCase):
    def test_scrape_set_carries_path_and_batch_counters(self):
        names = bsc._PATH_METRICS + bsc.BATCH_METRICS
        self.assertIn("mlxcel_batch_decode_steps_total", names)
        self.assertIn('mlxcel_paged_decode_launches_total{path="cascade"}', names)

    def test_metric_names_match_the_server(self):
        # A rename on the server side would silently zero every delta.
        source = (ROOT / "src" / "server" / "routes" / "metrics.rs").read_text(encoding="utf-8")
        for name in bsm.BATCH_METRICS:
            bare = name.split(":", 1)[-1]
            self.assertIn(bare, source, name)
        self.assertIn('"# HELP llamacpp:{name} {help}"', source)


if __name__ == "__main__":
    unittest.main()
