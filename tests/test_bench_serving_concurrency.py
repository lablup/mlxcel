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

"""Tests for the batch-counter deltas of the serving benchmark (issue #2156).

Covers scripts/bench_serving_metrics.py and the --metrics wiring of
scripts/bench_serving_concurrency.py on canned /metrics text. No server or GPU
is needed.

Run with:
    python3 -m pytest tests/test_bench_serving_concurrency.py
"""

import pathlib
import sys
import unittest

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


class ConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_level_is_not_capped_by_the_default_executor(self):
        import asyncio
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        # Make the default pool smaller than the requested level on every host.
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        clients = threading.Barrier(2, timeout=5)

        def request(*_args):
            clients.wait()
            return bsc.RequestResult(ok=True)

        with patch.object(bsc, "stream_request", request):
            summary = await bsc.run_level(2, "localhost", 8080, "model", "hi", 8, 5)
        self.assertEqual((summary.ok_count, summary.fail_count), (2, 0))

    async def test_cancel_does_not_join_a_worker_on_the_event_loop(self):
        await self.check_interruption(cancel=True)

    async def test_worker_error_does_not_join_its_peer_on_the_event_loop(self):
        await self.check_interruption(cancel=False)

    async def check_interruption(self, *, cancel):
        import asyncio
        import threading
        from unittest.mock import patch

        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        ended = threading.Event()
        first = threading.Lock()

        def request(*_args):
            if not first.acquire(blocking=False):
                raise RuntimeError("worker failed")
            loop.call_soon_threadsafe(started.set)
            # Only this coroutine releases us. The timeout bounds the test
            # if synchronous shutdown blocks the loop until the worker exits.
            release.wait(timeout=2)
            ended.set()
            return bsc.RequestResult(ok=True)

        with patch.object(bsc, "stream_request", request):
            level = asyncio.create_task(
                bsc.run_level(1 if cancel else 2, "localhost", 8080, "model", "hi", 8, 5)
            )
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                if cancel:
                    level.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await level
                else:
                    with self.assertRaisesRegex(RuntimeError, "worker failed"):
                        await level
                self.assertFalse(ended.is_set(), "the event loop waited for the worker")
            finally:
                release.set()
                self.assertTrue(await asyncio.to_thread(ended.wait, 5))

    async def test_cancel_interrupts_blocked_response(self):
        import asyncio
        import socket
        from unittest.mock import patch

        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        stopped = asyncio.Event()
        client, peer = socket.socketpair()
        client.settimeout(3)

        def await_response():
            loop.call_soon_threadsafe(started.set)
            try:
                client.recv(1)
            finally:
                loop.call_soon_threadsafe(stopped.set)
            raise ConnectionError("stream closed")

        with client, peer, patch.object(bsc.http.client, "HTTPConnection") as connection:
            connection.return_value.sock = client
            connection.return_value.getresponse.side_effect = await_response
            level = asyncio.create_task(bsc.run_level(1, "localhost", 8080, "model", "hi", 8, 5))
            await asyncio.wait_for(started.wait(), timeout=5)
            level.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await level
            await asyncio.wait_for(stopped.wait(), timeout=5)
            # The read timeout also unblocks the worker. Only a shutdown
            # delivers EOF to its peer while both sockets are still open.
            peer.setblocking(False)
            self.assertEqual(peer.recv(1), b"")

    def test_interrupted_level_does_not_send_a_late_request(self):
        import socket
        from unittest.mock import patch

        sockets = bsc._LevelSockets()
        with socket.socket() as sock:
            self.assertTrue(sockets.register(sock))
        sockets.interrupt()
        with socket.socket() as late, patch.object(bsc.http.client, "HTTPConnection") as connection:
            connection.return_value.sock = late
            result = bsc.stream_request("localhost", 8080, "test", "hi", 8, 5, sockets=sockets)
            self.assertFalse(result.ok)
            connection.return_value.request.assert_not_called()
            connection.return_value.close.assert_called()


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
