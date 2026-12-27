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

"""Tests for scripts/bench/serving_compare.py (issue #3663).

The attribution guard is fed synthetic ``vllm bench serve`` result JSON; the
command builders, the CSV writer and the summary table are checked without a
server, a client or a GPU.

Run with:
    python3 -m unittest scripts/bench/serving_compare_test.py
"""

import argparse
import contextlib
import csv
import io
import json
import pathlib
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import serving_compare as sc  # noqa: E402


def result_json(completed=16, failed=0, total_output=16 * 128, **extra):
    """A result shaped like what `vllm bench serve --save-result` writes."""
    base = {
        "num_prompts": completed + failed,
        "completed": completed,
        "failed": failed,
        "total_input_tokens": (completed + failed) * 512,
        "total_output_tokens": total_output,
        "request_throughput": 1.5,
        "output_throughput": 168.4,
        "mean_ttft_ms": 131.0,
        "p99_ttft_ms": 140.0,
        "mean_tpot_ms": 17.89,
        "p99_tpot_ms": 19.0,
        "mean_itl_ms": 17.9,
    }
    base.update(extra)
    return base


class GuardTest(unittest.TestCase):
    def test_clean_cell_is_comparable(self):
        self.assertIsNone(sc.comparability_reason(result_json(), 16, 128))

    def test_failed_requests_are_not_comparable(self):
        reason = sc.comparability_reason(result_json(completed=15, failed=1), 16, 128)
        self.assertIsNotNone(reason)
        self.assertIn("1 of 16 requests failed", reason)

    def test_missing_failed_field_counts_from_completed(self):
        res = result_json(completed=14)
        del res["failed"]
        reason = sc.comparability_reason(res, 16, 128)
        self.assertIn("2 of 16 requests failed", reason)

    def test_errors_list_is_not_comparable(self):
        res = result_json(errors=["", "HTTP 500"])
        reason = sc.comparability_reason(res, 16, 128)
        self.assertIn("HTTP 500", reason)

    def test_short_token_count_is_not_comparable(self):
        reason = sc.comparability_reason(result_json(total_output=16 * 128 - 1), 16, 128)
        self.assertIn("EOS", reason)

    def test_mlxcel_needs_decode_steps(self):
        res = result_json()
        self.assertIn(
            "no decode steps",
            sc.comparability_reason(res, 16, 128, decode_steps=0, require_decode_steps=True),
        )
        self.assertIn(
            "unavailable",
            sc.comparability_reason(res, 16, 128, decode_steps=None, require_decode_steps=True),
        )
        self.assertIsNone(
            sc.comparability_reason(res, 16, 128, decode_steps=128, require_decode_steps=True)
        )

    def test_nonfinite_decode_deltas_are_not_comparable(self):
        for delta in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(delta=delta):
                reason = sc.comparability_reason(
                    result_json(), 16, 128, decode_steps=delta, require_decode_steps=True
                )
                self.assertIsNotNone(reason)

    def run_benchmark_cell(self, before, after, engine="mlxcel", client_rc=0):
        def snapshot(value):
            body = "mlxcel_batch_decode_tokens_total 500\n"
            if value is not None:
                body += f"mlxcel_batch_decode_steps_total {value}\n"
            return 200, body

        def client(cmd, timeout_s, log_path):
            if "--save-result" not in cmd:
                return 0  # warmup
            filename = cmd[cmd.index("--result-filename") + 1]
            (out_dir / filename).write_text(json.dumps(result_json()))
            return client_rc

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out_dir = pathlib.Path(tmp)
            responses = [snapshot(before), snapshot(after)] if engine == "mlxcel" else []
            with mock.patch.object(sc, "http_get", side_effect=responses), mock.patch.object(
                sc, "run_client", side_effect=client
            ):
                args = args_for("--engine", engine)
                return sc.run_cell(args, engine, "localhost", 8000, sc.Shape(512, 128), 1, out_dir)

    def test_mlxcel_requires_two_valid_decode_samples(self):
        for invalid in (None, "bad", "NaN", "+Inf", "-Inf", "-1"):
            for before, after in ((invalid, "42"), ("0", invalid)):
                with self.subTest(before=before, after=after):
                    cell = self.run_benchmark_cell(before, after)
                    self.assertEqual(cell.status, "not-comparable")
                    self.assertIn("unavailable", cell.reason)

    def test_mlxcel_requires_counter_growth(self):
        self.assertEqual(self.run_benchmark_cell("0", "1").status, "ok")
        for after, reason in (("5", "no decode steps"), ("4", "decreased")):
            with self.subTest(after=after):
                cell = self.run_benchmark_cell("5", after)
                self.assertEqual(cell.status, "not-comparable")
                self.assertIn(reason, cell.reason)

    def test_client_failure_takes_precedence_over_missing_samples(self):
        cell = self.run_benchmark_cell(None, None, client_rc=1)
        self.assertEqual(cell.status, "failed")
        self.assertIn("client exited", cell.reason)

    def test_other_engines_do_not_scrape_metrics(self):
        for engine in ("vllm", "sglang"):
            with self.subTest(engine=engine):
                self.assertEqual(self.run_benchmark_cell(None, None, engine).status, "ok")

    def test_other_engines_skip_the_decode_step_check(self):
        self.assertIsNone(sc.comparability_reason(result_json(), 16, 128, decode_steps=None))


def args_for(*extra):
    return sc.build_parser().parse_args(["--model", "m", *extra])


class CommandTest(unittest.TestCase):
    def test_measured_prompts(self):
        self.assertEqual(sc.measured_prompts(1), 16)
        self.assertEqual(sc.measured_prompts(8), 32)
        self.assertEqual(sc.measured_prompts(32), 128)

    def test_parsers(self):
        self.assertEqual(sc.parse_concurrency("1, 8,32"), [1, 8, 32])
        self.assertEqual(sc.parse_shapes("512x128,8192X128"),
                         [sc.Shape(512, 128), sc.Shape(8192, 128)])
        with self.assertRaises(argparse.ArgumentTypeError):
            sc.parse_shapes("512")
        with self.assertRaises(argparse.ArgumentTypeError):
            sc.parse_concurrency("0")

    def test_default_server_commands(self):
        args = args_for("--engine", "mlxcel", "--mlxcel-bin", "/b/mlxcel-server",
                        "--mlxcel-args=--max-batch-prefill 4", "--vllm-venv", "/v",
                        "--sglang-venv", "/s")
        self.assertEqual(
            sc.server_command("mlxcel", args, 9000),
            ["/b/mlxcel-server", "-m", "m", "--parallel", "32", "--ctx-size", "524288",
             "--metrics", "--host", "127.0.0.1", "--port", "9000", "--max-batch-prefill", "4"],
        )
        self.assertEqual(sc.mlxcel_ctx_size([sc.Shape(512, 128)]), 65536)
        self.assertEqual(sc.mlxcel_ctx_size([sc.Shape(1536, 256)]), 65536)
        vllm = sc.server_command("vllm", args, 9000)
        self.assertEqual(vllm[:3], [sc.venv_bin("/v", "vllm"), "serve", "m"])
        self.assertIn("modelopt", vllm)
        self.assertEqual(sc.vllm_max_model_len([sc.Shape(512, 128)]), 8192)
        self.assertEqual(sc.vllm_max_model_len([sc.Shape(512, 128), sc.Shape(8192, 128)]), 16384)
        sgl = sc.server_command("sglang", args, 9000)
        self.assertEqual(sgl[:3], [sc.venv_bin("/s", "python"), "-m", "sglang.launch_server"])
        self.assertIn("modelopt_fp4", sgl)

    def test_extra_args_replace_template_flags(self):
        args = args_for("--engine", "mlxcel", "--mlxcel-bin", "/b/s",
                        "--mlxcel-args=--ctx-size 131072 --metrics --no-warmup")
        cmd = sc.server_command("mlxcel", args, 9000)
        self.assertEqual(cmd.count("--ctx-size"), 1)
        self.assertEqual(cmd[cmd.index("--ctx-size") + 1], "131072")
        self.assertEqual(cmd.count("--metrics"), 1)
        self.assertEqual(cmd[-1], "--no-warmup")
        bad = args_for("--engine", "mlxcel", "--mlxcel-args=--port=1")
        with self.assertRaises(SystemExit):
            sc.server_command("mlxcel", bad, 9000)

    def test_mlxcel_context_follows_the_slot_count(self):
        for extra, ctx in (
            ("--parallel 64", 1048576),
            ("--parallel=8", 131072),
            ("--max-batch-size 64", 1048576),
            ("--parallel 64 --max-batch-size=8", 131072),
            ("--parallel -1", 524288),
            ("--parallel 64 --ctx-size 65536", 65536),
        ):
            with self.subTest(extra=extra):
                args = args_for("--engine", "mlxcel", f"--mlxcel-args={extra}")
                cmd = sc.server_command("mlxcel", args, 9000)
                self.assertEqual(cmd.count("--ctx-size"), 1)
                self.assertEqual(cmd[cmd.index("--ctx-size") + 1], str(ctx))
        self.assertEqual(sc.mlxcel_ctx_size([sc.Shape(512, 128)], 64), 65536)

    def test_client_command(self):
        args = args_for("--engine", "vllm", "--vllm-venv", "/v", "--seed", "7")
        warm = sc.client_command(args, "http://h:1", sc.Shape(512, 128), 8, 8, None, None)
        self.assertEqual(warm[:3], [sc.venv_bin("/v", "vllm"), "bench", "serve"])
        self.assertNotIn("--save-result", warm)
        for flag in ("--ignore-eos", "--max-concurrency", "--random-input-len"):
            self.assertIn(flag, warm)
        # The warmup draws different prompts so no measured prompt is pre-cached.
        warm_seed = int(warm[warm.index("--seed") + 1])
        self.assertEqual(warm_seed, sc.cell_seed(7, sc.Shape(512, 128), 8, warmup=True))
        self.assertEqual(warm[warm.index("--backend") + 1], "openai-chat")
        self.assertEqual(warm[warm.index("--endpoint") + 1], "/v1/chat/completions")
        meas = sc.client_command(args, "http://h:1", sc.Shape(512, 128), 8, 32,
                                 pathlib.Path("/out"), "x.json")
        self.assertEqual(meas[meas.index("--num-prompts") + 1], "32")
        self.assertEqual(meas[meas.index("--result-filename") + 1], "x.json")
        meas_seed = int(meas[meas.index("--seed") + 1])
        self.assertEqual(meas_seed, sc.cell_seed(7, sc.Shape(512, 128), 8, warmup=False))
        self.assertNotEqual(meas_seed, warm_seed)
        # Same seed for every engine.
        other = args_for("--engine", "mlxcel", "--seed", "7")
        o = sc.client_command(other, "http://h:2", sc.Shape(512, 128), 8, 32,
                              pathlib.Path("/out"), "x.json")
        self.assertEqual(int(o[o.index("--seed") + 1]), meas_seed)

    def test_cell_seeds_are_distinct(self):
        # Cells must not share a seed: the random dataset draws prompts in
        # order from the seed, so a shared seed nests prompt sets across
        # concurrency levels and shapes against the same running server.
        seeds = []
        for shape in (sc.Shape(512, 128), sc.Shape(8192, 128)):
            for c in (1, 2, 4, 8, 16, 32, 64):
                for warm in (False, True):
                    seeds.append(sc.cell_seed(0, shape, c, warm))
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertTrue(all(0 <= s < 2**32 for s in seeds))

    def test_dry_run_launches_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = sc.main(["--dry-run", "--engine", "mlxcel", "--engine", "vllm",
                          "--engine", "sglang", "--model", "m", "--concurrency", "1,8",
                          "--shapes", "512x128", "--out-dir", "/nonexistent/out"])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("sglang.launch_server", text)
        self.assertEqual(text.count("measure "), 6)
        self.assertFalse(pathlib.Path("/nonexistent/out").exists())

    def test_missing_client_is_a_clear_error(self):
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(err):
            rc = sc.main(["--engine", "mlxcel", "--model", "m",
                          "--client", f"{tmp}/no-vllm", "--out-dir", f"{tmp}/o",
                          "--csv", f"{tmp}/c.csv"])
        self.assertEqual(rc, 2)
        self.assertIn("vllm bench serve", err.getvalue())

    def test_external_needs_one_engine(self):
        with self.assertRaises(SystemExit):
            sc.main(["--engine", "mlxcel", "--engine", "vllm", "--model", "m",
                     "--external", "http://127.0.0.1:1"])


@unittest.skipIf(sys.platform == "win32", "process groups are POSIX only")
class StopServerTest(unittest.TestCase):
    def test_stop_kills_children_that_outlive_the_leader(self):
        import subprocess

        # The leader exits on SIGTERM at once; its child ignores SIGTERM.
        script = (
            "import os, signal, subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(60)'])\n"
            "time.sleep(60)\n"
        )
        proc = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
        time.sleep(0.5)
        sc.stop_server(proc, grace_s=1.0)
        self.assertFalse(sc.group_alive(proc.pid))

    def test_portable_command(self):
        text = f"{sc.REPO_ROOT}/target/release/mlxcel-server -m models/x"
        self.assertEqual(sc.portable_command(text), "target/release/mlxcel-server -m models/x")


class OutputTest(unittest.TestCase):
    def cell(self, engine, conc, status="ok", **metrics):
        cell = sc.CellResult(engine, sc.Shape(512, 128), conc, sc.measured_prompts(conc), status)
        cell.metrics = result_json(**metrics)
        return cell

    def test_csv_row_has_every_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "out.csv"
            row = sc.csv_row(self.cell("mlxcel", 1), "r", "2026-12-02", "0.1", "abc", "GB10",
                             "m", "mlxcel-server -m m")
            sc.append_csv(path, [row])
            sc.append_csv(path, [row])
            with path.open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertEqual(tuple(rows[0].keys()), sc.CSV_COLUMNS)
            self.assertTrue(all(rows[0][c] != "" for c in sc.CSV_COLUMNS))
            self.assertEqual(rows[0]["mean_tpot_ms"], "17.8900")

    def test_table_layout_matches_the_epic(self):
        cells = [
            self.cell("mlxcel", 1),
            self.cell("mlxcel", 8),
            self.cell("mlxcel", 32, status="not-comparable"),
        ]
        table = sc.render_table(cells, ["mlxcel", "vllm"], {"mlxcel": "mlxcel 0.9"},
                                sc.Shape(512, 128), [1, 8, 32])
        lines = table.splitlines()
        self.assertEqual(
            lines[0],
            "| Engine | TPOT c=1 | TTFT c=1 | output tok/s c=8 | output tok/s c=32 "
            "| TPOT c=32 |",
        )
        self.assertEqual(
            lines[2],
            "| mlxcel 0.9 | 17.89 ms | 131.0 ms | 168.4 | NOT COMPARABLE | NOT COMPARABLE |",
        )
        self.assertTrue(lines[3].startswith("| vllm | not run"))


if __name__ == "__main__":
    unittest.main()
