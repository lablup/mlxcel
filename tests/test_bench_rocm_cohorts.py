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

"""Host-only checks for the cohort experiment."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_rocm_cohorts as bench  # noqa: E402


class TestCohortSweep(unittest.TestCase):
    def test_token_budget_does_not_accidentally_restore_four_rows(self):
        for arm in ("2048", "4096", "8192", "16384"):
            env, flags = bench.policy(arm)
            self.assertEqual(flags, ["--max-batch-prefill", "64"])
            self.assertEqual(env["MLXCEL_MAX_BATCH_PREFILL_TOKENS"], arm)

    def test_default_controls_change_one_factor(self):
        default, flags = bench.policy("default")
        self.assertEqual(flags, [])
        self.assertNotIn("MLXCEL_MAX_BATCH_PREFILL_TOKENS", default)
        for arm, key in [("off", "MLXCEL_GEMMA4_COHORT_PREFILL"),
                         ("legacy", "MLXCEL_PREFILL_COHORT_CAPS"),
                         ("scatter", "MLXCEL_PAGED_PREFILL_ROWS")]:
            controls, flags = bench.policy(arm)
            self.assertEqual(flags, [])
            self.assertEqual([k for k in controls if controls[k] != default[k]], [key])

    def test_real_workloads(self):
        self.assertEqual(bench.lengths("uneven", 4), [512, 256, 512, 256])
        self.assertEqual(bench.lengths("outlier", 4), [4096, 512, 512, 512])
        self.assertEqual(bench.lengths("equal", 1), [512])

    def test_distinguish_dispatch_from_cap(self):
        log = (b"using cohort prefill caps max_batch_prefill=64\n"
               b"batched prefill: 3 requests, padded to 512\n"
               b"batched prefill: 2 requests, padded to 256\n")
        self.assertEqual(bench.batched(log), [(3, 512), (2, 256)])

    @patch.object(bench, "burst", return_value={"ids": [[1, 2]]})
    def test_replay_retains_each_prompt_length_and_seed(self, burst):
        row = dict(case="uneven", clients=2, seed=7, ids=[[1, 2], [4, 5]])
        self.assertEqual(bench.replay_alone(1, None, row, None), [[1, 2], [1, 2]])
        self.assertEqual([call.args[2:5] for call in burst.call_args_list],
                         [([512], 7, 2), ([256], 8, 2)])

    @patch.object(bench, "tune")
    def test_tactics_use_the_workload_and_private_cache(self, tune):
        with tempfile.TemporaryDirectory() as tmp:
            args = bench.argparse.Namespace(out=Path(tmp), server=Path("/bin/server"),
                                            model=Path("model"), clients=[8],
                                            cases=["equal", "uneven", "outlier"])
            bench.prepare_tactics(args)
            _, _, env, directory, shapes = tune.call_args.args
            self.assertEqual(directory, Path(tmp) / "tactics")
            self.assertEqual(env["MLXCEL_CACHE_DIR"], str(directory))
            self.assertEqual(shapes.contexts, [256, 512, 4096])
            self.assertEqual(shapes.clients, [8])

    @patch("sys.stdout", new_callable=io.StringIO)
    def test_report_pairs_by_seed_and_counts_changed_streams(self, output):
        sample = dict(arm="default", clients=1, case="equal", run=1, seed=7, ids=[[2, 3]],
                      tok_s=5, peak_vram_bytes=None, p95_ttft_ms=20, max_tpot_ms=1)
        alt = dict(sample, arm="off", ids=[[2, 4]])
        with patch.object(Path, "open", return_value=io.StringIO(
                json.dumps(sample) + "\n" + json.dumps(alt))):
            bench.report(Path("raw.jsonl"))
        self.assertIn("1/1", output.getvalue())
        alt["seed"] += 1
        with patch.object(Path, "open", return_value=io.StringIO(
                json.dumps(sample) + "\n" + json.dumps(alt))):
            with self.assertRaisesRegex(ValueError, "missing paired"):
                bench.report(Path("raw.jsonl"))

    @patch.object(bench, "make_prompt", return_value="word")
    @patch.object(bench, "stream", return_value=dict(
        output_tokens=4, input_tokens=512, token_ids=[9, 8, 7], stop="limit", truncated=False))
    def test_incomplete_stream_fails_the_measurement(self, _stream, _prompt):
        with self.assertRaisesRegex(ValueError, "invalid completion"):
            bench.burst(1, io.BytesIO(), [512], 0, 4, Path("/nonexistent"))


if __name__ == "__main__":
    unittest.main()
