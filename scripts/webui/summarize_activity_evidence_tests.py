#!/usr/bin/env python3
# Copyright 2026 Lablup Inc. Licensed under the Apache License, Version 2.0.
from __future__ import annotations
import importlib.util, json, stat, sys, tempfile, unittest
from pathlib import Path
MODULE = Path(__file__).with_name("summarize_activity_evidence.py")
spec = importlib.util.spec_from_file_location("summarize_activity_evidence", MODULE)
assert spec and spec.loader
summarize = importlib.util.module_from_spec(spec)
sys.modules["summarize_activity_evidence"] = summarize
spec.loader.exec_module(summarize)
verdict = sys.modules["activity_performance_verdict"]
POLICY = verdict.load_policy()

def mode_summary(mode: str) -> dict[str, object]:
    return {"mode": mode, "status": "within-target", "paired_runs": 12, "median_decode_degradation_percent": 1.0, "interval_percent": [-1.0, 3.0], "baseline_cv_percent": 1.0, "paired_range_percent": [-2.0, 4.0], "rule": "median 1.00%, 98% interval [-1.00%, 3.00%] over 12 pairs; within target"}

def full_evidence() -> dict[str, object]:
    return {
        "status": "passed",
        "source_commit": "a" * 40,
        "server_bin_sha256": "b" * 64,
        "features": ["cuda", "webui"],
        "work_dir": "/secret/runner/path",
        "display": {"value": ":123", "virtual": True, "minimum_geometry": "1600x1100x24"},
        "checkpoint": {
            "path": "/secret/model/path",
            "display_name": "qwen3-0.6b-4bit",
            "revision": "ci-fixtures/qwen3-0.6b-4bit-v1",
            "file_count": 4,
            "total_bytes": 123,
            "safetensors_count": 1,
            "safetensors_total_bytes": 100,
            "metadata_sha256": {"config.json": "c" * 64},
            "safetensors_sha256": [{"relative_path": "weights.safetensors", "size": 100, "sha256": "d" * 64}],
        },
        "activity_performance": [{
            "output": "/secret/activity.json",
            "log": "/secret/activity.log",
            "output_sha256": "e" * 64,
            "summary": {
                "status": "within-target",
                "hidden_native": "measured",
                "verdict_policy": POLICY,
                "summaries": [mode_summary(mode) for mode in ("one-visible", "two-visible", "hidden")],
            },
        }],
        "server_shutdown": {"exit_code": 0, "forced": False, "process_group_empty": True, "log": "/secret/server.log"},
    }

def visible_only_evidence() -> dict[str, object]:
    data = full_evidence()
    record = data["activity_performance"][0]  # type: ignore[index]
    record["summary"] = {
        "status": "incomplete",
        "hidden_native": "not-run",
        "verdict_policy": POLICY,
        "summaries": [mode_summary(mode) for mode in ("one-visible", "two-visible")],
    }
    return data

class SummarizeActivityEvidenceTests(unittest.TestCase):
    def test_declared_deferral_accepts_visible_only_and_default_still_rejects_it(self) -> None:
        # The deferral has to be asked for. A visible-only run must not summarize as evidence
        # under the default expectation, and a complete run must not summarize as a deferral.
        result = summarize.build_summary(visible_only_evidence(), "not-run")
        self.assertEqual(result["activity_performance"]["hidden_native"], "not-run")
        self.assertEqual(result["activity_performance"]["status"], "incomplete")
        self.assertEqual({item["mode"] for item in result["activity_performance"]["summaries"]}, {"one-visible", "two-visible"})
        with self.assertRaises(AssertionError):
            summarize.build_summary(visible_only_evidence())
        with self.assertRaises(AssertionError):
            summarize.build_summary(full_evidence(), "not-run")

    def test_paired_range_must_contain_both_interval_bounds(self) -> None:
        data = full_evidence()
        mode = data["activity_performance"][0]["summary"]["summaries"][0]  # type: ignore[index]
        # The median (1%) fits both ranges, but one endpoint of [-1%, 3%] does not.
        for bounds in ([0.0, 4.0], [-2.0, 2.0]):
            with self.subTest(bounds=bounds):
                mode["paired_range_percent"] = bounds
                with self.assertRaisesRegex(AssertionError, "one-visible paired range"):
                    summarize.build_summary(data)
        mode["paired_range_percent"] = [-1.0, 3.0]
        summarize.build_summary(data)

    def test_declared_deferral_still_enforces_the_verdict(self) -> None:
        summaries = lambda data: data["activity_performance"][0]["summary"]["summaries"]  # noqa: E731
        slowdown = visible_only_evidence()
        summaries(slowdown)[0].update({"median_decode_degradation_percent": 3.0, "interval_percent": [2.5, 3.5]})
        with self.assertRaisesRegex(AssertionError, "contradicts its interval"):
            summarize.build_summary(slowdown, "not-run")
        summaries(slowdown)[0]["status"] = "investigate"
        with self.assertRaisesRegex(AssertionError, "investigate \\(slowdown\\)"):
            summarize.build_summary(slowdown, "not-run")
        noise = visible_only_evidence()
        summaries(noise)[1].update({"status": "inconclusive", "paired_runs": 40, "interval_percent": [-1.0, 4.5]})
        with self.assertRaisesRegex(AssertionError, "inconclusive \\(measurement noise\\)"):
            summarize.build_summary(noise, "not-run")
        stale = visible_only_evidence()
        stale["activity_performance"][0]["summary"]["verdict_policy"] = {**POLICY, "budget_percent": 5}  # type: ignore[index]
        with self.assertRaisesRegex(AssertionError, "verdict policy"):
            summarize.build_summary(stale, "not-run")
        old_shape = visible_only_evidence()
        summaries(old_shape)[0]["paired_runs"] = 5
        with self.assertRaisesRegex(AssertionError, "not a look"):
            summarize.build_summary(old_shape, "not-run")

    def test_baseline_cv_is_a_diagnostic_and_counts_follow_paired_runs(self) -> None:
        noisy = visible_only_evidence()
        noisy["activity_performance"][0]["summary"]["summaries"][1]["baseline_cv_percent"] = 9.0  # type: ignore[index]
        result = summarize.build_summary(noisy, "not-run")
        self.assertEqual(result["activity_performance"]["summaries"][1]["baseline_cv_percent"], 9.0)
        self.assertEqual(result["activity_performance"]["summaries"][1]["interval_percent"], [-1.0, 3.0])
        self.assertEqual(result["activity_performance"]["verdict_policy"], POLICY)
        self.assertNotIn("rule", result["activity_performance"]["summaries"][1])
        counted = visible_only_evidence()
        record = counted["activity_performance"][0]  # type: ignore[index]
        record["sample_counts"] = {"warmup": 1, "off": 24, "one-visible": 12, "two-visible": 12}
        record["preflight_counts"] = {"one-visible": 13, "two-visible": 26}
        self.assertEqual(summarize.build_summary(counted, "not-run")["activity_performance"]["sample_counts"]["off"], 24)
        record["sample_counts"] = {"warmup": 1, "off": 10, "one-visible": 5, "two-visible": 5}
        with self.assertRaisesRegex(AssertionError, "sample_counts"):
            summarize.build_summary(counted, "not-run")

    def test_summary_allowlist_excludes_paths_and_keeps_native_hidden_status(self) -> None:
        result = summarize.build_summary(full_evidence())
        encoded = json.dumps(result, sort_keys=True)
        self.assertEqual(result["activity_performance"]["hidden_native"], "measured")
        self.assertEqual(result["activity_performance"]["status"], "within-target")
        self.assertEqual(result["activity_performance"]["output_sha256"], "e" * 64)
        self.assertNotIn("/secret", encoded)
        self.assertNotIn('"work_dir"', encoded)
        self.assertNotIn('"path"', encoded)
        self.assertNotIn('"log"', encoded)

    def test_host_state_in_the_full_evidence_neither_blocks_nor_leaks_into_the_summary(self) -> None:
        # activity_gate_host.py precheck records the host it measured on (#1949); that stays in
        # the full evidence only, process paths included.
        data = visible_only_evidence()
        data["host_state"] = {
            "gate_start": {"quiet": {"runnable_mean": 1.2, "threshold": 5.0}, "loadavg": {"one": 0.4}, "reaped_leaks": [{"pid": 7, "cwd": "/secret/mlxcel-activity-performance-x (deleted)"}], "gpu_processes": []},
            "after_activity": {"one": 2.5, "runnable": "3/900"},
        }
        result = summarize.build_summary(data, "not-run")
        self.assertEqual(result, summarize.build_summary(visible_only_evidence(), "not-run"))
        self.assertNotIn("/secret", json.dumps(result))

    def test_summary_rejects_nonpassing_or_non_native_hidden_input(self) -> None:
        data = full_evidence()
        data["status"] = "failed"
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)
        data = full_evidence()
        data["activity_performance"][0]["summary"]["hidden_native"] = "not-run"  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)

    def test_summary_rejects_malicious_nested_checkpoint_paths_and_bad_hashes(self) -> None:
        data = full_evidence()
        data["checkpoint"]["metadata_sha256"] = {"/abs/config.json": "c" * 64}  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)
        data = full_evidence()
        data["checkpoint"]["safetensors_sha256"][0]["relative_path"] = "../weights.safetensors"  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)
        data = full_evidence()
        data["checkpoint"]["safetensors_sha256"][0]["sha256"] = "/not/a/hash"  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)

    def test_summary_rejects_missing_modes_nan_and_bad_shutdown(self) -> None:
        data = full_evidence()
        data["activity_performance"][0]["summary"]["summaries"] = data["activity_performance"][0]["summary"]["summaries"][:2]  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)
        data = full_evidence()
        data["activity_performance"][0]["summary"]["summaries"][0]["baseline_cv_percent"] = float("nan")  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)
        data = full_evidence()
        data["server_shutdown"]["forced"] = True  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)

    def test_summary_accepts_speedup_but_rejects_negative_cv(self) -> None:
        data = full_evidence()
        data["activity_performance"][0]["summary"]["summaries"][0]["median_decode_degradation_percent"] = -0.0698  # type: ignore[index]
        result = summarize.build_summary(data)
        self.assertEqual(result["activity_performance"]["summaries"][0]["median_decode_degradation_percent"], -0.0698)

        data = full_evidence()
        data["activity_performance"][0]["summary"]["summaries"][0]["baseline_cv_percent"] = -0.1  # type: ignore[index]
        with self.assertRaises(AssertionError):
            summarize.build_summary(data)

    def test_output_is_exclusive_0600_and_refuses_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            summarize.write_private_json(out, {"status": "passed"})
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                summarize.write_private_json(out, {"status": "again"})
            link = Path(tmp) / "link.json"
            link.symlink_to(out)
            with self.assertRaises(AssertionError):
                summarize.write_private_json(link, {"status": "bad"})

if __name__ == "__main__":
    unittest.main()
