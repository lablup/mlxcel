"""CPU-only regression tests for the ROCm QMM sweep."""

import argparse
import unittest
from unittest.mock import patch

from scripts import bench_rocm_qmm as bench


class SweepTests(unittest.TestCase):
    def test_guards(self):
        self.assertFalse(bench.supported("affine64", "wmma", 1, 1024, 4096))
        self.assertFalse(bench.supported("affine64", "wmma", 9, 129, 384))
        self.assertFalse(bench.supported("affine32", "wmma", 9, 128, 384))
        self.assertFalse(bench.supported("mxfp4", "gemm", 128, 128, 384))
        self.assertTrue(bench.supported("affine64", "wmma", 9, 1024, 4096))
        for layout in bench.LAYOUTS:
            self.assertFalse(bench.supported(layout, "auto", 1, 127, 129))

    @patch.object(bench.shutil, "which", return_value="rocprofv3")
    @patch.object(bench.subprocess, "run", side_effect=OSError("incompatible runtime"))
    def test_profiler_failure_marks_route_unknown(self, run, which):
        result = bench.profile("qmm", 9, {})
        self.assertEqual(result["observed"], "unknown")
        self.assertIn("incompatible runtime", result["profile_error"])

    def test_trace_skips_setup_and_warmup(self):
        def kernel(name):
            return {
                "Kernel_Name": name,
                "Start_Timestamp": "10",
                "End_Timestamp": "20",
                "Scratch_Size": "8",
            }

        trace = bench.trace_stats(
            [
                kernel(name)
                for name in (
                    "copy_v",
                    "affine_dequantize_packed_kernel",
                    "Cijk",
                    "affine_dequantize_packed_kernel",
                    "copy_v",
                    "Cijk",
                )
            ]
        )
        self.assertEqual(trace["observed"], "gemm")
        self.assertEqual(trace["copy_kernels"], 1)
        self.assertEqual(trace["dequant_ns"], 10)
        self.assertEqual(
            bench.trace_stats([kernel("nvfp4_qmv_kernel")])["observed"], "qmv"
        )
        self.assertEqual(bench.trace_stats([kernel("copy_v")])["observed"], "unknown")

    @patch.object(bench, "profile", return_value={"observed": "qmv"})
    @patch.object(bench, "sample", side_effect=[{"us": i} for i in (3, 7, 4, 1)])
    def test_paired_order_and_fallback(self, sample, profile):
        args = argparse.Namespace(
            binary="qmm",
            shape="qwen3-8b.kv",
            layout="nvfp4",
            repeat_row=True,
            pairs=2,
            iterations=8,
            trace=True,
            arms=["auto", "gemm", "wmma"],
        )
        auto, gemm, wmma = bench.sweep(args, 9, {})
        self.assertEqual(auto["median_us"], 2)
        self.assertEqual(gemm["status"], "fallback")
        self.assertEqual(wmma["status"], "unsupported")
        self.assertEqual(sample.call_count, 4)
        self.assertEqual(profile.call_count, 2)
        self.assertTrue(
            all(
                call.args[-1]["QMM_REPEAT_ROW"] == "1" for call in sample.call_args_list
            )
        )


if __name__ == "__main__":
    unittest.main()
