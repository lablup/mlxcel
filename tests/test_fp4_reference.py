# Copyright 2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import math
import pathlib
import sys
import unittest


MODULE_PATH = pathlib.Path(__file__).parents[1] / "scripts" / "fp4_reference.py"
SPEC = importlib.util.spec_from_file_location("fp4_reference", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
fp4 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fp4
SPEC.loader.exec_module(fp4)


class Fp4ReferenceTests(unittest.TestCase):
    def test_manual_e2m1_decoder_covers_signed_values(self):
        expected = (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        )
        self.assertEqual(
            [fp4.decode_e2m1(code) for code in range(16)], list(expected)
        )

    def test_e2m1_rounding_ties_clip_and_preserve_sign(self):
        cases = {
            0.25: 0x0,
            0.75: 0x2,
            1.25: 0x2,
            1.75: 0x4,
            2.5: 0x4,
            3.5: 0x6,
            5.0: 0x6,
            99.0: 0x7,
            -0.75: 0xA,
            -99.0: 0xF,
        }
        for value, code in cases.items():
            self.assertEqual(fp4.encode_e2m1(value), code, value)

    def test_scale_decoders_cover_extremes(self):
        self.assertEqual(fp4.decode_e4m3(0x01), math.ldexp(1.0, -9))
        self.assertEqual(fp4.decode_e4m3(0x7E), 448.0)
        self.assertTrue(math.isnan(fp4.decode_e4m3(0x7F)))
        self.assertEqual(fp4.decode_e8m0(0), math.ldexp(1.0, -127))
        self.assertEqual(fp4.decode_e8m0(254), math.ldexp(1.0, 127))
        self.assertTrue(math.isnan(fp4.decode_e8m0(255)))
        mx = fp4.PackedFp4("mxfp4", 1, 2, bytes([0x11]), bytes([0]))
        self.assertEqual(mx.value(0, 0), math.ldexp(1.0, -128))
        mx = fp4.PackedFp4("mxfp4", 1, 2, bytes([0x11]), bytes([254]))
        self.assertEqual(mx.value(0, 0), math.ldexp(1.0, 126))

    def test_nv_static_and_mx_dynamic_quantizers_cover_zero_blocks(self):
        zeros = [[0.0] * 35]
        nv = fp4.quantize_nvfp4_static(zeros, 0.125)
        mx = fp4.quantize_mxfp4_dynamic(zeros)
        self.assertEqual(nv.packed, bytes(18))
        self.assertEqual(nv.scales, bytes(3))
        self.assertEqual(mx.packed, bytes(18))
        self.assertEqual(mx.scales, bytes([0, 0]))

    def test_k_tails_use_the_last_partial_scale_block(self):
        codes = [list(range(16)) * 2 + [1, 2, 3]]
        packed = fp4.PackedFp4(
            format="nvfp4",
            rows=1,
            cols=35,
            packed=fp4.pack_codes(codes),
            scales=bytes([0x38, 0x40, 0x30]),
            tensor_scale=0.5,
        )
        self.assertEqual(packed.code(0, 34), 3)
        self.assertEqual(packed.value(0, 34), 0.375)

    def test_mxfp4_group32_boundaries_pack_low_nibble_first(self):
        for k in (31, 32, 33, 63, 64, 65):
            with self.subTest(k=k):
                row = [0.0] * k
                row[0:8] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
                packed = fp4.quantize_mxfp4_dynamic([row])
                self.assertEqual(packed.blocks_per_row, (k + 31) // 32)
                self.assertEqual(
                    [packed.code(0, i) for i in range(8)],
                    [0x0, 0x2, 0x2, 0x4, 0x4, 0x6, 0x6, 0x7],
                )
                self.assertEqual(len(packed.packed), (k + 1) // 2)

    def test_mxfp4_e8m0_transitions_zero_outlier_and_nonfinite_policy(self):
        below = math.nextafter(6.0, 0.0)
        above = math.nextafter(6.0, math.inf)
        cases = [
            ([0.0] * 32, 0),
            ([below] + [0.0] * 31, 127),
            ([6.0] + [0.0] * 31, 127),
            ([above] + [0.0] * 31, 128),
            ([math.ldexp(6.0, 127)] + [0.0] * 31, 254),
        ]
        for row, scale in cases:
            with self.subTest(scale=scale, value=row[0]):
                packed = fp4.quantize_mxfp4_dynamic([row])
                self.assertEqual(packed.scales, bytes([scale]))

        for value in (math.inf, -math.inf, math.nan):
            packed = fp4.quantize_mxfp4_dynamic([[value] + [1.0] * 31])
            self.assertEqual(packed.scales, bytes([0xFF]))
            self.assertEqual(packed.packed, bytes(16))

    def test_final_dtype_conversion_rounds_ties_to_even(self):
        self.assertEqual(fp4.round_output(1.00390625, "bf16"), 1.0)
        self.assertEqual(fp4.round_output(1.01171875, "bf16"), 1.015625)
        self.assertEqual(fp4.round_output(1.00048828125, "f16"), 1.0)

    def test_shuffled_experts_use_route_ids_not_storage_order(self):
        activation = fp4.quantize_mxfp4_dynamic([[1.0] * 32])
        expert = lambda code: fp4.PackedFp4(
            format="mxfp4",
            rows=1,
            cols=32,
            packed=fp4.pack_codes([[code] * 32]),
            scales=bytes([127]),
        )
        experts = [expert(4), expert(2), expert(6)]
        got = fp4.routed_reference(activation, experts, [2, 0], [0.25, 0.75])
        self.assertEqual(got, [80.0])

    def test_swapping_scale_blocks_breaks_each_golden_vector(self):
        for format_name in ("nvfp4", "mxfp4"):
            with self.subTest(format=format_name):
                self.assertTrue(fp4.run_golden(format_name, None)["passed"])
                self.assertFalse(
                    fp4.run_golden(format_name, "swap-scales")["passed"]
                )

    def test_execution_trace_rejects_a_forced_fallback(self):
        fallback = {
            "mlxcel_fp4_trace": 1,
            "stage": "execution",
            "format": "nvfp4",
            "op": "dense",
            "shape": {"batch": 1, "rows": 1, "out": 64, "in": 64},
            "requested_mode": "w4a4",
            "effective_mode": "w4a16",
            "device": "sm_121",
            "kernel": "qmv",
            "fallback_reason": "w4a4_path_unavailable",
        }
        with self.assertRaisesRegex(ValueError, "no execution record proves"):
            fp4.validate_execution_records([fallback], "nvfp4", "dense", "w4a4")
        self.assertTrue(
            fp4.validate_execution_records([fallback], "nvfp4", "dense", "w4a16")[
                "passed"
            ]
        )

    def test_execution_trace_parser_accepts_libtest_prefixed_json(self):
        trace = (
            "running 1 test\n"
            "test ffi_tests::nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width ... "
            '{"mlxcel_fp4_trace":1,"stage":"execution","format":"nvfp4",'
            '"op":"gated_mlp","shape":{"batch":1,"rows":513,"out":512,"in":1024},'
            '"requested_mode":"w4a4","effective_mode":"w4a4","device":"sm_121",'
            '"kernel":"nvfp4_static_cublaslt_gelu_mlp","fallback_reason":null}\n'
            "ok\n"
            "test fused_moe_nvfp4_tests::"
            "fused_moe_nvfp4_matches_a_reference_that_quantizes_like_the_kernels ... "
            '{"mlxcel_fp4_trace":1,"stage":"execution","format":"nvfp4",'
            '"op":"routed_moe","shape":{"batch":8,"rows":1,"out":256,"in":128},'
            '"requested_mode":"w4a4","effective_mode":"w4a4","device":"sm_121",'
            '"kernel":"fused_moe_sm12x","fallback_reason":null}\n'
            "ok\n"
        )
        records = fp4.parse_execution_records(trace)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["op"], "gated_mlp")
        self.assertEqual(records[0]["kernel"], "nvfp4_static_cublaslt_gelu_mlp")
        self.assertEqual(records[1]["op"], "routed_moe")
        self.assertEqual(records[1]["kernel"], "fused_moe_sm12x")
        self.assertTrue(
            fp4.validate_execution_records(records, "nvfp4", "gated_mlp", "w4a4")[
                "passed"
            ]
        )
        self.assertTrue(
            fp4.validate_execution_records(records, "nvfp4", "routed_moe", "w4a4")[
                "passed"
            ]
        )

    def test_execution_trace_parser_skips_malformed_marker_before_valid_json(self):
        valid = (
            '{"mlxcel_fp4_trace":1,"stage":"execution","format":"mxfp4",'
            '"op":"dense","shape":{"batch":1,"rows":8,"out":64,"in":64},'
            '"requested_mode":"w4a4","effective_mode":"w4a4","device":"sm_121",'
            '"kernel":"mxfp4_cutlass_block_scaled_gemm","fallback_reason":null}'
        )
        records = fp4.parse_execution_records(
            'test fake ... {"mlxcel_fp4_trace":not-json\n' + valid + " trailing text\n"
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["format"], "mxfp4")

    def test_execution_trace_rejects_inconsistent_or_incomplete_records(self):
        w4a4 = {
            "mlxcel_fp4_trace": 1,
            "stage": "execution",
            "format": "nvfp4",
            "op": "gated_mlp",
            "shape": {"batch": 1, "rows": 1, "out": 64, "in": 64},
            "requested_mode": "w4a16",
            "effective_mode": "w4a4",
            "device": "sm_100",
            "kernel": "static_mlp",
            "fallback_reason": None,
        }
        for record in (w4a4, {**w4a4, "requested_mode": "w4a4", "kernel": ""}):
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "incomplete or inconsistent"):
                    fp4.validate_execution_records(
                        [record], "nvfp4", "gated_mlp", "w4a4"
                    )


if __name__ == "__main__":
    unittest.main()
