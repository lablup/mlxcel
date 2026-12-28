#!/usr/bin/env python3
"""Independent FP4 arithmetic oracle and execution-trace verifier.

This module deliberately does not import MLX, mlxcel, NumPy, or the production
format decoders. It is small enough to audit beside a kernel trace and is used
by the issue #4538 golden-vector tests and paired-run recipe.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence


E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def f32(value: float) -> float:
    """Round one operation result to IEEE float32."""

    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def decode_e2m1(code: int) -> float:
    """Decode one E2M1 nibble from its sign, exponent, and mantissa bits."""

    if not 0 <= code <= 0xF:
        raise ValueError(f"E2M1 code is outside one nibble: {code}")
    sign = -1.0 if code & 0x8 else 1.0
    exponent = (code >> 1) & 0x3
    mantissa = code & 0x1
    if exponent == 0:
        magnitude = 0.5 * mantissa
    else:
        magnitude = math.ldexp(1.0 + 0.5 * mantissa, exponent - 1)
    return math.copysign(magnitude, sign)


def decode_e4m3(code: int) -> float:
    """Decode one finite E4M3FN scale byte, preserving signed zero."""

    if not 0 <= code <= 0xFF:
        raise ValueError(f"E4M3 code is outside one byte: {code}")
    sign = -1.0 if code & 0x80 else 1.0
    exponent = (code >> 3) & 0xF
    mantissa = code & 0x7
    if exponent == 0xF and mantissa == 0x7:
        return math.nan
    if exponent == 0:
        magnitude = math.ldexp(float(mantissa), -9)
    else:
        magnitude = math.ldexp(1.0 + mantissa / 8.0, exponent - 7)
    return math.copysign(magnitude, sign)


def decode_e8m0(code: int) -> float:
    """Decode one unsigned E8M0 scale byte."""

    if not 0 <= code <= 0xFF:
        raise ValueError(f"E8M0 code is outside one byte: {code}")
    if code == 0xFF:
        return math.nan
    return math.ldexp(1.0, code - 127)


def encode_e2m1(value: float) -> int:
    """Round to nearest E2M1, ties to even, and clip at magnitude six."""

    if math.isnan(value):
        raise ValueError("E2M1 cannot encode NaN in this reference")
    sign = 0x8 if math.copysign(1.0, value) < 0.0 else 0
    magnitude = min(abs(value), 6.0)
    code = min(
        range(8),
        key=lambda candidate: (
            abs(E2M1_MAGNITUDES[candidate] - magnitude),
            candidate & 1,
        ),
    )
    return sign | code


def encode_e4m3(value: float) -> int:
    """Round a non-negative scale to E4M3FN, ties to even, clipping at 448."""

    if math.isnan(value) or value < 0.0:
        raise ValueError(f"invalid non-negative E4M3 scale: {value}")
    value = min(value, 448.0)
    finite_positive = [code for code in range(0x7F) if not math.isnan(decode_e4m3(code))]
    return min(
        finite_positive,
        key=lambda candidate: (
            abs(decode_e4m3(candidate) - value),
            candidate & 1,
        ),
    )


def round_output(value: float, dtype: str) -> float:
    """Apply the final projection dtype conversion."""

    value = f32(value)
    if dtype == "f32":
        return value
    if dtype == "f16":
        try:
            return struct.unpack("<e", struct.pack("<e", value))[0]
        except OverflowError:
            return math.copysign(math.inf, value)
    if dtype != "bf16":
        raise ValueError(f"unsupported output dtype: {dtype}")
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if bits & 0x7F80_0000 == 0x7F80_0000:
        return value
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def pack_codes(rows: Sequence[Sequence[int]]) -> bytes:
    """Pack low-nibble-first rows, padding an odd K tail with zero."""

    packed = bytearray()
    for row in rows:
        for offset in range(0, len(row), 2):
            low = row[offset]
            high = row[offset + 1] if offset + 1 < len(row) else 0
            if not 0 <= low <= 0xF or not 0 <= high <= 0xF:
                raise ValueError("FP4 codes must fit in nibbles")
            packed.append(low | high << 4)
    return bytes(packed)


@dataclass(frozen=True)
class PackedFp4:
    """Row-major E2M1 codes and their untiled block scales."""

    format: str
    rows: int
    cols: int
    packed: bytes
    scales: bytes
    tensor_scale: float = 1.0

    @property
    def block(self) -> int:
        if self.format == "nvfp4":
            return 16
        if self.format == "mxfp4":
            return 32
        raise ValueError(f"unsupported FP4 format: {self.format}")

    @property
    def blocks_per_row(self) -> int:
        return (self.cols + self.block - 1) // self.block

    def validate(self) -> None:
        packed_per_row = (self.cols + 1) // 2
        if len(self.packed) != self.rows * packed_per_row:
            raise ValueError("packed plane length does not match rows and columns")
        if len(self.scales) != self.rows * self.blocks_per_row:
            raise ValueError("scale plane length does not match FP4 blocks")
        if not math.isfinite(self.tensor_scale) or self.tensor_scale <= 0.0:
            raise ValueError("tensor scale must be finite and positive")

    def code(self, row: int, col: int) -> int:
        packed_per_row = (self.cols + 1) // 2
        byte = self.packed[row * packed_per_row + col // 2]
        return (byte >> (4 * (col & 1))) & 0xF

    def value(self, row: int, col: int) -> float:
        self.validate()
        scale_code = self.scales[row * self.blocks_per_row + col // self.block]
        scale = decode_e4m3(scale_code) if self.format == "nvfp4" else decode_e8m0(scale_code)
        return f32(f32(decode_e2m1(self.code(row, col)) * scale) * self.tensor_scale)


def _quantize_rows(
    rows: Sequence[Sequence[float]], format_name: str, tensor_scale: float
) -> PackedFp4:
    if not rows or not rows[0]:
        raise ValueError("the reference requires a non-empty matrix")
    cols = len(rows[0])
    if any(len(row) != cols for row in rows):
        raise ValueError("all rows must have the same width")
    block = 16 if format_name == "nvfp4" else 32
    code_rows: list[list[int]] = []
    scale_bytes = bytearray()
    for row in rows:
        codes: list[int] = []
        for start in range(0, cols, block):
            chunk = row[start : start + block]
            if format_name == "mxfp4" and any(not math.isfinite(value) for value in chunk):
                # Production's MX packer makes non-finite input observable to
                # the MMA without relying on an implementation-defined FP4
                # conversion: UE8M0 0xff (NaN), with all data nibbles zero.
                scale_bytes.append(0xFF)
                codes.extend(0 for _ in chunk)
                continue
            amax = max(abs(value) for value in chunk)
            if format_name == "nvfp4":
                scale_code = encode_e4m3(min(amax / (6.0 * tensor_scale), 448.0))
                scale = decode_e4m3(scale_code) * tensor_scale
            else:
                # UE8M0 has no zero.  MLX clamps an all-zero block to its
                # smallest finite scale (code 0, or 2^-127).
                exponent = -127 if amax == 0.0 else math.ceil(math.log2(amax / 6.0))
                exponent = max(-127, min(127, exponent))
                scale_code = exponent + 127
                scale = decode_e8m0(scale_code)
            scale_bytes.append(scale_code)
            codes.extend(encode_e2m1(value / scale if scale != 0.0 else 0.0) for value in chunk)
        code_rows.append(codes)
    return PackedFp4(
        format=format_name,
        rows=len(rows),
        cols=cols,
        packed=pack_codes(code_rows),
        scales=bytes(scale_bytes),
        tensor_scale=tensor_scale,
    )


def quantize_nvfp4_static(
    rows: Sequence[Sequence[float]], tensor_scale: float
) -> PackedFp4:
    """Quantize static NVFP4 activations with block-16 E4M3 scales."""

    return _quantize_rows(rows, "nvfp4", tensor_scale)


def quantize_mxfp4_dynamic(rows: Sequence[Sequence[float]]) -> PackedFp4:
    """Quantize dynamic MXFP4 activations with block-32 E8M0 scales."""

    return _quantize_rows(rows, "mxfp4", 1.0)


def reference_matmul(
    activations: PackedFp4, weights: PackedFp4, output_dtype: str = "f32"
) -> list[list[float]]:
    """Compute A @ W.T with float32 multiply/accumulation and final conversion."""

    activations.validate()
    weights.validate()
    if activations.cols != weights.cols:
        raise ValueError("activation and weight K dimensions differ")
    output: list[list[float]] = []
    for row in range(activations.rows):
        projected: list[float] = []
        for out_col in range(weights.rows):
            accumulator = 0.0
            for inner in range(weights.cols):
                product = f32(activations.value(row, inner) * weights.value(out_col, inner))
                accumulator = f32(accumulator + product)
            projected.append(round_output(accumulator, output_dtype))
        output.append(projected)
    return output


def routed_reference(
    activation: PackedFp4,
    experts: Sequence[PackedFp4],
    expert_ids: Sequence[int],
    routing_weights: Sequence[float],
    output_dtype: str = "f32",
) -> list[float]:
    """Project one token through shuffled experts and combine in float32."""

    if activation.rows != 1 or len(expert_ids) != len(routing_weights):
        raise ValueError("routed reference expects one row and aligned routes")
    width = experts[0].rows
    accumulated = [0.0] * width
    for expert_id, route_weight in zip(expert_ids, routing_weights, strict=True):
        projected = reference_matmul(activation, experts[expert_id], "f32")[0]
        for index, value in enumerate(projected):
            accumulated[index] = f32(accumulated[index] + f32(route_weight * value))
    return [round_output(value, output_dtype) for value in accumulated]


def _fixture(format_name: str) -> tuple[PackedFp4, PackedFp4]:
    cols = 35
    source = [
        [((index * 11) % 29 - 14) * 0.3125 for index in range(cols)],
        [((index * 7) % 23 - 11) * (-0.4375 if index & 1 else 0.1875) for index in range(cols)],
    ]
    activations = (
        quantize_nvfp4_static(source, 0.0625)
        if format_name == "nvfp4"
        else quantize_mxfp4_dynamic(source)
    )
    weight_codes = [
        [(index * 3 + row * 5) & 0xF for index in range(cols)]
        for row in range(3)
    ]
    if format_name == "nvfp4":
        scales = bytes([0x38, 0x40, 0x30, 0x3C, 0x34, 0x42, 0x28, 0x3A, 0x44])
        tensor_scale = 0.5
    else:
        scales = bytes([127, 129, 126, 128, 125, 130])
        tensor_scale = 1.0
    weights = PackedFp4(
        format=format_name,
        rows=3,
        cols=cols,
        packed=pack_codes(weight_codes),
        scales=scales,
        tensor_scale=tensor_scale,
    )
    return activations, weights


GOLDEN_OUTPUTS = {
    "nvfp4": [[-47.0, -12.125, -0.328125], [3.28125, 48.75, -69.5]],
    "mxfp4": [[11.5, -24.0, 13.0], [24.5, 49.25, -135.0]],
}


def run_golden(format_name: str, negative_control: str | None) -> dict[str, object]:
    activations, weights = _fixture(format_name)
    if negative_control == "swap-scales":
        swapped = bytearray(weights.scales)
        blocks = weights.blocks_per_row
        if blocks < 2:
            raise AssertionError("fixture must contain multiple scale blocks")
        for row in range(weights.rows):
            first = row * blocks
            swapped[first], swapped[first + 1] = swapped[first + 1], swapped[first]
        weights = replace(weights, scales=bytes(swapped))
    output = reference_matmul(activations, weights, "bf16")
    expected = GOLDEN_OUTPUTS[format_name]
    passed = output == expected
    return {
        "format": format_name,
        "output_dtype": "bf16",
        "k": weights.cols,
        "block": weights.block,
        "negative_control": negative_control,
        "passed": passed,
        "non_finite": sum(not math.isfinite(value) for row in output for value in row),
        "output": output,
        "expected": expected,
    }


def parse_execution_records(text: str) -> list[dict[str, object]]:
    """Extract trace JSON, including records following libtest's inline prefix."""

    records: list[dict[str, object]] = []
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        cursor = 0
        while (start := line.find("{", cursor)) >= 0:
            try:
                record, consumed = decoder.raw_decode(line[start:])
            except json.JSONDecodeError:
                cursor = start + 1
                continue
            cursor = start + consumed
            if isinstance(record, dict) and record.get("mlxcel_fp4_trace") == 1:
                records.append(record)
    return records


def read_execution_records(path: Path) -> list[dict[str, object]]:
    return parse_execution_records(path.read_text(encoding="utf-8"))


def validate_execution_records(
    records: Iterable[dict[str, object]],
    format_name: str,
    operation: str,
    effective_mode: str,
) -> dict[str, object]:
    matching = [
        record
        for record in records
        if record.get("stage") == "execution"
        and record.get("format") == format_name
        and record.get("op") == operation
        and record.get("effective_mode") == effective_mode
    ]
    if not matching:
        raise ValueError(
            "no execution record proves "
            f"format={format_name} op={operation} effective_mode={effective_mode}"
        )
    valid: list[dict[str, object]] = []
    for record in matching:
        shape = record.get("shape")
        requested = record.get("requested_mode")
        device = record.get("device")
        kernel = record.get("kernel")
        if (
            requested not in {"auto", "w4a4", "w4a16", "invalid"}
            or not isinstance(device, str)
            or not device.startswith("sm_")
            or not device[3:].isdigit()
            or not isinstance(kernel, str)
            or not kernel
            or not isinstance(shape, dict)
            or any(
                type(shape.get(key)) is not int or shape[key] <= 0
                for key in ("batch", "rows", "out", "in")
            )
        ):
            continue
        reason = record.get("fallback_reason")
        if effective_mode == "w4a4":
            if reason is not None or requested in {"w4a16", "invalid"}:
                continue
        elif not isinstance(reason, str) or not reason:
            continue
        valid.append(record)
    if not valid:
        raise ValueError("matching execution records have an incomplete or inconsistent schema")
    return {"passed": True, "matches": len(valid), "records": valid}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    golden = subparsers.add_parser("golden", help="run the committed arithmetic fixture")
    golden.add_argument("--format", choices=("nvfp4", "mxfp4"), required=True)
    golden.add_argument("--negative-control", choices=("swap-scales",))
    trace = subparsers.add_parser("validate-trace", help="require actual FP4 execution evidence")
    trace.add_argument("trace", type=Path)
    trace.add_argument("--format", choices=("nvfp4", "mxfp4"), required=True)
    trace.add_argument("--op", choices=("dense", "routed_moe", "gated_mlp"), required=True)
    trace.add_argument("--effective", choices=("w4a4", "w4a16"), required=True)
    normalize = subparsers.add_parser(
        "normalize-trace", help="write canonical trace JSON without log prefixes"
    )
    normalize.add_argument("trace", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "golden":
            result = run_golden(args.format, args.negative_control)
            print(json.dumps(result, sort_keys=True))
            return 0 if result["passed"] else 1
        if args.command == "normalize-trace":
            for record in read_execution_records(args.trace):
                print(json.dumps(record, sort_keys=True, separators=(",", ":")))
            return 0
        result = validate_execution_records(
            read_execution_records(args.trace), args.format, args.op, args.effective
        )
        print(json.dumps(result, sort_keys=True))
        return 0
    except (OSError, ValueError, AssertionError) as error:
        print(f"fp4 reference check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
