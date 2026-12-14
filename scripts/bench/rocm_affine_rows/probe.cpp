// Copyright 2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

// Exercise MLX's quantized_matmul end-to-end, including the view constructor
// and batch fold. Run in a fresh process for each environment selection.
#include <mlx/mlx.h>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace mlx::core;

namespace {
void check(
    int m,
    int n,
    int k,
    int bits,
    int group,
    Dtype dtype,
    std::string_view layout,
    int iterations) {
  const int offset = layout == "misaligned" ? 1 : 8;
  const int step = layout == "interleaved" ? 2 : 1;
  const int pitch = layout == "packed" ? k : k * step + 16;
  const int start = layout == "packed" ? 0 : offset;
  auto backing = random::normal({m + 2, pitch}, dtype);
  auto rows = slice(
      backing, {1, start}, {m + 1, start + step * k}, Shape{1, step});
  if (layout == "batch") {
    rows = expand_dims(rows, 1);
  } else if (layout == "repeat") {
    rows = broadcast_to(slice(rows, {0, 0}, {1, k}), {m, k});
  }
  auto packed = contiguous(rows);
  auto q = quantize(random::normal({n, k}, dtype), group, bits);
  eval(rows, packed, q[0], q[1], q[2]);
  auto project = [&](const array& x) {
    auto y = quantized_matmul(x, q[0], q[1], q[2], true, group, bits);
    eval(y);
    return y;
  };

  // Check bytes before timing. The reference receives the identical values
  // packed by MLX's general contiguous operation outside the QMM primitive.
  auto ref = project(packed);
  auto out = project(rows);
  if (out.shape() != ref.shape() ||
      !array_equal(view(out, uint16), view(ref, uint16)).item<bool>()) {
    throw std::runtime_error("QMM view mismatch for " + std::string(layout) +
                             " M=" + std::to_string(m) +
                             " bits=" + std::to_string(bits));
  }
  const size_t base = get_active_memory();
  reset_peak_memory();
  auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i) {
    project(rows);
  }
  auto elapsed = std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now() - begin);
  std::cout << layout << ',' << m << ',' << n << ',' << k << ',' << bits
            << ',' << group << ',' << (dtype == float16 ? "f16" : "bf16")
            << ',' << rows.strides()[0] << ',' << rows.strides().back() << ','
            << rows.offset() << ',' << get_peak_memory() - base << ','
            << elapsed.count() / iterations << std::endl;
}
} // namespace

int main(int argc, char** argv) {
  random::seed(3995);
  std::cout << "layout,m,n,k,bits,group,dtype,row_stride,col_stride,"
               "offset_bytes,peak_extra_bytes,us" << std::endl;
  if (argc == 2 && std::string_view(argv[1]) == "bench") {
    for (int m : {1, 2, 4, 8, 9}) {
      check(m, 1024, 4096, 4, 64, bfloat16, "batch", 64);
      check(m, 4096, 5376, 4, 64, bfloat16, "padded", 64);
    }
  } else {
    for (int bits : {4, 8, 6}) {
      for (auto layout : {"batch", "padded", "misaligned", "interleaved",
                          "repeat", "packed"}) {
        check(3, 129, 384, bits, 64, bfloat16, layout, 1);
      }
    }
    for (int group : {32, 64, 128}) {
      check(8, 129, 384, 4, group, float16, "padded", 1);
      check(2, 129, 384, 8, group, float16, "batch", 1);
    }
    check(1, 129, 384, 4, 64, bfloat16, "padded", 1);
    check(9, 129, 384, 4, 64, bfloat16, "batch", 1);
  }
}
