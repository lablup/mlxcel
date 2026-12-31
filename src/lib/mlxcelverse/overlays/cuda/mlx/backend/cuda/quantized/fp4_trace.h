// Copyright 2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Opt-in evidence from the CUDA dispatch sites that actually enqueue FP4
// work. This is separate from load-time selection: an execution record proves
// that the named kernel was reached. The disabled hot path is one cached bool
// and a branch; it performs no allocation, atomic operation, device query, or
// stream synchronization. Enabled traces emit the first shape per
// format/kernel pair as one JSON object on stderr.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace mlx::core::fp4_trace {

enum Site : uint64_t {
  kDenseW4a4Cutlass = uint64_t{1} << 0,
  kDenseW4a4Qqmm = uint64_t{1} << 1,
  kDenseFpQmv = uint64_t{1} << 2,
  kDenseW4a4Prefill = uint64_t{1} << 3,
  kDenseDequantGemm = uint64_t{1} << 4,
  kDenseQmmSm90 = uint64_t{1} << 5,
  kDenseQmmSm80 = uint64_t{1} << 6,
  kDenseQmmNaive = uint64_t{1} << 7,
  kDenseQmv = uint64_t{1} << 8,
  kGatherGroupedGemm = uint64_t{1} << 9,
  kGatherQmmRhsSm80 = uint64_t{1} << 10,
  kGatherQmmSm80 = uint64_t{1} << 11,
  kGatherQmmNaive = uint64_t{1} << 12,
  kGatherQmv = uint64_t{1} << 13,
  kFusedMoeNvfp4 = uint64_t{1} << 14,
  kStaticGatedMlp = uint64_t{1} << 15,
  kDenseFpQmvGeneric = uint64_t{1} << 16,
  kGatherFpQmv = uint64_t{1} << 17,
  kDenseMxW4a4Cutlass = uint64_t{1} << 18,
  kGroupedMxW4a4 = uint64_t{1} << 19,
};

// Offline tuning needs dispatch evidence without printing one JSON record
// per projection in the measured loop.
inline bool mask_only() {
  static const bool value = [] {
    const char* raw = std::getenv("MLXCEL_FP4_TRACE");
    return raw && std::string_view(raw) == "mask";
  }();
  return value;
}

inline bool enabled() {
  static const bool value = [] {
    const char* raw = std::getenv("MLXCEL_FP4_TRACE");
    return mask_only() || (raw && raw[0] == '1' && raw[1] == '\0');
  }();
  return value;
}

inline const char* requested_mode() {
  const char* raw = std::getenv("MLXCEL_FP4_MODE");
  if (!raw) {
    return "auto";
  }
  std::string_view mode(raw);
  constexpr std::string_view spaces = " \t\n\r\f";
  const auto start = mode.find_first_not_of(spaces);
  if (start == std::string_view::npos) {
    return "invalid";
  }
  mode = mode.substr(start, mode.find_last_not_of(spaces) - start + 1);
  if (mode.size() != 4 && mode.size() != 5) {
    return "invalid";
  }
  char normalized[5];
  for (size_t i = 0; i < mode.size(); ++i) {
    const char c = mode[i];
    normalized[i] = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
  }
  const std::string_view value(normalized, mode.size());
  if (value == "auto") {
    return "auto";
  }
  if (value == "w4a4") {
    return "w4a4";
  }
  if (value == "w4a16") {
    return "w4a16";
  }
  return "invalid";
}

inline const char* w4a16_reason() {
  const std::string_view requested(requested_mode());
  if (requested == "w4a16") {
    return "forced_w4a16";
  }
  if (requested == "w4a4") {
    return "w4a4_path_unavailable";
  }
  if (requested == "auto") {
    return "auto_path_not_selected";
  }
  if (requested == "invalid") {
    return "invalid_mode";
  }
  return "auto_path_not_selected";
}

inline std::atomic<uint64_t>& execution_sites() {
  static std::atomic<uint64_t> sites{0};
  return sites;
}

// Test/diagnostic observation of the exact dispatch sites reached while
// tracing is enabled. The disabled hot path still performs no atomic work.
inline uint64_t execution_mask() {
  return execution_sites().load(std::memory_order_relaxed);
}

inline void reset_execution_mask() {
  execution_sites().store(0, std::memory_order_relaxed);
}

inline void execution_once(
    uint64_t site,
    const char* format,
    const char* op,
    int batch,
    int rows,
    int output_width,
    int input_width,
    int cc_major,
    int cc_minor,
    const char* kernel,
    const char* effective_mode,
    const char* fallback_reason,
    const char* phase = nullptr,
    const char* requested = nullptr) {
  if (!enabled()) {
    return;
  }
  // Keep independent one-shot slots for NVFP4 and MXFP4 at the same kernel.
  if (std::string_view(format) == "mxfp4") {
    site <<= 32;
  }
  // A precision trial can change the request at the same kernel site.
  auto seen = execution_sites().fetch_or(site, std::memory_order_relaxed);
  if (mask_only() || ((seen & site) && !phase)) {
    return;
  }
  std::fprintf(
      stderr,
      "{\"mlxcel_fp4_trace\":1,\"stage\":\"execution\",\"format\":\"%s\",\"op\":\"%s\","
      "\"shape\":{\"batch\":%d,\"rows\":%d,\"out\":%d,\"in\":%d},"
      "\"requested_mode\":\"%s\",\"effective_mode\":\"%s\",\"device\":\"sm_%d%d\","
      "\"kernel\":\"%s\",\"fallback_reason\":%s%s%s%s%s%s}\n",
      format,
      op,
      batch,
      rows,
      output_width,
      input_width,
      requested ? requested : requested_mode(),
      effective_mode,
      cc_major,
      cc_minor,
      kernel,
      fallback_reason ? "\"" : "",
      fallback_reason ? fallback_reason : "null",
      fallback_reason ? "\"" : "",
      phase ? ",\"phase\":\"" : "", phase ? phase : "", phase ? "\"" : "");
}

} // namespace mlx::core::fp4_trace
