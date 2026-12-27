// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The CUDA overlay also runs without the Rust loader. Mirror the global
// override there, leaving format, shape and device checks at each call site.
#pragma once

#include <cstdlib>
#include <string_view>

namespace mlx::core::fp4_policy {

constexpr bool enabled(std::string_view mode, bool legacy) {
  constexpr std::string_view spaces = " \t\n\r\f";
  const auto start = mode.find_first_not_of(spaces);
  if (start == std::string_view::npos) {
    return false;
  }
  mode = mode.substr(start, mode.find_last_not_of(spaces) - start + 1);
  if (mode.size() != 4) {
    return false;
  }
  char normalized[4] = {};
  for (int i = 0; i < 4; ++i) {
    const char c = mode[i];
    normalized[i] = c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c;
  }
  const std::string_view value(normalized, 4);
  return value == "auto" ? legacy : value == "w4a4";
}

// Check the independent C++ readers even on a host without SM100 hardware.
static_assert(enabled("auto", true) && !enabled("AUTO", false));
static_assert(enabled(" \tW4A4\n", false) && !enabled("w4a16", true));
static_assert(!enabled("", true) && !enabled("w4a4x", true));
static_assert(!enabled("invalid", true) && !enabled("   ", true));

inline bool dense_w4a4(const char* legacy_name) {
  const char* local = std::getenv(legacy_name);
  const bool legacy = local && std::string_view(local) == "1";
  const char* mode = std::getenv("MLXCEL_FP4_MODE");
  return mode ? enabled(mode, legacy) : legacy;
}

// Formats without a legacy rollout switch use only the explicit global mode.
// In particular, `auto` must not silently opt MXFP4 into W4A4.
inline bool dense_w4a4_forced() {
  const char* mode = std::getenv("MLXCEL_FP4_MODE");
  return mode && enabled(mode, false);
}

} // namespace mlx::core::fp4_policy
