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

#pragma once

#include <cstdint>

namespace mlxcel::tactics {
enum class Op : int;

// Standalone libmlx uses the built-in layout rule. When linked into mlxcel,
// the CUDA bridge installs the lookup once at startup, before any launches.
// Both static libraries share this C++17 variable, including on MSVC (#4066).
inline int (*qmv_tactic)(Op, int, std::int64_t) = nullptr;
} // namespace mlxcel::tactics
