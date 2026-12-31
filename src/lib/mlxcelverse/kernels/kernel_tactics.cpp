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

#include "kernel_tactics.h"

#include <atomic>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include "mlx/backend/cuda/quantized/qmm/qmv_tactic.h"
#endif

namespace mlxcel::tactics {
namespace {

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
// Register from the same translation unit as kernel_tactic_set so that a
// static linker pulls in the initializer whenever the tuner uses the table.
struct RegisterQmvTactic {
    RegisterQmvTactic() { qmv_tactic = kernel_tactic; }
} register_qmv_tactic;
#endif

constexpr int kOps = static_cast<int>(Op::Count);

struct Slot {
    std::atomic<int> geometry{-1};
    std::atomic<int> values[kTacticRowBuckets];
    Slot() {
        for (auto& v : values) {
            v.store(-1, std::memory_order_relaxed);
        }
    }
};

struct Table {
    std::atomic<bool> any{false};
    Slot slots[kOps][kTacticGeometries];
};

Table& table() {
    static Table t;
    return t;
}

}  // namespace

int tactic_row_bucket(std::int64_t rows) {
    int b = 0;
    std::int64_t p = 1;
    while (p < rows && b < kTacticRowBuckets - 1) {
        p <<= 1;
        b++;
    }
    return b;
}

int kernel_tactic(Op op, int geometry, std::int64_t rows) {
    auto& t = table();
    if (!t.any.load(std::memory_order_acquire)) {
        return -1;
    }
    const int o = static_cast<int>(op);
    if (o < 0 || o >= kOps) {
        return -1;
    }
    const int b = tactic_row_bucket(rows);
    for (auto& s : t.slots[o]) {
        if (s.geometry.load(std::memory_order_acquire) == geometry) {
            return s.values[b].load(std::memory_order_relaxed);
        }
    }
    return -1;
}

bool kernel_tactic_set(int op, int geometry, std::int64_t rows, int value) {
    if (op < 0 || op >= kOps || geometry < 0) {
        return false;
    }
    auto& t = table();
    const int b = tactic_row_bucket(rows);
    for (auto& s : t.slots[op]) {
        int g = s.geometry.load(std::memory_order_acquire);
        if (g == -1) {
            int expected = -1;
            if (s.geometry.compare_exchange_strong(expected, geometry)) {
                g = geometry;
            } else {
                g = expected;
            }
        }
        if (g == geometry) {
            s.values[b].store(value, std::memory_order_relaxed);
            t.any.store(true, std::memory_order_release);
            return true;
        }
    }
    return false;
}

void kernel_tactic_clear() {
    auto& t = table();
    t.any.store(false, std::memory_order_release);
    for (auto& per_op : t.slots) {
        for (auto& s : per_op) {
            for (auto& v : s.values) {
                v.store(-1, std::memory_order_relaxed);
            }
            s.geometry.store(-1, std::memory_order_release);
        }
    }
}

}  // namespace mlxcel::tactics
