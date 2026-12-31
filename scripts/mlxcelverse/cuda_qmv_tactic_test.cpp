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

#include "mlx/backend/cuda/quantized/qmm/qmv_tactic.h"
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include "kernel_tactics.h"
#endif

#include <cassert>

int main() {
    using namespace mlxcel::tactics;
#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
    constexpr auto op = Op::AffineQmvLayout;
    assert(qmv_tactic != nullptr);
    assert(qmv_tactic(op, 123, 1) == -1);
    assert(kernel_tactic_set(static_cast<int>(op), 123, 1, 82));
    assert(qmv_tactic(op, 123, 1) == 82);
    kernel_tactic_clear();
    assert(qmv_tactic(op, 123, 1) == -1);
#else
    assert(qmv_tactic == nullptr);
#endif
}
