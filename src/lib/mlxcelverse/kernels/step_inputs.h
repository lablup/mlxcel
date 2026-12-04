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

// Persistent per-step input buffers for the CUDA decode step (issue #3667).
//
// A decode step hands the GPU a set of small host-built arrays (token ids,
// RoPE offsets, per-layer page tables, KV write slots). Built with
// `mx::array(host_data, ...)` each one takes a unified buffer from the CUDA
// allocator. Here they live in ONE device buffer that is allocated once and
// keeps its address for the life of the object:
//
//   - `stage` copies the host values into a pinned staging slot and returns a
//     lazy array that is a typed view of the device buffer at that offset;
//   - the view depends on a lazy upload node, so evaluating any consumer
//     first commits MLX's pending graph and then issues one
//     `cudaMemcpyAsync` per used extent (at most two) on MLX's CUDA stream;
//   - `begin_step` starts the next step in the other staging slot, because the
//     lookahead pipeline builds step N+1 while step N's copy may still be
//     queued. A slot is reused only after the event recorded behind its copy
//     has completed.
//
// The buffer has two regions so fixed-size arrays keep the same offsets from
// step to step: the head grows up from offset 0 (arrays whose size depends on
// the batch only), the tail grows down from the end (variable-length arrays
// such as the CSR page indices).
//
// A staged array is valid until the next `begin_step`: a view or an upload
// evaluated after that throws instead of reading another step's values. The
// arrays must not be read on the host through MLX (`array::data` moves the
// buffer to unified memory and would change its address).
//
// CUDA only. On other builds `available()` is false and `create` throws.

#include <mlx/array.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace mlxcel::step_inputs {

class State;

struct Stats {
  uint64_t steps{0};          // begin_step calls
  uint64_t uploads{0};        // upload nodes evaluated
  uint64_t upload_copies{0};  // cudaMemcpyAsync calls issued
  uint64_t upload_bytes{0};   // bytes those copies moved
  uint64_t staged_arrays{0};  // arrays served from the buffer
  uint64_t rejected{0};       // stage calls that did not fit
  uint64_t slot_waits{0};     // begin_step waited for a slot's copy
  uint64_t unevaluated{0};    // views a step left unevaluated
};

// Whether this build has the CUDA port and the GPU is the default device.
bool available();

// One device buffer of at least `capacity_bytes` plus two pinned staging
// slots of the same size. Throws std::runtime_error with the CUDA error
// string when an allocation fails.
std::shared_ptr<State> create(size_t capacity_bytes);

// Start a step: switch staging slots, wait for the copy last issued from the
// new slot, and reset both regions.
void begin_step(State& state);

// Stage `bytes` of host data as an array of `dtype` and `shape` (their product
// times the item size must equal `bytes`). `reserve_bytes`, when larger than
// `bytes`, is the space kept for it, so a caller can pin the offsets of what
// follows. Returns nothing, staging nothing, when the region has no room.
std::optional<mlx::core::array> stage(
    const std::shared_ptr<State>& state,
    const void* data,
    size_t bytes,
    size_t reserve_bytes,
    bool tail,
    mlx::core::Dtype dtype,
    const mlx::core::Shape& shape);

// Issue #3669: stage an array of `dtype` and `shape` in the head region like
// `stage`, but take its bytes from the leading elements of the device array
// `src` instead of the host: the upload copies them device to device after
// the host bytes. `src` must have a buffer now (evaluated, or scheduled on
// the same stream, whose kernels the upload's commit puts ahead of the
// copy), the same item size and be row-contiguous; otherwise, or when the
// region has no room, nothing is staged. The layout is exactly what `stage`
// would give the same shape, so a step fed this way keys like one staged
// from the host. `src` is held until this slot is reused.
std::optional<mlx::core::array> stage_from_device(
    const std::shared_ptr<State>& state,
    const mlx::core::array& src,
    mlx::core::Dtype dtype,
    const mlx::core::Shape& shape);

// Upload the step's staged bytes now (issue #3668): commit MLX's pending
// graph, then one `cudaMemcpyAsync` per used extent, exactly what evaluating
// the upload node does. The node then evaluates to the buffer without
// another copy. A decode-graph step calls this before it launches a captured
// graph, which reads the buffer but holds no upload node.
void flush(State& state);

// Mark every staged view of this step as consumed: a replayed graph read
// them from the buffer without evaluating the lazy views.
void mark_consumed(State& state);

// A hash of this step's staging layout so far: the region, offset, reserved
// size, dtype and shape of every staged array, in call order. Two steps with
// the same hash placed every array at the same device address.
uint64_t layout_hash(const State& state);

// Make this step's layout address-stable (issue #3668): tail requests are
// placed in the head region, so with `reserve_bytes` the offsets of a step
// depend on the call sequence alone and the whole step is one upload extent.
// Reset by `begin_step`.
void pin_layout(State& state);

Stats stats(const State& state);

// Device address of the buffer, for an address-stability assertion.
uintptr_t device_address(const State& state);

size_t capacity(const State& state);

} // namespace mlxcel::step_inputs
