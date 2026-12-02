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

// Whole-step CUDA graph capture and replay (issue #3668).
//
// A decode step builds a lazy MLX graph and evaluates it. Evaluation is where
// the host time goes on CUDA: every kernel becomes a `cudaGraphAddKernelNode`,
// and every commit a graph update, instantiate or destroy. Here one
// evaluation is captured as ONE `cudaGraph_t` (the encoder's step-capture
// mode in the `device.cpp` overlay) and later steps launch it again instead
// of evaluating.
//
// What makes a later step replayable is decided by `signature`, a hash of the
// step's lazy graph: the primitive of every node with its output shapes and
// dtypes, the topology, and for every evaluated leaf either its device
// address (weights, pool slabs, the step-input buffer) or, for a small
// host-built constant, its contents. A step whose signature equals a captured
// one would hand the GPU the same kernels on the same buffers, so launching
// the captured graph computes what evaluating it would. Values a kernel
// takes by value (a slice offset, a kernel scalar) are not visible to the
// walk: the caller folds those into the key it looks the graph up by.
//
// `adopt` then gives every lazy array of the replayed step the buffer the
// captured step's matching node wrote, and marks it evaluated, so state the
// model keeps (a pool slab handle replaced by an in-place write) is a plain
// evaluated array again without any primitive having run.
//
// CUDA only. On other builds `available()` is false and `capture` throws.

#include <mlx/array.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace mlxcel::step_graph {

class Graph;

// Whether this build has the CUDA port, the GPU is the default device and
// MLX builds CUDA graphs (`MLX_USE_CUDA_GRAPHS` is not 0).
bool available();

// The lazy graph under `outputs`, in a deterministic post-order: every
// unevaluated array once, siblings of one primitive adjacent.
struct Walk {
  uint64_t signature{0};
  std::vector<mlx::core::array> nodes;
};
Walk walk(const std::vector<mlx::core::array>& outputs);

// Evaluate `outputs` as one captured graph and return it, not yet launched:
// the caller launches it once for this step and again for later ones.
// `walked` is `walk(outputs)` taken before this call. Throws when the step
// cannot be captured; what it had evaluated by then is launched once, so the
// caller may evaluate `outputs` the ordinary way afterwards.
std::shared_ptr<Graph> capture(
    const std::vector<mlx::core::array>& outputs,
    Walk walked);

// Launch the graph on MLX's stream, behind anything already encoded.
void launch(Graph& graph);

// Copy output `index` of the last launch to `dst` (`bytes` must be the
// output's size) and wait for it: one `cudaMemcpyAsync` and one stream
// synchronize.
void read_output(Graph& graph, size_t index, void* dst, size_t bytes);

// Give the lazy arrays of `walked`, a step whose signature equals the
// graph's, the buffers the captured step's nodes own, and mark them
// evaluated. Call after `read_output`, when the launch has completed.
void adopt(Graph& graph, Walk& walked);

struct Info {
  uint64_t signature{0};
  size_t nodes{0};        // CUDA graph nodes
  size_t arrays{0};       // lazy arrays of the captured step
  size_t held_bytes{0};   // bytes of the buffers the graph keeps alive
  size_t outputs{0};
};
Info info(const Graph& graph);

// Device address of an evaluated array's data, read without moving the
// buffer (a host read through MLX moves a device buffer to unified memory).
// 0 for an array with no data and on builds without CUDA.
uintptr_t array_address(const mlx::core::array& array);

// Device address and size of output `index`, for address-stability checks.
uintptr_t output_address(const Graph& graph, size_t index);
size_t output_bytes(const Graph& graph, size_t index);

} // namespace mlxcel::step_graph
