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
// the captured graph computes what evaluating it would. A custom kernel's
// name, grid and scalar arguments are part of the signature. The parameters
// of MLX's own primitives (a slice's bounds, an axis) are not: `mismatch`
// compares them against the captured step's primitives before a replay, and
// the caller folds values it knows vary into the key.
//
// `adopt` then gives every lazy array of the replayed step the buffer the
// captured step's matching node wrote, and marks it evaluated, so state the
// model keeps (a pool slab handle replaced by an in-place write) is a plain
// evaluated array again without any primitive having run.
//
// Ownership. A graph keeps alive what its step allocated (intermediates and
// outputs) and the small host constants whose contents it was keyed by. It
// holds no reference to a buffer that existed before the step and was keyed
// by address: a pool slab stays solely owned by the pool, so a later
// `slice_update` on it still donates the buffer instead of copying the slab,
// and a node whose output shares such a buffer (an in-place write, a staged
// view) is adopted from the replayed step's own input.
//
// CUDA only. On other builds `available()` is false and `capture` throws.

#include <mlx/array.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlxcel::step_graph {

class Graph;

// Whether this build has the CUDA port and the GPU is the default device.
// Capture works with MLX's CUDA graphs on or off (`MLX_USE_CUDA_GRAPHS=0`,
// which mlxcel sets for Gemma 4): off, the captured nodes form one chain in
// the order a direct launch would have run them.
bool available();

// The lazy graph under `outputs`, in a deterministic post-order: every
// unevaluated array once, siblings of one primitive adjacent.
struct Walk {
  uint64_t signature{0};
  std::vector<mlx::core::array> nodes;
  // The evaluated inputs of the lazy graph in first-visit order, and for
  // each whether the signature took its contents (a small host constant) or
  // its device address (weights, pool slabs, the step-input buffer).
  std::vector<mlx::core::array> leaves;
  std::vector<bool> leaf_by_content;
  // For each leaf, the device address its data starts at (the base the
  // signature hashed), or zero for a leaf taken by content or without data.
  // A graph stores the addresses it captured and `mismatch` compares them,
  // so a replay never rests on the 64-bit signature alone for the one thing
  // a captured kernel node bakes in: where its inputs live.
  std::vector<std::uintptr_t> leaf_addresses;
};
Walk walk(const std::vector<mlx::core::array>& outputs);

// The same walk as text, one line per leaf and per node with what each
// contributes to the signature. Two steps that should share a graph but do
// not differ in the lines a diff of their descriptions shows.
std::string describe(const std::vector<mlx::core::array>& outputs);

// Evaluate `outputs` as one captured graph and return it, not yet launched:
// the caller launches it once for this step and again for later ones.
// `walked` is `walk(outputs)` taken before this call. Throws when the step
// cannot be captured (a node on a stream other than the default GPU stream's
// is refused before anything is evaluated); what it had evaluated by then is
// launched once and waited for or held until it completes, so the caller may
// evaluate `outputs` the ordinary way afterwards. The exception: a message
// starting with `kCaptureFatal` means those nodes could not be launched, so
// arrays of the step may be marked evaluated over unwritten buffers; the
// caller must then fail the step instead of evaluating it.
inline constexpr const char* kCaptureFatal = "[step_graph] fatal: ";
std::shared_ptr<Graph> capture(
    const std::vector<mlx::core::array>& outputs,
    Walk walked);

// Whether every primitive of `walked` has the parameters of the captured
// step's matching primitive (`Primitive::is_equivalent`): a slice's bounds,
// an axis, a kernel scalar. The signature cannot see those, so a step is
// replayed only when this holds too. Returns an empty string on a match, the
// name of the first primitive that differs otherwise. A primitive that
// defines no equivalence is reported as differing, except the ones whose
// parameters the signature and the staging layout already cover.
std::string mismatch(const Graph& graph, const Walk& walked);

// Launch the graph on MLX's stream, behind anything already encoded.
void launch(Graph& graph);

// Issue #3669: launch the graph and queue, behind it on the same stream, a
// copy of output 0 into one of the graph's two pinned readback slots, then
// an event. Returns without waiting. `wait_read` waits on that event only, so
// the host can build and launch the next step before reading this one. A
// third launch of the same graph reuses the slot of the first: its read is
// refused (`wait_read` throws) instead of returning the later tokens.
struct AsyncRead {
  int slot{0};
  uint64_t seq{0};
};
AsyncRead launch_async(Graph& graph, bool fail_record_for_test);

// Wait for the copy `read` names and move its first `bytes` (at most the
// output's size) to `dst`.
void wait_read(
    Graph& graph, const AsyncRead& read, void* dst, size_t bytes, size_t dst_bytes);

// Copy output `index` of the last launch to `dst` (`bytes` must be the
// output's size) and wait for it: one `cudaMemcpyAsync` and one stream
// synchronize.
void read_output(Graph& graph, size_t index, void* dst, size_t bytes);

// Give the lazy arrays of `walked`, a step whose signature equals the
// graph's, the buffers the captured step's nodes own, and mark them
// evaluated. Call after `read_output`, when the launch has completed, or
// right after `launch_async` (issue #3669): the arrays are then marked
// available before their kernels ran, which is sound only for consumers on
// the same stream. They must not be read on the host through MLX; the step's
// tokens come from `wait_read`.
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
