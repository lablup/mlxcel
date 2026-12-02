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

// Whole-step CUDA graph capture and replay (issue #3668). See step_graph.h.

#include "step_graph.h"

#include <mlx/fast_primitives.h>
#include <mlx/primitives.h>
#include <mlx/transforms.h>
#include <mlx/utils.h>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include <mlx/backend/cuda/allocator.h>
#include <mlx/backend/cuda/device.h>
#include <mlx/backend/cuda/utils.h>

#include <cuda_runtime.h>
#endif

#include <cstring>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <variant>
#include <unordered_map>
#include <unordered_set>

namespace mlxcel::step_graph {

namespace mx = mlx::core;

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND

namespace {

// A host-built constant up to this size is keyed by its contents: every lazy
// build makes a fresh one at a fresh address, and the captured graph reads
// the captured step's copy, so what has to match is the value.
constexpr size_t kContentHashBytes = 4096;

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    cudaGetLastError();
    throw std::runtime_error(
        std::string("[step_graph] ") + what + " failed: " +
        cudaGetErrorString(err));
  }
}

struct Hasher {
  uint64_t h{1469598103934665603ull};
  void bytes(const void* p, size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
  }
  void u64(uint64_t v) {
    bytes(&v, sizeof(v));
  }
  void str(const char* s) {
    const size_t n = std::strlen(s);
    u64(n);
    bytes(s, n);
  }
  void shape_of(const mx::array& a) {
    u64(a.ndim());
    for (auto d : a.shape()) {
      u64(static_cast<uint64_t>(d));
    }
    u64(static_cast<uint64_t>(a.dtype().val()));
  }
};

// A custom kernel's launch parameters: which kernel, its grid and block,
// its shared memory and the scalars it takes by value.
void hash_custom_kernel(Hasher& hasher, const mx::fast::CustomKernel& kernel) {
  const auto state = kernel.state();
  hasher.str(std::get<0>(state).c_str());
  hasher.u64(std::get<2>(state));
  for (const auto& dims : {std::get<3>(state), std::get<4>(state)}) {
    hasher.u64(static_cast<uint64_t>(std::get<0>(dims)));
    hasher.u64(static_cast<uint64_t>(std::get<1>(dims)));
    hasher.u64(static_cast<uint64_t>(std::get<2>(dims)));
  }
  const auto& init = std::get<7>(state);
  hasher.u64(init.has_value() ? 1 : 0);
  if (init) {
    float v = *init;
    hasher.bytes(&v, sizeof(v));
  }
  for (const auto& scalar : std::get<8>(state)) {
    hasher.u64(scalar.index());
    std::visit(
        [&hasher](auto v) {
          double d = static_cast<double>(v);
          hasher.bytes(&d, sizeof(d));
        },
        scalar);
  }
  hasher.u64(static_cast<uint64_t>(std::get<10>(state)));
}

// Primitives with no `is_equivalent` whose parameters are covered elsewhere:
// a staged view's offset and shape by the staging layout hash, the upload
// node by the buffer's address, and a custom kernel by `hash_custom_kernel`.
bool parameters_covered(const char* name) {
  static const char* const covered[] = {
      "StepInputsView",
      "StepInputsUpload",
      "CustomKernel",
  };
  for (const char* c : covered) {
    if (std::strcmp(name, c) == 0) {
      return true;
    }
  }
  return false;
}

bool is_lazy(const mx::array& a) {
  return a.status() == mx::array::Status::unscheduled && a.has_primitive();
}

mx::cu::CudaBuffer* buffer_of(const mx::array& a) {
  if (!a.data_shared_ptr()) {
    return nullptr;
  }
  return static_cast<mx::cu::CudaBuffer*>(a.buffer().ptr());
}

mx::cu::CommandEncoder& encoder() {
  return mx::cu::get_command_encoder(mx::default_stream(mx::Device::gpu));
}

} // namespace

class Graph {
 public:
  ~Graph() {
    if (pinned_) {
      cudaFreeHost(pinned_);
    }
  }

  struct Output {
    mx::array array;
    void* device_ptr;
    size_t bytes;
  };

  mx::cu::StepGraphCapture capture_;
  // The captured step's lazy arrays in walk order, evaluated: `adopt` hands
  // their buffers to a replayed step's arrays, and they keep every buffer
  // the graph writes alive.
  std::vector<mx::array> nodes_;
  // The captured step's primitives, one per entry of `nodes_` (siblings
  // share one), kept after the arrays detach from them so a later step's
  // primitives can be compared (`mismatch`).
  std::vector<std::shared_ptr<mx::Primitive>> primitives_;
  std::vector<Output> outputs_;
  uint64_t signature_{0};
  size_t held_bytes_{0};
  void* pinned_{nullptr};
  size_t pinned_bytes_{0};
};

bool available() {
  if (mx::default_device() != mx::Device::gpu) {
    return false;
  }
  // The encoder refuses a capture when MLX launches kernels directly.
  const char* raw = std::getenv("MLX_USE_CUDA_GRAPHS");
  return raw == nullptr || std::string(raw) != "0";
}

Walk walk(const std::vector<mx::array>& outputs) {
  Walk w;
  Hasher hasher;
  // Array id -> position in the walk, leaves included, so an input is
  // hashed as "the n-th thing seen" and the topology is part of the hash.
  std::unordered_map<std::uintptr_t, uint64_t> ordinal;
  uint64_t next = 0;

  auto leaf = [&](const mx::array& a) {
    ordinal.emplace(a.id(), next++);
    hasher.u64(0x1eaf);
    hasher.shape_of(a);
    auto* buf = buffer_of(a);
    if (!buf || !buf->data) {
      hasher.u64(0);
      return;
    }
    const auto* base = static_cast<const char*>(buf->data) + a.offset();
    if (buf->device == -1 && a.nbytes() <= kContentHashBytes &&
        a.flags().row_contiguous && a.is_available()) {
      hasher.u64(1);
      hasher.bytes(base, a.nbytes());
    } else {
      hasher.u64(2);
      hasher.u64(reinterpret_cast<std::uintptr_t>(base));
      hasher.u64(a.nbytes());
    }
  };

  struct Frame {
    mx::array arr;
    size_t next_input;
  };
  std::vector<Frame> stack;
  auto enter = [&](const mx::array& a) {
    if (ordinal.count(a.id())) {
      return;
    }
    if (is_lazy(a)) {
      stack.push_back({a, 0});
    } else {
      leaf(a);
    }
  };

  for (const auto& out : outputs) {
    enter(out);
    while (!stack.empty()) {
      auto& top = stack.back();
      const auto& inputs = top.arr.inputs();
      if (top.next_input < inputs.size()) {
        // Copy: `enter` may grow the stack and move `top`.
        mx::array in = inputs[top.next_input++];
        enter(in);
        continue;
      }
      mx::array node = top.arr;
      stack.pop_back();
      if (ordinal.count(node.id())) {
        // Reached again through a sibling that finished first.
        continue;
      }
      hasher.u64(0x90de);
      hasher.str(node.primitive().name());
      if (auto* kernel =
              dynamic_cast<const mx::fast::CustomKernel*>(&node.primitive())) {
        hash_custom_kernel(hasher, *kernel);
      }
      hasher.u64(static_cast<uint64_t>(node.primitive().stream().index));
      hasher.u64(node.inputs().size());
      for (const auto& in : node.inputs()) {
        hasher.u64(ordinal.at(in.id()));
      }
      for (auto& o : node.outputs()) {
        ordinal.emplace(o.id(), next++);
        hasher.shape_of(o);
        w.nodes.push_back(o);
      }
    }
    hasher.u64(ordinal.at(out.id()));
  }
  w.signature = hasher.h;
  return w;
}

std::shared_ptr<Graph> capture(
    const std::vector<mx::array>& outputs,
    Walk walked) {
  if (!available()) {
    throw std::runtime_error(
        "[step_graph] needs a CUDA build with the GPU as the default device");
  }
  if (outputs.empty() || walked.nodes.empty()) {
    throw std::runtime_error("[step_graph] nothing to capture");
  }
  // Buffers that exist before the step: what the graph keeps alive beyond
  // them is the step's own intermediates and outputs.
  std::unordered_set<const void*> before;
  for (const auto& node : walked.nodes) {
    for (const auto& in : node.inputs()) {
      if (!is_lazy(in)) {
        before.insert(buffer_of(in));
      }
    }
  }

  std::vector<std::shared_ptr<mx::Primitive>> primitives;
  primitives.reserve(walked.nodes.size());
  for (const auto& node : walked.nodes) {
    primitives.push_back(node.primitive_ptr());
  }

  auto& enc = encoder();
  enc.device().make_current();
  enc.begin_step_capture();
  try {
    mx::eval(outputs);
  } catch (...) {
    enc.abort_step_capture();
    throw;
  }
  auto graph = std::make_shared<Graph>();
  graph->capture_ = enc.end_step_capture();
  graph->signature_ = walked.signature;
  graph->nodes_ = std::move(walked.nodes);
  graph->primitives_ = std::move(primitives);

  std::unordered_set<const void*> counted;
  for (const auto& node : graph->nodes_) {
    auto* buf = buffer_of(node);
    if (buf && !before.count(buf) && counted.insert(buf).second) {
      graph->held_bytes_ += buf->size;
    }
  }

  size_t largest = 0;
  for (const auto& out : outputs) {
    auto* buf = buffer_of(out);
    if (!buf || !buf->data || !out.flags().row_contiguous) {
      throw std::runtime_error(
          "[step_graph] a captured output has no contiguous device buffer");
    }
    graph->outputs_.push_back(
        {out, static_cast<char*>(buf->data) + out.offset(), out.nbytes()});
    largest = std::max(largest, out.nbytes());
  }
  graph->pinned_bytes_ = std::max<size_t>(largest, 64);
  check(
      cudaHostAlloc(
          &graph->pinned_, graph->pinned_bytes_, cudaHostAllocDefault),
      "pinned readback allocation");
  return graph;
}

std::string mismatch(const Graph& graph, const Walk& walked) {
  if (walked.signature != graph.signature_ ||
      walked.nodes.size() != graph.primitives_.size()) {
    return "signature";
  }
  const mx::Primitive* last = nullptr;
  for (size_t i = 0; i < walked.nodes.size(); ++i) {
    const auto& captured = *graph.primitives_[i];
    if (&captured == last) {
      continue; // a sibling of the previous node
    }
    last = &captured;
    if (!walked.nodes[i].has_primitive()) {
      return "evaluated node";
    }
    const auto& now = walked.nodes[i].primitive();
    if (typeid(captured) != typeid(now)) {
      return std::string(now.name()) + " (type)";
    }
    if (parameters_covered(now.name())) {
      continue;
    }
    if (!captured.is_equivalent(now)) {
      return now.name();
    }
  }
  return {};
}

void launch(Graph& graph) {
  encoder().launch_step_graph(graph.capture_);
}

void read_output(Graph& graph, size_t index, void* dst, size_t bytes) {
  if (index >= graph.outputs_.size() || bytes != graph.outputs_[index].bytes) {
    throw std::invalid_argument("[step_graph] output index or size mismatch");
  }
  auto& enc = encoder();
  enc.device().make_current();
  check(
      cudaMemcpyAsync(
          graph.pinned_,
          graph.outputs_[index].device_ptr,
          bytes,
          cudaMemcpyDefault,
          enc.stream()),
      "readback (cudaMemcpyAsync)");
  check(cudaStreamSynchronize(enc.stream()), "readback (stream synchronize)");
  std::memcpy(dst, graph.pinned_, bytes);
}

void adopt(Graph& graph, Walk& walked) {
  if (walked.signature != graph.signature_ ||
      walked.nodes.size() != graph.nodes_.size()) {
    throw std::invalid_argument(
        "[step_graph] the step does not match the captured graph");
  }
  for (size_t i = 0; i < walked.nodes.size(); ++i) {
    auto& a = walked.nodes[i];
    if (a.id() == graph.nodes_[i].id()) {
      // The captured step itself: already evaluated.
      continue;
    }
    a.copy_shared_buffer(graph.nodes_[i]);
    a.set_status(mx::array::Status::available);
  }
  for (auto& a : walked.nodes) {
    if (a.has_primitive()) {
      a.detach();
    }
  }
  walked.nodes.clear();
}

Info info(const Graph& graph) {
  Info i;
  i.signature = graph.signature_;
  i.nodes = static_cast<size_t>(graph.capture_.nodes);
  i.arrays = graph.nodes_.size();
  i.held_bytes = graph.held_bytes_;
  i.outputs = graph.outputs_.size();
  return i;
}

uintptr_t array_address(const mx::array& array) {
  auto* buf = buffer_of(array);
  if (!buf || !buf->data) {
    return 0;
  }
  return reinterpret_cast<uintptr_t>(
      static_cast<const char*>(buf->data) + array.offset());
}

uintptr_t output_address(const Graph& graph, size_t index) {
  return reinterpret_cast<uintptr_t>(graph.outputs_.at(index).device_ptr);
}

size_t output_bytes(const Graph& graph, size_t index) {
  return graph.outputs_.at(index).bytes;
}

#else // !MLXCEL_BRIDGE_CUDA_BACKEND

class Graph {};

bool available() {
  return false;
}

Walk walk(const std::vector<mx::array>&) {
  return {};
}

std::shared_ptr<Graph> capture(const std::vector<mx::array>&, Walk) {
  throw std::runtime_error("[step_graph] this build has no CUDA port");
}

std::string mismatch(const Graph&, const Walk&) {
  return "no CUDA port";
}

void launch(Graph&) {
  throw std::runtime_error("[step_graph] this build has no CUDA port");
}

void read_output(Graph&, size_t, void*, size_t) {
  throw std::runtime_error("[step_graph] this build has no CUDA port");
}

void adopt(Graph&, Walk&) {
  throw std::runtime_error("[step_graph] this build has no CUDA port");
}

Info info(const Graph&) {
  return {};
}

uintptr_t array_address(const mx::array&) {
  return 0;
}

uintptr_t output_address(const Graph&, size_t) {
  return 0;
}

size_t output_bytes(const Graph&, size_t) {
  return 0;
}

#endif

} // namespace mlxcel::step_graph
