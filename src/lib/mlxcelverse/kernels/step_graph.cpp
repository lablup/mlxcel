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
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <mlx/transforms.h>
#include <mlx/utils.h>

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND
#include <mlx/backend/cuda/allocator.h>
#include <mlx/backend/cuda/device.h>
#include <mlx/backend/cuda/utils.h>

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstring>
#include <optional>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <variant>
#include <unordered_map>
#include <unordered_set>

namespace mlx::core::cu {
// Defined in the allocator overlay (overlays/cuda/mlx/backend/cuda/allocator.cpp).
void mlxcel_set_small_outputs_on_device(bool on);
} // namespace mlx::core::cu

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

// A content-keyed leaf pointed at a device copy for the capture, and an
// alias of its own buffer to point it back with afterwards.
struct MovedConstant {
  mx::array leaf;
  mx::array original;
};

// Point every content-keyed leaf of `walked` (a small host-built constant in
// managed memory) at a fresh device copy, so the capture records device
// addresses. The caller restores each leaf with `restore_constants` once
// the capture ran: the graph holds the copies (a capture keeps every buffer
// it read that is not address-keyed), and the arrays the model keeps (a
// small norm weight loaded from the host) are left as they were, so later
// steps key exactly as this one did. `MLXCEL_STEP_GRAPH_DEVICE_CONSTANTS=0`
// captures the managed buffers.
std::vector<MovedConstant> move_constants_to_device(const Walk& walked) {
  static const bool enabled = [] {
    const char* e = std::getenv("MLXCEL_STEP_GRAPH_DEVICE_CONSTANTS");
    return !(e && std::string(e) == "0");
  }();
  std::vector<MovedConstant> moved;
  if (!enabled) {
    return moved;
  }
  const auto stream = mx::default_stream(mx::Device::gpu);
  auto& enc = encoder();
  // An alias of each constant's buffer: MLX's `Copy` of a row-contiguous
  // array shares the buffer instead of copying (checked below).
  std::vector<size_t> index;
  std::vector<mx::array> aliases;
  for (size_t i = 0; i < walked.leaves.size(); ++i) {
    if (walked.leaf_by_content[i]) {
      index.push_back(i);
      aliases.push_back(mx::copy(walked.leaves[i], stream));
    }
  }
  if (index.empty()) {
    return moved;
  }
  mx::eval(aliases);
  mx::cu::mlxcel_set_small_outputs_on_device(true);
  try {
    for (size_t j = 0; j < index.size(); ++j) {
      mx::array leaf = walked.leaves[index[j]];
      if (buffer_of(aliases[j]) != buffer_of(leaf) ||
          aliases[j].offset() != leaf.offset()) {
        continue; // not an alias: the leaf could not be restored
      }
      mx::array dev(
          mx::cu::malloc_async(leaf.nbytes(), enc), leaf.shape(), leaf.dtype());
      // Through the CUDA buffers: `array::data` would move a device buffer
      // to unified memory.
      const auto* src =
          static_cast<const char*>(buffer_of(leaf)->data) + leaf.offset();
      check(
          cudaMemcpyAsync(
              buffer_of(dev)->data,
              src,
              leaf.nbytes(),
              cudaMemcpyDefault,
              enc.stream()),
          "copying a step constant to device memory");
      leaf.copy_shared_buffer(dev);
      moved.push_back(MovedConstant{std::move(leaf), std::move(aliases[j])});
    }
  } catch (...) {
    mx::cu::mlxcel_set_small_outputs_on_device(false);
    for (auto& m : moved) {
      m.leaf.copy_shared_buffer(m.original);
    }
    throw;
  }
  mx::cu::mlxcel_set_small_outputs_on_device(false);
  if (!moved.empty()) {
    check(cudaStreamSynchronize(enc.stream()), "step constant copy");
  }
  return moved;
}

void restore_constants(std::vector<MovedConstant>& moved) {
  for (auto& m : moved) {
    m.leaf.copy_shared_buffer(m.original);
  }
  moved.clear();
}

// A capture failure after which arrays of the step may be marked evaluated
// over buffers no kernel wrote (`kCaptureFatal`, step_graph.h): the caller
// must fail the step instead of evaluating it.
[[noreturn]] void fatal(const std::string& what) {
  throw std::runtime_error(std::string(kCaptureFatal) + what);
}

// Leave capture mode with what the evaluation captured launched once, so the
// arrays it marked evaluated hold their values. Fatal when that fails.
void abort_capture(mx::cu::CommandEncoder& enc) {
  try {
    enc.abort_step_capture();
  } catch (const std::exception& e) {
    fatal(std::string("launching the partly captured step failed: ") + e.what());
  } catch (...) {
    fatal("launching the partly captured step failed");
  }
}

} // namespace

class Graph {
 public:
  ~Graph() {
    for (int i = 0; i < 2; ++i) {
      if (read_event_[i]) {
        // A queued readback must finish before its pinned slot goes.
        // Like synchronous readback, this wait has no timeout. The
        // scheduler detects stalled engines (#3692).
        cudaEventSynchronize(read_event_[i]);
        cudaEventDestroy(read_event_[i]);
      }
      if (read_pinned_[i]) {
        cudaFreeHost(read_pinned_[i]);
      }
    }
    if (pinned_) {
      cudaFreeHost(pinned_);
    }
  }

  struct Output {
    mx::array array;
    void* device_ptr;
    size_t bytes;
  };

  // Where a replayed step's node gets its buffer from. A node whose output
  // the captured step allocated owns it here (`owned`). A node whose output
  // shares a buffer that existed before the step and was keyed by address
  // (an in-place write into a pool slab, a staged view) names the input it
  // shares with instead, and takes the replayed step's own input: the graph
  // then holds no reference to that buffer.
  struct Node {
    std::optional<mx::array> owned;
    size_t leaf{0};
    mx::Strides strides;
    mx::array::Flags flags{};
    size_t data_size{0};
    int64_t offset{0}; // elements of the node's item size, from the leaf
  };

  mx::cu::StepGraphCapture capture_;
  // One entry per lazy array of the captured step, in walk order.
  std::vector<Node> nodes_;
  // The captured step's primitives, one per entry of `nodes_` (siblings
  // share one), kept after the arrays detach from them so a later step's
  // primitives can be compared (`mismatch`).
  std::vector<std::shared_ptr<mx::Primitive>> primitives_;
  std::vector<Output> outputs_;
  uint64_t signature_{0};
  // The captured step's leaf addresses and kinds (`Walk::leaf_addresses`),
  // compared on every replay next to the signature.
  std::vector<std::uintptr_t> leaf_addresses_;
  std::vector<bool> leaf_by_content_;
  size_t held_bytes_{0};
  void* pinned_{nullptr};
  size_t pinned_bytes_{0};
  // Issue #3669: two pinned slots an asynchronous launch copies output 0
  // into, the events recorded behind those copies, and which launch last
  // wrote each slot. Allocated at capture.
  void* read_pinned_[2] = {nullptr, nullptr};
  cudaEvent_t read_event_[2] = {nullptr, nullptr};
  uint64_t read_seq_[2] = {0, 0};
  uint64_t read_counter_{0};
  int read_slot_{0};
};

bool available() {
  // The encoder captures with CUDA graphs on (the tracker's dependencies)
  // and off (`MLX_USE_CUDA_GRAPHS=0`, a chain in encode order) alike.
  return mx::default_device() == mx::Device::gpu;
}

namespace {
Walk walk_impl(const std::vector<mx::array>& outputs, std::string* trace);
} // namespace

Walk walk(const std::vector<mx::array>& outputs) {
  return walk_impl(outputs, nullptr);
}

std::string describe(const std::vector<mx::array>& outputs) {
  std::string trace;
  walk_impl(outputs, &trace);
  return trace;
}

namespace {

std::string shape_text(const mx::array& a) {
  std::string s = "[";
  for (auto d : a.shape()) {
    s += std::to_string(d) + ",";
  }
  return s + "] dtype " + std::to_string(static_cast<int>(a.dtype().val()));
}

Walk walk_impl(const std::vector<mx::array>& outputs, std::string* trace) {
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
    w.leaves.push_back(a);
    w.leaf_by_content.push_back(false);
    w.leaf_addresses.push_back(0);
    auto* buf = buffer_of(a);
    if (!buf || !buf->data) {
      hasher.u64(0);
      if (trace) {
        *trace += "leaf " + std::to_string(next - 1) + " " + shape_text(a) +
            " no data\n";
      }
      return;
    }
    const auto* base = static_cast<const char*>(buf->data) + a.offset();
    if (buf->device == -1 && a.nbytes() <= kContentHashBytes &&
        a.flags().row_contiguous && a.is_available()) {
      hasher.u64(1);
      hasher.bytes(base, a.nbytes());
      w.leaf_by_content.back() = true;
      if (trace) {
        Hasher content;
        content.bytes(base, a.nbytes());
        *trace += "leaf " + std::to_string(next - 1) + " " + shape_text(a) +
            " contents " + std::to_string(content.h) + "\n";
      }
    } else {
      // A view at the same address with the same shape but other strides
      // reads other elements, so the layout is part of the key too.
      hasher.u64(2);
      w.leaf_addresses.back() = reinterpret_cast<std::uintptr_t>(base);
      hasher.u64(reinterpret_cast<std::uintptr_t>(base));
      hasher.u64(a.nbytes());
      hasher.u64(a.data_size());
      for (auto stride : a.strides()) {
        hasher.u64(static_cast<uint64_t>(stride));
      }
      const uint64_t flags = (a.flags().row_contiguous ? 1 : 0) |
          (a.flags().col_contiguous ? 2 : 0);
      hasher.u64(flags);
      if (trace) {
        std::string strides = "[";
        for (auto stride : a.strides()) {
          strides += std::to_string(stride) + ",";
        }
        *trace += "leaf " + std::to_string(next - 1) + " " + shape_text(a) +
            " address " +
            std::to_string(reinterpret_cast<std::uintptr_t>(base)) +
            " strides " + strides + "] data size " +
            std::to_string(a.data_size()) + " flags " +
            std::to_string(flags) + "\n";
      }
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
      std::string line;
      if (trace) {
        line = std::string("node ") + node.primitive().name() + " inputs";
      }
      for (const auto& in : node.inputs()) {
        hasher.u64(ordinal.at(in.id()));
        if (trace) {
          line += " " + std::to_string(ordinal.at(in.id()));
        }
      }
      for (auto& o : node.outputs()) {
        ordinal.emplace(o.id(), next++);
        hasher.shape_of(o);
        w.nodes.push_back(o);
        if (trace) {
          line += " -> " + std::to_string(next - 1) + " " + shape_text(o);
        }
      }
      if (trace) {
        *trace += line + " hash " + std::to_string(hasher.h) + "\n";
      }
    }
    hasher.u64(ordinal.at(out.id()));
  }
  w.signature = hasher.h;
  return w;
}

} // namespace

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
  // Buffers keyed by address: they existed before the step and stay owned
  // by whoever owns them. Recognised by `Data` identity, so every array
  // sharing the buffer (a chain of in-place writes, a view) is found. Weak
  // references only, and the walk's own references are released before the
  // evaluation: an extra owner would stop MLX from donating such a buffer
  // (a `slice_update` on a pool slab would copy the slab instead).
  struct AddressLeaf {
    std::weak_ptr<mx::array::Data> data;
    size_t index;
    int64_t offset;
  };
  std::unordered_map<const void*, AddressLeaf> address_leaf;
  for (size_t i = 0; i < walked.leaves.size(); ++i) {
    const auto& data = walked.leaves[i].data_shared_ptr();
    if (data && !walked.leaf_by_content[i]) {
      address_leaf.emplace(
          data.get(), AddressLeaf{data, i, walked.leaves[i].offset()});
    }
  }
  // A host-built constant (a content-keyed leaf) lives in managed memory,
  // which `cudaMallocManaged` packs several to a page, and the graph reads
  // the captured buffer on every replay while the host keeps allocating and
  // writing the next steps' arrays in the same pages. Each host write moves
  // the page to the host and the graph's next read faults it back, about
  // 200 us per fault on a B200 (Gemma 4 31B NVFP4 replayed at 72 tok/s
  // against 114 evaluated). Point every such leaf at a device copy first, so
  // the capture records device addresses. The key is the contents, which the
  // copy keeps.
  // Restored on every exit; the graph keeps the device copies.
  struct RestoreConstants {
    std::vector<MovedConstant> moved;
    ~RestoreConstants() {
      restore_constants(moved);
    }
  } moved_constants{move_constants_to_device(walked)};
  walked.leaves.clear();
  // The leaf `data` shares its buffer with, if any. The control-block
  // comparison rules out a new `Data` that reused a freed one's address.
  auto shared_leaf =
      [&](const std::shared_ptr<mx::array::Data>& data) -> const AddressLeaf* {
    if (!data) {
      return nullptr;
    }
    auto it = address_leaf.find(data.get());
    if (it == address_leaf.end() || it->second.data.owner_before(data) ||
        data.owner_before(it->second.data)) {
      return nullptr;
    }
    return &it->second;
  };

  // The encoder captures the default GPU stream only. A node on another
  // stream (another GPU stream, the CPU) would run outside the graph at
  // capture and never on a replay, whose `adopt` would still mark it
  // evaluated. Refused before anything is evaluated.
  const auto stream = mx::default_stream(mx::Device::gpu);
  for (const auto& node : walked.nodes) {
    if (node.has_primitive() && !(node.primitive().stream() == stream)) {
      throw std::runtime_error(
          std::string("[step_graph] ") + node.primitive().name() +
          " runs on another stream than the capture's");
    }
  }

  std::vector<std::shared_ptr<mx::Primitive>> primitives;
  primitives.reserve(walked.nodes.size());
  for (const auto& node : walked.nodes) {
    primitives.push_back(node.primitive_ptr());
  }

  // Everything that can fail without the GPU comes before the evaluation.
  auto graph = std::make_shared<Graph>();
  size_t largest = 0;
  for (const auto& out : outputs) {
    largest = std::max(largest, out.nbytes());
  }
  graph->pinned_bytes_ = std::max<size_t>(largest, 64);
  check(
      cudaHostAlloc(
          &graph->pinned_, graph->pinned_bytes_, cudaHostAllocDefault),
      "pinned readback allocation");

  auto& enc = encoder();
  enc.device().make_current();
  for (int i = 0; i < 2; ++i) {
    check(
        cudaHostAlloc(
            &graph->read_pinned_[i], graph->pinned_bytes_, cudaHostAllocDefault),
        "pinned asynchronous readback allocation");
    check(
        cudaEventCreateWithFlags(&graph->read_event_[i], cudaEventDisableTiming),
        "readback event creation");
  }

  // From here on every exit leaves the step's arrays holding their values:
  // the captured nodes are launched once (and waited for) before an
  // ordinary failure is reported, and a failure to launch them is fatal.
  try {
    enc.begin_step_capture();
  } catch (const std::exception& e) {
    // It launches what was pending first: a failure there leaves arrays of
    // earlier evaluations unwritten.
    fatal(std::string("starting the capture failed: ") + e.what());
  }
  // Every buffer the captured step allocates is a fresh device buffer, so
  // the graph never reads managed memory the host writes between replays.
  struct DeviceOutputs {
    DeviceOutputs() {
      mx::cu::mlxcel_set_small_outputs_on_device(true);
    }
    ~DeviceOutputs() {
      mx::cu::mlxcel_set_small_outputs_on_device(false);
    }
  };
  try {
    DeviceOutputs device_outputs;
    mx::eval(outputs);
    graph->capture_ = enc.end_step_capture();
  } catch (...) {
    abort_capture(enc);
    throw;
  }
  graph->signature_ = walked.signature;
  graph->leaf_addresses_ = walked.leaf_addresses;
  graph->leaf_by_content_ = walked.leaf_by_content;
  graph->primitives_ = std::move(primitives);

  try {
    // Drop the references the capture took on address-keyed buffers.
    auto& held = graph->capture_.held;
    held.erase(
        std::remove_if(
            held.begin(),
            held.end(),
            [&](const std::shared_ptr<mx::array::Data>& data) {
              return shared_leaf(data) != nullptr;
            }),
        held.end());

    std::unordered_set<const void*> counted;
    graph->nodes_.reserve(walked.nodes.size());
    for (auto& node : walked.nodes) {
      Graph::Node entry;
      if (const auto* leaf = shared_leaf(node.data_shared_ptr())) {
        entry.leaf = leaf->index;
        entry.strides = node.strides();
        entry.flags = node.flags();
        entry.data_size = node.data_size();
        entry.offset = node.itemsize() == 0
            ? 0
            : (node.offset() - leaf->offset) /
                static_cast<int64_t>(node.itemsize());
      } else {
        if (auto* buf = buffer_of(node); buf && counted.insert(buf).second) {
          graph->held_bytes_ += buf->size;
        }
        entry.owned = node;
      }
      graph->nodes_.push_back(std::move(entry));
    }
    walked.nodes.clear();

    for (const auto& out : outputs) {
      auto* buf = buffer_of(out);
      if (!buf || !buf->data || !out.flags().row_contiguous) {
        throw std::runtime_error(
            "[step_graph] a captured output has no contiguous device buffer");
      }
      graph->outputs_.push_back(
          {out, static_cast<char*>(buf->data) + out.offset(), out.nbytes()});
    }
  } catch (...) {
    // The graph is instantiated but has not run, and the step's arrays are
    // marked evaluated: run it once and wait for it before the graph and the
    // buffers it holds go, so the caller may evaluate the step afterwards.
    try {
      enc.launch_step_graph(graph->capture_);
      check(
          cudaStreamSynchronize(enc.stream()),
          "the one launch of a refused capture");
    } catch (const std::exception& e) {
      fatal(std::string("running a refused capture failed: ") + e.what());
    } catch (...) {
      fatal("running a refused capture failed");
    }
    throw;
  }
  return graph;
}

std::string mismatch(const Graph& graph, const Walk& walked) {
  if (walked.signature != graph.signature_ ||
      walked.nodes.size() != graph.primitives_.size()) {
    return "signature";
  }
  // The captured kernels read their inputs at the addresses they were
  // captured with. Compare those directly: the signature hashes them, but a
  // 64-bit hash collision must not be able to launch a graph on other buffers.
  if (walked.leaf_addresses != graph.leaf_addresses_ ||
      walked.leaf_by_content != graph.leaf_by_content_) {
    return "leaf address";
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

AsyncRead launch_async(Graph& graph, bool fail_record_for_test) {
  if (graph.outputs_.empty()) {
    throw std::invalid_argument("[step_graph] the graph has no output");
  }
  const int slot = graph.read_slot_;
  graph.read_slot_ ^= 1;
  graph.read_seq_[slot] = 0;
  auto& enc = encoder();
  enc.device().make_current();
  const auto& out = graph.outputs_[0];
  try {
    enc.launch_step_graph(graph.capture_);
    // Same-stream order copies this output before later launches overwrite it.
    check(
        cudaMemcpyAsync(
            graph.read_pinned_[slot],
            out.device_ptr,
            out.bytes,
            cudaMemcpyDefault,
            enc.stream()),
        "asynchronous readback (cudaMemcpyAsync)");
    check(
        fail_record_for_test ? cudaErrorUnknown
                             : cudaEventRecord(graph.read_event_[slot], enc.stream()),
        "asynchronous readback (cudaEventRecord)");
  } catch (...) {
    // The copy may be queued with no event covering it. Drain it before a
    // caller can drop the graph and free the pinned destination.
    cudaStreamSynchronize(enc.stream());
    throw;
  }
  graph.read_seq_[slot] = ++graph.read_counter_;
  return {slot, graph.read_seq_[slot]};
}

void wait_read(
    Graph& graph, const AsyncRead& read, void* dst, size_t bytes, size_t dst_bytes) {
  if (read.slot < 0 || read.slot > 1 || read.seq == 0 ||
      graph.read_seq_[read.slot] != read.seq) {
    throw std::runtime_error(
        "[step_graph] a pending readback was overwritten by a later launch");
  }
  if (bytes > graph.outputs_.at(0).bytes) {
    throw std::invalid_argument("[step_graph] readback larger than the output");
  }
  if (bytes > dst_bytes) {
    throw std::invalid_argument("[step_graph] readback larger than the destination");
  }
  // Like synchronous readback, the event wait has no timeout. The scheduler
  // detects stalled engines (#3692).
  check(
      cudaEventSynchronize(graph.read_event_[read.slot]),
      "asynchronous readback (cudaEventSynchronize)");
  if (bytes != 0) {
    std::memcpy(dst, graph.read_pinned_[read.slot], bytes);
  }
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
    const auto& node = graph.nodes_[i];
    if (node.owned) {
      a.copy_shared_buffer(*node.owned);
    } else {
      a.copy_shared_buffer(
          walked.leaves.at(node.leaf),
          node.strides,
          node.flags,
          node.data_size,
          node.offset);
    }
    a.set_status(mx::array::Status::available);
  }
  for (auto& a : walked.nodes) {
    if (a.has_primitive()) {
      a.detach();
    }
  }
  walked.nodes.clear();
  walked.leaves.clear();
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

std::string describe(const std::vector<mx::array>&) {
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

AsyncRead launch_async(Graph&, bool) {
  throw std::runtime_error("[step_graph] this build has no CUDA port");
}

void wait_read(Graph&, const AsyncRead&, void*, size_t, size_t) {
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
