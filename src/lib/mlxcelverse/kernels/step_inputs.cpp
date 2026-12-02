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

#include "step_inputs.h"

#include <mlx/primitives.h>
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
#include <stdexcept>
#include <string>
#include <vector>

namespace mlxcel::step_inputs {

namespace mx = mlx::core;

#ifdef MLXCEL_BRIDGE_CUDA_BACKEND

namespace {

constexpr size_t kPage = 16384;
constexpr size_t kAlign = 8;

size_t align_up(size_t n, size_t a) {
  return (n + a - 1) / a * a;
}

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    // Clear the sticky error so the next CUDA call is not blamed for it.
    cudaGetLastError();
    throw std::runtime_error(
        std::string("[step_inputs] ") + what + " failed: " +
        cudaGetErrorString(err));
  }
}

} // namespace

class State {
 public:
  explicit State(size_t capacity_bytes)
      : capacity_(align_up(std::max(capacity_bytes, kPage), kPage)),
        base_(mx::Shape{static_cast<int>(capacity_)}, mx::uint8, nullptr, {}) {
    namespace cu = mx::cu;
    auto stream = mx::default_stream(mx::Device::gpu);
    auto& encoder = cu::get_command_encoder(stream);
    encoder.device().make_current();
    base_.set_data(cu::malloc_async(capacity_, encoder));
    // A leaf with data and no primitive: mark it evaluated so the graph
    // treats it as an input instead of trying to compute it.
    base_.set_status(mx::array::Status::available);
    // The allocator's cache may hand back a unified buffer; this one must be
    // device memory with a fixed address.
    auto* buf = static_cast<cu::CudaBuffer*>(base_.buffer().ptr());
    if (buf->device == -1) {
      cu::allocator().move_to_device_memory(*buf, encoder);
    }
    try {
      for (int i = 0; i < 2; ++i) {
        check(
            cudaHostAlloc(&staging_[i], capacity_, cudaHostAllocDefault),
            "pinned staging allocation");
        std::memset(staging_[i], 0, capacity_);
        check(
            cudaEventCreateWithFlags(&slot_event_[i], cudaEventDisableTiming),
            "event creation");
      }
    } catch (...) {
      // The destructor does not run for a partly constructed object: give
      // back the pinned slots and events acquired before the failure.
      release();
      throw;
    }
    tail_ = capacity_;
  }

  ~State() {
    release();
  }

  State(const State&) = delete;
  State& operator=(const State&) = delete;

  void release() noexcept {
    for (int i = 0; i < 2; ++i) {
      if (slot_event_[i]) {
        cudaEventSynchronize(slot_event_[i]);
        cudaEventDestroy(slot_event_[i]);
        slot_event_[i] = nullptr;
      }
      if (staging_[i]) {
        cudaFreeHost(staging_[i]);
        staging_[i] = nullptr;
      }
    }
  }

  size_t capacity_;
  mx::array base_;
  void* staging_[2] = {nullptr, nullptr};
  cudaEvent_t slot_event_[2] = {nullptr, nullptr};
  bool slot_pending_[2] = {false, false};
  int slot_{0};
  // A step is an epoch; a generation is one upload within it. A step has one
  // generation unless something evaluates part of its graph before the rest
  // is staged, in which case the arrays staged afterwards open the next.
  uint64_t epoch_{0};
  uint64_t gen_{0};
  uint64_t uploaded_gen_{0};
  size_t head_{0};
  size_t tail_{0};
  std::optional<mx::array> upload_node_;
  uint64_t views_created_{0};
  uint64_t views_evaluated_{0};
  Stats stats_;
};

namespace {

// Output shares the device buffer; evaluating it moves this generation's
// staged bytes to the device.
class Upload : public mx::UnaryPrimitive {
 public:
  Upload(
      mx::Stream stream,
      std::weak_ptr<State> state,
      uint64_t epoch,
      uint64_t gen,
      size_t head_start,
      size_t tail_end)
      : mx::UnaryPrimitive(stream),
        state_(std::move(state)),
        epoch_(epoch),
        gen_(gen),
        head_start_(head_start),
        tail_end_(tail_end) {}

  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("[step_inputs] CUDA only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    namespace cu = mx::cu;
    auto st = state_.lock();
    if (!st || st->epoch_ != epoch_ || st->gen_ != gen_) {
      throw std::runtime_error(
          "[step_inputs] an upload was evaluated after its decode step ended");
    }
    out.copy_shared_buffer(inputs[0]);
    auto& encoder = cu::get_command_encoder(stream());
    // Everything staged so far belongs to this generation.
    const size_t head_end = st->head_;
    const size_t tail_start = st->tail_;
    st->uploaded_gen_ = gen_;
    st->stats_.uploads++;
    // Kernels already encoded must run before the copy overwrites what they
    // read, so flush them to the stream first.
    encoder.commit();
    auto* dst = mx::gpu_ptr<uint8_t>(out);
    const auto* src = static_cast<const uint8_t*>(st->staging_[st->slot_]);
    auto copy = [&](size_t begin, size_t end) {
      if (end <= begin) {
        return;
      }
      check(
          cudaMemcpyAsync(
              dst + begin,
              src + begin,
              end - begin,
              cudaMemcpyDefault,
              encoder.stream()),
          "upload (cudaMemcpyAsync)");
      st->stats_.upload_copies++;
      st->stats_.upload_bytes += end - begin;
    };
    copy(head_start_, head_end);
    copy(tail_start, tail_end_);
    check(
        cudaEventRecord(st->slot_event_[st->slot_], encoder.stream()),
        "upload (cudaEventRecord)");
    st->slot_pending_[st->slot_] = true;
  }

  const char* name() const override {
    return "StepInputsUpload";
  }

  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

  std::vector<mx::Shape> output_shapes(
      const std::vector<mx::array>& inputs) override {
    return {inputs[0].shape()};
  }

 private:
  std::weak_ptr<State> state_;
  uint64_t epoch_;
  uint64_t gen_;
  size_t head_start_;
  size_t tail_end_;
};

// A typed view of the device buffer at a byte offset.
class View : public mx::UnaryPrimitive {
 public:
  View(
      mx::Stream stream,
      std::weak_ptr<State> state,
      uint64_t epoch,
      size_t offset,
      mx::Shape shape)
      : mx::UnaryPrimitive(stream),
        state_(std::move(state)),
        epoch_(epoch),
        offset_(offset),
        shape_(std::move(shape)) {}

  void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
    throw std::runtime_error("[step_inputs] CUDA only");
  }

  void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
    auto st = state_.lock();
    if (!st || st->epoch_ != epoch_) {
      throw std::runtime_error(
          "[step_inputs] a staged array was evaluated after its decode step "
          "ended");
    }
    st->views_evaluated_++;
    mx::Strides strides(out.ndim());
    int64_t stride = 1;
    bool one_axis = true;
    int wide_axes = 0;
    for (int i = out.ndim() - 1; i >= 0; --i) {
      strides[i] = stride;
      stride *= out.shape(i);
      wide_axes += out.shape(i) > 1 ? 1 : 0;
    }
    one_axis = wide_axes <= 1;
    mx::array::Flags flags{};
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous = one_axis;
    out.copy_shared_buffer(
        inputs[0],
        strides,
        flags,
        out.size(),
        static_cast<int64_t>(offset_ / out.itemsize()));
  }

  const char* name() const override {
    return "StepInputsView";
  }

  bool is_equivalent(const mx::Primitive&) const override {
    return false;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
    return {shape_};
  }

 private:
  std::weak_ptr<State> state_;
  uint64_t epoch_;
  size_t offset_;
  mx::Shape shape_;
};

} // namespace

bool available() {
  return mx::default_device() == mx::Device::gpu;
}

std::shared_ptr<State> create(size_t capacity_bytes) {
  if (!available()) {
    throw std::runtime_error(
        "[step_inputs] needs a CUDA build with the GPU as the default device");
  }
  return std::make_shared<State>(capacity_bytes);
}

void begin_step(State& st) {
  if (st.views_created_ != st.views_evaluated_) {
    st.stats_.unevaluated += st.views_created_ - st.views_evaluated_;
  }
  st.views_created_ = 0;
  st.views_evaluated_ = 0;
  st.upload_node_.reset();
  st.slot_ ^= 1;
  if (st.slot_pending_[st.slot_]) {
    // The copy last issued from this slot must have read it before the host
    // overwrites it.
    if (cudaEventQuery(st.slot_event_[st.slot_]) != cudaSuccess) {
      cudaGetLastError();
      st.stats_.slot_waits++;
      check(
          cudaEventSynchronize(st.slot_event_[st.slot_]),
          "staging slot wait (cudaEventSynchronize)");
    }
    st.slot_pending_[st.slot_] = false;
  }
  st.head_ = 0;
  st.tail_ = st.capacity_;
  st.epoch_++;
  st.stats_.steps++;
}

std::optional<mx::array> stage(
    const std::shared_ptr<State>& state,
    const void* data,
    size_t bytes,
    size_t reserve_bytes,
    bool tail,
    mx::Dtype dtype,
    const mx::Shape& shape) {
  State& st = *state;
  // Every dimension is checked before it is multiplied, so a negative
  // dimension cannot wrap the product back to `bytes`.
  size_t elems = 1;
  for (auto d : shape) {
    if (d < 0) {
      throw std::invalid_argument("[step_inputs] negative dimension");
    }
    elems *= static_cast<size_t>(d);
    if (elems > st.capacity_) {
      break;
    }
  }
  if (elems > st.capacity_) {
    // More elements than the buffer has bytes: it cannot fit.
    st.stats_.rejected++;
    return std::nullopt;
  }
  if (bytes == 0 || elems * mx::size_of(dtype) != bytes) {
    throw std::invalid_argument(
        "[step_inputs] the staged bytes do not match the shape and dtype");
  }
  // Compared before rounding so a huge reservation cannot wrap `need`.
  const size_t want = std::max(bytes, reserve_bytes);
  if (want > st.tail_ - st.head_ ||
      align_up(want, kAlign) > st.tail_ - st.head_) {
    st.stats_.rejected++;
    return std::nullopt;
  }
  const size_t need = align_up(want, kAlign);
  auto stream = mx::default_stream(mx::default_device());
  // Open a generation when the step has none, or when the open one has
  // already been uploaded (something evaluated part of the step early).
  if (!st.upload_node_ || st.uploaded_gen_ == st.gen_) {
    st.gen_++;
    st.upload_node_ = mx::array(
        st.base_.shape(),
        mx::uint8,
        std::make_shared<Upload>(
            stream, state, st.epoch_, st.gen_, st.head_, st.tail_),
        {st.base_});
  }
  size_t offset;
  if (tail) {
    st.tail_ -= need;
    offset = st.tail_;
  } else {
    offset = st.head_;
    st.head_ += need;
  }
  std::memcpy(
      static_cast<uint8_t*>(st.staging_[st.slot_]) + offset, data, bytes);
  st.views_created_++;
  st.stats_.staged_arrays++;
  return mx::array(
      shape,
      dtype,
      std::make_shared<View>(stream, state, st.epoch_, offset, shape),
      {*st.upload_node_});
}

Stats stats(const State& st) {
  return st.stats_;
}

uintptr_t device_address(const State& st) {
  return reinterpret_cast<uintptr_t>(mx::gpu_ptr<void>(st.base_));
}

size_t capacity(const State& st) {
  return st.capacity_;
}

#else // !MLXCEL_BRIDGE_CUDA_BACKEND

class State {};

bool available() {
  return false;
}

std::shared_ptr<State> create(size_t) {
  throw std::runtime_error("[step_inputs] this build has no CUDA port");
}

void begin_step(State&) {}

std::optional<mx::array> stage(
    const std::shared_ptr<State>&,
    const void*,
    size_t,
    size_t,
    bool,
    mx::Dtype,
    const mx::Shape&) {
  return std::nullopt;
}

Stats stats(const State&) {
  return {};
}

uintptr_t device_address(const State&) {
  return 0;
}

size_t capacity(const State&) {
  return 0;
}

#endif

} // namespace mlxcel::step_inputs
