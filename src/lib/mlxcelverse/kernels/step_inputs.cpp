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
#include "step_graph.h"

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
  // Issue #3668: the generation `flush` uploaded, the running layout hash
  // and whether tail requests go to the head region this step.
  uint64_t flushed_gen_{0};
  uint64_t layout_hash_{0};
  bool pinned_{false};
  // Issue #3669: regions whose bytes come from a device array instead of
  // the staging slot, per slot. The upload copies each one device to device
  // after the slot's host bytes, before the slot's event, and the source is
  // held until the slot comes around again (its event has then completed).
  struct Feed {
    mx::array src;
    size_t offset;
    size_t bytes;
  };
  std::vector<Feed> feeds_[2];
  Stats stats_;

  // The copy an upload performs: commit, one copy per used extent from
  // `head_start` and up to `tail_end`, then the slot's event.
  void upload(
      mx::cu::CommandEncoder& encoder,
      size_t head_start,
      size_t tail_end);
};

void State::upload(
    mx::cu::CommandEncoder& encoder,
    size_t head_start,
    size_t tail_end) {
  // Everything staged so far belongs to this generation.
  const size_t head_end = head_;
  const size_t tail_start = tail_;
  uploaded_gen_ = gen_;
  stats_.uploads++;
  // Kernels already encoded must run before the copy overwrites what they
  // read, so flush them to the stream first.
  encoder.commit();
  auto* dst = mx::gpu_ptr<uint8_t>(base_);
  const auto* src = static_cast<const uint8_t*>(staging_[slot_]);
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
    stats_.upload_copies++;
    stats_.upload_bytes += end - begin;
  };
  copy(head_start, head_end);
  copy(tail_start, tail_end);
  // Device-fed regions overwrite what the host copy just put there. The
  // commit above put the kernels that write each source on the stream first.
  // A feed is copied by every upload whose host copy covers it, not only by
  // the first: a `flush` after an early upload re-copies the whole head from
  // the staging slot, whose bytes for a fed region were never written, so a
  // feed issued once would be overwritten by garbage.
  for (auto& feed : feeds_[slot_]) {
    if (feed.offset < head_start || feed.offset >= head_end) {
      continue;
    }
    const auto src = mlxcel::step_graph::array_address(feed.src);
    if (src == 0) {
      throw std::runtime_error(
          "[step_inputs] a device-fed input lost its source buffer");
    }
    check(
        cudaMemcpyAsync(
            dst + feed.offset,
            reinterpret_cast<const void*>(src),
            feed.bytes,
            cudaMemcpyDefault,
            encoder.stream()),
        "device feed (cudaMemcpyAsync)");
    stats_.upload_copies++;
    stats_.upload_bytes += feed.bytes;
  }
  check(
      cudaEventRecord(slot_event_[slot_], encoder.stream()),
      "upload (cudaEventRecord)");
  slot_pending_[slot_] = true;
}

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
    if (st->flushed_gen_ == gen_) {
      // `flush` already moved this generation's bytes (issue #3668).
      return;
    }
    st->upload(cu::get_command_encoder(stream()), head_start_, tail_end_);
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
  // The copies that read these sources were queued before the slot's event.
  st.feeds_[st.slot_].clear();
  st.head_ = 0;
  st.tail_ = st.capacity_;
  st.layout_hash_ = 0;
  st.pinned_ = false;
  st.epoch_++;
  st.stats_.steps++;
}

namespace {

std::optional<mx::array> stage_at(
    const std::shared_ptr<State>& state,
    const void* data,
    size_t bytes,
    size_t reserve_bytes,
    bool tail,
    mx::Dtype dtype,
    const mx::Shape& shape,
    size_t* offset_out) {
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
  if (st.pinned_) {
    tail = false;
  }
  size_t offset;
  if (tail) {
    st.tail_ -= need;
    offset = st.tail_;
  } else {
    offset = st.head_;
    st.head_ += need;
  }
  if (data) {
    std::memcpy(
        static_cast<uint8_t*>(st.staging_[st.slot_]) + offset, data, bytes);
  }
  if (offset_out) {
    *offset_out = offset;
  }
  st.views_created_++;
  st.stats_.staged_arrays++;
  {
    // FNV-1a over what fixes this array's device address and extent.
    auto mix = [&st](uint64_t v) {
      for (int i = 0; i < 8; ++i) {
        st.layout_hash_ ^= (v >> (8 * i)) & 0xff;
        st.layout_hash_ *= 1099511628211ull;
      }
    };
    if (st.layout_hash_ == 0) {
      st.layout_hash_ = 1469598103934665603ull;
    }
    mix(tail ? 1 : 0);
    mix(offset);
    mix(need);
    mix(static_cast<uint64_t>(dtype.val()));
    mix(shape.size());
    for (auto d : shape) {
      mix(static_cast<uint64_t>(d));
    }
  }
  return mx::array(
      shape,
      dtype,
      std::make_shared<View>(stream, state, st.epoch_, offset, shape),
      {*st.upload_node_});
}

} // namespace

std::optional<mx::array> stage(
    const std::shared_ptr<State>& state,
    const void* data,
    size_t bytes,
    size_t reserve_bytes,
    bool tail,
    mx::Dtype dtype,
    const mx::Shape& shape) {
  return stage_at(
      state, data, bytes, reserve_bytes, tail, dtype, shape, nullptr);
}

std::optional<mx::array> stage_from_device(
    const std::shared_ptr<State>& state,
    const mx::array& src,
    mx::Dtype dtype,
    const mx::Shape& shape) {
  size_t elems = 1;
  for (auto d : shape) {
    if (d < 0) {
      throw std::invalid_argument("[step_inputs] negative dimension");
    }
    elems *= static_cast<size_t>(d);
    if (elems > state->capacity_) {
      return std::nullopt;
    }
  }
  const size_t bytes = elems * mx::size_of(dtype);
  // The source's leading `bytes` are copied as they are: same item size, one
  // contiguous run, and a buffer that exists now (an evaluated or scheduled
  // array; an unscheduled one has none yet).
  if (bytes == 0 || src.itemsize() != mx::size_of(dtype) ||
      src.size() < elems || !src.flags().row_contiguous ||
      mlxcel::step_graph::array_address(src) == 0) {
    return std::nullopt;
  }
  size_t offset = 0;
  auto view = stage_at(
      state, nullptr, bytes, 0, false, dtype, shape, &offset);
  if (view) {
    state->feeds_[state->slot_].push_back({src, offset, bytes});
  }
  return view;
}

void flush(State& st) {
  if (!st.upload_node_ || st.uploaded_gen_ == st.gen_) {
    // Nothing staged since the last upload.
    return;
  }
  namespace cu = mx::cu;
  auto& encoder = cu::get_command_encoder(mx::default_stream(mx::Device::gpu));
  encoder.device().make_current();
  // A flushed step is one generation: it starts at offset 0 and ends at the
  // buffer's end, the extents its upload node was created with.
  st.upload(encoder, 0, st.capacity_);
  st.flushed_gen_ = st.gen_;
}

void mark_consumed(State& st) {
  st.views_evaluated_ = st.views_created_;
}

uint64_t layout_hash(const State& st) {
  return st.layout_hash_;
}

void pin_layout(State& st) {
  st.pinned_ = true;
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

std::optional<mx::array> stage_from_device(
    const std::shared_ptr<State>&,
    const mx::array&,
    mx::Dtype,
    const mx::Shape&) {
  return std::nullopt;
}

void flush(State&) {}

void mark_consumed(State&) {}

uint64_t layout_hash(const State&) {
  return 0;
}

void pin_layout(State&) {}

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
