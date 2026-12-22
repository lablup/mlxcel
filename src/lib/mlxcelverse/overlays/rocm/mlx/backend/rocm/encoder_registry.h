// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/backend/rocm/device.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace mlx::core::rocm {

class EncoderRegistry;

// One CommandEncoder and who may be using it. Every field but |encoder|'s
// target and |registry| is guarded by the registry's mutex; a borrower may
// also read |index|, which only changes while nobody borrows the slot.
struct EncoderSlot {
  EncoderRegistry* registry{nullptr};
  int index{-1};
  std::unique_ptr<CommandEncoder> encoder;
  // The live thread whose implicit stream this is, or null.
  const void* owner{nullptr};
  // On the free list: no thread owns the stream, so once nobody borrows the
  // slot its encoder may serve another stream.
  bool retired{false};
  // Threads other than the owner between their first use of the stream in an
  // eval and the finalize or synchronize that ends it.
  int borrowers{0};
  // A thread is waiting for this encoder's work before reusing it.
  bool draining{false};
  uint64_t retired_at{0};
};

// The CommandEncoders of one Device (lablup/mlxcel#4256).
//
// An encoder owns a HIP stream, a Worker thread and event pools, and MLX makes
// a new stream for every thread that evaluates. The encoder of such a
// thread-owned stream is retired when the thread exits, and the next stream
// that needs an encoder takes a retired one, so the count follows the peak
// number of concurrent threads instead of the number of threads ever started.
//
// Encoders are reused, never destroyed, because raw references to them outlive
// the thread: RocmBuffer::alloc_stream in live and cached buffers,
// AtomicEvent::State::stream, the encoder-owned Error an Event points at, and
// Device::rocblas_stream_.
//
// A retired encoder stays registered under its old stream index until it is
// taken. An array the exited thread left unevaluated therefore still finds the
// stream its inputs were queued on, in order. Taking it waits for its work and
// completion handlers first and holds off a lookup of the old index meanwhile,
// so work on that index can only continue elsewhere once the old work is done.
// That wait is bounded (kDrainBudget): if the old work outlasts it, the encoder
// keeps its index and the new stream gets a new encoder.
//
// Encoders have no internal locking and get() returns a reference, so an
// encoder must not be taken from under another thread. A thread that uses a
// stream it does not own borrows the slot until end_borrow(), which
// gpu::finalize and gpu::synchronize call; a borrowed slot is not taken.
// Streams made with new_stream() are not retired when their creator exits and
// need no borrow. (After clear() any stream's encoder is made on demand and is
// free again after each eval, as below.)
class EncoderRegistry {
 public:
  explicit EncoderRegistry(Device& device) : device_(device) {}

  EncoderRegistry(const EncoderRegistry&) = delete;
  EncoderRegistry& operator=(const EncoderRegistry&) = delete;

  // The encoder of |s|, for the calling thread to use until end_borrow(). A
  // stream without one (its encoder was taken, or clear() ran) gets one that
  // is retired again as soon as nobody borrows it.
  CommandEncoder& get(Stream s);
  // Give a new stream its encoder: a retired one if there is one.
  void open(Stream s);
  // Make the calling thread the owner of |s|, retiring it at thread exit. If
  // the thread cannot own it, it is retired at once. Does not throw.
  void adopt(Stream s) noexcept;
  // Record |message| as the failure of |s| and return its encoder's Error, or
  // null if |s| has no encoder. Done under the mutex, so the encoder cannot be
  // given to another stream in between. Makes no HIP call.
  Error* record_error(Stream s, std::shared_ptr<std::string> message);
  // Destroy every encoder, retired ones included. No other thread may be
  // using one.
  void clear();
  // Encoders another stream could take now.
  uint64_t idle();

  // Thread-exit and end-of-eval bookkeeping. Neither makes a HIP call.
  void retire(EncoderSlot& slot);
  void end_borrow(EncoderSlot& slot);

  int hip_device() const {
    return device_.hip_device();
  }

 private:
  using SlotPtr = std::shared_ptr<EncoderSlot>;

  // The reference is to the map's element, valid while |lock| is held.
  const SlotPtr& find_or_open(
      int index,
      bool retired,
      std::unique_lock<std::mutex>& lock);
  // Both release |lock| while they talk to the runtime.
  SlotPtr pick_retired(std::unique_lock<std::mutex>& lock);
  CommandEncoder::Drain drain(
      EncoderSlot& slot,
      std::chrono::steady_clock::time_point deadline,
      std::unique_lock<std::mutex>& lock);
  bool takeable(const EncoderSlot& slot) const;
  void borrow(const SlotPtr& slot);

  Device& device_;
  // MLX's scheduler runs a thread per stream, so lookups are concurrent (incl.
  // cross-stream AtomicEvent::signal during weight materialization) and an
  // unlocked insert would hand back a garbage encoder (lablup/mlxcel#2197).
  std::mutex mtx_;
  std::condition_variable drained_;
  std::unordered_map<int, SlotPtr> slots_;
  uint64_t retire_count_{0};
};

} // namespace mlx::core::rocm
