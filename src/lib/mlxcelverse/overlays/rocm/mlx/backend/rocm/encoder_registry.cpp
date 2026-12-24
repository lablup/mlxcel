// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/encoder_registry.h"
#include "mlx/backend/rocm/rocm.h"

#include <algorithm>
#include <atomic>
#include <vector>

namespace mlx::core::rocm {

namespace {

struct EncoderCounters {
  std::atomic<uint64_t> created{0};
  std::atomic<uint64_t> destroyed{0};
  std::atomic<uint64_t> reused{0};
};
EncoderCounters g_counters;

// Trivially destructible, so they stay readable while the thread's other
// thread_local objects (Rust's included) are destroyed after ThreadEncoders.
thread_local bool t_exited = false;
thread_local size_t t_borrowed = 0;
// Its address identifies the thread. The address can come back for a later
// thread, but a slot's owner is cleared before its thread is gone.
thread_local char t_identity = 0;

// The slots this thread owns and borrows. Constructed on first use and
// destroyed at thread exit. The destructor only updates bookkeeping on objects
// that are never destroyed (the Device table is leaked): it makes no HIP call
// and waits for no GPU work, so it does not matter whether HIP's own
// thread_local state is already gone, whether the device has faulted, or
// whether the process is exiting (lablup/mlxcel#3962).
struct ThreadEncoders {
  std::vector<std::shared_ptr<EncoderSlot>> owned;
  std::vector<std::shared_ptr<EncoderSlot>> borrowed;

  ~ThreadEncoders() {
    t_exited = true;
    t_borrowed = 0;
    for (auto& slot : borrowed) {
      try {
        slot->registry->end_borrow(*slot);
      } catch (...) {
      }
    }
    for (auto& slot : owned) {
      try {
        slot->registry->retire(*slot);
      } catch (...) {
      }
    }
  }
};

ThreadEncoders& thread_encoders() {
  static thread_local ThreadEncoders state;
  return state;
}

// How long a stream that needs an encoder waits for the work an exited thread
// left on one before it makes another. Giving up costs one more encoder, not
// an error, so this is short and does not follow MLX_ROCM_GPU_WATCHDOG_SECS,
// whose whole seconds bound waits that have no alternative. It is long enough
// for a decode step or a prefill batch to finish, which keeps the count at the
// peak number of threads in normal use, and it limits growth behind a stuck
// kernel to ten encoders a second.
constexpr auto kDrainBudget = std::chrono::milliseconds(100);

} // namespace

CommandEncoder& EncoderRegistry::get(Stream s) {
  std::unique_lock lock(mtx_);
  auto& slot = find_or_open(s.index, /*retired=*/true, lock);
  borrow(slot);
  return *slot->encoder;
}

void EncoderRegistry::open(Stream s) {
  std::unique_lock lock(mtx_);
  // The stream is already listed, so another thread may have found it and
  // opened it on demand; it is an ordinary stream all the same.
  find_or_open(s.index, /*retired=*/false, lock)->retired = false;
}

void EncoderRegistry::adopt(Stream s) noexcept {
  std::lock_guard lock(mtx_);
  auto it = slots_.find(s.index);
  if (it == slots_.end()) {
    return;
  }
  auto& slot = it->second;
  if (!t_exited) {
    try {
      thread_encoders().owned.push_back(slot);
      slot->owner = &t_identity;
      return;
    } catch (...) {
    }
  }
  // Nothing will retire it later.
  slot->retired = true;
  slot->retired_at = ++retire_count_;
}

Error* EncoderRegistry::record_error(
    Stream s,
    std::shared_ptr<std::string> message) {
  std::lock_guard lock(mtx_);
  auto it = slots_.find(s.index);
  if (it == slots_.end()) {
    return nullptr;
  }
  auto& encoder = *it->second->encoder;
  encoder.set_error(std::move(message));
  return &encoder.error();
}

void EncoderRegistry::clear() {
  // Take the encoders out under the lock and destroy them after it is
  // released: ~CommandEncoder waits on in-flight work and releases HIP
  // resources, and must not run while the mutex is held, which get() and
  // find() take from other threads (lablup/mlxcel#2197).
  std::unordered_map<int, SlotPtr> slots;
  {
    std::unique_lock lock(mtx_);
    drained_.wait(lock, [this] {
      return std::none_of(slots_.begin(), slots_.end(), [](const auto& entry) {
        return entry.second->draining;
      });
    });
    slots.swap(slots_);
  }
  // Threads may still list these slots as owned or borrowed, so drop the
  // encoder rather than rely on the last reference to the slot.
  for (auto& [index, slot] : slots) {
    slot->encoder.reset();
    g_counters.destroyed.fetch_add(1, std::memory_order_relaxed);
  }
}

uint64_t EncoderRegistry::idle() {
  std::lock_guard lock(mtx_);
  return std::count_if(slots_.begin(), slots_.end(), [this](const auto& entry) {
    return takeable(*entry.second);
  });
}

void EncoderRegistry::retire(EncoderSlot& slot) {
  std::lock_guard lock(mtx_);
  slot.owner = nullptr;
  slot.retired = true;
  slot.retired_at = ++retire_count_;
}

void EncoderRegistry::end_borrow(EncoderSlot& slot) {
  std::lock_guard lock(mtx_);
  slot.borrowers--;
  slot.retired_at = ++retire_count_;
}

bool EncoderRegistry::takeable(const EncoderSlot& slot) const {
  return slot.retired && slot.borrowers == 0 && !slot.draining &&
      slot.encoder && !slot.encoder->faulted();
}

const EncoderRegistry::SlotPtr& EncoderRegistry::find_or_open(
    int index,
    bool retired,
    std::unique_lock<std::mutex>& lock) {
  // Set once an encoder could not be taken in time: make one instead of
  // spending the budget again.
  bool give_up = false;
  for (;;) {
    if (auto it = slots_.find(index); it != slots_.end()) {
      if (!it->second->draining) {
        return it->second;
      }
      // Being taken for another stream. Work on this index must not start on
      // another encoder before the old one has finished.
      drained_.wait(lock);
      continue;
    }

    auto slot = give_up ? nullptr : pick_retired(lock);
    if (slots_.count(index) != 0 || (slot && !takeable(*slot))) {
      continue; // changed while the lock was released
    }
    if (!slot) {
      slot = std::make_shared<EncoderSlot>();
      slot->registry = this;
      slot->index = index;
      slot->retired = retired;
      slot->encoder = std::make_unique<CommandEncoder>(device_);
      auto it = slots_.emplace(index, std::move(slot)).first;
      g_counters.created.fetch_add(1, std::memory_order_relaxed);
      return it->second;
    }

    const auto result =
        drain(*slot, std::chrono::steady_clock::now() + kDrainBudget, lock);
    if (result == CommandEncoder::Drain::kBusy) {
      // Slow, not failed: it keeps its index, and a lookup that waited for it
      // carries on behind the old work.
      give_up = true;
    }
    if (result != CommandEncoder::Drain::kDone || slots_.count(index) != 0) {
      continue;
    }
    auto node = slots_.extract(slot->index);
    node.key() = index;
    slot->index = index;
    slot->retired = retired;
    g_counters.reused.fetch_add(1, std::memory_order_relaxed);
    return slots_.insert(std::move(node)).position->second;
  }
}

CommandEncoder::Drain EncoderRegistry::drain(
    EncoderSlot& slot,
    std::chrono::steady_clock::time_point deadline,
    std::unique_lock<std::mutex>& lock) {
  slot.draining = true;
  lock.unlock();
  auto result = CommandEncoder::Drain::kBusy;
  try {
    result = slot.encoder->drain_for_reuse(deadline);
  } catch (...) {
    // Out of host memory, say. Nothing is known to be wrong with the stream.
  }
  lock.lock();
  slot.draining = false;
  drained_.notify_all();
  return result;
}

// A retired encoder nobody uses whose work is done, else the one retired
// longest ago. The streams are queried with the lock released, so
// the caller re-checks takeable().
EncoderRegistry::SlotPtr EncoderRegistry::pick_retired(
    std::unique_lock<std::mutex>& lock) {
  std::vector<SlotPtr> candidates;
  for (auto& [index, slot] : slots_) {
    if (takeable(*slot)) {
      candidates.push_back(slot);
    }
  }
  if (candidates.empty()) {
    return nullptr;
  }
  std::sort(
      candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a->retired_at < b->retired_at;
      });
  lock.unlock();
  SlotPtr busy;
  SlotPtr idle;
  for (auto& slot : candidates) {
    const hipError_t status = hipStreamQuery(slot->encoder->stream());
    if (status == hipSuccess) {
      idle = slot;
      break;
    }
    (void)hipGetLastError();
    if (!busy && status == hipErrorNotReady) {
      busy = slot;
    }
  }
  lock.lock();
  return idle ? idle : busy;
}

void EncoderRegistry::borrow(const SlotPtr& slot) {
  if (slot->owner == &t_identity || (!slot->owner && !slot->retired)) {
    return;
  }
  if (t_exited) {
    // Another thread_local destructor is evaluating, and nothing will end this
    // borrow. Losing the encoder for reuse is the safe side.
    slot->borrowers++;
    return;
  }
  auto& borrowed = thread_encoders().borrowed;
  if (std::find(borrowed.begin(), borrowed.end(), slot) != borrowed.end()) {
    return;
  }
  borrowed.push_back(slot);
  t_borrowed = borrowed.size();
  slot->borrowers++;
}

void end_encoder_borrow(Stream s) {
  if (t_borrowed == 0) {
    return;
  }
  // Every match, not the first: after clear() the list can hold the cleared
  // slot of this index next to its successor.
  auto& borrowed = thread_encoders().borrowed;
  std::erase_if(borrowed, [&](auto& slot) {
    if (slot->index != s.index ||
        slot->registry->hip_device() != s.device.index) {
      return false;
    }
    slot->registry->end_borrow(*slot);
    return true;
  });
  t_borrowed = borrowed.size();
}

void adopt_thread_stream(Stream s) {
  if (s.device.type == mlx::core::Device::gpu) {
    device(s.device).encoders().adopt(s);
  }
}

EncoderStats encoder_stats() {
  EncoderStats stats{};
  stats.created = g_counters.created.load(std::memory_order_relaxed);
  stats.destroyed = g_counters.destroyed.load(std::memory_order_relaxed);
  stats.reused = g_counters.reused.load(std::memory_order_relaxed);
  stats.idle = idle_encoders();
  return stats;
}

} // namespace mlx::core::rocm
