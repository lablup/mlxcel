// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/encoder_registry.h"
#include "mlx/backend/rocm/rocm.h"
#include "mlx/utils.h"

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

// Wait for |encoder|'s work and handlers and clear what belongs to its old
// stream. False if it failed: it is then marked faulted and stays allocated,
// since events may point at its Error, but is never picked again.
bool drain(CommandEncoder& encoder) {
  try {
    encoder.synchronize();
    encoder.reset_for_reuse();
  } catch (...) {
    encoder.mark_faulted();
  }
  // Polling a busy stream leaves hipErrorNotReady pending, which the caller's
  // next check_launch() would report as its own launch failure.
  (void)hipGetLastError();
  return !encoder.faulted();
}

} // namespace

CommandEncoder& EncoderRegistry::get(Stream s) {
  std::unique_lock lock(mtx_);
  auto slot = find_or_open(s.index, /*retired=*/true, lock);
  borrow(slot);
  return *slot->encoder;
}

void EncoderRegistry::open(Stream s) {
  std::unique_lock lock(mtx_);
  find_or_open(s.index, /*retired=*/false, lock);
}

void EncoderRegistry::adopt(Stream s) {
  std::lock_guard lock(mtx_);
  auto it = slots_.find(s.index);
  if (it == slots_.end()) {
    return;
  }
  thread_encoders().owned.push_back(it->second);
  it->second->owner = &t_identity;
}

CommandEncoder* EncoderRegistry::find(Stream s) {
  std::lock_guard lock(mtx_);
  auto it = slots_.find(s.index);
  return it == slots_.end() ? nullptr : it->second->encoder.get();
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
  return std::count_if(slots_.begin(), slots_.end(), [](const auto& entry) {
    const auto& slot = *entry.second;
    return slot.retired && slot.borrowers == 0 && !slot.draining &&
        !slot.encoder->faulted();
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

EncoderRegistry::SlotPtr EncoderRegistry::find_or_open(
    int index,
    bool retired,
    std::unique_lock<std::mutex>& lock) {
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

    auto slot = pick_retired();
    if (!slot) {
      slot = std::make_shared<EncoderSlot>();
      slot->registry = this;
      slot->index = index;
      slot->retired = retired;
      slot->encoder = std::make_unique<CommandEncoder>(device_);
      slots_.emplace(index, slot);
      g_counters.created.fetch_add(1, std::memory_order_relaxed);
      return slot;
    }

    slot->draining = true;
    lock.unlock();
    const bool usable = drain(*slot->encoder);
    lock.lock();
    slot->draining = false;
    drained_.notify_all();
    if (!usable || slots_.count(index) != 0) {
      // Failed (the next pick skips it), or another thread gave |index| an
      // encoder meanwhile, in which case this one stays retired.
      continue;
    }
    auto node = slots_.extract(slot->index);
    node.key() = index;
    slot->index = index;
    slot->retired = retired;
    slots_.insert(std::move(node));
    g_counters.reused.fetch_add(1, std::memory_order_relaxed);
    return slot;
  }
}

// A retired encoder nobody uses, preferably one whose work is done, else the
// one retired longest ago: waiting for it, rather than making another, is what
// bounds the count when threads exit with work in flight.
EncoderRegistry::SlotPtr EncoderRegistry::pick_retired() {
  SlotPtr busy;
  for (auto& [index, slot] : slots_) {
    if (!slot->retired || slot->borrowers > 0 || slot->draining ||
        slot->encoder->faulted()) {
      continue;
    }
    const hipError_t status = hipStreamQuery(slot->encoder->stream());
    if (status == hipSuccess) {
      return slot;
    }
    (void)hipGetLastError();
    if (status == hipErrorNotReady &&
        (!busy || slot->retired_at < busy->retired_at)) {
      busy = slot;
    }
  }
  return busy;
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
  auto& borrowed = thread_encoders().borrowed;
  auto it = std::find_if(borrowed.begin(), borrowed.end(), [&](auto& slot) {
    return slot->index == s.index &&
        slot->registry->hip_device() == s.device.index;
  });
  if (it == borrowed.end()) {
    return;
  }
  auto slot = std::move(*it);
  borrowed.erase(it);
  t_borrowed = borrowed.size();
  slot->registry->end_borrow(*slot);
}

void adopt_thread_stream(Stream s) {
  // The main thread's streams live as long as the process, as before.
  if (s.device.type != mlx::core::Device::gpu || is_main_thread() ||
      t_exited) {
    return;
  }
  device(s.device).encoders().adopt(s);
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
