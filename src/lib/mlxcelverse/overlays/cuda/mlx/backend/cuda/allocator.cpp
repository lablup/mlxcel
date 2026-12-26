// Copyright © 2025-2026 Apple Inc.
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/allocator.cpp
// Modified by mlxcel: in builds without NDEBUG, a buffer moved between
// unified and device memory updates the allocation tracker before it frees the
// old pointer, not after. In the old order another thread could be handed the
// freed address and track it in between, and the late `swap_allocation` then
// moved that thread's live entry to the new pointer, so its next
// `verify_graph` aborted with "invalid memory registered" although nothing
// was invalid (lablup/mlxcel#3660).
// Modified by mlxcel: counts the unified (host-visible) buffers handed out, so
// a test can assert that a decode step asks for none (lablup/mlxcel#3667).
// `mlxcel_unified_alloc_stats` reports the requests for a unified buffer
// larger than the scalar pool's block (whether the buffer cache or the driver
// served them), the device buffers moved to unified memory for a host read,
// and the driver allocations behind both.
// Modified by mlxcel: a GPU output is never served from a cached unified
// buffer of a page or more (one a host read moved out of device memory); the
// buffer is freed and the output gets device memory, because writing into
// host-resident managed pages page-faulted on every kernel that reused one.
// Modified by mlxcel: `clear_cache` is gated off once the process starts to
// exit. An `atexit` handler closes the gate, waiting for a clear in flight,
// before the CUDA runtime tears down, and a clear that still finds the runtime
// unloading returns instead of throwing "driver shutting down". A detached
// thread that cleared the cache while `main` returned used to abort the
// process. The handler waits at most 5 s for a clear in flight, so a clear
// stuck in the runtime cannot hang exit (lablup/mlxcel#3962), and the
// test-only `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS` holds a clear inside the gate
// so a test can reproduce that.

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

#ifdef _WIN32
#include "mlx/backend/cuda/wddm.h"
#endif

#include <cuda_runtime.h>
#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

namespace mlx::core {

namespace cu {

constexpr int page_size = 16384;

// Any allocations smaller than this will try to use the small pool
constexpr int small_block_size = 8;

// The small pool size in bytes. This should be a multiple of the host page
// size and small_block_size.
constexpr int small_pool_size = 4 * page_size;

// Unified buffer counters (lablup/mlxcel#3667); see the file header.
std::atomic<uint64_t> unified_requests_{0};
std::atomic<uint64_t> unified_moves_{0};
std::atomic<uint64_t> unified_driver_allocs_{0};
std::atomic<uint64_t> unified_dropped_{0};

void mlxcel_unified_alloc_stats(uint64_t* out) {
  out[0] = unified_requests_.load(std::memory_order_relaxed);
  out[1] = unified_moves_.load(std::memory_order_relaxed);
  out[2] = unified_driver_allocs_.load(std::memory_order_relaxed);
  out[3] = unified_dropped_.load(std::memory_order_relaxed);
}

bool supports_managed_memory() {
  static bool managed_memory = []() {
    int device_count = gpu::device_count();
    for (int i = 0; i < device_count; ++i) {
      auto& d = cu::device(i);
      // Empirically on Windows (and WSL) if there is no concurrentManagedAccess
      // the managed memory also does not work.
      // The same has been observed on NVIDIA Tegra, typically on Jetson Orin
      // Nano boards.
      // NVIDIA documentation describes Windows, WSL, and Tegra as having a
      // specific unified memory paradigm called "Limited unified memory
      // support", which corresponds to concurrentManagedAccess = 0.
      // See:
      //   https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html#table-unified-memory-levels
      //   https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html#um-legacy-devices
      if (!d.concurrent_managed_access()) {
        return false;
      }
    }
    return true;
  }();
  return managed_memory;
}

inline void* unified_malloc(size_t size) {
  unified_driver_allocs_.fetch_add(1, std::memory_order_relaxed);
  void* data = nullptr;
  if (supports_managed_memory()) {
    CHECK_CUDA_ERROR(cudaMallocManaged(&data, size));
  } else {
    CHECK_CUDA_ERROR(cudaMallocHost(&data, size));
  }
  return data;
}

inline void unified_free(void* data) {
  if (supports_managed_memory()) {
    cudaFree(data);
  } else {
    cudaFreeHost(data);
  }
}

#if CUDART_VERSION >= 13000
inline cudaMemLocation cuda_mem_loc(int i) {
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = i;
  return loc;
}
#else
inline int cuda_mem_loc(int i) {
  return i;
}
#endif // CUDART_VERSION >= 13000

SmallSizePool::SmallSizePool() {
  auto num_blocks = small_pool_size / small_block_size;
  buffer_ = new Block[num_blocks];
  next_free_ = buffer_;

  data_ = unified_malloc(small_pool_size);
  if (supports_managed_memory()) {
    int device_count = gpu::device_count();
    for (int i = 0; i < device_count; ++i) {
      if (device(i).concurrent_managed_access()) {
        auto loc = cuda_mem_loc(i);
        CHECK_CUDA_ERROR(cudaMemAdvise(
            data_, small_pool_size, cudaMemAdviseSetAccessedBy, loc));
      }
    }
  }

  auto curr = next_free_;
  for (size_t i = 1; i < num_blocks; ++i) {
    curr->next = buffer_ + i;
    curr = curr->next;
  }
  curr->next = nullptr;
}

SmallSizePool::~SmallSizePool() {
  unified_free(data_);
  delete[] buffer_;
}

CudaBuffer* SmallSizePool::malloc() {
  if (next_free_ == nullptr) {
    return nullptr;
  }
  Block* b = next_free_;
  uint64_t i = next_free_ - buffer_;
  next_free_ = next_free_->next;
  b->buf.data = static_cast<char*>(data_) + i * small_block_size;
  b->buf.size = small_block_size;
  b->buf.device = -1;
  return &b->buf;
}

void SmallSizePool::free(CudaBuffer* buf) {
  auto b = reinterpret_cast<Block*>(buf);
  b->next = next_free_;
  next_free_ = b;
}

bool SmallSizePool::in_pool(CudaBuffer* buf) {
  constexpr int num_blocks = (small_pool_size / small_block_size);
  auto b = reinterpret_cast<Block*>(buf);
  int64_t block_num = b - buffer_;
  return block_num >= 0 && block_num < num_blocks;
}

CudaAllocator::CudaAllocator()
    : buffer_cache_(
          page_size,
          [](CudaBuffer* buf) { return buf->size; },
          [this](CudaBuffer* buf) { free_cuda_buffer(buf); }) {
  size_t free;
  CHECK_CUDA_ERROR(cudaMemGetInfo(&free, &total_memory_));
  memory_limit_ = total_memory_ * 0.95;
  free_limit_ = total_memory_ - memory_limit_;
  max_pool_size_ = memory_limit_;

  int device_count = gpu::device_count();
  free_streams_.resize(device_count);
  mem_pools_.resize(device_count);
  for (int i = 0; i < device_count; ++i) {
    auto& d = device(i);
    if (d.memory_pools()) {
      free_streams_[i] = CudaStream(d);
      CHECK_CUDA_ERROR(cudaDeviceGetDefaultMemPool(&mem_pools_[i], i));
    }
  }
}

std::atomic<bool>& small_outputs_on_device() {
  static std::atomic<bool> on{false};
  return on;
}

// mlxcel: see `CudaAllocator::malloc_async`. Called by the step-graph
// capture (src/lib/mlxcelverse/kernels/step_graph.cpp) around the captured
// evaluation.
void mlxcel_set_small_outputs_on_device(bool on) {
  small_outputs_on_device().store(on, std::memory_order_relaxed);
}

Buffer
CudaAllocator::malloc_async(size_t size, int device, cudaStream_t stream) {
  if (size == 0) {
    return Buffer{new CudaBuffer{nullptr, 0, -1}};
  }

  if (size <= small_block_size) {
    size = 8;
  } else if (size < page_size) {
    size = next_power_of_2(size);
  } else {
    size = page_size * ((size + page_size - 1) / page_size);
  }

  // mlxcel: while a decode step is captured into a CUDA graph (#3668), a
  // GPU output of at most 8 bytes goes to device memory instead of the
  // managed scalar pool. The graph keeps such a buffer and reads it on every
  // replay, while the host keeps allocating its next steps' scalars in the
  // same managed pages, so each replay paid a page fault per shared page
  // (about 200 us each on a B200).
  const bool capturing = stream != nullptr &&
      small_outputs_on_device().load(std::memory_order_relaxed);
  if ((size <= small_block_size && !capturing) || stream == nullptr) {
    device = -1;
  }
  if (device == -1 && size > small_block_size) {
    unified_requests_.fetch_add(1, std::memory_order_relaxed);
  }

  // Find available buffer from cache.
  std::unique_lock lock(mutex_);
  // A capture takes fresh buffers: the cache can hand out a managed buffer
  // a host array freed, which the graph would then keep reading.
  CudaBuffer* buf =
      capturing ? nullptr : buffer_cache_.reuse_from_cache(size);
  // mlxcel: the cache matches on size alone, so a GPU output could be handed
  // a unified buffer that a host read had moved out of device memory
  // (`Buffer::raw_ptr`). Its pages sit on the host after that read, and the
  // kernel writing into it page-faults: plain copies and custom kernels of a
  // few microseconds took 1 to 7 ms. Such a buffer is freed here and the
  // output gets device memory. Unified buffers stay cached for host requests.
  if (buf && device >= 0 && buf->device == -1 && buf->size >= page_size) {
    free_cuda_buffer(buf);
    buf = nullptr;
    unified_dropped_.fetch_add(1, std::memory_order_relaxed);
  }
  if (!buf) {
    // If we have a lot of memory pressure try to reclaim memory from the cache.
    auto cache_size = buffer_cache_.cache_size();
    assert(active_memory_ <= std::numeric_limits<size_t>::max() - cache_size);
    assert(
        size <=
        std::numeric_limits<size_t>::max() - active_memory_ - cache_size);
    size_t mem_required = active_memory_ + cache_size + size;
    if (auto limit = memory_limit_locked(); mem_required > limit) {
      buffer_cache_.release_cached_buffers(mem_required - limit);
    }

    // Try the scalar pool first
    if (size <= small_block_size && device == -1) {
      buf = scalar_pool_.malloc();
    }
    lock.unlock();
    if (!buf) {
      void* data = cuda_malloc_async(size, device, stream);
      buf = new CudaBuffer{data, size, device};
    }
    lock.lock();

    // If any cuda memory pool has too much reserved memory, clear some
    // memory from the cache. This prevents graph / kernel execution failing
    // from OOM
    if (buffer_cache_.cache_size() > 0) {
      for (auto p : mem_pools_) {
        if (p) {
          size_t used = 0;
          CHECK_CUDA_ERROR(cudaMemPoolGetAttribute(
              p, cudaMemPoolAttrReservedMemCurrent, &used));
          if (used > (total_memory_ - free_limit_)) {
            buffer_cache_.release_cached_buffers(free_limit_);
            break;
          }
        }
      }
    }
  }
  active_memory_ += buf->size;
  peak_memory_ = std::max(active_memory_, peak_memory_);

  // Maintain the cache below the requested limit.
  if (buffer_cache_.cache_size() > max_pool_size_) {
    buffer_cache_.release_cached_buffers(
        buffer_cache_.cache_size() - max_pool_size_);
  }
  lock.unlock();
  // Copy to unified memory here if the buffer is not on the right device.
  if (buf->device >= 0 && buf->device != device) {
    move_to_unified_memory(*buf, stream);
  }
#ifndef NDEBUG
  track_allocation(buf->data, size);
#endif
  return Buffer{buf};
}

Buffer CudaAllocator::malloc(size_t size) {
  return malloc_async(size, -1, nullptr);
}

void CudaAllocator::free(Buffer buffer) {
  auto* buf = static_cast<CudaBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  if (buf->size == 0) {
    delete buf;
    return;
  }

#ifndef NDEBUG
  untrack_allocation(buf->data);
#endif

  std::unique_lock lock(mutex_);
  active_memory_ -= buf->size;
  // mlxcel: a device scalar exists only for a captured decode step (see
  // `malloc_async`). Cached, it would be handed to a host scalar request,
  // which moves it to a new managed allocation each time (a
  // `cudaMallocManaged` per request; prefill fell from 4050 to 2000 tok/s).
  if (buf->device >= 0 && buf->size <= small_block_size) {
    free_cuda_buffer(buf);
    return;
  }
  if (buffer_cache_.cache_size() < max_pool_size_ &&
      buffer_cache_.recycle_to_cache(buf)) {
    return;
  }
  free_cuda_buffer(buf);
}

size_t CudaAllocator::size(Buffer buffer) const {
  auto* buf = static_cast<CudaBuffer*>(buffer.ptr());
  if (!buf) {
    return 0;
  }
  return buf->size;
}

void CudaAllocator::move_to_unified_memory(
    CudaBuffer& buf,
    cudaStream_t stream) {
  if (buf.device == -1) {
    return;
  }
  unified_moves_.fetch_add(1, std::memory_order_relaxed);
  void* data = unified_malloc(buf.size);
  cudaMemcpyKind kind =
      supports_managed_memory() ? cudaMemcpyDefault : cudaMemcpyDeviceToHost;
  // Retarget the tracker entry before the old pointer can be reallocated
  // (lablup/mlxcel#3660).
#ifndef NDEBUG
  swap_allocation(buf.data, data);
#endif
  if (stream && mem_pools_[buf.device]) {
    CHECK_CUDA_ERROR(cudaMemcpyAsync(data, buf.data, buf.size, kind, stream));
    cuda_free_async(buf.data, buf.device, stream);
  } else {
    CHECK_CUDA_ERROR(cudaMemcpy(data, buf.data, buf.size, kind));
    cuda_free_async(buf.data, buf.device);
  }
  buf.data = data;
  buf.device = -1;
}

void CudaAllocator::move_to_device_memory(
    CudaBuffer& buf,
    CommandEncoder& encoder) {
  // Allocate device buffer and copy to it.
  int device = encoder.device().cuda_device();
  void* dbuf = cuda_malloc_async(buf.size, device, encoder.stream());
  // Retarget the tracker entry before the old pointer can be reallocated
  // (lablup/mlxcel#3660).
#ifndef NDEBUG
  swap_allocation(buf.data, dbuf);
#endif
  if (mem_pools_[device]) { // async malloc is used
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        dbuf, buf.data, buf.size, cudaMemcpyHostToDevice, encoder.stream()));
    cuda_free_async(buf.data, buf.device, encoder.stream());
    encoder.synchronize();
  } else {
    CHECK_CUDA_ERROR(
        cudaMemcpy(dbuf, buf.data, buf.size, cudaMemcpyHostToDevice));
    cuda_free_async(buf.data, buf.device);
  }
  buf.data = dbuf;
  buf.device = device;
}

// This must be called with mutex_ acquired
void CudaAllocator::free_cuda_buffer(CudaBuffer* buf) {
  if (scalar_pool_.in_pool(buf)) {
    scalar_pool_.free(buf);
  } else {
    cuda_free_async(buf->data, buf->device);
    delete buf;
  }
}

void* CudaAllocator::cuda_malloc_async(
    size_t size,
    int device,
    cudaStream_t stream) {
  void* data = nullptr;
  if (device == -1) {
    data = unified_malloc(size);
  } else {
    cu::device(device).make_current();
    if (mem_pools_[device]) { // supports memory pools
      CHECK_CUDA_ERROR(cudaMallocAsync(&data, size, stream));
    } else {
      CHECK_CUDA_ERROR(cudaMalloc(&data, size));
    }
  }
  if (!data) {
    std::ostringstream msg;
    msg << "[malloc] Unable to allocate " << size << " bytes.";
    throw std::runtime_error(msg.str());
  }
  return data;
}

void CudaAllocator::cuda_free_async(
    void* data,
    int device,
    cudaStream_t stream) {
  if (device == -1) {
    unified_free(data);
  } else {
    // Free asynchronously when memory pools is supported.
    if (mem_pools_[device]) {
      if (!stream) {
        stream = free_streams_[device];
      }
      cudaFreeAsync(data, stream);
    } else {
      cudaFree(data);
    }
  }
}

size_t CudaAllocator::get_active_memory() const {
  std::lock_guard lock(mutex_);
  return active_memory_;
}

size_t CudaAllocator::get_peak_memory() const {
  std::lock_guard lock(mutex_);
  return peak_memory_;
}

void CudaAllocator::reset_peak_memory() {
  std::lock_guard lock(mutex_);
  peak_memory_ = 0;
}

size_t CudaAllocator::get_memory_limit() {
  std::lock_guard lock(mutex_);
  return memory_limit_locked();
}

bool CudaAllocator::over_memory_limit() {
  std::lock_guard lock(mutex_);
  return active_memory_ > memory_limit_locked();
}

size_t CudaAllocator::memory_limit_locked() {
#ifdef _WIN32
  int device = default_device().index;
  return std::min(
      memory_limit_, get_wddm_memory_limit(device, mem_pools_[device]));
#else
  return memory_limit_;
#endif
}

size_t CudaAllocator::set_memory_limit(size_t limit) {
  std::lock_guard lock(mutex_);
  std::swap(limit, memory_limit_);
  return limit;
}

size_t CudaAllocator::get_cache_memory() const {
  std::lock_guard lock(mutex_);
  return buffer_cache_.cache_size();
}

size_t CudaAllocator::set_cache_limit(size_t limit) {
  std::lock_guard lk(mutex_);
  std::swap(limit, max_pool_size_);
  return limit;
}

namespace {

// [mlxcel] Process-exit gate for `clear_cache`. The CUDA runtime tears itself
// down while `exit` runs, and a detached thread that clears the cache then
// either gets "driver shutting down" back or crashes inside libcudart. The
// gate is closed by an `atexit` handler registered right after the allocator
// is built, after the runtime has initialized, so it runs before the runtime's
// teardown. Closing it waits for a clear already in flight; every later clear
// returns without calling CUDA. Both objects are leaked so that they outlive
// static destruction.
//
// What else the worker-exit watcher (`observe_worker_exit` in
// src/server/model_provider.rs) reaches while the process may be exiting
// (lablup/mlxcel#3962):
// - `clear_memory_cache` -> `clear_cache`: gated here.
// - `memory::snapshot()`, twice: `get_active_memory`, `get_peak_memory`,
//   `get_cache_memory` and `get_memory_limit` read allocator counters under
//   `mutex_` and call no CUDA API on Linux, and the host-shadow counter is a
//   ROCm-only bridge stub that returns zeros on CUDA. Not gated, CUDA-free.
//   Two exceptions are not gated: on Windows `get_memory_limit` queries the
//   WDDM budget, which calls `cudaMemPoolGetAttribute`; and if the watcher's
//   call is the process's first use of `allocator()`, constructing it
//   initializes the CUDA runtime. Production joins every watcher before
//   `main` returns, and test providers wait for theirs on drop.
// - `tracing::debug!` and the observer's mutex and condvar: no MLX, no CUDA.
std::timed_mutex& exit_gate_mutex() {
  static auto* m = new std::timed_mutex();
  return *m;
}

// How long the exit handler waits for a clear in flight. A clear stuck in
// `cudaStreamSynchronize` would otherwise hang exit with it.
constexpr auto kExitGateWait = std::chrono::seconds(5);

// Test-only: `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS=<ms>` makes each clear sleep
// that long inside the gate before it calls CUDA, standing in for a stuck
// stream (tests/cuda_clear_cache_at_exit.rs). Read once; unset means 0.
std::chrono::milliseconds clear_cache_test_hold() {
  static const auto hold = [] {
    const char* e = std::getenv("MLXCEL_TEST_CLEAR_CACHE_HOLD_MS");
    if (!e || !*e) {
      return std::chrono::milliseconds(0);
    }
    char* end = nullptr;
    const long long ms = std::strtoll(e, &end, 10);
    if (*end != '\0' || ms <= 0) {
      return std::chrono::milliseconds(0);
    }
    return std::chrono::milliseconds(ms);
  }();
  return hold;
}

std::atomic<bool>& process_exiting() {
  static auto* exiting = new std::atomic<bool>(false);
  return *exiting;
}

void close_exit_gate() {
  // Bounded: after kExitGateWait the flag is set without the mutex and exit
  // proceeds. The clear that still holds the mutex re-checks the flag before
  // each step that calls CUDA, so only a call already inside the runtime can
  // still race the teardown.
  std::unique_lock lk(exit_gate_mutex(), std::defer_lock);
  const bool locked = lk.try_lock_for(kExitGateWait);
  (void)locked;
  process_exiting().store(true, std::memory_order_release);
}

} // namespace

void CudaAllocator::clear_cache() {
  // [mlxcel] Held for the whole clear: the exit handler cannot close the gate
  // while a clear is calling CUDA, and no clear starts once it is closed. The
  // driver reclaims every pool with the process, so skipping is lossless.
  std::lock_guard exit_lk(exit_gate_mutex());
  if (process_exiting().load(std::memory_order_acquire)) {
    return;
  }
  if (const auto hold = clear_cache_test_hold(); hold.count() > 0) {
    std::this_thread::sleep_for(hold);
  }
  // [mlxcel] Re-checked before each step that calls CUDA: the exit handler
  // stops waiting after kExitGateWait and sets the flag without the mutex.
  if (process_exiting().load(std::memory_order_acquire)) {
    return;
  }
  {
    std::lock_guard lk(mutex_);
    buffer_cache_.clear();
  }
  for (size_t i = 0; i < mem_pools_.size(); ++i) {
    if (process_exiting().load(std::memory_order_acquire)) {
      return;
    }
    if (mem_pools_[i]) {
      try {
        cu::device(static_cast<int>(i)).make_current();
        CHECK_CUDA_ERROR(cudaStreamSynchronize(free_streams_[i]));
        CHECK_CUDA_ERROR(cudaMemPoolTrimTo(mem_pools_[i], 0));
      } catch (const std::runtime_error&) {
        // [mlxcel] Fallback for a runtime that began unloading without the
        // exit gate closing first: return instead of letting the exception
        // reach a noexcept FFI caller and turn a clean exit into
        // std::terminate.
        int current = 0;
        if (cudaGetDevice(&current) == cudaErrorCudartUnloading) {
          cudaGetLastError();
          return;
        }
        throw;
      }
    }
  }
}

CudaAllocator& allocator() {
  static auto* allocator_ = []() {
    // Ensure scheduler is created before allocator.
    scheduler::scheduler();
    // By creating the |allocator_| on heap, the destructor of CudaAllocator
    // will not be called on exit and buffers in the cache will be leaked. This
    // can save some time at program exit.
    auto* allocator = new CudaAllocator();
    // [mlxcel] The constructor initialized the CUDA runtime, so this handler
    // runs before the runtime's own teardown at exit.
    std::atexit(close_exit_gate);
    return allocator;
  }();
  return *allocator_;
}

allocator::Data malloc_async(size_t size, CommandEncoder& encoder) {
  return allocator::Data(
      allocator().malloc_async(
          size, encoder.device().cuda_device(), encoder.stream()));
}

} // namespace cu

namespace allocator {

Allocator& allocator() {
  return cu::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto& cbuf = *static_cast<cu::CudaBuffer*>(ptr_);
  cu::allocator().move_to_unified_memory(cbuf);
  return cbuf.data;
}

bool can_reuse_alien_buffer(void* ptr) {
  return true;
}

bool over_memory_limit() {
  return cu::allocator().over_memory_limit();
}

void move_to_device_memory(Buffer buffer, StreamOrDevice s_) {
  if (!buffer.ptr()) {
    return;
  }
  cu::CudaBuffer& buf = *static_cast<cu::CudaBuffer*>(buffer.ptr());
  if (buf.device != -1) { // already on device memory
    return;
  }
  if (buf.size < cu::page_size) { // small buffers are cheap to read over PCIe
    return;
  }
  Stream s = to_stream(s_);
  if (s.device.type != Device::gpu) {
    return;
  }
  cu::allocator().move_to_device_memory(buf, cu::get_command_encoder(s));
}

} // namespace allocator

size_t get_active_memory() {
  return cu::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return cu::allocator().get_peak_memory();
}
void reset_peak_memory() {
  return cu::allocator().reset_peak_memory();
}
size_t set_memory_limit(size_t limit) {
  return cu::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return cu::allocator().get_memory_limit();
}
size_t get_cache_memory() {
  return cu::allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return cu::allocator().set_cache_limit(limit);
}
void clear_cache() {
  cu::allocator().clear_cache();
}

// Not supported in CUDA.
size_t set_wired_limit(size_t) {
  return 0;
}

} // namespace mlx::core
