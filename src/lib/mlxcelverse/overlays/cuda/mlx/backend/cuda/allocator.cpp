// Copyright © 2025-2026 Apple Inc.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/allocator.cpp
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
// Modified by mlxcel: host-visible and device buffers are cached apart, so a
// GPU output never takes a cached host-visible buffer and a host request
// never takes a device one. Mixed, a host request turned a cached device
// buffer into a new managed one (allocation plus a synchronous copy), and a
// GPU output that later took it back freed it again, and freeing managed or
// pinned memory waits for the whole device: on a B200 serving Gemma 4 31B
// those frees and copies blocked the host for about 3 s of a 10 s c=64 run.
// Writing into host-resident managed pages had also page-faulted every kernel
// that reused one; a GPU output under a page may still take a cached
// host-visible buffer, which is pinned. A full cache or memory pressure frees
// device buffers only.
// A host array of up to 64 MiB moved to device memory is copied from pinned
// staging on a private stream, waiting for that copy only, and its host
// buffer returns to the cache (lablup/mlxcel#3976).
// Modified by mlxcel: host-visible buffers of at most 64 KiB, the scalar pool
// included, come from pinned host memory instead of managed memory
// (`MLXCEL_CUDA_PINNED_MAX`), so a decode step's small host buffers no longer
// migrate between host and device every step (lablup/mlxcel#3976).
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
#include <cstring>
#include <map>
#include <vector>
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

// mlxcel: the cache for host-visible (`device == -1`) buffers; device buffers
// stay in `buffer_cache_` (see the file header). Built by the allocator's
// constructor and guarded by its mutex. The allocator is a leaked singleton,
// so this one is too.
BufferCache<CudaBuffer>* unified_cache_ = nullptr;

// mlxcel: both caches' bytes. Must be called with mutex_ acquired.
size_t cache_size_locked_impl(const BufferCache<CudaBuffer>& device_cache) {
  return device_cache.cache_size() +
      (unified_cache_ ? unified_cache_->cache_size() : 0);
}

// mlxcel: host-visible bytes the cache keeps; beyond this a returned
// host-visible buffer is freed (which waits for the device). Memory pressure
// does not release them (see `release_cached_locked_impl`), so this bounds
// them instead.
constexpr size_t kUnifiedCacheCap = size_t{1} << 30;

// mlxcel: release up to `bytes` of device buffers from the cache. Only
// device buffers are released for memory pressure: freeing them is
// asynchronous and returns pool memory, while the host-visible cache holds
// little device memory and freeing from it waits for the whole device; it is
// emptied by `clear_cache`. Must be called with mutex_ acquired.
void release_cached_locked_impl(
    BufferCache<CudaBuffer>& device_cache,
    size_t bytes) {
  size_t from_device = std::min(bytes, device_cache.cache_size());
  if (from_device > 0) {
    device_cache.release_cached_buffers(from_device);
  }
}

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

// mlxcel: a host-visible buffer of at most `MLXCEL_CUDA_PINNED_MAX` bytes
// (default 64 KiB, which covers the scalar pool; 0 keeps every buffer
// managed) comes from pinned host
// memory instead of managed memory. The decode step's small host buffers
// (sampler parameters, the RNG key, a model's scalars, the token readback)
// shared 64 KiB managed migration units, so the host writing or reading one
// moved the unit to the host and the next step's kernels faulted it back:
// on a B200 serving Gemma 4 31B the first kernels of every decode step
// waited about 350 us. The GPU reads pinned memory in place. Upstream
// already uses pinned memory where managed memory lacks concurrent access.
inline size_t pinned_max() {
  static const size_t v = [] {
    const char* e = std::getenv("MLXCEL_CUDA_PINNED_MAX");
    if (e == nullptr || *e == '\0') {
      return size_t{64 * 1024};
    }
    char* end = nullptr;
    unsigned long long n = std::strtoull(e, &end, 10);
    return (end != nullptr && *end == '\0') ? static_cast<size_t>(n)
                                             : size_t{64 * 1024};
  }();
  return v;
}

inline bool unified_is_pinned(size_t size) {
  return !supports_managed_memory() || size <= pinned_max();
}

inline void* unified_malloc(size_t size) {
  unified_driver_allocs_.fetch_add(1, std::memory_order_relaxed);
  void* data = nullptr;
  if (unified_is_pinned(size)) {
    CHECK_CUDA_ERROR(cudaMallocHost(&data, size));
  } else {
    CHECK_CUDA_ERROR(cudaMallocManaged(&data, size));
  }
  return data;
}

inline void unified_free(void* data) {
  if (supports_managed_memory()) {
    // The size is not known here; the pointer says which kind it is.
    if (pinned_max() > 0) {
      cudaPointerAttributes attr{};
      if (cudaPointerGetAttributes(&attr, data) == cudaSuccess &&
          attr.type == cudaMemoryTypeHost) {
        cudaFreeHost(data);
        return;
      }
    }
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
  if (!unified_is_pinned(small_pool_size)) {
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
  unified_cache_ = new BufferCache<CudaBuffer>(
      page_size,
      [](CudaBuffer* buf) { return buf->size; },
      [this](CudaBuffer* buf) { free_cuda_buffer(buf); });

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
  // mlxcel: a host-visible request reuses only host-visible buffers and a
  // device request of a page or more only device ones (see the file header).
  // A smaller GPU output takes a cached host-visible buffer first, as
  // upstream's shared cache let it: such outputs are mostly read back (the
  // sampled tokens), and a device buffer would be moved to host-visible
  // memory on every read. Buffers this small are pinned, so the kernel
  // writes them without page faults.
  auto& cache = device == -1 ? *unified_cache_ : buffer_cache_;
  CudaBuffer* buf = nullptr;
  if (!capturing) {
    if (device >= 0 && size < page_size) {
      buf = unified_cache_->reuse_from_cache(size);
    }
    if (!buf) {
      buf = cache.reuse_from_cache(size);
    }
  }
  // A shared cache would have served this GPU output a host-visible buffer
  // (one a host read moved out of device memory, whose pages page-fault when
  // a kernel writes them); count it, and leave the buffer for host requests.
  if (!buf && !capturing && device >= 0 && size >= page_size) {
    if (CudaBuffer* host = unified_cache_->reuse_from_cache(size)) {
      unified_cache_->recycle_to_cache(host);
      unified_dropped_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (!buf) {
    // If we have a lot of memory pressure try to reclaim memory from the cache.
    auto cache_size = cache_size_locked_impl(buffer_cache_);
    assert(active_memory_ <= std::numeric_limits<size_t>::max() - cache_size);
    assert(
        size <=
        std::numeric_limits<size_t>::max() - active_memory_ - cache_size);
    size_t mem_required = active_memory_ + cache_size + size;
    if (auto limit = memory_limit_locked(); mem_required > limit) {
      release_cached_locked_impl(buffer_cache_, mem_required - limit);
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
    // mlxcel: only device buffers hold pool memory.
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
  if (auto cached = cache_size_locked_impl(buffer_cache_);
      cached > max_pool_size_) {
    release_cached_locked_impl(buffer_cache_, cached - max_pool_size_);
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
  if (buf->device == -1 &&
      unified_cache_->cache_size() + buf->size > kUnifiedCacheCap) {
    free_cuda_buffer(buf);
  } else if (cache_size_locked_impl(buffer_cache_) < max_pool_size_) {
    (buf->device == -1 ? *unified_cache_ : buffer_cache_)
        .recycle_to_cache(buf);
  } else if (
      buf->device == -1 && buffer_cache_.cache_size() >= buf->size &&
      unified_cache_->cache_size() + buf->size <= kUnifiedCacheCap) {
    // mlxcel: a full cache makes room for a host-visible buffer by freeing
    // device buffers, which is asynchronous, rather than freeing this one,
    // which waits for the device (see the file header).
    buffer_cache_.release_cached_buffers(buf->size);
    unified_cache_->recycle_to_cache(buf);
  } else {
    free_cuda_buffer(buf);
  }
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

// mlxcel: helpers for `CudaAllocator::move_to_device_memory`.
namespace {

// Pinned staging buffers for host-to-device moves, in power-of-two size
// classes so arrays of nearby sizes share them (prefill inputs change size
// with every cohort), up to `kStagingCap` bytes. Guarded by
// `staging_mutex()`.
constexpr size_t kStagingCap = size_t{256} << 20;

// Arrays above this size (weights at load time) keep the upstream move.
constexpr size_t kStagingMaxArray = size_t{64} << 20;

std::mutex& staging_mutex() {
  static auto* m = new std::mutex();
  return *m;
}

std::multimap<size_t, void*>& staging_pool() {
  static auto* pool = new std::multimap<size_t, void*>();
  return *pool;
}

size_t& staging_bytes() {
  static size_t bytes = 0;
  return bytes;
}

void* take_staging(size_t size) {
  {
    std::lock_guard lk(staging_mutex());
    auto& pool = staging_pool();
    auto it = pool.find(size);
    if (it != pool.end()) {
      void* p = it->second;
      pool.erase(it);
      staging_bytes() -= size;
      return p;
    }
  }
  void* p = nullptr;
  if (cudaMallocHost(&p, size) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  return p;
}

void give_staging(void* p, size_t size) {
  {
    std::lock_guard lk(staging_mutex());
    if (staging_bytes() + size <= kStagingCap) {
      staging_pool().emplace(size, p);
      staging_bytes() += size;
      return;
    }
  }
  cudaFreeHost(p);
}

cudaStream_t staging_stream(int device) {
  static std::mutex m;
  static std::vector<cudaStream_t> streams;
  std::lock_guard lk(m);
  if (streams.size() <= static_cast<size_t>(device)) {
    streams.resize(device + 1, nullptr);
  }
  if (!streams[device]) {
    CHECK_CUDA_ERROR(
        cudaStreamCreateWithFlags(&streams[device], cudaStreamNonBlocking));
  }
  return streams[device];
}

} // namespace

void CudaAllocator::move_to_device_memory(
    CudaBuffer& buf,
    CommandEncoder& encoder) {
  // Allocate device buffer and copy to it.
  int device = encoder.device().cuda_device();
  // mlxcel: with memory pools, the copy runs on a private stream from pinned
  // memory and the host waits for that copy alone; the host buffer goes back
  // to the cache. Upstream copied on the compute stream and synchronized it,
  // so the host waited for every queued kernel, and from a managed source the
  // copy itself blocked as long; it then freed the host buffer, which waits
  // for the whole device. Each host array of a page or more (prefill inputs,
  // block tables, index pairs) paid both: on a B200 serving Gemma 4 31B at
  // c=64, about 5 ms per array (lablup/mlxcel#3976). An array built on the
  // host has no producer, so a kernel on another stream would not wait for
  // an asynchronous copy; the host wait keeps that safe.
  if (mem_pools_[device] && buf.size <= kStagingMaxArray) {
    cu::device(device).make_current();
    cudaStream_t stream = staging_stream(device);
    void* dbuf = cuda_malloc_async(buf.size, device, stream);
#ifndef NDEBUG
    swap_allocation(buf.data, dbuf);
#endif
    const void* src = buf.data;
    void* staging = nullptr;
    size_t staging_size = 0;
    if (!unified_is_pinned(buf.size)) {
      staging_size = next_power_of_2(buf.size);
      staging = take_staging(staging_size);
      // Without a pinned buffer the copy reads the managed one directly.
      if (staging) {
        std::memcpy(staging, buf.data, buf.size);
        src = staging;
      }
    }
    CHECK_CUDA_ERROR(cudaMemcpyAsync(
        dbuf, src, buf.size, cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_ERROR(cudaStreamSynchronize(stream));
    if (staging) {
      give_staging(staging, staging_size);
    }
    auto* host = new CudaBuffer{buf.data, buf.size, -1};
    buf.data = dbuf;
    buf.device = device;
    std::lock_guard lock(mutex_);
    if (unified_cache_->cache_size() + host->size > kUnifiedCacheCap) {
      free_cuda_buffer(host);
    } else if (
        cache_size_locked_impl(buffer_cache_) + host->size <=
        max_pool_size_) {
      unified_cache_->recycle_to_cache(host);
    } else if (buffer_cache_.cache_size() >= host->size) {
      buffer_cache_.release_cached_buffers(host->size);
      unified_cache_->recycle_to_cache(host);
    } else {
      free_cuda_buffer(host);
    }
    return;
  }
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
  return cache_size_locked_impl(buffer_cache_);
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
    unified_cache_->clear();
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
