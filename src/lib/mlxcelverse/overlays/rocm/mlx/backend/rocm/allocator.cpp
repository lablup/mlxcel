// Copyright © 2025 Apple Inc.
//
// ROCm memory management — structured to match mlx/backend/cuda/allocator.cpp.
// hip* replaces cuda*; discrete-GPU host access uses host_shadow instead of
// CUDA's move_to_unified_memory. No custom grow/shrink HBM pool, no multi-tier
// slab freelist — only BufferCache + hipMallocAsync + 8-byte SmallSizePool.

#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/rocm.h"
#include "mlx/backend/rocm/utils.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/utils.h"

#include <hip/hip_runtime.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// OpenBLAS's thread-count setter, weak so a build linked against another BLAS
// still links (the pointer is then null and nothing changes).
// MSVC has no weak symbols; the Windows build always links MLX's OpenBLAS.
#ifdef _MSC_VER
extern "C" void openblas_set_num_threads(int);
#else
extern "C" void openblas_set_num_threads(int) __attribute__((weak));
#endif

namespace mlx::core {

namespace rocm {

constexpr int page_size = 16384;

// Any allocations smaller than this will try to use the small pool (CUDA).
constexpr int small_block_size = 8;

// The small pool size in bytes. Multiple of page_size and small_block_size.
// As in CUDA it sets the slot count (8192); the pool's memory is
// small_block_count * small_block_stride bytes.
constexpr int small_pool_size = 4 * page_size;
constexpr int small_block_count = small_pool_size / small_block_size;

// Distance between slots. CUDA packs them small_block_size apart; here every
// slot gets its own 128-byte line, the L0, GL1 and L2 line of gfx11. The host
// writes these slots (array(2.0f), full(shape, v), a one-token index) and a
// kernel reads them; with 16 slots per line a kernel on another queue that
// was reading a neighbour while this thread rewrote its slot and launched
// read the line's old contents, the slot's previous value (gfx1151, ROCm
// 7.15: 10 of 10 and 18 of 20 multi-threaded runs wrong, every wrong value
// an earlier occupant's, no slot ever live twice, 0 of 20 with own lines;
// lablup/mlxcel#2213). A line no other live scalar shares cannot be held by
// a running kernel when its owner's host write lands.
constexpr size_t small_block_stride = 128;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

static bool rocm_available() {
  static int available = -1;
  if (available < 0) {
    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    available = (err == hipSuccess && device_count > 0) ? 1 : 0;
  }
  return available == 1;
}

static bool managed_memory_supported() {
  static int supported = -1;
  if (supported < 0) {
    if (!rocm_available()) {
      supported = 0;
    } else {
      void* test_ptr = nullptr;
      hipError_t err = hipMallocManaged(&test_ptr, 64);
      if (err == hipSuccess) {
        (void)hipFree(test_ptr);
        supported = 1;
      } else {
        supported = 0;
      }
    }
  }
  return supported == 1;
}

static bool device_is_integrated(int dev) {
  static int cache[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (dev < 0 || dev >= 16)
    return false;
  if (cache[dev] < 0) {
    hipDeviceProp_t p;
    cache[dev] =
        (hipGetDeviceProperties(&p, dev) == hipSuccess && p.integrated == 1)
        ? 1
        : 0;
  }
  return cache[dev] == 1;
}

// Fine-grained = host-coherent device mem (APU). On discrete (MI300X) default
// OFF — coarse hipMalloc VRAM. Override with MLX_ROCM_FINEGRAINED=1/0.
// Windows: OFF, since fine-grained memory is not CPU-visible there either.
static bool use_finegrained() {
  if (const char* e = std::getenv("MLX_ROCM_FINEGRAINED"))
    return std::atoi(e) != 0;
  if (!device_memory_host_visible())
    return false;
  int dev = 0;
  if (hipGetDevice(&dev) == hipSuccess && !device_is_integrated(dev))
    return false;
  return true;
}

// Stream-ordered hipMallocAsync. Default OFF on ROCm: the host BufferCache is
// the CUDA-style recycle path; hipMemPool + hipFreeAsync has caused gfx page
// faults / IMA 700 on MI300X when buffers are retagged across streams.
// Set MLX_ROCM_USE_ASYNC_POOL=1 to enable (CUDA-like device pools).
// MLX_ROCM_NO_ASYNC_POOL=1 forces off (legacy name).
static bool use_async_pool() {
  static const bool forced_off =
      std::getenv("MLX_ROCM_NO_ASYNC_POOL") != nullptr;
  static const bool forced_on =
      std::getenv("MLX_ROCM_USE_ASYNC_POOL") != nullptr ||
      std::getenv("MLX_ROCM_FORCE_ASYNC_POOL") != nullptr;
  if (forced_off)
    return false;
  if (forced_on)
    return true;
  return false; // safe default on ROCm
}

static void ensure_mlx_device_current() {
  mlx::core::Device dd = mlx::core::default_device();
  if (dd.type == mlx::core::Device::gpu) {
    int cur = -1;
    if (hipGetDevice(&cur) == hipSuccess && cur != dd.index)
      (void)hipSetDevice(dd.index);
  }
}

// The CPU stream's BLAS and LAPACK calls write their results straight into
// buffers from this allocator. Multithreaded OpenBLAS (0.3.29, 32 threads on
// the gfx1151 host) returns wrong columns when its output is fine-grained
// device memory: a standalone cblas_sgemm of [1, 2880] x [2880, 2880]^T was
// wrong in 37 of 50 calls with inputs and output in fine-grained memory and in
// 10 of 300 with only the output there, and exact in every call with one
// thread or with a malloc'd output (lablup/mlxcel#2072). One BLAS thread keeps
// the CPU stream correct; GPU work is unaffected. Runs once, on the first
// fine-grained allocation, which precedes any CPU-stream BLAS call writing
// such a buffer.
inline void single_thread_cpu_blas_for_finegrained() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (openblas_set_num_threads != nullptr) {
      openblas_set_num_threads(1);
    }
  });
}

// CUDA unified_malloc: managed if supported else host pinned.
// ROCm discrete training: prefer real VRAM (hipMalloc) so we never spill GTT.
// APU: fine-grained coherent. Managed only as explicit fallback.
inline void* unified_malloc(size_t size, bool& is_managed) {
  void* data = nullptr;
  hipError_t err;
  ensure_mlx_device_current();
  // Often the first HIP work in the process, ahead of rocm::device(): put the
  // device in blocking-sync mode before any queue exists on it (#1876).
  ensure_current_device_flags();

  if (use_finegrained()) {
    err = hipExtMallocWithFlags(&data, size, hipDeviceMallocFinegrained);
    if (err == hipSuccess) {
      single_thread_cpu_blas_for_finegrained();
      is_managed = true;
      return data;
    }
  } else {
    err = hipMalloc(&data, size);
    if (err == hipSuccess) {
      is_managed = true;
      return data;
    }
  }

  // Discrete: do not fall back to managed/GTT unless opted in (CUDA managed
  // on discrete is different; on ROCm it spills system RAM → thrash).
  {
    int dev = 0;
    (void)hipGetDevice(&dev);
    const bool allow =
        std::getenv("MLX_ROCM_ALLOW_MANAGED_FALLBACK") != nullptr;
    const bool forbid =
        std::getenv("MLX_ROCM_NO_MANAGED_FALLBACK") != nullptr ||
        (!allow && !device_is_integrated(dev));
    if (forbid) {
      std::ostringstream oss;
      oss << "hipMalloc failed (device VRAM exhausted); managed/GTT fallback "
             "disabled: "
          << hipGetErrorString(err) << " size=" << size << ".";
      throw std::runtime_error(oss.str());
    }
  }

  if (managed_memory_supported()) {
    err = hipMallocManaged(&data, size);
    is_managed = true;
  } else {
    err = hipHostMalloc(&data, size, hipHostMallocDefault);
    is_managed = false;
  }
  if (err != hipSuccess) {
    std::ostringstream oss;
    oss << "hipMalloc (unified) failed: " << hipGetErrorString(err) << ".";
    throw std::runtime_error(oss.str());
  }
  return data;
}

inline void unified_free(void* data, bool is_managed) {
  if (is_managed) {
    (void)hipFree(data);
  } else {
    (void)hipHostFree(data);
  }
}

// ---------------------------------------------------------------------------
// SmallSizePool — CUDA-identical structure
// ---------------------------------------------------------------------------

SmallSizePool::SmallSizePool() {
  if (!rocm_available()) {
    return;
  }
  auto num_blocks = small_block_count;
  buffer_ = new Block[num_blocks];
  next_free_ = buffer_;

  data_ = unified_malloc(num_blocks * small_block_stride, data_managed_);

  auto curr = next_free_;
  for (size_t i = 1; i < static_cast<size_t>(num_blocks); ++i) {
    curr->next = buffer_ + i;
    curr = curr->next;
  }
  curr->next = nullptr;
}

SmallSizePool::~SmallSizePool() {
  if (data_) {
    unified_free(data_, data_managed_);
  }
  delete[] buffer_;
}

RocmBuffer* SmallSizePool::malloc() {
  if (next_free_ == nullptr) {
    return nullptr;
  }
  Block* b = next_free_;
  uint64_t i = static_cast<uint64_t>(next_free_ - buffer_);
  next_free_ = next_free_->next;
  b->buf.data = static_cast<char*>(data_) + i * small_block_stride;
  b->buf.size = small_block_size;
  b->buf.device = -1;
  b->buf.is_managed = data_managed_;
  b->buf.host_shadow = nullptr;
  b->buf.host_dirty = false;
  b->buf.host_valid = false;
  b->buf.alloc_stream = nullptr;
  return &b->buf;
}

void SmallSizePool::free(RocmBuffer* buf) {
  auto* b = reinterpret_cast<Block*>(buf);
  b->next = next_free_;
  next_free_ = b;
}

bool SmallSizePool::in_pool(RocmBuffer* buf) {
  if (!buffer_) {
    return false;
  }
  auto* b = reinterpret_cast<Block*>(buf);
  int64_t block_num = b - buffer_;
  return block_num >= 0 && block_num < small_block_count;
}

// ---------------------------------------------------------------------------
// RocmAllocator — CUDA control flow
// ---------------------------------------------------------------------------

static void free_rocm_buffer_cb(RocmBuffer* buf);

RocmAllocator::RocmAllocator()
    : buffer_cache_(
          page_size,
          [](RocmBuffer* buf) { return buf->size; },
          [](RocmBuffer* buf) { free_rocm_buffer_cb(buf); },
          // Exact-size freelist only (min util 1.0). Fixed-shape train reuses
          // the same rounded sizes every step → 100% fill of recycled blocks.
          // Oversized 2× reuse left half the allocation idle and fragmented
          // HBM; those slabs are never handed out and get reclaimed via
          // hipFree/hipFreeAsync when we need room.
          /*min_utilization=*/1.0f),
      memory_limit_(0),
      free_limit_(0),
      max_pool_size_(0),
      active_memory_(0),
      peak_memory_(0) {
  if (!rocm_available()) {
    return;
  }

  size_t free = 0;
  hipError_t err = hipMemGetInfo(&free, &total_memory_);
  if (err != hipSuccess) {
    return;
  }

  // CUDA: memory_limit_ = total * 0.95; max_pool_size_ = memory_limit_.
  int dev = 0;
  (void)hipGetDevice(&dev);
  if (device_is_integrated(dev)) {
#ifdef _WIN32
    // Under WDDM the APU's device pool is the carve-out hipMemGetInfo reports,
    // not system RAM: on a gfx1151 with 107.87 GiB reported and 31.65 GiB of
    // OS-visible RAM, hipMalloc in 1 GiB chunks stopped at 105 GiB, below the
    // total (lablup/mlxcel#2602). The OS RAM is a separate, smaller pool that
    // the host shadows draw from, so it must not raise the device limit.
    memory_limit_ = static_cast<size_t>(total_memory_ * 0.8);
#else
    // APU unified pool draws from system RAM; hipMemGetInfo is a tiny carveout.
    size_t sys_ram = static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) *
        static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
    memory_limit_ = std::max(
        static_cast<size_t>(total_memory_ * 0.8),
        static_cast<size_t>(sys_ram * 0.8));
#endif
  } else {
    memory_limit_ = static_cast<size_t>(total_memory_ * 0.95);
  }
  free_limit_ =
      total_memory_ > memory_limit_ ? total_memory_ - memory_limit_ : 0;
  max_pool_size_ = memory_limit_;

  // CUDA: per-device default mem pool + free stream when pools supported.
  if (use_async_pool()) {
    int n = 0;
    (void)hipGetDeviceCount(&n);
    mem_pools_.resize(n, nullptr);
    free_streams_.resize(n, nullptr);
    int saved = 0;
    (void)hipGetDevice(&saved);
    for (int i = 0; i < n; ++i) {
      int supported = 0;
      (void)hipDeviceGetAttribute(
          &supported, hipDeviceAttributeMemoryPoolsSupported, i);
      if (!supported) {
        continue;
      }
      // gfx1201: ROCm async pool stream-order bugs (see history). Leave null
      // so malloc_async falls back to unified (device=-1). Override:
      // MLX_ROCM_FORCE_ASYNC_POOL=1.
      {
        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, i) == hipSuccess &&
            std::string(props.gcnArchName).find("gfx1201") !=
                std::string::npos &&
            !std::getenv("MLX_ROCM_FORCE_ASYNC_POOL")) {
          continue;
        }
      }
      (void)hipSetDevice(i);
      // The free stream below is a queue on device i; flag the device first
      // (#1876). This loop already switches to every pooled device.
      ensure_device_flags(i);
      hipMemPool_t pool = nullptr;
      if (hipDeviceGetDefaultMemPool(&pool, i) == hipSuccess) {
        mem_pools_[i] = pool;
        // CUDA does not set ReleaseThreshold. On ROCm the default can pin
        // nearly all HBM after fat steps → GTT spill. Release aggressively (0).
        uint64_t threshold = 0;
        (void)hipMemPoolSetAttribute(
            pool, hipMemPoolAttrReleaseThreshold, &threshold);
        hipStream_t s = nullptr;
        if (hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess) {
          free_streams_[i] = s;
        }
      }
    }
    (void)hipSetDevice(saved);
  }
  // scalar_pool_ constructs itself (CUDA: member default-init).
}

// CUDA free_async
void RocmAllocator::free_async(RocmBuffer& buf, void* stream_v) {
  // Also clears both flags: a dirty or valid flag without its shadow would
  // make the next ensure_host_shadow skip the device-to-host copy into a
  // fresh, uninitialized shadow.
  release_host_shadow(buf);
  if (!buf.data) {
    return;
  }
  if (buf.device == -1) {
    unified_free(buf.data, buf.is_managed);
  } else if (
      buf.device >= 0 && buf.device < static_cast<int>(mem_pools_.size()) &&
      mem_pools_[buf.device]) {
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    if (!stream) {
      stream = static_cast<hipStream_t>(buf.alloc_stream);
    }
    if (!stream && buf.device < static_cast<int>(free_streams_.size())) {
      stream = static_cast<hipStream_t>(free_streams_[buf.device]);
    }
    if (stream) {
      (void)hipFreeAsync(buf.data, stream);
    } else {
      (void)hipFree(buf.data);
    }
  } else {
    (void)hipFree(buf.data);
  }
  buf.data = nullptr;
}

// CUDA free_cuda_buffer (must be called with mutex_ for scalar pool)
void RocmAllocator::free_rocm_buffer(RocmBuffer* buf) {
  if (!buf) {
    return;
  }
  if (scalar_pool_.in_pool(buf)) {
    // SmallSizePool::malloc resets host_shadow when it hands the slot out
    // again, so release it here. Only non-host-visible memory (Windows) ever
    // gives a pool slot a shadow.
    release_host_shadow(*buf);
    scalar_pool_.free(buf);
  } else {
    free_async(*buf);
    delete buf;
  }
}

static void free_rocm_buffer_cb(RocmBuffer* buf) {
  allocator().free_rocm_buffer(buf);
}

namespace {
thread_local size_t t_allocated_bytes = 0;
} // namespace

size_t thread_allocated_bytes() {
  return t_allocated_bytes;
}

// CUDA: Buffer malloc(size) { return malloc_async(size, -1, nullptr); }
Buffer RocmAllocator::malloc(size_t size) {
  if (!rocm_available()) {
    throw std::runtime_error(
        "Cannot allocate ROCm memory: no ROCm-capable device detected. "
        "Please use CPU backend instead.");
  }
  if (decode_arena_.active && size > 0) {
    std::lock_guard lock(mutex_);
    if (RocmBuffer* b = arena_alloc(size)) {
      t_allocated_bytes += size;
      return Buffer{b};
    }
  }
  return malloc_async(size, /*device=*/-1, /*stream=*/nullptr);
}

// CUDA malloc_async — mirrored with hip names.
Buffer RocmAllocator::malloc_async(size_t size, int device, void* stream_v) {
  if (decode_arena_.active && size > 0) {
    std::lock_guard lock(mutex_);
    if (RocmBuffer* b = arena_alloc(size)) {
      t_allocated_bytes += size;
      return Buffer{b};
    }
  }

  if (size == 0) {
    return Buffer{new RocmBuffer{
        nullptr,
        0,
        /*is_managed=*/true,
        /*device=*/-1,
        nullptr,
        false,
        nullptr}};
  }

  hipStream_t stream = static_cast<hipStream_t>(stream_v);

  // CUDA size rounding.
  if (size <= static_cast<size_t>(small_block_size)) {
    size = 8;
  } else if (size < static_cast<size_t>(page_size)) {
    size = static_cast<size_t>(next_power_of_2(static_cast<int>(size)));
  } else {
    size = page_size * ((size + page_size - 1) / page_size);
  }

  // CUDA: tiny or no stream → unified path (device = -1).
  if (size <= static_cast<size_t>(small_block_size) || stream == nullptr ||
      !use_async_pool()) {
    device = -1;
  }
  if (device >= 0 &&
      (device >= static_cast<int>(mem_pools_.size()) || !mem_pools_[device])) {
    device = -1;
  }

  // Find available buffer from cache.
  std::unique_lock lock(mutex_);
  RocmBuffer* buf = buffer_cache_.reuse_from_cache(size);
  if (!buf) {
    // Honour set_cache_limit() on a miss (lablup/mlxcel#2062). The cache is
    // exact-size (min_utilization 1.0), so buffers of sizes no longer asked
    // for stay in it until clear_cache(); before this trim the limit was
    // stored and never read, so MLX's set_cache_limit (MLXCEL_CACHE_LIMIT)
    // bounded nothing on ROCm. Only a miss trims: a miss is about to grow
    // active + cache anyway and already pays for a HIP allocation, while
    // free() and cache hits stay free of hipFree (see free() for why). The
    // footprint only grows on a miss, so active + cache stays within the
    // live set plus max_pool_size_ plus the one request being served. Trim
    // to three quarters of the limit, not to the limit itself: every
    // release is a blocking hipFree, and the slack lets one trim cover the
    // next several misses of a workload whose shapes keep changing.
    if (get_cache_memory() > max_pool_size_) {
      buffer_cache_.release_cached_buffers(
          get_cache_memory() - max_pool_size_ / 4 * 3);
    }
    // Scalar pool first (CUDA).
    if (size <= static_cast<size_t>(small_block_size)) {
      buf = scalar_pool_.malloc();
    }
    lock.unlock();

    auto try_device_alloc = [&]() -> RocmBuffer* {
      void* data = nullptr;
      bool is_managed = true;
      if (device == -1) {
        try {
          data = unified_malloc(size, is_managed);
        } catch (...) {
          return nullptr;
        }
        return new RocmBuffer{
            data, size, is_managed, /*device=*/-1, nullptr, false, nullptr};
      }
      (void)hipSetDevice(device);
      hipError_t err = hipMallocAsync(&data, size, stream);
      if (err != hipSuccess || !data) {
        (void)hipGetLastError();
        return nullptr;
      }
      return new RocmBuffer{
          data,
          size,
          /*is_managed=*/false,
          device,
          nullptr,
          false,
          stream};
    };

    // Fixed-shape training reuses the same rounded sizes every step. Policy:
    //   1) exact BufferCache hit — no HIP (100% fill of recycled blocks)
    //   2) reclaim freelist if active+cache would exceed ~85% HBM (leave room
    //      so hipMalloc never runs the device to 0 MB free — that hangs KFD)
    //   3) hipMalloc / hipMallocAsync
    //   4) on failure, hipFreeAsync-capable reclaim more and retry
    // Soft memory_limit_ is NOT used for reclaim (caused free/alloc storms).
    if (!buf) {
      // Leave ≥15% HBM free so the driver/TTM never hits 0 MB free (OOR hang).
      const size_t hbm_cap = static_cast<size_t>(total_memory_ * 0.85);
      auto reclaim = [&](size_t need) {
        int64_t over = static_cast<int64_t>(get_active_memory()) +
            static_cast<int64_t>(get_cache_memory()) +
            static_cast<int64_t>(need) - static_cast<int64_t>(hbm_cap);
        if (over > 0 && get_cache_memory() > 0) {
          // free_ callback → free_rocm_buffer → hipFreeAsync when pool path.
          buffer_cache_.release_cached_buffers(static_cast<size_t>(over));
        }
      };

      lock.lock();
      reclaim(size);
      lock.unlock();

      buf = try_device_alloc();
      if (!buf) {
        lock.lock();
        size_t want = std::max(size * 2, size_t(1) << 30);
        if (get_cache_memory() > 0) {
          buffer_cache_.release_cached_buffers(
              std::min(want, get_cache_memory()));
        }
        if (size <= static_cast<size_t>(small_block_size)) {
          buf = scalar_pool_.malloc();
        }
        lock.unlock();
        if (!buf) {
          buf = try_device_alloc();
        }
        if (!buf) {
          throw std::runtime_error(
              "[malloc_async] Unable to allocate " + std::to_string(size) +
              " bytes (HBM full after cache reclaim).");
        }
      }
    }
    lock.lock();
  } else {
    // Cache hit. Never retag device=-1 as stream-pool (hipFreeAsync on
    // hipMalloc → page faults).
    //
    // A recycled buffer can keep the host shadow of its previous owner, dirty
    // if that owner's last CPU access went through raw_ptr, valid if it was a
    // read. The new owner has not written it yet and its device bytes are not
    // the shadow's, so clear both flags: the next host access refreshes the
    // shadow from the device instead of trusting the stale copy, and the next
    // gpu_ptr does not copy the stale shadow over the device data.
    buf->host_dirty = false;
    buf->host_valid = false;
    if (buf->device >= 0 && device >= 0 && buf->device != device) {
      void* data = nullptr;
      bool is_managed = true;
      lock.unlock();
      data = unified_malloc(buf->size, is_managed);
      (void)hipMemcpy(data, buf->data, buf->size, hipMemcpyDeviceToDevice);
      free_async(*buf);
      buf->data = data;
      buf->is_managed = is_managed;
      buf->device = -1;
      buf->alloc_stream = nullptr;
      lock.lock();
    } else if (buf->device >= 0 && stream && !buf->is_managed) {
      buf->alloc_stream = stream;
    }
  }

  active_memory_ += buf->size;
  peak_memory_ = std::max(active_memory_, peak_memory_);
  t_allocated_bytes += buf->size;
  // No eager max_pool_size_ trim on every call: that was the free/alloc
  // storm. The miss path above trims to max_pool_size_; clear_cache() still
  // empties the cache.
  return Buffer{buf};
}

// ---------------------------------------------------------------------------
// Graph deferred free (HIP graph capture — not in CUDA backend; required so
// graph-referenced buffers stay live until the generation retires).
// ---------------------------------------------------------------------------

static std::mutex g_deferred_mutex;
static std::vector<std::pair<uint64_t, Buffer>> g_deferred_frees;
static std::atomic<uint64_t> g_graph_gen{1};
static std::atomic<size_t> g_deferred_bytes{0};

size_t graph_deferred_bytes() {
  return g_deferred_bytes.load(std::memory_order_relaxed);
}

uint64_t graph_current_gen() {
  return g_graph_gen.load(std::memory_order_relaxed);
}
void graph_advance_gen() {
  g_graph_gen.fetch_add(1, std::memory_order_relaxed);
}

void free_graph_generation(uint64_t gen) {
  std::vector<Buffer> to_free;
  {
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    std::vector<std::pair<uint64_t, Buffer>> keep;
    keep.reserve(g_deferred_frees.size());
    for (auto& p : g_deferred_frees) {
      if (p.first <= gen) {
        to_free.push_back(p.second);
      } else {
        keep.push_back(p);
      }
    }
    g_deferred_frees.swap(keep);
  }
  for (auto b : to_free) {
    auto* buf = static_cast<RocmBuffer*>(b.ptr());
    if (buf) {
      g_deferred_bytes.fetch_sub(buf->size, std::memory_order_relaxed);
    }
    allocator().free(b, /*force=*/true);
  }
}

void flush_graph_deferred_frees() {
  free_graph_generation(~uint64_t(0));
}

void free_graph_generation_async(uint64_t gen) {
  std::vector<Buffer> to_free;
  {
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    std::vector<std::pair<uint64_t, Buffer>> keep;
    keep.reserve(g_deferred_frees.size());
    for (auto& p : g_deferred_frees) {
      auto* buf = static_cast<RocmBuffer*>(p.second.ptr());
      bool stream_ordered = buf && buf->device >= 0 && !buf->is_managed &&
          buf->alloc_stream != nullptr;
      if (p.first <= gen && stream_ordered) {
        g_deferred_bytes.fetch_sub(buf->size, std::memory_order_relaxed);
        to_free.push_back(p.second);
      } else {
        keep.push_back(p);
      }
    }
    g_deferred_frees.swap(keep);
  }
  for (auto b : to_free) {
    allocator().free(b, /*force=*/true);
  }
}

// CUDA free + ROCm graph defer / arena / alien sentinels.
void RocmAllocator::free(Buffer buffer, bool force) {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  if (buf->size == 0) {
    delete buf;
    return;
  }
  if (buf->data && decode_arena_.contains(buf->data)) {
    return;
  }
  // Alien sentinel (make_buffer): shell only.
  if (buf->alloc_stream == reinterpret_cast<void*>(static_cast<uintptr_t>(1))) {
    std::lock_guard lock(mutex_);
    if (active_memory_ >= buf->size)
      active_memory_ -= buf->size;
    // The owner frees the storage, but a shadow raw_ptr() gave the shell is
    // ours (lablup/mlxcel#2643).
    release_host_shadow(*buf);
    delete buf;
    return;
  }
  if (!force && graph_active()) {
    g_deferred_bytes.fetch_add(buf->size, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_deferred_mutex);
    g_deferred_frees.push_back(
        {g_graph_gen.load(std::memory_order_relaxed), buffer});
    return;
  }

  std::unique_lock lock(mutex_);
  active_memory_ -= buf->size;
  // Always recycle; never hipFree on the free() path.
  //
  // rocprof: 90–500 ms GPU idle gaps right before fused_adamw were almost
  // 100% hipFree. CUDA frees immediately when cache >= max_pool_size_; on
  // ROCm that is catastrophic — the bwd→Adam transition drops tens of GB of
  // same-sized activations that the *next* step needs, and hipFree is a
  // blocking drain. Bound HBM only from malloc_async (the hbm_cap reclaim
  // and the max_pool_size_ trim on a miss), where a miss already has to wait.
  if (!buffer_cache_.recycle_to_cache(buf)) {
    // No host memory for the cache entry: free the buffer rather than leak it.
    free_rocm_buffer(buf);
  }
}

Buffer RocmAllocator::make_buffer(void* ptr, size_t size) {
  if (!ptr || size == 0) {
    return Buffer{nullptr};
  }
  auto* rb = new RocmBuffer{
      ptr,
      size,
      /*is_managed=*/true,
      /*device=*/-1,
      nullptr,
      false,
      reinterpret_cast<void*>(static_cast<uintptr_t>(1))}; // alien sentinel
  std::lock_guard lock(mutex_);
  active_memory_ += size;
  peak_memory_ = std::max(active_memory_, peak_memory_);
  return Buffer{rb};
}

void RocmAllocator::release(Buffer buffer) {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return;
  }
  {
    std::lock_guard lock(mutex_);
    if (active_memory_ >= buf->size)
      active_memory_ -= buf->size;
  }
  const bool alien =
      buf->alloc_stream == reinterpret_cast<void*>(static_cast<uintptr_t>(1));
  if (alien) {
    release_host_shadow(*buf);
    delete buf;
    return;
  }
  free(buffer, /*force=*/true);
}

size_t RocmAllocator::size(Buffer buffer) const {
  auto* buf = static_cast<RocmBuffer*>(buffer.ptr());
  if (!buf) {
    return 0;
  }
  return buf->size;
}

// --- Decode arena (graph decode only; not used by CUDA or train default) ----

RocmBuffer* RocmAllocator::arena_alloc(size_t size) {
  auto& a = decode_arena_;
  if (!a.active || !a.base || size == 0) {
    return nullptr;
  }
  size_t aligned = (size + 255) & ~size_t(255);
  if (a.offset + aligned > a.capacity) {
    a.overflowed = true;
    return nullptr;
  }
  RocmBuffer* rb;
  if (a.next_wrapper < a.wrappers.size()) {
    rb = &a.wrappers[a.next_wrapper];
  } else {
    a.wrappers.emplace_back();
    rb = &a.wrappers.back();
  }
  a.next_wrapper++;
  // A reused wrapper may still own the shadow of its previous occupant; free
  // it, which also clears both flags and keeps the byte counter exact.
  release_host_shadow(*rb);
  rb->data = static_cast<char*>(a.base) + a.offset;
  rb->size = size;
  rb->is_managed = true;
  rb->device = -1;
  rb->alloc_stream = nullptr;
  a.offset += aligned;
  a.high_water = std::max(a.high_water, a.offset);
  return rb;
}

bool RocmAllocator::decode_arena_begin(
    size_t capacity,
    int device,
    void* stream) {
  (void)device;
  (void)stream;
  std::lock_guard lock(mutex_);
  if (!decode_arena_.base || decode_arena_.capacity < capacity) {
    if (decode_arena_.base) {
      (void)hipFree(decode_arena_.base);
      active_memory_ -= decode_arena_.capacity;
      decode_arena_.base = nullptr;
      decode_arena_.capacity = 0;
    }
    void* p = nullptr;
    bool arena_managed = false;
    p = unified_malloc(capacity, arena_managed);
    if (!p) {
      (void)hipGetLastError();
      return false;
    }
    decode_arena_.base = p;
    decode_arena_.capacity = capacity;
    active_memory_ += capacity;
    peak_memory_ = std::max(active_memory_, peak_memory_);
  }
  decode_arena_.offset = 0;
  decode_arena_.next_wrapper = 0;
  decode_arena_.overflowed = false;
  decode_arena_.high_water = 0;
  decode_arena_.active = true;
  return true;
}

void RocmAllocator::decode_arena_reset() {
  std::lock_guard lock(mutex_);
  decode_arena_.offset = 0;
  decode_arena_.next_wrapper = 0;
  decode_arena_.overflowed = false;
}

void RocmAllocator::decode_arena_freeze_floor() {
  std::lock_guard lock(mutex_);
  decode_arena_.floor_offset = decode_arena_.offset;
  decode_arena_.floor_wrapper = decode_arena_.next_wrapper;
}

void RocmAllocator::decode_arena_reset_to_floor() {
  std::lock_guard lock(mutex_);
  decode_arena_.offset = decode_arena_.floor_offset;
  decode_arena_.next_wrapper = decode_arena_.floor_wrapper;
  decode_arena_.overflowed = false;
}

void RocmAllocator::decode_arena_end() {
  std::lock_guard lock(mutex_);
  decode_arena_.active = false;
}

void RocmAllocator::ensure_host_shadow(RocmBuffer& buf, bool for_write) {
  if (buf.device == -1 && device_memory_host_visible()) {
    return;
  }
  // A zero-byte buffer (an empty array) has nothing to mirror, and
  // hipHostMalloc(0) succeeds with a null pointer, which the check below would
  // report as a failure. Leave it without a shadow: the host access returns
  // null, which is all `array::init` and the byte readers need for zero
  // elements.
  if (buf.size == 0) {
    return;
  }
  if (buf.host_shadow == nullptr) {
    void* shadow = nullptr;
    hipError_t err = hipHostMalloc(&shadow, buf.size, hipHostMallocDefault);
    if (err != hipSuccess || shadow == nullptr) {
      // Nothing was allocated, so the counter stays where it is and the
      // flags stay clear.
      std::ostringstream oss;
      oss << "hipHostMalloc (host shadow) failed: " << hipGetErrorString(err)
          << ".";
      throw std::runtime_error(oss.str());
    }
    buf.host_shadow = shadow;
    buf.host_dirty = false;
    buf.host_valid = false;
    host_shadow_bytes_.fetch_add(buf.size, std::memory_order_relaxed);
  }
  // A dirty shadow is the authority (the device is behind it); a valid one
  // already mirrors the device. Only a shadow that is neither needs the copy.
  if (!buf.host_dirty && !buf.host_valid) {
    hipError_t err =
        hipMemcpy(buf.host_shadow, buf.data, buf.size, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      std::ostringstream oss;
      oss << "hipMemcpy (host shadow) failed: " << hipGetErrorString(err)
          << ".";
      throw std::runtime_error(oss.str());
    }
    host_shadow_downloads_.fetch_add(1, std::memory_order_relaxed);
    buf.host_valid = true;
  }
  if (for_write) {
    buf.host_dirty = true;
  }
}

void RocmAllocator::flush_host_shadow(RocmBuffer& buf) {
  if (buf.host_shadow == nullptr || !buf.host_dirty) {
    return;
  }
  (void)hipMemcpy(buf.data, buf.host_shadow, buf.size, hipMemcpyHostToDevice);
  host_shadow_uploads_.fetch_add(1, std::memory_order_relaxed);
  buf.host_dirty = false;
  // The device now holds the shadow's bytes; the caller (gpu_ptr) decides
  // whether a kernel is about to change them.
  buf.host_valid = true;
}

void RocmAllocator::release_host_shadow(RocmBuffer& buf) {
  if (buf.host_shadow) {
    (void)hipHostFree(buf.host_shadow);
    buf.host_shadow = nullptr;
    host_shadow_bytes_.fetch_sub(buf.size, std::memory_order_relaxed);
  }
  buf.host_dirty = false;
  buf.host_valid = false;
}

size_t RocmAllocator::get_active_memory() const {
  return active_memory_;
}

size_t RocmAllocator::get_peak_memory() const {
  return peak_memory_;
}

void RocmAllocator::reset_peak_memory() {
  std::lock_guard lock(mutex_);
  peak_memory_ = 0;
}

size_t RocmAllocator::get_memory_limit() {
  return memory_limit_;
}

size_t RocmAllocator::set_memory_limit(size_t limit) {
  std::lock_guard lock(mutex_);
  std::swap(limit, memory_limit_);
  free_limit_ =
      total_memory_ > memory_limit_ ? total_memory_ - memory_limit_ : 0;
  return limit;
}

size_t RocmAllocator::get_cache_memory() const {
  return buffer_cache_.cache_size();
}

size_t RocmAllocator::set_cache_limit(size_t limit) {
  std::lock_guard lk(mutex_);
  std::swap(limit, max_pool_size_);
  return limit;
}

namespace {

// [mlxcel] Process-exit gate for `clear_cache`, the same as the CUDA
// overlay's (lablup/mlxcel#3955, lablup/mlxcel#3962). Clearing the buffer
// cache frees each buffer with `hipFree` or `hipFreeAsync`, and a detached
// thread doing that while `exit` tears the HIP runtime down can crash inside
// it. The gate is closed by an `atexit` handler registered right after the
// allocator is built (its constructor has already called into the runtime),
// so it runs before the runtime's teardown. Closing it waits up to
// kExitGateWait for a clear in flight; every later clear returns without
// calling HIP. Both objects are leaked so that they outlive static
// destruction.
std::timed_mutex& exit_gate_mutex() {
  static auto* m = new std::timed_mutex();
  return *m;
}

std::atomic<bool>& process_exiting() {
  static auto* exiting = new std::atomic<bool>(false);
  return *exiting;
}

constexpr auto kExitGateWait = std::chrono::seconds(5);

// Test-only: `MLXCEL_TEST_CLEAR_CACHE_HOLD_MS=<ms>` makes each clear sleep
// that long inside the gate before it frees anything, as on CUDA. Read once;
// unset means 0.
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

void close_exit_gate() {
  // Bounded, so a clear stuck in the runtime cannot hang exit; after the
  // wait the flag is set without the mutex.
  std::unique_lock lk(exit_gate_mutex(), std::defer_lock);
  const bool locked = lk.try_lock_for(kExitGateWait);
  (void)locked;
  process_exiting().store(true, std::memory_order_release);
}

} // namespace

void RocmAllocator::clear_cache() {
  // [mlxcel] Held for the whole clear; see exit_gate_mutex(). The runtime
  // reclaims every buffer with the process, so skipping is lossless.
  std::lock_guard exit_lk(exit_gate_mutex());
  if (process_exiting().load(std::memory_order_acquire)) {
    return;
  }
  if (const auto hold = clear_cache_test_hold(); hold.count() > 0) {
    std::this_thread::sleep_for(hold);
    if (process_exiting().load(std::memory_order_acquire)) {
      return;
    }
  }
  std::lock_guard lk(mutex_);
  buffer_cache_.clear();
}

static void print_host_shadow_stats() {
  const HostShadowStats s = host_shadow_stats();
  std::fprintf(
      stderr,
      "[mlx-rocm] host shadows: bytes=%zu downloads=%llu uploads=%llu\n",
      s.bytes,
      static_cast<unsigned long long>(s.downloads),
      static_cast<unsigned long long>(s.uploads));
}

RocmAllocator& allocator() {
  // CUDA: heap-allocate so destructor does not run at exit (cache leak OK).
  static auto* allocator_ = [] {
    auto* allocator = new RocmAllocator();
    // [mlxcel] The constructor called into the HIP runtime, so this handler
    // runs before the runtime's own teardown at exit (lablup/mlxcel#3962).
    std::atexit(close_exit_gate);
    return allocator;
  }();
  // MLX_ROCM_HOST_SHADOW_STATS=1 reports the shadow counters on stderr at
  // exit, as MLX_ROCM_QMM_DEQUANT_CACHE_STATS does for the dequantized-weight
  // cache (lablup/mlxcel#2643). Registered after the allocator exists; the
  // allocator is never destroyed, so the report always has it.
  static const bool report_registered = [] {
    const char* e = std::getenv("MLX_ROCM_HOST_SHADOW_STATS");
    if (e && e[0] == '1' && e[1] == '\0') {
      std::atexit(print_host_shadow_stats);
      return true;
    }
    return false;
  }();
  (void)report_registered;
  return *allocator_;
}

HostShadowStats host_shadow_stats() {
  const RocmAllocator& a = allocator();
  return HostShadowStats{
      a.get_host_shadow_memory(),
      a.host_shadow_downloads(),
      a.host_shadow_uploads()};
}

namespace {

// The host access shared by Buffer::raw_ptr (which may be written through)
// and host_read_ptr (read-only). Both wait for the device, since the caller
// is about to dereference memory a kernel may still be writing.
void* host_access(RocmBuffer& cbuf, bool for_write) {
  if (cbuf.device == -1 && device_memory_host_visible()) {
    // The null-stream query creates the null stream's queue on first use, and
    // a host read can come before rocm::device() ever runs. Flag the device
    // the query is about to touch first, or that queue keeps completion
    // signals a later hipFree waits on forever (#1876).
    ensure_current_device_flags();
    if (hipStreamQuery(nullptr) != hipSuccess) {
      (void)hipStreamSynchronize(nullptr);
    }
    return cbuf.data;
  }
  // Discrete, or any device memory on Windows: host shadow (CUDA:
  // move_to_unified_memory). A writer marks the shadow dirty so gpu_ptr
  // flushes it back before the next kernel reads the buffer; a reader leaves
  // it clean and valid, so nothing is flushed and a second read without a
  // kernel in between copies nothing (lablup/mlxcel#2643).
  ensure_current_device_flags();
  (void)hipDeviceSynchronize();
  allocator().ensure_host_shadow(cbuf, for_write);
  return cbuf.host_shadow;
}

} // namespace

const void* host_read_ptr(const array& a) {
  auto* cbuf = static_cast<RocmBuffer*>(a.buffer().ptr());
  if (!cbuf) {
    return nullptr;
  }
  return static_cast<const char*>(host_access(*cbuf, /*for_write=*/false)) +
      a.offset();
}

allocator::Data malloc_async(size_t size, CommandEncoder& encoder) {
  // Use Data's owned constructor, just like CUDA: ordinary allocations remain
  // donatable and release through the ROCm allocator after encoder retention.
  return allocator::Data(allocator().malloc_async(
      size,
      encoder.device().hip_device(),
      static_cast<hipStream_t>(encoder.stream())));
}

} // namespace rocm

namespace allocator {

Allocator& allocator() {
  return rocm::allocator();
}

// Every `array::data<T>()` lands here, writers and readers alike (the const
// overload casts to the non-const one), so the caller may write through the
// returned pointer and the shadow is marked dirty. MLX's CPU primitives,
// `array::init`, the gguf loader and every host fill take this path; a
// read-only caller that wants to skip the flush uses rocm::host_read_ptr.
void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  return rocm::host_access(
      *static_cast<rocm::RocmBuffer*>(ptr_), /*for_write=*/true);
}

bool can_reuse_alien_buffer(void* /*ptr*/) {
  return true;
}

// mlxcel (LOCAL_FIXES.md item 78): hooks the pin's allocator.h declares.
// Upstream CUDA moves a host-written buffer to device memory and throttles the
// scheduler above the memory limit. Here a host write already goes through
// raw_ptr's dirty shadow above, and the scheduler kept its old behavior
// (never throttled), so both stay inert until measured on an AMD host.
void move_to_device_memory(Buffer, StreamOrDevice) {}

bool over_memory_limit() {
  return false;
}

} // namespace allocator

size_t get_active_memory() {
  return rocm::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return rocm::allocator().get_peak_memory();
}
void reset_peak_memory() {
  return rocm::allocator().reset_peak_memory();
}
size_t set_memory_limit(size_t limit) {
  return rocm::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return rocm::allocator().get_memory_limit();
}
size_t get_cache_memory() {
  return rocm::allocator().get_cache_memory();
}
size_t set_cache_limit(size_t limit) {
  return rocm::allocator().set_cache_limit(limit);
}
void clear_cache() {
  rocm::allocator().clear_cache();
}

size_t set_wired_limit(size_t) {
  return 0;
}

bool decode_arena_begin(size_t capacity, int device, void* stream) {
  return rocm::allocator().decode_arena_begin(capacity, device, stream);
}
void decode_arena_reset() {
  rocm::allocator().decode_arena_reset();
}
void decode_arena_freeze_floor() {
  rocm::allocator().decode_arena_freeze_floor();
}
void decode_arena_reset_to_floor() {
  rocm::allocator().decode_arena_reset_to_floor();
}
void decode_arena_end() {
  rocm::allocator().decode_arena_end();
}
bool decode_arena_active() {
  return rocm::allocator().decode_arena_active();
}
size_t decode_arena_high_water() {
  return rocm::allocator().decode_arena_high_water();
}
bool decode_arena_overflowed() {
  return rocm::allocator().decode_arena_overflowed();
}

} // namespace mlx::core
