// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/gemms/hipblaslt_gemm.h"
#include "mlx/backend/rocm/device.h"
#include "mlx/backend/rocm/kernel_utils.hpp"
#include "mlx/backend/rocm/rocm.h"

#include <hip/hip_runtime.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
// hipBLASLt's e5m3 header calls this GCC/Clang builtin on its host path, which
// MSVC lacks. Only reached with a nonzero argument (subnormal mantissa).
static inline int __builtin_clz(unsigned int x) {
  unsigned long index;
  _BitScanReverse(&index, x);
  return 31 - static_cast<int>(index);
}
#endif
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

// Older hipBLASLt lacks some *_EXT epilogue enums (notably
// HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT). Comparisons below are #ifdef-guarded so
// consumer builds (gfx1152 / 860M) compile against stock ROCm headers.

// Thread safety (lablup/mlxcel#2200). Several threads enqueue hipBLASLt GEMMs
// on one device at once, each on its own stream: the server's batch scheduler
// and its embedding, rerank and audio workers, plus the HIP host-callback
// thread that serves the async MoE path for every stream. The shared state in
// this file is therefore owned as follows:
//   - one hipblasLtHandle_t per device, created once under HipblasltState::
//     mutex and published through an atomic flag (ensure_handle); the handle
//     is never mutated after that, which is what hipblaslt.h asks callers to
//     synchronize;
//   - more handles for the GEMMs themselves, each shared by up to 64
//     streams, assigned under g_sh_mutex (stream_handle) and destroyed once
//     every stream assigned to a full one is released, because a handle
//     spends one Stream-K flag region per stream and has a fixed number;
//   - one workspace buffer per (device, stream), handed out under g_ws_mutex
//     (stream_workspace) and released with the stream's CommandEncoder, so two
//     GEMMs that overlap on the GPU never share scratch memory;
//   - the pipe cache (layouts, matmul descriptor, chosen algorithm per
//     geometry) is thread-local, because hipblasLtMatmul writes into the
//     descriptor objects it is given: on gfx1151 with hipBLASLt 1.4, eight
//     threads enqueuing the same geometry through one shared pipe abort in
//     malloc (corrupted tcache chunks, double frees) and fault the queue
//     (HSA_STATUS_ERROR_MEMORY_FAULT), whether the pipe is owned by value, by
//     shared_ptr, or with the algorithm copied out, while the same threads
//     with per-call descriptors on the same handle pass; so a pipe serves one
//     thread, and no lock sits on the fast path;
//   - the algorithm caches hand out hipblasLtMatmulHeuristicResult_t by value
//     under their own mutexes, which is what makes a thread's first use of a
//     geometry cost descriptor creation only, not AlgoGetHeuristic.

namespace mlx::core::rocm {

namespace {

// Maximum workspace size for hipBLASLt algorithms (32 MB).
// hipBLASLt may request scratch memory for certain algorithm choices. Every
// heuristic preference in this file caps requests at this size, so a stream's
// workspace buffer is allocated at this size once and never grows or moves.
constexpr size_t kMaxWorkspaceBytes = 32u * 1024u * 1024u;

// One state per device (indexed by HIP device ordinal).
// 16 devices should be more than enough for any system.
static constexpr int kMaxDevices = 16;

void check_device_id(int device_id) {
  if (device_id < 0 || device_id >= kMaxDevices) {
    throw std::runtime_error(
        "hipBLASLt: device id out of range: " + std::to_string(device_id));
  }
}

// Per-device hipBLASLt handle. Created once, under `mutex`; `init_state` is
// the only field read without the lock, and `handle` is read only after an
// acquire load of it returned kHandleReady.
constexpr int kHandleUntried = 0;
constexpr int kHandleReady = 1;
constexpr int kHandleUnavailable = 2;

struct HipblasltState {
  hipblasLtHandle_t handle{nullptr};
  std::atomic<int> init_state{kHandleUntried};
  std::mutex mutex;
};

static HipblasltState g_state[kMaxDevices];

HipblasltState& get_state(int device_id) {
  check_device_id(device_id);
  return g_state[device_id];
}

// Create the device's handle on first use. Every caller may race here; one
// create runs, and the flag is published with release only after it
// succeeded, so no thread can observe a null or half-built handle. A failed
// create is permanent for the process (as before), because
// is_hipblaslt_available() runs on every GEMM route decision and must not
// retry a create each time.
void ensure_handle(HipblasltState& state, int device_id) {
  if (state.init_state.load(std::memory_order_acquire) != kHandleUntried) {
    return;
  }
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.init_state.load(std::memory_order_relaxed) != kHandleUntried) {
    return;
  }
  // hipblasLtCreate binds the handle to the current device.
  int prev_dev = 0;
  (void)hipGetDevice(&prev_dev);
  (void)hipSetDevice(device_id);
  hipblasLtHandle_t handle = nullptr;
  hipblasStatus_t status = hipblasLtCreate(&handle);
  (void)hipSetDevice(prev_dev);
  if (status != HIPBLAS_STATUS_SUCCESS || handle == nullptr) {
    std::cerr << "Warning: hipBLASLt initialization failed (status "
              << static_cast<int>(status) << ")." << std::endl;
    state.init_state.store(kHandleUnavailable, std::memory_order_release);
    return;
  }
  state.handle = handle;
  state.init_state.store(kHandleReady, std::memory_order_release);
}

hipblasLtHandle_t get_handle(int device_id) {
  auto& state = get_state(device_id);
  ensure_handle(state, device_id);
  if (state.init_state.load(std::memory_order_acquire) != kHandleReady) {
    throw std::runtime_error("hipBLASLt is not available on this device.");
  }
  return state.handle;
}

// Matmul handles, shared by up to kStreamsPerHandle streams each (lablup/
// mlxcel#4117). Every hipblasLtMatmul claims one of its handle's Stream-K
// flag regions for the stream it runs on, keyed by the hipStream_t value,
// whether or not the chosen kernel is a Stream-K kernel, and never gives one
// back: a handle serves c_syncSkStreamSlots distinct streams, and the first
// GEMM on one more stream fails with HIPBLAS_STATUS_INTERNAL_ERROR ("no
// Stream-K flag region left"). On gfx1151 with the installed hipBLASLt 1.4
// that is 64 (each region 128 KiB of an 8 MiB block); a handle also holds a
// 25 MiB buffer of its own, so one costs 34 MiB, which no create-time setting
// or environment variable changes. The device's handle, shared by every
// stream, ran out in long test binaries (#4089), and a handle per stream
// held 34 MiB per stream for the life of the process. So streams take a seat
// on the open handle until it has handed out kStreamsPerHandle seats, and
// then a new handle opens. A seat is never reused, even when its stream is
// gone, because the handle's region for that stream value stays spent; a
// full handle is destroyed once its last stream is released
// (hipblaslt_release_stream_workspace), and only the open handle can have
// seats left. A handle is safe to share across threads: the region claim is
// an atomic compare-exchange inside hipBLASLt, and nothing in this file
// mutates a handle after its create. Workspaces stay per stream (g_ws).
// Heuristic results stay shared: the solution library is per process, not
// per handle. MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE overrides the seat count
// for diagnostics; above 64 GEMMs fail once a handle passes 64 streams.
// Leaked like g_ws.
constexpr int kStreamsPerHandle = 64;
// Measured Stream-K flag regions per handle.
constexpr int kStreamFlagRegions = 64;

int streams_per_handle() {
  static const int seats = [] {
    const char* e = std::getenv("MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE");
    if (e == nullptr || *e == '\0') {
      return kStreamsPerHandle;
    }
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 1 || v > 4096) {
      std::cerr << "Warning: ignoring MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE="
                << e << " (expected an integer in 1..4096)." << std::endl;
      return kStreamsPerHandle;
    }
    if (v > kStreamFlagRegions) {
      std::cerr << "Warning: MLX_ROCM_HIPBLASLT_STREAMS_PER_HANDLE=" << v
                << " is above " << kStreamFlagRegions
                << ", the number of Stream-K flag regions per hipBLASLt "
                   "handle. GEMMs on streams past "
                << kStreamFlagRegions
                << " per handle will fail on hipBLASLt and fall back or throw."
                << std::endl;
    }
    return static_cast<int>(v);
  }();
  return seats;
}

struct SharedHandle {
  hipblasLtHandle_t handle{nullptr};
  int seats_taken{0}; // streams ever assigned; never decreases
  int live_streams{0}; // assigned streams not yet released
};

struct HandlePool {
  std::unordered_map<hipStream_t, SharedHandle*> by_stream;
  SharedHandle* open{nullptr}; // the only handle that can have seats left
};

static std::mutex g_sh_mutex;
static auto* g_sh = new HandlePool[kMaxDevices];

struct HandleCounters {
  std::atomic<uint64_t> created{0};
  std::atomic<uint64_t> destroyed{0};
  std::atomic<uint64_t> streams_assigned{0};
  std::atomic<uint64_t> create_failures{0};
  // GEMMs whose hipblasLtMatmul still failed after the retry. The dense
  // callers in matmul.cpp catch the throw and rerun on rocBLAS, so a run of
  // exhausted flag regions shows up here and nowhere else.
  std::atomic<uint64_t> matmul_failures{0};
};
static HandleCounters g_handle_counters;

// The stream's handle: its seat if it has one, else a seat on the device's
// open handle, opening a new handle (created with `device_id` current) when
// there is none or it is full. Falls back to the device's handle if a create
// fails, so a GEMM never fails for want of a second handle; the stream gets
// no seat then and tries again on its next GEMM.
hipblasLtHandle_t stream_handle(int device_id, hipStream_t stream) {
  hipblasLtHandle_t device_handle = get_handle(device_id);
  std::lock_guard<std::mutex> lock(g_sh_mutex);
  auto& pool = g_sh[device_id];
  auto it = pool.by_stream.find(stream);
  if (it != pool.by_stream.end()) {
    return it->second->handle;
  }
  if (pool.open == nullptr || pool.open->seats_taken >= streams_per_handle()) {
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    (void)hipSetDevice(device_id);
    hipblasLtHandle_t handle = nullptr;
    const hipblasStatus_t status = hipblasLtCreate(&handle);
    (void)hipSetDevice(prev_dev);
    if (status != HIPBLAS_STATUS_SUCCESS || handle == nullptr) {
      g_handle_counters.create_failures.fetch_add(1, std::memory_order_relaxed);
      return device_handle;
    }
    g_handle_counters.created.fetch_add(1, std::memory_order_relaxed);
    // A full handle with live streams stays reachable through by_stream and
    // is destroyed when the last of them is released.
    pool.open = new SharedHandle{handle, 0, 0};
  }
  SharedHandle* shared = pool.open;
  shared->seats_taken += 1;
  shared->live_streams += 1;
  pool.by_stream.emplace(stream, shared);
  g_handle_counters.streams_assigned.fetch_add(1, std::memory_order_relaxed);
  return shared->handle;
}

// Whether `stream` holds a seat on one of the shared matmul handles.
bool stream_has_seat(hipStream_t stream) {
  std::lock_guard<std::mutex> lock(g_sh_mutex);
  for (int d = 0; d < kMaxDevices; ++d) {
    if (g_sh[d].by_stream.count(stream) != 0) {
      return true;
    }
  }
  return false;
}

// Drops `stream`'s seat. Returns the handle to destroy, or null: only a full
// handle whose last stream this was, since an open one still has seats to
// hand out. The caller drains `stream` before dropping its seat, so a stream
// counts as live until its GEMMs have finished, and the handle a release
// returns has no work left on any of its streams, even when two streams of
// one handle are released on two threads at once.
hipblasLtHandle_t release_stream_seat(hipStream_t stream) {
  std::lock_guard<std::mutex> lock(g_sh_mutex);
  for (int d = 0; d < kMaxDevices; ++d) {
    auto& pool = g_sh[d];
    auto it = pool.by_stream.find(stream);
    if (it == pool.by_stream.end()) {
      continue;
    }
    SharedHandle* shared = it->second;
    pool.by_stream.erase(it);
    shared->live_streams -= 1;
    if (shared->live_streams > 0 ||
        shared->seats_taken < streams_per_handle()) {
      return nullptr;
    }
    if (pool.open == shared) {
      pool.open = nullptr;
    }
    hipblasLtHandle_t handle = shared->handle;
    delete shared;
    return handle;
  }
  return nullptr;
}

// Workspace buffers, one per (device, stream). hipblasLtMatmul only enqueues,
// so two GEMMs on two streams whose algorithms want scratch memory can run on
// the GPU at the same time; a buffer per device would be shared by both and
// corrupt both outputs. A buffer per stream is reused in stream order, which
// is the only ordering a kernel's scratch needs. The table is leaked on
// purpose, like the JIT module cache (LOCAL_FIXES item 35), so static
// teardown never races a CommandEncoder destructor that is still releasing
// its stream's buffer.
static std::mutex g_ws_mutex;
static auto* g_ws = new std::unordered_map<hipStream_t, void*>[kMaxDevices];

// Returns the stream's workspace buffer and its size (always
// kMaxWorkspaceBytes), allocating it on first use with `device_id` current.
// `required == 0` returns {nullptr, 0} without locking. On allocation failure
// returns {nullptr, 0}: the tune loops skip that algorithm, every other caller
// throws rather than hand hipblasLtMatmul a null buffer. A stream under
// capture that has no buffer yet cannot allocate one (hipMalloc on a capturing
// stream invalidates the capture), so that case throws; the caller's
// hipblasLtMatmul never runs.
std::pair<void*, size_t>
stream_workspace(int device_id, hipStream_t stream, size_t required) {
  if (required == 0) {
    return {nullptr, 0};
  }
  check_device_id(device_id);
  if (required > kMaxWorkspaceBytes) {
    throw std::runtime_error(
        "hipBLASLt: algorithm needs " + std::to_string(required) +
        " bytes of workspace, above the " +
        std::to_string(kMaxWorkspaceBytes) + " byte cap");
  }
  std::lock_guard<std::mutex> lock(g_ws_mutex);
  auto& table = g_ws[device_id];
  auto it = table.find(stream);
  if (it != table.end()) {
    return {it->second, kMaxWorkspaceBytes};
  }
  hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
  (void)hipStreamGetCaptureInfo(stream, &cap_st, nullptr);
  if (cap_st != hipStreamCaptureStatusNone) {
    throw std::runtime_error(
        "hipBLASLt: algorithm needs " + std::to_string(required) +
        " bytes of workspace on a capturing stream with none allocated");
  }
  int prev_dev = 0;
  (void)hipGetDevice(&prev_dev);
  (void)hipSetDevice(device_id);
  void* buffer = nullptr;
  hipError_t err = hipMalloc(&buffer, kMaxWorkspaceBytes);
  (void)hipSetDevice(prev_dev);
  if (err != hipSuccess || buffer == nullptr) {
    return {nullptr, 0};
  }
  table.emplace(stream, buffer);
  return {buffer, kMaxWorkspaceBytes};
}

std::string workspace_alloc_failure(size_t required) {
  return "hipBLASLt: failed to allocate workspace of " +
      std::to_string(required) + " bytes";
}

hipDataType to_hipblaslt_dtype(Dtype dtype) {
  switch (dtype) {
    case float32:
      return HIP_R_32F;
    case float16:
      return HIP_R_16F;
    case bfloat16:
      return HIP_R_16BF;
    default:
      throw std::runtime_error("Unsupported dtype for hipBLASLt GEMM");
  }
}

hipblasOperation_t to_hipblas_op(bool transpose) {
  return transpose ? HIPBLAS_OP_T : HIPBLAS_OP_N;
}

// Per-device GEMM capability table, discovered at load time by asking
// hipBLASLt's heuristic which input types yield kernels on this GPU. This is a
// runtime probe rather than a hardcoded arch list, so it tracks whatever the
// installed Tensile library actually supports.
struct GemmCaps {
  bool probed{false};
  bool bf16{false};
  bool fp8_e4m3{false};
  bool fp8_e5m2{false};
  bool int8{false};
};
static GemmCaps g_caps[kMaxDevices];
static std::mutex g_caps_mutex;

// Does this (input, output, compute) combination have any hipBLASLt algorithm
// on the given handle? AlgoGetHeuristic only inspects descriptors, so no device
// memory is touched. Uses a representative GEMM shape.
bool probe_gemm_combo(
    hipblasLtHandle_t handle,
    hipDataType in_type,
    hipDataType out_type,
    hipblasComputeType_t compute_type) {
  hipblasLtMatmulDesc_t desc = nullptr;
  if (hipblasLtMatmulDescCreate(&desc, compute_type, HIP_R_32F) !=
      HIPBLAS_STATUS_SUCCESS) {
    return false;
  }
  int32_t op_t = HIPBLAS_OP_T, op_n = HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
  hipblasLtMatmulDescSetAttribute(
      desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
  const int M = 2048, N = 512, K = 2048;
  hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr,
                          ld = nullptr;
  hipblasLtMatrixLayoutCreate(&la, in_type, K, M, K);
  hipblasLtMatrixLayoutCreate(&lb, in_type, K, N, K);
  hipblasLtMatrixLayoutCreate(&lc, out_type, M, N, M);
  hipblasLtMatrixLayoutCreate(&ld, out_type, M, N, M);
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  hipblasLtMatmulHeuristicResult_t res[4];
  int count = 0;
  hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
      handle, desc, la, lb, lc, ld, pref, 4, res, &count);
  if (pref)
    hipblasLtMatmulPreferenceDestroy(pref);
  if (ld)
    hipblasLtMatrixLayoutDestroy(ld);
  if (lc)
    hipblasLtMatrixLayoutDestroy(lc);
  if (lb)
    hipblasLtMatrixLayoutDestroy(lb);
  if (la)
    hipblasLtMatrixLayoutDestroy(la);
  if (desc)
    hipblasLtMatmulDescDestroy(desc);
  return st == HIPBLAS_STATUS_SUCCESS && count > 0;
}

// Lock order: g_caps_mutex, then HipblasltState::mutex (inside get_handle).
const GemmCaps& gemm_caps(int device_id) {
  check_device_id(device_id);
  std::lock_guard<std::mutex> lock(g_caps_mutex);
  GemmCaps& caps = g_caps[device_id];
  if (caps.probed) {
    return caps;
  }
  hipblasLtHandle_t handle = nullptr;
  try {
    handle = get_handle(device_id);
  } catch (...) {
    // get_handle throws only once the create has failed, which is permanent
    // for the process, so an all-false table is the right answer from now on.
    caps.probed = true;
    return caps;
  }
  caps.bf16 =
      probe_gemm_combo(handle, HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.fp8_e4m3 =
      probe_gemm_combo(handle, HIP_R_8F_E4M3, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.fp8_e5m2 =
      probe_gemm_combo(handle, HIP_R_8F_E5M2, HIP_R_16BF, HIPBLAS_COMPUTE_32F);
  caps.int8 =
      probe_gemm_combo(handle, HIP_R_8I, HIP_R_32I, HIPBLAS_COMPUTE_32I);

  hipDeviceProp_t props;
  const char* arch = (hipGetDeviceProperties(&props, device_id) == hipSuccess)
      ? props.gcnArchName
      : "?";
  fprintf(
      stderr,
      "[hipBLASLt caps] device %d (%s): bf16=%d fp8_e4m3=%d fp8_e5m2=%d int8=%d\n",
      device_id,
      arch,
      caps.bf16,
      caps.fp8_e4m3,
      caps.fp8_e5m2,
      caps.int8);
  caps.probed = true;
  return caps;
}

// Input precision chosen for a GEMM on a given device. The hardware/library
// capability table decides which is reachable; accuracy ranks them e4m3 > bf16
// for our (already-quantized) weights.
enum class GemmPrecision { Bf16, Fp8E4M3, Fp8E5M2, Int8 };

// Highest-throughput input precision this device can run for half-precision
// GEMMs while preserving accuracy: fp8 e4m3 where the library has kernels
// (RDNA4), otherwise bf16 (RDNA3.5 and anything without fp8 Tensile kernels).
GemmPrecision preferred_gemm_precision(int device_id) {
  // fp8 e4m3 activation GEMM loses precision (and may be kernel-buggy on some
  // RDNA4 drivers) — long-context prefill on gfx1201 garbles. Allow forcing
  // bf16.
  static const bool force_bf16 = [] {
    const char* e = std::getenv("MLX_ROCM_GEMM_BF16");
    return e && (e[0] == '1' || e[0] == 'o' || e[0] == 'O');
  }();
  const GemmCaps& caps = gemm_caps(device_id);
  if (caps.fp8_e4m3 && !force_bf16) {
    return GemmPrecision::Fp8E4M3;
  }
  return GemmPrecision::Bf16;
}

// RAII wrappers for hipBLASLt descriptors to avoid leaks on error paths.
struct MatmulDescGuard {
  hipblasLtMatmulDesc_t desc{nullptr};
  ~MatmulDescGuard() {
    if (desc)
      hipblasLtMatmulDescDestroy(desc);
  }
};
struct MatrixLayoutGuard {
  hipblasLtMatrixLayout_t layout{nullptr};
  ~MatrixLayoutGuard() {
    if (layout)
      hipblasLtMatrixLayoutDestroy(layout);
  }
};
struct PreferenceGuard {
  hipblasLtMatmulPreference_t pref{nullptr};
  ~PreferenceGuard() {
    if (pref)
      hipblasLtMatmulPreferenceDestroy(pref);
  }
};

// Persistent GEMM pipeline (layouts + matmul desc + heuristic). Avoids
// create/destroy + AlgoGetHeuristic on every call — the multi-ms host gaps
// between dense GEMMs in train profiles. The keys are exact, since the layouts
// encode the real M/N/K. One cache per thread (see the note at the top
// of this file): hipBLASLt mutates the descriptor objects during
// hipblasLtMatmul, so a pipe must not be used by two threads at once. An
// entry is inserted only after its matmul succeeded, so a stale algorithm is
// never cached, and a failed cached matmul erases the entry, which destroys
// its descriptors (nothing else holds them). Each thread's map is leaked so a
// thread exiting during process teardown never calls into hipBLASLt after it
// unloaded; entries are freed when erased or evicted. Destroying descriptors
// is safe while their GEMM still runs: hipblasLtMatmul has read them when it
// returns, and the pipeline-cache-off path always destroyed them right after.
struct GemmPipeKey {
  int M, N, K, lda, ldb, ldc, batch, dt, ta, tb, dev, epi;
  int64_t sa, sb, sc;
  bool operator==(const GemmPipeKey& o) const {
    return M == o.M && N == o.N && K == o.K && lda == o.lda && ldb == o.ldb &&
        ldc == o.ldc && batch == o.batch && dt == o.dt && ta == o.ta &&
        tb == o.tb && dev == o.dev && epi == o.epi && sa == o.sa &&
        sb == o.sb && sc == o.sc;
  }
};
struct GemmPipeKeyHash {
  size_t operator()(const GemmPipeKey& k) const {
    size_t h = 1469598103934665603ULL;
    auto mix = [&](size_t v) { h = (h ^ v) * 1099511628211ULL; };
    for (int v :
         {k.M,
          k.N,
          k.K,
          k.lda,
          k.ldb,
          k.ldc,
          k.batch,
          k.dt,
          k.ta,
          k.tb,
          k.dev,
          k.epi})
      mix(static_cast<size_t>(v));
    mix(static_cast<size_t>(k.sa));
    mix(static_cast<size_t>(k.sb));
    mix(static_cast<size_t>(k.sc));
    return h;
  }
};
struct GemmPipe {
  hipblasLtMatrixLayout_t layout_a{nullptr};
  hipblasLtMatrixLayout_t layout_b{nullptr};
  hipblasLtMatrixLayout_t layout_c{nullptr};
  hipblasLtMatrixLayout_t layout_d{nullptr};
  hipblasLtMatmulDesc_t desc{nullptr};
  hipblasLtMatmulHeuristicResult_t heuristic{};

  GemmPipe() = default;
  GemmPipe(const GemmPipe&) = delete;
  GemmPipe& operator=(const GemmPipe&) = delete;
  ~GemmPipe() {
    if (layout_a)
      (void)hipblasLtMatrixLayoutDestroy(layout_a);
    if (layout_b)
      (void)hipblasLtMatrixLayoutDestroy(layout_b);
    if (layout_c)
      (void)hipblasLtMatrixLayoutDestroy(layout_c);
    if (layout_d)
      (void)hipblasLtMatrixLayoutDestroy(layout_d);
    if (desc)
      (void)hipblasLtMatmulDescDestroy(desc);
  }
};
using GemmPipeCache =
    BoundedLRUMap<GemmPipeKey, std::unique_ptr<GemmPipe>, GemmPipeKeyHash>;

// Limits of the two GEMM caches (lablup/mlxcel#4481). Routing in an
// unquantized MoE keeps producing new sizes, so neither may grow without one.
// An algorithm entry is a 56-byte result; a pipe holds about 5 KB of
// descriptors on hipBLASLt 1.4, so a thread's pipes stay near 10 MB.
constexpr size_t kMaxAlgoEntries = 8192;
constexpr size_t kMaxPipeEntries = 2048;

struct GemmCacheCounters {
  std::atomic<uint64_t> algo_selections{0};
  std::atomic<uint64_t> algo_entries{0};
  std::atomic<uint64_t> algo_evictions{0};
  std::atomic<uint64_t> pipe_evictions{0};
};
static GemmCacheCounters g_cache_counters;

GemmPipeCache& thread_pipe_cache() {
  thread_local auto* cache = new GemmPipeCache(kMaxPipeEntries);
  return *cache;
}

// Core implementation: set up descriptors, find the best algorithm, and
// execute the matmul on the given stream.
void hipblaslt_gemm_impl(
    hipblasLtHandle_t handle,
    int device_id,
    hipblasOperation_t op_a,
    hipblasOperation_t op_b,
    int M,
    int N,
    int K,
    const float* alpha,
    const void* a_ptr,
    int lda,
    int64_t stride_a,
    const void* b_ptr,
    int ldb,
    int64_t stride_b,
    const float* beta,
    void* c_ptr,
    int ldc,
    int64_t stride_c,
    int batch_count,
    hipDataType data_type,
    hipStream_t stream,
    const void* bias_ptr = nullptr,
    int epilogue_i = 1 /* HIPBLASLT_EPILOGUE_DEFAULT */) {
  hipblasStatus_t status;
  handle = stream_handle(device_id, stream);

  // Discover this device's GEMM capability table on first use (prints once).
  GemmPrecision precision = preferred_gemm_precision(device_id);
  (void)precision;

  hipDataType scale_type = HIP_R_32F;
  int32_t trans_a_val = static_cast<int32_t>(op_a);
  int32_t trans_b_val = static_cast<int32_t>(op_b);

  hipblasLtEpilogue_t epilogue = static_cast<hipblasLtEpilogue_t>(epilogue_i);

  // Fast path: full pipeline cache (no bias). ~all train dense + MoE segment
  // GEMMs hit this after warm-up.
  static const bool no_pipe_cache =
      std::getenv("MLX_HIPBLASLT_NO_PIPE_CACHE") != nullptr;
  if (!no_pipe_cache && bias_ptr == nullptr &&
      epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
    GemmPipeKey pkey{
        M,
        N,
        K,
        lda,
        ldb,
        ldc,
        batch_count,
        static_cast<int>(data_type),
        trans_a_val,
        trans_b_val,
        device_id,
        static_cast<int>(epilogue),
        stride_a,
        stride_b,
        stride_c};
    GemmPipeCache& cache = thread_pipe_cache();
    if (auto* found = cache.find(pkey)) {
      GemmPipe* pipe = found->get();
      size_t ws_needed = pipe->heuristic.workspaceSize;
      void* ws_ptr = nullptr;
      size_t ws_actual = 0;
      if (ws_needed > 0) {
        auto [p, s] = stream_workspace(device_id, stream, ws_needed);
        ws_ptr = p;
        ws_actual = s;
        if (ws_ptr == nullptr) {
          throw std::runtime_error(workspace_alloc_failure(ws_needed));
        }
      }
      status = hipblasLtMatmul(
          handle,
          pipe->desc,
          alpha,
          a_ptr,
          pipe->layout_a,
          b_ptr,
          pipe->layout_b,
          beta,
          c_ptr,
          pipe->layout_c,
          c_ptr,
          pipe->layout_d,
          &pipe->heuristic.algo,
          ws_ptr,
          ws_actual,
          stream);
      if (status == HIPBLAS_STATUS_SUCCESS) {
        return;
      }
      // Drop the pipe entry, which destroys its descriptors (this thread was
      // their only user), and rebuild below.
      cache.erase(pkey);
    }
  }

  // --- Matrix layouts (column-major, as expected by BLAS) ---
  // A is (op_a == N) ? M x K : K x M  in column-major
  // B is (op_b == N) ? K x N : N x K  in column-major
  // C is M x N in column-major
  uint64_t a_rows = (op_a == HIPBLAS_OP_N) ? M : K;
  uint64_t a_cols = (op_a == HIPBLAS_OP_N) ? K : M;
  uint64_t b_rows = (op_b == HIPBLAS_OP_N) ? K : N;
  uint64_t b_cols = (op_b == HIPBLAS_OP_N) ? N : K;

  MatrixLayoutGuard layout_a, layout_b, layout_c, layout_d;

  status = hipblasLtMatrixLayoutCreate(
      &layout_a.layout, data_type, a_rows, a_cols, lda);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(A) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  status = hipblasLtMatrixLayoutCreate(
      &layout_b.layout, data_type, b_rows, b_cols, ldb);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(B) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  status = hipblasLtMatrixLayoutCreate(&layout_c.layout, data_type, M, N, ldc);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(C) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  // D has the same layout as C (in-place: D == C).
  status = hipblasLtMatrixLayoutCreate(&layout_d.layout, data_type, M, N, ldc);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatrixLayoutCreate(D) failed: " +
        std::to_string(static_cast<int>(status)));
  }

  // Set batch attributes when doing strided batched GEMM.
  if (batch_count > 1) {
    int32_t bc = batch_count;
    hipblasLtMatrixLayoutSetAttribute(
        layout_a.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_a.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_a,
        sizeof(stride_a));

    hipblasLtMatrixLayoutSetAttribute(
        layout_b.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_b.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_b,
        sizeof(stride_b));

    hipblasLtMatrixLayoutSetAttribute(
        layout_c.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_c.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_c,
        sizeof(stride_c));

    hipblasLtMatrixLayoutSetAttribute(
        layout_d.layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    hipblasLtMatrixLayoutSetAttribute(
        layout_d.layout,
        HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
        &stride_c,
        sizeof(stride_c));
  }

  // --- Algorithm selection via heuristic ---
  PreferenceGuard pref_guard;
  status = hipblasLtMatmulPreferenceCreate(&pref_guard.pref);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatmulPreferenceCreate failed: " +
        std::to_string(static_cast<int>(status)));
  }

  uint64_t max_ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref_guard.pref,
      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &max_ws,
      sizeof(max_ws));

  // Request multiple algorithms for better occupancy/performance
  static constexpr int kMaxAlgos = 8;
  hipblasLtMatmulHeuristicResult_t heuristics[kMaxAlgos];
  int returned_algo_count = 0;

  MatmulDescGuard matmul_guard;
  status = hipblasLtMatmulDescCreate(
      &matmul_guard.desc, HIPBLAS_COMPUTE_32F, scale_type);
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "hipblasLtMatmulDescCreate failed: " +
        std::to_string(static_cast<int>(status)));
  }
  hipblasLtMatmulDescSetAttribute(
      matmul_guard.desc,
      HIPBLASLT_MATMUL_DESC_TRANSA,
      &trans_a_val,
      sizeof(trans_a_val));
  hipblasLtMatmulDescSetAttribute(
      matmul_guard.desc,
      HIPBLASLT_MATMUL_DESC_TRANSB,
      &trans_b_val,
      sizeof(trans_b_val));

  // Fused epilogue (bias / GELU / Swish). Bias vector length = D rows after the
  // col-major M/N swap → matches original row-major N (feature dim).
  // epilogue already computed above for the pipe-cache fast path.
  if (bias_ptr != nullptr &&
      epilogue != HIPBLASLT_EPILOGUE_DEFAULT) {
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_EPILOGUE,
        &epilogue,
        sizeof(epilogue));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set EPILOGUE failed");
    }
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
        &bias_ptr,
        sizeof(bias_ptr));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set BIAS_POINTER failed");
    }
    int32_t bias_dt = static_cast<int32_t>(data_type);
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
        &bias_dt,
        sizeof(bias_dt));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set BIAS_DATA_TYPE failed");
    }
  } else if (
      bias_ptr == nullptr &&
      epilogue != HIPBLASLT_EPILOGUE_DEFAULT &&
      epilogue != HIPBLASLT_EPILOGUE_BIAS &&
      epilogue != HIPBLASLT_EPILOGUE_RELU_BIAS &&
      epilogue != HIPBLASLT_EPILOGUE_GELU_BIAS
#ifdef HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
      && epilogue != HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT
#endif
#ifdef HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT
      && epilogue != HIPBLASLT_EPILOGUE_SIGMOID_BIAS_EXT
#endif
  ) {
    // Act-only epilogues (GELU/SWISH/RELU/SIGMOID without bias).
    // Bias-fused EXT variants are excluded when the installed hipBLASLt
    // headers define them; older ROCm omits SIGMOID_BIAS_EXT entirely.
    status = hipblasLtMatmulDescSetAttribute(
        matmul_guard.desc,
        HIPBLASLT_MATMUL_DESC_EPILOGUE,
        &epilogue,
        sizeof(epilogue));
    if (status != HIPBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("hipblasLt set act EPILOGUE failed");
    }
  }

  // Per-(shape,dtype,transpose,device,epilogue) algorithm cache. The chosen
  // heuristic result is reusable across calls with identical problem geometry,
  // so warm calls skip AlgoGetHeuristic — the dominant per-call cost for the
  // many small GEMMs in a forward pass.
  //
  // M, N and K are exact (lablup/mlxcel#4481). An algorithm is only valid for
  // the size it was chosen for: this key used to round NN sizes up, and a
  // kernel picked for 16x16x16 then ran 5x8x8 and read memory in front of the
  // first operand while hipblasLtMatmul returned success. Leading dimensions and
  // batch strides are not part of the key, because they do not change the
  // choice. Choosing costs 0.02 to 0.04 ms per new size on average on gfx1151.
  struct AlgoKey {
    int M, N, K, batch, dt, ta, tb, dev, epi;
    bool operator==(const AlgoKey& o) const {
      return M == o.M && N == o.N && K == o.K && batch == o.batch &&
          dt == o.dt && ta == o.ta && tb == o.tb && dev == o.dev &&
          epi == o.epi;
    }
  };
  struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
      size_t h = 1469598103934665603ULL;
      for (int v : {k.M, k.N, k.K, k.batch, k.dt, k.ta, k.tb, k.dev, k.epi}) {
        h = (h ^ static_cast<size_t>(v)) * 1099511628211ULL;
      }
      return h;
    }
  };
  static std::mutex algo_mutex;
  static auto& algo_cache = *new BoundedLRUMap<
      AlgoKey,
      hipblasLtMatmulHeuristicResult_t,
      AlgoKeyHash>(kMaxAlgoEntries);
  // Call with algo_mutex held.
  auto remember_algo = [&](const AlgoKey& k,
                           const hipblasLtMatmulHeuristicResult_t& result) {
    const size_t evicted = algo_cache.put(k, result);
    g_cache_counters.algo_evictions.fetch_add(
        evicted, std::memory_order_relaxed);
    g_cache_counters.algo_entries.store(
        algo_cache.size(), std::memory_order_relaxed);
  };

  AlgoKey key{
      M,
      N,
      K,
      batch_count,
      static_cast<int>(data_type),
      trans_a_val,
      trans_b_val,
      device_id,
      static_cast<int>(epilogue)};
  hipblasLtMatmulHeuristicResult_t heuristic;
  bool cache_hit = false;
  {
    std::lock_guard<std::mutex> lock(algo_mutex);
    if (const auto* cached = algo_cache.find(key)) {
      heuristic = *cached;
      cache_hit = true;
    }
  }

  if (!cache_hit) {
    status = hipblasLtMatmulAlgoGetHeuristic(
        handle,
        matmul_guard.desc,
        layout_a.layout,
        layout_b.layout,
        layout_c.layout,
        layout_d.layout,
        pref_guard.pref,
        kMaxAlgos,
        heuristics,
        &returned_algo_count);

    g_cache_counters.algo_selections.fetch_add(1, std::memory_order_relaxed);
    if (status != HIPBLAS_STATUS_SUCCESS || returned_algo_count == 0) {
      throw std::runtime_error(
          "hipblasLtMatmulAlgoGetHeuristic failed (status=" +
          std::to_string(static_cast<int>(status)) +
          ", returned=" + std::to_string(returned_algo_count) + ")");
    }

    int best_algo_idx = 0;

    // Auto-tuning: benchmark all algorithms to find the fastest for each shape.
    // Disabled by default — for quantized models the GEMM path is rarely used
    // and the tuning overhead causes warm prompt regression.
    // Enable with MLX_ROCM_HIPBLASLT_TUNE=1 for non-quantized models.
    static bool do_tune = std::getenv("MLX_ROCM_HIPBLASLT_TUNE") != nullptr;

    if (do_tune && returned_algo_count > 1) {
      double best_time = 1e30;
      for (int algo_idx = 0; algo_idx < returned_algo_count; algo_idx++) {
        size_t ws_need = heuristics[algo_idx].workspaceSize;
        void* ws_p = nullptr;
        size_t ws_s = 0;
        if (ws_need > 0) {
          auto [p, s] = stream_workspace(device_id, stream, ws_need);
          ws_p = p;
          ws_s = s;
          if (!ws_p)
            continue;
        }

        // Warm-up
        (void)hipblasLtMatmul(
            handle,
            matmul_guard.desc,
            alpha,
            a_ptr,
            layout_a.layout,
            b_ptr,
            layout_b.layout,
            beta,
            c_ptr,
            layout_c.layout,
            c_ptr,
            layout_d.layout,
            &heuristics[algo_idx].algo,
            ws_p,
            ws_s,
            stream);
        (void)hipStreamSynchronize(stream);

        // Timed run
        hipEvent_t start_ev, stop_ev;
        (void)hipEventCreate(&start_ev);
        (void)hipEventCreate(&stop_ev);
        (void)hipEventRecord(start_ev, stream);

        static constexpr int kBenchIters = 3;
        for (int r = 0; r < kBenchIters; r++) {
          (void)hipblasLtMatmul(
              handle,
              matmul_guard.desc,
              alpha,
              a_ptr,
              layout_a.layout,
              b_ptr,
              layout_b.layout,
              beta,
              c_ptr,
              layout_c.layout,
              c_ptr,
              layout_d.layout,
              &heuristics[algo_idx].algo,
              ws_p,
              ws_s,
              stream);
        }

        (void)hipEventRecord(stop_ev, stream);
        (void)hipStreamSynchronize(stream);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, start_ev, stop_ev);
        (void)hipEventDestroy(start_ev);
        (void)hipEventDestroy(stop_ev);

        double avg = ms / kBenchIters;
        if (avg < best_time) {
          best_time = avg;
          best_algo_idx = algo_idx;
        }
      }
    }

    heuristic = heuristics[best_algo_idx];
    {
      std::lock_guard<std::mutex> lock(algo_mutex);
      remember_algo(key, heuristic);
    }
    // MLX_ROCM_GEMM_DEBUG=1: report what the heuristic asked for, so a host
    // can tell whether the per-stream workspace path runs for its shapes.
    static const bool ws_debug = std::getenv("MLX_ROCM_GEMM_DEBUG") != nullptr;
    if (ws_debug) {
      fprintf(
          stderr,
          "[hipBLASLt algo] MNK=%d,%d,%d batch=%d op=%d,%d dt=%d algos=%d "
          "workspace=%zu\n",
          M,
          N,
          K,
          batch_count,
          static_cast<int>(op_a),
          static_cast<int>(op_b),
          static_cast<int>(data_type),
          returned_algo_count,
          static_cast<size_t>(heuristic.workspaceSize));
    }
  }

  // --- Workspace allocation ---
  size_t ws_needed = heuristic.workspaceSize;
  void* ws_ptr = nullptr;
  size_t ws_actual = 0;
  if (ws_needed > 0) {
    auto [p, s] = stream_workspace(device_id, stream, ws_needed);
    ws_ptr = p;
    ws_actual = s;
    if (ws_ptr == nullptr) {
      throw std::runtime_error(workspace_alloc_failure(ws_needed));
    }
  }

  // Promote this miss into this thread's pipe cache (no-bias default epi
  // only). Steal ownership from the RAII guards into a GemmPipe that this call
  // owns through the matmul and the retry below; it is inserted only once the
  // matmul succeeded, with whatever algorithm succeeded, and is destroyed on
  // any throw.
  hipblasLtMatrixLayout_t use_la = layout_a.layout;
  hipblasLtMatrixLayout_t use_lb = layout_b.layout;
  hipblasLtMatrixLayout_t use_lc = layout_c.layout;
  hipblasLtMatrixLayout_t use_ld = layout_d.layout;
  hipblasLtMatmulDesc_t use_desc = matmul_guard.desc;
  std::unique_ptr<GemmPipe> pipe;
  GemmPipeKey pipe_key{};
  if (!no_pipe_cache && bias_ptr == nullptr &&
      epilogue == HIPBLASLT_EPILOGUE_DEFAULT) {
    GemmPipeKey pkey{
        M,
        N,
        K,
        lda,
        ldb,
        ldc,
        batch_count,
        static_cast<int>(data_type),
        trans_a_val,
        trans_b_val,
        device_id,
        static_cast<int>(epilogue),
        stride_a,
        stride_b,
        stride_c};
    pipe_key = pkey;
    pipe = std::make_unique<GemmPipe>();
    pipe->layout_a = layout_a.layout;
    pipe->layout_b = layout_b.layout;
    pipe->layout_c = layout_c.layout;
    pipe->layout_d = layout_d.layout;
    pipe->desc = matmul_guard.desc;
    layout_a.layout = nullptr;
    layout_b.layout = nullptr;
    layout_c.layout = nullptr;
    layout_d.layout = nullptr;
    matmul_guard.desc = nullptr;
  }

  // --- Execute the matmul ---
  status = hipblasLtMatmul(
      handle,
      use_desc,
      alpha,
      a_ptr,
      use_la,
      b_ptr,
      use_lb,
      beta,
      c_ptr,
      use_lc,
      c_ptr, // D == C (in-place)
      use_ld,
      &heuristic.algo,
      ws_ptr,
      ws_actual,
      stream);

  // One retry with a fresh heuristic if a cached algorithm is refused.
  if (status != HIPBLAS_STATUS_SUCCESS && cache_hit) {
    {
      std::lock_guard<std::mutex> lock(algo_mutex);
      algo_cache.erase(key);
      g_cache_counters.algo_entries.store(
          algo_cache.size(), std::memory_order_relaxed);
    }
    status = hipblasLtMatmulAlgoGetHeuristic(
        handle,
        use_desc,
        use_la,
        use_lb,
        use_lc,
        use_ld,
        pref_guard.pref,
        kMaxAlgos,
        heuristics,
        &returned_algo_count);
    if (status == HIPBLAS_STATUS_SUCCESS && returned_algo_count > 0) {
      heuristic = heuristics[0];
      {
        std::lock_guard<std::mutex> lock(algo_mutex);
        remember_algo(key, heuristic);
      }
      size_t ws2 = heuristic.workspaceSize;
      void* wp2 = nullptr;
      size_t ws2a = 0;
      if (ws2 > 0) {
        auto [p, s] = stream_workspace(device_id, stream, ws2);
        wp2 = p;
        ws2a = s;
        if (wp2 == nullptr) {
          throw std::runtime_error(workspace_alloc_failure(ws2));
        }
      }
      status = hipblasLtMatmul(
          handle,
          use_desc,
          alpha,
          a_ptr,
          use_la,
          b_ptr,
          use_lb,
          beta,
          c_ptr,
          use_lc,
          c_ptr,
          use_ld,
          &heuristic.algo,
          wp2,
          ws2a,
          stream);
    }
  }

  if (status != HIPBLAS_STATUS_SUCCESS) {
    g_handle_counters.matmul_failures.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error(
        "hipblasLtMatmul failed: " + std::to_string(static_cast<int>(status)) +
        " MNK=" + std::to_string(M) + "," + std::to_string(N) + "," +
        std::to_string(K) + " lda/b/c=" + std::to_string(lda) + "," +
        std::to_string(ldb) + "," + std::to_string(ldc) +
        " op=" + std::to_string(static_cast<int>(op_a)) + "," +
        std::to_string(static_cast<int>(op_b)) +
        " batch=" + std::to_string(batch_count));
  }
  if (pipe) {
    pipe->heuristic = heuristic;
    g_cache_counters.pipe_evictions.fetch_add(
        thread_pipe_cache().put(pipe_key, std::move(pipe)),
        std::memory_order_relaxed);
  }
}

} // namespace

bool is_hipblaslt_available() {
  // Diagnostic: force the rocBLAS path everywhere to test whether rocBLAS bf16
  // GEMM is numerically correct for this model.
  static const bool g_force_rocblas =
      std::getenv("MLX_NO_HIPBLASLT") != nullptr;
  if (g_force_rocblas)
    return false;
  // When automatic HIP-graph batching is on, the GEMM is graph-split and run
  // immediately, but hipBLASLt's lazy hipblasLtCreate / AlgoGetHeuristic and
  // a stream's first workspace hipMalloc are non-capturable and abort the
  // process if the stream is mid-graph. rocBLAS is graph-safe here, so force
  // it whenever graphs are enabled. (rocBLAS == hipBLASLt speed at decode, so
  // this costs nothing.)
  if (use_hip_graphs())
    return false;
  // hipBLASLt's lazy init is non-capturable; force rocBLAS during any capture.
  if (stream_capturing())
    return false;
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  auto& state = get_state(device_id);
  ensure_handle(state, device_id);
  return state.init_state.load(std::memory_order_acquire) == kHandleReady;
}

void hipblaslt_release_stream_workspace(hipStream_t stream) {
  if (stream_has_seat(stream)) {
    // A GEMM queued on the stream may still use its handle's Stream-K flags.
    // Drained before the seat is dropped, even when the handle stays: once
    // the seat is gone, another thread releasing the handle's last stream
    // destroys the handle without waiting for this one.
    (void)hipStreamSynchronize(stream);
  }
  hipblasLtHandle_t handle = release_stream_seat(stream);
  if (handle != nullptr) {
    (void)hipblasLtDestroy(handle);
    g_handle_counters.destroyed.fetch_add(1, std::memory_order_relaxed);
  }
  void* buffer = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_ws_mutex);
    for (int d = 0; d < kMaxDevices; ++d) {
      auto it = g_ws[d].find(stream);
      if (it != g_ws[d].end()) {
        buffer = it->second;
        g_ws[d].erase(it);
        break;
      }
    }
  }
  if (buffer == nullptr) {
    return;
  }
  // Destructor path: a GEMM queued on the stream may still be reading the
  // buffer, so drain the stream first; a failure here (a faulted device) has
  // nowhere to go, and hipFree would fail the same way.
  (void)hipStreamSynchronize(stream);
  (void)hipFree(buffer);
}

HipblasltHandleStats hipblaslt_handle_stats() {
  HipblasltHandleStats stats{};
  const auto& c = g_handle_counters;
  stats.created = c.created.load(std::memory_order_relaxed);
  stats.destroyed = c.destroyed.load(std::memory_order_relaxed);
  stats.streams_assigned = c.streams_assigned.load(std::memory_order_relaxed);
  stats.create_failures = c.create_failures.load(std::memory_order_relaxed);
  stats.matmul_failures = c.matmul_failures.load(std::memory_order_relaxed);
  stats.streams_per_handle = static_cast<uint64_t>(streams_per_handle());
  return stats;
}

HipblasltCacheStats hipblaslt_cache_stats() {
  HipblasltCacheStats stats{};
  const auto& c = g_cache_counters;
  stats.algo_selections = c.algo_selections.load(std::memory_order_relaxed);
  stats.algo_entries = c.algo_entries.load(std::memory_order_relaxed);
  stats.algo_evictions = c.algo_evictions.load(std::memory_order_relaxed);
  stats.algo_limit = kMaxAlgoEntries;
  stats.pipe_entries = thread_pipe_cache().size();
  stats.pipe_evictions = c.pipe_evictions.load(std::memory_order_relaxed);
  stats.pipe_limit = kMaxPipeEntries;
  return stats;
}

std::vector<uint16_t> hipblaslt_guarded_gemm_for_test(
    int M,
    int N,
    int K,
    bool bf16,
    const std::vector<uint16_t>& a,
    const std::vector<uint16_t>& b,
    size_t guard,
    bool at_start) {
#ifdef _WIN32
  // The HIP headers list the hipMem* mapping calls below as under development
  // on Windows, so the Windows library must not depend on them.
  throw std::runtime_error("guarded GEMM: not available on Windows");
#else
  if (M <= 0 || N <= 0 || K <= 0 || a.size() != size_t(M) * K ||
      b.size() != size_t(K) * N) {
    throw std::invalid_argument("guarded GEMM: sizes do not match the inputs");
  }
  auto check = [](hipError_t e, const char* what) {
    if (e != hipSuccess) {
      throw std::runtime_error(
          std::string("guarded GEMM: ") + what + ": " + hipGetErrorString(e));
    }
  };
  // One stream for every call: each stream takes a handle seat for good.
  static const hipStream_t stream = [&] {
    hipStream_t s = nullptr;
    check(hipStreamCreate(&s), "create the stream");
    return s;
  }();
  // Device memory between reserved, unmapped addresses. A buffer at its start
  // or end makes an access before or past the buffer fault. Mapped once and
  // kept.
  struct GuardedRegion {
    char* base{nullptr};
    size_t size{0};
  };
  static const std::array<GuardedRegion, 3> regions = [&] {
    constexpr size_t kMapped = size_t(1) << 20;
    constexpr size_t kUnmapped = size_t(64) << 20;
    int device = 0;
    check(hipGetDevice(&device), "get the device");
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    size_t unit = 0;
    check(
        hipMemGetAllocationGranularity(
            &unit, &prop, hipMemAllocationGranularityMinimum),
        "get the granularity");
    std::array<GuardedRegion, 3> made{};
    for (auto& region : made) {
      region.size = (kMapped + unit - 1) / unit * unit;
      void* va = nullptr;
      const size_t gap = (kUnmapped + unit - 1) / unit * unit;
      check(
          hipMemAddressReserve(&va, region.size + 2 * gap, 0, nullptr, 0),
          "reserve");
      va = static_cast<char*>(va) + gap;
      hipMemGenericAllocationHandle_t memory;
      check(hipMemCreate(&memory, region.size, &prop, 0), "allocate");
      check(hipMemMap(va, region.size, 0, memory, 0), "map");
      hipMemAccessDesc access{};
      access.location = prop.location;
      access.flags = hipMemAccessFlagsProtReadWrite;
      check(hipMemSetAccess(va, region.size, &access, 1), "set access");
      region.base = static_cast<char*>(va);
    }
    return made;
  }();
  static std::mutex regions_mutex;
  std::lock_guard<std::mutex> regions_lock(regions_mutex);
  // NaN in either format, so a read next to an input shows in the result.
  constexpr uint16_t kInputGuard = 0x7fff;
  // Copies `values` to the start or the end of a region, with `guard` fill
  // values on the other side, and returns where the values start.
  auto place = [&](const GuardedRegion& region,
                   uint16_t fill,
                   const std::vector<uint16_t>& values) {
    std::vector<uint16_t> host(values);
    host.insert(at_start ? host.end() : host.begin(), guard, fill);
    const size_t bytes = host.size() * sizeof(uint16_t);
    if (bytes > region.size) {
      throw std::invalid_argument("guarded GEMM: the product is too large");
    }
    char* start = region.base + (at_start ? 0 : region.size - bytes);
    check(
        hipMemcpy(start, host.data(), bytes, hipMemcpyHostToDevice), "upload");
    return reinterpret_cast<uint16_t*>(start) + (at_start ? 0 : guard);
  };
  std::vector<uint16_t> out(size_t(M) * N, kGemmOutputGuard);
  const uint16_t* pa = place(regions[0], kInputGuard, a);
  const uint16_t* pb = place(regions[1], kInputGuard, b);
  uint16_t* pc = place(regions[2], kGemmOutputGuard, out);
  out.resize(guard + out.size());
  const float alpha = 1.0f, beta = 0.0f;
  hipblaslt_gemm_raw(
      stream,
      HIPBLAS_OP_N,
      HIPBLAS_OP_N,
      M,
      N,
      K,
      &alpha,
      pa,
      M,
      pb,
      K,
      &beta,
      pc,
      M,
      bf16 ? 2 : 1,
      0);
  check(hipStreamSynchronize(stream), "run");
  check(
      hipMemcpy(
          out.data(),
          at_start ? pc : pc - guard,
          out.size() * sizeof(uint16_t),
          hipMemcpyDeviceToHost),
      "download");
  return out;
#endif
}

void hipblaslt_gemm_ptrs(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    float beta,
    void* c_ptr,
    int ldc,
    Dtype dtype) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // hipBLASLt uses column-major layout. MLX stores row-major, so we swap A
  // and B and compute C^T = B^T * A^T, just like the rocBLAS path.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  // Host-mode scalars are read at enqueue, and launch_kernel runs its functor
  // synchronously, so the lambda's by-value captures are valid for the call.

  encoder.launch_kernel([=](hipStream_t stream) {
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N, // swap M/N for col-major trick
        M,
        K,
        &alpha,
        b_ptr, // swap A/B
        ldb,
        0,
        a_ptr,
        lda,
        0,
        &beta,
        c_ptr,
        ldc,
        0,
        1,
        hip_dtype,
        stream);
  });
}

void hipblaslt_gemm_rowmajor_on_stream(
    hipStream_t stream,
    int device_id,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    float beta,
    void* c_ptr,
    int ldc,
    Dtype dtype) {
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);
  // Host-mode scalars are read at enqueue; the parameters outlive the call.
  hipblaslt_gemm_impl(
      handle,
      device_id,
      op_a,
      op_b,
      N,
      M,
      K,
      &alpha,
      b_ptr,
      ldb,
      0,
      a_ptr,
      lda,
      0,
      &beta,
      c_ptr,
      ldc,
      0,
      1,
      hip_dtype,
      stream);
}

void hipblaslt_gemm(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    const array& b,
    int ldb,
    float beta,
    array& c,
    int ldc,
    Dtype dtype) {
  hipblaslt_gemm_epilogue(
      encoder,
      transpose_a,
      transpose_b,
      M,
      N,
      K,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      dtype,
      /*bias=*/nullptr,
      /*epilogue=*/1);
}

void hipblaslt_gemm_epilogue(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    const array& b,
    int ldb,
    float beta,
    array& c,
    int ldc,
    Dtype dtype,
    const array* bias,
    int epilogue) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // hipBLASLt uses column-major layout. MLX stores row-major, so we swap A
  // and B and compute C^T = B^T * A^T, just like the rocBLAS path.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  static const bool kGemmDebug = std::getenv("MLX_ROCM_GEMM_DEBUG") != nullptr;
  if (kGemmDebug) {
    fprintf(
        stderr,
        "[hipBLASLt] M=%d N=%d K=%d ta=%d tb=%d epi=%d bias=%d\n",
        M,
        N,
        K,
        (int)transpose_a,
        (int)transpose_b,
        epilogue,
        bias != nullptr);
  }

  const void* a_ptr = gpu_ptr<void>(a);
  const void* b_ptr = gpu_ptr<void>(b);
  void* c_ptr = gpu_ptr<void>(c);
  const void* bias_ptr = bias ? gpu_ptr<void>(*bias) : nullptr;

  // Graph dep bookkeeping (no-op when HIP graphs are off). Bias is an extra
  // read that the DEFAULT GEMM path does not register.
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  if (bias) {
    encoder.set_input_array(*bias);
  }
  encoder.set_output_array(c);

  encoder.launch_kernel([=, &encoder](hipStream_t stream) {
    (void)encoder;
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N, // swap M/N for col-major trick
        M,
        K,
        &alpha,
        b_ptr, // swap A/B
        ldb,
        0,
        a_ptr,
        lda,
        0,
        &beta,
        c_ptr,
        ldc,
        0,
        1,
        hip_dtype,
        stream,
        bias_ptr,
        epilogue);
  });
}

void hipblaslt_gemm_batched(
    CommandEncoder& encoder,
    bool transpose_a,
    bool transpose_b,
    int M,
    int N,
    int K,
    float alpha,
    const array& a,
    int lda,
    int64_t stride_a,
    const array& b,
    int ldb,
    int64_t stride_b,
    float beta,
    array& c,
    int ldc,
    int64_t stride_c,
    int batch_count,
    Dtype dtype) {
  int device_id = encoder.device().hip_device();
  hipblasLtHandle_t handle = get_handle(device_id);
  hipDataType hip_dtype = to_hipblaslt_dtype(dtype);

  // Same column-major swap as above.
  hipblasOperation_t op_a = to_hipblas_op(transpose_b);
  hipblasOperation_t op_b = to_hipblas_op(transpose_a);

  const void* a_ptr = gpu_ptr<void>(a);
  const void* b_ptr = gpu_ptr<void>(b);
  void* c_ptr = gpu_ptr<void>(c);

  encoder.launch_kernel([=, &encoder](hipStream_t stream) {
    hipblaslt_gemm_impl(
        handle,
        device_id,
        op_a,
        op_b,
        N,
        M,
        K,
        &alpha,
        b_ptr,
        ldb,
        stride_b, // swapped: was b, now is "A" in col-major
        a_ptr,
        lda,
        stride_a, // swapped: was a, now is "B" in col-major
        &beta,
        c_ptr,
        ldc,
        stride_c,
        batch_count,
        hip_dtype,
        stream);
  });
}

void hipblaslt_gemm_raw(
    hipStream_t stream,
    int op_a,
    int op_b,
    int M,
    int N,
    int K,
    const float* alpha,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    const float* beta,
    void* c_ptr,
    int ldc,
    int data_type_hint,
    int /*compute_type_hint*/) {
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  hipblasLtHandle_t handle = get_handle(device_id);

  // Map data_type_hint: 1=fp16, 2=bf16, 3=fp32
  hipDataType hip_dtype;
  switch (data_type_hint) {
    case 1:
      hip_dtype = HIP_R_16F;
      break;
    case 2:
      hip_dtype = HIP_R_16BF;
      break;
    default:
      hip_dtype = HIP_R_32F;
      break;
  }

  hipblaslt_gemm_impl(
      handle,
      device_id,
      static_cast<hipblasOperation_t>(op_a),
      static_cast<hipblasOperation_t>(op_b),
      M,
      N,
      K,
      alpha,
      a_ptr,
      lda,
      0,
      b_ptr,
      ldb,
      0,
      beta,
      c_ptr,
      ldc,
      0,
      1, // batch_count
      hip_dtype,
      stream);
}

bool device_has_fp8_gemm(int device_id) {
  return gemm_caps(device_id).fp8_e4m3;
}

void hipblaslt_gemm_fp8_raw(
    hipStream_t stream,
    int op_a,
    int op_b,
    int M,
    int N,
    int K,
    const void* a_ptr,
    int lda,
    const void* b_ptr,
    int ldb,
    void* c_ptr,
    int ldc,
    const float* a_scale,
    const float* b_scale) {
  int device_id = 0;
  (void)hipGetDevice(&device_id);
  hipblasLtHandle_t handle = stream_handle(device_id, stream);

  MatmulDescGuard desc_guard;
  if (hipblasLtMatmulDescCreate(
          &desc_guard.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
      HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("fp8 GEMM: descriptor create failed");
  }
  int32_t ta = op_a, tb = op_b;
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc,
      HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
      &a_scale,
      sizeof(a_scale));
  hipblasLtMatmulDescSetAttribute(
      desc_guard.desc,
      HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
      &b_scale,
      sizeof(b_scale));

  hipblasOperation_t oa = static_cast<hipblasOperation_t>(op_a);
  hipblasOperation_t ob = static_cast<hipblasOperation_t>(op_b);
  uint64_t a_rows = (oa == HIPBLAS_OP_N) ? M : K;
  uint64_t a_cols = (oa == HIPBLAS_OP_N) ? K : M;
  uint64_t b_rows = (ob == HIPBLAS_OP_N) ? K : N;
  uint64_t b_cols = (ob == HIPBLAS_OP_N) ? N : K;
  MatrixLayoutGuard la, lb, lc, ld;
  hipblasLtMatrixLayoutCreate(&la.layout, HIP_R_8F_E4M3, a_rows, a_cols, lda);
  hipblasLtMatrixLayoutCreate(&lb.layout, HIP_R_8F_E4M3, b_rows, b_cols, ldb);
  hipblasLtMatrixLayoutCreate(&lc.layout, HIP_R_16BF, M, N, ldc);
  hipblasLtMatrixLayoutCreate(&ld.layout, HIP_R_16BF, M, N, ldc);

  PreferenceGuard pref_guard;
  hipblasLtMatmulPreferenceCreate(&pref_guard.pref);
  uint64_t max_ws = kMaxWorkspaceBytes;
  hipblasLtMatmulPreferenceSetAttribute(
      pref_guard.pref,
      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
      &max_ws,
      sizeof(max_ws));

  // Best algorithm per (shape, device, transpose flags), tuned once. hipBLASLt's heuristic
  // top-pick is poor for fp8; timing all candidates on the first call and
  // caching the winner is worth the one-time cost (shapes repeat every layer).
  struct Key {
    int M, N, K, dev, op_a, op_b;
    bool operator==(const Key& o) const {
      return M == o.M && N == o.N && K == o.K && dev == o.dev &&
          op_a == o.op_a && op_b == o.op_b;
    }
  };
  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = 1469598103934665603ULL;
      for (int v : {k.M, k.N, k.K, k.dev, k.op_a, k.op_b}) {
        h = (h ^ static_cast<size_t>(v)) * 1099511628211ULL;
      }
      return h;
    }
  };
  static std::mutex mtx;
  static BoundedLRUMap<Key, hipblasLtMatmulHeuristicResult_t, KeyHash>
      algo_cache(kMaxAlgoEntries);

  Key key{M, N, K, device_id, op_a, op_b};
  hipblasLtMatmulHeuristicResult_t chosen;
  bool hit = false;
  {
    std::lock_guard<std::mutex> lock(mtx);
    if (const auto* cached = algo_cache.find(key)) {
      chosen = *cached;
      hit = true;
    }
  }

  static const bool trace = std::getenv("MLXCEL_ROCM_QMM_TRACE") != nullptr;
  if (trace) {
    std::fprintf(
        stderr,
        "[mlx-rocm] FP8 GEMM M=%d N=%d K=%d op_a=%d op_b=%d cache=%s\n",
        M, N, K, op_a, op_b, hit ? "hit" : "miss");
  }

  float alpha = 1.0f, beta = 0.0f;
  if (!hit) {
    static constexpr int kNA = 16;
    hipblasLtMatmulHeuristicResult_t res[kNA];
    int cnt = 0;
    if (hipblasLtMatmulAlgoGetHeuristic(
            handle,
            desc_guard.desc,
            la.layout,
            lb.layout,
            lc.layout,
            ld.layout,
            pref_guard.pref,
            kNA,
            res,
            &cnt) != HIPBLAS_STATUS_SUCCESS ||
        cnt == 0) {
      throw std::runtime_error("fp8 GEMM: no algorithm for shape");
    }
    // Timing candidate algos requires synchronizing the stream, which is
    // illegal while it is in HIP-graph capture (the sync invalidates the
    // capture and every following matmul fails). Under capture, take the
    // heuristic's top pick — it records into the captured graph and runs on
    // replay. Benchmark only when not capturing.
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    (void)hipStreamGetCaptureInfo(stream, &cap_st, nullptr);
    if (cap_st != hipStreamCaptureStatusNone) {
      chosen = res[0];
    } else {
      double best = 1e30;
      int best_idx = 0;
      for (int a = 0; a < cnt; ++a) {
        size_t need = res[a].workspaceSize;
        void* wp = nullptr;
        size_t ws = 0;
        if (need > 0) {
          auto [p, s] = stream_workspace(device_id, stream, need);
          wp = p;
          ws = s;
          if (!wp)
            continue;
        }
        hipblasStatus_t feas = hipblasLtMatmul(
            handle,
            desc_guard.desc,
            &alpha,
            a_ptr,
            la.layout,
            b_ptr,
            lb.layout,
            &beta,
            c_ptr,
            lc.layout,
            c_ptr,
            ld.layout,
            &res[a].algo,
            wp,
            ws,
            stream);
        if (feas != HIPBLAS_STATUS_SUCCESS) {
          continue;
        }
        (void)hipStreamSynchronize(stream);
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0);
        (void)hipEventCreate(&e1);
        (void)hipEventRecord(e0, stream);
        for (int r = 0; r < 3; ++r) {
          (void)hipblasLtMatmul(
              handle,
              desc_guard.desc,
              &alpha,
              a_ptr,
              la.layout,
              b_ptr,
              lb.layout,
              &beta,
              c_ptr,
              lc.layout,
              c_ptr,
              ld.layout,
              &res[a].algo,
              wp,
              ws,
              stream);
        }
        (void)hipEventRecord(e1, stream);
        (void)hipEventSynchronize(e1);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, e0, e1);
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        if (ms < best) {
          best = ms;
          best_idx = a;
        }
      }
      chosen = res[best_idx];
    }
    std::lock_guard<std::mutex> lock(mtx);
    algo_cache.put(key, chosen);
  }

  size_t need = chosen.workspaceSize;
  void* wp = nullptr;
  size_t ws = 0;
  if (need > 0) {
    auto [p, s] = stream_workspace(device_id, stream, need);
    wp = p;
    ws = s;
    if (wp == nullptr) {
      throw std::runtime_error(workspace_alloc_failure(need));
    }
  }
  hipblasStatus_t fst = hipblasLtMatmul(
      handle,
      desc_guard.desc,
      &alpha,
      a_ptr,
      la.layout,
      b_ptr,
      lb.layout,
      &beta,
      c_ptr,
      lc.layout,
      c_ptr,
      ld.layout,
      &chosen.algo,
      wp,
      ws,
      stream);
  if (fst != HIPBLAS_STATUS_SUCCESS) {
    g_handle_counters.matmul_failures.fetch_add(1, std::memory_order_relaxed);
    throw std::runtime_error(
        "fp8 GEMM: hipblasLtMatmul failed (status " + std::to_string((int)fst) +
        ")");
  }
}

} // namespace mlx::core::rocm
