// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/rocm.h"
#include "mlx/backend/rocm/allocator.h"
#include "mlx/backend/rocm/device.h"

#include <hip/hip_runtime.h>

#if defined(__linux__)
#include "mlx/backend/rocm/runtime_dir.h"

#include <dlfcn.h>
#include <link.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>
#endif

namespace mlx::core::rocm {

#if defined(__linux__)
namespace {

int collect_loaded_object(struct dl_phdr_info* info, size_t, void* data) {
  if (info->dlpi_name && *info->dlpi_name) {
    auto* loaded = static_cast<std::vector<std::string>*>(data);
    loaded->emplace_back(info->dlpi_name);
  }
  return 0;
}

std::string real_path(const std::string& path) {
  char* resolved = ::realpath(path.c_str(), nullptr);
  if (!resolved) {
    return "";
  }
  std::string out(resolved);
  std::free(resolved);
  return out;
}

// The mixed_runtime_error() message for the objects loaded right now.
std::string current_mixed_runtime_error() {
  std::vector<std::string> loaded;
  dl_iterate_phdr(collect_loaded_object, &loaded);
  return mixed_runtime_error(loaded_runtime_libraries(loaded, real_path));
}

} // namespace

// [mlxcel #3594] The loader, not mlxcel, picks where each ROCm library comes
// from (LD_LIBRARY_PATH, then the DT_RUNPATH
// `$ORIGIN/../lib:<ROCM_PATH>/lib`), so a runtime bundle on LD_LIBRARY_PATH
// that lacks one library takes it from /opt/rocm instead. Check the result
// once, before the first HIP call.
void require_single_rocm_runtime() {
  static std::once_flag once;
  std::call_once(once, [] {
    std::string error = current_mixed_runtime_error();
    if (!error.empty()) {
      std::fprintf(stderr, "[mlx-rocm] %s\n", error.c_str());
      std::fflush(stderr);
      // Not exit(): static destructors would run against a half-initialized
      // HIP runtime of the wrong installation.
      std::_Exit(EXIT_FAILURE);
    }
  });
}

// [mlxcel #3599] Libraries opened after static initialization escape the
// check above: the IREE HIP HAL driver dlopens librccl.so when an IREE device
// is created. The IREE shim (mlxcel-xla's csrc/xla_local_task.c) calls this,
// through a weak reference so builds without this backend still link, after it
// opens a device. Copies the message, truncated to `out_size` with a NUL, into
// `out` and returns its full length, 0 when one directory holds every library.
extern "C" __attribute__((visibility("default"))) size_t
mlx_rocm_mixed_runtime_error(char* out, size_t out_size) noexcept {
  std::string error;
  try {
    error = current_mixed_runtime_error();
  } catch (...) {
    error = "the ROCm mixed-runtime check failed to run";
  }
  if (out && out_size > 0) {
    std::snprintf(out, out_size, "%s", error.c_str());
  }
  return error.size();
}

std::string rocm_hip_library_path() {
  // Looked up through the loader rather than as &hipGetDeviceCount, which in
  // a non-PIE executable would be the executable's own PLT entry.
  void* symbol = dlsym(RTLD_DEFAULT, "hipGetDeviceCount");
  Dl_info info{};
  if (!symbol || dladdr(symbol, &info) == 0 || !info.dli_fname) {
    return "";
  }
  return info.dli_fname;
}

namespace {
// Every ROCm library mlxcel links is loaded before static initialization, and
// the first HIP call can come from several places (gpu::device_count, the
// allocator, device_info, is_available), so the check runs here, before any
// of them. is_available() calls it as well, which costs nothing after this.
[[maybe_unused]] const bool single_rocm_runtime_checked =
    (require_single_rocm_runtime(), true);
} // namespace
#endif

bool is_available() {
  static int available = -1;
  if (available < 0) {
#if defined(__linux__)
    require_single_rocm_runtime();
#endif
    int device_count = 0;
    hipError_t err = hipGetDeviceCount(&device_count);
    available = (err == hipSuccess && device_count > 0) ? 1 : 0;
  }
  return available == 1;
}

int device_warp_size() {
  if (!is_available()) {
    return 0;
  }
  // An error already pending on this thread belongs to someone else; only
  // the one this query raises is cleared, so neither is misreported.
  hipError_t pending = hipPeekAtLastError();
  int dev = 0;
  int warp = 0;
  if (hipGetDevice(&dev) != hipSuccess ||
      hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, dev) !=
          hipSuccess) {
    if (pending == hipSuccess) {
      (void)hipGetLastError();
    }
    return 0;
  }
  return warp;
}

bool supports_kernel_block(int threads, int shared_bytes) {
  auto& gpu = device(mlx::core::default_device());
  return threads <= gpu.max_threads_per_block() &&
      shared_bytes <= gpu.max_shared_memory_per_block();
}

bool train_arena_begin(size_t capacity_bytes) {
  if (!is_available() || capacity_bytes == 0) {
    return false;
  }
  int dev = 0;
  (void)hipGetDevice(&dev);
  // Use default stream null — arena is stream-agnostic for bump address
  // stability.
  return allocator().train_arena_begin(capacity_bytes, dev, nullptr);
}

void train_arena_reset() {
  allocator().train_arena_reset();
}

void train_arena_end() {
  allocator().train_arena_end();
}

bool train_arena_active() {
  return allocator().train_arena_active();
}

size_t train_arena_high_water() {
  return allocator().train_arena_high_water();
}

bool train_arena_overflowed() {
  return allocator().train_arena_overflowed();
}

} // namespace mlx::core::rocm
