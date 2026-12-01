// Copyright © 2026 Apple Inc.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/cusolver_utils.cpp
// Modified by mlxcel: thread-local cuSOLVER handle destruction takes the
// capture lifetime lock exclusively, so a context synchronization cannot
// invalidate a stream capture on another thread (lablup/mlxcel#3574).
#include "mlx/backend/cuda/cusolver_utils.h"
#include "mlx/backend/gpu/device_info.h"

#include <fmt/format.h>

#include <mutex>

namespace mlx::core {

namespace {

auto& cusolver_handles_cache() {
  struct CusolverHandle {
    ~CusolverHandle() {
      if (handle) {
        // Not checked: runs at thread exit where a throw would terminate.
        // Destruction may synchronize the context and invalidate another
        // thread's stream capture (#3574).
        std::unique_lock lock(cu::capture_lifetime_mutex());
        cusolverDnDestroy(handle);
      }
    }
    cusolverDnHandle_t handle{nullptr};
  };
  static thread_local std::vector<CusolverHandle> cache(gpu::device_count());
  return cache;
}

} // namespace

cusolverDnHandle_t get_cusolver_handle(cu::Device& device) {
  auto& storage = cusolver_handles_cache().at(device.cuda_device());
  if (!storage.handle) {
    device.make_current();
    CHECK_CUSOLVER_ERROR(cusolverDnCreate(&storage.handle));
  }
  return storage.handle;
}

void init_cusolver_handles_cache() {
  cusolver_handles_cache();
}

void check_cusolver_error(const char* name, cusolverStatus_t err) {
  if (err != CUSOLVER_STATUS_SUCCESS) {
    throw std::runtime_error(
        fmt::format("{} failed with code: {}.", name, static_cast<int>(err)));
  }
}

} // namespace mlx::core
