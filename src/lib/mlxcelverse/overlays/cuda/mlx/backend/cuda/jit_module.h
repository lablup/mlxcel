// Copyright © 2025-2026 Apple Inc.
//
// Modified by mlxcel (lablup/mlxcel#1566): serialize the per-kernel lazy
// configuration in JitModule::get_kernel_and_dims.
//
// Modified by mlxcel (lablup/mlxcel#2833): a trailing DiskCache parameter on
// JitModule and get_jit_module lets one module skip the PTX disk cache (see
// jit_module.cpp).
//
// Modified from upstream MLX de54280a69d82dbdb0e7394b696773e7961317cc mlx/backend/cuda/jit_module.h
//
// Upstream stores each kernel as (CUfunction, configured_flag, max_block_dim)
// and fills the last two on first use with no lock, while publishing the flag
// *before* the dimension. A second thread that observes the flag already set
// skips the block and reads max_block_dim while it is still zero, which reaches
// get_launch_args as max_block_dim = 0 and divides by zero in the grid
// computation. The kernels_ map itself is safe: it is filled once in the
// constructor under the write lock in get_jit_module and never restructured.
// Only the two mapped fields race, so a per-module mutex around the lazy
// initialization is sufficient. Everything else is upstream verbatim.

#pragma once

#include "mlx/array.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/device/config.h"

#include <deque>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>

#include <cuda.h>
#include <fmt/format.h>

namespace mlx::core::cu {

class Device;

using KernelBuilderResult = std::tuple<
    /* precompiled */ bool,
    /* source code */ std::string,
    /* kernel names */ std::vector<std::string>>;
using KernelBuilder = std::function<KernelBuilderResult()>;

struct KernelArgs {
  void** args() {
    return args_.data();
  }

  void append(const array& a) {
    append(reinterpret_cast<CUdeviceptr>(gpu_ptr<void>(a)));
  }

  template <typename T>
  void append(T val) {
    storage_.emplace_back(val);
    append_ptr(&storage_.back());
  }

  template <typename T>
  void append(SmallVector<T> vec) {
    storage_.emplace_back(std::move(vec));
    append_ptr(std::get<SmallVector<T>>(storage_.back()).data());
  }

  template <typename T>
  void append(const std::vector<T>& vec) {
    append(SmallVector<T>(vec.begin(), vec.end()));
  }

  // Make sure the arg is copied to an array with size of NDIM.
  template <size_t NDIM = MAX_NDIM, typename T>
  void append_ndim(SmallVector<T> vec) {
    if (vec.size() > NDIM) {
      throw std::runtime_error(
          fmt::format("ndim can not be larger than {}.", NDIM));
    }
    vec.resize(NDIM);
    append(std::move(vec));
  }

  void append_ptr(const void* v) {
    args_.push_back(const_cast<void*>(v));
  }

 private:
  std::vector<void*> args_;

  // The cuGraphAddKernelNode API requires passing pointers to arguments so
  // store temporary values until the node is created.
  using Arg = std::variant<
      std::monostate,
      CUdeviceptr,
      bool,
      int32_t,
      uint32_t,
      int64_t,
      float,
      SmallVector<const void*>,
      SmallVector<int32_t>,
      SmallVector<int64_t>>;
  std::deque<Arg> storage_;
};

// [mlxcel #2833] Whether a module goes through the PTX disk cache. Use is the
// default and what every MLX caller gets. Bypass neither reads nor writes the
// cache for the module; it is meant for a precompiled payload the caller has
// already validated, where a cache hit would load bytes nobody compared to
// that payload. This is separate from upstream's `use_disk_cache` flag, which
// this overlay ignores since #2492 (every module is cached) and keeps only for
// signature parity with upstream.
enum class DiskCache { Use, Bypass };

class JitModule {
 public:
  JitModule(
      Device& device,
      const std::string& module_name,
      const KernelBuilder& builder,
      bool use_disk_cache,
      DiskCache disk_cache = DiskCache::Use);

  JitModule(const JitModule&) = delete;
  JitModule& operator=(const JitModule&) = delete;

  CUfunction get_kernel(
      const std::string& kernel_name,
      std::function<void(CUfunction)> configure_kernel = nullptr);
  std::pair<CUfunction, uint32_t> get_kernel_and_dims(
      const std::string& kernel_name,
      std::function<void(CUfunction)> configure_kernel = nullptr);

 private:
  bool load(
      const std::string& module_name,
      const std::string& ptx,
      const std::vector<std::pair<std::string, std::string>>& ptx_kernels,
      bool from_cache);
  CudaHandle<CUmodule, cuModuleUnload> module_;
  std::unordered_map<std::string, std::tuple<CUfunction, bool, uint32_t>>
      kernels_;
  // [mlxcel #1566] Guards the lazy (configured_flag, max_block_dim) fill in
  // get_kernel_and_dims. Held only around that initialization, which happens
  // once per kernel; steady-state launches take an uncontended lock.
  std::mutex kernels_mtx_;
};

std::string jit_cache_signature(Device& device);

JitModule& get_jit_module(
    Device& device,
    const std::string& name,
    const KernelBuilder& builder,
    // Upstream's flag; ignored by this overlay since #2492 (see DiskCache).
    bool use_disk_cache = true,
    DiskCache disk_cache = DiskCache::Use);

} // namespace mlx::core::cu
