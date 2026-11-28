// Copyright 2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// New file for mlxcel (no upstream MLX counterpart)
// Added by mlxcel (lablup/mlxcel#3538).
//
// The rank of the calling thread in the launch grid, for kernels the NVRTC JIT
// compiles. It stands in for cooperative_groups.h, which MLX's JIT sources
// used only for this number: that toolkit header is not on the CUDA EULA's
// list of redistributable files, so a JIT source that includes it cannot be
// compiled from headers mlxcel is allowed to ship. This file is written from
// the launch-geometry builtins alone and includes nothing.
//
// The rank numbers blocks and the threads inside a block with x fastest, then
// y, then z, and puts whole blocks one after another:
//
//   block  = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x
//   thread = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x
//   rank   = block * (blockDim.x * blockDim.y * blockDim.z) + thread
//
// so every thread of a launch gets a distinct value in [0, threads launched).
// Kernels compiled ahead of time with nvcc (binary.cuh, reduce/*, qmv.cu, ...)
// keep cooperative_groups.h; they need the toolkit at build time only.
//
// Used by: the fused elementwise kernels compiled.cpp generates, gather.cuh,
// gather_axis.cuh, scatter.cuh, scatter_axis.cuh, slice_update.cuh, and every
// custom kernel through custom_kernel.cpp's default header.

#pragma once

namespace mlx::core::cu {

__device__ __forceinline__ unsigned long long grid_thread_rank() {
  using Rank = unsigned long long;
  const Rank block =
      (static_cast<Rank>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
      blockIdx.x;
  const Rank thread =
      (static_cast<Rank>(threadIdx.z) * blockDim.y + threadIdx.y) *
          blockDim.x +
      threadIdx.x;
  const Rank block_threads =
      static_cast<Rank>(blockDim.x) * blockDim.y * blockDim.z;
  return block * block_threads + thread;
}

} // namespace mlx::core::cu
