// Copyright © 2025 Apple Inc.
// Modified from upstream MLX 5a48f9cc2631804ea985c4289e34f0b1e4f66c60 mlx/backend/cuda/utils.cpp
// Modified by mlxcel: allocate_workspace keeps the byte count in size_t.
// Upstream rounded it into an `int`, so a workspace of 2 GiB or more wrapped
// negative, was sign-extended, and asked cudaMallocAsync for almost 2^64 bytes
// ("out of memory" with the device nearly empty, lablup/mlxcel#4173).

#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/dtype_utils.h"

#include <fmt/format.h>
#include <cuda/cmath>
#include <vector>

namespace mlx::core {

void check_cuda_error(const char* name, cudaError_t err) {
  if (err != cudaSuccess) {
    // Clear the error so it does not resurface in later checks.
    cudaGetLastError();
    throw std::runtime_error(
        fmt::format("{} failed: {}", name, cudaGetErrorString(err)));
  }
}

void check_cuda_error(const char* name, CUresult err) {
  if (err != CUDA_SUCCESS) {
    const char* err_str = "Unknown error";
    cuGetErrorString(err, &err_str);
    throw std::runtime_error(fmt::format("{} failed: {}", name, err_str));
  }
}

const char* dtype_to_cuda_type(const Dtype& dtype) {
  switch (dtype) {
    case bool_:
      return "bool";
    case int8:
      return "int8_t";
    case int16:
      return "int16_t";
    case int32:
      return "int32_t";
    case int64:
      return "int64_t";
    case uint8:
      return "uint8_t";
    case uint16:
      return "uint16_t";
    case uint32:
      return "uint32_t";
    case uint64:
      return "uint64_t";
    case float16:
      return "__half";
    case bfloat16:
      return "__nv_bfloat16";
    case float32:
      return "float";
    case float64:
      return "double";
    case complex64:
      return "mlx::core::cu::complex64_t";
    default:
      return "unknown";
  }
}

CudaGraph::CudaGraph(cu::Device& device) {
  device.make_current();
  CHECK_CUDA_ERROR(cudaGraphCreate(&handle_, 0));
}

void CudaGraph::end_capture(cudaStream_t stream) {
  CHECK_CUDA_ERROR(cudaStreamEndCapture(stream, &handle_));
}

void CudaGraphExec::instantiate(cudaGraph_t graph) {
  assert(handle_ == nullptr);
  CHECK_CUDA_ERROR(cudaGraphInstantiate(&handle_, graph, nullptr, nullptr, 0));
}

CudaStream::CudaStream(cu::Device& device) {
  device.make_current();
  CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&handle_, cudaStreamNonBlocking));
}

void* allocate_workspace(cu::CommandEncoder& encoder, size_t workspace_size) {
  if (workspace_size == 0) {
    return nullptr;
  }

  // Workspace allocation should not be captured.
#ifndef NDEBUG
  cudaStreamCaptureStatus status;
  CHECK_CUDA_ERROR(cudaStreamIsCapturing(encoder.stream(), &status));
  assert(status == cudaStreamCaptureStatusNone);
#endif

  // Ensure workspace is 256-byte aligned.
  constexpr size_t alignment = 256;
  size_t blocks = cuda::ceil_div(workspace_size, alignment);
  // An array dim is an int, so the byte count is split over two dims.
  array workspace(
      cu::malloc_async(blocks * alignment, encoder),
      {static_cast<int>(blocks), static_cast<int>(alignment)},
      int8);
  encoder.add_temporary(workspace);
  return gpu_ptr<void>(workspace);
}

} // namespace mlx::core
