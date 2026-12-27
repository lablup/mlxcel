// Copyright © 2025 Apple Inc.

#include "mlx/backend/rocm/rocm.h"
#include "mlx/fast.h"

#include <stdexcept>
#include <vector>

namespace mlx::core {

namespace rocm {

bool is_available() {
  return false;
}

int device_warp_size() {
  return 0;
}

bool supports_kernel_block(int, int) {
  return false;
}

bool train_arena_begin(size_t) {
  return false;
}
void train_arena_reset() {}
void train_arena_end() {}
bool train_arena_active() {
  return false;
}
size_t train_arena_high_water() {
  return 0;
}
bool train_arena_overflowed() {
  return false;
}

array moe_swiglu_sorted(
    const array&,
    const array&,
    const array&,
    const array&,
    const array&,
    StreamOrDevice) {
  throw std::runtime_error("moe_swiglu_sorted requires ROCm");
}

std::vector<array> moe_swiglu_sorted_vjp(
    const array&,
    const array&,
    const array&,
    const array&,
    const array&,
    const array&,
    StreamOrDevice) {
  throw std::runtime_error("moe_swiglu_sorted_vjp requires ROCm");
}

uint64_t qmm_tactic_caps() {
  return 0;
}

bool qmm_tactic_set(int, int, int, int, int) {
  return false;
}

bool quantized_matmul_runs_dequant_gemm(
    int,
    int,
    int,
    int,
    Dtype,
    Dtype,
    std::optional<Dtype>,
    int,
    int) {
  return false;
}

DequantCacheStats dequant_cache_stats() {
  return DequantCacheStats{};
}

HostShadowStats host_shadow_stats() {
  return HostShadowStats{};
}

HipblasltHandleStats hipblaslt_handle_stats() {
  return HipblasltHandleStats{};
}

HipblasltCacheStats hipblaslt_cache_stats() {
  return HipblasltCacheStats{};
}

std::vector<uint16_t> hipblaslt_guarded_gemm_for_test(
    int,
    int,
    int,
    bool,
    const std::vector<uint16_t>&,
    const std::vector<uint16_t>&,
    size_t,
    bool) {
  throw std::runtime_error("guarded GEMM: built without ROCm");
}

EncoderStats encoder_stats() {
  return EncoderStats{};
}

void adopt_thread_stream(Stream) {}

const void* host_read_ptr(const array& a) {
  return a.data<void>();
}

} // namespace rocm

namespace fast {

CustomKernelFunction hip_kernel(
    const std::string&,
    const std::vector<std::string>&,
    const std::vector<std::string>&,
    const std::string&,
    const std::string&,
    bool,
    int,
    std::vector<std::pair<int, int>>) {
  throw std::runtime_error("[hip_kernel] No ROCm back-end.");
}

} // namespace fast

} // namespace mlx::core
