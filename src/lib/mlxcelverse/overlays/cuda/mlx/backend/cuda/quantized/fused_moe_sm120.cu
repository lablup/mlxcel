/***************************************************************************************************
 * Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// Modified from upstream CUTLASS v4.4.2 (https://github.com/NVIDIA/cutlass,
// da5e086dab31d63815acafdac9a9c5893b1c69e2)
// examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu
// and examples/75_blackwell_grouped_gemm/75_blackwell_grouped_gemm_block_scaled.cu.
// Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES; BSD-3-Clause.
// See the top-level NOTICE.
//
// [mlxcel] NVFP4 x NVFP4 grouped GEMM kernels for routed MoE experts on exact
// SM100a, SM103a, SM110a, SM120a and SM121a images. SM100/103/110 reuse one
// CUTLASS Sm100 grouped definition, while SM120/121 retain the original Sm120
// definition.
// Only the kernel type definitions and argument construction come from the
// example; its command line, random initialisation and host allocations are
// not used.
// The per-group arrays (problem shapes, operand pointers, strides, block
// scale layouts, alpha pointers) are built on the device by
// `moe_group_setup`, so no host read of the routing happens and the launch
// dimensions depend only on the number of groups and the SM count.
//
// Activation rows are laid out per expert at offsets that are multiples of
// 128, so every group's block scales start on a 128-row tile of the layout
// the block-scaled MMA reads. Rows past an expert's count up to its next
// offset are padding and hold whatever the allocator handed back: the GEMM's
// problem M stops at the count, so padding never reaches an output row. GEMM outputs are
// compact (sorted pair order, no padding).

#include "mlx/backend/cuda/quantized/fused_moe_sm120.h"

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/dtype_utils.h"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cutlass/cutlass.h>
#include <cutlass/float8.h>
#include <cutlass/float_subbyte.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

// CUTLASS support macros follow the nvcc version rather than the target list.
// The build therefore sets the two MLXCEL_MOE_*_TARGET definitions on this
// file only when the corresponding exact target is listed, and adds an `a`
// image for a plain target (src/lib/mlxcelverse/CMakeLists.txt).
#if defined(MLXCEL_MOE_SM100_TARGET) && \
    defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#define MLXCEL_MOE_SM100 1
#endif
#if defined(MLXCEL_MOE_SM12X_TARGET) &&      \
    (defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || \
     defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED))
#define MLXCEL_MOE_SM12X 1
#endif
#if defined(MLXCEL_MOE_SM100) || defined(MLXCEL_MOE_SM12X)
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/operations.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/kernel_hardware_info.h>
#endif

namespace mlx::core {

namespace cu {

namespace moe {

// add_kernel_node takes the address of each argument as void*, which a const
// lvalue cannot give. Taking the arguments by value hands it mutable copies.
template <typename F, typename... Params>
void launch_node(
    CommandEncoder& encoder, F* kernel, dim3 grid, dim3 block, Params... params) {
  encoder.add_kernel_node(kernel, grid, block, params...);
}

constexpr float kFp4Max = 6.0f;
constexpr float kFp8Max = 448.0f;
constexpr int kQuantThreads = 128;
constexpr int kSetupThreads = 128;
constexpr int kMaxGridY = 65535;

// Byte offset of block scale (row r, k-group c) in the 128 x 4 tiled layout
// with `kg4` (k groups rounded up to 4) columns: the layout cuBLASLt and the
// CUTLASS Sm1xx block-scaled MMA read, the one `mlxcel_nvfp4_quant_static`
// writes.
__device__ __forceinline__ int64_t tiled_scale_offset(int64_t r, int c, int kg4) {
  const int64_t word =
      ((r / 128) * (kg4 / 4) + c / 4) * 128 + (r % 32) * 4 + ((r / 32) % 4);
  return word * 4 + (c % 4);
}

// One 16-value group: block scale from the group amax and the static
// tensor scale, then four e2m1 pairs, round to nearest even. The same
// arithmetic as the static quantization of the dense W4A4 MLP.
__device__ __forceinline__ void quant_group16(
    const float (&v)[16],
    float scale_enc,
    uint8_t* q_out,
    uint8_t* s_out) {
  float bmax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    bmax = fmaxf(bmax, fabsf(v[j]));
  }
  const float scale_dec_b = fminf(bmax / kFp4Max * scale_enc, kFp8Max);
  const auto sc = cutlass::float_e4m3_t(scale_dec_b);
  const float scf = float(sc);
  const float enc = scf > 0.0f ? scale_enc / scf : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float2 f = make_float2(v[2 * j] * enc, v[2 * j + 1] * enc);
    q_out[j] = static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest));
  }
  *s_out = sc.storage;
}


// Pair p: token row pair_token[p] -> padded row pair_slot[p], quantized with
// the static activation scale. One thread per 16-value group.
template <typename T>
__global__ __launch_bounds__(kQuantThreads) void expand_quant(
    const T* __restrict__ x,
    int num_tokens,
    int k,
    const int32_t* __restrict__ pair_token,
    const int32_t* __restrict__ pair_slot,
    int num_pairs,
    int64_t rows_pad,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ xq,
    uint8_t* __restrict__ scales,
    int kg4) {
  const int kg = k / 16;
  const int c = blockIdx.x * kQuantThreads + threadIdx.x;
  if (c >= kg) {
    return;
  }
  // gridDim.y is capped at 65535, so pairs are strided over it.
  for (int64_t p = blockIdx.y; p < num_pairs; p += gridDim.y) {
    const int32_t src = pair_token[p];
    const int32_t slot = pair_slot[p];
    // A pair outside the buffers (a corrupt routing map) writes nothing.
    if (src < 0 || src >= num_tokens || slot < 0 || slot >= rows_pad) {
      continue;
    }
    const T* in = x + int64_t(src) * k + c * 16;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      v[j] = static_cast<float>(in[j]);
    }
    quant_group16(
        v,
        1.0f / *input_scale,
        xq + int64_t(slot) * (k / 2) + c * 8,
        scales + tiled_scale_offset(slot, c, kg4));
  }
}

// act(gate) * up rounded to T, as the unfused graph rounds it, then FP4 with
// the static down-projection input scale. Reads compact row p, writes padded
// row pair_slot[p]. kAct: 0 = gelu_tanh (Gemma), 1 = silu (SwiGLU).
template <typename T, int kAct>
__global__ __launch_bounds__(kQuantThreads) void act_quant(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    int n,
    const int32_t* __restrict__ pair_slot,
    int num_pairs,
    int64_t rows_pad,
    const float* __restrict__ input_scale,
    uint8_t* __restrict__ hq,
    uint8_t* __restrict__ scales,
    int kg4) {
  const int kg = n / 16;
  const int c = blockIdx.x * kQuantThreads + threadIdx.x;
  if (c >= kg) {
    return;
  }
  // gridDim.y is capped at 65535, so pairs are strided over it.
  for (int64_t p = blockIdx.y; p < num_pairs; p += gridDim.y) {
    const int32_t slot = pair_slot[p];
    if (slot < 0 || slot >= rows_pad) {
      continue;
    }
    const T* g = gate + p * n + c * 16;
    const T* u = up + p * n + c * 16;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float gf = static_cast<float>(g[j]);
      float a;
      if constexpr (kAct == 0) {
        const float inner =
            0.7978845608028654f * (gf + 0.044715f * gf * gf * gf);
        a = 0.5f * gf * (1.0f + tanhf(inner));
      } else {
        a = gf / (1.0f + expf(-gf));
      }
      v[j] = static_cast<float>(static_cast<T>(a * static_cast<float>(u[j])));
    }
    quant_group16(
        v,
        1.0f / *input_scale,
        hq + int64_t(slot) * (n / 2) + c * 8,
        scales + tiled_scale_offset(slot, c, kg4));
  }
}

// Expert weight block scales [E, N, K/16] into one tile set per expert, rows
// padded to 128 and k groups to 4, padding zero. Experts stay separate, so
// an N that is not a multiple of 128 (Gemma 4 26B A4B: I = 704) still
// starts every expert on a tile.
__global__ void tile_weight_scales(
    const uint8_t* __restrict__ src,
    int n,
    int kg,
    int npad,
    int kg4,
    uint8_t* __restrict__ dst) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const int64_t e = blockIdx.z;
  if (c >= kg4) {
    return;
  }
  const uint8_t v = (r < n && c < kg) ? src[(e * n + r) * kg + c] : 0;
  dst[e * int64_t(npad) * kg4 + tiled_scale_offset(r, c, kg4)] = v;
}

#if defined(MLXCEL_MOE_SM100) || defined(MLXCEL_MOE_SM12X)

using namespace cute;

using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using ElementInput = cutlass::float_e2m1_t;
using ElementA = cutlass::nv_float4_t<ElementInput>;
using LayoutATag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
using ElementB = cutlass::nv_float4_t<ElementInput>;
using LayoutBTag = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 32;
using ElementAccumulator = float;
using ElementCompute = float;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ClusterShape = cute::Shape<_1, _1, _1>;
using LayoutDTag = cutlass::layout::RowMajor;

// D = alpha[g] * acc, no source operand. bf16 output for gate/up, f32 for
// the down projection, whose rows are summed per token afterwards.
template <
    typename ElementD,
    typename ArchTag,
    typename ThreadBlockShape,
    typename EpilogueSchedule,
    typename MainloopSchedule>
struct GroupedGemmImpl {
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  using FusionOperation = cutlass::epilogue::fusion::
      LinearCombination<ElementD, ElementCompute, ElementD, ElementCompute>;
  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ThreadBlockShape,
          ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator,
          ElementAccumulator,
          ElementD,
          LayoutDTag*,
          AlignmentD,
          ElementD,
          LayoutDTag*,
          AlignmentD,
          EpilogueSchedule,
          FusionOperation>::CollectiveOp;
  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementA,
          LayoutATag*,
          AlignmentA,
          ElementB,
          LayoutBTag*,
          AlignmentB,
          ElementAccumulator,
          ThreadBlockShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          MainloopSchedule>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::
      GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
  using StrideA = typename Kernel::InternalStrideA;
  using StrideB = typename Kernel::InternalStrideB;
  using StrideD = typename Kernel::InternalStrideD;
  using LayoutSFA = typename Kernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB = typename Kernel::CollectiveMainloop::InternalLayoutSFB;
  using Sm1xxCfg = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;
};

#if defined(MLXCEL_MOE_SM100)
template <typename ElementD>
using GroupedGemmSm100 = GroupedGemmImpl<
    ElementD,
    cutlass::arch::Sm100,
    cute::Shape<_128, _128, _256>,
    cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100>;
#endif

#if defined(MLXCEL_MOE_SM12X)
template <typename ElementD, bool kPingpong>
using GroupedGemmSm120 = GroupedGemmImpl<
    ElementD,
    cutlass::arch::Sm120,
    cute::Shape<_128, _128, _128>,
    cutlass::epilogue::collective::EpilogueScheduleAuto,
    std::conditional_t<
        kPingpong,
        cutlass::gemm::KernelPtrArrayTmaWarpSpecializedPingpong,
        cutlass::gemm::collective::KernelScheduleAuto>>;
#endif

// Leading dimension of a packed operand whose second mode is contiguous
// (A row-major [M, K], B as [N, K], D row-major [M, N]).
template <class S>
__device__ __forceinline__ S packed_stride(S s, int cols) {
  using L = std::remove_reference_t<decltype(cute::get<0>(s))>;
  cute::get<0>(s) = static_cast<L>(cols);
  return s;
}

// Device-side group table. Group g is expert e = g % E of weight set g / E;
// every set reads expert e's padded activation rows and writes its own
// compact output.
template <class G>
struct GroupTable {
  typename G::UnderlyingProblemShape* shapes;
  const typename G::Kernel::ElementA** ptr_a;
  const typename G::Kernel::ElementB** ptr_b;
  const cutlass::float_ue4m3_t** ptr_sfa;
  const cutlass::float_ue4m3_t** ptr_sfb;
  typename G::Kernel::ElementD** ptr_d;
  typename G::StrideA* stride_a;
  typename G::StrideB* stride_b;
  typename G::StrideD* stride_d;
  typename G::LayoutSFA* layout_sfa;
  typename G::LayoutSFB* layout_sfb;
  const float** alpha;
};

constexpr int kMaxSets = 2;

struct GroupInputs {
  const uint8_t* aq;
  const uint8_t* sfa;
  const uint8_t* w[kMaxSets];
  const uint8_t* sfw[kMaxSets];
  const float* alpha[kMaxSets];
  void* d[kMaxSets];
  const int32_t* rows; // [E]
  const int32_t* row_off; // [E], multiples of 128
  const int32_t* out_off; // [E]
  int num_experts;
  int sets;
  int n;
  int k;
  int npad;
  int kg4;
  int d_itemsize;
  uint4* gemm_ws;
  int64_t gemm_ws_words;
};

template <class G>
struct TableLayout {
  int64_t shape, a, b, sfa, sfb, d, sa, sb, sd, lsfa, lsfb, alpha, bytes;
  explicit TableLayout(int groups) {
    int64_t at = 0;
    auto take = [&](int64_t each) {
      const int64_t here = at;
      at += (each * groups + 255) / 256 * 256;
      return here;
    };
    shape = take(sizeof(typename G::UnderlyingProblemShape));
    a = take(sizeof(void*));
    b = take(sizeof(void*));
    sfa = take(sizeof(void*));
    sfb = take(sizeof(void*));
    d = take(sizeof(void*));
    sa = take(sizeof(typename G::StrideA));
    sb = take(sizeof(typename G::StrideB));
    sd = take(sizeof(typename G::StrideD));
    lsfa = take(sizeof(typename G::LayoutSFA));
    lsfb = take(sizeof(typename G::LayoutSFB));
    alpha = take(sizeof(void*));
    bytes = at;
  }
  GroupTable<G> at(uint8_t* base) const {
    using K = typename G::Kernel;
    return GroupTable<G>{
        reinterpret_cast<typename G::UnderlyingProblemShape*>(base + shape),
        reinterpret_cast<const typename K::ElementA**>(base + a),
        reinterpret_cast<const typename K::ElementB**>(base + b),
        reinterpret_cast<const cutlass::float_ue4m3_t**>(base + sfa),
        reinterpret_cast<const cutlass::float_ue4m3_t**>(base + sfb),
        reinterpret_cast<typename K::ElementD**>(base + d),
        reinterpret_cast<typename G::StrideA*>(base + sa),
        reinterpret_cast<typename G::StrideB*>(base + sb),
        reinterpret_cast<typename G::StrideD*>(base + sd),
        reinterpret_cast<typename G::LayoutSFA*>(base + lsfa),
        reinterpret_cast<typename G::LayoutSFB*>(base + lsfb),
        reinterpret_cast<const float**>(base + alpha)};
  }
};

template <class G>
__global__ void moe_group_setup(GroupTable<G> t, GroupInputs in) {
  // The GEMM workspace is zeroed so its contents never depend on what the
  // allocator handed back.
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < in.gemm_ws_words;
       i += int64_t(gridDim.x) * blockDim.x) {
    in.gemm_ws[i] = make_uint4(0, 0, 0, 0);
  }
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= in.num_experts * in.sets) {
    return;
  }
  const int e = g % in.num_experts;
  const int set = g / in.num_experts;
  const int64_t off = in.row_off[e];
  const int64_t out = in.out_off[e];
  const int m = in.rows[e];
  const int n = in.n;
  const int k = in.k;
  t.shapes[g] = typename G::UnderlyingProblemShape{m, n, k};
  t.ptr_a[g] = reinterpret_cast<const typename G::Kernel::ElementA*>(
      in.aq + off * (k / 2));
  t.ptr_b[g] = reinterpret_cast<const typename G::Kernel::ElementB*>(
      in.w[set] + int64_t(e) * n * (k / 2));
  t.ptr_sfa[g] = reinterpret_cast<const cutlass::float_ue4m3_t*>(
      in.sfa + (off / 128) * int64_t(in.kg4) * 128);
  t.ptr_sfb[g] = reinterpret_cast<const cutlass::float_ue4m3_t*>(
      in.sfw[set] + int64_t(e) * in.npad * in.kg4);
  t.ptr_d[g] = reinterpret_cast<typename G::Kernel::ElementD*>(
      static_cast<uint8_t*>(in.d[set]) + out * n * in.d_itemsize);
  t.stride_a[g] = packed_stride(typename G::StrideA{}, k);
  t.stride_b[g] = packed_stride(typename G::StrideB{}, k);
  t.stride_d[g] = packed_stride(typename G::StrideD{}, n);
  t.layout_sfa[g] =
      G::Sm1xxCfg::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
  t.layout_sfb[g] =
      G::Sm1xxCfg::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
  t.alpha[g] = in.alpha[set] + e;
}

inline int sm_count(int device) {
  static const int n =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device);
  return n;
}

// 79d's argument construction with device-only problem shapes
// (`host_problem_shapes_available = false`) and one alpha per group.
template <class G>
typename G::Kernel::Arguments make_args(const GroupTable<G>& t, int groups, int device) {
  using Kernel = typename G::Kernel;
  typename Kernel::Arguments args;
  decltype(args.epilogue.thread) fusion{};
  fusion.alpha = 0.0f;
  fusion.alpha_ptr_array = t.alpha;
  fusion.dAlpha = {_0{}, _0{}, 1};
  fusion.beta = 0.0f;
  fusion.beta_ptr_array = nullptr;
  fusion.dBeta = {_0{}, _0{}, 0};
  cutlass::KernelHardwareInfo hw;
  hw.device_id = device;
  hw.sm_count = sm_count(device);
  typename Kernel::TileSchedulerArguments scheduler;
  args = typename Kernel::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {groups, t.shapes, nullptr},
      {t.ptr_a, t.stride_a, t.ptr_b, t.stride_b, t.ptr_sfa, t.layout_sfa,
       t.ptr_sfb, t.layout_sfb},
      {fusion, nullptr, t.stride_d, t.ptr_d, t.stride_d},
      hw,
      scheduler};
  return args;
}

template <class G>
int64_t workspace_bytes(int groups, int device) {
  const TableLayout<G> lay(groups);
  // Only sizes are read from a table at address zero.
  auto args = make_args<G>(lay.at(nullptr), groups, device);
  const int64_t ws = int64_t(G::Kernel::get_workspace_size(args));
  return lay.bytes + (ws + 255) / 256 * 256;
}

// `declare` registers every buffer the two nodes read and write. It runs
// before each node: the encoder consumes the declared buffers when a node is
// added, so a second node without its own declaration would get no graph
// edges at all (it could start before the table setup, and the nodes after
// it would wait on the setup node instead of the GEMM).
template <class G, class Declare>
bool grouped_gemm_launch(
    GroupInputs in, array& workspace, CommandEncoder& encoder, const Declare& declare) {
  using Kernel = typename G::Kernel;
  const int groups = in.num_experts * in.sets;
  const int device = encoder.device().cuda_device();
  const TableLayout<G> lay(groups);
  if (int64_t(workspace.nbytes()) < workspace_bytes<G>(groups, device)) {
    return false;
  }
  uint8_t* base = gpu_ptr<uint8_t>(workspace);
  const auto t = lay.at(base);
  auto args = make_args<G>(t, groups, device);
  if (!Kernel::can_implement(args)) {
    return false;
  }
  const int64_t ws_bytes = int64_t(Kernel::get_workspace_size(args));
  in.gemm_ws = reinterpret_cast<uint4*>(base + lay.bytes);
  in.gemm_ws_words = (ws_bytes + 15) / 16;
  const int setup_blocks = int(std::max<int64_t>(
      (groups + kSetupThreads - 1) / kSetupThreads,
      std::min<int64_t>((in.gemm_ws_words + kSetupThreads - 1) / kSetupThreads, 1024)));
  declare();
  cu::moe::launch_node(
      encoder,
      moe_group_setup<G>, dim3(setup_blocks), dim3(kSetupThreads), t, in);

  auto params = Kernel::to_underlying_arguments(args, base + lay.bytes);
  const dim3 grid = Kernel::get_grid_shape(params);
  const dim3 block = Kernel::get_block_shape();
  constexpr int smem = Kernel::SharedStorageSize;
  auto kernel = cutlass::device_kernel<Kernel>;
  static bool attr_set = [&] {
    CHECK_CUDA_ERROR(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr_set;
  // The GEMM reads the table the setup node wrote into `workspace`;
  // declaring `workspace` again orders it after that node.
  declare();
  encoder.add_kernel_node_ex(kernel, grid, block, dim3{1, 1, 1}, uint32_t(smem), params);
  return true;
}

#endif // MLXCEL_MOE_SM100 || MLXCEL_MOE_SM12X

} // namespace moe

} // namespace cu

bool mlxcel_moe_sm1xx_compiled() {
#if defined(MLXCEL_MOE_SM100) || defined(MLXCEL_MOE_SM12X)
  return true;
#else
  return false;
#endif
}

int64_t mlxcel_moe_padded_rows_bound(int64_t P, int E) {
  if (P <= 0 || E <= 0) {
    return 0;
  }
  const int64_t pad = kMoeRowPad - 1;
  const int64_t rows = P + pad * std::min<int64_t>(P, E);
  return (rows + pad) / kMoeRowPad * kMoeRowPad;
}

int64_t mlxcel_moe_sm1xx_sf_bytes(int64_t rows, int Kdim) {
  if (rows <= 0 || Kdim <= 0) {
    return 0;
  }
  const int64_t tiles = (rows + kMoeRowPad - 1) / kMoeRowPad;
  const int64_t k_groups4 = (int64_t(Kdim) / 16 + 3) / 4 * 4;
  return tiles * kMoeRowPad * k_groups4;
}

int64_t mlxcel_moe_sm1xx_gemm_workspace_bytes(
    int groups,
    cu::CommandEncoder& encoder) {
#if defined(MLXCEL_MOE_SM100) || defined(MLXCEL_MOE_SM12X)
  if (groups < 1) {
    return 0;
  }
  const int device = encoder.device().cuda_device();
  const int major = encoder.device().compute_capability_major();
  using namespace cu::moe;
#if defined(MLXCEL_MOE_SM100)
  if (major == 10 || major == 11) {
    return std::max(
        workspace_bytes<GroupedGemmSm100<cutlass::bfloat16_t>>(groups, device),
        workspace_bytes<GroupedGemmSm100<float>>(groups, device));
  }
#endif
#if defined(MLXCEL_MOE_SM12X)
  if (major == 12) {
    // The largest of the instances, so either tactic and output type fits.
    return std::max(
        {workspace_bytes<GroupedGemmSm120<cutlass::bfloat16_t, false>>(groups, device),
         workspace_bytes<GroupedGemmSm120<cutlass::bfloat16_t, true>>(groups, device),
         workspace_bytes<GroupedGemmSm120<float, false>>(groups, device),
         workspace_bytes<GroupedGemmSm120<float, true>>(groups, device)});
  }
#endif
  return 0;
#else
  (void)groups;
  (void)encoder;
  return 0;
#endif
}

int mlxcel_moe_sm1xx_num_tactics(int cc_major) {
#if defined(MLXCEL_MOE_SM100)
  if (cc_major == 10 || cc_major == 11) {
    return 1;
  }
#endif
#if defined(MLXCEL_MOE_SM12X)
  if (cc_major == 12) {
    return 2; // 0: cooperative, 1: pingpong
  }
#endif
  (void)cc_major;
  return 0;
}

array mlxcel_moe_sm1xx_tile_weight_sf(
    const array& scales,
    cu::CommandEncoder& encoder,
    const Stream&) {
  if (scales.ndim() != 3 || scales.dtype() != uint8) {
    throw std::invalid_argument(
        "[mlxcel_moe_sm1xx_tile_weight_sf] expects uint8 [E, N, K/16]");
  }
  const int e = scales.shape(0);
  const int n = scales.shape(1);
  const int kg = scales.shape(2);
  const int npad = (n + 127) / 128 * 128;
  const int kg4 = (kg + 3) / 4 * 4;
  const int64_t bytes = int64_t(e) * npad * kg4;
  array tiled(cu::malloc_async(bytes, encoder), {int(bytes)}, uint8);
  encoder.set_input_array(scales);
  encoder.set_output_array(tiled);
  cu::moe::launch_node(
      encoder,
      cu::moe::tile_weight_scales,
      dim3((kg4 + 31) / 32, npad, e),
      dim3(32),
      gpu_ptr<uint8_t>(scales),
      n,
      kg,
      npad,
      kg4,
      gpu_ptr<uint8_t>(tiled));
  return tiled;
}

bool mlxcel_moe_sm1xx_expand_quant(
    const array& x,
    const array& pair_token,
    const array& pair_slot,
    const array& input_scale,
    array& aq,
    array& aq_sf,
    int T,
    int P,
    int64_t P_pad,
    int H,
    cu::CommandEncoder& encoder) {
  if ((x.dtype() != bfloat16 && x.dtype() != float16) || T < 1 || P < 1 ||
      H % 64 != 0 || int64_t(x.size()) != int64_t(T) * H ||
      int64_t(pair_token.size()) != P || int64_t(pair_slot.size()) != P ||
      pair_token.dtype() != int32 || pair_slot.dtype() != int32 ||
      P_pad < P || P_pad % kMoeRowPad != 0 || P_pad > INT32_MAX ||
      int64_t(aq.nbytes()) != P_pad * (H / 2) ||
      int64_t(aq_sf.nbytes()) != mlxcel_moe_sm1xx_sf_bytes(P_pad, H) ||
      input_scale.dtype() != float32 || input_scale.size() != 1) {
    return false;
  }
  const int kg4 = (H / 16 + 3) / 4 * 4;
  encoder.set_input_array(x);
  encoder.set_input_array(pair_token);
  encoder.set_input_array(pair_slot);
  encoder.set_input_array(input_scale);
  encoder.set_output_array(aq);
  encoder.set_output_array(aq_sf);
  dispatch_float_types(x.dtype(), "mlxcel_moe_sm1xx_expand_quant", [&](auto type_tag) {
    using T_ = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T_, __nv_bfloat16> || std::is_same_v<T_, __half>) {
      cu::moe::launch_node(
      encoder,
          cu::moe::expand_quant<T_>,
          dim3((H / 16 + cu::moe::kQuantThreads - 1) / cu::moe::kQuantThreads,
               uint32_t(std::min(P, cu::moe::kMaxGridY))),
          dim3(cu::moe::kQuantThreads),
          gpu_ptr<T_>(x),
          T,
          H,
          gpu_ptr<int32_t>(pair_token),
          gpu_ptr<int32_t>(pair_slot),
          P,
          P_pad,
          gpu_ptr<float>(input_scale),
          gpu_ptr<uint8_t>(aq),
          gpu_ptr<uint8_t>(aq_sf),
          kg4);
    }
  });
  return true;
}

bool mlxcel_moe_sm1xx_act_quant(
    const array& gate,
    const array& up,
    const array& pair_slot,
    const array& input_scale,
    int activation,
    array& hq,
    array& hq_sf,
    int P,
    int64_t P_pad,
    int I,
    cu::CommandEncoder& encoder) {
  if ((gate.dtype() != bfloat16 && gate.dtype() != float16) ||
      up.dtype() != gate.dtype() || P < 1 || I % 64 != 0 ||
      int64_t(gate.size()) != int64_t(P) * I || int64_t(up.size()) != int64_t(P) * I ||
      int64_t(pair_slot.size()) != P || pair_slot.dtype() != int32 ||
      P_pad < P || P_pad % kMoeRowPad != 0 || P_pad > INT32_MAX ||
      int64_t(hq.nbytes()) != P_pad * (I / 2) ||
      int64_t(hq_sf.nbytes()) != mlxcel_moe_sm1xx_sf_bytes(P_pad, I) ||
      input_scale.dtype() != float32 || input_scale.size() != 1 ||
      (activation != kMoeGeGluTanh && activation != kMoeSwiGlu)) {
    return false;
  }
  const int kg4 = (I / 16 + 3) / 4 * 4;
  encoder.set_input_array(gate);
  encoder.set_input_array(up);
  encoder.set_input_array(pair_slot);
  encoder.set_input_array(input_scale);
  encoder.set_output_array(hq);
  encoder.set_output_array(hq_sf);
  dispatch_float_types(gate.dtype(), "mlxcel_moe_sm1xx_act_quant", [&](auto type_tag) {
    using T_ = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (std::is_same_v<T_, __nv_bfloat16> || std::is_same_v<T_, __half>) {
      auto launch = [&](auto kernel) {
        cu::moe::launch_node(
      encoder,
            kernel,
            dim3((I / 16 + cu::moe::kQuantThreads - 1) / cu::moe::kQuantThreads,
                 uint32_t(std::min(P, cu::moe::kMaxGridY))),
            dim3(cu::moe::kQuantThreads),
            gpu_ptr<T_>(gate),
            gpu_ptr<T_>(up),
            I,
            gpu_ptr<int32_t>(pair_slot),
            P,
            P_pad,
            gpu_ptr<float>(input_scale),
            gpu_ptr<uint8_t>(hq),
            gpu_ptr<uint8_t>(hq_sf),
            kg4);
      };
      if (activation == kMoeSwiGlu) {
        launch(cu::moe::act_quant<T_, 1>);
      } else {
        launch(cu::moe::act_quant<T_, 0>);
      }
    }
  });
  return true;
}

bool mlxcel_moe_sm1xx_grouped_gemm(
    const array& aq,
    const array& aq_sf,
    const array& grp_rows,
    const array& grp_row_off,
    const array& grp_out_off,
    const MoeWeightSet* sets,
    int n_sets,
    int E,
    int N,
    int Kdim,
    Dtype out_dtype,
    int tactic,
    array& workspace,
    cu::CommandEncoder& encoder) {
#if defined(MLXCEL_MOE_SM100) || defined(MLXCEL_MOE_SM12X)
  const int cc_major = encoder.device().compute_capability_major();
  if (sets == nullptr || n_sets < 1 || n_sets > cu::moe::kMaxSets || E < 1 ||
      E > 1024 || N < 1 || N % 8 != 0 || Kdim % 64 != 0 ||
      (out_dtype != bfloat16 && out_dtype != float32) || tactic < 0 ||
      tactic >= mlxcel_moe_sm1xx_num_tactics(cc_major) ||
      int64_t(grp_rows.size()) != E || int64_t(grp_row_off.size()) != E ||
      int64_t(grp_out_off.size()) != E || grp_rows.dtype() != int32 ||
      grp_row_off.dtype() != int32 || grp_out_off.dtype() != int32 ||
      int64_t(aq.nbytes()) % (Kdim / 2) != 0) {
    return false;
  }
  for (int i = 0; i < n_sets; ++i) {
    const MoeWeightSet& s = sets[i];
    if (!s.w || !s.w_sf_tiled || !s.alpha || !s.out || s.w->ndim() != 3 ||
        s.w->shape(0) != E || s.w->shape(1) != N || int64_t(s.w->shape(2)) * 8 != Kdim ||
        int64_t(s.w_sf_tiled->nbytes()) !=
            int64_t(E) * ((N + 127) / 128 * 128) * ((Kdim / 16 + 3) / 4 * 4) ||
        s.alpha->dtype() != float32 || int64_t(s.alpha->size()) != E ||
        s.out->dtype() != out_dtype || s.out->shape(-1) != N) {
      return false;
    }
  }
  cu::moe::GroupInputs in{};
  in.aq = gpu_ptr<uint8_t>(aq);
  in.sfa = gpu_ptr<uint8_t>(aq_sf);
  for (int i = 0; i < n_sets; ++i) {
    in.w[i] = gpu_ptr<uint8_t>(*sets[i].w);
    in.sfw[i] = gpu_ptr<uint8_t>(*sets[i].w_sf_tiled);
    in.alpha[i] = gpu_ptr<float>(*sets[i].alpha);
    in.d[i] = gpu_ptr<void>(*sets[i].out);
  }
  in.rows = gpu_ptr<int32_t>(grp_rows);
  in.row_off = gpu_ptr<int32_t>(grp_row_off);
  in.out_off = gpu_ptr<int32_t>(grp_out_off);
  in.num_experts = E;
  in.sets = n_sets;
  in.n = N;
  in.k = Kdim;
  in.npad = (N + 127) / 128 * 128;
  in.kg4 = (Kdim / 16 + 3) / 4 * 4;
  in.d_itemsize = int(size_of(out_dtype));
  auto declare = [&] {
    for (const array* a : {&aq, &aq_sf, &grp_rows, &grp_row_off, &grp_out_off}) {
      encoder.set_input_array(*a);
    }
    for (int i = 0; i < n_sets; ++i) {
      encoder.set_input_array(*sets[i].w);
      encoder.set_input_array(*sets[i].w_sf_tiled);
      encoder.set_input_array(*sets[i].alpha);
    }
    encoder.set_output_array(workspace);
    for (int i = 0; i < n_sets; ++i) {
      encoder.set_output_array(*sets[i].out);
    }
  };
  if (cc_major == 10 || cc_major == 11) {
#if defined(MLXCEL_MOE_SM100)
    return out_dtype == bfloat16
        ? cu::moe::grouped_gemm_launch<
              cu::moe::GroupedGemmSm100<cutlass::bfloat16_t>>(
              in, workspace, encoder, declare)
        : cu::moe::grouped_gemm_launch<cu::moe::GroupedGemmSm100<float>>(
              in, workspace, encoder, declare);
#else
    return false;
#endif
  }
#if defined(MLXCEL_MOE_SM12X)
  const bool pingpong = tactic == 1;
  if (out_dtype == bfloat16) {
    return pingpong
        ? cu::moe::grouped_gemm_launch<
              cu::moe::GroupedGemmSm120<cutlass::bfloat16_t, true>>(
              in, workspace, encoder, declare)
        : cu::moe::grouped_gemm_launch<
              cu::moe::GroupedGemmSm120<cutlass::bfloat16_t, false>>(
              in, workspace, encoder, declare);
  }
  return pingpong
      ? cu::moe::grouped_gemm_launch<cu::moe::GroupedGemmSm120<float, true>>(
            in, workspace, encoder, declare)
      : cu::moe::grouped_gemm_launch<cu::moe::GroupedGemmSm120<float, false>>(
            in, workspace, encoder, declare);
#else
  return false;
#endif
#else
  (void)aq, (void)aq_sf, (void)grp_rows, (void)grp_row_off, (void)grp_out_off;
  (void)sets, (void)n_sets, (void)E, (void)N, (void)Kdim, (void)out_dtype;
  (void)tactic, (void)workspace, (void)encoder;
  return false;
#endif
}

} // namespace mlx::core
