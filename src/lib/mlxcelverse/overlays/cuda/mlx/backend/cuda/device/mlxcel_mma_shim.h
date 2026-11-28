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
// What the NVRTC JIT sees when a kernel source includes <mma.h>, the CUDA
// toolkit's warp matrix multiply-accumulate (WMMA) header. jit_module.cpp
// hands this text to NVRTC under that name, as it does for
// mlxcel_cuda_runtime_shim.h, so the toolkit's mma.h, which is not on the CUDA
// EULA's list of redistributable files, is never opened.
//
// The bundled CUTLASS includes <mma.h> from cutlass/arch/wmma.h,
// cutlass/arch/mma_sm75.h and cutlass/functional.h on every target from
// compute capability 7.0, and qmm_sm90.cuh reaches those. CUTLASS only names
// the WMMA types there, in code the mlxcel and MLX kernels never run: they
// multiply through CuTe and the mma/wgmma instruction wrappers, not through
// the WMMA API. So this file declares the names CUTLASS spells, written from
// those uses and the public WMMA interface, and defines nothing:
//
// - the fragment class template and the tag types are incomplete, so a kernel
//   that tried to hold a WMMA fragment would not compile;
// - mma_sync and bmma_sync are declared and never defined. CUTLASS calls
//   bmma_sync from one inline function that is not a template
//   (cutlass/arch/mma_sm75.h, the 1-bit XOR-popcount Mma), so the name has to
//   resolve for the header to compile; a kernel that really called either
//   would leave an undefined function in its module, which the CUDA driver
//   refuses to load.
//
// A kernel that starts to need WMMA therefore fails when it is compiled or
// loaded, with an error naming one of these, and never runs with a wrong
// result. The instantiation roots in scripts/ci/check_nvrtc_headers.py
// compile the qmm kernels against this file.

#pragma once

namespace nvcuda {
namespace wmma {

struct row_major;
struct col_major;
struct matrix_a;
struct matrix_b;
struct accumulator;

enum layout_t { mem_row_major, mem_col_major };

template <typename Use, int m, int n, int k, typename T, typename Layout = void>
class fragment;

template <typename... Args>
__device__ void mma_sync(Args&&...);
template <typename... Args>
__device__ void bmma_sync(Args&&...);

namespace precision {
struct tf32;
} // namespace precision

namespace experimental {
namespace precision {
struct u4;
struct s4;
struct b1;
} // namespace precision
enum bmmaBitOp { bmmaBitOpXOR = 1 };
enum bmmaAccumulateOp { bmmaAccumulateOpPOPC = 1 };
} // namespace experimental

} // namespace wmma
} // namespace nvcuda
