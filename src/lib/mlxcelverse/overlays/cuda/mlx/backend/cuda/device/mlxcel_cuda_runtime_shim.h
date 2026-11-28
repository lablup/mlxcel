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
// What the NVRTC JIT sees when a kernel source includes <cuda_runtime.h>.
// jit_module.cpp hands this text to NVRTC under that name, and NVRTC resolves
// an include against the names it was handed before it searches the include
// path, so the toolkit's own cuda_runtime.h is never opened. The file keeps
// this distinct name on disk so that no host or nvcc compile can pick it up
// in place of the real header.
//
// The only JIT source that asks for cuda_runtime.h is the bundled CUTLASS
// (cutlass/functional.h, reached from cute_dequant.cuh and the qmm kernels),
// and it uses nothing from it: NVRTC declares the device runtime itself. The
// toolkit header is not on the CUDA EULA's list of redistributable files, and
// with this stand-in a deployment needs only the listed ones.
//
// MLX's device code branches on CUDART_VERSION (cast_op.cuh, utils.cuh), and
// an undefined macro would silently read as 0 there. NVRTC predefines it;
// should a version not, cuda_runtime_api.h, which is redistributable, does.

#pragma once

#if !defined(CUDART_VERSION)
#include <cuda_runtime_api.h>
#endif

#if !defined(CUDART_VERSION)
#error "CUDART_VERSION is not defined: neither NVRTC nor cuda_runtime_api.h provided it"
#endif
