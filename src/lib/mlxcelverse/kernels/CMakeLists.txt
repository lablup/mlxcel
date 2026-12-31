# Copyright 2025-2026 Lablup Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# mlxcel TurboQuant fused kernel launchers.
#
# Currently only Sparse-V SDPA on Metal. The kernels themselves are runtime-
# JIT-compiled via `mlx::core::fast::metal_kernel(...)`; this CMake target
# exists to keep the C++ launcher sources as a discrete library that the
# top-level mlxcel-core cxx-bridge build (build.rs) can list as an extra
# source via `cxx_build::bridge(..).file(...)`.
#
# IMPORTANT: This subdirectory is INFORMATIONAL only at the moment — the
# top-level `src/lib/mlxcelverse/CMakeLists.txt` does not yet add_subdirectory()
# this dir, because the cxx-build path in `mlxcel-core/build.rs` compiles the
# launcher .cpp files directly. The CMakeLists.txt below documents the build
# contract so MLX upstream-commit upgrades treat this directory as in-scope.
# See "Bumping the MLX upstream pin" in CONTRIBUTING.md.

cmake_minimum_required(VERSION 3.16)

project(mlxcel-turbo-kernels LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

# Header search paths — these are exported to consumers via target_include
# directories so a parent CMakeLists.txt can pick this up via
# add_subdirectory(kernels).
set(MLXCEL_TURBO_KERNEL_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/sparse_v_sdpa.h
    ${CMAKE_CURRENT_SOURCE_DIR}/turbo4_delegated_sdpa.h
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention.h
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_v2.h
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_hip.h
    ${CMAKE_CURRENT_SOURCE_DIR}/sampling.h
    ${CMAKE_CURRENT_SOURCE_DIR}/sampling_rejection.h
    ${CMAKE_CURRENT_SOURCE_DIR}/fused_norm.h
    ${CMAKE_CURRENT_SOURCE_DIR}/hyper_connection.h
    ${CMAKE_CURRENT_SOURCE_DIR}/fused_rope_append.h
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_inplace_write.h
    ${CMAKE_CURRENT_SOURCE_DIR}/gelu_tanh_f32.h
    ${CMAKE_CURRENT_SOURCE_DIR}/mla_absorbed_decode.h
    ${CMAKE_CURRENT_SOURCE_DIR}/inkling2_kernels.h)

set(MLXCEL_TURBO_KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/sparse_v_sdpa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/turbo4_delegated_sdpa.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/turbo_packed_attention.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_v2.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention_v2_merge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/sampling.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/sampling_rejection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fused_norm.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/hyper_connection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fused_rope_append.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kv_inplace_write.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/gelu_tanh_f32.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mla_absorbed_decode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/inkling2_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/inkling2_grouped_experts.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/row_invariant_matvec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/row_invariant_qmv.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/gemv_rows.cpp)

set(MLXCEL_TURBO_KERNEL_METAL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/sparse_v_sdpa.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/paged_attention.metal)

add_library(mlxcel-turbo-kernels STATIC
    ${MLXCEL_TURBO_KERNEL_SOURCES})

target_include_directories(mlxcel-turbo-kernels
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${mlx_SOURCE_DIR})

# Metal sources are compiled at runtime via mlx::core::fast::metal_kernel;
# the .metal file is kept as a reference and is not built by this CMake target.
# Link mlxcel-turbo-kernels against MLX so the metal_kernel JIT API is reachable.
if(TARGET mlx)
    target_link_libraries(mlxcel-turbo-kernels PUBLIC mlx)
endif()
