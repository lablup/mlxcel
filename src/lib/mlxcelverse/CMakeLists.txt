cmake_minimum_required(VERSION 3.16)

project(mlxcelverse LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)

# ----------------------------- Fetch MLX C++ -----------------------------

include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

set(MLX_BUILD_TESTS OFF)
set(MLX_BUILD_EXAMPLES OFF)
set(MLX_BUILD_BENCHMARKS OFF)
set(MLX_BUILD_PYTHON_BINDINGS OFF)

function(mlx_apply_source_overlays mlx_source_dir)
  # Metal patches: command-buffer budget, kernel utils (SIMD group matrix)
  # and the qmv-wide off-switch.
  #
  # The compiled.cpp overlay (an input cast for mixed-dtype fused kernels) was
  # retired in #2333: at this pin MLX ops promote their own inputs, so
  # upstream emission is correct, and the cast broke comparisons (#1792) and
  # `Imag` of complex64.
  # The SDPA / steel-attention overlays (scaled_dot_product_attention.cpp,
  # scaled_dot_product_attention.metal, steel_attention.metal,
  # steel_attention_nax.metal) were dropped when the MLX pin moved to
  # v0.31.2 — that release already carries the NAX fixes we had been
  # carrying locally (`#3361 int16 overflow in SDPA NAX mask indexing`,
  # `#3422 Speed up NAX split-K`, `#3419 Segmented mm nax kernel`). Removing
  # the patches keeps our build binary-equivalent to the upstream Python
  # wheel and simplifies future upstream syncs.
  # The steel/gemm/mma.h overlay (issue #217: upstream safe-load fix
  # cherry-pick, PRs #3560/#3565) was retired when the pin moved to
  # 2026-06-11 upstream main, which carries the fix natively (issue #222).
  # quantized.cpp retains the MLXCEL_QMV_WIDE off-switch (#1187), its
  # diagnostic `force` value (affine qmv_wide below generation 15), and the
  # broadcast gathered-row count (#1599) in GatherQMM/GatherQQMM. The switch
  # also gates upstream's `use_qmv_mma`, which since ml-explore/mlx#4787 takes
  # affine 3- to 16-row products on generation 15 and later; without that, the
  # speculative exactness gate's retry could no longer restore byte-equality
  # between a verify block and the single-token chain. Refresh wholesale on a
  # bump and re-apply only those documented local changes.
  # Upstream #4594 supplies the Xcode 27 cooperative-tensor workaround;
  # no gated_delta_update_nax.h overlay is needed at this pin.
  # Upstream #4514 also supplies nonthrowing CUDA handle teardown, so the
  # cuda_utils.h overlay is retired.
  # device.cpp carries a runtime override of the per-command-buffer input
  # budget (`mlxcel_set_mb_per_buffer_override`), which mlxcel raises around
  # decode steps and leaves at the device default for prefill. Upstream latches
  # the budget once from MLX_MAX_MB_PER_BUFFER and has no setter. Same refresh
  # rule: take the new upstream file and re-apply the three marked hunks.
  # kernels/quantized.metal adds `mlxcel_affine_qmm_t_rows` (an 8-row steel
  # MMA quantized matmul) after upstream's instantiations; quantized.cpp
  # dispatches it for 5- to 8-row affine products on GPU generations 13 and
  # 14. Refresh: take the new upstream file and re-append the marked block.
  # matmul.cpp keeps few-row dense products on GEMV on GPU generations 13 and
  # 14 (#2587). Refresh: take the new upstream file and re-apply the marked
  # helper and the branch before the steel GEMM route.
  # kernels/fp_quantized.h and kernels/quantized.h
  # bound the quantized block loader's `load_safe` reads by the tile's non-row
  # extent: without it a partial K tile dequantized the next output row's bytes
  # and group scale and, for the last row, read past the planes; a stale NaN
  # scale byte there reached a valid output column as `0 * NaN` (issue #2852).
  # Refresh: take the new upstream files and re-apply the two marked
  # `load_safe` bodies. kernels/fp_quantized_nax.h needed the same bound until
  # ml-explore/mlx#4993 added it upstream.
  set(_metal_patch_files
      "mlx/backend/metal/device.cpp"
      "mlx/backend/metal/kernels/fp_quantized.h"
      "mlx/backend/metal/kernels/quantized.h"
      "mlx/backend/metal/kernels/quantized.metal"
      "mlx/backend/metal/kernels/utils.h"
      "mlx/backend/metal/matmul.cpp"
      "mlx/backend/metal/quantized.cpp")
  # A cached _deps/mlx-src is reused while the pin is unchanged (build.rs
  # only compares the pin), so a file this list no longer carries would keep
  # its old overlaid copy. Restore every modified Metal file the list does
  # not name to the pinned upstream version before copying the overlays.
  find_package(Git QUIET)
  if(GIT_FOUND AND EXISTS "${mlx_source_dir}/.git")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${mlx_source_dir}"
              diff --name-only -- mlx/backend/metal
      RESULT_VARIABLE _metal_diff_result
      OUTPUT_VARIABLE _metal_modified_files
      ERROR_VARIABLE _metal_diff_error
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT _metal_diff_result EQUAL 0)
      message(WARNING
        "Cannot list modified Metal files in ${mlx_source_dir} "
        "(${_metal_diff_error}); a retired Metal overlay may still be in "
        "place. Delete _deps/mlx-src to refetch.")
    else()
      string(REPLACE "\n" ";" _metal_modified_files "${_metal_modified_files}")
      foreach(_modified_file ${_metal_modified_files})
        if(NOT _modified_file IN_LIST _metal_patch_files)
          execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${mlx_source_dir}"
                    checkout -- "${_modified_file}"
            RESULT_VARIABLE _metal_restore_result
            ERROR_VARIABLE _metal_restore_error)
          if(_metal_restore_result EQUAL 0)
            message(STATUS
              "Restored upstream ${_modified_file} (no longer overlaid)")
          else()
            message(FATAL_ERROR
              "Cannot restore upstream ${_modified_file} in "
              "${mlx_source_dir}: ${_metal_restore_error}")
          endif()
        endif()
      endforeach()
    endif()
  else()
    message(WARNING
      "${mlx_source_dir} is not a git checkout or git is unavailable, so a "
      "retired Metal overlay cannot be restored to upstream. Delete "
      "_deps/mlx-src to refetch if a Metal overlay was removed.")
  endif()
  foreach(_patch_file ${_metal_patch_files})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/overlays/metal/${_patch_file}")
      configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/overlays/metal/${_patch_file}"
        "${mlx_source_dir}/${_patch_file}"
        COPYONLY)
    endif()
  endforeach()
  message(STATUS "Applied Metal kernel patches")

  # The CPU backend overlay (mlx/backend/cpu/quantized.cpp, float accumulation
  # in the scalar quantized matmul, issue #2248) was retired at pin 5a48f9cc:
  # upstream accumulates in float for the affine loops since
  # ml-explore/mlx#4803 and for the fp loops since #4879. A pin bump refetches
  # _deps/mlx-src, so no cached copy of the overlaid file survives it.
  # mlxcel-core's cpu_qmm_accum_tests guard the upstream loops.

  # Core patches, applied on every build before the backend blocks below.
  # mlx/device.cpp makes the default device per thread (upstream already keeps
  # default streams per thread), so a thread that pins the CPU no longer moves
  # every other thread's ops there; `mlxcel_set_process_default_device` sets
  # the default for threads that never set their own. The ROCm overlay
  # replaces this file with a copy carrying the same block, so a ROCm build
  # still gets it. Refresh: take the new upstream file and re-apply the block
  # marked `mlxcel:`.
  set(_core_patch_files "mlx/device.cpp")
  foreach(_patch_file ${_core_patch_files})
    configure_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/overlays/core/${_patch_file}"
      "${mlx_source_dir}/${_patch_file}"
      COPYONLY)
  endforeach()
  message(STATUS "Applied core patches (${_core_patch_files})")

  # CUDA patches: custom grouped GEMM, quantized kernels, reduce ops, binary ops,
  # and device.cpp (captured child graphs as barriers inside a CUDA graph,
  # issue #2462).
  # These are in overlays/cuda/mlx/backend/cuda/ and only compiled for CUDA targets,
  # so they are safe to apply unconditionally (harmless on Metal-only builds).
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx/backend/cuda")
    file(GLOB_RECURSE _cuda_patch_files CONFIGURE_DEPENDS
         RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda"
         "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx/backend/cuda/*")
    foreach(_patch_file ${_cuda_patch_files})
      configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/${_patch_file}"
        "${mlx_source_dir}/${_patch_file}"
        COPYONLY)
    endforeach()
    message(STATUS "Applied CUDA backend patches (${_cuda_patch_files})")
  endif()

  # CUDA-only patches: bf16 type promotion, norm computation, and random
  # distribution precision changes (issue #2958).
  # These change dtype promotion rules (bf16+fp32→bf16) to avoid copy_v kernel
  # overhead on CUDA, but break Metal precision for bf16 vision weights
  # (e.g., SigLIP position embeddings). Apply ONLY for CUDA builds, and restore
  # retired CUDA backend and inactive top-level mlx/*.cpp overlays in a reused _deps/mlx-src
  # checkout on non-ROCm builds.
  set(_cuda_only_patches "")
  set(_cuda_mlx_patch_relpaths "")
  if(MLX_BUILD_CUDA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx")
    file(GLOB _cuda_only_patches CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx/*.cpp")
    foreach(_patch_file ${_cuda_only_patches})
      get_filename_component(_fname "${_patch_file}" NAME)
      list(APPEND _cuda_mlx_patch_relpaths "mlx/${_fname}")
    endforeach()
  endif()
  if(NOT MLX_BUILD_ROCM AND GIT_FOUND AND EXISTS "${mlx_source_dir}/.git")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${mlx_source_dir}"
              diff --name-only -- mlx
      RESULT_VARIABLE _cuda_mlx_diff_result
      OUTPUT_VARIABLE _cuda_mlx_modified_files
      ERROR_VARIABLE _cuda_mlx_diff_error
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_cuda_mlx_diff_result EQUAL 0)
      string(REPLACE "\n" ";" _cuda_mlx_modified_files "${_cuda_mlx_modified_files}")
      foreach(_modified_file ${_cuda_mlx_modified_files})
        if((_modified_file MATCHES "^mlx/[^/]+\\.cpp$"
            AND NOT _modified_file IN_LIST _cuda_mlx_patch_relpaths
            AND NOT _modified_file IN_LIST _core_patch_files)
           OR (_modified_file MATCHES "^mlx/backend/cuda/"
               AND NOT _modified_file IN_LIST _cuda_patch_files))
          execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${mlx_source_dir}"
                    checkout -- "${_modified_file}"
            RESULT_VARIABLE _cuda_mlx_restore_result
            ERROR_VARIABLE _cuda_mlx_restore_error)
          if(_cuda_mlx_restore_result EQUAL 0)
            message(STATUS
              "Restored upstream ${_modified_file} (no longer overlaid)")
          else()
            message(FATAL_ERROR
              "Cannot restore upstream ${_modified_file} in "
              "${mlx_source_dir}: ${_cuda_mlx_restore_error}")
          endif()
        endif()
      endforeach()
    endif()
  endif()
  if(MLX_BUILD_CUDA AND _cuda_only_patches)
    foreach(_patch_file ${_cuda_only_patches})
      get_filename_component(_fname "${_patch_file}" NAME)
      configure_file(
        "${_patch_file}"
        "${mlx_source_dir}/mlx/${_fname}"
        COPYONLY)
    endforeach()
    message(STATUS "Applied CUDA-only dtype/precision patches (${_cuda_mlx_patch_relpaths})")
  endif()

  # ROCm overlay, the ROCm part of mlxcelverse (issue #1802): the AMD GPU
  # backend vendored from NripeshN/mlx (mlx/backend/rocm/) plus the MLX core
  # files it hooks, merged at the pinned commit. Copied only for ROCm builds so
  # Metal and CUDA never compile a ROCm-modified core file. Only CMakeLists.txt
  # and mlx/ are overlays; README.md, UPSTREAM, LOCAL_FIXES.md and
  # CORE_RESIDUAL.diff next to them are records. See overlays/rocm/README.md for
  # the pin-bump procedure.
  if(MLX_BUILD_ROCM)
    set(_rocm_root "${CMAKE_CURRENT_SOURCE_DIR}/overlays/rocm")
    if(NOT EXISTS "${_rocm_root}/mlx/backend/rocm")
      message(FATAL_ERROR
        "MLX_BUILD_ROCM is ON but the ROCm overlay is missing: expected "
        "${_rocm_root}/mlx/backend/rocm")
    endif()
    file(GLOB_RECURSE _rocm_patch_files
         RELATIVE "${_rocm_root}"
         "${_rocm_root}/mlx/*")
    list(APPEND _rocm_patch_files "CMakeLists.txt")
    # Upstream MLX has no mlx/backend/rocm/, so every file there comes from
    # this overlay. A cached _deps/mlx-src is reused while the pin is unchanged
    # (build.rs only compares the pin), so drop files the overlay no longer
    # carries instead of letting them linger in the tree.
    file(GLOB_RECURSE _rocm_cached_files
         RELATIVE "${mlx_source_dir}"
         "${mlx_source_dir}/mlx/backend/rocm/*")
    foreach(_cached_file ${_rocm_cached_files})
      if(NOT _cached_file IN_LIST _rocm_patch_files)
        file(REMOVE "${mlx_source_dir}/${_cached_file}")
        message(STATUS "Removed stale ROCm overlay file ${_cached_file}")
      endif()
    endforeach()
    foreach(_patch_file ${_rocm_patch_files})
      configure_file(
        "${_rocm_root}/${_patch_file}"
        "${mlx_source_dir}/${_patch_file}"
        COPYONLY)
    endforeach()
    list(LENGTH _rocm_patch_files _rocm_patch_count)
    message(STATUS "Applied ROCm overlay (${_rocm_patch_count} files)")
  endif()
endfunction()

# The ROCm overlay replaces MLX core files that the CUDA-only patches above
# also replace (mlx/fast.cpp, mlx/ops.cpp), and the two backends were never
# built together upstream either.
if(MLX_BUILD_ROCM AND MLX_BUILD_CUDA)
  message(FATAL_ERROR
    "MLX_BUILD_ROCM and MLX_BUILD_CUDA cannot both be ON: enable at most one "
    "of the `rocm` and `cuda` cargo features.")
endif()

set(_mlx_cached_source_dir "${CMAKE_BINARY_DIR}/_deps/mlx-src")
set(_mlx_cached_binary_dir "${CMAKE_BINARY_DIR}/_deps/mlx-build")

# Reuse an already-populated source tree when present so offline rebuilds can
# proceed without re-running FetchContent. This is especially useful when Cargo
# changes the build hash but the developer already has a cached MLX checkout.
# NOTE: Stale-cache validation is handled by build.rs (purge_stale_mlx_cache)
# which runs *before* CMake, ensuring _deps/ is either valid or absent, and
# build.rs re-checks the fetched checkout's HEAD afterwards so a tree seeded
# out of band cannot slip through this reuse branch either.
if(EXISTS "${_mlx_cached_source_dir}/CMakeLists.txt")
  set(mlx_SOURCE_DIR "${_mlx_cached_source_dir}")
  set(mlx_BINARY_DIR "${_mlx_cached_binary_dir}")
  message(STATUS "Using cached MLX source from ${mlx_SOURCE_DIR}")
else()
  FetchContent_Declare(
    mlx
    GIT_REPOSITORY "https://github.com/ml-explore/mlx.git"
    # SINGLE SOURCE OF TRUTH for the pinned MLX commit, issue #1047. No other
    # file stores this value. Two parsers read this exact line, both scoped to
    # this declaration by the GIT_REPOSITORY URL just above it:
    #   src/lib/mlxcel-core/build_support/mlx_pin.rs, used by mlxcel-core's
    #     build.rs for cache purging, the fetched-HEAD check and the
    #     MLXCEL_MLX_COMMIT env baked into the binary
    #   scripts/ci/mlx_pinned_commit.sh, used by release.yml
    # The awk scan in mlx_pinned_commit.sh is the stricter of the two parsers,
    # so keeping its shape satisfies both:
    #   * GIT_TAG must be the first token on its line (leading whitespace is
    #     fine; nothing else may precede it), followed by a bare or quoted
    #     40-character lowercase hex sha, e.g. `GIT_TAG 2c46b95...` or
    #     `GIT_TAG "2c46b95..."`.
    #   * That line must come after the GIT_REPOSITORY line above naming
    #     ml-explore/mlx, inside this same FetchContent_Declare(...) call.
    #   * No line containing a closing paren `)` may appear between the
    #     GIT_REPOSITORY line and the GIT_TAG line; the awk scan treats any
    #     `)` as ending the declaration, so one there would hide the tag
    #     instead of being read past.
    # Both parsers fail loudly rather than guess when the shape does not hold.
    GIT_TAG de54280a69d82dbdb0e7394b696773e7961317cc)

  # Use FetchContent_Populate + add_subdirectory so we can apply source
  # overlays before the MLX build system processes the files.
  FetchContent_GetProperties(mlx)
  if(NOT mlx_POPULATED)
    FetchContent_Populate(mlx)
  endif()
endif()

mlx_apply_source_overlays("${mlx_SOURCE_DIR}")

# Sanity-check: detect deprecated MLX Device API usage in patch files that
# would cause build failures after an upstream MLX version bump.
set(_deprecated_patterns
    "d\\.get_command_encoder("
    "d\\.new_command_buffer(")
foreach(_patch_file ${_metal_patch_files_global})
  # _metal_patch_files is function-local; re-glob here
endforeach()
file(GLOB_RECURSE _all_patches
     "${CMAKE_CURRENT_SOURCE_DIR}/overlays/metal/mlx/backend/metal/*.cpp")
foreach(_pf ${_all_patches})
  file(READ "${_pf}" _pf_content)
  foreach(_pat ${_deprecated_patterns})
    string(FIND "${_pf_content}" "${_pat}" _found)
    if(NOT _found EQUAL -1)
      message(WARNING "Patch file ${_pf} uses deprecated API '${_pat}' — "
                      "update to match upstream MLX at GIT_TAG commit.")
    endif()
  endforeach()
endforeach()

# CUDA 12.9 family targets occupy the same real-code slot as their generic
# architecture. nvcc therefore rejects target-wide `sm_100` and `sm_100f` in
# one translation unit. Keep a plain 100 unchanged by default; it gets an
# exact 100a image only on the FP4 sources below, so unrelated CUDA objects
# retain their existing code. When the operator explicitly asks for both 100
# and a real 100f target, retain generic compute_100 PTX but let the requested
# family target provide the only real image.
if(MLX_BUILD_CUDA AND DEFINED MLX_CUDA_ARCHITECTURES)
  set(_mlxcel_requested_cuda_architectures "${MLX_CUDA_ARCHITECTURES}")
  set(_mlxcel_requested_has_plain_sm100 OFF)
  set(_mlxcel_requested_has_sm100f_real OFF)
  foreach(_entry IN LISTS _mlxcel_requested_cuda_architectures)
    if(_entry STREQUAL "100")
      set(_mlxcel_requested_has_plain_sm100 ON)
    elseif(_entry STREQUAL "100f" OR _entry STREQUAL "100f-real")
      set(_mlxcel_requested_has_sm100f_real ON)
    endif()
  endforeach()
  if(_mlxcel_requested_has_plain_sm100 AND
     _mlxcel_requested_has_sm100f_real)
    set(_mlxcel_normalized_cuda_architectures "")
    foreach(_entry IN LISTS _mlxcel_requested_cuda_architectures)
      if(_entry STREQUAL "100")
        list(APPEND _mlxcel_normalized_cuda_architectures "100-virtual")
      else()
        list(APPEND _mlxcel_normalized_cuda_architectures "${_entry}")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _mlxcel_normalized_cuda_architectures)
    set(MLX_CUDA_ARCHITECTURES "${_mlxcel_normalized_cuda_architectures}")
    message(
      STATUS
        "Normalized CUDA architectures '${_mlxcel_requested_cuda_architectures}' "
        "to '${MLX_CUDA_ARCHITECTURES}' to avoid duplicate SM100 family code")
  endif()
endif()

add_subdirectory(${mlx_SOURCE_DIR} ${mlx_BINARY_DIR})

# ----------------------------- CUDA CCCL ---------------------------------
# Ensure MLX_CCCL_DIR is defined for CUDA JIT kernel compilation at runtime.
# MLX only sets this for test builds, but statically linked binaries need it too.
# Since upstream e9463bb the macro is consumed by cccl_dir() in dirs.cpp, which
# is compiled in the dedicated mlx_dirs OBJECT target (upstream isolates the
# dynamic defines there to avoid invalidating the compile cache), so define it
# on mlx_dirs when that target exists and fall back to mlx otherwise.
if(MLX_BUILD_CUDA)
  set(_cccl_include "${CMAKE_BINARY_DIR}/_deps/cccl-src/include")
  if(EXISTS "${_cccl_include}")
    if(TARGET mlx_dirs)
      target_compile_definitions(mlx_dirs
                                 PRIVATE MLX_CCCL_DIR="${_cccl_include}")
    else()
      target_compile_definitions(mlx
                                 PRIVATE MLX_CCCL_DIR="${_cccl_include}")
    endif()
  endif()

  # Whole-file overlays of CUTLASS headers (overlays/cuda/cutlass/include):
  # the SM100 block-scaled GEMM collective and its builder helpers, extended
  # to 8- and 16-wide N tiles for the W4A4 decode GEMMs in fp_qmv.cu. MLX adds
  # the fetched CUTLASS as a SYSTEM include; this directory goes in front of
  # it, so CUTLASS's own `#include "cutlass/..."` lines resolve to the copies
  # here. Each copy names the upstream version it was modified from; re-merge
  # them when MLX moves its CUTLASS pin. The NVRTC JIT path below keeps the
  # unmodified headers.
  target_include_directories(
    mlx BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/cutlass/include")

  # CUTLASS/CuTe headers for the runtime-JIT'd quantized kernels (MLX #3706/
  # #3576 moved qmm_sm80/sm90/naive and gather_gemm to NVRTC JIT compilation,
  # and those kernels include <cute/...> / <cutlass/...> at runtime). Upstream
  # only installs the headers next to installed binaries; statically linked
  # mlxcel binaries need a compiled-in fallback for dev builds. Consumed by
  # our jit_module.cpp overlay, which compiles into the mlx target.
  set(_cutlass_include "${CMAKE_BINARY_DIR}/_deps/cutlass-src/include")
  if(EXISTS "${_cutlass_include}")
    target_compile_definitions(mlx
                               PRIVATE MLX_CUTLASS_DIR="${_cutlass_include}")
  endif()

  # Test-only hooks of the PTX disk cache in our jit_module.cpp overlay
  # (MLXCEL_PTX_CACHE_TEST_TMP_SUFFIX, lablup/mlxcel#2765). mlxcel-core's
  # build script turns this on for the `debug` and `test-fast` Cargo profiles
  # and off for every other one, `release` included, so a shipped binary
  # ignores the variable. Set on that one source rather than on the target,
  # so switching it recompiles nothing else.
  option(MLXCEL_PTX_CACHE_TEST_HOOKS
         "Compile the PTX disk cache's test-only hooks into jit_module.cpp" OFF)
  if(MLXCEL_PTX_CACHE_TEST_HOOKS)
    set_property(
      SOURCE "${mlx_SOURCE_DIR}/mlx/backend/cuda/jit_module.cpp"
      TARGET_DIRECTORY mlx
      APPEND
      PROPERTY COMPILE_DEFINITIONS MLXCEL_PTX_CACHE_TEST_HOOKS)
  endif()

  # CUDA runtime headers for the same NVRTC JIT on Windows (#58), consumed by
  # the jit_module.cpp overlay after CUDA_HOME / CUDA_PATH. Upstream otherwise
  # only scans the installer's Program Files location, which a redistributable
  # toolkit unpacked elsewhere (the only kind NVIDIA ships for Windows on Arm)
  # is not in. Derived from the cached nvcc path because FindCUDAToolkit's
  # variables stay inside MLX's own directory scope.
  if(WIN32 AND CMAKE_CUDA_COMPILER)
    get_filename_component(_cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    get_filename_component(_cuda_root "${_cuda_bin}" DIRECTORY)
    file(TO_CMAKE_PATH "${_cuda_root}/include" _cuda_include)
    if(EXISTS "${_cuda_include}/cuda.h")
      target_compile_definitions(
        mlx PRIVATE MLXCEL_CUDA_INCLUDE_DIR="${_cuda_include}")
    endif()
  endif()

  # -------------------- FP4 kernel target registry -------------------------
  # Blackwell FP4 MMA images do not follow the generic CUDA cubin/PTX
  # compatibility rules. Record every architecture-specific (`a`) or
  # family-specific (`f`) image this build emits, so both the low-level
  # dispatcher and mlxcel-core can distinguish compiled support from the live
  # device check. A plain 100 gets its exact per-source 100a image, which keeps
  # the pre-CUDA-12.9 path and does not change unrelated CUDA sources. An
  # explicit 100f target opts into the compatible 10.x family image. A plain
  # 103 gets its exact 103a image. Qualified generic entries do not gain an
  # image implicitly.
  set(_mlxcel_fp4_target_definitions "")
  foreach(_entry IN LISTS MLX_CUDA_ARCHITECTURES)
    if(_entry STREQUAL "100")
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM100A_TARGET=1
           MLXCEL_FP4_NV_GROUPED_SM100A_TARGET=1
           MLXCEL_FP4_MX_DENSE_SM100_TARGET=1)
    elseif(_entry MATCHES "^100f(-real|-virtual)?$")
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM100F_TARGET=1)
    elseif(_entry MATCHES "^100a(-real|-virtual)?$")
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM100A_TARGET=1
           MLXCEL_FP4_NV_GROUPED_SM100A_TARGET=1
           MLXCEL_FP4_MX_DENSE_SM100_TARGET=1)
    elseif(_entry STREQUAL "103" OR _entry MATCHES "^103a(-real|-virtual)?$")
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM103A_TARGET=1
           MLXCEL_FP4_NV_GROUPED_SM103A_TARGET=1
           MLXCEL_FP4_MX_DENSE_SM103_TARGET=1)
    elseif(_entry STREQUAL "110" OR _entry MATCHES "^110a(-real|-virtual)?$")
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM110_CUBLAS_TARGET=1
           MLXCEL_FP4_NV_GROUPED_SM110A_TARGET=1
           MLXCEL_FP4_MX_DENSE_SM110_TARGET=1)
    elseif(_entry MATCHES "^120(a(-real|-virtual)?|-real|-virtual)?$")
      if(_entry STREQUAL "120" OR _entry MATCHES "^120a")
        list(APPEND _mlxcel_fp4_target_definitions
             MLXCEL_FP4_NV_GROUPED_SM120_TARGET=1
             MLXCEL_FP4_MX_DENSE_SM120_TARGET=1)
      endif()
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM120_CUBLAS_TARGET=1)
    elseif(_entry MATCHES "^121(a(-real|-virtual)?|-real|-virtual)?$")
      if(_entry STREQUAL "121" OR _entry MATCHES "^121a")
        list(APPEND _mlxcel_fp4_target_definitions
             MLXCEL_FP4_NV_GROUPED_SM121_TARGET=1
             MLXCEL_FP4_MX_DENSE_SM121_TARGET=1)
      endif()
      list(APPEND _mlxcel_fp4_target_definitions
           MLXCEL_FP4_NV_DENSE_SM121_CUBLAS_TARGET=1)
    endif()
  endforeach()
  if(_mlxcel_fp4_target_definitions)
    list(REMOVE_DUPLICATES _mlxcel_fp4_target_definitions)
    # Only these translation units consume fp4_capability.h or publish the
    # registry masks. Keeping the manifest source-local avoids rebuilding or
    # changing unrelated CUDA kernels when the FP4 image set changes.
    set(_mlxcel_fp4_registry_sources
        "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/quantized.cpp"
        "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/fused_moe.cpp"
        "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/mxfp4_dense.cu"
        "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/mxfp4_grouped.cu"
        "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/qmm/fp_qmv.cu")
    foreach(_src IN LISTS _mlxcel_fp4_registry_sources)
      set_property(
        SOURCE "${_src}"
        TARGET_DIRECTORY mlx
        APPEND
        PROPERTY COMPILE_DEFINITIONS ${_mlxcel_fp4_target_definitions})
    endforeach()
  endif()
  message(
    STATUS
      "FP4 kernel target registry: ${_mlxcel_fp4_target_definitions}")

  # ----------------------- Dense MXFP4 GEMM -------------------------------
  # This is a separate translation unit because MXFP4 owns group-32 UE8M0
  # scaling and must never be reached through the NVFP4 cuBLASLt mode. Plain
  # Blackwell targets receive the architecture-specific image required by the
  # native block-scaled MMA instruction; already-qualified targets need no
  # duplicate generate-code entry.
  set(_mlxcel_mxfp4_dense
      "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/mxfp4_dense.cu")
  if(EXISTS "${_mlxcel_mxfp4_dense}")
    target_sources(mlx PRIVATE "${_mlxcel_mxfp4_dense}")
    set(_mlxcel_mxfp4_arch_flags "")
    foreach(_entry IN LISTS MLX_CUDA_ARCHITECTURES)
      if(_entry MATCHES "^(100|103|110|120|121)$")
        set(_sm "${CMAKE_MATCH_1}")
        list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a" _a_index)
        list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a-real" _a_real_index)
        if(_a_index EQUAL -1 AND _a_real_index EQUAL -1)
          list(APPEND _mlxcel_mxfp4_arch_flags
               "--generate-code=arch=compute_${_sm}a,code=[sm_${_sm}a]")
        endif()
      endif()
    endforeach()
    set_property(
      SOURCE "${_mlxcel_mxfp4_dense}"
      TARGET_DIRECTORY mlx
      APPEND
      PROPERTY COMPILE_OPTIONS ${_mlxcel_mxfp4_arch_flags})
    message(
      STATUS
        "Dense MXFP4 kernel: mxfp4_dense.cu extra flags "
        "'${_mlxcel_mxfp4_arch_flags}'")
  endif()

  # ---------------------- Grouped MXFP4 GEMM -----------------------------
  # Keep the routed implementation separate from the dense translation unit:
  # it owns device-side expert histograms and pointer-array grouped GEMM, while
  # reusing the same exact-target MX MMA contract and architecture images.
  set(_mlxcel_mxfp4_grouped_cpp
      "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/mxfp4_grouped.cpp")
  set(_mlxcel_mxfp4_grouped_cu
      "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/mxfp4_grouped.cu")
  if(EXISTS "${_mlxcel_mxfp4_grouped_cpp}" AND
     EXISTS "${_mlxcel_mxfp4_grouped_cu}")
    target_sources(
      mlx PRIVATE
      "${_mlxcel_mxfp4_grouped_cpp}"
      "${_mlxcel_mxfp4_grouped_cu}")
    set_property(
      SOURCE "${_mlxcel_mxfp4_grouped_cu}"
      TARGET_DIRECTORY mlx
      APPEND
      PROPERTY COMPILE_OPTIONS ${_mlxcel_mxfp4_arch_flags})
    message(
      STATUS
        "Grouped MXFP4 kernel: mxfp4_grouped.cu extra flags "
        "'${_mlxcel_mxfp4_arch_flags}'")
  endif()

  # ---------------- Routed NVFP4 MoE (lablup/mlxcel#4390, #4542) -----------
  # The overlay copy above puts new files into the MLX source tree, but MLX's
  # own CMake lists its CUDA sources by name, so a file with no upstream
  # counterpart is copied and never compiled. Register the MoE files here by
  # pattern, so the kernels (fused_moe_sm120.cu) and the op that chains them
  # (fused_moe*.cpp, fused_moe*.cu) build without another edit to this file.
  file(GLOB _mlxcel_fused_moe_sources CONFIGURE_DEPENDS
       RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda"
       "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx/backend/cuda/quantized/fused_moe*.cu"
       "${CMAKE_CURRENT_SOURCE_DIR}/overlays/cuda/mlx/backend/cuda/quantized/fused_moe*.cpp")
  foreach(_src ${_mlxcel_fused_moe_sources})
    target_sources(mlx PRIVATE "${mlx_SOURCE_DIR}/${_src}")
  endforeach()
  message(STATUS "Routed NVFP4 MoE sources: ${_mlxcel_fused_moe_sources}")
  # The shared grouped source issues architecture-specific block-scaled NVFP4
  # MMA on exact SM100a, SM103a, SM110a, SM120a and SM121a images. Plain Blackwell
  # entries get their exact `a` image for this translation unit only, while
  # already-qualified entries are left alone. The source definitions say
  # which CUTLASS families must be instantiated; without either family it
  # compiles host stubs only. The file exports host entry points (no `-rdc`).
  set(_mlxcel_moe_kernels
      "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/fused_moe_sm120.cu")
  set(_mlxcel_moe_arch_flags "")
  set(_mlxcel_moe_has_sm100 OFF)
  set(_mlxcel_moe_has_sm12x OFF)
  foreach(_entry IN LISTS MLX_CUDA_ARCHITECTURES)
    if(_entry MATCHES "^(100|103|110)a")
      set(_mlxcel_moe_has_sm100 ON)
    elseif(_entry MATCHES "^(100|103|110)$")
      set(_mlxcel_moe_has_sm100 ON)
      set(_sm "${CMAKE_MATCH_1}")
      list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a" _a_index)
      list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a-real" _a_real_index)
      if(_a_index EQUAL -1 AND _a_real_index EQUAL -1)
        list(APPEND _mlxcel_moe_arch_flags
             "--generate-code=arch=compute_${_sm}a,code=[sm_${_sm}a]")
      endif()
    elseif(_entry MATCHES "^(12[01])a")
      set(_mlxcel_moe_has_sm12x ON)
    elseif(_entry MATCHES "^(12[01])$")
      set(_mlxcel_moe_has_sm12x ON)
      set(_sm "${CMAKE_MATCH_1}")
      # Skip when the operator also listed `<sm>a` themselves: nvcc rejects
      # the same --generate-code twice.
      list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a" _a_index)
      list(FIND MLX_CUDA_ARCHITECTURES "${_sm}a-real" _a_real_index)
      if(_a_index EQUAL -1 AND _a_real_index EQUAL -1)
        list(APPEND _mlxcel_moe_arch_flags
             "--generate-code=arch=compute_${_sm}a,code=[sm_${_sm}a]")
      endif()
    endif()
  endforeach()
  set(_mlxcel_moe_definitions "")
  if(_mlxcel_moe_has_sm100)
    list(APPEND _mlxcel_moe_definitions MLXCEL_MOE_SM100_TARGET=1)
  endif()
  if(_mlxcel_moe_has_sm12x)
    list(APPEND _mlxcel_moe_definitions MLXCEL_MOE_SM12X_TARGET=1)
  endif()
  if((_mlxcel_moe_has_sm100 OR _mlxcel_moe_has_sm12x)
     AND EXISTS "${_mlxcel_moe_kernels}")
    set_source_files_properties(
      "${_mlxcel_moe_kernels}" TARGET_DIRECTORY mlx
      PROPERTIES COMPILE_OPTIONS "${_mlxcel_moe_arch_flags}"
                 COMPILE_DEFINITIONS "${_mlxcel_moe_definitions}")
    message(
      STATUS
        "Routed NVFP4 MoE kernels: fused_moe_sm120.cu definitions "
        "'${_mlxcel_moe_definitions}', extra flags '${_mlxcel_moe_arch_flags}'")
  else()
    message(
      STATUS
        "Routed NVFP4 MoE kernels: no exact SM100/103/110/120/121 target, "
        "host stubs only")
  endif()
  # fused_moe_sm120.cu is modified from a CUTLASS example at one commit, and
  # MLX fetches CUTLASS by tag, which can move: refuse a different commit.
  FetchContent_GetProperties(cutlass)
  if(GIT_FOUND AND cutlass_SOURCE_DIR AND EXISTS "${cutlass_SOURCE_DIR}/.git")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" -C "${cutlass_SOURCE_DIR}" rev-parse HEAD
      OUTPUT_VARIABLE _mlxcel_cutlass_head
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _mlxcel_cutlass_rc)
    set(_mlxcel_cutlass_pin "da5e086dab31d63815acafdac9a9c5893b1c69e2")
    if(_mlxcel_cutlass_rc EQUAL 0
       AND NOT _mlxcel_cutlass_head STREQUAL _mlxcel_cutlass_pin)
      message(
        FATAL_ERROR
          "CUTLASS checkout is ${_mlxcel_cutlass_head}, expected "
          "${_mlxcel_cutlass_pin} (v4.4.2): fused_moe_sm120.cu is modified "
          "from that commit's example 79d. Re-check the copied kernel against "
          "the new CUTLASS and update the pin here and in its header.")
    endif()
  endif()

  # ------------------- Hardware block-float converter ----------------------
  # MLX compiles its hardware NVFP4/MXFP4 converters, the
  # `cvt.rn.satfinite.e2m1x2.f32` family in
  # mlx/backend/cuda/quantized/nvfp4_quantize.cuh, only when nvcc is compiling
  # for an architecture- or family-specific target, signaled by
  # `__CUDA_ARCH_SPECIFIC__` / `__CUDA_ARCH_FAMILY_SPECIFIC__` and spelled by
  # CMake with the `a` / `f` suffix. Every
  # architecture list this project shipped named Blackwell plainly, so those
  # converters were compiled out of every release artifact and every test, and
  # block-float quantization silently took a scalar CUTLASS fallback (#1934).
  #
  # Naming the whole target `<sm>a` or `<sm>f` fixes that and charges every
  # kernel for it. CUTLASS derives its feature gates from the same macros, so
  # the decode kernels compile differently too, and on a compatible device the
  # feature-specific image is the one the driver loads rather than an
  # alternative it can ignore.
  #
  # `fp_quantize.cu` is the only translation unit that can reach the
  # converters: it is the only file that includes `fp_quantize.cuh`, which is
  # the only file that includes `nvfp4_quantize.cuh`. The gated functions are
  # `__device__ __forceinline__` in a header, so they stay inside whatever TU
  # instantiates them; the TU exports only ordinary host entry points
  # (`mlx::core::fp_quantize` and siblings); and MLX compiles whole-program,
  # with no `-rdc`, so no device symbol has to resolve across objects. The
  # extra architecture therefore belongs on that one source rather than on the
  # target, which is what this does. Every other object, decode included, keeps
  # byte for byte the code it had.
  set(_fp_quantize
      "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/fp_quantize.cu")
  #
  # A capability the list already names architecture- or family-specific needs nothing
  # added: the whole target is compiled that way for it, and asking nvcc for the
  # same `--generate-code` twice is an error rather than a no-op. This is not
  # hypothetical, it is what an operator following the pre-#1934 advice to build
  # `121a-real;121` by hand would hit.
  set(_already_arch_specific "")
  foreach(_entry IN LISTS MLX_CUDA_ARCHITECTURES)
    if(_entry MATCHES "^([0-9][0-9]+)a")
      list(APPEND _already_arch_specific "${CMAKE_MATCH_1}")
    endif()
  endforeach()
  set(_fp_quantize_arch_flags "")
  foreach(_entry IN LISTS MLX_CUDA_ARCHITECTURES)
    # Plain Blackwell entries only. An entry that already carries `a` or `f`,
    # or a `-real`/`-virtual` restriction, is left exactly as the operator
    # wrote it, and Hopper is skipped because these converters also gate on
    # `__CUDA_ARCH__ >= 1000`, which 9.0 fails however it is spelled.
    #
    # `list(FIND)` rather than `IN_LIST`, which needs policy CMP0057 and so
    # depends on the `cmake_minimum_required` of whoever includes this file.
    if(_entry MATCHES "^([0-9][0-9]+)$")
      set(_sm "${CMAKE_MATCH_1}")
      list(FIND _already_arch_specific "${_sm}" _sm_index)
      if(_sm GREATER_EQUAL 100 AND _sm_index EQUAL -1)
        list(APPEND _fp_quantize_arch_flags
             "--generate-code=arch=compute_${_sm}a,code=[sm_${_sm}a]")
      endif()
    endif()
  endforeach()
  if(_fp_quantize_arch_flags)
    list(REMOVE_DUPLICATES _fp_quantize_arch_flags)
  endif()
  if(_fp_quantize_arch_flags)
    if(NOT EXISTS "${_fp_quantize}")
      # Silence here is the original defect: the capability disappears and
      # nothing says so. A pin bump that moves or renames this file has to
      # update the path rather than quietly lose the hardware converter.
      message(
        FATAL_ERROR
          "MLX_CUDA_ARCHITECTURES names a Blackwell target but ${_fp_quantize} "
          "does not exist, so MLX's hardware NVFP4/MXFP4 converter would be "
          "compiled out (lablup/mlxcel#1934). Update this path for the current "
          "MLX pin.")
    endif()
    set_source_files_properties(
      "${_fp_quantize}" TARGET_DIRECTORY mlx PROPERTIES COMPILE_OPTIONS
      "${_fp_quantize_arch_flags}")
    message(
      STATUS
        "Hardware block-float converter: fp_quantize.cu also compiled for "
        "${_fp_quantize_arch_flags}")
    # The same reasoning covers the decode side: the mlxcel overlay of
    # `qmm/fp_qmv.cu` uses the hardware `cvt.rn.f16x2.e2m1x2` unpack in its
    # tensor-core NVFP4 matrix-vector kernel, under the same
    # `__CUDA_ARCH_SPECIFIC__` guard, and falls back to a software unpack in
    # the plain image. Its kernels are internal to the TU as well.
    set(_fp_qmv "${mlx_SOURCE_DIR}/mlx/backend/cuda/quantized/qmm/fp_qmv.cu")
    if(NOT EXISTS "${_fp_qmv}")
      message(
        FATAL_ERROR
          "MLX_CUDA_ARCHITECTURES names a Blackwell target but ${_fp_qmv} "
          "does not exist, so the tensor-core NVFP4 decode kernel would lose "
          "its hardware e2m1 unpack. Update this path for the current MLX pin.")
    endif()
    set_source_files_properties(
      "${_fp_qmv}" TARGET_DIRECTORY mlx PROPERTIES COMPILE_OPTIONS
      "${_fp_quantize_arch_flags}")
    message(
      STATUS
        "Hardware e2m1 unpack: qmm/fp_qmv.cu also compiled for "
        "${_fp_quantize_arch_flags}")
  endif()
endif()

# ----------------------------- ROCm (Windows) --------------------------------
# ROCm headers for the hiprtc JIT on Windows (lablup/mlxcel#2602), the ROCm
# counterpart of MLXCEL_CUDA_INCLUDE_DIR above. Consumed by the ROCm overlay's
# jit_module.cpp after ROCM_HOME / ROCM_PATH / HIP_PATH, so a binary started
# without those variables still JIT-compiles against the SDK it was built with.
# Linux keeps its /opt/rocm fallback and gets no define.
if(WIN32 AND MLX_BUILD_ROCM AND ROCM_PATH)
  file(TO_CMAKE_PATH "${ROCM_PATH}/include" _rocm_include)
  if(EXISTS "${_rocm_include}/hip/hip_runtime.h")
    target_compile_definitions(
      mlx PRIVATE MLXCEL_ROCM_INCLUDE_DIR="${_rocm_include}")
  endif()
endif()
