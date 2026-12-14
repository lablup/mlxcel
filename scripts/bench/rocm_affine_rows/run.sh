#!/usr/bin/env bash
# Copyright 2026 Lablup Inc.
# SPDX-License-Identifier: Apache-2.0
# Run under rocm_gpu_guard.sh with probe in a fresh output directory.
set -euo pipefail
cd "${1:?expected probe directory}"
export MLXCEL_AUTOTUNE=cache
unset LD_LIBRARY_PATH
for v in 0 1; do
  export MLX_ROCM_QMV_DIRECT_ROWS=$v
  ./probe >"check-$v.csv"
  rocprofv3 --kernel-trace -f csv -d . -o "trace$v" -- ./probe >"trace$v.out"
done
MLX_ROCM_WMMA_QMM=1 ./probe >check-wmma.csv
MLX_QMV_NO_WIDE=1 ./probe >check-no-wide.csv
for i in {1..5}; do
  for v in $((i%2)) $((1-i%2)); do
    MLX_ROCM_QMV_DIRECT_ROWS=$v ./probe bench >"bench-$i-$v.csv"
  done
done

# Compare route requests around the eight-row boundary. A request can still
# fall back if the shape does not qualify for the requested implementation.
export MLX_ROCM_QMV_DIRECT_ROWS=1
for i in {1..5}; do
  for a in {0..2}; do
    case $(((a+i)%3)) in
      0) MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=0 ./probe bench >"bench-$i-qmv.csv" ;;
      1) MLX_ROCM_WMMA_QMM=1 ./probe bench >"bench-$i-wmma.csv" ;;
      2) MLX_ROCM_WMMA_QMM=0 MLX_ROCM_QMM_DEQUANT_GEMM=1 MLX_ROCM_QMM_DEQUANT_M_THRESHOLD=1 ./probe bench >"bench-$i-gemm.csv" ;;
    esac
  done
done
