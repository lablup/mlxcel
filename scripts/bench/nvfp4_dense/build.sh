#!/usr/bin/env bash
# Compile against the production decoder without linking the MLX runtime.
set -euo pipefail
out=${1:?output binary path}
base=$(git rev-parse --show-toplevel)/src/lib/mlxcelverse/overlays/rocm
inc=$(mktemp -d)
trap 'rm -rf "$inc"' EXIT
sed -n '/^__global__ void nvfp4_dequantize_kernel(/,/^}/p' \
  "$base/mlx/backend/rocm/quantized/nvfp4_qmv.hip" > "$inc/decoder.inc"
grep -q 'num_groups' "$inc/decoder.inc"
/opt/rocm/bin/hipcc --offload-arch=gfx1151 -O3 -std=c++20 -I"$base" -I"$inc" \
  "$(dirname "$0")/probe.hip" -lrocblas -o "$out"
