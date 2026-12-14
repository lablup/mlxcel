#!/usr/bin/env bash
# Build the shipped kernel and two isolated controls without editing the tree.
set -euo pipefail
out=${1:?output directory}
deps=${2:?path to the core build/_deps directory}
base="$(git rev-parse --show-toplevel)/src/lib/mlxcelverse/overlays/rocm"
header=mlx/backend/rocm/quantized/nvfp4_qmv.hip
src="$base/$header"
mkdir -p "$out"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
for variant in shipped wave vector; do
  mkdir -p "$scratch/$variant/$(dirname "$header")"
  case "$variant" in
    wave)
      # Keep the block at 256 threads. Reduction order changes.
      sed -e 's/kNvfp4LanesPerCol = 16/kNvfp4LanesPerCol = 32/' \
          -e 's/kNvfp4ColsPerBlock = 16/kNvfp4ColsPerBlock = 8/' "$src" > "$scratch/$variant/$header"
      ;;
    vector)
      # hipMalloc and even group offsets give this probe eight-byte alignment.
      sed -e 's@const uint32_t w0 = w\[row_base\];@const auto ww = reinterpret_cast<const uint2*>(w + row_base)[0]; const uint32_t w0 = ww.x;@' \
          -e 's/const uint32_t w1 = w\[row_base + 1\];/const uint32_t w1 = ww.y;/' "$src" > "$scratch/$variant/$header"
      ;;
  esac
  if [[ "$variant" != shipped ]] && cmp -s "$src" "$scratch/$variant/$header"; then
    echo "control $variant failed to change the kernel" >&2
    exit 1
  fi
  /opt/rocm/bin/hipcc --offload-arch=gfx1151 -std=c++20 -DMLX_USE_ROCM \
    -I "$scratch/$variant" -I "$base" -I "$deps/mlx-src" -I "$deps/fmt-src/include" \
    -O3 -DNDEBUG "$(dirname "$0")/probe.hip" -o "$out/$variant"
done
