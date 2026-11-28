#!/usr/bin/env bash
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

# Copy the shared libraries the mlxcel binaries need into a chiseled rootfs.
#
# Used by docker/Dockerfile.cuda (assemble stage). It runs on the build
# machine, which may be another architecture than the image, so it never
# executes a target binary: dependencies come from `readelf -d` (NEEDED),
# walked recursively, plus the libraries the binaries load with dlopen(),
# which NEEDED does not show (measured with LD_DEBUG=libs, see
# docs/benchmark_results/docker-cuda-smoke-gb10-2026-11-29.md).
#
# A soname is resolved in this order:
#   1. already in the rootfs (glibc, libstdc++, libgcc_s, OpenSSL from chisel
#      slices): nothing to copy;
#   2. provided by the host driver through the NVIDIA container toolkit
#      (libcuda.so.1, libnvidia-ml.so.1): skipped;
#   3. the CUDA libraries (NVIDIA apt packages) -> <rootfs>/usr/local/cuda/lib64;
#   4. cuDNN (NVIDIA apt package) -> <rootfs>/usr/lib/<multiarch>;
#   5. the OpenBLAS packages -> <rootfs>/opt/mlxcel/lib.
# Anything else fails the build, as does a binary that needs a newer glibc or
# libstdc++ symbol version than the rootfs provides.
#
# Usage: collect-runtime-libs.sh <rootfs> <multiarch> <cuda-libdir> \
#          <cudnn-libdir> <blas-libdir> <binary>...
# Environment: DLOPEN_LIBS, a space-separated list of globs matched in the
# CUDA and cuDNN directories; each matching file whose name is its own soname
# is added to the closure.

set -euo pipefail

if [ "$#" -lt 6 ]; then
  echo "usage: $0 <rootfs> <multiarch> <cuda-libdir> <cudnn-libdir> <blas-libdir> <binary>..." >&2
  exit 2
fi

ROOTFS=$1
MULTIARCH=$2
CUDA_LIBDIR=$3
CUDNN_LIBDIR=$4
BLAS_LIBDIR=$5
shift 5

DRIVER_LIBS=" libcuda.so.1 libnvidia-ml.so.1 "
SYSTEM_DIRS="lib/$MULTIARCH usr/lib/$MULTIARCH lib usr/lib"

mkdir -p "$ROOTFS/usr/local/cuda/lib64" "$ROOTFS/usr/lib/$MULTIARCH" "$ROOTFS/opt/mlxcel/lib"

needed() {
  readelf -d "$1" | sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p'
}

# Highest symbol version with prefix $2 (GLIBC_, GLIBCXX_) that $1 requires
# (`readelf -V` version needs) or defines (`readelf -V` version definitions).
max_version() {
  readelf -V "$1" | grep -oE "Name: $2[0-9.]+" | sed "s/Name: $2//" | sort -V | tail -1
}

in_rootfs() {
  local dir
  for dir in $SYSTEM_DIRS; do
    if [ -e "$ROOTFS/$dir/$1" ]; then
      echo "$ROOTFS/$dir/$1"
      return 0
    fi
  done
  return 1
}

copy_lib() {
  # $1 source path (may be a symlink), $2 destination directory, $3 soname.
  cp -L "$1" "$2/$3"
  echo "  $3 <- $1" >&2
}

QUEUE=()
declare -A SEEN=()
COPIED=()

resolve() {
  local name=$1 src
  [ -n "${SEEN[$name]:-}" ] && return 0
  SEEN[$name]=1
  if in_rootfs "$name" >/dev/null; then
    return 0
  fi
  case "$DRIVER_LIBS" in *" $name "*) return 0 ;; esac
  for pair in "$CUDA_LIBDIR:usr/local/cuda/lib64" "$CUDNN_LIBDIR:usr/lib/$MULTIARCH" "$BLAS_LIBDIR:opt/mlxcel/lib"; do
    src=${pair%%:*}/$name
    if [ -e "$src" ]; then
      copy_lib "$src" "$ROOTFS/${pair#*:}" "$name"
      COPIED+=("$ROOTFS/${pair#*:}/$name")
      QUEUE+=("$ROOTFS/${pair#*:}/$name")
      return 0
    fi
  done
  echo "error: no provider for $name (not in the rootfs, the driver set, CUDA, cuDNN or OpenBLAS)" >&2
  exit 1
}

for bin in "$@"; do
  QUEUE+=("$bin")
done

# Split DLOPEN_LIBS on spaces without expanding the globs against the
# current directory; they are expanded per library directory below.
set -f
read -r -a DLOPEN_PATTERNS <<<"${DLOPEN_LIBS:-}"
set +f
for pattern in "${DLOPEN_PATTERNS[@]}"; do
  matched=0
  for dir in "$CUDA_LIBDIR" "$CUDNN_LIBDIR"; do
    for path in "$dir"/$pattern; do
      [ -e "$path" ] || continue
      # Take a file only under its own soname, so a glob that also matches
      # libfoo.so.9.14.0 and the libfoo.so development link copies it once.
      soname=$(readelf -d "$path" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')
      [ "$soname" = "$(basename "$path")" ] || continue
      matched=1
      resolve "$soname"
    done
  done
  if [ "$matched" -eq 0 ]; then
    echo "error: DLOPEN_LIBS entry $pattern matches nothing" >&2
    exit 1
  fi
done

i=0
while [ "$i" -lt "${#QUEUE[@]}" ]; do
  for name in $(needed "${QUEUE[$i]}"); do
    resolve "$name"
  done
  i=$((i + 1))
done

# Symbol-version guard: every binary and copied library must run on the
# rootfs's glibc and libstdc++, so a release built on a newer distribution
# fails here instead of at container start.
libc=$(in_rootfs libc.so.6)
libstdcxx=$(in_rootfs libstdc++.so.6)
have_glibc=$(max_version "$libc" GLIBC_)
have_glibcxx=$(max_version "$libstdcxx" GLIBCXX_)
for file in "$@" "${COPIED[@]}"; do
  want_glibc=$(max_version "$file" GLIBC_ || true)
  want_glibcxx=$(max_version "$file" GLIBCXX_ || true)
  for check in "GLIBC_:$want_glibc:$have_glibc" "GLIBCXX_:$want_glibcxx:$have_glibcxx"; do
    IFS=: read -r prefix want have <<<"$check"
    [ -n "$want" ] || continue
    if [ "$(printf '%s\n%s\n' "$want" "$have" | sort -V | tail -1)" != "$have" ]; then
      echo "error: $file needs ${prefix}$want but the rootfs provides ${prefix}$have; build this architecture on a newer Ubuntu (see the UBUNTU_VERSION build arguments in docker/Dockerfile.cuda)" >&2
      exit 1
    fi
  done
done

echo "rootfs glibc ${have_glibc}, libstdc++ GLIBCXX_${have_glibcxx}; copied ${#COPIED[@]} libraries" >&2
