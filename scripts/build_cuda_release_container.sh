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

# Builds the Linux x86_64 CUDA release binaries on Ubuntu 24.04 (issue #4556),
# in the container of docker/Dockerfile.cuda-build, so that they need glibc
# 2.39 whatever distribution the machine itself runs.
#
#   CARGO_TARGET_DIR=<dir> scripts/build_cuda_release_container.sh [cargo build arguments]
#
# Without arguments it runs `cargo build --release --features cuda --locked`.
# Needs Docker and rustup, no GPU. The checkout, the target directory and the
# Rust installation are mounted at their own paths and written as the calling
# user, so later steps on the machine use the build tree as if it had been
# built there. Do not share the target directory with a build made outside the
# container: cargo would reuse C++ objects compiled against the newer glibc.
#
# CUDA_BUILD_IMAGE_TAG names the local image (default: mlxcel-cuda-build).

set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="${CUDA_BUILD_IMAGE_TAG:-mlxcel-cuda-build}"
target="${CARGO_TARGET_DIR:-$repo/target/cuda-container}"
cargo_home="${CARGO_HOME:-$HOME/.cargo}"
rustup_home="${RUSTUP_HOME:-$HOME/.rustup}"

if ! docker info >/dev/null 2>&1; then
  echo "error: Docker is not usable by $(id -un); the x86_64 CUDA release is built in a container (issue #4556)" >&2
  docker info 2>&1 | tail -3 >&2
  exit 1
fi
for dir in "$cargo_home" "$rustup_home"; do
  if [ ! -d "$dir" ]; then
    echo "error: $dir does not exist; install Rust with rustup first" >&2
    exit 1
  fi
done
mkdir -p "$target"
target="$(cd "$target" && pwd)"

docker build --pull -t "$image" - < "$repo/docker/Dockerfile.cuda-build"

# Under rootless Docker the container's root is the calling user.
user="$(id -u):$(id -g)"
if docker info --format '{{.SecurityOptions}}' | grep -q rootless; then
  user=0:0
fi

# --init forwards a stop signal to cargo, which as process 1 would ignore it
# and keep building after a cancelled job.
args=(--rm --init --user "$user" --workdir "$repo")
mount() { args+=(--mount "type=bind,source=$1,target=$1"); }
mount "$repo"
mount "$target"
mount "$cargo_home"
mount "$rustup_home"
# A linked worktree keeps its git data outside the checkout.
git_dir="$(cd "$repo" && cd "$(git rev-parse --git-common-dir)" && pwd)"
case "$git_dir/" in "$repo"/*) ;; *) mount "$git_dir" ;; esac

args+=(
  --env HOME=/tmp
  --env "CARGO_HOME=$cargo_home"
  --env "RUSTUP_HOME=$rustup_home"
  --env "CARGO_TARGET_DIR=$target"
  --env "PATH=$cargo_home/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
# Settings that change the build, taken from the caller when set.
for name in MLX_CUDA_ARCHITECTURES MLXCEL_CXX_MARCH MLXCEL_REQUIRE_WEBUI_BUNDLE \
  RUSTFLAGS RUSTUP_TOOLCHAIN CARGO_BUILD_JOBS CARGO_TERM_COLOR; do
  if [ -n "${!name+x}" ]; then args+=(--env "$name"); fi
done

if [ "$#" -eq 0 ]; then set -- --release --features cuda --locked; fi
echo "Building in $image ($(docker run --rm "$image" sh -c '. /etc/os-release; echo "$PRETTY_NAME"; ldd --version | head -n 1' | tr '\n' ' ')): cargo build $*"
exec docker run "${args[@]}" "$image" cargo build "$@"
