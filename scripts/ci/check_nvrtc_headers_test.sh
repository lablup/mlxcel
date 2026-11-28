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

# Deterministic coverage for scripts/ci/check_nvrtc_headers.py.
#
# A guard that only ever passes proves nothing. The static cases build a
# throwaway root with the four kinds of JIT source the checker reads and assert
# the exit status and the line the operator is supposed to read. They run
# anywhere.
#
# The NVRTC cases run where the checker's own prerequisites exist (libnvrtc, a
# CUDA toolkit and a CUDA build tree under target/) and are skipped with a
# notice elsewhere. The one that matters most takes the real tree and removes
# the cuda_runtime.h stand-in from jit_module.cpp: no source of ours names that
# header, the bundled CUTLASS does, so only a real compile against the
# allow-listed headers can see it. That is the defect issue #3538 fixed.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
under_test="$script_dir/check_nvrtc_headers.py"
overlay="src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda"

work="$(mktemp -d "${TMPDIR:-/tmp}/nvrtc-headers-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

failures=0

# write_root <dir> <device include> <prelude include> <kernel include> [headers]
# Builds a root whose device header, custom-kernel prelude and kernel header
# literal each carry one include line, plus a Metal literal that must be
# ignored. [headers] replaces the g_headers body to break the table pairing.
write_root() {
  local root="$1" device_inc="$2" prelude_inc="$3" kernel_inc="$4"
  local headers="${5-    jit_source_utils,}"
  mkdir -p "$root/$overlay/device" "$root/src/lib/mlxcel-core/cpp"
  printf '#pragma once\n%s\n' "$device_inc" > "$root/$overlay/device/utils.cuh"
  cat > "$root/$overlay/jit_module.cpp" <<CPP
#define INCLUDE_PREFIX "mlx/backend/cuda/device/"
constexpr const char* g_include_names[] = {
    INCLUDE_PREFIX "utils.cuh",
};
constexpr const char* g_headers[] = {
$headers
};
CPP
  cat > "$root/$overlay/compiled.cpp" <<'CPP'
constexpr const char* g_jit_includes = R"(
#include "mlx/backend/cuda/device/utils.cuh"
)";
CPP
  cat > "$root/$overlay/custom_kernel.cpp" <<CPP
constexpr const char* default_header = R"(
#include "mlx/backend/cuda/device/utils.cuh"
$prelude_inc
)";
CPP
  cat > "$root/src/lib/mlxcel-core/cpp/kernels.cpp" <<CPP
static const char* METAL_SOURCE = R"(
#include <metal_stdlib>
)";
static const char* CUDA_HEADER = R"(
#include "mlx/backend/cuda/device/utils.cuh"
$kernel_inc
)";
CPP
}

# expect <name> <status> <needle> <checker args...>
expect() {
  local name="$1" want="$2" needle="$3"
  shift 3
  local out status=0
  out="$(python3 "$under_test" "$@" 2>&1)" || status=$?
  if [ "$status" -ne "$want" ]; then
    echo "FAIL $name: exit $status, expected $want"
    printf '%s\n' "$out" | sed 's/^/    /'
    failures=$((failures + 1))
  elif [ -n "$needle" ] && ! printf '%s\n' "$out" | grep -qF -- "$needle"; then
    echo "FAIL $name: output lacks '$needle'"
    printf '%s\n' "$out" | sed 's/^/    /'
    failures=$((failures + 1))
  else
    echo "ok   $name"
  fi
}

case_root() { echo "$work/$1"; }

write_root "$(case_root clean)" '#include <cuda_fp16.h>' '#include <cuda/std/array>' '#include <cute/tensor.hpp>'
expect "allow-listed, CCCL and CuTe includes pass" 0 "check_nvrtc_headers: OK" \
  --static-only --root "$(case_root clean)"

write_root "$(case_root device)" '#include <cooperative_groups.h>' '' ''
expect "a device header may not include cooperative_groups.h" 1 "device/utils.cuh: includes <cooperative_groups.h>" \
  --static-only --root "$(case_root device)"

write_root "$(case_root prelude)" '' '#include <math_constants.h>' ''
expect "a prelude may not include math_constants.h" 1 "custom_kernel.cpp (default_header): includes <math_constants.h>" \
  --static-only --root "$(case_root prelude)"

write_root "$(case_root kernel)" '' '' '#include <cooperative_groups/reduce.h>'
expect "a kernel header literal may not include cooperative_groups/reduce.h" 1 "kernels.cpp:4: includes <cooperative_groups/reduce.h>" \
  --static-only --root "$(case_root kernel)"

write_root "$(case_root runtime)" '#include <cuda_runtime.h>' '' ''
expect "cuda_runtime.h is refused unless it is embedded" 1 "includes <cuda_runtime.h>" \
  --static-only --root "$(case_root runtime)"

write_root "$(case_root table)" '' '' '' ''
expect "an unpaired embedded-header table is an error, not a pass" 2 "they must pair up" \
  --static-only --root "$(case_root table)"

# Ways an include could slip past a scanner that only knew `R"(` literals. Each
# replaces the kernel source of a clean root with one spelling of the same
# forbidden include; the last keeps the file and adds a .cu beside it.
evade() {
  local name="$1" file="$2" body="$3" root
  root="$(case_root "evade-$name")"
  write_root "$root" '' '' ''
  printf '%s\n' "$body" > "$root/src/lib/mlxcel-core/cpp/$file"
  expect "an include is seen through $name" 1 "includes <cooperative_groups.h>" --static-only --root "$root"
}
evade "a raw string with a digit in its delimiter" kernels.cpp \
  'static const char* H = R"K1(
#include <cooperative_groups.h>
)K1";'
evade "a raw string with a punctuation delimiter" kernels.cpp \
  'static const char* H = R"--(
#include <cooperative_groups.h>
)--";'
evade "an ordinary string literal" kernels.cpp \
  'static const char* H = "#include <cooperative_groups.h>\n";'
evade "include_next" kernels.cpp \
  'static const char* H = R"(
#include_next <cooperative_groups.h>
)";'
evade "a literal that also includes a ROCm header" kernels.cpp \
  'static const char* H = R"(
#include "mlx/backend/rocm/device/utils.hip"
#include <cooperative_groups.h>
)";'
evade "a .cu file" extra.cu \
  'static const char* H = R"(
#include <cooperative_groups.h>
)";'

write_root "$(case_root backend)" '' '' ''
cat > "$(case_root backend)/$overlay/hadamard.cu" <<'CPP'
static const char* program = R"(
#include "mlx/backend/cuda/device/utils.cuh"
#include <math_constants.h>
)";
CPP
expect "a program literal in the CUDA backend is scanned" 1 "hadamard.cu:1: includes <math_constants.h>" \
  --static-only --root "$(case_root backend)"

expect "the repository passes the static layer" 0 "check_nvrtc_headers: OK" --static-only

# NVRTC cases. Ask for one architecture and read the outcome: status 2 with the
# "cannot run" notice means the prerequisites are missing, which skips these
# cases; any other status 2 is a broken check and fails below.
probe_status=0
python3 "$under_test" --require-nvrtc --arch sm_90a > "$work/probe.out" 2>&1 || probe_status=$?
if [ "$probe_status" -eq 2 ] && grep -q "the NVRTC layer cannot run" "$work/probe.out"; then
  echo "skip NVRTC cases: $(grep -m 1 "^check_nvrtc_headers:" "$work/probe.out")"
else
  if [ "$probe_status" -eq 0 ]; then
    echo "ok   the repository passes the NVRTC layer"
  else
    echo "FAIL the repository passes the NVRTC layer: exit $probe_status"
    sed 's/^/    /' "$work/probe.out"
    failures=$((failures + 1))
  fi

  printf '#include <cooperative_groups.h>\n' > "$work/extra_bad.cu"
  expect "NVRTC: a root that reaches cooperative_groups.h fails" 1 "reaches <cooperative_groups.h>" \
    --require-nvrtc --arch sm_90a --extra-root "$work/extra_bad.cu"

  printf '#include <cuda_fp16.h>\n#include <cuComplex.h>\n' > "$work/extra_good.cu"
  expect "NVRTC: a root that needs only allow-listed headers passes" 0 "check_nvrtc_headers: OK" \
    --require-nvrtc --arch sm_90a --extra-root "$work/extra_good.cu"

  # The real tree without the cuda_runtime.h stand-in.
  noshim="$(case_root noshim)"
  mkdir -p "$noshim/$overlay" "$noshim/src/lib/mlxcel-core" "$noshim/src/lib/mlxcelverse"
  cp -R "$repo_root/$overlay/device" "$noshim/$overlay/device"
  cp "$repo_root/$overlay/compiled.cpp" "$repo_root/$overlay/custom_kernel.cpp" "$noshim/$overlay/"
  cp -R "$repo_root/src/lib/mlxcel-core/cpp" "$noshim/src/lib/mlxcel-core/cpp"
  cp -R "$repo_root/src/lib/mlxcelverse/kernels" "$noshim/src/lib/mlxcelverse/kernels"
  grep -v -e '^    "cuda_runtime.h",$' -e 'jit_source_mlxcel_cuda_runtime_shim' \
    "$repo_root/$overlay/jit_module.cpp" > "$noshim/$overlay/jit_module.cpp"
  if cmp -s "$repo_root/$overlay/jit_module.cpp" "$noshim/$overlay/jit_module.cpp"; then
    echo "FAIL the stand-in lines were not found in jit_module.cpp; update this test"
    failures=$((failures + 1))
  fi
  deps_dir="$(sed -n 's/^deps: //p' "$work/probe.out" | head -n 1)"
  if [ -z "$deps_dir" ]; then
    echo "FAIL the probe printed no build tree (deps:) line"
    failures=$((failures + 1))
    deps_dir="$work/missing"
  fi
  expect "NVRTC: without the stand-in, CUTLASS reaches cuda_runtime.h" 1 "reaches <cuda_runtime.h>" \
    --require-nvrtc --arch sm_90a --root "$noshim" --deps-dir "$deps_dir"
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures case(s) failed"
  exit 1
fi
echo "all cases passed"
