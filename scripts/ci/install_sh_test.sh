#!/usr/bin/env bash
# Deterministic coverage for scripts/install.sh (issue #3918).
#
# Every case runs the real installer against fixture archives served from a
# temp directory. PATH holds only shims and links to the tools the installer
# may use, and all system paths used for detection are under a fixture
# root, so the GPU stack of the host running the test does not matter. The
# fixture zips have the layout release.yml packages: `<asset>/bin/<binary>`,
# and for CUDA also `<asset>/include/{cccl,cute,cutlass}`.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
under_test="$repo_root/scripts/install.sh"
# The shell to run the installer with; /bin/sh is dash on Debian and Ubuntu.
SH_BIN="$(type -P "${SH_BIN:-sh}")"

work="$(mktemp -d "${TMPDIR:-/tmp}/install-sh-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

passes=0
failures=0
check() {
    local label="$1"
    shift
    if "$@"; then
        printf 'ok   %s\n' "$label"
        passes=$((passes + 1))
    else
        printf 'FAIL %s (status=%s)\n%s\n' "$label" "$status" "$out"
        failures=$((failures + 1))
    fi
}

# --- fixture release assets ------------------------------------------------

sha256_line() {
    if command -v sha256sum >/dev/null 2>&1; then
        (cd "$release" && sha256sum "$1")
    else
        (cd "$release" && shasum -a 256 "$1")
    fi
}

release="$work/release"
mkdir -p "$release"

# mk_zip <asset> <binary> <version>
mk_zip() {
    local stage="$work/zip/$1"
    rm -rf "$work/zip"
    mkdir -p "$stage/bin"
    printf '#!/bin/sh\necho "%s %s"\n' "$1" "$3" > "$stage/bin/$2"
    chmod +x "$stage/bin/$2"
    case "$1" in
        *cuda13)
            mkdir -p "$stage/include/cccl/cuda" "$stage/include/cute" "$stage/include/cutlass"
            : > "$stage/include/cutlass/cutlass.h"
            : > "$stage/include/cute/only-in-$3.hpp"
            ;;
        *) : > "$stage/BUILD_INFO.txt" ;;
    esac
    rm -f "$release/$1.zip"
    (cd "$work/zip" && zip -rq "$release/$1.zip" "$1")
    sha256_line "$1.zip" > "$release/$1.zip.sha256"
}

mk_release() {
    local target
    for target in linux-x86_64-cuda13 linux-aarch64-cuda13 linux-x86_64-rocm; do
        mk_zip "mlxcel-$target" mlxcel "$1"
        mk_zip "mlxcel-server-$target" mlxcel-server "$1"
    done
}
mk_release v1

# --- PATH ------------------------------------------------------------------

tools="$work/tools"
mkdir -p "$tools"
for tool in sh dash env cat cp mv rm ln mkdir mktemp chmod basename sed sort \
            unzip python3 sha256sum shasum perl kill; do
    path="$(type -P "$tool" || true)"
    [ -z "$path" ] || ln -s "$path" "$tools/$tool"
done

cat > "$tools/uname" <<'SHIM'
#!/bin/sh
case "$1" in
    -m) echo "${FAKE_UNAME_M:-x86_64}" ;;
    *) echo "${FAKE_UNAME_S:-Linux}" ;;
esac
SHIM
cat > "$tools/curl" <<SHIM
#!/bin/sh
echo "\$*" >> "$work/curl.log"
while [ \$# -gt 0 ]; do
    case "\$1" in
        -o) out="\$2"; shift 2 ;;
        --proto | --retry) shift 2 ;;
        -*) shift ;;
        *) url="\$1"; shift ;;
    esac
done
name="\${url##*/}"
if [ "\$name" = "\${FAKE_INTERRUPT_AT:-}" ]; then
    kill -TERM "\$PPID"
    exit 0
fi
[ -f "$release/\$name" ] || { echo "curl: 404 \$url" >&2; exit 22; }
cp "$release/\$name" "\$out"
SHIM
cat > "$tools/ldd" <<'SHIM'
#!/bin/sh
[ -z "${FAKE_LDD:-}" ] || cat "$FAKE_LDD"
SHIM
chmod +x "$tools/uname" "$tools/curl" "$tools/ldd"

# A CUDA and a ROCm host with everything installed, an AMD desktop without
# ROCm, and a host with no GPU.
hosts="$work/hosts"
mkdir -p "$hosts/cuda/proc/driver/nvidia" "$hosts/cuda/usr/local/cuda/include" \
    "$hosts/rocm/opt/rocm/lib" "$hosts/rocm/opt/rocm/include/hip" "$hosts/rocm/sys/module/amdgpu" \
    "$hosts/amdgpu/sys/module/amdgpu" "$hosts/none" "$work/home"
: > "$hosts/cuda/proc/driver/nvidia/version"
: > "$hosts/cuda/usr/local/cuda/include/cuda_fp16.h"
: > "$hosts/rocm/opt/rocm/lib/libamdhip64.so.7"
: > "$hosts/rocm/opt/rocm/include/hip/hip_runtime.h"

# run <prefix> <host> [VAR=value...]; sets `out`, `status` and `prefix`.
run() {
    prefix="$work/$1"
    local host="$2"
    shift 2
    status=0
    out="$(env -i PATH="$tools" HOME="$work/home" TMPDIR="$work" \
        MLXCEL_INSTALL_PROBE_ROOT="$hosts/$host" MLXCEL_INSTALL_DIR="$prefix" "$@" \
        "$SH_BIN" "$under_test" 2>&1)" || status=$?
}

says() { [[ "$out" == *"$1"* ]]; }
is_version() {
    [ "$status" -eq 0 ] \
        && [ "$("$prefix/bin/mlxcel")" = "mlxcel-$1" ] \
        && [ "$("$prefix/bin/mlxcel-server")" = "mlxcel-server-$1" ]
}
# No binary, no app directory and no staging leftovers.
nothing_installed() {
    [ "$status" -ne 0 ] && [ ! -e "$prefix/bin/mlxcel" ] && [ ! -e "$prefix/bin/mlxcel-server" ] \
        && { [ ! -d "$prefix/lib" ] || [ -z "$(ls -A "$prefix/lib")" ]; }
}
refused() { nothing_installed && says "$1"; }
no_leftovers() {
    [ "$(ls -A "$prefix/lib")" = "mlxcel" ] && ! compgen -G "$work/tmp.*" >/dev/null
}
# Where the CUDA JIT looks: `../include` of the executable's real directory.
finds_jit_headers() {
    local bin
    for bin in mlxcel mlxcel-server; do
        [ -f "$(dirname "$(realpath "$prefix/bin/$bin")")/../include/cutlass/cutlass.h" ] || return 1
    done
}
links_are_relative() {
    local bin
    for bin in mlxcel mlxcel-server; do
        [ "$(readlink "$prefix/bin/$bin")" = "../lib/mlxcel/bin/$bin" ] || return 1
    done
}

# --- install per platform ---------------------------------------------------

run cuda cuda
check "cuda x86_64 is detected and installed" is_version "linux-x86_64-cuda13 v1"
check "the CUDA JIT headers sit next to the real binaries" finds_jit_headers
check "a regular bin gets relative links" links_are_relative
check "no temporary files stay behind" no_leftovers
check "a complete host gets no prerequisite report" eval '! says prerequisites'
check "downloads are restricted to https" grep -q -- '--proto =https' "$work/curl.log"
check "the default is the latest release" grep -q 'releases/latest/download/mlxcel-linux' "$work/curl.log"

run cuda-arm cuda FAKE_UNAME_M=aarch64 MLXCEL_VERSION=v9.9.9
check "cuda aarch64 installs the aarch64 archives" is_version "linux-aarch64-cuda13 v1"
check "MLXCEL_VERSION selects the tag" grep -q 'releases/download/v9.9.9/mlxcel-linux' "$work/curl.log"

# A bin that is itself a link: `..` from there is another tree, without a
# lib/mlxcel. Both paths have a space.
mkdir -p "$work/linked bin" "$work/other tools/bin"
ln -s "$work/other tools/bin" "$work/linked bin/bin"
run "linked bin" cuda
check "both CUDA binaries run through a linked bin" is_version "linux-x86_64-cuda13 v1"
check "the CUDA JIT headers are found through a linked bin" finds_jit_headers

run rocm rocm
check "rocm is detected from the versioned runtime library" is_version "linux-x86_64-rocm v1"

run rocm-path amdgpu ROCM_PATH="$hosts/rocm/opt/rocm"
check "ROCM_PATH locates a non-default runtime" is_version "linux-x86_64-rocm v1"
check "hipRTC finds the headers under ROCM_PATH" eval '! says "hipRTC headers"'

run rocm-bundle amdgpu LD_LIBRARY_PATH="$work/empty:$hosts/rocm/opt/rocm/lib"
check "a runtime bundle on LD_LIBRARY_PATH is detected" is_version "linux-x86_64-rocm v1"
check "hipRTC finds the bundle's own headers" eval '! says "hipRTC headers"'

run rocm-explicit amdgpu ROCM_PATH="$work/empty" LD_LIBRARY_PATH="$hosts/rocm/opt/rocm/lib"
check "the bundle still supplies HIP with explicit headers" is_version "linux-x86_64-rocm v1"
check "ROCM_PATH takes precedence over the bundle headers" says "$work/empty/include"

run rocm-override amdgpu ROCM_HOME="$work/empty" ROCM_PATH="$hosts/rocm/opt/rocm"
check "an explicit ROCM_HOME takes precedence over ROCM_PATH" says "$work/empty/include"

# Distribution packages can put HIP in the system library path without /opt/rocm.
mkdir -p "$hosts/fedora/usr/lib64" "$hosts/fedora/usr/include/hip"
: > "$hosts/fedora/usr/lib64/libamdhip64.so.7"
: > "$hosts/fedora/usr/include/hip/hip_runtime.h"
run rocm-system fedora
check "a system HIP runtime is detected" is_version "linux-x86_64-rocm v1"
check "hipRTC finds the system runtime's headers" eval '! says "hipRTC headers"'

mkdir -p "$hosts/local/usr/local/lib" "$hosts/local/usr/local/include/hip"
: > "$hosts/local/usr/local/lib/libamdhip64.so.7"
: > "$hosts/local/usr/local/include/hip/hip_runtime.h"
run rocm-local local
check "a local HIP runtime is detected" is_version "linux-x86_64-rocm v1"
check "hipRTC finds the local runtime's headers" eval '! says "hipRTC headers"'

mkdir -p "$hosts/multiarch/usr/local/lib/x86_64-linux-gnu"
: > "$hosts/multiarch/usr/local/lib/x86_64-linux-gnu/libamdhip64.so.7"
run rocm-multiarch multiarch ROCM_PATH="$hosts/multiarch/usr/local"
check "a local multiarch HIP runtime is detected" is_version "linux-x86_64-rocm v1"

mkdir -p "$hosts/runtime/opt/rocm/lib"
: > "$hosts/runtime/opt/rocm/lib/libamdhip64.so.7"
run rocm-runtime runtime
check "automatic detection accepts a runtime without headers" is_version "linux-x86_64-rocm v1"
check "a runtime alone is not enough to compile kernels" says "hipRTC headers"

run rocm-arm rocm FAKE_UNAME_M=aarch64
check "rocm aarch64 has no archive" refused "no ROCm release archive"

run darwin cuda FAKE_UNAME_S=Darwin
check "a non-Linux host is refused" refused "supports Linux only"

run bad-stack cuda MLXCEL_GPU_STACK=metal
check "an unknown MLXCEL_GPU_STACK is refused" refused "must be 'cuda' or 'rocm'"

# --- no supported GPU stack -------------------------------------------------

run none none
check "a host without a GPU stack is refused" refused "neither an NVIDIA driver nor a ROCm 10 runtime"

run amdgpu amdgpu
check "amdgpu without ROCm is refused and names ROCm" refused "ROCm 10 runtime (libamdhip64) is missing"

# rocminfo can enumerate GPU agents with just the HSA runtime, without HIP.
mkdir -p "$work/hsa"
printf '#!/bin/sh\necho "  Name: gfx1151"\n' > "$work/hsa/rocminfo"
chmod +x "$work/hsa/rocminfo"
: > "$work/curl.log"
run hsa-only amdgpu PATH="$work/hsa:$tools"
check "rocminfo without HIP is refused" refused "ROCm 10 runtime (libamdhip64) is missing"
check "no download starts without HIP" test ! -s "$work/curl.log"

run amdgpu-forced amdgpu MLXCEL_GPU_STACK=rocm
check "MLXCEL_GPU_STACK overrides the detection" is_version "linux-x86_64-rocm v1"
check "missing hipRTC headers are named" says "hipRTC headers"

# --- prerequisites ----------------------------------------------------------

cat > "$work/ldd.txt" <<'LDD'
/x/bin/mlxcel: /lib/x86_64-linux-gnu/libm.so.6: version `GLIBC_2.43' not found (required by /x/bin/mlxcel)
	libcudnn.so.9 => not found
	libc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000000000)
LDD
run prereqs none MLXCEL_GPU_STACK=cuda FAKE_LDD="$work/ldd.txt"
check "libraries the loader cannot find are named" says "  - libcudnn.so.9"
check "a too old C library is named" says "  - GLIBC_2.43 (this system"
check "a missing driver and toolkit are named" eval 'says "  - NVIDIA driver" && says "CUDA 13 toolkit headers"'
check "libraries that resolve are not reported" eval '! says libc.so.6'

run prereqs-skipped none MLXCEL_GPU_STACK=cuda MLXCEL_SKIP_PREREQS=1
check "MLXCEL_SKIP_PREREQS=1 drops the report" eval '! says prerequisites'

# --- failures leave nothing, or the previous install ------------------------

for bad in mlxcel-linux-x86_64-cuda13 mlxcel-server-linux-x86_64-cuda13; do
    printf '%064d  %s.zip\n' 0 "$bad" > "$release/$bad.zip.sha256"
    run "badsum-$bad" cuda
    check "a checksum mismatch on $bad installs nothing" refused "checksum mismatch"
    : > "$release/$bad.zip.sha256"
    run "nosum-$bad" cuda
    check "an empty checksum file for $bad installs nothing" refused "empty checksum file"
    sha256_line "$bad.zip" > "$release/$bad.zip.sha256"
done

run interrupted cuda FAKE_INTERRUPT_AT=mlxcel-server-linux-x86_64-cuda13.zip
check "SIGTERM stops the install" eval 'nothing_installed && [ "$status" -eq 143 ]'

mk_release v2
run cuda cuda FAKE_INTERRUPT_AT=mlxcel-server-linux-x86_64-cuda13.zip
status=0
check "an interrupted upgrade keeps the old version" is_version "linux-x86_64-cuda13 v1"
run cuda cuda
check "an upgrade installs the new version" is_version "linux-x86_64-cuda13 v2"
check "an upgrade drops the old release's headers" \
    test ! -e "$prefix/lib/mlxcel/include/cute/only-in-v1.hpp"
check "an upgrade keeps the CUDA JIT headers next to the real binaries" finds_jit_headers
check "an upgrade keeps the links of a regular bin relative" links_are_relative
check "an upgrade leaves no temporary files" no_leftovers

run "linked bin" cuda
check "an upgrade through a linked bin installs the new version" is_version "linux-x86_64-cuda13 v2"
check "an upgrade through a linked bin keeps the CUDA JIT headers" finds_jit_headers

mkdir -p "$work/foreign/lib/mlxcel"
: > "$work/foreign/lib/mlxcel/mine"
run foreign cuda
check "a lib/mlxcel from elsewhere is left alone" \
    eval '[ "$status" -ne 0 ] && says "not created by this installer" && [ -e "$prefix/lib/mlxcel/mine" ]'

printf '\n%d passed, %d failed\n' "$passes" "$failures"
[ "$failures" -eq 0 ]
