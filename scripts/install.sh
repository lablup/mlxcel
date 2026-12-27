#!/bin/sh
# One-line installer for the prebuilt Linux CUDA and ROCm archives.
#
#   curl -fsSL https://github.com/lablup/mlxcel/releases/latest/download/install.sh | sh
#
# Detects the host architecture and the GPU stack, downloads the matching
# `mlxcel` and `mlxcel-server` archives with their `.sha256` files, verifies
# both, and installs them under a user prefix:
#
#   <prefix>/lib/mlxcel/{bin,include}   the unpacked archives
#   <prefix>/bin/mlxcel[-server]        links into that directory
#
# The archives stay in their own directory because the CUDA binaries compile
# kernels at run time from the headers in `../include` next to their real
# `bin/` directory. The binary alone cannot run a quantized model.
#
# Fails closed: nothing is installed when a checksum does not match, or when
# the host has no supported GPU stack.
#
# Environment overrides:
#   MLXCEL_VERSION        release tag to install (default: latest)
#   MLXCEL_INSTALL_DIR    install prefix (default: $HOME/.local)
#   MLXCEL_GPU_STACK      cuda | rocm (default: detected)
#   MLXCEL_SKIP_PREREQS   set to 1 to skip the runtime prerequisite report
#
# Requires curl or wget, unzip or python3, and sha256sum or shasum.

set -eu

REPO="lablup/mlxcel"
VERSION="${MLXCEL_VERSION:-latest}"
PREFIX="${MLXCEL_INSTALL_DIR:-${HOME:-}/.local}"
# Prefix of system paths in the probes. For the tests.
PROBE_ROOT="${MLXCEL_INSTALL_PROBE_ROOT:-}"
MARKER=".installed-by-mlxcel-install-sh"

download_dir=""
stage=""
app=""

die() {
    printf 'install.sh: error: %s\n' "$*" >&2
    exit 1
}

log() {
    printf 'install.sh: %s\n' "$*"
}

have() {
    command -v "$1" >/dev/null 2>&1
}

cleanup() {
    # An interrupted swap leaves the previous install only in the stage.
    if [ -n "$stage" ] && [ -d "$stage/old" ] && [ ! -e "$app" ]; then
        mv "$stage/old" "$app" || return
    fi
    [ -z "$download_dir" ] || rm -rf "$download_dir"
    [ -z "$stage" ] || rm -rf "$stage"
}

# --- host detection -------------------------------------------------------

detect_arch() {
    os="$(uname -s)"
    [ "$os" = "Linux" ] || die "this installer supports Linux only (found $os)"
    machine="$(uname -m)"
    case "$machine" in
        x86_64 | amd64) printf 'x86_64' ;;
        aarch64 | arm64) printf 'aarch64' ;;
        *) die "unsupported architecture '$machine'" ;;
    esac
}

# rocminfo needs HSA, not HIP. Look for the library the archives need;
# runtime packages may ship only the versioned name.
probe_hip_dir() {
    for lib in "$1"/libamdhip64.so "$1"/libamdhip64.so.[0-9]*; do
        if [ -f "$lib" ]; then
            printf '%s' "${1%/}"
            return 0
        fi
    done
    return 1
}

find_hip_dir() {
    # LD_LIBRARY_PATH takes precedence over the archive's /opt/rocm RUNPATH.
    paths="${LD_LIBRARY_PATH:-}:"
    while [ -n "$paths" ]; do
        dir="${paths%%:*}"
        paths="${paths#*:}"
        [ -n "$dir" ] && probe_hip_dir "$dir" && return 0
    done
    if [ -n "${ROCM_PATH:-}" ]; then
        probe_hip_dir "$ROCM_PATH/lib" && return 0
    fi
    # Distribution packages can install HIP into the system library path.
    for dir in /opt/rocm/lib /usr/local/lib/x86_64-linux-gnu /usr/local/lib /usr/local/lib64 \
        /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/lib /lib; do
        probe_hip_dir "$PROBE_ROOT$dir" && return 0
    done
    return 1
}

detect_gpu_stack() {
    case "${MLXCEL_GPU_STACK:-}" in
        cuda | rocm) printf '%s' "$MLXCEL_GPU_STACK"; return 0 ;;
        "") ;;
        *) die "MLXCEL_GPU_STACK must be 'cuda' or 'rocm' (got '$MLXCEL_GPU_STACK')" ;;
    esac
    if [ -e "$PROBE_ROOT/proc/driver/nvidia/version" ] \
        || { have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; }; then
        printf 'cuda'
    elif find_hip_dir >/dev/null; then
        printf 'rocm'
    elif [ -d "$PROBE_ROOT/sys/module/amdgpu" ]; then
        # Every AMD desktop loads this module, with or without ROCm.
        die "no supported GPU stack detected: the amdgpu driver is loaded, but the ROCm 10 runtime (libamdhip64) is missing. Install ROCm, or set MLXCEL_GPU_STACK=rocm to install anyway"
    else
        die "no supported GPU stack detected: found neither an NVIDIA driver nor a ROCm 10 runtime. There is no CPU-only archive to install"
    fi
}

# The CLI archive for an architecture and GPU stack, as release.yml names it.
cli_asset_name() {
    case "$1-$2" in
        x86_64-cuda | aarch64-cuda) printf 'mlxcel-linux-%s-cuda13' "$1" ;;
        x86_64-rocm) printf 'mlxcel-linux-x86_64-rocm' ;;
        *) die "no ROCm release archive for architecture '$1' (x86_64 only)" ;;
    esac
}

# --- download and verify --------------------------------------------------

download() {
    if have curl; then
        curl --proto '=https' -fsSL --retry 3 -o "$2" "$1"
    else
        wget -q -O "$2" "$1"
    fi || die "failed to download $1"
}

sha256_of() {
    if have sha256sum; then
        sha256sum "$1"
    else
        shasum -a 256 "$1"
    fi
}

fetch_verified() {
    log "downloading $1.zip"
    download "$base_url/$1.zip" "$download_dir/$1.zip"
    download "$base_url/$1.zip.sha256" "$download_dir/$1.zip.sha256"
    expected=""
    read -r expected _ < "$download_dir/$1.zip.sha256" || true
    [ -n "$expected" ] || die "empty checksum file for $1.zip"
    actual="$(sha256_of "$download_dir/$1.zip")"
    actual="${actual%% *}"
    [ "$actual" = "$expected" ] \
        || die "checksum mismatch for $1.zip: expected $expected, got $actual"
}

extract() {
    if have unzip; then
        unzip -q "$1" -d "$2"
    else
        python3 -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$1" "$2"
    fi || die "failed to extract $(basename "$1")"
}

# --- runtime prerequisites ------------------------------------------------

# What the installed binaries still lack on this host, one item per line. The
# loader names the libraries, so the list follows the archive, not this file.
missing_prerequisites() {
    if have ldd; then
        for bin in "$app/bin/mlxcel" "$app/bin/mlxcel-server"; do
            LC_ALL=C ldd "$bin" 2>&1 || true
        done | sed -n \
            -e "s/^.*version \`\\(GLIBC[A-Z]*_[0-9.]*\\)' not found.*$/\\1 (this system's C or C++ library is older than the release needs)/p" \
            -e 's/^[[:space:]]*\([^[:space:]]*\) => not found.*$/\1/p' | sort -u
    fi
    if [ "$1" = "cuda" ]; then
        [ -e "$PROBE_ROOT/proc/driver/nvidia/version" ] || have nvidia-smi \
            || printf 'NVIDIA driver\n'
        cuda="${CUDA_HOME:-${CUDA_PATH:-$PROBE_ROOT/usr/local/cuda}}"
        [ -e "$cuda/include/cuda_fp16.h" ] \
            || printf 'CUDA 13 toolkit headers (%s/include; set CUDA_HOME if they are elsewhere)\n' "$cuda"
    else
        # Match the Linux JIT: explicit roots, then include/ beside the
        # loaded HIP library when it has hip_runtime.h, then /opt/rocm.
        rocm="${ROCM_HOME:-${ROCM_PATH:-}}"
        if [ -z "$rocm" ]; then
            hip_dir="$(find_hip_dir || true)"
            case "$hip_dir" in
                /*) [ -f "${hip_dir%/*}/include/hip/hip_runtime.h" ] && return 0 ;;
            esac
            rocm="$PROBE_ROOT/opt/rocm"
        fi
        [ -f "$rocm/include/hip/hip_runtime.h" ] \
            || printf 'ROCm 10 hipRTC headers (%s/include)\n' "$rocm"
    fi
}

report_prerequisites() {
    missing="$(missing_prerequisites "$1")"
    [ -n "$missing" ] || return 0
    log "mlxcel will not run until these runtime prerequisites are installed:"
    printf '%s\n' "$missing" | sed 's/^/  - /'
    if [ "$1" = "cuda" ]; then
        log "needed for CUDA: the NVIDIA driver, the CUDA 13 toolkit, cuDNN 9 and OpenBLAS (libopenblas0)"
    else
        log "needed for ROCm: the ROCm 10 runtime and OpenBLAS (libopenblas0)"
    fi
    log "see https://github.com/$REPO/blob/main/docs/installation.md"
}

# --- install --------------------------------------------------------------

link_binary() {
    target="../lib/mlxcel/bin/$1"
    # A relative link resolves from the real bin directory, which is elsewhere
    # when bin is itself a link.
    [ ! -L "$PREFIX/bin" ] || target="$app/bin/$1"
    # Rename a new link over the old name, so the name never goes missing.
    ln -s "$target" "$stage/$1"
    mv -f "$stage/$1" "$PREFIX/bin/$1"
}

main() {
    arch="$(detect_arch)"
    stack="$(detect_gpu_stack)"
    cli_asset="$(cli_asset_name "$arch" "$stack")"
    server_asset="mlxcel-server-${cli_asset#mlxcel-}"

    have curl || have wget || die "neither curl nor wget is available"
    have unzip || have python3 || die "neither unzip nor python3 is available"
    have sha256sum || have shasum || die "neither sha256sum nor shasum is available"

    case "$PREFIX" in
        /.local) die "HOME is not set; set MLXCEL_INSTALL_DIR" ;;
        /*) ;;
        *) PREFIX="$(pwd)/$PREFIX" ;;
    esac
    app="$PREFIX/lib/mlxcel"
    if [ -e "$app" ] && [ ! -e "$app/$MARKER" ]; then
        die "$app exists and was not created by this installer; move it away or set MLXCEL_INSTALL_DIR"
    fi
    for bin in mlxcel mlxcel-server; do
        [ ! -d "$PREFIX/bin/$bin" ] || die "$PREFIX/bin/$bin is a directory"
    done

    if [ "$VERSION" = "latest" ]; then
        base_url="https://github.com/$REPO/releases/latest/download"
    else
        base_url="https://github.com/$REPO/releases/download/$VERSION"
    fi

    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    download_dir="$(mktemp -d)"
    fetch_verified "$cli_asset"
    fetch_verified "$server_asset"

    mkdir -p "$PREFIX/bin" "$PREFIX/lib"
    # Beside the target, so that the swap below is two renames.
    stage="$(mktemp -d "$PREFIX/lib/.mlxcel-install.XXXXXX")"
    for asset in "$cli_asset" "$server_asset"; do
        extract "$download_dir/$asset.zip" "$stage"
        rm -f "$download_dir/$asset.zip"
    done
    for bin in "$cli_asset/bin/mlxcel" "$server_asset/bin/mlxcel-server"; do
        [ -f "$stage/$bin" ] || die "the archive does not contain $bin"
        chmod 755 "$stage/$bin"
    done
    # Both archives carry the same headers; the server adds only its binary.
    new="$stage/$cli_asset"
    mv "$stage/$server_asset/bin/mlxcel-server" "$new/bin/"
    : > "$new/$MARKER"

    if [ -e "$app" ]; then
        mv "$app" "$stage/old"
    fi
    mv "$new" "$app"
    link_binary mlxcel
    link_binary mlxcel-server

    log "installed mlxcel and mlxcel-server ($cli_asset, $VERSION) into $app"
    case ":${PATH}:" in
        *":$PREFIX/bin:"*) ;;
        *) log "add $PREFIX/bin to PATH" ;;
    esac
    [ "${MLXCEL_SKIP_PREREQS:-0}" = "1" ] || report_prerequisites "$stack"
}

main "$@"
