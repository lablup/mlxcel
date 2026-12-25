#!/bin/sh
# One-line installer for the prebuilt Linux CPU-agnostic GPU archives.
#
#   curl -fsSL https://github.com/lablup/mlxcel/releases/latest/download/install.sh | sh
#
# Detects the host architecture and the GPU stack (CUDA or ROCm), downloads
# the matching `mlxcel` and `mlxcel-server` archives with their `.sha256`
# files, verifies them, and installs the binaries into a user prefix.
#
# Fail-closed by design:
#   * a checksum mismatch aborts before anything is installed;
#   * a host with no supported GPU stack exits non-zero and names what is
#     missing instead of installing a CPU-only build.
#
# Environment overrides:
#   MLXCEL_VERSION        release tag to install (default: latest)
#   MLXCEL_INSTALL_DIR    install prefix (default: $HOME/.local)
#   MLXCEL_GPU_STACK      cuda | rocm (default: detected)
#   MLXCEL_SKIP_PREREQS   set to 1 to skip the runtime prerequisite report
#
# Requires: sh, tar, unzip or python3, curl or wget, sha256sum or shasum.

set -eu

REPO="lablup/mlxcel"
VERSION="${MLXCEL_VERSION:-latest}"
INSTALL_DIR="${MLXCEL_INSTALL_DIR:-$HOME/.local}"
GPU_STACK_OVERRIDE="${MLXCEL_GPU_STACK:-}"
SKIP_PREREQS="${MLXCEL_SKIP_PREREQS:-0}"

die() {
    printf 'install.sh: error: %s\n' "$*" >&2
    exit 1
}

log() {
    printf 'install.sh: %s\n' "$*"
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "required command '$1' not found; install it first"
}

# --- host detection -------------------------------------------------------

detect_arch() {
    case "$(uname -s)" in
        Linux) ;;
        *) die "this installer supports Linux only (found $(uname -s)); use the macOS build from source" ;;
    esac
    case "$(uname -m)" in
        x86_64 | amd64) printf 'x86_64' ;;
        aarch64 | arm64) printf 'aarch64' ;;
        *) die "unsupported architecture '$(uname -m)'" ;;
    esac
}

# Print the detected GPU stack: `cuda`, `rocm`, or empty when unsupported.
detect_gpu_stack() {
    if [ -n "$GPU_STACK_OVERRIDE" ]; then
        case "$GPU_STACK_OVERRIDE" in
            cuda | rocm) printf '%s' "$GPU_STACK_OVERRIDE"; return 0 ;;
            *) die "MLXCEL_GPU_STACK must be 'cuda' or 'rocm' (got '$GPU_STACK_OVERRIDE')" ;;
        esac
    fi
    if [ -d /proc/driver/nvidia ] || command -v nvidia-smi >/dev/null 2>&1; then
        printf 'cuda'
    elif [ -d /sys/module/amdgpu ] || command -v rocminfo >/dev/null 2>&1; then
        printf 'rocm'
    fi
}

# Archive asset names per (arch, stack), mirroring .github/workflows/release.yml
# and docs/installation.md. The ROCm target is x86_64 only.
asset_names() {
    arch="$1"
    stack="$2"
    case "$stack" in
        cuda)
            case "$arch" in
                x86_64) cli="mlxcel-linux-x86_64-cuda13" ;;
                aarch64) cli="mlxcel-linux-aarch64-cuda13" ;;
                *) die "no CUDA release archive for architecture '$arch'" ;;
            esac
            ;;
        rocm)
            [ "$arch" = "x86_64" ] || die "no ROCm release archive for architecture '$arch' (x86_64 only)"
            cli="mlxcel-linux-x86_64-rocm"
            ;;
        *) die "unsupported GPU stack '$stack'" ;;
    esac
    printf '%s %s' "$cli" "mlxcel-server-${cli#mlxcel-}"
}

# Names of the runtime prerequisites the host still lacks, one per line.
missing_prerequisites() {
    stack="$1"
    case "$stack" in
        cuda)
            if ! command -v nvidia-smi >/dev/null 2>&1; then
                printf 'NVIDIA driver (nvidia-smi)\n'
            fi
            ;;
        rocm)
            if [ ! -e /opt/rocm/lib/libamdhip64.so ] && [ ! -e "${ROCM_PATH:-/opt/rocm}/lib/libamdhip64.so" ]; then
                printf 'ROCm runtime (ROCm 10 with hipRTC headers, e.g. /opt/rocm)\n'
            fi
            if ! ldconfig -p 2>/dev/null | grep -q 'libopenblas\.so\.0'; then
                printf 'OpenBLAS runtime (libopenblas0 / libopenblas.so.0)\n'
            fi
            if ! ldconfig -p 2>/dev/null | grep -q 'libssl\.so\.3'; then
                printf 'OpenSSL 3 runtime (libssl.so.3)\n'
            fi
            ;;
    esac
}

# --- download + verify ----------------------------------------------------

download() {
    url="$1"
    out="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --retry 3 -o "$out" "$url" || return 1
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$out" "$url" || return 1
    else
        die "neither curl nor wget is available"
    fi
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        die "neither sha256sum nor shasum is available; cannot verify downloads"
    fi
}

verify_checksum() {
    file="$1"
    sha_file="$2"
    expected="$(awk '{print $1}' "$sha_file" | head -n 1)"
    [ -n "$expected" ] || die "empty checksum file for $(basename "$file")"
    actual="$(sha256_of "$file")"
    [ "$actual" = "$expected" ] || die "checksum mismatch for $(basename "$file"): expected $expected, got $actual"
}

# --- install --------------------------------------------------------------

release_base_url() {
    if [ "$VERSION" = "latest" ]; then
        printf 'https://github.com/%s/releases/latest/download' "$REPO"
    else
        printf 'https://github.com/%s/releases/download/%s' "$REPO" "$VERSION"
    fi
}

extract_archive() {
    archive="$1"
    dest="$2"
    if command -v unzip >/dev/null 2>&1; then
        unzip -q "$archive" -d "$dest"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$archive" "$dest"
    else
        die "neither unzip nor python3 is available to extract $(basename "$archive")"
    fi
}

install_binary() {
    asset="$1"
    work="$2"
    bin_name="$3"
    src="$work/$asset/bin/$bin_name"
    [ -f "$src" ] || die "archive $asset.zip does not contain bin/$bin_name"
    mkdir -p "$INSTALL_DIR/bin"
    cp "$src" "$INSTALL_DIR/bin/$bin_name"
    chmod +x "$INSTALL_DIR/bin/$bin_name"
}

main() {
    arch="$(detect_arch)"
    stack="$(detect_gpu_stack)"
    if [ -z "$stack" ]; then
        die "no supported GPU stack detected (need an NVIDIA CUDA driver or an AMD ROCm runtime); refusing to install a CPU-only build"
    fi

    need_cmd awk
    need_cmd head
    need_cmd uname

    prereqs="$(missing_prerequisites "$stack")"
    if [ -n "$prereqs" ] && [ "$SKIP_PREREQS" != "1" ]; then
        log "the following runtime prerequisites are missing for the $stack stack:"
        printf '%s\n' "$prereqs" | while IFS= read -r line; do printf '  - %s\n' "$line"; done
    fi

    names="$(asset_names "$arch" "$stack")"
    cli_asset="${names%% *}"
    server_asset="${names#* }"

    base_url="$(release_base_url)"
    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT INT TERM

    for asset in "$cli_asset" "$server_asset"; do
        log "downloading $asset.zip"
        download "$base_url/$asset.zip" "$work/$asset.zip" || die "failed to download $asset.zip from $base_url"
        download "$base_url/$asset.zip.sha256" "$work/$asset.zip.sha256" \
            || die "failed to download $asset.zip.sha256 from $base_url"
        verify_checksum "$work/$asset.zip" "$work/$asset.zip.sha256"
        extract_archive "$work/$asset.zip" "$work"
    done

    install_binary "$cli_asset" "$work" mlxcel
    install_binary "$server_asset" "$work" mlxcel-server

    log "installed mlxcel and mlxcel-server into $INSTALL_DIR/bin"
    log "add $INSTALL_DIR/bin to PATH if it is not already there"
}

main "$@"
