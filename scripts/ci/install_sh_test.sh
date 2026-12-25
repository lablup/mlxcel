#!/usr/bin/env bash
# Deterministic coverage for scripts/install.sh (issue #3918).
#
# Every case runs the real installer against fixture archives served from a
# temp directory: `uname` and `curl` are PATH shims, and each fixture zip
# mirrors the layout the release workflow produces
# (`<asset>/bin/mlxcel`, `<asset>/bin/mlxcel-server`).

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
under_test="$repo_root/scripts/install.sh"
# Shell used to run the installer; override with SH_BIN=dash to mimic Ubuntu's /bin/sh.
SH_BIN="${SH_BIN:-sh}"

work="$(mktemp -d "${TMPDIR:-/tmp}/install-sh-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

failures=0
pass() { printf 'ok   %s\n' "$1"; }
fail() { printf 'FAIL %s\n' "$1"; failures=$((failures + 1)); }

sha256_of_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    else
        shasum -a 256 "$1" | awk '{print $1}'
    fi
}

# --- fixture release assets ------------------------------------------------

mk_zip() {
    asset="$1"
    stage="$work/stage/$asset"
    mkdir -p "$stage/bin" "$work/release"
    for bin in mlxcel mlxcel-server; do
        printf '#!/bin/sh\necho %s %s\n' "$bin" "$asset" > "$stage/bin/$bin"
        chmod +x "$stage/bin/$bin"
    done
    ( cd "$work/stage" && zip -rq "$work/release/$asset.zip" "$asset" )
    printf '%s  %s.zip\n' "$(sha256_of_file "$work/release/$asset.zip")" "$asset" \
        > "$work/release/$asset.zip.sha256"
}

for asset in mlxcel-linux-x86_64-cuda13 mlxcel-server-linux-x86_64-cuda13 \
             mlxcel-linux-aarch64-cuda13 mlxcel-server-linux-aarch64-cuda13 \
             mlxcel-linux-x86_64-rocm mlxcel-server-linux-x86_64-rocm; do
    mk_zip "$asset"
done

# --- PATH shims ------------------------------------------------------------

shims="$work/shims"
mkdir -p "$shims"

cat > "$shims/uname" <<'SHIM'
#!/bin/sh
case "$1" in
    -s) printf '%s\n' "${FAKE_UNAME_S:-Linux}" ;;
    -m) printf '%s\n' "${FAKE_UNAME_M:-x86_64}" ;;
    *) printf '%s\n' "${FAKE_UNAME_S:-Linux}" ;;
esac
SHIM
chmod +x "$shims/uname"

cat > "$shims/curl" <<SHIM
#!/bin/sh
# Only the local fixture release exists: map any URL path onto \$work/release.
out=""
url=""
while [ \$# -gt 0 ]; do
    case "\$1" in
        -o) out="\$2"; shift 2 ;;
        -*) shift ;;
        *) url="\$1"; shift ;;
    esac
done
name="\${url##*/}"
src="$work/release/\$name"
[ -f "\$src" ] || { echo "curl: 404 \$url" >&2; exit 22; }
cp "\$src" "\$out"
SHIM
chmod +x "$shims/curl"

run_installer() {
    install_dir="$1"
    shift
    env -i PATH="$shims:/usr/bin:/bin" HOME="$work/home" \
        MLXCEL_INSTALL_DIR="$install_dir" "$@" \
        "$SH_BIN" "$under_test"
}

# --- 1. CUDA x86_64 happy path --------------------------------------------

mkdir -p "$work/home"
out="$(run_installer "$work/prefix-cuda" FAKE_UNAME_M=x86_64 MLXCEL_GPU_STACK=cuda 2>&1)" \
    && status=0 || status=$?
if [ "$status" -eq 0 ] && [ -x "$work/prefix-cuda/bin/mlxcel" ] \
   && [ -x "$work/prefix-cuda/bin/mlxcel-server" ]; then
    pass "cuda x86_64 installs mlxcel and mlxcel-server"
else
    fail "cuda x86_64 install (status=$status)"
    printf '%s\n' "$out"
fi
if [ -x "$work/prefix-cuda/bin/mlxcel" ] && \
   "$work/prefix-cuda/bin/mlxcel" | grep -q 'mlxcel-linux-x86_64-cuda13'; then
    pass "cuda x86_64 selected the cuda13 archive"
else
    fail "cuda x86_64 selected the wrong archive"
fi

# --- 2. CUDA aarch64 picks the aarch64 archive ----------------------------

out="$(run_installer "$work/prefix-cuda-arm" FAKE_UNAME_M=aarch64 MLXCEL_GPU_STACK=cuda 2>&1)" \
    && status=0 || status=$?
if [ "$status" -eq 0 ] && "$work/prefix-cuda-arm/bin/mlxcel" | grep -q 'mlxcel-linux-aarch64-cuda13'; then
    pass "cuda aarch64 installs the aarch64 archive"
else
    fail "cuda aarch64 install (status=$status)"
    printf '%s\n' "$out"
fi

# --- 3. ROCm x86_64 happy path --------------------------------------------

mkdir -p "$work/fake-rocm/lib"
: > "$work/fake-rocm/lib/libamdhip64.so"
out="$(run_installer "$work/prefix-rocm" FAKE_UNAME_M=x86_64 MLXCEL_GPU_STACK=rocm \
    ROCM_PATH="$work/fake-rocm" 2>&1)" && status=0 || status=$?
if [ "$status" -eq 0 ] && [ -x "$work/prefix-rocm/bin/mlxcel" ] \
   && "$work/prefix-rocm/bin/mlxcel" | grep -q 'mlxcel-linux-x86_64-rocm'; then
    pass "rocm x86_64 installs the rocm archive"
else
    fail "rocm x86_64 install (status=$status)"
    printf '%s\n' "$out"
fi

# --- 4. ROCm on aarch64 has no archive ------------------------------------

out="$(run_installer "$work/prefix-rocm-arm" FAKE_UNAME_M=aarch64 MLXCEL_GPU_STACK=rocm 2>&1)" \
    && status=0 || status=$?
if [ "$status" -ne 0 ] && [ ! -e "$work/prefix-rocm-arm/bin/mlxcel" ] \
   && printf '%s' "$out" | grep -q 'no ROCm release archive'; then
    pass "rocm aarch64 fails without installing"
else
    fail "rocm aarch64 should fail closed (status=$status)"
    printf '%s\n' "$out"
fi

# --- 5. checksum mismatch aborts without installing -----------------------

printf '0%.0s' $(seq 1 64) > "$work/release/mlxcel-linux-x86_64-cuda13.zip.sha256"
out="$(run_installer "$work/prefix-badsum" FAKE_UNAME_M=x86_64 MLXCEL_GPU_STACK=cuda 2>&1)" \
    && status=0 || status=$?
if [ "$status" -ne 0 ] && [ ! -e "$work/prefix-badsum/bin/mlxcel" ] \
   && printf '%s' "$out" | grep -q 'checksum mismatch'; then
    pass "checksum mismatch aborts before installing"
else
    fail "checksum mismatch should abort (status=$status)"
    printf '%s\n' "$out"
fi
# restore the good checksum for later cases
printf '%s  mlxcel-linux-x86_64-cuda13.zip\n' \
    "$(sha256_of_file "$work/release/mlxcel-linux-x86_64-cuda13.zip")" \
    > "$work/release/mlxcel-linux-x86_64-cuda13.zip.sha256"

# --- 6. no supported GPU stack exits non-zero and names what is missing ---

# No MLXCEL_GPU_STACK override: detection must find no stack (no nvidia-smi /
# rocminfo on PATH, no /proc or /sys module markers on this host).
out="$(env -i PATH="$shims:/usr/bin:/bin" HOME="$work/home" \
    MLXCEL_INSTALL_DIR="$work/prefix-none" \
    "$SH_BIN" "$under_test" 2>&1)" && status=0 || status=$?
if [ "$status" -ne 0 ] && [ ! -e "$work/prefix-none/bin/mlxcel" ] \
   && printf '%s' "$out" | grep -q 'no supported GPU stack detected'; then
    pass "no GPU stack fails closed and names the missing stack"
else
    fail "no GPU stack should fail closed (status=$status)"
    printf '%s\n' "$out"
fi

# --- 7. non-Linux host is rejected ----------------------------------------

out="$(run_installer "$work/prefix-darwin" FAKE_UNAME_S=Darwin MLXCEL_GPU_STACK=cuda 2>&1)" \
    && status=0 || status=$?
if [ "$status" -ne 0 ] && [ ! -e "$work/prefix-darwin/bin/mlxcel" ] \
   && printf '%s' "$out" | grep -q 'supports Linux only'; then
    pass "non-Linux host is rejected"
else
    fail "non-Linux host should be rejected (status=$status)"
    printf '%s\n' "$out"
fi

# --- 8. missing runtime prerequisites are named ---------------------------

out="$(run_installer "$work/prefix-prereq" FAKE_UNAME_M=x86_64 MLXCEL_GPU_STACK=rocm 2>&1)" \
    && status=0 || status=$?
if printf '%s' "$out" | grep -q 'runtime prerequisites are missing'; then
    pass "missing runtime prerequisites are named"
else
    fail "missing prerequisites should be reported"
    printf '%s\n' "$out"
fi

printf '\n%d failure(s)\n' "$failures"
[ "$failures" -eq 0 ]
