#!/usr/bin/env bash
# Guard for #3682: a Makefile variable named like a cargo or rustc environment
# variable is exported over the caller's value into every recipe. This checks
# that RUSTFLAGS and RUSTDOCFLAGS reach a recipe exactly as the caller set them
# (and stay unset when the caller left them unset), and that the release
# targets still carry the native-CPU prefix.

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
failures=0

probe() {
  # Run make with the given env prefix and print what a recipe sees for $var.
  env "$@" make --no-print-directory -C "$repo_root" \
    -f Makefile -f - __env_probe <<< "__env_probe: ; @printenv $var || echo '<unset>'"
}

for var in RUSTFLAGS RUSTDOCFLAGS; do
  got="$(probe "$var=-D warnings")"
  if [ "$got" != "-D warnings" ]; then
    echo "FAIL: $var='-D warnings' reached recipes as '$got'" >&2
    failures=$((failures + 1))
  fi
  got="$(probe -u "$var")"
  if [ "$got" != "<unset>" ]; then
    echo "FAIL: unset $var reached recipes as '$got'" >&2
    failures=$((failures + 1))
  fi
done

if ! make --no-print-directory -C "$repo_root" -n release | grep -q 'RUSTFLAGS="-C target-cpu=native" cargo build --release'; then
  echo "FAIL: make -n release no longer prefixes the build with the native-CPU RUSTFLAGS" >&2
  failures=$((failures + 1))
fi

if [ "$failures" -ne 0 ]; then
  echo "makefile-env: $failures failure(s)" >&2
  exit 1
fi
echo "makefile-env: OK, RUSTFLAGS and RUSTDOCFLAGS pass through make unchanged"
