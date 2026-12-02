#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

# Supply a probe target on stdin; unlike --eval this works with macOS make.
for variable in RUSTFLAGS RUSTDOCFLAGS; do
    expected='-D warnings'
    actual=$(env -u MAKEFLAGS -u MFLAGS "$variable=$expected" \
        make --no-print-directory -f Makefile -f - probe-env <<MAKE
.PHONY: probe-env
probe-env: ; @printenv $variable
MAKE
    )
    if [[ "$actual" != "$expected" ]]; then
        printf 'Makefile changed %s: expected <%s>, got <%s>\n' \
            "$variable" "$expected" "$actual" >&2
        exit 1
    fi
done
