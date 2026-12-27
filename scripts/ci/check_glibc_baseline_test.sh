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

# Tests scripts/ci/check_glibc_baseline.sh on small binaries built here. Needs
# cc, c++ and binutils. The limits are lowered through MAX_GLIBC and
# MAX_GLIBCXX, so the result does not depend on this machine's glibc.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
check="$script_dir/check_glibc_baseline.sh"
work="$(mktemp -d "${TMPDIR:-/tmp}/glibc-baseline-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT
failures=0

# expect <name> <exit status> <text the output must contain> <command>...
expect() {
  local name="$1" want="$2" text="$3" got=0 out
  shift 3
  out="$("$@" 2>&1)" || got=$?
  if [ "$got" -ne "$want" ] || ! grep -qF -- "$text" <<<"$out"; then
    echo "FAIL $name: exit $got (want $want), output:"
    echo "$out"
    failures=$((failures + 1))
  else
    echo "ok   $name"
  fi
}

# getrandom is GLIBC_2.25 on every architecture.
cat > "$work/new.c" <<'C'
#include <sys/random.h>
int main(void) { char c; return getrandom(&c, 1, 0) != 1; }
C
cat > "$work/cxx.cpp" <<'CXX'
#include <iostream>
int main() { std::cout << "x" << std::endl; }
CXX
cc -o "$work/new" "$work/new.c"
c++ -o "$work/cxx" "$work/cxx.cpp"
cc -static -o "$work/static" "$work/new.c" 2>/dev/null || true
echo text > "$work/text"

high=(env MAX_GLIBC=99.0 MAX_GLIBCXX=99.0)
expect "within the limits" 0 "needs GLIBC_2." "${high[@]}" "$check" "$work/new" "$work/cxx"
expect "newer glibc symbol is named" 1 "GLIBC_2.25: getrandom" env MAX_GLIBC=2.24 "$check" "$work/new"
expect "newer libstdc++" 1 "GLIBCXX_3.4:" env MAX_GLIBC=99.0 MAX_GLIBCXX=3.3 "$check" "$work/cxx"
expect "one bad binary among good ones" 1 "$work/new needs more" env MAX_GLIBC=2.24 MAX_GLIBCXX=99.0 "$check" "$work/new" "$work/new"
# 2.4 is older than 2.25: versions compare by component, not as decimals.
expect "component-wise comparison" 1 "getrandom" env MAX_GLIBC=2.4 "$check" "$work/new"
expect "not a binary" 2 "" "${high[@]}" "$check" "$work/text"
expect "missing file" 2 "cannot read" "${high[@]}" "$check" "$work/absent"
if [ -e "$work/static" ]; then
  expect "static binary" 2 "no GLIBC version needs" "${high[@]}" "$check" "$work/static"
fi
expect "no arguments" 2 "usage:" "$check"

if [ "$failures" -ne 0 ]; then
  echo "$failures case(s) failed"
  exit 1
fi
echo "all cases passed"
