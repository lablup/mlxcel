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

# Deterministic coverage for docker/copy-cuda-headers.sh, the guard that keeps
# the container image to the allow-listed CUDA headers. A fake toolkit holds
# every allow-listed header plus cuda_runtime.h and math_constants.h (the two
# that the JIT reached before issue #3538 and Attachment A does not list).

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
under_test="$script_dir/copy-cuda-headers.sh"
allowlist="$repo_root/scripts/ci/nvrtc_header_allowlist.txt"

work="$(mktemp -d "${TMPDIR:-/tmp}/copy-cuda-headers-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT

failures=0
pass() { echo "ok: $1"; }
fail() { echo "FAIL: $1" >&2; failures=$((failures + 1)); }

toolkit="$work/toolkit"
while IFS= read -r rel; do
  mkdir -p "$toolkit/$(dirname "$rel")"
  echo "/* $rel */" > "$toolkit/$rel"
done < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$allowlist" | grep -v '^$')
echo '/* not redistributable */' > "$toolkit/cuda_runtime.h"
echo '/* not redistributable */' > "$toolkit/math_constants.h"
expected=$(sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$allowlist" | grep -vc '^$')

# 1. Copies exactly the allow-list.
dest="$work/case1"
if bash "$under_test" "$allowlist" "$toolkit" "$dest" 2>"$work/err1"; then
  got=$(find "$dest" -type f | wc -l | tr -d ' ')
  if [ "$got" = "$expected" ] && [ ! -e "$dest/cuda_runtime.h" ] && [ -f "$dest/crt/host_defines.h" ]; then
    pass "copies the $expected allow-listed headers and nothing else"
  else
    fail "copied $got files, expected $expected without cuda_runtime.h"
  fi
else
  fail "clean copy failed: $(cat "$work/err1")"
fi

# 2. A stray header planted in the destination fails the guard.
cp -R "$work/case1" "$work/case2"
echo '/* stray */' > "$work/case2/math_constants.h"
if bash "$under_test" --check "$allowlist" "$work/case2" 2>"$work/err2"; then
  fail "a planted math_constants.h passed the guard"
elif grep -q 'math_constants.h .* is not in' "$work/err2"; then
  pass "a planted math_constants.h fails the guard and is named"
else
  fail "guard failed without naming the stray header: $(cat "$work/err2")"
fi

# 3. A symlink to a non-listed header fails the guard even under a listed name.
cp -R "$work/case1" "$work/case3"
rm "$work/case3/cuComplex.h"
ln -s "$toolkit/cuda_runtime.h" "$work/case3/cuComplex.h"
if bash "$under_test" --check "$allowlist" "$work/case3" 2>"$work/err3"; then
  fail "a symlink under an allow-listed name passed the guard"
else
  pass "a symlink under an allow-listed name fails the guard"
fi

# 4. An allow-listed header missing from the toolkit fails the copy.
cp -R "$toolkit" "$work/toolkit4"
rm "$work/toolkit4/cuda_fp16.h"
if bash "$under_test" "$allowlist" "$work/toolkit4" "$work/case4" 2>"$work/err4"; then
  fail "a toolkit without cuda_fp16.h passed"
elif grep -q 'cuda_fp16.h is not in' "$work/err4"; then
  pass "a missing allow-listed header fails the copy and is named"
else
  fail "missing header failure did not name it: $(cat "$work/err4")"
fi

# 5. An allow-list entry that climbs out of the include directory is refused.
printf 'cuda_fp16.h\n../../etc/passwd\n' > "$work/bad-allowlist.txt"
if bash "$under_test" "$work/bad-allowlist.txt" "$toolkit" "$work/case5" 2>"$work/err5"; then
  fail "an allow-list entry with .. was accepted"
else
  pass "an allow-list entry with .. is refused"
fi

if [ "$failures" -ne 0 ]; then
  echo "$failures case(s) failed" >&2
  exit 1
fi
echo "all copy-cuda-headers cases passed"
