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

# Fails when a Linux binary needs a newer glibc or libstdc++ than the oldest
# distribution the release archives support, Ubuntu 24.04 (issue #4556).
#
#   scripts/ci/check_glibc_baseline.sh <binary>...
#
# A binary built on a newer distribution binds to that distribution's symbol
# versions and does not start on an older one ("version `GLIBC_2.43' not
# found"). The build machine and its smoke test cannot see this, because they
# have the newer library. MAX_GLIBC and MAX_GLIBCXX override the limits.
#
# Exit status: 0 clean, 1 a binary needs more, 2 a usage or read error.

set -euo pipefail

# Ubuntu 24.04: glibc 2.39, and libstdc++ of GCC 14.
max_glibc="${MAX_GLIBC:-2.39}"
max_glibcxx="${MAX_GLIBCXX:-3.4.33}"

if [ "$#" -eq 0 ]; then
  echo "usage: $0 <binary>..." >&2
  exit 2
fi

# newer A B: whether version A is newer than B.
newer() {
  [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | tail -n 1)" = "$1" ]
}

status=0
for binary in "$@"; do
  if ! needs="$(LC_ALL=C readelf -W -V "$binary")" ||
    ! symbols="$(LC_ALL=C readelf -W --dyn-syms "$binary")"; then
    echo "error: cannot read $binary" >&2
    exit 2
  fi
  # The versions the binary requires of other libraries: `Name: GLIBC_2.39`
  # lines of the version needs section.
  versions="$(sed -n '/^Version needs section/,$p' <<<"$needs" |
    sed -n 's/.*Name: \(GLIBC\(XX\)\{0,1\}_[A-Za-z0-9_.]*\).*/\1/p' | sort -uV)"
  if ! grep -q '^GLIBC_' <<<"$versions"; then
    echo "error: $binary has no GLIBC version needs; not a dynamically linked glibc binary" >&2
    exit 2
  fi
  bad=()
  while read -r version; do
    number="${version#*_}"
    case "$version" in
      # Markers for loader features, not symbols. Relative relocations need
      # glibc 2.36; any other marker is newer than the baseline.
      GLIBC_ABI_DT_RELR) continue ;;
      GLIBC_[0-9]*) if newer "$number" "$max_glibc"; then bad+=("$version"); fi ;;
      GLIBCXX_[0-9]*) if newer "$number" "$max_glibcxx"; then bad+=("$version"); fi ;;
      *) bad+=("$version") ;;
    esac
  done <<<"$versions"
  if [ "${#bad[@]}" -eq 0 ]; then
    echo "$binary: needs $(grep '^GLIBC_[0-9]' <<<"$versions" | tail -n 1)$(grep '^GLIBCXX_[0-9]' <<<"$versions" | tail -n 1 | sed 's/^/ and /')"
    continue
  fi
  status=1
  echo "error: $binary needs more than GLIBC_$max_glibc and GLIBCXX_$max_glibcxx (Ubuntu 24.04) provide:" >&2
  for version in "${bad[@]}"; do
    names="$(awk -v v="@$version" '$7 == "UND" && index($8, v) && substr($8, index($8, v)) == v { sub(/@.*/, "", $8); print $8 }' <<<"$symbols" | sort -u | tr '\n' ' ')"
    echo "  $version: ${names:-(no symbol names it)}" >&2
  done
done
if [ "$status" -ne 0 ]; then
  echo "Build on Ubuntu 24.04 or older; the x86_64 CUDA release does so with scripts/build_cuda_release_container.sh." >&2
fi
exit "$status"
