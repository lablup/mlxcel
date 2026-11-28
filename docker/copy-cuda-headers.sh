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

# Put the CUDA toolkit headers the NVRTC JIT needs into a rootfs, and only those.
#
# Used by docker/Dockerfile.cuda (assemble stage). The header set is
# scripts/ci/nvrtc_header_allowlist.txt, the CUDA EULA Attachment A headers
# that scripts/ci/check_nvrtc_headers.py holds the JIT sources to (issue #3538).
# There is no second list: this script copies exactly the allow-listed paths,
# fails when one of them is missing from the toolkit, and then walks the
# destination and fails on any file the allow-list does not name.
#
# Usage: copy-cuda-headers.sh <allowlist> <toolkit-include-dir> <dest-include-dir>
#        copy-cuda-headers.sh --check <allowlist> <dest-include-dir>
# The --check form runs only the walk, for a tree assembled some other way.

set -euo pipefail

usage() {
  echo "usage: $0 <allowlist> <toolkit-include-dir> <dest-include-dir>" >&2
  echo "       $0 --check <allowlist> <dest-include-dir>" >&2
  exit 2
}

CHECK_ONLY=0
if [ "${1:-}" = "--check" ]; then
  CHECK_ONLY=1
  shift
  [ "$#" -eq 2 ] || usage
  ALLOWLIST=$1
  DEST=$2
  if [ ! -d "$DEST" ]; then
    echo "error: $DEST is not a directory" >&2
    exit 1
  fi
else
  [ "$#" -eq 3 ] || usage
  ALLOWLIST=$1
  SRC=$2
  DEST=$3
fi

# Allow-list entries: one relative path per line, '#' comments and blank lines
# ignored. Reject anything that could step out of the include directory.
mapfile -t ALLOWED < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' -e 's/^[[:space:]]*//' "$ALLOWLIST" | grep -v '^$')
if [ "${#ALLOWED[@]}" -eq 0 ]; then
  echo "error: $ALLOWLIST lists no headers" >&2
  exit 1
fi
declare -A IS_ALLOWED=()
for rel in "${ALLOWED[@]}"; do
  case "$rel" in
    /* | *..* | *\\*) echo "error: allow-list entry $rel is not a plain relative path" >&2; exit 1 ;;
  esac
  IS_ALLOWED[$rel]=1
done

if [ "$CHECK_ONLY" -eq 0 ]; then
  mkdir -p "$DEST"
  for rel in "${ALLOWED[@]}"; do
    if [ ! -f "$SRC/$rel" ]; then
      echo "error: allow-listed header $rel is not in $SRC" >&2
      exit 1
    fi
    mkdir -p "$DEST/$(dirname "$rel")"
    cp -L "$SRC/$rel" "$DEST/$rel"
  done
fi

# Guard: every file under the destination must be allow-listed. Symlinks and
# other non-regular entries are refused too, since one could point at a
# header the list does not name.
status=0
while IFS= read -r -d '' path; do
  rel=${path#"$DEST"/}
  if [ ! -f "$path" ] || [ -L "$path" ]; then
    echo "error: $rel in $DEST is not a regular file" >&2
    status=1
  elif [ -z "${IS_ALLOWED[$rel]:-}" ]; then
    echo "error: $rel in $DEST is not in $ALLOWLIST (CUDA EULA Attachment A); the image may not carry it" >&2
    status=1
  fi
done < <(find "$DEST" -mindepth 1 ! -type d -print0)
[ "$status" -eq 0 ] || exit 1

echo "CUDA headers in $DEST: $(find "$DEST" -type f | wc -l), all in $(basename "$ALLOWLIST")" >&2
