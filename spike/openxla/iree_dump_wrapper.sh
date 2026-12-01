#!/usr/bin/env bash
# Thin wrapper around the pinned iree-compile for the scatter audit and the
# uncached compile-time table (issues #3350, #3357).
#
# It forwards every flag the XLA backend passes unchanged and adds only
#   --iree-hal-dump-executable-sources-to=$MLXCEL_SCATTER_DUMP_DIR/<module>
# so each production compile leaves the executable-source (dispatch) modules of
# its StableHLO input on disk. The backend names its input
# `<tag>-c<capacity>-<content hash>.mlir`, so the dump of each module lands in
# its own subdirectory named `<tag>-c<capacity>` and dumps from different
# modules cannot overwrite one another.
#
# It also appends one JSON line per invocation to $MLXCEL_SCATTER_LOG with the
# module, elapsed wall time and exit status, so the compile-time table is
# measured instead of estimated.
#
# Usage (the backend picks the compiler up through MLXCEL_XLA_IREE_COMPILE):
#   export MLXCEL_REAL_IREE_COMPILE=$IREE_CUDA_COMPILE
#   export MLXCEL_XLA_IREE_COMPILE=spike/openxla/iree_dump_wrapper.sh
#   export MLXCEL_SCATTER_DUMP_DIR=/tmp/scatter/<family>
#   export MLXCEL_SCATTER_LOG=/tmp/scatter/<family>.jsonl
#   export MLXCEL_CACHE_DIR=$(mktemp -d)      # force uncached compiles
#
# The dump flag is appended after the backend's own arguments; IREE parses
# `--flag=value` regardless of position relative to the positional input path.
set -uo pipefail

: "${MLXCEL_REAL_IREE_COMPILE:?set MLXCEL_REAL_IREE_COMPILE to the real iree-compile}"
: "${MLXCEL_SCATTER_DUMP_DIR:?set MLXCEL_SCATTER_DUMP_DIR for the dispatch dumps}"
: "${MLXCEL_SCATTER_LOG:?set MLXCEL_SCATTER_LOG for the compile-time JSONL}"

# The StableHLO input is the backend's first positional argument; record it and
# derive the per-module dump directory and the table row's module name.
input=""
for a in "$@"; do
  case "$a" in
    -*) ;;
    *.mlir) input="$a" ;;
  esac
done
module=""
if [ -n "$input" ]; then
  module=$(basename "${input%.mlir}")
  module=$(printf '%s' "$module" | sed -E 's/-[0-9a-f]{16}$//')
fi
outdir="$MLXCEL_SCATTER_DUMP_DIR${module:+/$module}"
mkdir -p "$outdir"

start=$(date +%s%N)
"$MLXCEL_REAL_IREE_COMPILE" "$@" \
  "--iree-hal-dump-executable-sources-to=$outdir"
status=$?
end=$(date +%s%N)

python3 - "$MLXCEL_SCATTER_LOG" "$module" "$input" "$outdir" "$start" "$end" "$status" <<'PY'
import json, sys
log, module, inp, outdir, start, end, status = sys.argv[1:8]
row = {
    "module": module or "(unknown)",
    "seconds": round((int(end) - int(start)) / 1e9, 3),
    "status": int(status),
    "dump_dir": outdir,
    "input": inp,
}
with open(log, "a", encoding="utf-8") as f:
    f.write(json.dumps(row) + "\n")
PY

exit "$status"
