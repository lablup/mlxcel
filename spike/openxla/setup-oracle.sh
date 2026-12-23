#!/usr/bin/env bash
# Create the HF fp32 oracle environment of the OpenXLA gates (issue #4248).
#
# One uv venv holds exactly the versions pinned in requirements.lock (CPU torch,
# transformers), so every host judges against the same reference. It lives
# outside the checkout, where all worktrees can share it.
#
# Usage:
#   spike/openxla/setup-oracle.sh [<dir>]     # default: ~/.venvs/mlxcel-oracle
#   eval "$(spike/openxla/setup-oracle.sh)"   # also export MLXCEL_ORACLE_PYTHON
#
# Idempotent: an environment that already matches the lock is left alone. One
# that does not is never changed, because other runs may be using it; remove it
# or name another directory.
#
# Progress goes to stderr; stdout carries only the export line.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="$HERE/requirements.lock"

case "${1:-}" in
  -h|--help) sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; $d'; exit 0 ;;
esac
DIR="${1:-$HOME/.venvs/mlxcel-oracle}"
mkdir -p "$(dirname "$DIR")"
DIR="$(cd "$(dirname "$DIR")" && pwd)/$(basename "$DIR")"
PY="$DIR/bin/python"

command -v uv >/dev/null 2>&1 || {
  echo "error: uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
}

# `+cpu` builds come from the PyTorch index, the rest from PyPI.
install_lock() {
  uv pip install "$@" --python "$DIR" -r "$LOCK" \
    --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu
}

if [ -x "$PY" ]; then
  plan="$(install_lock --dry-run 2>&1)" || { echo "$plan" >&2; exit 1; }
  if ! grep -q "Would make no changes" <<<"$plan"; then
    echo "$plan" >&2
    echo "error: $DIR does not match $LOCK; remove it or pass another directory" >&2
    exit 1
  fi
  echo "oracle environment exists and matches the lock: $DIR" >&2
elif [ -e "$DIR" ]; then
  echo "error: $DIR exists but has no bin/python; remove it or pass another directory" >&2
  exit 1
else
  echo "creating the oracle environment: $DIR" >&2
  uv venv --python 3.12 "$DIR" >&2
  if ! install_lock >&2; then
    rm -rf "$DIR"
    echo "error: installing $LOCK failed; removed $DIR" >&2
    exit 1
  fi
fi

"$PY" -c 'import torch, transformers; print("torch", torch.__version__, "transformers", transformers.__version__)' >&2
printf 'export MLXCEL_ORACLE_PYTHON=%q\n' "$PY"
