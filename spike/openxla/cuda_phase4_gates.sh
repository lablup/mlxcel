#!/usr/bin/env bash
# Phase 4 family gates on IREE-CUDA (issue #3357).
#
# Runs the delta probe gate and one validate_arch.sh pass per Phase 4 family on
# the CUDA HAL, each with a fresh MLXCEL_CACHE_DIR (so every module compiles
# uncached) and the scatter-dump wrapper (spike/openxla/iree_dump_wrapper.sh).
# Per family it writes the validate_arch log, the compile-time JSONL and the
# per-module scatter counts under OUT (see spike/openxla/scatter_summary.py).
#
# Prerequisites:
#   cargo build --release --features xla-iree --bin mlxcel --bin mlxcel-server \
#     --example xla_ssm_probe --example xla_oracle_check --example xla_batch_bench
#   eval "$(scripts/iree/setup-cuda.sh --env)"
#   export MLXCEL_XLA_DEVICE=cuda
#   cargo test -p mlxcel-xla --lib validation::tests    # unlocked structural gate
#
# Run the GPU part under the host lock:
#   gpu-lock run --tag xla-ssm -- spike/openxla/cuda_phase4_gates.sh OUT_DIR
#
# The structural pre-gate is skipped inside this driver because it compiles a
# test binary; do not wrap a cargo build in gpu-lock.
#
# Checkpoints default to the staged store on this host; override the root with
# MLXCEL_XLA_MODELS. The synthetic Qwen3-Next fixture is generated if absent.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?usage: cuda_phase4_gates.sh OUT_DIR [family...]}"
shift || true
FAMILIES=("$@")
[ ${#FAMILIES[@]} -gt 0 ] || FAMILIES=(delta qwen3_5 qwen3_next kimi_linear rwkv7 recurrent_gemma)

MODELS="${MLXCEL_XLA_MODELS:-/home/inureyes/Development/xla-models/hf}"
PY="${MLXCEL_ORACLE_PYTHON:-$ROOT/spike/openxla/.venv/bin/python}"
REAL_COMPILE="${IREE_CUDA_COMPILE:-${MLXCEL_XLA_IREE_COMPILE:-}}"
[ -n "$REAL_COMPILE" ] || { echo "error: set IREE_CUDA_COMPILE (eval scripts/iree/setup-cuda.sh --env)" >&2; exit 2; }
[ -x "$REAL_COMPILE" ] || { echo "error: iree-compile not executable: $REAL_COMPILE" >&2; exit 2; }

mkdir -p "$OUT"
# The artifact cache must be an absolute path or the backend refuses it and
# compiles into a fresh directory anyway (still uncached, but with a warning).
OUT="$(cd "$OUT" && pwd)"
failed=0

# Delta probe: both gate modes, every case in delta_gate.sh, on cuda.
run_delta() {
  local log="$OUT/delta-cuda.log" out="$OUT/delta-cuda"
  echo "== [delta] delta_gate.sh on cuda -> $log"
  local rc=0
  MLXCEL_ORACLE_PYTHON="$PY" "$ROOT/spike/openxla/delta_gate.sh" "$out" cuda \
    >"$log" 2>&1 || rc=$?
  tail -n 3 "$log"
  [ "$rc" -eq 0 ] || failed=1
}

# name | model dir | oracle | extra validate_arch args
family_spec() {
  case "$1" in
    qwen3_5)
      echo "$MODELS/qwen3.5-0.8b|$ROOT/spike/openxla/qwen3_5_0.8b_oracle.json|" ;;
    qwen3_next)
      local dir="$MODELS/qwen3-next-tiny"
      if [ ! -f "$dir/model.safetensors" ]; then
        "$PY" "$ROOT/spike/openxla/qwen3_next_fixture.py" --out "$dir" >/dev/null
      fi
      echo "$dir|$ROOT/spike/openxla/qwen3_next_tiny_synthetic_oracle.json|" ;;
    kimi_linear)
      echo "$ROOT/spike/openxla/kimi_linear_reference|$ROOT/spike/openxla/kimi_linear_reference/oracle.json|" ;;
    rwkv7)
      echo "$MODELS/rwkv7-0.1b|$ROOT/spike/openxla/rwkv7_reference/mlx-eager-oracle.json|" ;;
    recurrent_gemma)
      # The HF fp32 continuation is produced once and reused on reruns.
      echo "$MODELS/recurrentgemma-2b|$OUT/recurrent_gemma-oracle.json|" ;;
    *)
      echo "error: unknown family: $1" >&2; return 2 ;;
  esac
}

run_family() {
  local name="$1"
  local spec model oracle extra
  spec="$(family_spec "$name")" || { failed=1; return; }
  IFS='|' read -r model oracle extra <<<"$spec"

  local log="$OUT/$name-cuda.log"
  local cache="$OUT/cache-$name"
  local dump="$OUT/scatter-dump-$name"
  local timing="$OUT/compile-times-$name.jsonl"
  rm -rf "$cache" "$dump" "$timing"
  mkdir -p "$cache" "$dump"
  # The artifact cache must be private, or the backend refuses it and compiles
  # into a fresh directory anyway (still uncached, but with a warning).
  chmod 700 "$cache"

  echo "== [$name] validate_arch on cuda -> $log"
  local rc=0
  local t0 t1
  t0=$(date +%s)
  (
    export MLXCEL_CACHE_DIR="$cache"
    export MLXCEL_REAL_IREE_COMPILE="$REAL_COMPILE"
    export MLXCEL_XLA_IREE_COMPILE="$ROOT/spike/openxla/iree_dump_wrapper.sh"
    export MLXCEL_SCATTER_DUMP_DIR="$dump"
    export MLXCEL_SCATTER_LOG="$timing"
    "$ROOT/scripts/xla/validate_arch.sh" --model "$model" --device cuda \
      --batch 4 --requests 8 --maxcap 24 --oracle "$oracle" --skip-structural
  ) >"$log" 2>&1 || rc=$?
  t1=$(date +%s)
  echo "$((t1 - t0))" >"$OUT/wall-$name.seconds"

  "$PY" "$ROOT/spike/openxla/scatter_summary.py" "$dump" --json "$OUT/scatter-summary-$name.json" \
    >"$OUT/scatter-summary-$name.log" 2>&1 || rc=$?
  tail -n 2 "$OUT/scatter-summary-$name.log"
  grep -E "^(MODEL|model =|device =|RESULT|BENCH|== summary|structural|token-exact|serve)" "$log" | tail -n 8
  [ "$rc" -eq 0 ] || failed=1
}

for family in "${FAMILIES[@]}"; do
  if [ "$family" = delta ]; then
    run_delta
  else
    run_family "$family"
  fi
done

echo
if [ "$failed" -eq 0 ]; then
  echo "CUDA PHASE 4 GATES: PASS"
else
  echo "CUDA PHASE 4 GATES: FAIL"
fi
exit "$failed"
