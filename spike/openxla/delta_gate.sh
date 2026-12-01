#!/usr/bin/env bash
# Single-layer gated delta-rule gate (issue #3352): every acceptance case of the
# delta probe against the fp32 oracle, on each device given (default local-task
# and hip). Build the example first:
#   cargo build --release --features xla-iree --example xla_ssm_probe
# Run on ROCm under the guard:
#   scripts/rocm_gpu_guard.sh --hold -- spike/openxla/delta_gate.sh OUT_DIR [devices...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:?usage: delta_gate.sh OUT_DIR [device...]}"
shift || true
DEVICES=("$@")
[ ${#DEVICES[@]} -gt 0 ] || DEVICES=(local-task hip)
PY="${MLXCEL_ORACLE_PYTHON:-$ROOT/spike/openxla/.venv/bin/python}"
PROBE="$ROOT/target/release/examples/xla_ssm_probe"
ORACLE="$ROOT/spike/openxla/delta_oracle.py"
CAP="${MLXCEL_DELTA_CAPACITY:-256}"

# name | oracle arguments. Both gate modes, one decode step, and the three
# prefill boundaries (real_len < capacity, = capacity, not a chunk multiple).
CASES=(
  "decode-scalar|--gate scalar --mode decode"
  "decode-scalar-b3|--gate scalar --mode decode --batch 3"
  "decode-per-channel|--gate per_channel --mode decode"
  "decode-per-channel-b3|--gate per_channel --mode decode --batch 3"
  "prefill-scalar-partial|--gate scalar --mode prefill --capacity $CAP --real-len 100"
  "prefill-scalar-full|--gate scalar --mode prefill --capacity $CAP --real-len $CAP"
  "prefill-scalar-partial-chunk|--gate scalar --mode prefill --capacity 250 --real-len 197"
  "prefill-scalar-carried|--gate scalar --mode prefill --capacity $CAP --real-len 150 --seed 11"
  "prefill-per-channel-partial|--gate per_channel --mode prefill --capacity $CAP --real-len 100"
  "prefill-per-channel-full|--gate per_channel --mode prefill --capacity $CAP --real-len $CAP"
  "prefill-per-channel-partial-chunk|--gate per_channel --mode prefill --capacity 250 --real-len 197"
)

failed=0
for case in "${CASES[@]}"; do
  name="${case%%|*}"
  read -r -a oracle_args <<<"${case#*|}"
  inputs="$OUT/$name/inputs"
  "$PY" "$ORACLE" --emit-inputs "$inputs" "${oracle_args[@]}" 2>/dev/null
  for device in "${DEVICES[@]}"; do
    result="$OUT/$name/$device"
    echo "== $name on $device"
    if "$PROBE" --kernel delta --inputs "$inputs" --device "$device" --out "$result" &&
      "$PY" "$ORACLE" --check "$result" --inputs "$inputs" --json "$result/check.json"; then
      :
    else
      failed=1
    fi
  done
done
[ "$failed" -eq 0 ] && echo "DELTA GATE: PASS" || echo "DELTA GATE: FAIL"
exit "$failed"
