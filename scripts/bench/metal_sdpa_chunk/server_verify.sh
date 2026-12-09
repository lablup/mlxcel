#!/usr/bin/env bash
# Server-path companion to verify.sh (issue #3033): one greedy streaming chat
# request per MLXCEL_METAL_ATTENTION_CHUNK value against `mlxcel serve`, with
# the server's peak memory footprint from `/usr/bin/time -l` (read after the
# server exits), TTFT from server_ttft.py, and the number of SDPA calls the
# Metal gate chunked.
#
# Usage, from the repository root after `cargo build --release --bin mlxcel`:
#   scripts/bench/metal_sdpa_chunk/server_verify.sh <out_dir> <model> [prompt_tokens]
# Environment: MLXCEL_BIN, MODELS_DIR, PORT (default 8110), GEN_TOKENS (48),
#   COOLDOWN_S   idle seconds before each arm, so the GPU is back at its
#                baseline temperature and the second arm does not merely inherit
#                the first arm's heat. Default 0 keeps the historical behaviour.
#                A measured run that reports a difference needs this set: issue
#                #3052 recorded +9.1% on 27B and +13.7% on server TTFT that were
#                pure ordering artifacts, with 0 gated calls.
#   REPEATS      repetitions per metal_chunk value (default 1). The arm order
#                alternates on each repetition, so a monotone thermal ramp lands
#                on both arms instead of always on the second one.
set -euo pipefail

OUT_DIR=${1:?usage: server_verify.sh <out_dir> <model> [prompt_tokens]}
MODEL=${2:?model directory name}
TOKENS=${3:-28000}
MLXCEL_BIN=${MLXCEL_BIN:-target/release/mlxcel}
MODELS_DIR=${MODELS_DIR:-models}
PORT=${PORT:-8110}
GEN_TOKENS=${GEN_TOKENS:-48}
COOLDOWN_S=${COOLDOWN_S:-0}
REPEATS=${REPEATS:-1}
HERE=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$OUT_DIR"
if pgrep -x mlxcel-server >/dev/null || pgrep -x mlxcel >/dev/null; then
  echo "another mlxcel process is running; refusing to share the GPU" >&2
  exit 1
fi
prompt_file="$OUT_DIR/prompt_${TOKENS}.txt"
[ -f "$prompt_file" ] || python3 "$HERE/make_prompt.py" "$TOKENS" > "$prompt_file"

cooldown() {
  [ "$COOLDOWN_S" = 0 ] && return 0
  echo "cooldown ${COOLDOWN_S}s" >&2
  sleep "$COOLDOWN_S"
}

for rep in $(seq 1 "$REPEATS"); do
  # Alternate the arm order per repetition: a monotone thermal ramp then lands
  # on both arms across repetitions instead of always on the second.
  if [ $((rep % 2)) -eq 0 ]; then order="1 0"; else order="0 1"; fi
  for metal_chunk in $order; do
    cooldown
    tag="$OUT_DIR/server_${MODEL}_${TOKENS}_r${rep}_mc${metal_chunk}"
    MLXCEL_METAL_ATTENTION_CHUNK="$metal_chunk" RUST_LOG=mlxcel_core::layers=debug NO_COLOR=1 \
      /usr/bin/time -l "$MLXCEL_BIN" serve -m "$MODELS_DIR/$MODEL" --host 127.0.0.1 --port "$PORT" --parallel 1 \
      > "$tag.server.out" 2> "$tag.server.err" &
    time_pid=$!
    for _ in $(seq 1 600); do
      curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
      sleep 1
    done
    python3 "$HERE/server_ttft.py" "$PORT" "$prompt_file" "$GEN_TOKENS" "$MODEL" > "$tag.json"
    pkill -TERM -x mlxcel || true
    wait "$time_pid" || true
    peak=$(awk '/peak memory footprint/ {print $1}' "$tag.server.err" | tail -1)
    chunked=$(grep -c 'query-chunking' "$tag.server.err" || true)
    summary=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("ttft_s=%.2f prompt_tokens=%s" % (d["ttft_s"], d["prompt_tokens"]))' "$tag.json")
    echo "$(basename "$tag"): peak=$peak chunked_calls=$chunked $summary"
  done
done
# Compare the two arms within each repetition, not across repetitions: the whole
# point of REPEATS is that repetition N is a separate measurement.
for rep in $(seq 1 "$REPEATS"); do
  python3 - "$rep" "$OUT_DIR/server_${MODEL}_${TOKENS}_r${rep}_mc0.json" "$OUT_DIR/server_${MODEL}_${TOKENS}_r${rep}_mc1.json" <<'EOF'
import json, sys
rep = sys.argv[1]
a, b = (json.load(open(p))["text"] for p in sys.argv[2:4])
print("r%s completion %s" % (rep, "identical" if a == b else "DIFFERS"))
EOF
done
