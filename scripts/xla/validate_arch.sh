#!/usr/bin/env bash
# One-command per-architecture validation for the OpenXLA / IREE backend (issue #496).
#
# Given a checkpoint, this drives every gate an architecture must pass:
#
#   [structural] byte-exact emitter regression (pure Rust, no GPU) - a fast
#                pre-gate that the registered fixtures still emit their goldens.
#   [gate 1/2]   single-sequence greedy vs an HF fp32 oracle (xla_oracle_check).
#                HF is a reference, not ground truth: a stream that leaves it is
#                judged by the logit margins and candidates of both sides. It
#                passes when both have the same two candidates almost level (a
#                near-tie); anything else needs analysis (issue #4248).
#   [gate 2/2]   serve reference-exact: every batched request equals its single-seq
#                reference (xla_batch_bench). Recurrent models (Mamba2) run it too:
#                their per-slot state is carried by the continuous-batching engine
#                (issue #3340).
#
# The oracle is produced here too: spike/openxla/oracle_continuation.py loads the
# checkpoint in fp32 (dequantizing an MLX 4-bit/8-bit checkpoint offline first) and
# records the greedy continuation the token-exact gate diffs against, with the top
# logits of every step. Set its python up with spike/openxla/setup-oracle.sh.
# Without that environment the reference is this backend's own CPU f32 run, a
# self-comparison that cannot catch a wrong graph; the summary says which one ran.
#
# LLaVA's host vision/projector plus prepared-embeddings path has a separate
# independent HF stage oracle and CLI/server gate:
#   scripts/xla/validate_llava_reference.sh --help
#
# The two execution gates need a real IREE build (the `xla-iree` feature), so set
# the IREE environment first (see src/lib/mlxcel-xla/README.md):
#   - CPU (prebuilt dist):  export IREE_DIST=/path/to/iree-dist
#   - CUDA (GB10):          eval "$(scripts/iree/setup-cuda.sh --env)"    (--device cuda)
#   - ROCm (HIP):           eval "$(scripts/iree/setup-rocm.sh --env)"    (--device hip)
#   - macOS (Metal):        eval "$(scripts/iree/setup-macos.sh --env)"
# The structural pre-gate needs none of that; run it alone with --structural-only.
#
# Usage:
#   scripts/xla/validate_arch.sh --model <checkpoint> [options]
#
# Options:
#   --model <dir>       checkpoint directory (required)
#   --device <name>     IREE HAL device (default: $MLXCEL_XLA_DEVICE or local-task)
#   --prompt <text>     oracle prompt, used as written; BOS is added as in serving
#                       unless the text spells it out (default: a question in the
#                       checkpoint's chat template, or "The capital of France is"
#                       for a checkpoint without one)
#   --max-new <n>       oracle continuation length / token-exact steps (default: 40)
#   --batch <n>         serve B_max slots (default: 4)
#   --requests <n>      serve request count (default: 2*batch)
#   --maxcap <n>        serve per-request token budget clamp (default: 24)
#   --oracle <json>     oracle JSON path (default: a temp file); reused if it exists
#                       and does not record another model name or --max-new
#   --require-hf-oracle fail before any build unless gate 1 can compare against HF,
#                       and fail when the HF stream only repeats itself; a
#                       reused --oracle must record its model name and length
#                       (also: MLXCEL_REQUIRE_HF_ORACLE=1)
#   --near-tie-margin <x>  largest logit margin of a near-tie (default: 0.05)
#   --skip-structural   skip the byte-exact pre-gate
#   --structural-only   run only the byte-exact pre-gate (no IREE build, no GPU)
#   --single-only       run the pre-gate and gate 1 only (no serve gate)
#   -h, --help          this help
#
# Exit status: 0 only if every run gate passes (gate 1 token-exact or near-tie),
# 1 if one does not, 2 on a usage error, a missing required oracle, or a reused
# oracle of another model or length.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The oracle venv (spike/openxla/README.md) is gitignored; override its python with
# MLXCEL_ORACLE_PYTHON when it lives outside this checkout (e.g. a shared setup).
VENV_PY="${MLXCEL_ORACLE_PYTHON:-$REPO_ROOT/spike/openxla/.venv/bin/python}"
ORACLE_PY="$REPO_ROOT/spike/openxla/oracle_continuation.py"

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//; $d'; }

MODEL=""
DEVICE="${MLXCEL_XLA_DEVICE:-local-task}"
PROMPT="The capital of France is"
# Replaces the default prompt when the checkpoint has a chat template: an
# instruction-tuned model given a bare sentence may only repeat a word, and then
# a token-exact stream proves little (issue #4248).
CHAT_PROMPT="Explain in one paragraph why the sky is blue."
MAXNEW=40
BATCH=4
REQUESTS=""
MAXCAP=24
ORACLE=""
SKIP_STRUCTURAL=0
STRUCTURAL_ONLY=0
SINGLE_ONLY=0
REQUIRE_HF=0
case "${MLXCEL_REQUIRE_HF_ORACLE:-}" in ""|0|false) ;; *) REQUIRE_HF=1 ;; esac
NEAR_TIE_MARGIN=""
TEMP_ORACLE=""

cleanup() {
  if [ -n "$TEMP_ORACLE" ] && [ -f "$TEMP_ORACLE" ]; then
    rm -f "$TEMP_ORACLE"
  fi
}
trap cleanup EXIT

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="${2:?}"; shift 2 ;;
    --device) DEVICE="${2:?}"; shift 2 ;;
    --prompt) PROMPT="${2:?}"; CHAT_PROMPT=""; shift 2 ;;
    --max-new) MAXNEW="${2:?}"; shift 2 ;;
    --batch) BATCH="${2:?}"; shift 2 ;;
    --requests) REQUESTS="${2:?}"; shift 2 ;;
    --maxcap) MAXCAP="${2:?}"; shift 2 ;;
    --oracle) ORACLE="${2:?}"; shift 2 ;;
    --require-hf-oracle) REQUIRE_HF=1; shift ;;
    --near-tie-margin) NEAR_TIE_MARGIN="${2:?}"; shift 2 ;;
    --skip-structural) SKIP_STRUCTURAL=1; shift ;;
    --structural-only) STRUCTURAL_ONLY=1; shift ;;
    --single-only) SINGLE_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

# A top-level string or number field of an oracle JSON, or nothing when the file
# was written before the field existed.
oracle_field() {
  sed -n 's/.*"'"$2"'": *"\{0,1\}\([^",}]*\).*/\1/p' "$1" | head -n 1
}

# --- a reused oracle must belong to this run ---
if [ -n "$ORACLE" ] && [ -f "$ORACLE" ] && [ "$STRUCTURAL_ONLY" -eq 0 ]; then
  ORACLE_MODEL="$(oracle_field "$ORACLE" model_name)"
  if [ -n "$ORACLE_MODEL" ] && [ "$ORACLE_MODEL" != null ] && [ -d "$MODEL" ]; then
    MODEL_NAME="$(basename "$(cd "$MODEL" && pwd -P)")"
    if [ "$ORACLE_MODEL" != "$MODEL_NAME" ]; then
      echo "error: $ORACLE was made from model '$ORACLE_MODEL', not '$MODEL_NAME'" >&2
      exit 2
    fi
  fi
  ORACLE_COUNT="$(oracle_field "$ORACLE" token_count)"
  if [ -n "$ORACLE_COUNT" ] && [ "$ORACLE_COUNT" != "$MAXNEW" ]; then
    echo "error: $ORACLE holds $ORACLE_COUNT tokens, but --max-new is $MAXNEW" >&2
    exit 2
  fi
fi

# --- a required HF oracle, checked before anything is built ---
if [ "$REQUIRE_HF" -eq 1 ] && [ "$STRUCTURAL_ONLY" -eq 0 ]; then
  if [ -n "$ORACLE" ] && [ -f "$ORACLE" ]; then
    KIND="$(oracle_field "$ORACLE" oracle_kind)"
    if [ "$KIND" != "hf" ]; then
      echo "error: an HF oracle is required, but $ORACLE records its source as '${KIND:-unknown}'" >&2
      exit 2
    fi
    if [ -z "$ORACLE_MODEL" ] || [ "$ORACLE_MODEL" = null ] || [ -z "$ORACLE_COUNT" ]; then
      echo "error: an HF oracle is required, but $ORACLE does not record its model_name and token_count" >&2
      exit 2
    fi
  elif [ ! -x "$VENV_PY" ]; then
    echo "error: an HF oracle is required, but there is no python at $VENV_PY (run spike/openxla/setup-oracle.sh and set MLXCEL_ORACLE_PYTHON)" >&2
    exit 2
  elif ! "$VENV_PY" -c 'import torch, transformers' >/dev/null 2>&1; then
    echo "error: an HF oracle is required, but $VENV_PY cannot import torch and transformers (run spike/openxla/setup-oracle.sh)" >&2
    exit 2
  fi
fi

# --- structural pre-gate (fast, pure Rust, no GPU / IREE) ---
if [ "$SKIP_STRUCTURAL" -eq 0 ]; then
  echo "== [structural] byte-exact + per-family signature emitter gate (cargo test) =="
  # The whole validation tests module: the byte-exact goldens
  # (registered_fixtures_are_byte_exact) plus the golden-less dense-family
  # signatures (structural_families_emit_expected_signature, issue #497). The
  # goldens are frozen at the default prefill chunk, so an override exported for
  # the execution tiers stays out of this one (issue #3591).
  env -u MLXCEL_XLA_MOE_PREFILL_CHUNK \
    cargo test -p mlxcel-xla --lib validation::tests -- --nocapture
  echo "[structural] PASS"
fi
if [ "$STRUCTURAL_ONLY" -eq 1 ]; then
  echo "RESULT: PASS (structural only)"
  exit 0
fi

# --- validation of the execution-tier inputs ---
[ -n "$MODEL" ] || { echo "error: --model is required" >&2; usage; exit 2; }
[ -d "$MODEL" ] || { echo "error: model directory not found: $MODEL" >&2; exit 2; }
REQUESTS="${REQUESTS:-$((2 * BATCH))}"

echo "== validate_arch: model=$MODEL device=$DEVICE =="

# --- Tier 1: produce or reuse the fp32 oracle ---
if [ -n "$ORACLE" ] && [ -f "$ORACLE" ]; then
  KIND="$(oracle_field "$ORACLE" oracle_kind)"
  ORACLE_LABEL="reused $ORACLE (source: ${KIND:-not recorded})"
  echo "== [oracle] reusing existing oracle -> $ORACLE =="
elif [ -x "$VENV_PY" ]; then
  if [ -z "$ORACLE" ]; then
    TEMP_ORACLE="$(mktemp -t xla_oracle.XXXXXX.json)"
    ORACLE="$TEMP_ORACLE"
  fi
  ORACLE_LABEL="hf ($VENV_PY)"
  echo "== [oracle] producing HF fp32 continuation -> $ORACLE =="
  "$VENV_PY" "$ORACLE_PY" --model "$MODEL" --out "$ORACLE" \
    --prompt "$PROMPT" ${CHAT_PROMPT:+--chat-prompt "$CHAT_PROMPT"} --max-new "$MAXNEW"
else
  if [ -z "$ORACLE" ]; then
    TEMP_ORACLE="$(mktemp -t xla_oracle.XXXXXX.json)"
    ORACLE="$TEMP_ORACLE"
  fi
  ORACLE_LABEL="xla-f32 self-comparison"
  echo "== [oracle] oracle venv not found at $VENV_PY; producing XLA local-task f32 continuation -> $ORACLE =="
  MLXCEL_XLA_PRECISION=f32 cargo run --release --features xla-iree --example xla_traj_dump -- \
    --model "$MODEL" --device local-task --prompt "$PROMPT" \
    ${CHAT_PROMPT:+--chat-prompt "$CHAT_PROMPT"} --max-new "$MAXNEW" --out "$ORACLE"
fi

# --- Gate 1/2: token-exact single-sequence vs the oracle ---
echo "== [gate 1/2] token-exact single-seq (xla_oracle_check) =="
# The codes of mlxcel_xla::gate_exit_code; anything else is a failed run.
gate1=0
cargo run --release --features xla-iree --example xla_oracle_check -- \
  --model "$MODEL" --oracle "$ORACLE" --device "$DEVICE" \
  ${NEAR_TIE_MARGIN:+--near-tie-margin "$NEAR_TIE_MARGIN"} || gate1=$?
case "$gate1" in
  0) GATE1_LABEL="PASS" ;;
  3) GATE1_LABEL="PASS (diverged at near-ties only, see the margins above)"; gate1=0 ;;
  4)
    if [ "$REQUIRE_HF" -eq 1 ]; then
      GATE1_LABEL="FAIL (weak reference: it repeats itself, give another --prompt)"
    else
      GATE1_LABEL="PASS (WEAK: the reference repeats itself and proves little)"
      gate1=0
    fi
    ;;
  *) GATE1_LABEL="FAIL (needs analysis, see above; HF is a reference, not ground truth)" ;;
esac

# --- Gate 2/2: serve reference-exact (reuses the oracle's prompt_ids) ---
gate2=0
if [ "$SINGLE_ONLY" -eq 0 ]; then
  echo "== [gate 2/2] serve reference-exact (xla_batch_bench) =="
  cargo run --release --features xla-iree --example xla_batch_bench -- \
    --model "$MODEL" --prompts "$ORACLE" --device "$DEVICE" \
    --batch "$BATCH" --requests "$REQUESTS" --maxcap "$MAXCAP" || gate2=$?
fi

echo ""
echo "== summary =="
echo "oracle: $ORACLE_LABEL"
[ "$SKIP_STRUCTURAL" -eq 0 ] && echo "structural (byte-exact) : PASS" || echo "structural (byte-exact) : SKIPPED"
echo "token-exact single-seq  : $GATE1_LABEL"
if [ "$SINGLE_ONLY" -eq 1 ]; then
  echo "serve reference-exact   : SKIPPED (--single-only)"
  if [ "$gate1" -eq 0 ]; then
    echo "RESULT: PASS (single-sequence gate)"
    exit 0
  fi
  echo "RESULT: FAIL"
  exit 1
fi
[ "$gate2" -eq 0 ] && echo "serve reference-exact   : PASS" || echo "serve reference-exact   : FAIL"
if [ "$gate1" -eq 0 ] && [ "$gate2" -eq 0 ]; then
  echo "RESULT: PASS (both execution gates)"
  exit 0
fi
echo "RESULT: FAIL"
exit 1
