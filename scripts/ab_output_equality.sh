#!/usr/bin/env bash
# Output-equality gate for an A/B arm.
#
# The throughput half of an A/B says whether a change is faster. This is the
# other half: whether it still produces the same text. It exists because doing
# that comparison by hand keeps reintroducing the same two errors.
#
#   1. Sampling. `generation_config.json` can enable sampling on its own, and
#      then the comparison is between two samples, not two implementations, so
#      an unchanged arm "fails" and a broken one can pass. Both arms run at
#      `--temp 0` here, always.
#   2. The reasoning channel. `mlxcel generate` suppresses `<think>` content by
#      default, so a reasoning model whose generation is cut off inside the
#      channel prints an empty content channel. Comparing empty against empty
#      passes while comparing nothing at all, and reading it as breakage has
#      twice cost an afternoon (glm-4.1v, then nvidia-nemotron-3-nano-30b-a3b
#      during the RMS-norm A/B). Both arms run with `--show-reasoning` here, so
#      the comparison covers every generated token.
#
# A third error is structural rather than per-run: an output difference is only
# attributable to the arm if the baseline agrees with ITSELF. Some families are
# not bitwise stable run to run (the f16 reduction-order jitter class), and on
# those a difference between arms means nothing. The script therefore runs the
# baseline twice as a control and reports INCONCLUSIVE, not FAIL, when the
# control disagrees.
#
# Usage:
#   ./scripts/ab_output_equality.sh --baseline target/release/mlxcel.before \
#                                   --arm target/release/mlxcel \
#                                   --model models/mlx/granite-4.0-h-tiny-4bit
#
#   --model / --prompt repeat, and every (model, prompt) pair is checked.
#
#   --allow-identical-binaries lets the two arms hold the same bytes. Without it
#   that is refused, because a `cargo build` that no-ops leaves the copied-aside
#   baseline and the "rebuilt" arm identical and every pair reports EQUAL.
#
# That refusal bounds one failure mode, not the class. It catches a build that
# no-opped entirely, where the arm is the baseline byte for byte. A build that
# recompiled the Rust but reused stale C++ objects produces two binaries that
# differ in bytes, so the check passes while the change under test is still
# absent from the arm. Reading the build log for the translation unit you edited
# is what covers that, and this script does not replace it.
#
# Producing the baseline binary: build at the unpatched commit, copy the binary
# aside, apply the patch, rebuild.
#
#   git stash && cargo build --release --features metal,accelerate --bin mlxcel
#   /bin/cp target/release/mlxcel target/release/mlxcel.before
#   git stash pop && cargo build --release --features metal,accelerate --bin mlxcel
#
# Exit status: 0 all pairs equal, 1 at least one pair differs or a run failed (a
# run whose output has no recognizable text counts as failed), 2 at least one pair
# inconclusive (unstable baseline) and none differ, or the output directory cannot be created.

set -uo pipefail

BASELINE_BIN=""
ARM_BIN="./target/release/mlxcel"
MAX_TOKENS=128
ALLOW_IDENTICAL_BINS=0
OUT_DIR=""
MODELS=()
PROMPTS=()

usage() {
  # Print the whole header comment block rather than a hard-coded line range.
  # The range spelling (`sed -n '2,45p'`) silently truncated the last line as
  # soon as the header grew, which is how the documented exit statuses went
  # missing from `--help`.
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
  exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --baseline) BASELINE_BIN="$2"; shift 2 ;;
    --arm) ARM_BIN="$2"; shift 2 ;;
    --model) MODELS+=("$2"); shift 2 ;;
    --prompt) PROMPTS+=("$2"); shift 2 ;;
    -n|--max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --allow-identical-binaries) ALLOW_IDENTICAL_BINS=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown argument: $1" >&2; usage 1 ;;
  esac
done

if [[ -z "$BASELINE_BIN" ]]; then
  echo "error: --baseline is required (the binary built without the change)" >&2
  exit 1
fi
for bin in "$BASELINE_BIN" "$ARM_BIN"; do
  [[ -x "$bin" ]] || { echo "error: not an executable: $bin" >&2; exit 1; }
done
if [[ "$(cd "$(dirname "$BASELINE_BIN")" && pwd)/$(basename "$BASELINE_BIN")" \
      == "$(cd "$(dirname "$ARM_BIN")" && pwd)/$(basename "$ARM_BIN")" ]]; then
  echo "error: --baseline and --arm are the same file; the comparison would be vacuous" >&2
  exit 1
fi
# Two distinct paths holding identical bytes is the other vacuous comparison, and
# it is the one that actually happens: the documented recipe above copies the
# binary aside and rebuilds, and a `cargo build` that no-ops leaves the copy and
# the rebuild byte-identical. That no-op after a bridge `.cpp` edit reproduced on
# an M5 Max on 2026-09-09 (0.12s, nothing recompiled) while an M1 Ultra rebuilt
# normally, so the arm can silently be the baseline and every pair then reports
# EQUAL for the wrong reason. Refuse by default. A source change that genuinely
# compiles to the same bytes is possible, so `--allow-identical-binaries` exists,
# but it has to be asked for.
if [[ "$ALLOW_IDENTICAL_BINS" -eq 0 ]] && cmp -s "$BASELINE_BIN" "$ARM_BIN"; then
  echo "error: --baseline and --arm are byte-identical binaries at different paths." >&2
  echo "       The arm was probably never rebuilt (see the cargo no-op note above)." >&2
  echo "       Rebuild and check the build log, or pass --allow-identical-binaries." >&2
  exit 1
fi
if [[ ${#MODELS[@]} -eq 0 ]]; then
  echo "error: at least one --model is required" >&2
  exit 1
fi
if [[ ${#PROMPTS[@]} -eq 0 ]]; then
  # Two shapes: a short factual completion, and a longer instruction that keeps
  # a reasoning model inside its channel for a while.
  PROMPTS=(
    "The capital of France is"
    "List three prime numbers greater than 100 and explain briefly how you checked each one."
  )
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ab_output_equality.XXXXXX")" || {
    echo "error: could not create output directory" >&2
    exit 2
  }
fi
if [[ -z "$OUT_DIR" ]] || ! mkdir -p "$OUT_DIR"; then
  echo "error: could not create output directory" >&2
  exit 2
fi

echo "baseline: $BASELINE_BIN"
echo "arm:      $ARM_BIN"
echo "tokens:   $MAX_TOKENS   (temp 0, --show-reasoning forced)"
echo "outputs:  $OUT_DIR"
echo

# Print the echoed prompt and the reply from one saved stdout, byte for byte.
#
# `mlxcel generate` prints its loader banner and a `Generating...` line before
# that text, and two newlines, the timing line and a Qwen4 run's PLE and expert
# arena lines after it. A reply can hold any of those lines itself, so the text
# is cut out by position: deleting every line that looks like framing would hide
# a difference in the reply. Output without the whole frame, echo included, is an
# error, because two empty texts would compare equal.
extract_text() {
  python3 - "$1" "$2" "$3" "$MAX_TOKENS" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

out, prompt, loop_model, budget = sys.argv[1:]
raw_path = Path(out + ".raw")
# Commit to the first banner before checking the echo. A later one may be
# reply text. The leading newline also lets the banner start at byte zero.
banner, _, body = (b"\n" + raw_path.read_bytes()).partition(b"\nGenerating...\n")
echo = re.escape(os.fsencode(prompt))
frame = re.fullmatch(
    rb"(" + echo + rb".*)\n\n"
    rb"\[Generated \d+ tokens in \d+\.\d\ds = \d+\.\d\d tok/s\]\n"
    rb"(?:\[PLE table \((?:mmap|direct|ram)\): \d+ lookups, \d+ rows, \d+\.\d% hit, "
    rb"\d+ misses, \d+\.\d MiB read, \d+\.\d ms, \d+ rows gathered ahead\]\n)?"
    rb"(?:\[Expert arena: \d+\.\d\d GB, \d+ slots, \d+\.\d% hit, \d+ misses, "
    rb"\d+\.\d MiB read, \d+\.\d ms I/O, \d+\.\d ms router sync, \d+ windows\]\n)?",
    body,
    re.DOTALL,
)
if frame is None:
    sys.exit(f"error: no complete `mlxcel generate` output for this prompt in {raw_path}")
text = frame.group(1)
# Only an explicit XLA selection can print this line. A binary built
# without XLA still loads an MLX model even if the switch is set.
if (
    os.environ.get("MLXCEL_BACKEND") == "xla"
    and "MLXCEL_XLA_CONTEXT_CAPACITY" not in os.environ
    and b"Loading model from " not in banner
):
    text = re.sub(
        rb"\A(" + echo + rb"\n?)OpenXLA context capacity: \d+ for \d+ prompt "
        rb"\+ up to \d+ generated tokens \(request-sized; MLXCEL_XLA_CONTEXT_CAPACITY pins one shape\)\n",
        rb"\1",
        text,
    )
elif loop_model and b"Loading model from " in banner:
    # Only ACE-Music's looped Qwen 3.5 has a fixed position table. Rebuild
    # the exact clamp notice from the rendered prompt count, not the reply.
    # Without both pieces of evidence, keep the line as potential reply text.
    try:
        config = json.loads((Path(loop_model) / "config.json").read_bytes())
    except (OSError, ValueError):
        config = {}
    stderr = Path(out + ".err").read_bytes()
    ids = re.search(rb"^\[prompt ids \((\d+)\): [^\n]*\]$", stderr, re.MULTILINE)
    if ids and config.get("model_type") in ("qwen3_5", "qwen3_5_text"):
        limit = 24576
        room = limit - int(ids.group(1))
        if 0 < room < int(budget):
            notice = f"Max tokens: {int(budget)} -> {room} (this model runs at most {limit} tokens)\n"
            text = re.sub(rb"\A(" + echo + rb"\n?)" + re.escape(notice.encode()), rb"\1", text)
sys.stdout.buffer.write(text)
PY
}

# Run one generation and save its raw stdout, its stderr and the extracted text.
#
# Redirecting stdout to a file also makes `is_terminal()` false, so
# `--show-reasoning` emits no dim SGR codes and the captured text is plain. A
# failed extraction fails the run and leaves its reason in the stderr file. That
# file is opened first, so it also says when the text file cannot be opened. The
# text file is emptied before the run, so a failed run keeps no text from an
# earlier one in the same --out-dir.
run_one() {
  local bin="$1" model="$2" prompt="$3" out="$4"
  local loop_model="$model"
  {
    # Request token IDs on stderr only for checkpoints with ACE loop markers.
    [[ -f "$model" ]] && loop_model="$(dirname "$model")"
    if [[ -f "$loop_model/loop/config.json" || -f "$loop_model/loop/weights.safetensors" ]]; then
      local -x MLXCEL_PRINT_TOKEN_IDS=1
    else
      loop_model=""
    fi
    "$bin" generate -m "$model" -p "$prompt" -n "$MAX_TOKENS" --temp 0 --show-reasoning \
      > "$out.raw" \
      && extract_text "$out" "$prompt" "$loop_model"
  } 2> "$out.err" > "$out"
}

fail=0
inconclusive=0
pair=0
printf '%-52s %-44s %s\n' "MODEL" "PROMPT" "RESULT"
for model in "${MODELS[@]}"; do
  model_tag="$(basename "$model")"
  for prompt in "${PROMPTS[@]}"; do
    pair=$((pair + 1))
    stem="$OUT_DIR/$(printf '%02d' "$pair")_${model_tag}"
    prompt_tag="$(printf '%s' "$prompt" | cut -c1-40)"

    if ! run_one "$BASELINE_BIN" "$model" "$prompt" "${stem}.baseline"; then
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "ERROR (baseline run failed, see ${stem}.baseline.err)"
      fail=1
      continue
    fi
    if ! run_one "$BASELINE_BIN" "$model" "$prompt" "${stem}.control"; then
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "ERROR (control run failed, see ${stem}.control.err)"
      fail=1
      continue
    fi
    if ! run_one "$ARM_BIN" "$model" "$prompt" "${stem}.arm"; then
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "ERROR (arm run failed, see ${stem}.arm.err)"
      fail=1
      continue
    fi

    if ! cmp -s "${stem}.baseline" "${stem}.control"; then
      # The baseline does not reproduce itself, so nothing can be attributed to
      # the arm on this pair. Say so rather than reporting a difference.
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "INCONCLUSIVE (baseline is not run-to-run stable)"
      inconclusive=1
      continue
    fi
    if cmp -s "${stem}.baseline" "${stem}.arm"; then
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "EQUAL"
    else
      printf '%-52s %-44s %s\n' "$model_tag" "$prompt_tag" "DIFFERS"
      fail=1
    fi
  done
done

echo
if [[ $fail -ne 0 ]]; then
  echo "result: at least one pair differs or errored. Diff the saved files under $OUT_DIR."
  exit 1
fi
if [[ $inconclusive -ne 0 ]]; then
  echo "result: no differences, but at least one baseline was not stable against itself."
  echo "        Those pairs prove nothing about the arm; pick a stable checkpoint or"
  echo "        use the teacher-forced logit trace instead (docs/benchmarks.md)."
  exit 2
fi
echo "result: every pair is byte-identical between baseline and arm."
