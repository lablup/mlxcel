#!/usr/bin/env bash
# Regression coverage for the text comparison in scripts/ab_output_equality.sh.
#
# The gate used to delete every line that looked like CLI framing, and all
# trailing blank lines, before comparing. Replies that differed only there were
# reported EQUAL, and so were two runs that printed no recognizable reply. The
# cases below run the real script on fake binaries that replay canned
# `mlxcel generate` stdout, so they need no build and no model.

set -uo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
gate="$repo_root/scripts/ab_output_equality.sh"

work="$(mktemp -d "${TMPDIR:-/tmp}/ab-output-equality-test.XXXXXX")" || exit 1
[[ -n "$work" && -d "$work" ]] || exit 1
trap 'rm -rf "$work"' EXIT

failures=0

fail() {
  echo "FAIL [$1]: $2" >&2
  failures=$((failures + 1))
}

# Prints <fake>.1 on its first run and <fake>.2 on its second, the baseline's
# control. It fails unless the gate forces both flags.
cat > "$work/baseline" <<'FAKE'
#!/usr/bin/env bash
[[ "$*" == *" --temp 0 --show-reasoning"* ]] || exit 1
run=1
[[ -e "$0.ran" ]] && run=2
: > "$0.ran"
if [[ -n "${MLXCEL_PRINT_TOKEN_IDS:-}" && ! -f "${0%/*}/omit-ids" ]]; then
  echo '[prompt ids (3): 11 22 33]' >&2
fi
cat "$0.$run"
FAKE
chmod +x "$work/baseline"
cp "$work/baseline" "$work/arm"

prompt='Say hi'
budget=128
unset MLXCEL_PRINT_TOKEN_IDS
# OpenXLA prints its capacity line only while this is unset.
unset MLXCEL_XLA_CONTEXT_CAPACITY MLXCEL_BACKEND

# check <name> <exit status> <verdict> <baseline stdout> <arm stdout> [control stdout]
check() {
  local name="$1" expected="$2" verdict="$3" output status
  printf '%s' "$4" > "$work/baseline.1"
  printf '%s' "${6-$4}" > "$work/baseline.2"
  printf '%s' "$5" > "$work/arm.1"
  rm -f "$work/baseline.ran" "$work/arm.ran"
  output="$("$gate" --baseline "$work/baseline" --arm "$work/arm" --allow-identical-binaries \
    --model "$work/models/fake" --prompt "$prompt" -n "$budget" --out-dir "$work/$name" 2>&1)"
  status=$?
  if [[ "$status" -eq "$expected" && "$output" == *"$verdict"* ]]; then
    echo "ok   [$name]"
  else
    fail "$name" "expected $verdict and exit $expected, got exit $status"
    sed 's/^/    /' <<< "$output" >&2
  fi
}

# saved <name> <text>: the arm's extracted text in that case is exactly <text>.
saved() {
  printf '%s' "$2" | cmp - "$work/$1/01_fake.arm" \
    || fail "$1" "the saved text is not the exact echo and reply"
}

# reason <name> <run> <text>: the stderr file an ERROR row points at has <text>.
reason() {
  grep -qF "$3" "$work/$1/01_fake.$2.err" \
    || fail "$1" "the stderr file does not say why the $2 run failed"
}

mlx=$'Runtime device: GPU\nLoading model from "models/fake"...\nGenerating...\n'
xla=$'Runtime device: CPU\nGenerating...\n'
text=$'Say hi\nHi there'
timing=$'\n\n[Generated 2 tokens in 0.01s = 200.00 tok/s]\n'
slower=$'\n\n[Generated 2 tokens in 0.04s = 50.00 tok/s]\n'
qwen4=$'[PLE table (mmap): 3 lookups, 6 rows, 50.0% hit, 3 misses, 0.1 MiB read, 0.2 ms, 0 rows gathered ahead]\n[Expert arena: 1.00 GB, 64 slots, 90.0% hit, 7 misses, 1.5 MiB read, 0.3 ms I/O, 0.1 ms router sync, 2 windows]\n'

check framing-differs 0 EQUAL "$mlx$text$timing" "$mlx$text$slower$qwen4" "$mlx$text$slower"
check trailing-newline 1 DIFFERS "$mlx$text$timing" "$mlx$text"$'\n'"$timing"
# The arm's reply ends in a copy of the timing line, ahead of the real one.
check timing-line-in-reply 1 DIFFERS "$mlx$text$timing" "$mlx$text$timing$timing"
check unstable-baseline 2 INCONCLUSIVE "$mlx$text$timing" "$mlx$text$timing" "$mlx$text"$'\n'"$timing"

check malformed-ple 1 'ERROR (arm run failed' "$mlx$text$timing" "$mlx$text$timing"$'[PLE table invalid]\n'
check malformed-arena 1 'ERROR (arm run failed' "$mlx$text$timing" "$mlx$text$timing"$'[Expert arena: ]\n'
check missing-banner 1 'ERROR (baseline run failed' "$text$timing" "$text$timing"
reason missing-banner baseline 'error: no complete'
check missing-echo 1 'ERROR (baseline run failed' "$mlx$timing" "$mlx$timing"
check wrong-echo-then-banner 1 'ERROR (arm run failed' "$mlx$text$timing" \
  "$mlx"$'wrong echo\nGenerating...\n'"$text$timing"
reason wrong-echo-then-banner arm 'error: no complete'
check missing-timing 1 'ERROR (arm run failed' "$mlx$text$timing" "$mlx$text"
check malformed-timing 1 'ERROR (arm run failed' "$mlx$text$timing" \
  "$mlx$text"$'\n\n[Generated 2 tokens in 0..01s = . tok/s]\n'
mkdir -p "$work/unwritable-text/01_fake.arm"
check unwritable-text 1 'ERROR (arm run failed' "$mlx$text$timing" "$mlx$text$timing"
reason unwritable-text arm 01_fake.arm

# A reply is saved whole, whatever it holds.
odd=$'Say hi\n  caf\xc3\xa9\t\nGenerating...\n'"$timing$qwen4"$'[Profile Results]\n \n\n'
check framing-lines-in-reply 0 EQUAL "$mlx$odd$timing" "$mlx$odd$timing"
saved framing-lines-in-reply "$odd"

# OpenXLA prints the capacity it sized right after the echo, on the echo's own
# line when there is no chat template. In an MLX run, or when the capacity is
# pinned, that line is reply text.
cap256=$'OpenXLA context capacity: 256 for 2 prompt + up to 128 generated tokens (request-sized; MLXCEL_XLA_CONTEXT_CAPACITY pins one shape)\n'
cap512="${cap256/256/512}"
check capacity-in-reply 1 DIFFERS "${xla}Say hi$cap256$timing" "${xla}Say hi$cap512$timing"
export MLXCEL_BACKEND=xla
check capacity-lookalike 1 DIFFERS "$xla$prompt"$'\nOpenXLA context capacity: 256 for 2 prompt tokens\n'"$timing" \
  "$xla$prompt"$'\nOpenXLA context capacity: 512 for 2 prompt tokens\n'"$timing"
check openxla-chat 0 EQUAL "${xla}Say hi"$'\n'"${cap256}Hi$timing" "${xla}Say hi"$'\n'"${cap512}Hi$timing"
saved openxla-chat $'Say hi\nHi'
check openxla-raw 0 EQUAL "${xla}Say hi$cap256 there$timing" "${xla}Say hi$cap512 there$timing"
saved openxla-raw 'Say hi there'
check capacity-line-in-mlx-reply 1 DIFFERS "${mlx}Say hi$cap256$timing" "${mlx}Say hi$cap512$timing"
MLXCEL_XLA_CONTEXT_CAPACITY=512 \
  check capacity-line-in-pinned-reply 1 DIFFERS "${xla}Say hi$cap256$timing" "${xla}Say hi$cap512$timing"

unset MLXCEL_BACKEND
# With three prompt tokens, ACE-Music has room for 24573 more. Only the
# first notice is framing, and only when the model and budget require it.
budget=24574
notice=$'Max tokens: 24574 -> 24573 (this model runs at most 24576 tokens)\n'
chat="${mlx}Say hi"$'\n'
check clamp-in-plain-reply 1 DIFFERS "${chat}Hi$timing" "$chat${notice}Hi$timing"
mkdir -p "$work/models/fake/loop" || exit 1
printf '%s\n' '{"model_type":"qwen3_5_text"}' > "$work/models/fake/config.json" || exit 1
printf '%s\n' '{}' > "$work/models/fake/loop/config.json" || exit 1
check ace-chat 0 EQUAL "$chat${notice}Hi$timing" "$chat${notice}Hi$slower"
saved ace-chat $'Say hi\nHi'
check ace-raw 1 DIFFERS "${mlx}Say hi${notice}Hi$timing" "${mlx}Say hi$notice${notice}Hi$timing"
saved ace-raw "Say hi${notice}Hi"
budget=24573
lookalike=$'Max tokens: 24573 -> 24572 (this model runs at most 24576 tokens)\n'
check clamp-in-unclipped-reply 1 DIFFERS "${chat}Hi$timing" "$chat${lookalike}Hi$timing"
# Without the prompt count the same line could be part of the reply.
: > "$work/omit-ids" || exit 1
budget=24574
check ace-unknown-length 1 DIFFERS "${chat}Hi$timing" "$chat${notice}Hi$timing"
saved ace-unknown-length $'Say hi\n'"${notice}Hi"

if [[ "$failures" -ne 0 ]]; then
  echo "ab_output_equality_test: $failures failure(s)" >&2
  exit 1
fi
echo "ab_output_equality_test: all checks passed"
